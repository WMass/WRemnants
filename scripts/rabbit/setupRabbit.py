#!/usr/bin/env python3
import argparse
import math
import re
import sys

import hist
import numpy as np

import rabbit.io_tools
from rabbit import auxiliary, tensorwriter
from wremnants.postprocessing import (
    rabbit_helpers,
    rabbit_theory_helper,
    rabbit_theoryAgnostic_helper,
)
from wremnants.postprocessing.datagroups import datagroups
from wremnants.postprocessing.datagroups.datagroups import Datagroups
from wremnants.postprocessing.histselections import (
    FakeSelectorSimpleABCD,
    compute_extended_abcd_initial_params,
    default_fake_estimation,
    should_store_smoothing_params,
)
from wremnants.postprocessing.regression import Regressor
from wremnants.postprocessing.syst_tools import (
    fake_nonclosure_byAxis,
    fake_transferFactor_ptSyst,
    scale_hist_up_down,
    scale_hist_up_down_corr_from_file,
)
from wremnants.production import helicity_utils, muon_efficiencies_insitu
from wremnants.utilities import binning, common, parsing, theory_utils
from wums import boostHistHelpers as hh
from wums import logging, output_tools


def _parse_decorr_rebin(value):
    """Parse one --decorrRebin token.

    A bare integer merges that many bins (the historical behaviour). A
    comma-separated list is taken as explicit bin edges in axis units, e.g.
    ``0,10,44`` puts the decorrelated parameters in ptll [0,10) and [10,44).
    Both forms are consumed by hh.rebinHistMultiAx, which switches on the type.
    """
    if "," in value:
        edges = [float(v) for v in value.split(",")]
        if len(edges) < 2:
            raise argparse.ArgumentTypeError(
                f"--decorrRebin edge list '{value}' needs at least two edges"
            )
        if any(b <= a for a, b in zip(edges[:-1], edges[1:])):
            raise argparse.ArgumentTypeError(
                f"--decorrRebin edge list '{value}' must be strictly increasing"
            )
        return edges
    return int(value)


def _parse_axis_range_specs(specs):
    parsed_specs = []
    for axis, low, high in specs:
        parsed_specs.append(
            (
                axis,
                parsing.str_to_complex_or_int(low),
                parsing.str_to_complex_or_int(high),
            )
        )
    return parsed_specs


def _build_fitvar_axlim(axlim_specs, fitvar):
    if not axlim_specs:
        return []

    parsed_specs = _parse_axis_range_specs(axlim_specs)
    axlim = [None] * (2 * len(fitvar))
    seen_axes = set()
    for axis, low, high in parsed_specs:
        if axis not in fitvar:
            # channels of one combination do not share their fit variables, so
            # an axis meant for one of them is simply absent from the others.
            # Typos are caught up front against the union of all --fitvar.
            continue
        if axis in seen_axes:
            raise ValueError(f"Duplicate axis '{axis}' passed to --axlim")
        seen_axes.add(axis)
        idx = fitvar.index(axis)
        axlim[2 * idx] = low
        axlim[2 * idx + 1] = high

    return axlim


def _build_preselection_specs(selection_specs, fitvar):
    if not selection_specs:
        return []

    parsed_specs = _parse_axis_range_specs(selection_specs)
    seen_axes = set()
    for axis, _, _ in parsed_specs:
        axis_name = axis.split(":")[0]
        if axis_name in fitvar:
            raise ValueError(
                f"--presel only accepts non-fit axes. Axis '{axis_name}' is one of the fit variables {fitvar}"
            )
        if axis_name in seen_axes:
            raise ValueError(f"Duplicate axis '{axis_name}' passed to --presel")
        seen_axes.add(axis_name)

    return parsed_specs


_NEG_EDGE_LIST = re.compile(r"^-[0-9.]+(,-?[0-9.]+)+$")


def _normalize_negative_imaginary_bounds(argv):
    normalized_argv = []
    i = 0
    while i < len(argv):
        token = argv[i]
        normalized_argv.append(token)

        if token in {"--axlim", "--presel"} and i + 3 < len(argv):
            normalized_argv.append(argv[i + 1])
            for value in (argv[i + 2], argv[i + 3]):
                if value.startswith("-") and value.endswith("j"):
                    normalized_argv.append(f" {value}")
                else:
                    normalized_argv.append(value)
            i += 4
        elif token == "--decorrRebin":
            # an edge list starting with a negative edge ("-2,0,2") would otherwise
            # be taken for an option; a leading space keeps it a value
            i += 1
            while i < len(argv) and (
                not argv[i].startswith("-") or _NEG_EDGE_LIST.match(argv[i])
            ):
                neg = _NEG_EDGE_LIST.match(argv[i])
                normalized_argv.append(f" {argv[i]}" if neg else argv[i])
                i += 1
        else:
            i += 1

    return normalized_argv


def apply_preselection(h, specs: tuple = ()):
    for axis, low, high in specs:
        axis_name = axis.split(":")[0]
        if axis_name not in h.axes.name:
            raise ValueError(
                f"--presel requested axis '{axis_name}', but histogram axes are {h.axes.name}"
            )
        upper = hh.get_hist_slice_upper(h, axis_name, high)
        # A bare slice moves the out-of-range content into the axis' flow bins,
        # where a later sum over the axis re-adds it and undoes the cut. Drop the
        # flow bins, except the overflow when `high` is the last edge (inclusive
        # upper bound, see get_hist_slice_upper).
        h = h[{axis_name: slice(low, upper)}]
        h = hh.setFlow(
            h, axis_name, under=False, over=None if upper is hist.overflow else False
        )
        if ":sum" in axis:
            h = h[{axis_name: hist.sum}]
    return h


def make_subparsers(parser, argv=None):

    parser.add_argument(
        "--analysisMode",
        type=str,
        default=None,
        choices=["unfolding", "theoryAgnosticNormVar", "theoryAgnosticPolVar"],
        help="Select analysis mode to run. Default is the traditional analysis",
    )
    parser.add_argument(
        "--muonInsituEfficiency",
        action="store_true",
        help="Add the in-situ muon efficiency Chebyshev coefficients (per-category "
        "ID/HLT/Iso) as unconstrained nuisances. Requires the histmaker to have been "
        "run with --insituEffMCFile so the muonInsituEff histograms are present.",
    )
    parser.add_argument(
        "--insituEffMCFile",
        type=str,
        nargs="+",
        default=None,
        help="MC efficiency pkl used by the histmaker for --muonInsituEfficiency. "
        "Storing it as auxiliary data lets rabbit's InSituEfficiencyBound penalty "
        "keep the fitted scale factors inside the physical region "
        "(eMC*SF < 1); without it the unconstrained coefficients can leave it "
        "where little data constrains them.",
    )

    parser.add_argument(
        "--insituSFFile",
        type=str,
        default=None,
        help="Accumulated theta_central pkl that the histmaker was run with "
        "(--insituSFFile there). The bound must be imposed on the TOTAL scale "
        "factor, 1 + P(theta_central) + delta*P(n); on iteration 0 this is None "
        "and the offset is zero, but on later iterations omitting it applies the "
        "bound at the wrong point.",
    )
    insitu_background = parser.add_mutually_exclusive_group()
    insitu_background.add_argument(
        "--insituMassFit",
        action="store_true",
        help="Fit a continuum in the OS fail channels of a combined --insituMassBins "
        "input. Include mll in each fail --fitvar. Use the InsituMassModel flags "
        "printed at setup to fit the rates and bin-integrated shapes in Rabbit.",
    )
    insitu_background.add_argument(
        "--insituSSFile",
        type=str,
        default=None,
        help="Same-sign dilepton HDF5. Pass the same Z file as for OS when produced "
        "with --insituMassBins, or a separate file produced with --dileptonSameSign "
        "both --insituPromptOnlyFails. Omit mll from the fail-channel fit variables "
        "to integrate the mass bins. When set with --muonInsituEfficiency, adds "
        "charge-integrated SS control channels (ss_failIso, ss_failHLT, ss_failID) "
        "with no Z contribution and zero-variance analytic fake templates paired "
        "with the OS fail channels. The SS controls retain separate nonprompt "
        "top templates in failIso and failHLT. Use the InsituProbeModel flags "
        "printed at setup to fit the shared OS and SS rates and shapes.",
    )
    parser.add_argument(
        "--insituFakeOSSS",
        type=float,
        nargs=3,
        default=[1.98, 2.43, 1.44],
        metavar=("R_ISO", "R_HLT", "R_ID"),
        help="Nominal OS/SS transfer factors R_OS/SS for analytic nonprompt fakes "
        "in (failIso, failHLT, failID) when --insituSSFile is set.",
    )
    parser.add_argument(
        "--insituFakeOSSSUnc",
        type=float,
        default=1.25,
        help="Log-normal normalization uncertainty on R_OS/SS in each OS fail "
        "channel when --insituSSFile is set (default: 1.25, i.e. +/-25%%).",
    )

    tmpKnownArgs, _ = parser.parse_known_args(argv)
    if "wwidth" in tmpKnownArgs.noi:
        parser.set_defaults(widthVariationW=["48", "36"])

    subparserName = tmpKnownArgs.analysisMode
    if subparserName is None:
        return parser

    parser.add_argument(
        "--poiAsNoi",
        action="store_true",
        help="Make histogram to do the POIs as NOIs trick (some postprocessing will happen later in CardTool.py)",
    )
    parser.add_argument(
        "--forceRecoChargeAsGen",
        action="store_true",
        help="Force gen charge to match reco charge in CardTool, this only works when the reco charge is used to define the channel",
    )
    parser.add_argument(
        "--genAxes",
        type=str,
        default=[],
        nargs="+",
        help="Specify which gen axes should be used in unfolding/theory agnostic, if 'None', use all (inferred from metadata).",
    )
    parser.add_argument(
        "--priorNormXsec",
        type=float,
        default=1,
        help=r"Prior for shape uncertainties on cross sections for theory agnostic or unfolding analysis with POIs as NOIs (1 means 100%%). If negative, it will use shapeNoConstraint in the fit",
    )
    parser.add_argument(
        "--scaleNormXsecHistYields",
        type=float,
        default=None,
        help="Scale yields of histogram with cross sections variations for theory agnostic analysis with POIs as NOIs. Can be used together with --priorNormXsec",
    )

    if "theoryAgnostic" in subparserName:
        if subparserName == "theoryAgnosticNormVar":
            parser.add_argument(
                "--theoryAgnosticBandSize",
                type=float,
                default=1.0,
                help="Multiplier for theory-motivated band in theory agnostic analysis with POIs as NOIs.",
            )
            parser.add_argument(
                "--helicitiesToInflate",
                type=int,
                nargs="*",
                default=[],
                help="Select which helicities you want to scale",
            )
        elif subparserName == "theoryAgnosticPolVar":
            parser.add_argument(
                "--noPolVarOnFake",
                action="store_true",
                help="Do not propagate POI variations to fakes",
            )
            parser.add_argument(
                "--symmetrizePolVar",
                action="store_true",
                help="Symmetrize up/Down variations in CardTool (using average)",
            )
    elif "unfolding" in subparserName:
        parser.add_argument(
            "--unfoldingLevel",
            type=str,
            default="prefsr",
            choices=["prefsr", "postfsr"],
            help="Definition for unfolding",
        )
        parser.add_argument(
            "--unfoldingScalemap",
            type=str,
            default=[],
            nargs="+",
            help="Read parameter uncertainties from fitresult to assign proper NOI variations",
        )
        parser.add_argument(
            "--unfoldingWithFlow",
            action="store_true",
            help="Include underflow/overflow in masked channels (for iterative unfolding)",
        )
        parser.add_argument(
            "--unfoldingFullPhaseSpace",
            action="store_true",
            help="Include masked channel with extrapolation to the full phase space",
        )
        parser.add_argument(
            "--unfoldSimultaneousWandZ",
            action="store_true",
            help="Simultaneously unfold W and Z and correlate Z background in W channel",
        )
        parser.add_argument(
            "--constrainNOIs",
            type=str,
            default=[],
            nargs="+",
            help="Constrain NOI variation for given groups",
        )

        parser = parsing.set_parser_default(parser, "massVariation", 10)

    return parser


def make_parser(parser=None, argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-o",
        "--outfolder",
        type=str,
        default=".",
        help="Output folder with all the outputs of this script (subfolder WMass or ZMassWLike is created automatically inside)",
    )
    parser.add_argument("-i", "--inputFile", nargs="+", type=str)
    parser.add_argument(
        "-p", "--postfix", type=str, help="Postfix for output file name", default=None
    )
    parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        default=3,
        choices=[0, 1, 2, 3, 4],
        help="Set verbosity level with logging, the larger the more verbose",
    )
    parser.add_argument(
        "--noColorLogger", action="store_true", help="Do not use logging with colors"
    )
    parser.add_argument(
        "--sparse",
        action="store_true",
        help="Write out datacard in sparse mode",
    )
    parser.add_argument(
        "--excludeProcGroups",
        type=str,
        nargs="*",
        help="Don't run over processes belonging to these groups (only accepts exact group names)",
        default=["QCD"],
    )
    parser.add_argument(
        "--filterProcGroups",
        type=str,
        nargs="*",
        help="Only run over processes belonging to these groups",
        default=[],
    )
    parser.add_argument(
        "--addBSMProcess",
        type=str,
        default=None,
        help="Add BSM as independent process, not propagating the effect into the fakes",
        choices=[
            "WtoNMuMass5",
            "WtoNMuMass10",
            "WtoNMuMass30",
            "WtoNMuMass50",
            "WtoMuNuSMEFT",
        ],
    )
    parser.add_argument(
        "--addBSMMixing",
        nargs=2,
        default=None,
        help="""
        Add BSM as systematic variation on SM signal by mixing (i.e. reduce SM with by amount of BSM), the effect is also propagated into the fakes. 
        First argument is the BSM sample name, second is the mixing (number from 0 to 1).
        """,
    )
    parser.add_argument(
        "-x",
        "--excludeNuisances",
        type=str,
        default="",
        help="Regular expression to exclude some systematics from the datacard",
    )
    parser.add_argument(
        "-k",
        "--keepNuisances",
        type=str,
        default="",
        help="Regular expression to keep some systematics, overriding --excludeNuisances. Can be used to keep only some systs while excluding all the others with '.*'",
    )
    parser.add_argument(
        "--absorbNuisancesInCovariance",
        type=str,
        default="",
        help="Regular expression to absorb some systematics in the data covariance rather than keep them as explicit nuisance parameters",
    )
    parser.add_argument(
        "--keepExplicitNuisances",
        type=str,
        default="",
        help="Regular expression to keep some systematics as explicit nuisance parameters, overriding --absorbNuisancesInCovariance.  Can be used to keep only some systs as nuisances while absorbing all the others into the covariance with '.*'",
    )
    parser.add_argument(
        "-n",
        "--baseName",
        type=str,
        nargs="+",
        default=["nominal"],
        help="Histogram name in the file (e.g., 'nominal')",
    )
    parser.add_argument(
        "--qcdProcessName",
        type=str,
        default=None,
        help="Name for QCD process (by default taken from datagroups object)",
    )
    # setting on the fit behaviour
    parser.add_argument(
        "--realData", action="store_true", help="Store real data in datacards"
    )
    parser.add_argument(
        "--fitvar", nargs="+", help="Variable to fit", default=["eta-pt-charge"]
    )
    parser.add_argument(
        "--rebin",
        type=parsing.str_to_list_or_int,
        nargs="*",
        default=[],
        help="""
        Rebin axis by this value (default, 1, does nothing); 
        use integer 'n' for merging 'n' bins;
        use comma separated list with new edges, use a leading space in case the bin edge is negative (e.g. " -2.4")
        """,
    )
    parser.add_argument(
        "--absval",
        type=int,
        nargs="*",
        default=[],
        help="Take absolute value of axis if 1 (default, 0, does nothing)",
    )
    parser.add_argument(
        "--axlim",
        default=[],
        nargs=3,
        action="append",
        metavar=("AXIS", "LOW", "HIGH"),
        help="""
        Restrict a fit axis to this range or these bins.
        Repeat as '--axlim AXIS LOW HIGH'. LOW and HIGH must be pure real integers for bin indices
        or pure imaginary numbers for axis values.
        """,
    )
    parser.add_argument(
        "--rebinBeforeSelection",
        action="store_true",
        help="Rebin before the selection operation (e.g. before fake rate computation), default is after",
    )
    parser.add_argument(
        "--lumiUncertainty",
        type=float,
        help=r"Uncertainty for luminosity in excess to 1 (e.g. 1.012 means 1.2%%); automatic by default; if 0, treat as unconstrained with the automatic uncertainty as the size of the variation",
        default=None,
    )
    parser.add_argument(
        "--lumiScale",
        type=float,
        nargs="+",
        default=[1.0],
        help="Rescale equivalent luminosity by this value (e.g. 10 means ten times more data and MC)",
    )
    parser.add_argument(
        "--lumiScaleVarianceLinearly",
        type=str,
        nargs="*",
        default=[],
        choices=["data", "mc"],
        help="""
            When using --lumiScale, scale variance linearly instead of quadratically, to pretend there is really more data or MC (can specify both as well). 
            Note that statistical fluctuations in histograms cannot be lifted, so this option can lead to spurious constraints of systematic uncertainties 
            when the argument of lumiScale is larger than unity, because bin-by-bin fluctuations will not be covered by the assumed uncertainty. 
            For data, this only has an effect for the data-driven estimate of the QCD multijet background through the uncertainty propagation from them data-MC subtraction.
            """,
    )
    parser.add_argument(
        "--procsWithoutLumiNorm",
        type=str,
        nargs="*",
        help="Do not apply luminosity norm uncertainty on these processes (Data, Fake, and QCD are already automatically excluded)",
        default=[],
    )
    parser.add_argument(
        "--noi",
        type=str,
        nargs="+",
        choices=[
            "wmass",
            "alphaS",
            "zmass",
            "sin2thetaW",
            "wwidth",
            "zwidth",
            "xsec",
            "massdiffW",
            "widthdiffW",
            "massdiffZ",
        ],
        default=["wmass"],
        help="Select which nuisance(s) of interest to fit. Default: (%%default)s",
    )
    parser.add_argument(
        "--massDiffWVar",
        type=str,
        default=None,
        choices=[
            "charge",
            "utAngleSign",
            "cosThetaStarll",
            "eta-sign",
            "eta-range",
            "etaRegion",
            "etaRegionSign",
            "etaRegionRange",
        ],
        help="For use with --noi massDiffW, select the variable to define the different mass differences",
    )
    parser.add_argument(
        "--widthDiffWVar",
        type=str,
        default=None,
        choices=[
            "charge",
            "utAngleSign",
            "eta-sign",
            "eta-range",
        ],
        help="For use with --noi widthDiffW, select the variable to define the different width differences",
    )
    parser.add_argument(
        "--massDiffZVar",
        type=str,
        default=None,
        choices=[
            "charge",
            "cosThetaStarll",
            "eta-sign",
            "eta-range",
            "etaRegion",
            "etaRegionSign",
            "etaRegionRange",
        ],
        help="For use with --noi massDiffZ, select the variable to define the different mass differences",
    )
    parser.add_argument(
        "--fitMassDecorr",
        type=str,
        default=[],
        nargs="*",
        help="Decorrelate POI for given axes, fit multiple POIs for the different POIs",
    )
    parser.add_argument(
        "--fitWidthDecorr",
        type=str,
        default=[],
        nargs="*",
        help="Decorrelate POI for given axes, fit multiple POIs for the different POIs",
    )
    parser.add_argument(
        "--fitAlphasDecorr",
        type=str,
        default=[],
        nargs="*",
        help="Decorrelate POI for given axes, fit multiple POIs for the different POIs",
    )
    parser.add_argument(
        "--decorrRebin",
        type=_parse_decorr_rebin,
        nargs="*",
        default=[],
        help="Binning of the decorrelated parameters, one entry per decorrelated axis. "
        "An integer merges that many bins (default, 1, does nothing); a comma-separated "
        "list gives explicit bin edges in axis units, e.g. '0,10,44'.",
    )
    parser.add_argument(
        "--decorrAbsval",
        type=int,
        nargs="*",
        default=[],
        help="Take absolute value of axis if 1 (default, 0, does nothing)",
    )
    parser.add_argument(
        "--decorrAxlim",
        type=float,
        default=[],
        nargs="*",
        help="Restrict axis to this range (assumes pairs of values by axis, with trailing axes optional)",
    )
    parser.add_argument(
        "--decorrelateMuonCalibration",
        action="store_true",
        help="""
        Give the muon momentum scale and resolution nuisances per-analysis names, so
        they are not shared between inputs. Needed when W and Z are fitted together:
        the calibration uncertainty of each measurement is its own, and leaving the
        nuisances correlated lets the Z constrain the W's muon scale and resolution
        (and vice versa). The nuisances are prefixed 'dilepton_' or 'singlelepton_';
        their systematic groups (scaleCrctn, muonCalibration, ...) stay shared, so
        impacts are still reported together.
        """,
    )
    parser.add_argument(
        "--decorrSystByVar",
        type=str,
        nargs="*",
        default=[],
        choices=[
            "run",
            "phi",
            "utAngleSign",
            "nRecoVtx",
            # variables above, systematics below
            "prefire",
            "effi",
            "lumi",
            "fakenorm",
            "effisyst",
            "effisystTrigIso",
            "decornorm",
            "ptscale",
        ],
        help="""
        Customize what uncertainties to decorrelate by a specific variable (the first string passed to this option),
        to facilitate tests (note: effi is for both effStat and effSyst, while effisyst is only for effSyst).""",
    )
    parser.add_argument(
        "--residualEffiSFasUncertainty",
        type=int,
        default=0,
        help="When decorrelating by N run bins (specify N), add custom systematic uncertainty for residual efficiency scale factors.",
    )
    parser.add_argument(
        "--fitresult",
        type=str,
        nargs="+",
        default=None,
        help="""
        Use data and covariance matrix from fitresult (e.g. for making a theory fit). 
        Following the fitresult filename, a list of channels can be provided to only take the covariance across these channels (default is all channels).
        """,
    )
    parser.add_argument(
        "--fitresultResult",
        type=str,
        default=None,
        help="Select a named result in --fitresult. Defaults to the data result with --realData and the Asimov result otherwise.",
    )
    parser.add_argument(
        "--fakerateAxes",
        nargs="+",
        help="Axes for the fakerate binning",
        default=["eta", "pt", "charge"],
    )
    parser.add_argument(
        "--fakeTransferAxis",
        type=str,
        default="utAngleSign",
        help="""
        Axis where the fake prediction on non-valid bins (i.e. where the A-Ax-B-Bx regions are empty)
        is estimated by using the other 'valid' bins of this axis, via a normalization or shape reweighting.""",
    )
    parser.add_argument(
        "--fakeTransferCorrFileName",
        type=str,
        default="fakeTransferTemplates_smoothTF",
        help="""
        Name of pkl.lz4 file (without extension) with pTmu correction for the shape of data-driven fakes.
        Currently used only when utAngleSign is a fakerate axis (detected automatically), since the shape 
        at negative uTmu must be taken from positive bin, but a shape correction is needed versus pTmu.
        """,
    )
    parser.add_argument(
        "--fakeEstimation",
        type=str,
        help="""
        Set the mode for the fake estimation. Defaults to 'none' when mt and relIso are
        fit axes, i.e. for the simultaneous extended ABCD fit, where the ABCD relation
        is solved by rabbit's param model and the fakes have to be a flat template
        here; 'extended1D' otherwise.
        """,
        default=None,
        choices=[
            "none",
            "mc",
            "closure",
            "simple",
            "extrapolate",
            "extended1D",
            "extended2D",
        ],
    )
    parser.add_argument(
        "--forceGlobalScaleFakes",
        default=None,
        type=float,
        help="Scale the fakes  by this factor (overriding any custom one implemented in datagroups.py in the fakeSelector).",
    )
    parser.add_argument(
        "--fakeMCCorr",
        type=str,
        default=[None],
        nargs="*",
        choices=["none", "pt", "eta", "mt"],
        help="axes to apply nonclosure correction from QCD MC. Leave empty for inclusive correction, use'none' for no correction",
    )
    parser.add_argument(
        "--fakeSmoothingMode",
        type=str,
        default="full",
        choices=FakeSelectorSimpleABCD.smoothing_modes,
        help="Smoothing mode for fake estimate.",
    )
    parser.add_argument(
        "--fakeSmoothingOrder",
        type=int,
        default=3,
        help="Order of the polynomial for the smoothing of the application region or full prediction, depending on the smoothing mode",
    )
    parser.add_argument(
        "--fakeSmoothingPolynomial",
        type=str,
        default="chebyshev",
        choices=Regressor.polynomials,
        help="Type of polynomial for the smoothing of the application region or full prediction, depending on the smoothing mode",
    )
    parser.add_argument(
        "--addCustomRecoilSyst",
        action="store_true",
        help="Add custom recoil systematic uncertainties from smearing met pt/phi and scaling met pt",
    )
    parser.add_argument(
        "--storeResponseMatrix",
        action="store_true",
        help="Store the response matrix (and its gen total) in the datacard, for a "
        "parameter model that folds a gen-level prediction",
    )
    parser.add_argument(
        "--responseMatrixGenBinning",
        type=str,
        default="unfolding",
        choices=["unfolding", "response"],
        help="Which gen binning to take the stored response matrix from: "
        "'unfolding' (default) is 'nominal_prefsr_yieldsUnfolding', the gen "
        "binning derived from the reco binning; 'response' is the parallel, "
        "finer 'nominal_prefsr_yieldsResponse' written by mz_dilepton "
        "--responseGenBinning, on the theory correction's own grid.",
    )

    parser.add_argument(
        "--ABCDedgesByAxis",
        type=str,
        nargs="+",
        default=[],
        help="""
        Edges for ABCD method given an axis. Syntax is --ABCDedgesByAxis 'nameX=x1,x2,x3' 'nameY=y1,y2,y3'
        Values after = are converted into float internally.
        Can specify only one axis or two (potentially more).
        """,
    )
    parser.add_argument(
        "--noSmoothingParams",
        action="store_true",
        help="""
        Don't store the initial parameters for the SmoothExtendedABCDIsoMT param model of rabbit.
        By default they are computed and stored as auxiliary data in the output file whenever the
        fit needs them, i.e. whenever the ABCD relation is solved in the fit itself (mt and relIso
        fit axes with the 'none' fake estimation, which is the default in that case), so that the
        fit can start from them without running regen_smoothing_params.py separately.
        Specific to the 1D extended ABCD nonprompt estimate of the W mass analysis, see
        histselections.compute_extended_abcd_initial_params.
        """,
    )
    parser.add_argument(
        "--flowToExplicitBins",
        type=str,
        nargs="*",
        default=["mt", "relIso", "iso"],
        help="""
        Fit axes for which under-/overflow bins are converted into explicit bins with an infinite outer edge.
        Needed for histograms from older histmakers, where the open ended ABCD regions were stored in the overflow bin,
        instead of an explicit last bin. Flow bins can not be used in the fit, so without this the content would be lost.
        Axes that are not fit axes, or that have no flow bins, are ignored. Pass no argument to disable.
        """,
    )
    parser.add_argument(
        "--allowNegativeExpectation",
        action="store_true",
        help="Allow processes to have negative contributions",
    )
    # settings on the nuisances itself
    parser.add_argument(
        "--doStatOnly",
        action="store_true",
        default=False,
        help="Set up fit to get stat-only uncertainty",
    )
    parser.add_argument(
        "--doStatOnlyMasked",
        action="store_true",
        help="Masked channel with no systematic uncertainties",
    )
    parser.add_argument(
        "--noTheoryUnc",
        action="store_true",
        default=False,
        help="Set up fit without theory uncertainties",
    )
    parser.add_argument(
        "--addMCStatToCovariance",
        action="store_true",
        help="Add the MC statistical uncertainty to the data covariance (as an alternative to Barlow-Beeston lite)",
    )
    parser.add_argument(
        "--correlateSignalMCstat",
        action="store_true",
        help="Use explicit parameters for signal MC stat uncertainty. Introduces one nuisance parameter per reco bin.",
    )
    parser.add_argument(
        "--minnloScaleUnc",
        choices=[
            "byHelicityPt",
            "byHelicityPtCharge",
            "byHelicityCharge",
            "byPtCharge",
            "byPt",
            "byCharge",
            "integrated",
            "none",
        ],
        default="byHelicityPt",
        help="Decorrelation for QCDscale",
    )
    parser.add_argument(
        "--resumUnc",
        default="tnp",
        type=str,
        choices=["scale", "binned_scale", "tnp", "tnp_minnlo", "minnlo", "none"],
        help="Include SCETlib uncertainties",
    )
    parser.add_argument(
        "--noTransitionUnc",
        action="store_true",
        help="Do not include matching transition parameter variations.",
    )
    parser.add_argument(
        "--npUnc",
        default="Delta_Lambda",
        type=str,
        choices=rabbit_theory_helper.TheoryHelper.valid_np_models,
        help="Nonperturbative uncertainty model",
    )
    parser.add_argument(
        "--scaleTNP",
        default=1,
        type=float,
        help="Scale the TNP uncertainties by this factor",
    )
    parser.add_argument(
        "--scalePdf",
        default=-1.0,
        type=float,
        help="Scale the PDF hessian uncertainties by this factor (by default take the value in the pdfInfo map)",
    )
    parser.add_argument(
        "--pdfUncFromWeights",
        action="store_true",
        help="Take PDF uncertainty from the MiNNLO event weights (by default it reads it from the theory-correction/helicity-smoothed hist, but requires having run that correction)",
    )
    parser.add_argument(
        "--asUncFromWeights",
        action="store_true",
        help="Take alpha_S uncertainty from the MiNNLO event weights (by default it reads it from the theory-correction/helicity-smoothed hist, but requires having run that correction)",
    )
    for flag, what in [
        ("mbCorr", "mb variation (replaces the hard-coded MSHT20mbrange correction)"),
        ("mcCorr", "mc variation (replaces the hard-coded MSHT20mcrange correction)"),
    ]:
        parser.add_argument(
            f"--{flag}",
            type=str,
            default=None,
            help=f"Theory correction (--theoryCorr entry, without '_Corr') for the {what}. "
            "Must be in the histmaker's --theoryCorr list (a --quarkMassCorr entry cannot be selected). "
            "It should be renormalised to its own member 0 (renorm=True in theory_corr_weight_map); "
            "otherwise its member 0 differs from the nominal and the variation carries that difference. "
            "Only helicity-smoothed corrections (a stored <name>_CorrByHelicity) can be selected.",
        )
    parser.add_argument(
        "--scaleMinnloScale",
        default=1.0,
        type=float,
        help="Scale the minnlo qcd scale uncertainties by this factor",
    )
    parser.add_argument(
        "--scaleNPLambda4",
        default=1.0,
        type=float,
        help="Scale the nonperturbative lambda4 uncertainty by this factor",
    )
    parser.add_argument(
        "--symmetrizeTheoryUnc",
        default="quadratic",
        type=str,
        help="Symmetrization type for minnlo scale variations",
    )
    parser.add_argument(
        "--noSymmetrize",
        nargs="*",
        default=None,
        metavar="REGEX",
        help="Write shape systematics to the tensor as asymmetric "
        "uncertainties, overriding any per-systematic symmetrize setting "
        "(including --symmetrizeTheoryUnc and --symmetrizePdfUnc). "
        "If passed with no argument, all systematics are forced asymmetric. "
        "If one or more regex patterns are given, only nuisance names "
        "matching any of the patterns (re.search) are forced asymmetric.",
    )
    parser.add_argument(
        "--scaleParams",
        nargs="*",
        default=None,
        metavar="REGEX=FACTOR",
        help="Inflate the prior on shape systematics whose per-direction "
        "name (e.g. <name>Up / <name>Down) matches REGEX (re.search) by "
        "FACTOR. Equivalent to multiplying the systematic's kfactor by "
        "FACTOR (same mechanism LatticeNoConstraints uses internally). "
        "Multiple REGEX=FACTOR pairs may be supplied. Overlapping "
        "patterns matching the same nuisance name raise an error. "
        "Example: --scaleParams 'lambda4=5' 'mb_up|pdfMSHT20mbrange=10'",
    )
    parser.add_argument(
        "--noConstrainParams",
        nargs="*",
        default=None,
        metavar="REGEX",
        help="Remove the Gaussian prior on shape systematics whose "
        "per-direction name matches REGEX (re.search), turning them into "
        "free-floating nuisances. Multiple regexes may be supplied. "
        "Mirrors --scaleParams / --noSymmetrize wiring. "
        "Example: --noConstrainParams 'scetlibNP' "
        "(unconstrains all SCETlib NP nuisances).",
    )
    parser.add_argument(
        "--symmetrizePdfUnc",
        default="quadratic",
        type=str,
        help="Symmetrization type for PDF (and alphas) variations",
    )
    parser.add_argument(
        "--massVariation", type=float, default=100, help="Variation of boson mass"
    )
    parser.add_argument(
        "--widthVariationW",
        type=str,
        nargs=2,
        default=["0.6", "0.6"],
        choices=["0.6", "6", "36", "48"],
        # [["0.6", "0.6"], ["6", "0.6"], ["48", "0.6"], ["0.6", "36"], ["6", "36"], ["48", "36"]],
        help="""Variation of W boson width (as string), specifying Down/Up variations.
        If using --noi wwidth, the default is changed to ["48", "36"].
        """,
    )
    parser.add_argument(
        "--ewUnc",
        type=str,
        nargs="*",
        default=["renesanceEW", "powhegFOEW"],
        help="Include EW uncertainty (other than pure ISR or FSR)",
        choices=[
            x
            for x in theory_utils.valid_theory_corrections()
            if ("ew" in x or "EW" in x) and "ISR" not in x and "FSR" not in x
        ],
    )
    parser.add_argument(
        "--isrUnc",
        type=str,
        nargs="*",
        default=[
            "pythiaew_ISR",
        ],
        help="Include ISR uncertainty",
        choices=[
            x
            for x in theory_utils.valid_theory_corrections()
            if "ew" in x and "ISR" in x
        ],
    )
    parser.add_argument(
        "--fsrUnc",
        type=str,
        nargs="*",
        default=["horaceqedew_FSR", "horacelophotosmecoffew_FSR"],
        help="Include FSR uncertainty",
        choices=[
            x
            for x in theory_utils.valid_theory_corrections()
            if "ew" in x and "FSR" in x
        ],
    )
    parser.add_argument(
        "--skipSignalSystOnFakes",
        action="store_true",
        help="Do not propagate signal uncertainties on fakes, mainly for checks.",
    )
    parser.add_argument(
        "--noQCDscaleFakes",
        action="store_true",
        help="Do not apply QCd scale uncertainties on fakes, mainly for debugging",
    )
    parser.add_argument(
        "--addQCDMC",
        action="store_true",
        help="Include QCD MC when making datacards (otherwise by default it will always be excluded)",
    )
    parser.add_argument(
        "--muonScaleVariation",
        choices=["smearingWeights", "massWeights", "manualShift"],
        default="smearingWeights",
        help="the method with which the muon scale variation histograms are derived",
    )
    parser.add_argument(
        "--scaleMuonCorr",
        type=float,
        default=1.0,
        help="Scale up/down dummy muon scale uncertainty by this factor",
    )
    parser.add_argument(
        "--correlatedNonClosureNuisances",
        action="store_true",
        help="get systematics from histograms for the Z non-closure nuisances without decorrelation in eta and pt",
    )
    parser.add_argument(
        "--calibrationStatScaling",
        type=float,
        default=2.1,
        help="scaling of calibration statistical uncertainty",
    )
    parser.add_argument(
        "--resolutionStatScaling",
        type=float,
        default=10.0,
        help="scaling of resolution statistical uncertainty",
    )
    parser.add_argument(
        "--correlatedAdHocA",
        type=float,
        default=0.0,
        help="fully correlated ad-hoc uncertainty on b-field term A (in addition to Z pdg mass)",
    )
    parser.add_argument(
        "--correlatedAdHocM",
        type=float,
        default=0.0,
        help="fully correlated ad-hoc uncertainty on alignment term M",
    )
    parser.add_argument(
        "--noEfficiencyUnc",
        action="store_true",
        help="Skip efficiency uncertainty (useful for tests, because it's slow). Equivalent to --excludeNuisances '.*effSystTnP|.*effStatTnP' ",
    )
    parser.add_argument(
        "--effStatLumiScale",
        type=float,
        default=None,
        help="Rescale equivalent luminosity for efficiency stat uncertainty by this value (e.g. 10 means ten times more data from tag and probe)",
    )
    parser.add_argument(
        "--effSystScale",
        type=float,
        default=1.0,
        help="Rescale efficiency systematic uncertainty by this value",
    )
    parser.add_argument(
        "--binnedScaleFactors",
        action="store_true",
        help="Use binned scale factors (different helpers and nuisances)",
    )
    parser.add_argument(
        "--isoEfficiencySmoothing",
        action="store_true",
        help="If isolation SF was derived from smooth efficiencies instead of direct smoothing",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Add normalization uncertainty fully constrained across processes",
    )
    parser.add_argument(
        "--logNormalBkgPerChannel",
        type=float,
        nargs="*",
        default=None,
        help="Per-channel normalization uncertainty on the dimuon backgrounds: "
        "one value applied to (Wmunu+Wtaunu), Top and Diboson, three values in "
        "that order applied to every channel, or one such triple per channel in "
        "channel order (use 1.0 or 0 to skip a process). Uncorrelated between "
        "channels on top of the shared cross-section uncertainties CMS_Top (6%%) "
        "and CMS_VV (16%%). With --muonInsituEfficiency, if omitted, defaults to "
        "1.50 (+/-50%%) on W in all dimuon channels and on Top in the fail "
        "categories (failIso, failHLT, failID).",
    )
    parser.add_argument(
        "--logNormalWmunu",
        default=0,
        type=float,
        help=r"""Add normalization uncertainty for W signal. 
            If negative, treat as free floating with the absolute being the size of the variation (e.g. -1.01 means +/-1%% of the nominal is varied). 
            If 0 nothing is added""",
    )
    parser.add_argument(
        "--logNormalWtaunu",
        default=0,
        type=float,
        help=r"""Add normalization uncertainty for W->tau,nu process. 
            If negative, treat as free floating with the absolute being the size of the variation (e.g. -1.01 means +/-1%% of the nominal is varied). 
            If 0 nothing is added""",
    )
    parser.add_argument(
        "--logNormalFake",
        default=1.05,
        type=float,
        help="Specify normalization uncertainty for Fake background (for W analysis). If negative, treat as free floating, if 0 nothing is added",
    )
    parser.add_argument(
        "--logNormalPhotonInducedQG",
        default=1.25,
        type=float,
        help="Normalization uncertainty of the photon-induced gamma q -> V q' processes, "
        "one nuisance for W and Z (same photon PDF, leading-order generator and "
        "phase-space cuts): the photon PDF (LUXqed type) is known to a few percent, "
        "the uncertainty is that of a leading-order prediction. If 0 nothing is added",
    )
    parser.add_argument(
        "--logNormalPhotonInducedGG",
        default=1.1,
        type=float,
        help="Normalization uncertainty of the photon-induced gamma gamma -> l l "
        "processes, uncorrelated with the gamma q ones (no QCD at leading order, "
        "photon-photon luminosity known to a few percent). If 0 nothing is added",
    )
    parser.add_argument(
        "--logNormalQuarkonia",
        default=1.1,
        type=float,
        help="Normalization uncertainty of each of the quarkonia -> mu mu processes "
        "(Y(1S), Y(2S), Y(3S), J/psi, psi(2S)), uncorrelated between them. The samples "
        "are normalised to the Pythia cross section. If 0 nothing is added",
    )
    # pseudodata
    parser.add_argument(
        "--pseudoData", type=str, nargs="+", help="Histograms to use as pseudodata"
    )
    parser.add_argument(
        "--pseudoDataAxes",
        type=str,
        nargs="+",
        default=[None],
        help="Variation axes to use as pseudodata for each of the histograms",
    )
    parser.add_argument(
        "--pseudoDataIdxs",
        type=str,
        nargs="+",
        default=[None],
        help="Variation indices to use as pseudodata for each of the histograms",
    )
    parser.add_argument(
        "--pseudoDataFile",
        type=str,
        help="Input file for pseudodata (if it should be read from a different file)",
        default=None,
    )
    parser.add_argument(
        "--pseudoDataFitInputFile",
        type=str,
        help="Input file for pseudodata (if it should be read from a fit input file)",
        default=None,
    )
    parser.add_argument(
        "--pseudoDataFitInputChannel",
        type=str,
        help="Input chnnel name for pseudodata (if it should be read from a fit input file)",
        default="ch0",
    )
    parser.add_argument(
        "--pseudoDataFitInputDownUp",
        type=str,
        help="DownUp variation for pseudodata (if it should be read from a fit input file)",
        default="Up",
    )
    parser.add_argument(
        "--pseudoDataProcsRegexp",
        type=str,
        default=".*",
        help="Regular expression for processes taken from pseudodata file (all other processes are automatically got from the nominal file). Data is excluded automatically as usual",
    )
    parser.add_argument(
        "--pseudoDataFakes",
        type=str,
        nargs="+",
        default=[],
        choices=[
            "truthMC",
            "closure",
            "simple",
            "extrapolate",
            "extended1D",
            "extended2D",
            "dataClosure",
            "mcClosure",
            "simple-binned",
            "extended1D-binned",
            "extended1D-fakerate",
        ],
        help="Pseudodata for fakes are using QCD MC (closure), or different estimation methods (simple, extended1D, extended2D)",
    )
    parser.add_argument(
        "--addTauToSignal",
        action="store_true",
        help="Events from the same process but from tau final states are added to the signal",
    )
    parser.add_argument(
        "--helicityFitTheoryUnc",
        action="store_true",
        help="Removes PDF and theory uncertainties on signal processes",
    )
    parser.add_argument(
        "--recoCharge",
        type=str,
        default=["plus", "minus"],
        nargs="+",
        choices=["plus", "minus"],
        help="Specify reco charge to use, default uses both. This is a workaround for unfolding/theory-agnostic fit when running a single reco charge, as gen bins with opposite gen charge have to be filtered out",
    )
    parser.add_argument(
        "--massConstraintModeW",
        choices=["automatic", "constrained", "unconstrained"],
        default="automatic",
        help="Whether W mass is constrained within PDG value and uncertainty or unconstrained in the fit",
    )
    parser.add_argument(
        "--massConstraintModeZ",
        choices=["automatic", "constrained", "unconstrained"],
        default="automatic",
        help="Whether Z mass is constrained within PDG value and uncertainty or unconstrained in the fit",
    )
    parser.add_argument(
        "--decorMassWidth",
        action="store_true",
        help="remove width variations from mass variations",
    )
    parser.add_argument(
        "--muRmuFPolVar",
        action="store_true",
        help="Use polynomial variations (like in theoryAgnosticPolVar) instead of binned variations for muR and muF (of course in setupRabbit these are still constrained nuisances)",
    )
    parser.add_argument(
        "--binByBinStatScaleForMW",
        type=float,
        default=1.26,
        help="scaling of bin by bin statistical uncertainty for W mass analysis",
    )
    parser.add_argument(
        "--binByBinStatScaleForDilepton",
        type=float,
        default=1.0,
        help="scaling of bin by bin statistical uncertainty for Z-dilepton analysis",
    )
    parser.add_argument(
        "--mcStatFolds",
        type=int,
        nargs="?",
        const=-1,
        default=0,
        help="Write the MC-stat fold templates of the simulated processes, from the "
        "histograms with a fold axis (histmaker --mcStatFolds k), for the "
        "two-half / k-fold MC-stat de-biasing in rabbit (--mcStatDebias kfold). "
        "Without a value all k folds are written. With a value m (a divisor of k) "
        "the folds are merged into m folds of k/m consecutive folds each, so fits "
        "with fewer folds can be made from the same histograms; for even m the "
        "halves of the de-biased objective stay those of the k folds. The "
        "systematic variations are written per fold too (split logk), so that "
        "their template noise is de-biased as well. A variation is shared across "
        "the folds if its histograms have no folds, if its folds do not sum to "
        "the variation (a non-linear operation on the way), or if rabbit does not "
        "support its symmetrization with folds. Data-driven processes (fakes) are "
        "written without folds.",
    )
    parser.add_argument(
        "--angularCoeffs",
        action="store_true",
        help="convert helicity cross sections to angular coefficients",
    )
    parser.add_argument(
        "--systematicType",
        choices=["log_normal", "normal"],
        default="log_normal",
        help="probability density for systematic variations",
    )
    parser.add_argument(
        "--clipSystVariations",
        type=float,
        default=0.0,
        help="If >0, clip log_normal systematic variations so each bin's up/down "
        "factor stays within [1/x, x] (e.g. 10 => [0.1x, 10x]). Tames spurious "
        "huge variations in statistically-empty bins (e.g. Ztautau cancellation "
        "residuals). 0 disables (default). Keep looser than any genuine lnN "
        "(e.g. the 2x photon-induced norm) so real uncertainties are untouched.",
    )
    parser.add_argument(
        "--zeroSystLowNeff",
        type=float,
        default=0.0,
        help="If >0, zero every systematic's logk in any (bin, process) whose "
        "effective sample size n_eff = sumw^2/sumw2 is below this threshold "
        "(units of effective events; n_eff is scale-invariant). Such bins are "
        "mixed-sign NLO-weight cancellation residuals where logk is noise and "
        "nom*exp(logk) blows up. Keeps the nominal, removes only the meaningless "
        "systematic lever. 1.0 ('fewer than one effective event') is the "
        "recommended value. 0 disables (default). Cleaner than --clipSystVariations "
        "(the card itself comes out clean for debug/plot tools).",
    )
    parser.add_argument(
        "--zeroSystLowNeffProcs",
        nargs="+",
        default=None,
        metavar="PROCESS",
        help="Restrict --zeroSystLowNeff to these process names. Default: all "
        "processes (safe: only statistically-empty bins are touched, and "
        "signal/Zmumu have none).",
    )
    parser.add_argument(
        "--presel",
        nargs=3,
        action="append",
        default=[],
        metavar=("AXIS", "LOW", "HIGH"),
        help="Apply a strict preselection on a non-fit axis before downstream projections."
        " Repeat as '--presel AXIS LOW HIGH'."
        " LOW and HIGH must be pure real integers for bin indices or pure imaginary numbers for axis values."
        " The command fails if a requested axis is missing from any loaded histogram."
        " Use AXIS:sum LOW HIGH to slice [LOW, HIGH] and then sum over the axis (removing it from the histogram).",
    )
    parser.add_argument(
        "--noTheoryCorrsViaHelicities",
        action="store_true",
        help="Don't use theory correction histograms produced via smoothing through helicities. "
        "Affects the PDF, alpha_S, quark-mass and MiNNLO muR/muF uncertainties: with this flag they "
        "are taken from the raw MiNNLO event weights instead of the helicity-decomposed (ByHelicity) hists. "
        "Shorthand for '--theoryCorrsViaHelicities' with no argument.",
    )
    parser.add_argument(
        "--theoryCorrsViaHelicities",
        type=str,
        nargs="*",
        choices=rabbit_theory_helper.TheoryHelper.from_hels_sources,
        default=rabbit_theory_helper.TheoryHelper.from_hels_sources,
        help="Uncertainties to take from the theory correction histograms produced via smoothing "
        "through helicities (ByHelicity hists), the others are taken from the raw MiNNLO event weights. "
        "By default all of them are, but older histmaker outputs only have some of the ByHelicity hists, "
        "e.g. only qcdScaleByHelicity, in which case use '--theoryCorrsViaHelicities QCDscale'.",
    )
    parser.add_argument(
        "--breitwignerWMassWeights",
        action="store_true",
        help="Use the Breit-Wigner mass weights for mW.",
    )
    parser = make_subparsers(parser, argv=argv)

    return parser


_INSITU_SS_PT_COARSE_EDGES = np.array(
    [26.0, 28.0, 30.0, 32.0, 35.0, 38.0, 42.0, 45.0, 50.0, 65.0], dtype=np.float64
)


def _insitu_phase_space_volume(axes):
    """Product of bin widths for kinematic axes and 1/size for charge axis if present."""
    vol = np.ones([a.size for a in axes], dtype=np.float64)
    for i, a in enumerate(axes):
        if a.name == "charge":
            w = np.full(a.size, 1.0 / a.size, dtype=np.float64)
        else:
            w = np.diff(a.edges).astype(np.float64)
        shape = [1] * len(axes)
        shape[i] = a.size
        vol *= w.reshape(shape)
    return vol


def _insitu_ss_rebin(h, cat):
    """Rebin a same-sign fail-region histogram to its validated 1q control-region grid."""
    if cat == "failIso":
        if "eta" in h.axes.name:
            h = hh.rebinHist(h, "eta", np.linspace(-2.4, 2.4, 9))
        if "pt" in h.axes.name:
            h = hh.rebinHist(h, "pt", _INSITU_SS_PT_COARSE_EDGES)
    elif cat == "failHLT":
        if "pt" in h.axes.name:
            h = hh.rebinHist(h, "pt", _INSITU_SS_PT_COARSE_EDGES)
        if "charge" in h.axes.name:
            h = hh.rebinHist(h, "charge", np.array([-2.0, 2.0]))
    elif cat == "failID":
        if "charge" in h.axes.name:
            h = hh.rebinHist(h, "charge", np.array([-2.0, 2.0]))
    return h


def _insitu_fail_hist_name(hist_args, category, is_ss):
    """Resolve the histogram prefix without changing the shared OS/SS category."""
    if is_ss:
        if hist_args.get("insituMassBins") is not None:
            return f"ss_{category}"
        if "dileptonSameSign" in hist_args and not hist_args["dileptonSameSign"]:
            raise ValueError(
                "--insituSSFile points to OS-only histograms. Use a combined "
                "--insituMassBins file or a --dileptonSameSign both file."
            )
    return category


def _add_insitu_mass_fake(writer, dg, category, channel):
    """Seed a flat continuum in the physically allowed OS bins, with no SS prior."""
    if dg.dataName not in dg.groups or not dg.groups[dg.dataName].members:
        raise ValueError(
            "--insituMassFit needs the data sample containing the mass-bin volumes"
        )
    data = dg.groups[dg.dataName]
    # Only one copy of the geometry is needed, even with multiple data eras.
    volume = dg.results[data.members[0].name]["output"][category + "_massVolume"].get()
    original_edges = volume.axes["mll"].edges.copy()
    if dg.globalAction:
        volume = dg.globalAction(volume)
    if dg.rebinOp:
        volume = dg.rebinOp(volume)
    # An originally forbidden interval must not gain weight through a
    # merged bin. Change the edges at production when testing another grid.
    if "mll" not in volume.axes.name or not np.array_equal(
        volume.axes["mll"].edges, original_edges
    ):
        raise ValueError(
            "Keep the original mll bins for --insituMassFit. Set edges with --insituMassBins."
        )
    volume = volume.project(*dg.fit_axes)
    axes = writer.channels[channel]["axes"]
    if tuple(volume.axes) != tuple(axes) or not volume.values().sum() > 0:
        raise ValueError(f"Invalid or empty mass-fit phase space in {category}")
    seed = max(1.0, 0.01 * data.hists[category].values().sum())
    fake = hist.Hist(*axes, storage=hist.storage.Weight())
    fake.values()[...] = volume.values() * (seed / volume.values().sum())
    writer.add_process(fake, "Fake", channel, signal=False)
    logger.info(
        f"OS continuum in {category}, initial yield {seed:.2f}. Fit with "
        f"--paramModel wremnants.postprocessing.insitu_mass.InsituMassModel {channel} {category}"
    )


def setup(
    writer,
    args,
    inputFile,
    inputBaseName,
    inputLumiScale,
    fitvar,
    stat_only=False,
    genvar=None,
    channel="ch0",
    fitresult_data=None,
    unfolding_scalemap=None,
    base_group=None,
    unfolding_with_flow=False,
    insitu_os_channel=None,
):
    is_insitu_ss = insitu_os_channel is not None
    isUnfolding = args.analysisMode == "unfolding"
    isTheoryAgnostic = args.analysisMode in [
        "theoryAgnosticNormVar",
        "theoryAgnosticPolVar",
    ]
    isTheoryAgnosticPolVar = args.analysisMode == "theoryAgnosticPolVar"
    isPoiAsNoi = (isUnfolding or isTheoryAgnostic) and args.poiAsNoi

    decorr_syst_var = None
    if len(args.decorrSystByVar) >= 2:
        decorr_syst_var = args.decorrSystByVar[0]
        if decorr_syst_var not in fitvar:
            raise ValueError(
                f"Inconsistent variable {decorr_syst_var} passed to --decorrSystByVar: fit variables are {fitvar}"
            )
    elif len(args.decorrSystByVar) == 1:
        raise ValueError(
            "Option --decorrSystByVar requires at least two arguments, the first one is the name of the decorrelation variable"
        )

    # NOTE: args.filterProcGroups and args.excludeProcGroups should in principle not be used together
    #       (because filtering is equivalent to exclude something), however the exclusion is also meant to skip
    #       processes which are defined in the original process dictionary but are not supposed to be (always) run on
    if args.addQCDMC or "QCD" in args.filterProcGroups:
        logger.warning("Adding QCD MC to list of processes for the fit setup")
    elif "QCD" not in args.excludeProcGroups:
        logger.warning(
            "Automatic removal of QCD MC from list of processes. Use --filterProcGroups 'QCD' or --addQCDMC to keep it"
        )
        args.excludeProcGroups.append("QCD")
    filterGroup = list(args.filterProcGroups) if args.filterProcGroups else None
    excludeGroup = list(args.excludeProcGroups) if args.excludeProcGroups else []
    if args.muonInsituEfficiency and args.insituSSFile is not None:
        if inputBaseName == "nominal":
            excludeGroup.append("NonpromptTop")
        elif inputBaseName in ("failIso", "failHLT"):
            excludeGroup.extend(["W", "Wmunu", "Wtaunu"])
        elif inputBaseName == "failID":
            excludeGroup.extend(["W", "Wmunu", "Wtaunu", "NonpromptTop"])
        if is_insitu_ss:
            excludeGroup.extend(["Z", "Zmumu", "Ztautau", "ZmumuLowMass"])
    excludeGroup = list(dict.fromkeys(excludeGroup)) if excludeGroup else None

    logger.debug(f"Filtering these groups of processes: {filterGroup}")
    logger.debug(f"Excluding these groups of processes: {excludeGroup}")

    xnorm = any(
        inputBaseName.startswith(x) for x in ["gen", "xnorm", "prefsr", "postfsr"]
    )
    # the fits where the muon component of W (Z) is the signal and the tau one a
    # background keep them as separate groups instead of the merged W (Z)
    splitSignalGroups = bool(
        xnorm
        or isUnfolding
        or isTheoryAgnostic
        or "xsec" in args.noi
        or args.helicityFitTheoryUnc
        or args.addTauToSignal
        or args.addBSMProcess
        or args.addBSMMixing is not None
    )
    datagroups = Datagroups(
        inputFile,
        excludeGroups=excludeGroup,
        filterGroups=filterGroup,
        xnorm=xnorm,
        splitGroups=["W", "Z"] if splitSignalGroups else False,
    )
    # The OS mass continuum includes nonprompt top. SS instead retains its
    # separate templates in failIso and failHLT.
    if (
        args.muonInsituEfficiency
        and (args.insituMassFit or inputBaseName not in ("failIso", "failHLT"))
        and "TopVV" in datagroups.groups
        and "NonpromptTop" in (datagroups.groups["TopVV"].components or {})
    ):
        topvv = datagroups.groups["TopVV"]
        drop_names = set(topvv.components.pop("NonpromptTop"))
        drop_members = [m for m in topvv.members if m.name in drop_names]
        if drop_members:
            topvv.deleteMembers(drop_members)

    bsm_signals = []
    if args.addBSMProcess:
        rabbit_helpers.add_bsm_process(datagroups, args.addBSMProcess)
        bsm_signals.append(args.addBSMProcess)

    datagroups.fit_axes = fitvar
    datagroups.channel = channel
    # MC-stat fold templates (two-half / k-fold de-biasing in rabbit), not for the
    # masked gen-level channels
    datagroups.mcStatFolds = 0 if datagroups.xnorm else args.mcStatFolds

    # older histmakers stored the open ended ABCD regions in the overflow bins, which
    # can not be used in the fit, turn them into explicit bins with an infinite outer edge
    flow_to_explicit_bins_axes = [
        x for x in (args.flowToExplicitBins or []) if x in fitvar
    ]
    if flow_to_explicit_bins_axes:
        logger.debug(
            f"Flow bins of fit axes {flow_to_explicit_bins_axes} will be turned into explicit bins (if there are any)"
        )
    datagroups.flowToExplicitBinsAxes = flow_to_explicit_bins_axes
    if args.noSymmetrize is None:
        datagroups.force_asymmetric = False
        datagroups.force_asymmetric_patterns = None
    else:
        datagroups.force_asymmetric = True
        datagroups.force_asymmetric_patterns = (
            [re.compile(p) for p in args.noSymmetrize] if args.noSymmetrize else None
        )

    # --scaleParams: list of (compiled regex, factor) pairs applied at
    # add_systematic time. Mirrors the --noSymmetrize wiring.
    scale_params_pairs = []
    if args.scaleParams:
        for s in args.scaleParams:
            if "=" not in s:
                raise ValueError(
                    f"--scaleParams entries must be of form REGEX=FACTOR; got '{s}'"
                )
            regex_str, factor_str = s.rsplit("=", 1)
            try:
                factor = float(factor_str)
            except ValueError:
                raise ValueError(
                    f"--scaleParams FACTOR must be a float; got '{factor_str}' in '{s}'"
                )
            scale_params_pairs.append((re.compile(regex_str), factor))
        logger.info(
            f"--scaleParams: {len(scale_params_pairs)} pattern(s) registered: "
            + ", ".join(f"'{p.pattern}'×{f}" for p, f in scale_params_pairs)
        )
    datagroups.scale_params_patterns = scale_params_pairs

    # --noConstrainParams: list of compiled regexes applied at
    # add_systematic time. Mirrors --scaleParams.
    no_constraint_patterns = []
    if args.noConstrainParams:
        no_constraint_patterns = [re.compile(p) for p in args.noConstrainParams]
        logger.info(
            f"--noConstrainParams: {len(no_constraint_patterns)} pattern(s) "
            f"registered: "
            + ", ".join(f"'{p.pattern}'" for p in no_constraint_patterns)
        )
    datagroups.no_constraint_patterns = no_constraint_patterns

    preselection_specs = _build_preselection_specs(args.presel, fitvar)
    hist_base = inputBaseName
    if args.muonInsituEfficiency and inputBaseName in ("failIso", "failHLT", "failID"):
        hist_args = datagroups.getMetaInfo()["args"]
        hist_base = _insitu_fail_hist_name(hist_args, inputBaseName, is_insitu_ss)
        combined = hist_args.get("insituMassBins") is not None
        if args.insituMassFit and (not combined or "mll" not in fitvar):
            raise ValueError(
                "--insituMassFit needs --insituMassBins input and mll in every fail --fitvar"
            )
        if args.insituMassFit:
            if not {"eta", "pt"}.issubset(fitvar):
                raise ValueError(
                    f"--insituMassFit needs eta and pt in the {inputBaseName} --fitvar"
                )
            if inputBaseName != "failID" and not {
                "recoUT_quantile",
                "recoUT",
            }.intersection(fitvar):
                raise ValueError(
                    f"--insituMassFit needs a recoil axis in the {inputBaseName} --fitvar"
                )
        if combined and not args.realData and fitresult_data is None:
            logger.warning(
                "The MC sum stored as data_obs omits the analytic Fake component. "
                "Use --realData for observations or generate Asimov data in Rabbit."
            )
        if combined and not args.insituMassFit and not args.insituSSFile:
            raise ValueError(
                "Choose --insituSSFile or --insituMassFit for prompt-only fail templates"
            )
        if args.insituSSFile and "mll" in fitvar:
            raise ValueError(
                "Omit mll from the fail --fitvar when using the SS transfer"
            )
        if combined and "mll" not in fitvar:
            # Integrate signed weights and sumw2 before the SS rebin and any
            # per-bin clipping. Apply a requested mass cut before projecting.
            mass_specs = tuple(
                s for s in preselection_specs if s[0].split(":")[0] == "mll"
            )
            if mass_specs:
                datagroups.setGlobalAction(
                    lambda h: apply_preselection(h, specs=mass_specs)
                )
                preselection_specs = [
                    s for s in preselection_specs if s not in mass_specs
                ]
            datagroups.setGlobalAction(
                lambda h: h[{"mll": hist.sum}] if "mll" in h.axes.name else h
            )

    if is_insitu_ss:
        datagroups.setGlobalAction(
            lambda h, _cat=inputBaseName: _insitu_ss_rebin(h, _cat)
        )

    if preselection_specs:
        datagroups.setGlobalAction(
            lambda h: apply_preselection(h, specs=tuple(preselection_specs))
        )

    if args.angularCoeffs:
        datagroups.setGlobalAction(
            lambda h: helicity_utils.helicity_xsec_to_angular_coeffs(
                h, helicity_axis_name="helicitygen"
            )
        )

    fitvar_axlim = _build_fitvar_axlim(args.axlim, fitvar)
    if fitvar_axlim or args.rebin or args.absval:
        datagroups.set_rebin_action(
            fitvar,
            fitvar_axlim,
            args.rebin,
            args.absval,
            args.rebinBeforeSelection,
            rename=False,
        )

    wmass = datagroups.mode[0] == "w"
    wlike = "wlike" in datagroups.mode
    lowPU = "lowpu" in datagroups.mode
    # Detect lowpu dilepton
    dilepton = "dilepton" in datagroups.mode or any(
        x in ["ptll", "mll"] for x in fitvar
    )
    genfit = datagroups.mode == "vgen"

    if genfit:
        hasw = any("W" in x for x in args.filterProcGroups)
        hasz = any("Z" in x for x in args.filterProcGroups)
        if hasw and hasz:
            raise ValueError("Only W or Z processes are permitted in the gen fit")
        wmass = hasw

    massConstraintMode = args.massConstraintModeW if wmass else args.massConstraintModeZ

    if massConstraintMode == "automatic":
        constrainMass = (
            "xsec" in args.noi
            or (dilepton and not "mll" in fitvar)
            or genfit
            or (wmass and "wmass" not in args.noi)
        )
    else:
        constrainMass = True if massConstraintMode == "constrained" else False
    logger.debug(f"constrainMass = {constrainMass}")

    if base_group is None:
        if wmass:
            base_group = "Wenu" if datagroups.flavor == "e" else "Wmunu"
        else:
            base_group = "Zee" if datagroups.flavor == "ee" else "Zmumu"

    if isUnfolding and base_group == "Zmumu":
        # The Z fiducial region starts at 60 GeV. Use the >50 GeV sample for
        # both the response and its out-of-acceptance contribution. The lower
        # mass slices are split between ZmumuLowMass and Zmumu.
        datagroups.excludeGroups(["ZmumuLowMass"])
        signal = datagroups.groups[base_group]
        signal.deleteMembers(
            [m for m in signal.members if m.name.startswith("Zmumu10to50")]
        )

    if args.addTauToSignal:
        # add tau signal processes to signal group
        datagroups.groups[base_group].addMembers(
            datagroups.groups[base_group.replace("mu", "tau")].members
        )
        datagroups.deleteGroup(base_group.replace("mu", "tau"))

    if "xsec" in args.noi:
        datagroups.unconstrainedProcesses.append(base_group)
    if args.logNormalFake < 0.0:
        datagroups.unconstrainedProcesses.append(datagroups.fakeName)

    if (
        lowPU
        and not datagroups.xnorm
        and ((args.fakeEstimation != "simple") or (args.fakeSmoothingMode != "binned"))
    ):
        logger.error(
            f"When running lowPU mode, fakeEstimation should be set to 'simple' and fakeSmoothingMode set to 'binned'."
        )

    if dilepton and "run" in fitvar:
        # in case fit is split by runs/ cumulated lumi
        # run axis only exists for data, add it for MC, and scale the MC according to the luminosity fractions
        run_edges = binning.run_edges
        run_edges_lumi = binning.run_edges_lumi
        lumis = np.diff(run_edges_lumi) / run_edges_lumi[-1]

        datagroups.setGlobalAction(
            lambda h: (
                h
                if "run" in h.axes.name
                else hh.scaleHist(
                    hh.addGenericAxis(
                        h,
                        hist.axis.Variable(run_edges + 0.5, name="run"),
                        add_trailing=False,
                    ),
                    lumis[(slice(None),) + (np.newaxis,) * len(h.axes)],
                )
            )
        )

    if datagroups.xnorm:
        datagroups.select_xnorm_groups([base_group, *bsm_signals], inputBaseName)

    if datagroups.xnorm or isUnfolding or isPoiAsNoi:
        datagroups.setGenAxes(
            sum_gen_axes=[a for a in datagroups.gen_axes_names if a not in fitvar],
            base_group=base_group,
            histToReadAxes=args.unfoldingLevel if isUnfolding else inputBaseName,
        )

    if isPoiAsNoi:
        poi_axes = datagroups.gen_axes_names if genvar is None else genvar
        # remove specified gen axes from set of gen axes in datagroups so that those are integrated over
        datagroups.setGenAxes(
            sum_gen_axes=[a for a in datagroups.gen_axes_names if a not in poi_axes],
            base_group=base_group,
            histToReadAxes=args.unfoldingLevel if isUnfolding else inputBaseName,
        )
        # FIXME: temporary customization of signal and out-of-acceptance process names for theory agnostic with POI as NOI
        # There might be a better way to do it more homogeneously with the rest.
        if isTheoryAgnostic:
            constrainMass = False
            hasSeparateOutOfAcceptanceSignal = False
            for g in datagroups.groups.keys():
                logger.debug(f"{g}: {[m.name for m in datagroups.groups[g].members]}")
            # check if the out-of-acceptance signal process exists as an independent process
            if any(
                m.name.endswith("OOA") for m in datagroups.groups[base_group].members
            ):
                hasSeparateOutOfAcceptanceSignal = True
                if wmass:
                    # out of acceptance contribution
                    datagroups.copyGroup(
                        base_group,
                        f"{base_group}OOA",
                        member_filter=lambda x: x.name.endswith("OOA"),
                    )
                    datagroups.groups[base_group].deleteMembers(
                        [
                            m
                            for m in datagroups.groups[base_group].members
                            if m.name.endswith("OOA")
                        ]
                    )
                else:
                    # out of acceptance contribution
                    datagroups.copyGroup(
                        base_group,
                        f"{base_group}OOA",
                        member_filter=lambda x: x.name.endswith("OOA"),
                    )
                    datagroups.groups[base_group].deleteMembers(
                        [
                            m
                            for m in datagroups.groups[base_group].members
                            if m.name.endswith("OOA")
                        ]
                    )
            if (
                any(x.endswith("OOA") for x in args.excludeProcGroups)
                and hasSeparateOutOfAcceptanceSignal
            ):
                datagroups.deleteGroup(
                    f"{base_group}OOA"
                )  # remove out of acceptance signal
        else:
            constrainMass = True
    elif isUnfolding or isTheoryAgnostic:
        constrainMass = False if isTheoryAgnostic else True
        datagroups.sum_gen_axes = [
            n for n in datagroups.sum_gen_axes if n not in fitvar
        ]

        datagroups.defineSignalBinsUnfolding(
            base_group,
            base_group[0],
            member_filter=lambda x: not x.name.endswith("OOA"),
            fitvar=fitvar,
            histToReadAxes=args.unfoldingLevel,
            disable_flow_fit_axes=not (datagroups.xnorm and unfolding_with_flow),
        )

        # out of acceptance contribution
        to_del = [
            m
            for m in datagroups.groups[base_group].members
            if not m.name.endswith("OOA")
        ]
        if len(datagroups.groups[base_group].members) == len(to_del):
            datagroups.deleteGroup(base_group)
        else:
            datagroups.groups[base_group].deleteMembers(to_del)

    if args.qcdProcessName:
        datagroups.fakeName = args.qcdProcessName

    if wmass and not datagroups.xnorm:
        abcdExplicitAxisEdges = {}
        if len(args.ABCDedgesByAxis):
            for item in args.ABCDedgesByAxis:
                ax_name, ax_edges = item.split("=")
                abcdExplicitAxisEdges[ax_name] = [float(x) for x in ax_edges.split(",")]

        datagroups.fakerate_axes = args.fakerateAxes
        # datagroups.fakeTransferAxis = args.fakeTransferAxis if args.fakeTransferAxis in args.fakerateAxes else ""
        # datagroups.fakeTransferCorrFileName = args.fakeTransferCorrFileName
        histselector_kwargs = dict(
            mode=args.fakeEstimation,
            smoothing_mode=args.fakeSmoothingMode,
            smoothingOrderSpectrum=args.fakeSmoothingOrder,
            smoothingPolynomialSpectrum=args.fakeSmoothingPolynomial,
            mcCorr=args.fakeMCCorr,
            integrate_x="mt" not in fitvar,
            forceGlobalScaleFakes=args.forceGlobalScaleFakes,
            abcdExplicitAxisEdges=abcdExplicitAxisEdges,
            fakeTransferAxis=(
                args.fakeTransferAxis
                if args.fakeTransferAxis in args.fakerateAxes
                else ""
            ),
            fakeTransferCorrFileName=args.fakeTransferCorrFileName,
            histAxesRemovedBeforeFakes=(
                [str(x[0].split(":")[0]) for x in args.presel] if args.presel else []
            ),
        )
        if should_store_smoothing_params(args, fitvar):
            # The fakes are filled with a flat template ('none' histselector) and the
            # ABCD relation is solved in the fit itself. Derive the polynomial
            # coefficients of the extended ABCD regions here and ship them along with
            # the templates, so the rabbit param model can start the fit from them.
            # This needs the corresponding fake selector, the one for the fit is set
            # again right after. Only for the fake group, the other groups must keep
            # their full ABCD axes (the 'none' mode doesn't set any selector for them).
            datagroups.set_histselectors(
                [datagroups.fakeName],
                inputBaseName,
                mode="extended1D",
                smoothing_mode="full",
                smoothingOrderSpectrum=args.fakeSmoothingOrder,
                smoothingPolynomialSpectrum=args.fakeSmoothingPolynomial,
                mcCorr=None,
                integrate_x=True,
                forceGlobalScaleFakes=False,
                abcdExplicitAxisEdges=abcdExplicitAxisEdges,
                fakeTransferAxis="",
                fakeTransferCorrFileName=None,
                histAxesRemovedBeforeFakes=[],
            )
            smoothing_params = compute_extended_abcd_initial_params(
                datagroups.groups[datagroups.fakeName].histselector,
                datagroups,
                inputBaseName,
            )
            aux_name = auxiliary.initial_params_name(
                "SmoothExtendedABCDIsoMT", datagroups.fakeName, channel
            )
            logger.info(f"Store initial parameters as auxiliary data '{aux_name}'")
            writer.add_auxiliary(aux_name, smoothing_params)

        datagroups.set_histselectors(
            datagroups.getNames(), inputBaseName, **histselector_kwargs
        )

    logger.debug(f"Making datacards with these processes: {datagroups.getProcesses()}")

    era = datagroups.args_from_metadata("era")

    datagroups.nominalName = hist_base
    label = "W" if wmass else "Z"
    datagroups.setCustomSystGroupMapping(
        {
            "theoryTNP": f".*resum.*|.*TNP.*|mass.*{label}.*",
            "resumTheory": f".*scetlib.*|.*resum.*|.*TNP.*|mass.*{label}.*",
            "allTheory": f".*scetlib.*|pdf.*|.*QCD.*|.*resum.*|.*TNP.*|mass.*{label}.*",
            "ptTheory": f".*QCD.*|.*resum.*|.*TNP.*|mass.*{label}.*",
        }
    )
    datagroups.setCustomSystForCard(
        args.excludeNuisances,
        args.keepNuisances,
        args.absorbNuisancesInCovariance,
        args.keepExplicitNuisances,
    )

    datagroups.lumiScale = inputLumiScale
    datagroups.lumiScaleVarianceLinearly = args.lumiScaleVarianceLinearly

    if not isTheoryAgnostic:
        logger.info(f"datagroups.allMCProcesses(): {datagroups.allMCProcesses()}")

    passSystToFakes = (
        wmass
        and args.fakeEstimation not in ["none"]
        and not (datagroups.xnorm or args.skipSignalSystOnFakes)
        and datagroups.fakeName != "QCD"
        and (excludeGroup != None and datagroups.fakeName not in excludeGroup)
        and (filterGroup is None or datagroups.fakeName in filterGroup)
    )

    dibosonMatch = ["WW", "WZ", "ZZ"]
    WMatch = [
        "W"
    ]  # TODO: the name of out-of-acceptance might be changed at some point, maybe to WmunuOutAcc, so W will match it as well (and can exclude it using "OutAcc" if needed)
    ZMatch = ["Z"]
    signalMatch = WMatch if wmass else ZMatch
    nonSignalMatch = ZMatch if wmass else WMatch

    # Where W is not the signal it is a plain background and has no
    # theory-correction histograms in dilepton/wlike outputs, so exclude it
    # from V-sample process groups targeted by theory systematics.
    bkgWMatch = [] if wmass else ["Wmunu", "Wtaunu"]

    wlike_vetoValidation = wlike and datagroups.args_from_metadata("validateVetoSF")
    datagroups.addProcessGroup(
        "single_v_samples",
        startsWith=[*WMatch, *ZMatch],
        excludeMatch=[*dibosonMatch, *bkgWMatch],
    )
    # TODO consistently treat low mass drell yan as signal across full analysis
    datagroups.addProcessGroup(
        "z_samples",
        startsWith=ZMatch,
        excludeMatch=dibosonMatch,
    )
    # low-mass DY (2 < m < 10 GeV): no QCD theory corrections and its own MiNNLO scale
    # uncertainties by helicity, uncorrelated with the Z ones (rabbit_theory_helper)
    if any(p.startswith("ZmumuLowMass") for p in datagroups.processNames()):
        datagroups.addProcessGroup("z_lowmass_samples", startsWith=["ZmumuLowMass"])
    if wmass:
        datagroups.addProcessGroup(
            "w_samples",
            startsWith=WMatch,
            excludeMatch=dibosonMatch,
        )
        datagroups.addProcessGroup("wtau_samples", startsWith=["Wtaunu"])
        if not datagroups.xnorm:
            datagroups.addProcessGroup(
                "single_v_nonsig_samples",
                startsWith=ZMatch,
                excludeMatch=dibosonMatch,
            )

    datagroups.addProcessGroup(
        "single_vmu_samples",
        startsWith=[*WMatch, *ZMatch],
        excludeMatch=[*dibosonMatch, "tau", *bkgWMatch],
    )
    datagroups.addProcessGroup(
        "signal_samples", startsWith=signalMatch, excludeMatch=[*dibosonMatch, "tau"]
    )
    datagroups.addProcessGroup(
        "signal_samples_inctau",
        startsWith=signalMatch,
        excludeMatch=dibosonMatch,
    )
    datagroups.addProcessGroup(
        "nonsignal_samples_inctau",
        startsWith=nonSignalMatch,
        excludeMatch=[*dibosonMatch, *bkgWMatch],
    )
    datagroups.addProcessGroup(
        "MCnoQCD",
        excludeMatch=["QCD", "Data", "Fake"],
    )
    procsWithoutLumiNorm = ["QCD", "Data", "Fake"] + args.procsWithoutLumiNorm
    datagroups.addProcessGroup(
        "MCwithLumiNorm",
        excludeMatch=procsWithoutLumiNorm,
    )
    # FIXME/FOLLOWUP: the following groups may actually not exclude the OOA when it is not defined as an independent process with specific name
    datagroups.addProcessGroup(
        "signal_samples_noOutAcc",
        startsWith=signalMatch,
        excludeMatch=[*dibosonMatch, "tau", "OOA"],
    )
    datagroups.addProcessGroup(
        "nonsignal_samples_noOutAcc",
        startsWith=nonSignalMatch,
        excludeMatch=[*dibosonMatch, "tau", "OOA", *bkgWMatch],
    )
    datagroups.addProcessGroup(
        "signal_samples_inctau_noOutAcc",
        startsWith=signalMatch,
        excludeMatch=[*dibosonMatch, "OOA"],
    )
    datagroups.addProcessGroup(
        "nonsignal_samples_inctau_noOutAcc",
        startsWith=nonSignalMatch,
        excludeMatch=[*dibosonMatch, "OOA", *bkgWMatch],
    )

    if not (isTheoryAgnostic or isUnfolding):
        logger.info(f"All MC processes {datagroups.procGroups['MCnoQCD']}")
        logger.info(f"Single V samples: {datagroups.procGroups['single_v_samples']}")
        if wmass and not datagroups.xnorm:
            logger.info(
                f"Single V no signal samples: {datagroups.procGroups['single_v_nonsig_samples']}"
            )
        logger.info(f"Signal samples: {datagroups.procGroups['signal_samples']}")

    signal_samples_forMass = ["signal_samples_inctau"]

    def groupsWithHist(histname, anyMember=False):
        # groups for which every member has the histogram, so that histmaker outputs
        # produced before a process (or an option) was added keep working.
        # With anyMember, groups for which at least one member has it, e.g. the W-like
        # Zmumu group where only Zmumu and not Zmumu10to50 is calibrated; the other
        # members fall back to the nominal histogram, i.e. no variation
        check = any if anyMember else all
        return [
            g
            for g in datagroups.procGroups["MCnoQCD"]
            if len(datagroups.processMembers(g))
            and check(
                histname in datagroups.results.get(m.name, {}).get("output", {})
                for m in datagroups.processMembers(g)
            )
        ]

    datagroups.writer = writer

    for pseudodata in args.pseudoDataFakes:
        if pseudodata in ["closure", "truthMC"]:
            pseudodataGroups = Datagroups(
                args.pseudoDataFile if args.pseudoDataFile else inputFile,
                filterGroups=["QCD"],
            )
            pseudodataGroups.fakerate_axes = args.fakerateAxes
            pseudodataGroups.flowToExplicitBinsAxes = flow_to_explicit_bins_axes
            pseudodataGroups.copyGroup("QCD", "QCDTruth")
            if pseudodata == "truthMC":
                pseudodataGroups.deleteGroup("QCD")
            pseudodataGroups.set_histselectors(
                pseudodataGroups.getNames(),
                inputBaseName,
                fake_processes=[
                    "QCD",
                ],
                **histselector_kwargs,
            )
        else:
            pseudodataGroups = Datagroups(
                args.pseudoDataFile if args.pseudoDataFile else inputFile,
                excludeGroups=excludeGroup,
                filterGroups=filterGroup,
            )
            pseudodataGroups.fakerate_axes = args.fakerateAxes
            pseudodataGroups.flowToExplicitBinsAxes = flow_to_explicit_bins_axes

        datagroups.addPseudodataHistogramFakes(pseudodata, pseudodataGroups)

    if args.pseudoData and not datagroups.xnorm:
        if args.pseudoDataFitInputFile:
            import rabbit.debugdata

            indata = rabbit.debugdata.FitInputData(args.pseudoDataFitInputFile)
            debugdata = rabbit.debugdata.FitDebugData(indata)
            datagroups.addPseudodataHistogramsFitInput(
                debugdata,
                args.pseudoData,
                args.pseudoDataFitInputChannel,
                args.pseudoDataFitInputDownUp,
            )
        else:
            if args.pseudoDataFile:
                # FIXME: should make sure to apply the same customizations as for the nominal datagroups so far
                pseudodataGroups = Datagroups(
                    args.pseudoDataFile,
                    excludeGroups=excludeGroup,
                    filterGroups=filterGroup,
                )
                pseudodataGroups.flowToExplicitBinsAxes = flow_to_explicit_bins_axes

                if wmass and not datagroups.xnorm:
                    pseudodataGroups.fakerate_axes = args.fakerateAxes
                    pseudodataGroups.set_histselectors(
                        pseudodataGroups.getNames(),
                        inputBaseName,
                        **histselector_kwargs,
                    )
            else:
                pseudodataGroups = datagroups

            datagroups.addPseudodataHistograms(
                pseudodataGroups,
                args.pseudoData,
                args.pseudoDataAxes,
                args.pseudoDataIdxs,
                args.pseudoDataProcsRegexp,
            )

    if datagroups.xnorm and isUnfolding and unfolding_with_flow:
        masked_flow_axes = ["ptGen", "ptVGen"]
        if "_full" in datagroups.channel:
            masked_flow_axes.extend(["absEtaGen", "absYVGen"])
    else:
        masked_flow_axes = []

    if args.correlateSignalMCstat and datagroups.xnorm:
        if args.mcStatFolds:
            raise NotImplementedError(
                "--mcStatFolds is not supported with --correlateSignalMCstat"
            )
        rabbit_helpers.add_nominal_with_correlated_BinByBinStat(
            datagroups,
            wmass,
            base_name=inputBaseName,
            masked=datagroups.xnorm and fitresult_data is None,
            masked_flow_axes=masked_flow_axes,
        )
    else:
        if isUnfolding:
            bin_by_bin_stat_scale = 1.0
        elif wmass:
            bin_by_bin_stat_scale = args.binByBinStatScaleForMW
        elif dilepton:
            bin_by_bin_stat_scale = args.binByBinStatScaleForDilepton
        else:
            bin_by_bin_stat_scale = 1.0

        datagroups.addNominalHistograms(
            real_data=args.realData,
            bin_by_bin_stat_scale=bin_by_bin_stat_scale,
            fitresult_data=fitresult_data,
            masked=datagroups.xnorm and fitresult_data is None,
            masked_flow_axes=masked_flow_axes,
        )

    if stat_only and isUnfolding and not isPoiAsNoi:
        # At least one nuisance parameter is needed to run combine impacts (e.g. needed for unfolding postprocessing chain)
        # TODO: fix Rabbit to run w/o nuisances
        datagroups.addNormSystematic(
            name="dummy",
            processes=["MCnoQCD"],
            norm=1.0001,
        )

    if args.normalize:
        name = f"normalization_{datagroups.channel}"
        datagroups.writer.add_norm_systematic(
            name,
            datagroups.predictedProcesses(),
            datagroups.channel,
            uncertainty=1.01,
            noi=False,
            constrained=False,
            groups="Normalization",
            add_to_data_covariance=datagroups.isAbsorbedNuisance(name),
        )

    decorwidth = args.decorMassWidth or any(x in args.noi for x in ["wwidth", "zwidth"])
    if (
        not (stat_only and constrainMass)
        and args.massVariation != 0
        and not is_insitu_ss
    ):
        massVariation = 2.1 if (not wmass and constrainMass) else args.massVariation
        rabbit_helpers.add_V_mass_uncertainty(
            datagroups,
            signal_samples_forMass,
            args,
            passSystToFakes=passSystToFakes,
            label=label,
            massVariation=massVariation,
            constrainMass=constrainMass,
            decorwidth=decorwidth,
        )

    if args.muonInsituEfficiency and not stat_only:
        # in-situ ID/HLT/Iso efficiency Chebyshev coefficients as unconstrained
        # nuisances; names are channel independent so they correlate across the
        # 4 category channels (the cross-category in-situ constraint)
        rabbit_helpers.add_muon_insitu_efficiency_systs(
            datagroups, hist_base, passSystToFakes=passSystToFakes
        )

    add_theory_uncertainties = (
        not stat_only and not args.noTheoryUnc and not is_insitu_ss
    )

    # this appears within doStatOnly because technically these nuisances should be part of it
    if isPoiAsNoi:
        if isTheoryAgnostic:
            theoryAgnostic_helper = rabbit_theoryAgnostic_helper.TheoryAgnosticHelper(
                datagroups, externalArgs=args
            )
            if isTheoryAgnosticPolVar:
                theoryAgnostic_helper.configure_polVar(
                    label,
                    passSystToFakes,
                    hasSeparateOutOfAcceptanceSignal,
                )
            else:
                theoryAgnostic_helper.configure_normVar(
                    label,
                    passSystToFakes,
                    poi_axes,
                )
            theoryAgnostic_helper.add_theoryAgnostic_uncertainty()

        elif isUnfolding:
            signal_groups = datagroups.expandProcesses("signal_samples")
            if len(signal_groups) != 1:
                raise NotImplementedError(
                    f"noi variations currently only works for 1 signal group but got {len(signal_groups)}"
                )
            rabbit_helpers.add_noi_unfolding_variations(
                datagroups,
                label,
                passSystToFakes,
                poi_axes,
                prior_norm=args.priorNormXsec,
                scale_norm=args.scaleNormXsecHistYields,
                gen_level=args.unfoldingLevel,
                fitresult=unfolding_scalemap,
                constrained=signal_groups[0] in args.constrainNOIs,
            )

    if args.muRmuFPolVar and not isTheoryAgnosticPolVar:
        muRmuFPolVar_helper = rabbit_theoryAgnostic_helper.TheoryAgnosticHelper(
            datagroups, externalArgs=args
        )
        muRmuFPolVar_helper.configure_polVar(
            label,
            passSystToFakes,
            False,
        )
        muRmuFPolVar_helper.add_theoryAgnostic_uncertainty()

    if args.correlateSignalMCstat and datagroups.xnorm and args.fitresult is None:
        # use variations from reco histogram and apply them to xnorm
        source = (
            "nominal",
            f"{inputBaseName.replace('_full','')}_yieldsUnfolding_theory_weight",
        )
        # need to find the reco variables that correspond to the reco fit, reco fit must be done with variables in same order as gen bins
        gen2reco = {
            "qGen": "charge",
            "ptGen": "pt",
            "absEtaGen": "eta",
            "qVGen": "charge",
            "ptVGen": "ptll",
            "absYVGen": "yll",
        }
        recovar = [gen2reco[v] for v in fitvar]

        rabbit_helpers.add_explicit_BinByBinStat(
            datagroups,
            recovar,
            samples="signal_samples",
            wmass=wmass,
            source=source,
            label=label,
        )

    if args.addBSMMixing is not None and wmass:
        # add BSM sample as variation on top of SM W
        rabbit_helpers.add_bsm_mixing(
            datagroups,
            inputBaseName,
            args.addBSMMixing[0],
            mixing=float(args.addBSMMixing[1]),
            passSystToFakes=passSystToFakes,
        )

    if ("zwidth" in args.noi and not wmass) or (
        not datagroups.xnorm and add_theory_uncertainties
    ):
        # Variation from EW fit (mostly driven by alphas unc.)
        datagroups.addSystematic(
            "widthWeightZ",
            name="WidthZ0p8MeV",
            processes=["single_v_nonsig_samples"] if wmass else signal_samples_forMass,
            skipEntries=theory_utils.widthWeightNames(
                proc="Z", exclude=(2.49333, 2.49493)
            ),
            groups=["ZmassAndWidth" if wmass else "widthZ", "theory"],
            mirror=False,
            noi="zwidth" in args.noi if not wmass else False,
            noConstraint="zwidth" in args.noi if not wmass else False,
            systAxes=["width"],
            systNameReplace=[["2p49333GeV", "Down"], ["2p49493GeV", "Up"]],
            passToFakes=passSystToFakes,
        )

    # TODO: move closer to W mass uncertainty?
    if wmass and ("wwidth" in args.noi or add_theory_uncertainties):
        rabbit_helpers.add_W_width_uncertainty(
            datagroups,
            signal_samples_forMass,
            args,
            passSystToFakes=passSystToFakes,
            label=label,
        )

    if "sin2thetaW" in args.noi or add_theory_uncertainties:
        datagroups.addSystematic(
            "sin2thetaWeightZ",
            name=f"Sin2thetaZ0p00003",
            processes=["z_samples"],
            action=lambda h: h[
                {"sin2theta": ["sin2thetaZ0p23151", "sin2thetaZ0p23157"]}
            ],
            group=f"sin2thetaZ",
            mirror=False,
            noi="sin2thetaW" in args.noi,
            noConstraint="sin2thetaW" in args.noi,
            systAxes=["sin2theta"],
            outNames=[f"sin2thetaZDown", f"sin2thetaZUp"],
            passToFakes=passSystToFakes,
        )

    if "alphaS" in args.noi or add_theory_uncertainties:
        theorySystSamples = ["signal_samples_inctau"]
        if wmass:
            if args.helicityFitTheoryUnc:
                theorySystSamples = ["wtau_samples"]
            theorySystSamples.append("single_v_nonsig_samples")
        elif wlike:
            if args.helicityFitTheoryUnc:
                theorySystSamples = []
        if datagroups.xnorm:
            theorySystSamples = ["signal_samples"]

        theory_helper = rabbit_theory_helper.TheoryHelper(
            label, datagroups, args, hasNonsigSamples=(wmass and not datagroups.xnorm)
        )
        theory_helper.configure(
            resumUnc=args.resumUnc,
            transitionUnc=not args.noTransitionUnc,
            propagate_to_fakes=passSystToFakes
            and not args.noQCDscaleFakes
            and not datagroups.xnorm,
            np_model=args.npUnc,
            tnp_scale=args.scaleTNP,
            mirror_tnp=False,
            pdf_from_corr=not args.pdfUncFromWeights,
            as_from_corr=not args.asUncFromWeights,
            scale_pdf_unc=args.scalePdf,
            scale_np_lambda4=args.scaleNPLambda4,
            samples=theorySystSamples,
            minnlo_unc=args.minnloScaleUnc,
            minnlo_scale=args.scaleMinnloScale,
            from_hels=(
                [] if args.noTheoryCorrsViaHelicities else args.theoryCorrsViaHelicities
            ),
            theory_symmetrize=args.symmetrizeTheoryUnc,
            pdf_symmetrize=args.symmetrizePdfUnc,
            helicity_fit_unc=args.helicityFitTheoryUnc,
        )

        theory_helper.add_pdf_alphas_variation(
            noi="alphaS" in args.noi,
            decorr_axes=args.fitAlphasDecorr,
            decorr_axlim=args.decorrAxlim,
            decorr_rebin=args.decorrRebin,
            decorr_absval=args.decorrAbsval,
        )
        if add_theory_uncertainties:
            theory_helper.add_all_theory_unc()

    if stat_only:
        # print a card with only mass weights
        logger.info(
            "Using option --doStatOnly: the card was created with only mass nuisance parameter"
        )
        return datagroups

    if add_theory_uncertainties:
        if wmass and not datagroups.xnorm:
            if args.massConstraintModeZ == "automatic":
                constrainMassZ = True
            else:
                constrainMassZ = (
                    True if args.massConstraintModeZ == "constrained" else False
                )

            massVariationZ = 2.1 if constrainMassZ else args.massVariation

            # FIXME/TODO:
            # does it make sense to define Z mass as unconstrained in the W fit?
            # maybe for a simultaenous W and Z mass fit?
            datagroups.addSystematic(
                f"massWeightZ",
                processes=["single_v_nonsig_samples"],
                groups=["ZmassAndWidth", "theory"],
                skipEntries=theory_utils.massWeightNames(
                    proc="Z", exclude=massVariationZ
                ),
                mirror=False,
                noi=not constrainMassZ,
                noConstraint=not constrainMassZ,
                systAxes=["massShift"],
                passToFakes=passSystToFakes,
            )

        if inputBaseName == "prefsr":
            # ISR only for pre-FSR
            rabbit_helpers.add_electroweak_uncertainty(
                datagroups,
                [*args.isrUnc],
                samples="single_v_samples",
                flavor=datagroups.flavor,
                passSystToFakes=passSystToFakes,
            )
        else:
            rabbit_helpers.add_electroweak_uncertainty(
                datagroups,
                [*args.ewUnc, *args.fsrUnc, *args.isrUnc],
                samples="single_v_samples",
                flavor=datagroups.flavor,
                passSystToFakes=passSystToFakes,
            )

        rabbit_helpers.add_mb_fo_uncertainty(
            datagroups,
            processes=["z_samples"],
            passSystToFakes=passSystToFakes,
        )

    if datagroups.xnorm or genfit:
        return datagroups

    # Below: experimental uncertainties

    # lumiUncertainty of 0 means unconstrained, with the automatic uncertainty as the size of the variation
    lumi_unconstrained = args.lumiUncertainty == 0
    lumi_uncertainty = (
        datagroups.lumi_uncertainty
        if args.lumiUncertainty is None or lumi_unconstrained
        else args.lumiUncertainty
    )

    if wmass:
        # mirror hist in linear scale, this was done in the old definition of luminosity uncertainty from a histogram
        if "lumi" in args.decorrSystByVar and decorr_syst_var in fitvar:
            datagroups.addSystematic(
                name="lumi",
                processes=["MCwithLumiNorm"],
                groups=[f"luminosity", "experiment", "expNoCalib"],
                passToFakes=passSystToFakes,
                baseName="lumi_",
                systAxes=[f"{decorr_syst_var}_", "downUpVar"],
                labelsByAxis=[decorr_syst_var, "downUpVar"],
                actionRequiresNomi=True,
                action=rabbit_helpers.decorrelateByAxes,
                actionArgs=dict(
                    axesToDecorrNames=[decorr_syst_var],
                    newDecorrAxesNames=[f"{decorr_syst_var}_"],
                ),
                preOp=scale_hist_up_down,
                preOpArgs={"scale": lumi_uncertainty},
                noConstraint=lumi_unconstrained,
            )
        else:
            datagroups.addSystematic(
                name="lumi",
                processes=["MCwithLumiNorm"],
                groups=[f"luminosity", "experiment", "expNoCalib"],
                passToFakes=passSystToFakes,
                outNames=["lumiDown", "lumiUp"],
                systAxes=["downUpVar"],
                labelsByAxis=["downUpVar"],
                preOp=scale_hist_up_down,
                preOpArgs={"scale": lumi_uncertainty},
                noConstraint=lumi_unconstrained,
            )
    else:
        datagroups.addNormSystematic(
            name="lumi",
            processes=["MCwithLumiNorm"],
            groups=[f"luminosity", "experiment", "expNoCalib"],
            passToFakes=passSystToFakes,
            norm=lumi_uncertainty,
            noConstraint=lumi_unconstrained,
        )

    # add norm variations for decorrelated variable bins on each process
    if "decornorm" in args.decorrSystByVar and decorr_syst_var in fitvar:
        datagroups.addSystematic(
            name=f"{decorr_syst_var}DecorrNorm",
            processes=["MCnoQCD"],
            groups=[
                f"{decorr_syst_var}DecorrNorm",
                "experiment",
                "expNoLumi",
                "expNoCalib",
            ],
            passToFakes=passSystToFakes,
            baseName=f"{decorr_syst_var}DecorrNorm_",
            systAxes=[f"{decorr_syst_var}_", "downUpVar"],
            labelsByAxis=[decorr_syst_var, "downUpVar"],
            actionRequiresNomi=True,
            action=rabbit_helpers.decorrelateByAxes,
            actionArgs=dict(
                axesToDecorrNames=[decorr_syst_var],
                newDecorrAxesNames=[f"{decorr_syst_var}_"],
            ),
            preOp=scale_hist_up_down,
            preOpArgs={"scale": 1.05},
        )

    # lowPU does not include PhotonInduced as a process. skip it:
    for proc, norm in (
        ("PhotonInducedQG", args.logNormalPhotonInducedQG),
        ("PhotonInducedGG", args.logNormalPhotonInducedGG),
    ):
        if not lowPU and norm != 0 and datagroups.hasProcess(proc):
            datagroups.addNormSystematic(
                name=f"CMS_{proc}",
                processes=[proc],
                groups=[f"CMS_background", "experiment", "expNoLumi", "expNoCalib"],
                passToFakes=passSystToFakes,
                norm=norm,
            )
    # the components of the merged group Quarkonia (or the groups, if it is split)
    for proc in ("Upsilon1S", "Upsilon2S", "Upsilon3S", "JPsi", "Psi2S"):
        if not lowPU and args.logNormalQuarkonia != 0 and datagroups.hasProcess(proc):
            datagroups.addNormSystematic(
                name=f"CMS_{proc}",
                processes=[proc],
                groups=[
                    "CMS_background",
                    "CMS_Quarkonia",
                    "experiment",
                    "expNoLumi",
                    "expNoCalib",
                ],
                passToFakes=passSystToFakes,
                norm=args.logNormalQuarkonia,
            )
    for proc, norm in (
        ("Wmunu", args.logNormalWmunu),
        ("Wtaunu", args.logNormalWtaunu),
    ):
        if norm != 0 and datagroups.hasProcess(proc):
            datagroups.addNormSystematic(
                name=f"CMS_{proc}",
                processes=[proc],
                groups=[
                    "CMS_background",
                    *(["experiment", "expNoLumi", "expNoCalib"] if norm > 0 else []),
                ],
                passToFakes=passSystToFakes,
                noi=norm < 0,
                noConstraint=norm < 0,
                norm=abs(norm),
            )
    if wmass:
        if (
            args.logNormalFake > 0.0
            and datagroups.fakeName in datagroups.groups.keys()
            and args.fakeEstimation != "none"
        ):
            # In the simultaneous (extended)ABCD fit (OnesSelector) the
            # per-region polynomial coefficients are unconstrained, so a global
            # log-normal on the fake process is fully degenerate with shifting
            # each region's T_0 and carries no information.
            if "fakenorm" in args.decorrSystByVar and decorr_syst_var in fitvar:
                datagroups.addSystematic(
                    name=f"{datagroups.fakeName}Param0",
                    processes=[datagroups.fakeName],
                    groups=[
                        f"{datagroups.fakeName}Param0",
                        "Fake",
                        "experiment",
                        "expNoLumi",
                        "expNoCalib",
                    ],
                    passToFakes=False,
                    baseName=f"{datagroups.fakeName}Param0_",
                    systAxes=[f"{decorr_syst_var}_", "downUpVar"],
                    labelsByAxis=[decorr_syst_var, "downUpVar"],
                    actionRequiresNomi=True,
                    action=rabbit_helpers.decorrelateByAxes,
                    actionArgs=dict(
                        axesToDecorrNames=[decorr_syst_var],
                        newDecorrAxesNames=[f"{decorr_syst_var}_"],
                    ),
                    preOp=scale_hist_up_down,
                    preOpArgs={"scale": args.logNormalFake},
                )
            else:
                datagroups.addNormSystematic(
                    name=f"{datagroups.fakeName}Param0",
                    processes=[datagroups.fakeName],
                    groups=[
                        f"{datagroups.fakeName}Param0",
                        "Fake",
                        "experiment",
                        "expNoLumi",
                        "expNoCalib",
                    ],
                    passToFakes=False,
                    norm=args.logNormalFake,
                )

    # Shared cross-section normalizations for Top and Diboson across W and Z
    # channels (correlated in a W+Z combination).
    top_xsec_procs = [p for p in ("Top", "NonpromptTop") if datagroups.hasProcess(p)]
    if top_xsec_procs:
        datagroups.addNormSystematic(
            name="CMS_Top",
            processes=top_xsec_procs,
            groups=[f"CMS_background", "experiment", "expNoLumi", "expNoCalib"],
            passToFakes=passSystToFakes,
            norm=1.06,
        )
    top_pt_procs = [
        p
        for p in ("Top", "NonpromptTop")
        if p in groupsWithHist(common.hist_name(hist_base, syst="topPtNNLO"))
    ]
    if top_pt_procs:
        # the top pt reweighting is applied in the histmaker, its size is taken as
        # the uncertainty (mirrored), as recommended by the TOP PAG
        datagroups.addSystematic(
            "topPtNNLO",
            processes=top_pt_procs,
            mirror=True,
            groups=[
                "CMS_background",
                "experiment",
                "expNoLumi",
                "expNoCalib",
            ],
            systAxes=[],
            passToFakes=passSystToFakes,
        )
    # Physics-informed Top theory systematics (uncorrelated TT/ST for muR, muF, ISR;
    # correlated between TT and ST for FSR and b-fragmentation)
    top_theory_groups = ["CMS_background", "experiment", "expNoLumi", "expNoCalib"]
    for syst_name, out_names in [
        (
            "topQcdScaleTT",
            ["topMuRTTDown", "topMuRTTUp", "topMuFTTDown", "topMuFTTUp"],
        ),
        (
            "topQcdScaleST",
            ["topMuRSTDown", "topMuRSTUp", "topMuFSTDown", "topMuFSTUp"],
        ),
    ]:
        procs_s = [
            p
            for p in ("Top", "NonpromptTop")
            if p in groupsWithHist(common.hist_name(hist_base, syst=syst_name))
        ]
        if procs_s:
            datagroups.addSystematic(
                syst_name,
                processes=procs_s,
                groups=top_theory_groups,
                outNames=out_names,
                systAxes=["scaleVar", "downUpVar"],
                passToFakes=passSystToFakes,
            )
    for syst_name in ("topPSISRTT", "topPSISRST", "topPSFSR"):
        procs_s = [
            p
            for p in ("Top", "NonpromptTop")
            if p in groupsWithHist(common.hist_name(hist_base, syst=syst_name))
        ]
        if procs_s:
            datagroups.addSystematic(
                syst_name,
                processes=procs_s,
                mirror=True,
                groups=top_theory_groups,
                systAxes=[],
                passToFakes=passSystToFakes,
            )
    top_bfrag_procs = [
        p
        for p in ("Top", "NonpromptTop")
        if p in groupsWithHist(common.hist_name(hist_base, syst="topBFrag"))
    ]
    if top_bfrag_procs:
        datagroups.addSystematic(
            "topBFrag",
            processes=top_bfrag_procs,
            groups=top_theory_groups,
            outNames=["topBFragDown", "topBFragUp"],
            systAxes=["downUpVar"],
            passToFakes=passSystToFakes,
        )
    if datagroups.hasProcess("Diboson"):
        datagroups.addNormSystematic(
            name="CMS_VV",
            processes=["Diboson"],
            groups=[f"CMS_background", "experiment", "expNoLumi", "expNoCalib"],
            passToFakes=passSystToFakes,
            norm=1.16,
        )
    if "Other" in datagroups.groups:
        datagroups.addNormSystematic(
            name="CMS_background",
            processes=["Other"],
            groups=[f"CMS_background", "experiment", "expNoLumi", "expNoCalib"],
            norm=1.15,
        )

    # Per-channel background normalizations in the dimuon channels, uncorrelated
    # between channels, on top of the shared CMS_Top / CMS_VV cross-section
    # uncertainties above. Covers nonprompt muon modeling in W and Top (where
    # one leg is a fake/heavy-flavor muon in the fail categories).
    if datagroups.hasProcess("NonpromptTop"):
        top_np_procs = ["NonpromptTop"]
    elif args.insituMassFit or (
        args.insituSSFile is not None and inputBaseName == "failID"
    ):
        top_np_procs = []
    else:
        top_np_procs = ["Top"]
    per_channel_bkg = [
        ("W", ["Wmunu", "Wtaunu"]),
        ("Top", top_np_procs),
        ("VV", ["Diboson"]),
    ]
    is_masked_channel = channel.endswith("_masked") or datagroups.xnorm
    if not wmass and not is_masked_channel:
        norms = None
        is_explicit_per_channel_triples = False
        if args.logNormalBkgPerChannel is not None and len(args.logNormalBkgPerChannel):
            norms = list(args.logNormalBkgPerChannel)
            ngrp = len(per_channel_bkg)
            if len(norms) == 1:
                norms = norms * ngrp
            elif len(norms) > ngrp:
                is_explicit_per_channel_triples = True
                if len(norms) % ngrp:
                    raise ValueError(
                        "--logNormalBkgPerChannel takes 1, "
                        f"{ngrp} (W, Top, VV) or a multiple of {ngrp} values "
                        f"(one triple per channel), got {len(norms)}"
                    )
                # Both signs use the normalization for their OS category.
                m = re.fullmatch(r"ch(\d+)", insitu_os_channel or channel)
                if m is None:
                    raise ValueError(
                        "--logNormalBkgPerChannel with one triple per channel "
                        f"needs channel names of the form 'chN', got '{channel}'"
                    )
                ich = int(m.group(1))
                if (ich + 1) * ngrp > len(norms):
                    raise ValueError(
                        f"--logNormalBkgPerChannel has {len(norms) // ngrp} "
                        f"triples but channel '{channel}' needs at least {ich + 1}"
                    )
                norms = norms[ich * ngrp : (ich + 1) * ngrp]
            elif len(norms) != ngrp:
                raise ValueError(
                    "--logNormalBkgPerChannel takes 1 or "
                    f"{ngrp} values (W, Top, VV), got {len(norms)}"
                )
        elif args.muonInsituEfficiency:
            # Conservative +/-50% per-channel normalization on nonprompt MC
            # backgrounds (W in all dimuon channels, Top in the fail categories;
            # Diboson is covered by the shared 16% CMS_VV uncertainty).
            if inputBaseName in ("failIso", "failHLT", "failID"):
                norms = [1.50, 1.50, 1.0]
            else:
                norms = [1.50, 1.0, 1.0]

        if norms is not None:
            # Name by selection category (nominal/failIso/failHLT/failID) so OS
            # and SS channels of the same category share W/Top normalization
            # nuisances; keep channel index when explicit per-channel triples
            # were passed or inputBaseName is not one of the standard categories.
            cat_tag = (
                inputBaseName
                if (
                    not is_explicit_per_channel_triples
                    and inputBaseName in ("nominal", "failIso", "failHLT", "failID")
                )
                else (insitu_os_channel or channel)
            )
            for (syst_name, procs), norm in zip(per_channel_bkg, norms):
                present = [p for p in procs if datagroups.hasProcess(p)]
                if not present or norm == 0 or abs(norm) == 1.0:
                    continue
                datagroups.addNormSystematic(
                    name=f"CMS_{syst_name}_{cat_tag}",
                    processes=present,
                    groups=[
                        "CMS_background",
                        "CMS_background_perChannel",
                        "experiment",
                        "expNoLumi",
                        "expNoCalib",
                    ],
                    passToFakes=passSystToFakes,
                    noi=norm < 0,
                    noConstraint=norm < 0,
                    norm=abs(norm),
                )
        elif not args.logNormalWmunu and not args.logNormalWtaunu:
            if any(datagroups.hasProcess(w) for w in ("Wmunu", "Wtaunu")):
                logger.warning(
                    "W is a background in this channel and has no normalization "
                    "uncertainty; pass --logNormalBkgPerChannel or --logNormalWmunu / --logNormalWtaunu"
                )

    if (
        (datagroups.fakeName != "QCD" and args.qcdProcessName != "QCD")
        and datagroups.fakeName in datagroups.groups.keys()
        and not datagroups.xnorm
        and args.fakeEstimation not in ["none"]
        and (
            args.fakeSmoothingMode != "binned"
            or (args.fakeEstimation in ["extrapolate"] and "mt" in fitvar)
        )
    ):

        fakeselector = datagroups.groups[datagroups.fakeName].histselector

        syst_axes = (
            [f"_{x}" for x in args.fakerateAxes if x != "pt"]
            if (
                args.fakeSmoothingMode != "binned"
                or args.fakeEstimation not in ["extrapolate"]
            )
            else [f"_{x}" for x in args.fakerateAxes]
        )
        info = dict(
            histname=inputBaseName,
            processes=datagroups.fakeName,
            noConstraint=False,
            mirror=False,
            scale=1,
            applySelection=False,  # don't apply selection, all regions will be needed for the action
            action=fakeselector.get_hist,
            systAxes=syst_axes + ["_param", "downUpVar"],
        )
        if args.fakeSmoothingMode in ["hybrid", "full"]:
            subgroup = f"{datagroups.fakeName}Smoothing"
            datagroups.addSystematic(
                **info,
                name=subgroup,
                baseName=subgroup,
                groups=[subgroup, "Fake", "experiment", "expNoLumi", "expNoCalib"],
                actionArgs=dict(variations_smoothing=True),
            )

        if args.fakeSmoothingMode in ["fakerate", "hybrid"]:
            subgroup = f"{datagroups.fakeName}Rate"
            datagroups.addSystematic(
                **info,
                name=subgroup,
                baseName=subgroup,
                groups=[subgroup, "Fake", "experiment", "expNoLumi", "expNoCalib"],
                actionArgs=dict(variations_frf=True),
            )

        if (
            args.fakeEstimation
            in [
                "extended2D",
            ]
            and args.fakeSmoothingMode != "full"
        ):
            subgroup = f"{datagroups.fakeName}Shape"
            datagroups.addSystematic(
                **info,
                name=subgroup,
                baseName=subgroup,
                groups=[subgroup, "Fake", "experiment", "expNoLumi", "expNoCalib"],
                actionArgs=dict(variations_scf=True),
            )

        if args.fakeSmoothingMode in ["hybrid", "full"] and args.fakeSmoothingOrder > 0:
            # add systematic of explicit parameter variation
            fakeSmoothingOrder = args.fakeSmoothingOrder

            def fake_nonclosure(
                h,
                *args,
                axesToDecorrNames=None,
                param_idx=1,
                variation_size=0.5,
                normalize=False,
                fakeselector=None,
                **kwargs,
            ):
                # enforce expectation for optional arguments, extra positional arguments are rejected
                if args:
                    raise TypeError(f"Unexpected positional arguments: {args}")
                # apply variation by adding parameter value (assumes log space, e.g. in full smoothing)
                fakeselector.spectrum_regressor.external_params = np.zeros(
                    fakeSmoothingOrder + 1
                )
                fakeselector.spectrum_regressor.external_params[param_idx] = (
                    variation_size
                )
                hvar = fakeselector.get_hist(h, *args, **kwargs)
                # reset external parameters
                fakeselector.spectrum_regressor.external_params = None

                hnom = fakeselector.get_hist(h, *args, **kwargs)

                if normalize:
                    # normalize variation histogram to have the same integral as nominal
                    hScale = hh.divideHists(
                        hnom[{"pt": hist.sum}], hvar[{"pt": hist.sum}]
                    )
                    hvar = hh.multiplyHists(hvar, hScale)

                if len(axesToDecorrNames) == 0:
                    # inclusive
                    hvar = hist.Hist(
                        *hvar.axes,
                        hist.axis.Integer(
                            0, 1, name="var", underflow=False, overflow=False
                        ),
                        storage=hist.storage.Double(),
                        data=hvar.values(flow=True)[..., np.newaxis],
                    )
                else:
                    hvar = rabbit_helpers.decorrelateByAxes(
                        hvar, hnom, axesToDecorrNames
                    )

                return hvar

            fakeParamDecorrAxes = (
                [datagroups.fakeTransferAxis]
                if (datagroups.fakeTransferAxis != "" and "utAngleSign" in fitvar)
                else []
            )
            for axesToDecorrNames in [
                fakeParamDecorrAxes,
            ]:
                for idx, mag in [
                    (1, 0.1),
                    (2, 0.1),
                ]:
                    subgroup = f"{datagroups.fakeName}Param{idx}"
                    datagroups.addSystematic(
                        inputBaseName,
                        groups=[
                            subgroup,
                            "Fake",
                            "experiment",
                            "expNoLumi",
                            "expNoCalib",
                        ],
                        name=subgroup
                        + (
                            f"_{'_'.join(axesToDecorrNames)}"
                            if len(axesToDecorrNames)
                            else ""
                        ),
                        baseName=subgroup,
                        processes=datagroups.fakeName,
                        noConstraint=False,
                        mirror=True,
                        scale=1,
                        applySelection=False,  # don't apply selection, external parameters need to be added
                        action=fake_nonclosure,
                        actionArgs=dict(
                            axesToDecorrNames=axesToDecorrNames,
                            param_idx=idx,
                            variation_size=mag,
                            fakeselector=fakeselector,
                        ),
                        systAxes=(
                            ["var"]
                            if len(axesToDecorrNames) == 0
                            else [f"{n}_decorr" for n in axesToDecorrNames]
                        ),
                    )

            # must skip this part when fitting only utPlus with '--presel utAngleSign 1 2' or '--presel utAngleSign 0 1'
            if "utAngleSign" in fitvar and (
                not args.presel
                or not any(sel[0] == "utAngleSign" for sel in args.presel)
            ):

                datagroups.addSystematic(
                    inputBaseName,
                    groups=[subgroup, "Fake", "experiment", "expNoCalib", "expNoLumi"],
                    name=f"{datagroups.fakeName}EtaClos_eta",
                    baseName=f"{datagroups.fakeName}EtaClos",
                    processes=datagroups.fakeName,
                    noConstraint=False,
                    mirror=True,
                    scale=1,
                    applySelection=False,  # don't apply selection, external parameters need to be added
                    action=fake_nonclosure_byAxis,
                    actionArgs=dict(
                        axesToDecorrNames=["eta"],
                        variation_size=0.1,
                        keepConstantAxisBin={"utAngleSign": 1},
                        fakeselector=fakeselector,
                    ),
                    systAxes=["eta_decorr"],
                )

                ## TODO: move the following systematics in an imported file, once this is finalized
                datagroups.addSystematic(
                    inputBaseName,
                    groups=[subgroup, "Fake", "experiment", "expNoCalib", "expNoLumi"],
                    name=f"{datagroups.fakeName}TransferFactorStat",
                    baseName=f"{datagroups.fakeName}TransferFactorStat",
                    processes=datagroups.fakeName,
                    noConstraint=False,
                    mirror=False,
                    scale=1,
                    applySelection=False,  # don't apply selection, external parameters need to be added
                    action=fake_transferFactor_ptSyst,
                    actionArgs=dict(
                        altHistName="fakeCorr_altStat",
                        varIdxs=[0],
                        correctionFile=f"{common.data_dir}/fakesWmass/{args.fakeTransferCorrFileName}.pkl.lz4",
                        fakeselector=fakeselector,
                        fakeTransferAxis=datagroups.fakeTransferAxis,
                    ),
                    systAxes=["varTF", "downUpVar"],
                    labelsByAxis=["varTF", "downUpVar"],
                )

                # syst for transfer factor difference between control and signal regions from MC
                datagroups.addSystematic(
                    inputBaseName,
                    groups=[subgroup, "Fake", "experiment", "expNoCalib", "expNoLumi"],
                    name=f"{datagroups.fakeName}TransferFactorClosQCDsignal",
                    baseName=f"{datagroups.fakeName}TransferFactorClosQCDsignal",
                    processes=datagroups.fakeName,
                    noConstraint=False,
                    mirror=False,
                    scale=1,
                    applySelection=False,  # don't apply selection, external parameters need to be added
                    action=fake_transferFactor_ptSyst,
                    actionArgs=dict(
                        altHistName="fakeCorr_closQCDsignal",
                        varIdxs=[],
                        correctionFile=f"{common.data_dir}/fakesWmass/{args.fakeTransferCorrFileName}.pkl.lz4",
                        fakeselector=fakeselector,
                        fakeTransferAxis=datagroups.fakeTransferAxis,
                    ),
                    systAxes=["downUpVar"],
                    labelsByAxis=["downUpVar"],
                )

    if (
        args.fakeEstimation == "none"
        and datagroups.fakeName in datagroups.groups.keys()
        and not datagroups.xnorm
    ):
        # OnesSelector path: rabbit's per-region polynomial provides the shape;
        # vary the k-th Chebyshev coefficient by reweighting the signal-region
        # slice of the flat-ones template by exp(mag * T_k(pt_norm)).
        onesselector = datagroups.groups[datagroups.fakeName].histselector

        def fake_nonclosure_ones(
            h,
            *args,
            param_idx=1,
            variation_size=0.1,
            order=2,
            fakeselector=None,
            **kwargs,
        ):
            if args:
                raise TypeError(f"Unexpected positional arguments: {args}")
            params = np.zeros(order + 1)
            params[param_idx] = variation_size
            fakeselector.external_params = params
            hvar = fakeselector.get_hist(h, **kwargs)
            fakeselector.external_params = None
            hvar = hist.Hist(
                *hvar.axes,
                hist.axis.Integer(0, 1, name="var", underflow=False, overflow=False),
                storage=hist.storage.Double(),
                data=hvar.values(flow=True)[..., np.newaxis],
            )
            return hvar

        # idx=0: signal-region norm uncertainty (T_0 = 1), magnitude = log(1.05)
        # to match the historical 5% log-normal on the fake process.
        for idx, mag in [(0, np.log(1.05)), (1, 0.1), (2, 0.1)]:
            subgroup = f"{datagroups.fakeName}Param{idx}"
            datagroups.addSystematic(
                inputBaseName,
                groups=[
                    subgroup,
                    "Fake",
                    "experiment",
                    "expNoLumi",
                    "expNoCalib",
                ],
                name=subgroup,
                baseName=subgroup,
                processes=datagroups.fakeName,
                noConstraint=False,
                mirror=True,
                scale=1,
                applySelection=False,
                action=fake_nonclosure_ones,
                actionArgs=dict(
                    param_idx=idx,
                    variation_size=mag,
                    fakeselector=onesselector,
                ),
                systAxes=["var"],
            )

    if not args.noEfficiencyUnc:

        if not lowPU:

            chargeDependentSteps = common.muonEfficiency_chargeDependentSteps
            effTypesNoUt = ["reco", "tracking", "idip"]
            effTypesNoIso = [*effTypesNoUt, "trigger"]
            effStatTypes = [x for x in effTypesNoIso]
            if args.binnedScaleFactors or not args.isoEfficiencySmoothing:
                effStatTypes.extend(["iso"])
            else:
                effStatTypes.extend(["iso_effData", "iso_effMC"])
            allEffTnP = [f"effStatTnP_sf_{eff}" for eff in effStatTypes] + [
                "effSystTnP"
            ]
            effTypesUt = [x for x in effStatTypes if x not in effTypesNoUt]
            effSystTypes = [*effTypesNoIso, "iso"]
            if args.muonInsituEfficiency:
                # ID/HLT/Iso are determined in-situ; only the reco/tracking
                # external efficiency uncertainties are propagated here
                effStatTypes = ["reco", "tracking"]
                effSystTypes = ["reco", "tracking"]
                effTypesUt = []
                allEffTnP = [f"effStatTnP_sf_{eff}" for eff in effStatTypes] + [
                    "effSystTnP"
                ]
            effCommonGroups = [
                "muon_eff_all",
                "experiment",
                "expNoLumi",
                "expNoCalib",
            ]
            for name in allEffTnP:
                if "Syst" in name:
                    if args.muonInsituEfficiency:
                        # reco/tracking-only effSyst working-point axis
                        axes = ["reco-tracking", "n_syst_variations"]
                        axlabels = ["WPSYST", "_etaDecorr"]
                        nameReplace = [
                            ("WPSYST0", "reco"),
                            ("WPSYST1", "tracking"),
                            ("effSystTnP", "effSyst"),
                            ("etaDecorr0", "fullyCorr"),
                        ]
                    else:
                        axes = ["reco-tracking-idip-trigger-iso", "n_syst_variations"]
                        axlabels = ["WPSYST", "_etaDecorr"]
                        nameReplace = [
                            ("WPSYST0", "reco"),
                            ("WPSYST1", "tracking"),
                            ("WPSYST2", "idip"),
                            ("WPSYST3", "trigger"),
                            ("WPSYST4", "iso"),
                            ("effSystTnP", "effSyst"),
                            ("etaDecorr0", "fullyCorr"),
                        ]
                    mirror = True
                    groupName = "muon_eff_syst"
                    scale = args.effSystScale
                    splitGroupDict = {
                        f"{groupName}_{x}": f".*effSyst.*{x}"
                        for x in list(effSystTypes)
                    }
                    actionSF = None
                    effActionArgs = {}
                    if any(
                        x in args.decorrSystByVar
                        for x in ["effi", "effisyst", "effisystTrigIso"]
                    ):
                        if (
                            "effisystTrigIso" in args.decorrSystByVar
                            and "utAngleSign" in fitvar
                            and decorr_syst_var == "utAngleSign"
                        ):
                            # if "utAngleSign" in fitvar and decorr_syst_var == "utAngleSign":
                            # then decorrelate only for trigger and iso
                            # This also includes an additional inflation by sqrt(2) for trigger/isolation
                            #
                            logger.warning(
                                "'utAngleSign' is a fit axis, effSyst will be decorrelated by it"
                            )
                            logger.warning(
                                "but only for trigger/isolation steps (others are kept correlated)"
                            )
                            logger.warning(
                                "with an additional scaling of their magnitude by sqrt(2)"
                            )
                            # reco-tracking-idip
                            datagroups.addSystematic(
                                name,
                                mirror=mirror,
                                groups=[groupName, *effCommonGroups],
                                splitGroup={
                                    f"{groupName}_{x}": f".*effSyst.*{x}"
                                    for x in list(effTypesNoUt)
                                },
                                systAxes=axes,
                                labelsByAxis=axlabels,
                                baseName=name + "_",
                                processes=["MCnoQCD"],
                                passToFakes=passSystToFakes,
                                systNameReplace=nameReplace,
                                scale=scale,
                                skipEntries=[
                                    {"reco-tracking-idip-trigger-iso": [3, 4]}
                                ],
                            )
                            # trigger-isolation
                            datagroups.addSystematic(
                                name,
                                mirror=mirror,
                                groups=[groupName, *effCommonGroups],
                                splitGroup={
                                    f"{groupName}_{x}": f".*effSyst.*{x}"
                                    for x in list(effTypesUt)
                                },
                                systAxes=[*axes, f"{decorr_syst_var}_"],
                                labelsByAxis=[*axlabels, decorr_syst_var],
                                actionRequiresNomi=True,
                                action=rabbit_helpers.decorrelateByAxes,
                                actionArgs=dict(
                                    axesToDecorrNames=[decorr_syst_var],
                                    newDecorrAxesNames=[f"{decorr_syst_var}_"],
                                ),
                                baseName=name + "_",
                                processes=["MCnoQCD"],
                                passToFakes=passSystToFakes,
                                systNameReplace=nameReplace,
                                scale=scale * np.sqrt(2),
                                skipEntries=[
                                    {"reco-tracking-idip-trigger-iso": [0, 1, 2]}
                                ],
                            )
                        else:
                            axes = [
                                "reco-tracking-idip-trigger-iso",
                                "n_syst_variations",
                                f"{decorr_syst_var}_",
                            ]
                            axlabels = ["WPSYST", "_etaDecorr", decorr_syst_var]
                            actionSF = rabbit_helpers.decorrelateByAxes
                            effActionArgs = dict(
                                axesToDecorrNames=[decorr_syst_var],
                                newDecorrAxesNames=[f"{decorr_syst_var}_"],
                            )
                            datagroups.addSystematic(
                                name,
                                mirror=mirror,
                                groups=[groupName, *effCommonGroups],
                                splitGroup=splitGroupDict,
                                systAxes=axes,
                                labelsByAxis=axlabels,
                                actionRequiresNomi=True,
                                action=actionSF,
                                actionArgs=effActionArgs,
                                baseName=name + "_",
                                processes=["MCnoQCD"],
                                passToFakes=passSystToFakes,
                                systNameReplace=nameReplace,
                                scale=scale,
                            )
                    else:
                        datagroups.addSystematic(
                            name,
                            mirror=mirror,
                            groups=[groupName, *effCommonGroups],
                            splitGroup=splitGroupDict,
                            systAxes=axes,
                            labelsByAxis=axlabels,
                            baseName=name + "_",
                            processes=["MCnoQCD"],
                            passToFakes=passSystToFakes,
                            systNameReplace=nameReplace,
                            scale=scale,
                        )
                else:
                    nameReplace = (
                        []
                        if any(x in name for x in chargeDependentSteps)
                        else [("q0", "qall")]
                    )  # for iso change the tag id with another sensible label
                    mirror = True
                    if args.binnedScaleFactors:
                        axes = ["SF eta", "nPtBins", "SF charge"]
                    else:
                        axes = ["SF eta", "nPtEigenBins", "SF charge"]
                    axlabels = ["eta", "pt", "q"]
                    nameReplace = nameReplace + [("effStatTnP_sf_", "effStat_")]
                    scale = 1
                    groupName = "muon_eff_stat"
                    splitGroupDict = {
                        f"{groupName}_{x}": f".*effStat.*{x}" for x in effStatTypes
                    }
                    actionSF = None
                    effActionArgs = {}
                    if "effi" in args.decorrSystByVar and decorr_syst_var in fitvar:
                        axes = [
                            "SF eta",
                            "nPtEigenBins",
                            "SF charge",
                            f"{decorr_syst_var}_",
                        ]
                        axlabels = ["eta", "pt", "q", decorr_syst_var]
                        actionSF = rabbit_helpers.decorrelateByAxes
                        effActionArgs = dict(
                            axesToDecorrNames=[decorr_syst_var],
                            newDecorrAxesNames=[f"{decorr_syst_var}_"],
                        )
                    if args.effStatLumiScale and "Syst" not in name:
                        scale /= math.sqrt(args.effStatLumiScale)

                    datagroups.addSystematic(
                        name,
                        mirror=mirror,
                        groups=[groupName, *effCommonGroups],
                        splitGroup=splitGroupDict,
                        systAxes=axes,
                        labelsByAxis=axlabels,
                        actionRequiresNomi=True,
                        action=actionSF,
                        actionArgs=effActionArgs,
                        baseName=name + "_",
                        processes=["MCnoQCD"],
                        passToFakes=passSystToFakes,
                        systNameReplace=nameReplace,
                        scale=scale,
                    )
                # now add other systematics if present
                if name == "effSystTnP":
                    for es in common.muonEfficiency_altBkgSyst_effSteps:
                        datagroups.addSystematic(
                            f"effSystTnP_altBkg_{es}",
                            mirror=mirror,
                            groups=[
                                f"muon_eff_syst_{es}_altBkg",
                                groupName,
                                *effCommonGroups,
                            ],
                            systAxes=["n_syst_variations"],
                            labelsByAxis=[f"{es}_altBkg_etaDecorr"],
                            baseName=name + "_",
                            processes=["MCnoQCD"],
                            passToFakes=passSystToFakes,
                            systNameReplace=[
                                ("effSystTnP", "effSyst"),
                                ("etaDecorr0", "fullyCorr"),
                            ],
                            scale=scale,
                        )
            if (
                wmass and not datagroups.args_from_metadata("noVetoSF")
            ) or wlike_vetoValidation:
                useGlobalOrTrackerVeto = datagroups.args_from_metadata(
                    "useGlobalOrTrackerVeto"
                )
                useRefinedVeto = datagroups.args_from_metadata("useRefinedVeto")
                allEffTnP_veto = ["effStatTnP_veto_sf", "effSystTnP_veto"]
                for name in allEffTnP_veto:
                    if "Syst" in name:
                        if useGlobalOrTrackerVeto:
                            axes = [
                                "veto_reco-veto_tracking-veto_idip-veto_trackerreco-veto_trackertracking",
                                "n_syst_variations",
                            ]
                        else:
                            if useRefinedVeto:
                                axes = [
                                    "vetoreco-vetotracking-vetoidip",
                                    "n_syst_variations",
                                ]
                            else:
                                axes = [
                                    "veto_reco-veto_tracking-veto_idip",
                                    "n_syst_variations",
                                ]
                        axlabels = ["WPSYST", "_etaDecorr"]
                        if useGlobalOrTrackerVeto:
                            nameReplace = [
                                ("WPSYST0", "reco"),
                                ("WPSYST1", "tracking"),
                                ("WPSYST2", "idip"),
                                ("WPSYST3", "trackerreco"),
                                ("WPSYST4", "trackertracking"),
                                ("effSystTnP_veto", "effSyst_veto"),
                                ("etaDecorr0", "fullyCorr"),
                            ]
                        else:
                            nameReplace = [
                                ("WPSYST0", "reco"),
                                ("WPSYST1", "tracking"),
                                ("WPSYST2", "idip"),
                                ("effSystTnP_veto", "effSyst_veto"),
                                ("etaDecorr0", "fullyCorr"),
                            ]
                        scale = 1.0
                        mirror = True
                        groupName = "muon_eff_syst_veto"
                        if useGlobalOrTrackerVeto:
                            splitGroupDict = {
                                f"{groupName}{x}": f".*effSyst_veto.*{x}"
                                for x in list(
                                    [
                                        "reco",
                                        "tracking",
                                        "idip",
                                        "trackerreco",
                                        "trackertracking",
                                    ]
                                )
                            }
                        else:
                            splitGroupDict = {
                                f"{groupName}{x}": f".*effSyst_veto.*{x}"
                                for x in list(["reco", "tracking", "idip"])
                            }
                    else:
                        nameReplace = []
                        mirror = True
                        if useRefinedVeto:
                            axes = [
                                "vetoreco-vetotracking-vetoidip",
                                "SF eta",
                                "nPtEigenBins",
                                "SF charge",
                            ]
                            axlabels = ["WPSTEP", "eta", "pt", "q"]
                            nameReplace = nameReplace + [
                                ("effStatTnP_veto_sf_", "effStat_veto_"),
                                ("WPSTEP0", "reco"),
                                ("WPSTEP1", "tracking"),
                                ("WPSTEP2", "idip"),
                            ]
                        else:
                            axes = ["SF eta", "nPtEigenBins", "SF charge"]
                            axlabels = ["eta", "pt", "q"]
                            nameReplace = nameReplace + [
                                ("effStatTnP_veto_sf_", "effStat_veto_")
                            ]
                        scale = 1.0
                        groupName = "muon_eff_stat_veto"
                        splitGroupDict = {
                            f"{groupName}{x}": f".*effStat_veto.*{x}"
                            for x in list(["reco", "tracking", "idip"])
                        }
                    if args.effStatLumiScale and "Syst" not in name:
                        scale /= math.sqrt(args.effStatLumiScale)

                    datagroups.addSystematic(
                        name,
                        mirror=mirror,
                        groups=[
                            groupName,
                            "muon_eff_all",
                            "experiment",
                            "expNoLumi",
                            "expNoCalib",
                        ],
                        splitGroup=splitGroupDict,
                        systAxes=axes,
                        labelsByAxis=axlabels,
                        baseName=name + "_",
                        processes=["z_samples"],
                        passToFakes=passSystToFakes if wmass else False,
                        systNameReplace=nameReplace,
                        scale=scale,
                    )

        else:
            if datagroups.flavor in ["mu", "mumu"]:
                lepEffs = [
                    "muSF_HLT_DATA_stat",
                    "muSF_HLT_DATA_syst",
                    "muSF_HLT_MC_stat",
                    "muSF_HLT_MC_syst",
                    "muSF_ISO_stat",
                    "muSF_ISO_DATA_syst",
                    "muSF_ISO_MC_syst",
                    "muSF_IDIP_stat",
                    "muSF_IDIP_DATA_syst",
                    "muSF_IDIP_MC_syst",
                ]
            else:
                lepEffs = []  # ["elSF_HLT_syst", "elSF_IDISO_stat"]

            for lepEff in lepEffs:
                datagroups.addSystematic(
                    lepEff,
                    processes=datagroups.allMCProcesses(),
                    mirror=True,
                    groups=["CMS_lepton_eff", "experiment", "expNoLumi", "expNoCalib"],
                    baseName=lepEff,
                    systAxes=["tensor_axis_0"],
                    labelsByAxis=[""],
                )

    if (wmass or wlike) and datagroups.args_from_metadata("recoilUnc"):
        # apply the uncertainty to every process the recoil calibration was applied to
        # (samples.wprocs_recoil / zprocs_recoil), i.e. those with the variations stored
        recoilSamples = groupsWithHist("nominal_recoil_stat", anyMember=True)
        logger.info(f"Apply the recoil uncertainty to {recoilSamples}")
        rabbit_helpers.add_recoil_uncertainty(
            datagroups,
            recoilSamples,
            passSystToFakes=passSystToFakes,
            flavor=datagroups.flavor if datagroups.flavor else "mu",
            pu_type="lowPU" if lowPU else "highPU",
        )

    # calibration evaluated without the cap on the boson pt (histmaker --recoilQtMax),
    # covering the extrapolation of the calibration beyond the range it was derived in
    recoilQtExtrapSamples = groupsWithHist("nominal_recoilQtExtrap", anyMember=True)
    if len(recoilQtExtrapSamples):
        logger.info(
            f"Apply the recoil qt extrapolation uncertainty to {recoilQtExtrapSamples}"
        )
        datagroups.addSystematic(
            "recoilQtExtrap",
            mirror=True,
            processes=recoilQtExtrapSamples,
            groups=[
                "recoil_qtExtrap",
                "recoil",
                "experiment",
                "expNoLumi",
                "expNoCalib",
            ],
            systAxes=[],
            passToFakes=passSystToFakes,
        )

    if lowPU:
        if datagroups.flavor in ["e", "ee"] and False:
            # disable, prefiring for muons currently broken? (fit fails)
            datagroups.addSystematic(
                "prefireCorr",
                processes=datagroups.allMCProcesses(),
                mirror=False,
                groups=["CMS_prefire17", "experiment", "expNoLumi", "expNoCalib"],
                baseName="CMS_prefire17",
                systAxes=["downUpVar"],
                labelsByAxis=["downUpVar"],
            )

        return datagroups

    # add dedicated uncertainties from residual corrections read from a file
    # implemented by modifying the nominal histogram
    if decorr_syst_var in fitvar and args.residualEffiSFasUncertainty > 0:
        ## action to apply corrections and move from nominal to alternate histogram in input
        corr_era = "2016" if era == "2016PostVFP" else era
        corr_input_path = f"{common.data_dir}/muonSF/corrections/{corr_era}/"
        preOpCorrAction = scale_hist_up_down_corr_from_file
        preOpCorrActionArgs = dict(
            corr_file=f"{corr_input_path}/dataMC_ZmumuEffCorr_eta_{args.residualEffiSFasUncertainty}{decorr_syst_var}Bins.pkl.lz4",
            corr_hist=f"dataMC_ZmumuEffCorr_eta_{decorr_syst_var}Bin",
        )
        #
        logger.warning(
            f"Adding uncertainty for residual efficiency corrections decorrelated by {decorr_syst_var} and eta"
        )
        #
        datagroups.addSystematic(
            name="residualEffiSF",
            processes=["MCnoQCD"],
            groups=["residualEffiSF", "experiment", "expNoLumi", "expNoCalib"],
            baseName="residualEffiSF_",
            systAxes=["eta_", f"{decorr_syst_var}_", "downUpVar"],
            labelsByAxis=["eta", decorr_syst_var, "downUpVar"],
            passToFakes=passSystToFakes,
            preOp=preOpCorrAction,
            preOpArgs=preOpCorrActionArgs,
            action=rabbit_helpers.decorrelateByAxes,
            actionArgs=dict(
                axesToDecorrNames=["eta", decorr_syst_var],
                newDecorrAxesNames=["eta_", f"{decorr_syst_var}_"],
            ),
            actionRequiresNomi=True,
        )
        #
        logger.warning(
            f"Adding uncertainty for residual efficiency corrections decorrelated by {decorr_syst_var} inclusive in eta"
        )
        #
        datagroups.addSystematic(
            name="residualEffiSF",
            processes=["MCnoQCD"],
            groups=["residualEffiSF", "experiment", "expNoLumi", "expNoCalib"],
            baseName="residualEffiSF_",
            systAxes=[f"{decorr_syst_var}_", "downUpVar"],
            labelsByAxis=[decorr_syst_var, "downUpVar"],
            passToFakes=passSystToFakes,
            preOp=preOpCorrAction,
            preOpArgs=preOpCorrActionArgs,
            action=rabbit_helpers.decorrelateByAxes,
            actionArgs=dict(
                axesToDecorrNames=[decorr_syst_var],
                newDecorrAxesNames=[f"{decorr_syst_var}_"],
            ),
            actionRequiresNomi=True,
        )

    # Below: all that is highPU specific

    # msv_config_dict = {
    #     "smearingWeights":{
    #         "hist_name": "muonScaleSyst_responseWeights",
    #         "syst_axes": ["unc", "downUpVar"],
    #         "syst_axes_labels": ["unc", "downUpVar"]
    #     },
    #     "massWeights":{
    #         "hist_name": "muonScaleSyst",
    #         "syst_axes": ["downUpVar", "scaleEtaSlice"],
    #         "syst_axes_labels": ["downUpVar", "ieta"]
    #     },
    #     "manualShift":{
    #         "hist_name": "muonScaleSyst_manualShift",
    #         "syst_axes": ["downUpVar"],
    #         "syst_axes_labels": ["downUpVar"]
    #     }
    # }

    # msv_config = msv_config_dict[args.muonScaleVariation]

    # datagroups.addSystematic(msv_config['hist_name'],
    #     processes=['single_v_samples' if wmass else 'single_vmu_samples'],
    #     group="muonCalibration",
    #     baseName="CMS_scale_m_",
    #     systAxes=msv_config['syst_axes'],
    #     labelsByAxis=msv_config['syst_axes_labels'],
    #     passToFakes=passSystToFakes,
    #     scale = args.scaleMuonCorr,
    # )
    prefireSystAxes = ["downUpVar"]
    prefireSystLabels = ["downUpVar"]
    prefireSystAction = None
    prefireSystActionArgs = {}
    if "prefire" in args.decorrSystByVar and decorr_syst_var in fitvar:
        prefireSystAxes = [f"{decorr_syst_var}_"] + prefireSystAxes
        prefireSystLabels = [decorr_syst_var] + prefireSystLabels
        prefireSystAction = rabbit_helpers.decorrelateByAxes
        prefireSystActionArgs = dict(
            axesToDecorrNames=[decorr_syst_var],
            newDecorrAxesNames=[f"{decorr_syst_var}_"],
        )
    datagroups.addSystematic(
        "muonL1PrefireSyst",
        processes=["MCnoQCD"],
        groups=["muonPrefire", "prefire", "experiment", "expNoLumi", "expNoCalib"],
        baseName="CMS_prefire_syst_m",
        systAxes=prefireSystAxes,
        labelsByAxis=prefireSystLabels,
        passToFakes=passSystToFakes,
        action=prefireSystAction,
        actionArgs=prefireSystActionArgs,
        actionRequiresNomi=True,
    )

    prefireStatAxes = (
        ["etaPhiRegion", "downUpVar"] if era == "2016PostVFP" else ["downUpVar"]
    )
    prefireStatLabels = (
        ["etaPhiReg", "downUpVar"] if era == "2016PostVFP" else ["downUpVar"]
    )
    prefireStatAction = None
    prefireStatActionArgs = {}
    if "prefire" in args.decorrSystByVar and decorr_syst_var in fitvar:
        prefireStatAxes = [f"{decorr_syst_var}_"] + prefireStatAxes
        prefireStatLabels = [decorr_syst_var] + prefireStatLabels
        prefireStatAction = rabbit_helpers.decorrelateByAxes
        prefireStatActionArgs = dict(
            axesToDecorrNames=[decorr_syst_var],
            newDecorrAxesNames=[f"{decorr_syst_var}_"],
        )

    datagroups.addSystematic(
        "muonL1PrefireStat",
        processes=["MCnoQCD"],
        groups=["muonPrefire", "prefire", "experiment", "expNoLumi", "expNoCalib"],
        baseName="CMS_prefire_stat_m_",
        passToFakes=passSystToFakes,
        systAxes=prefireStatAxes,
        labelsByAxis=prefireStatLabels,
        action=prefireStatAction,
        actionArgs=prefireStatActionArgs,
        actionRequiresNomi=True,
    )
    datagroups.addSystematic(
        "ecalL1Prefire",
        processes=["MCnoQCD"],
        groups=["ecalPrefire", "prefire", "experiment", "expNoLumi", "expNoCalib"],
        baseName="CMS_prefire_ecal",
        systAxes=["downUpVar"],
        labelsByAxis=["downUpVar"],
        passToFakes=passSystToFakes,
    )

    if args.addCustomRecoilSyst:
        datagroups.addSystematic(
            "scaleMET_pt",
            mirror=True,
            processes=datagroups.allMCProcesses(),
            groups=[
                "recoil_syst_tmp",
                "recoil",
                "experiment",
                "expNoLumi",
                "expNoCalib",
            ],
            systAxes=[],
            passToFakes=passSystToFakes,
        )
        datagroups.addSystematic(
            "smearMET_pt",
            mirror=True,
            processes=datagroups.allMCProcesses(),
            groups=[
                "recoil_syst_tmp",
                "recoil",
                "experiment",
                "expNoLumi",
                "expNoCalib",
            ],
            systAxes=[],
            passToFakes=passSystToFakes,
        )
        datagroups.addSystematic(
            "smearMET_phi",
            mirror=True,
            processes=datagroups.allMCProcesses(),
            groups=[
                "recoil_syst_tmp",
                "recoil",
                "experiment",
                "expNoLumi",
                "expNoCalib",
            ],
            systAxes=[],
            passToFakes=passSystToFakes,
        )

    if is_insitu_ss:
        return datagroups

    # Muon calibration nuisance naming. Correlating the momentum scale and
    # resolution across a combined W+Z fit would let one measurement constrain
    # the other's calibration, which is not what the uncertainty means, so the
    # names can be made per-analysis. This has to go on baseName, not name:
    # baseName is what the individual nuisances are built from (Scale_correction_unc0
    # and so on), while name is only the group label used for logging and for
    # --excludeNuisances matching.
    muoncal_tag = ""
    if args.decorrelateMuonCalibration:
        muoncal_tag = "dilepton_" if dilepton else "singlelepton_"
        logger.info(
            f"Muon calibration nuisances prefixed '{muoncal_tag}' for {channel}"
        )

    def muoncal(base):
        return muoncal_tag + base

    ## decorrelated momentum scale and resolution, when requested
    if not dilepton and "ptscale" in args.decorrSystByVar and decorr_syst_var in fitvar:
        datagroups.addSystematic(
            "muonScaleSyst_responseWeights",
            name="muonScaleSyst_responseWeightsDecorr",
            processes=["single_v_samples"],
            groups=["scaleCrctn", "muonCalibration", "experiment", "expNoLumi"],
            baseName=muoncal("Scale_correction_"),
            systAxes=["unc", f"{decorr_syst_var}_", "downUpVar"],
            passToFakes=passSystToFakes,
            scale=args.calibrationStatScaling,
            actionRequiresNomi=True,
            action=rabbit_helpers.decorrelateByAxes,
            actionArgs=dict(
                axesToDecorrNames=[decorr_syst_var],
                newDecorrAxesNames=[f"{decorr_syst_var}_"],
            ),
        )

        datagroups.addSystematic(
            "muonScaleClosSyst_responseWeights",
            name="muonScaleClosSyst_responseWeightsDecorr",
            processes=["single_v_samples"],
            groups=["scaleClosCrctn", "muonCalibration", "experiment", "expNoLumi"],
            baseName=muoncal("ScaleClos_correction_"),
            systAxes=["unc", f"{decorr_syst_var}_", "downUpVar"],
            passToFakes=passSystToFakes,
            actionRequiresNomi=True,
            action=rabbit_helpers.decorrelateByAxes,
            actionArgs=dict(
                axesToDecorrNames=[decorr_syst_var],
                newDecorrAxesNames=[f"{decorr_syst_var}_"],
            ),
        )
    else:
        datagroups.addSystematic(
            "muonScaleSyst_responseWeights",
            processes=["single_v_samples"],
            groups=["scaleCrctn", "muonCalibration", "experiment", "expNoLumi"],
            baseName=muoncal("Scale_correction_"),
            systAxes=["unc", "downUpVar"],
            passToFakes=passSystToFakes,
            scale=args.calibrationStatScaling,
        )
        datagroups.addSystematic(
            "muonScaleClosSyst_responseWeights",
            processes=["single_v_samples"],
            groups=["scaleClosCrctn", "muonCalibration", "experiment", "expNoLumi"],
            baseName=muoncal("ScaleClos_correction_"),
            systAxes=["unc", "downUpVar"],
            passToFakes=passSystToFakes,
        )

    mzerr = 2.1e-3
    mz0 = 91.18
    adhocA = args.correlatedAdHocA
    nomvarA = common.correlated_variation_base_size["A"]
    scaleA = math.sqrt((mzerr / mz0) ** 2 + adhocA**2) / nomvarA

    adhocM = args.correlatedAdHocM
    nomvarM = common.correlated_variation_base_size["M"]
    scaleM = adhocM / nomvarM

    datagroups.addSystematic(
        "muonScaleClosASyst_responseWeights",
        processes=["single_v_samples"],
        groups=["scaleClosACrctn", "muonCalibration", "experiment", "expNoLumi"],
        baseName=muoncal("ScaleClosA_correction_"),
        systAxes=["unc", "downUpVar"],
        passToFakes=passSystToFakes,
        scale=scaleA,
    )
    if abs(scaleM) > 0.0:
        datagroups.addSystematic(
            "muonScaleClosMSyst_responseWeights",
            processes=["single_v_samples"],
            groups=["scaleClosMCrctn", "muonCalibration", "experiment", "expNoLumi"],
            baseName=muoncal("ScaleClosM_correction_"),
            systAxes=["unc", "downUpVar"],
            passToFakes=passSystToFakes,
            scale=scaleM,
        )
    if not datagroups.args_from_metadata("noSmearing"):
        if (
            not dilepton
            and "ptscale" in args.decorrSystByVar
            and decorr_syst_var in fitvar
        ):
            datagroups.addSystematic(
                "muonResolutionSyst_responseWeights",
                name="muonResolutionSyst_responseWeightsDecorr",
                mirror=True,
                processes=["single_v_samples"],
                groups=[
                    "resolutionCrctn",
                    "muonCalibration",
                    "experiment",
                    "expNoLumi",
                ],
                baseName=muoncal("Resolution_correction_"),
                systAxes=["smearing_variation", f"{decorr_syst_var}_"],
                passToFakes=passSystToFakes,
                scale=args.resolutionStatScaling,
                actionRequiresNomi=True,
                action=rabbit_helpers.decorrelateByAxes,
                actionArgs=dict(
                    axesToDecorrNames=[decorr_syst_var],
                    newDecorrAxesNames=[f"{decorr_syst_var}_"],
                ),
            )
        else:
            datagroups.addSystematic(
                "muonResolutionSyst_responseWeights",
                mirror=True,
                processes=["single_v_samples"],
                groups=[
                    "resolutionCrctn",
                    "muonCalibration",
                    "experiment",
                    "expNoLumi",
                ],
                baseName=muoncal("Resolution_correction_"),
                systAxes=["smearing_variation"],
                passToFakes=passSystToFakes,
                scale=args.resolutionStatScaling,
            )

    # the pixel multiplicity uncertainties are only booked for the v9 CVH refit, the v15
    # track fit fixes the pixel hit multiplicity (outputs without nanoVersion are v9)
    if datagroups.getMetaInfo()["args"].get("nanoVersion", "v9") == "v9":
        datagroups.addSystematic(
            "pixelMultiplicitySyst",
            mirror=True,
            processes=["single_v_samples"],
            groups=[
                "pixelMultiplicitySyst",
                "muonCalibration",
                "experiment",
                "expNoLumi",
            ],
            baseName="pixel_multiplicity_syst_",
            systAxes=["var"],
            passToFakes=passSystToFakes,
        )

        if datagroups.args_from_metadata("pixelMultiplicityStat"):
            datagroups.addSystematic(
                "pixelMultiplicityStat",
                mirror=True,
                processes=["single_v_samples"],
                groups=[
                    "pixelMultiplicityStat",
                    "muonCalibration",
                    "experiment",
                    "expNoLumi",
                ],
                baseName="pixel_multiplicity_stat_",
                systAxes=["var"],
                passToFakes=passSystToFakes,
            )

    if dilepton and "run" in fitvar:
        # add ad-hoc normalization uncertainty uncorrelated across run bins
        #   accounting for time instability (e.g. reflecting the corrections applied as average like pileup, prefiring, ...)
        datagroups.addSystematic(
            name="timeStability",
            processes=["MCnoQCD"],
            groups=["timeStability", "experiment", "expNoLumi", "expNoCalib"],
            passToFakes=passSystToFakes,
            mirror=True,
            labelsByAxis=[f"run"],
            systAxes=["run_"],
            action=lambda h: hh.addHists(
                h, hh.expand_hist_by_duplicate_axis(h, "run", "run_"), scale2=0.01
            ),
        )

        # add additional scale and resolution uncertainty uncorrelated across run slices
        datagroups.addSystematic(
            "muonScaleSyst_responseWeights",
            name="muonScaleSyst_responseWeightsDecorr",
            processes=["single_v_samples"],
            groups=["scaleCrctn", "muonCalibration", "experiment", "expNoLumi"],
            baseName=muoncal("Scale_correction_"),
            systAxes=["unc", "run_", "downUpVar"],
            passToFakes=passSystToFakes,
            scale=args.calibrationStatScaling,
            actionRequiresNomi=True,
            action=rabbit_helpers.decorrelateByAxes,
            actionArgs=dict(axesToDecorrNames=["run"], newDecorrAxesNames=["run_"]),
        )

        datagroups.addSystematic(
            "muonScaleClosSyst_responseWeights",
            name="muonScaleClosSyst_responseWeightsDecorr",
            processes=["single_v_samples"],
            groups=["scaleClosCrctn", "muonCalibration", "experiment", "expNoLumi"],
            baseName=muoncal("ScaleClos_correction_"),
            systAxes=["unc", "run_", "downUpVar"],
            passToFakes=passSystToFakes,
            actionRequiresNomi=True,
            action=rabbit_helpers.decorrelateByAxes,
            actionArgs=dict(axesToDecorrNames=["run"], newDecorrAxesNames=["run_"]),
        )

        if not datagroups.args_from_metadata("noSmearing"):
            datagroups.addSystematic(
                "muonResolutionSyst_responseWeights",
                name="muonResolutionSyst_responseWeightsDecorr",
                mirror=True,
                processes=["single_v_samples"],
                groups=[
                    "resolutionCrctn",
                    "muonCalibration",
                    "experiment",
                    "expNoLumi",
                ],
                baseName=muoncal("Resolution_correction_"),
                systAxes=["smearing_variation", "run_"],
                passToFakes=passSystToFakes,
                scale=args.resolutionStatScaling,
                actionRequiresNomi=True,
                action=rabbit_helpers.decorrelateByAxes,
                actionArgs=dict(axesToDecorrNames=["run"], newDecorrAxesNames=["run_"]),
            )

    # Previously we had a QCD uncertainty for the mt dependence on the fakes, see: https://github.com/WMass/WRemnants/blob/f757c2c8137a720403b64d4c83b5463a2b27e80f/scripts/combine/setupCombineWMass.py#L359

    return datagroups


def analysis_label(datagroups):
    analysis_name_map = {
        "w_mass": "WMass",
        "vgen": (
            "ZGen"
            if len(datagroups.getProcesses()) > 0
            and datagroups.getProcesses()[0][0] == "Z"
            else "WGen"
        ),
        "z_wlike": "ZMassWLike",
        "z_dilepton": "ZMassDilepton",
        "w_lowpu": "WMass_lowPU",
        "z_lowpu": "ZMass_lowPU",
    }

    if datagroups.mode not in analysis_name_map:
        raise ValueError(f"Invalid datagroups mode {datagroups.mode}")

    return analysis_name_map[datagroups.mode]


def outputFolderName(outfolder, datagroups, doStatOnly, postfix):
    to_join = [analysis_label(datagroups)] + datagroups.fit_axes

    if doStatOnly:
        to_join.append("statOnly")
    if datagroups.flavor:
        to_join.append(datagroups.flavor)
    if postfix is not None:
        to_join.append(postfix)

    return f"{outfolder}/{'_'.join(to_join)}/"


if __name__ == "__main__":
    argv = _normalize_negative_imaginary_bounds(sys.argv[1:])
    parser = make_parser(argv=argv)
    args = parser.parse_args(argv)

    logger = logging.setup_logger(__file__, args.verbose, args.noColorLogger)
    if args.insituMassFit:
        if not args.muonInsituEfficiency:
            parser.error("--insituMassFit requires --muonInsituEfficiency")
        # Using mll in the fail channels must not change the shared Z mass
        # nuisance relative to the nominal selection or to the SS configuration.
        if args.massConstraintModeZ == "automatic":
            args.massConstraintModeZ = "constrained"

    # Resolve here rather than in the parser: the sensible default depends on whether
    # the ABCD regions are fit axes, which is only known once --fitvar is parsed.
    args.fakeEstimation = default_fake_estimation(args)
    logger.info(f"Fake estimation mode: {args.fakeEstimation}")

    isUnfolding = args.analysisMode == "unfolding"
    isTheoryAgnostic = args.analysisMode in [
        "theoryAgnosticNormVar",
        "theoryAgnosticPolVar",
    ]
    isTheoryAgnosticPolVar = args.analysisMode == "theoryAgnosticPolVar"
    isPoiAsNoi = (isUnfolding or isTheoryAgnostic) and args.poiAsNoi

    if isUnfolding and "xsec" in args.noi:
        raise ValueError(
            "Options unfolding and fitting the xsec are incompatible. Please choose one or the other"
        )

    if args.noTheoryCorrsViaHelicities and set(args.theoryCorrsViaHelicities) != set(
        rabbit_theory_helper.TheoryHelper.from_hels_sources
    ):
        raise ValueError(
            "Options --noTheoryCorrsViaHelicities and --theoryCorrsViaHelicities are incompatible, "
            "the former is a shorthand for the latter with no argument"
        )

    if isTheoryAgnostic:
        if len(args.genAxes) == 0:
            args.genAxes = ["ptVgenSig-absYVgenSig-helicitySig"]
            logger.warning(
                f"Automatically setting '--genAxes {' '.join(args.genAxes)}' for theory agnostic analysis"
            )
            if args.poiAsNoi:
                logger.warning(
                    "This is only needed to properly get the systematic axes"
                )

    if len(args.inputFile) > 1 and ("wwidth" in args.noi or args.decorMassWidth):
        raise ValueError(
            "Fitting multiple channels with 'wwidth' or decorMassWidth is not currently supported since this can lead to inconsistent treatment of mass variations between channels."
        )

    writer_kwargs = dict(
        sparse=args.sparse,
        allow_negative_expectation=args.allowNegativeExpectation,
        systematic_type=args.systematicType,
        add_bin_by_bin_stat_to_data_cov=args.addMCStatToCovariance,
    )
    # Forward the empty-bin-systematic knobs only when actually requested, so
    # this script stays compatible with rabbit versions predating them (both
    # are off by default; using them requires a rabbit with these TensorWriter
    # arguments).
    if args.clipSystVariations:
        writer_kwargs["clip_syst_variations"] = args.clipSystVariations
    if args.zeroSystLowNeff:
        writer_kwargs["zero_syst_low_neff"] = args.zeroSystLowNeff
        writer_kwargs["zero_syst_low_neff_procs"] = args.zeroSystLowNeffProcs
    writer = tensorwriter.TensorWriter(**writer_kwargs)

    if args.fitresult is not None:
        # set data from external fitresult file
        if len(args.inputFile) > 1:
            logger.warning(
                "Theoryfit for more than one channels is currently experimental"
            )

        result_key = args.fitresultResult
        if result_key is None and not args.realData:
            result_key = "asimov"

        fitresult, fitresult_meta = rabbit.io_tools.get_fitresult(
            args.fitresult[0], meta=True, result=result_key
        )

        if len(args.fitresult) > 1:
            mapping = args.fitresult[1]
        else:
            mapping = "BaseMapping"

        if len(args.fitresult) > 2:
            channels = args.fitresult[2:]
        else:
            channels = None

        fitresult_hist, fitresult_cov, fitresult_channels = (
            rabbit.io_tools.get_postfit_hist_cov(
                fitresult, mapping=mapping, channels=channels
            )
        )

        writer.add_data_covariance(fitresult_cov)

    if args.axlim:
        all_fitvars = {v for fv in args.fitvar for v in fv.split("-")}
        for axis, _, _ in _parse_axis_range_specs(args.axlim):
            if axis not in all_fitvars:
                raise ValueError(
                    f"--axlim only accepts fit variables. Axis '{axis}' is not "
                    f"one of {sorted(all_fitvars)}"
                )

    dgs = {}  # keep datagroups for across channel definitions
    os_fail_channels = {}
    outnames = []
    # loop over all files
    for i, ifile in enumerate(args.inputFile):
        fitvar = args.fitvar[i].split("-")
        genvar = (
            args.genAxes[i].split("-")
            if hasattr(args, "genAxes") and len(args.genAxes)
            else None
        )
        iBaseName = args.baseName[0] if len(args.baseName) == 1 else args.baseName[i]
        iLumiScale = (
            args.lumiScale[0] if len(args.lumiScale) == 1 else args.lumiScale[i]
        )

        channel = f"ch{i}"

        if args.fitresult is not None:
            fitresult_data = fitresult_hist[i]
        else:
            fitresult_data = None

        if args.analysisMode == "unfolding" and len(args.unfoldingScalemap) > i:
            unfolding_scalemap = args.unfoldingScalemap[i]
        else:
            unfolding_scalemap = None

        datagroups = setup(
            writer,
            args,
            ifile,
            iBaseName,
            iLumiScale,
            fitvar,
            genvar=genvar,
            stat_only=args.doStatOnly,
            channel=channel,
            fitresult_data=fitresult_data,
            unfolding_scalemap=unfolding_scalemap,
        )
        datagroups.logMCStatFoldSummary()

        if args.addBSMMixing is not None:
            # add masked channel for SM inclusive cross section with BSM variation
            datagroups_xnorm = setup(
                writer,
                args,
                ifile,
                "gen",
                iLumiScale,
                ["count"],
                genvar=["count"],
                stat_only=args.doStatOnly or args.doStatOnlyMasked,
                channel=f"Wmunu_BSM_masked",
                base_group="Wmunu",
            )
            # and without BSM contribution
            tmp_mixing = args.addBSMMixing[1]
            args.addBSMMixing[1] = 0
            datagroups_xnorm = setup(
                writer,
                args,
                ifile,
                "gen",
                iLumiScale,
                ["count"],
                genvar=["count"],
                stat_only=args.doStatOnly or args.doStatOnlyMasked,
                channel=f"Wmunu_masked",
                base_group="Wmunu",
            )
            args.addBSMMixing[1] = tmp_mixing

        for bsm_signal in filter(
            lambda x: x.startswith("WtoNMu"), datagroups.allMCProcesses()
        ):
            # add masked channel for inclusive cross section on BSM signal
            datagroups_xnorm = setup(
                writer,
                args,
                ifile,
                "gen",
                iLumiScale,
                ["count"],
                genvar=["count"],
                stat_only=args.doStatOnly or args.doStatOnlyMasked,
                channel=f"{bsm_signal}_masked",
                base_group=bsm_signal,
            )

        if isUnfolding:
            # add masked channel
            datagroups_xnorm = setup(
                writer,
                args,
                ifile,
                args.unfoldingLevel,
                iLumiScale,
                genvar,
                genvar=genvar,
                stat_only=args.doStatOnly or args.doStatOnlyMasked,
                channel=f"{channel}_masked",
                unfolding_scalemap=unfolding_scalemap,
                unfolding_with_flow=args.unfoldingWithFlow,
            )

            if args.unfoldingFullPhaseSpace:
                # add masked channel in full phase space
                datagroups_xnorm = setup(
                    writer,
                    args,
                    ifile,
                    f"{args.unfoldingLevel}_full",
                    iLumiScale,
                    genvar,
                    genvar=genvar,
                    stat_only=args.doStatOnly or args.doStatOnlyMasked,
                    channel=f"{channel}_full_masked",
                    unfolding_scalemap=unfolding_scalemap,
                    unfolding_with_flow=True,
                )

            if args.unfoldSimultaneousWandZ and datagroups.mode == "w_mass":
                # for simultaneous unfolding of W and Z we need to add the noi variations on the Z background in the single lepton channel

                if "z_dilepton" not in dgs:
                    raise RuntimeError(
                        "Datagroup 'z_dilepton' not found but required for unfoldSimultaneousWandZ (CLA order matters: specify dilepton first and then single lepton)"
                    )

                poi_axes = ["ptVGen", "absYVGen", "helicitySig"]

                # we have to use the same scalemap as in the Z channel
                scalemap = rabbit_helpers.get_scalemap(
                    dgs["z_dilepton"],
                    poi_axes,
                    gen_level=args.unfoldingLevel,
                )

                rabbit_helpers.add_noi_unfolding_variations(
                    datagroups,
                    "Z",
                    True,
                    poi_axes=poi_axes,
                    prior_norm=args.priorNormXsec,
                    scale_norm=args.scaleNormXsecHistYields,
                    gen_level=args.unfoldingLevel,
                    process="Zmumu",
                    scalemap=scalemap,
                )

        outnames.append(
            (
                outputFolderName(
                    args.outfolder, datagroups, args.doStatOnly, args.postfix
                ),
                analysis_label(datagroups),
            )
        )

        dgs[datagroups.mode] = datagroups
        if args.muonInsituEfficiency and iBaseName in ("failIso", "failHLT", "failID"):
            if args.insituMassFit:
                _add_insitu_mass_fake(writer, datagroups, iBaseName, channel)
            elif args.insituSSFile is not None:
                os_fail_channels[iBaseName] = (channel, datagroups, iLumiScale)

    if args.muonInsituEfficiency and args.insituSSFile is not None:
        # Share process name "Fake" across all three fail categories (and W ch4)
        # so the dense tensor keeps the minimum number of process slots; each
        # InsituProbeModel uses Fake@<cat> to give unique parameter names.
        insitu_fake_specs = [
            (
                "failIso",
                "Fake",
                "failIso",
                args.insituFakeOSSS[0],
                "pt,recoUT_quantile",
                "1,2:2",
            ),
            (
                "failHLT",
                "Fake",
                "failHLT",
                args.insituFakeOSSS[1],
                "pt,recoUT_quantile",
                "3,4",
            ),
            ("failID", "Fake", "failID", args.insituFakeOSSS[2], "pt", "1"),
        ]
        param_model_hints = []
        for (
            cat,
            fake_name,
            fake_tag,
            r_nom,
            shape_axes,
            order_spec,
        ) in insitu_fake_specs:
            if cat not in os_fail_channels:
                continue
            os_ch, os_dg, ss_lumi_scale = os_fail_channels[cat]
            ss_ch = f"ss_{cat}"
            ss_dg = setup(
                writer,
                args,
                args.insituSSFile,
                cat,
                ss_lumi_scale,
                os_dg.fit_axes,
                stat_only=args.doStatOnly,
                channel=ss_ch,
                insitu_os_channel=os_ch,
            )
            ss_dg.logMCStatFoldSummary()

            ax_ss = writer.channels[ss_ch]["axes"]
            ax_os = writer.channels[os_ch]["axes"]
            vol_ss = _insitu_phase_space_volume(ax_ss)
            vol_os = _insitu_phase_space_volume(ax_os) * float(r_nom)

            ss_hist = ss_dg.nominalName
            ss_data_sum = float(
                ss_dg.groups[ss_dg.dataName].hists[ss_hist].values().sum()
            )
            ss_mc_sum = sum(
                float(ss_dg.groups[p].hists[ss_hist].values().sum())
                for p in ss_dg.predictedProcesses()
            )
            mean_dens = max(ss_data_sum - ss_mc_sum, 20.0) / vol_ss.sum()

            h_fake_ss = hist.Hist(*ax_ss, storage=hist.storage.Weight())
            h_fake_ss.values()[...] = vol_ss * mean_dens
            h_fake_ss.variances()[...] = 0.0
            h_fake_os = hist.Hist(*ax_os, storage=hist.storage.Weight())
            h_fake_os.values()[...] = vol_os * mean_dens
            h_fake_os.variances()[...] = 0.0

            writer.add_process(h_fake_ss, fake_name, ss_ch, signal=False)
            writer.add_process(h_fake_os, fake_name, os_ch, signal=False)
            writer.add_norm_systematic(
                f"CMS_Fake_OSSS_{cat}",
                fake_name,
                os_ch,
                args.insituFakeOSSSUnc,
                constrained=True,
                groups=[
                    "CMS_background",
                    "Fake",
                    "experiment",
                    "expNoLumi",
                    "expNoCalib",
                ],
            )
            logger.info(
                f"Added analytic nonprompt '{fake_name}' on ({ss_ch}, {os_ch}): "
                f"SS Data={ss_data_sum:.0f}, SS MC={ss_mc_sum:.1f}, "
                f"init SS={h_fake_ss.values().sum():.1f}, OS={h_fake_os.values().sum():.1f} "
                f"(R_OS/SS={r_nom:.2f}, unc={args.insituFakeOSSSUnc:.2f})"
            )
            if "recoUT" in os_dg.fit_axes:
                shape_axes = shape_axes.replace("recoUT_quantile", "recoUT")
            grouping = ("eta:abs:0:1.2:2.4 " * 5 if cat == "failHLT" else "") + "none"
            param_model_hints.append(
                "--paramModel wremnants.postprocessing.insitu_axes.InsituProbeModel "
                f"{ss_ch},{os_ch} {fake_name}@{fake_tag} "
                f"{shape_axes} eta {order_spec} {grouping}"
            )
        if param_model_hints:
            logger.info(
                "Suggested rabbit_fit.py paramModel flags for analytic fail fakes:\n  "
                + " \\\n  ".join(param_model_hints)
            )

    if len(outnames) == 1:
        outfolder, outfile = outnames[0]
    else:
        dir_append = "_".join(
            [
                "",
                *filter(
                    lambda x: x,
                    ["statOnly" if args.doStatOnly else "", args.postfix],
                ),
            ]
        )
        unique_names = list(dict.fromkeys([o[1] for o in outnames]))
        outfolder = f"{args.outfolder}/Combination_{''.join(unique_names)}{dir_append}/"
        outfile = "Combination"
    logger.info(f"Writing output to {outfile}")

    if args.muonInsituEfficiency and args.insituEffMCFile is not None:
        # Grid for rabbit's InSituEfficiencyBound penalty. The coefficients are
        # unconstrained, so nothing in the likelihood stops the implied data
        # efficiency eMC*(1+P) from passing 1, where the fail probability turns
        # negative; the penalty needs the same eMC the histmaker used and the
        # basis evaluated on it.
        # theta_central of the histograms being fitted: the bound has to be
        # imposed on the TOTAL scale factor, 1 + P(theta_central) + delta*P(n),
        # and on any iteration after the first that offset is not zero.
        theta_central = (
            muon_efficiencies_insitu.load_insitu_central(args.insituSFFile)
            if getattr(args, "insituSFFile", None)
            else None
        )
        aux = muon_efficiencies_insitu.merge_insitu_bound_aux(
            [
                muon_efficiencies_insitu.build_insitu_bound_aux(
                    muon_efficiencies_insitu.make_muon_insitu_effMC_helper(f),
                    theta_central=theta_central,
                )
                for f in args.insituEffMCFile
            ]
        )
        logger.info(
            f"Store in-situ efficiency bound as auxiliary data "
            f"'{muon_efficiencies_insitu.INSITU_BOUND_AUX_NAME}'"
        )
        writer.add_auxiliary(muon_efficiencies_insitu.INSITU_BOUND_AUX_NAME, aux)
    # Embed the response matrix R and its gen total N_gen in the datacard
    # (auxiliary group), for a parameter model that folds a gen-level prediction.
    # Only inputs carrying both histograms are considered.
    if args.storeResponseMatrix:
        from wremnants.postprocessing.scetlib_ad import response_matrix

        if args.responseMatrixGenBinning == "response":
            resp_hist = response_matrix.RESPONSE_HIST
            resp_gentotal = response_matrix.RESPONSE_GENTOTAL
        else:
            resp_hist = response_matrix.DEFAULT_HIST
            resp_gentotal = response_matrix.DEFAULT_GENTOTAL
        resp_inputs = [
            f
            for f in args.inputFile
            if response_matrix.has_response(
                f, hist_name=resp_hist, gen_total_name=resp_gentotal
            )
        ]
        if len(resp_inputs) > 1:
            raise RuntimeError(
                f"Multiple inputs carry the response matrix: {resp_inputs}"
            )
        if not resp_inputs:
            raise RuntimeError(
                f"--storeResponseMatrix: no input carries both {resp_hist!r} and "
                f"{resp_gentotal!r}"
            )
        logger.info(f"Embedding the response matrix {resp_hist} of {resp_inputs[0]}")
        R_info = response_matrix.load_R(
            resp_inputs[0], hist_name=resp_hist, gen_total_name=resp_gentotal
        )
        writer.add_auxiliary(
            response_matrix.AUXILIARY_GROUP,
            {
                "R": R_info["R"],
                "N_gen": R_info["N_gen"],
                "reco_axes": [n for n, _ in R_info["reco_axes"]],
                "gen_axes": [n for n, _ in R_info["gen_axes"]],
                **{
                    f"edges__{n}": e
                    for n, e in R_info["reco_axes"] + R_info["gen_axes"]
                },
            },
        )

    # propagate meta info into result file
    meta = {
        "meta_info": output_tools.make_meta_info_dict(
            args=args,
            wd=common.base_dir,
        ),
        "meta_info_input": datagroups.getMetaInfo(),
    }

    writer.write(outfolder=outfolder, outfilename=outfile, meta_data_dict=meta)

    logging.summary()
