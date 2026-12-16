import os

from wremnants.utilities import binning, common, parsing, samples, theory_utils

analysis_label = common.analysis_label(os.path.basename(__file__))
parser, initargs = parsing.common_parser(analysis_label)
parsing.add_muon_response_folded_args(parser)

import math

import hist
import numpy as np
import ROOT

import narf
from wremnants.production import (
    mcstat_folds,
    muon_calibration,
    muon_efficiencies_binned,
    muon_efficiencies_cvh,
    muon_efficiencies_smooth,
    muon_prefiring,
    muon_selections,
    nano_compat,
    pileup,
    systematics,
    theory_corrections,
    theoryAgnostic_tools,
    top_corrections,
    unfolding_tools,
    vertex,
)
from wremnants.production.datasets.dataset_tools import getDatasets
from wremnants.production.histmaker_tools import (
    aggregate_groups,
    make_quantile_helper,
    scale_to_data,
    write_analysis_output,
)
from wums import logging

parser.add_argument(
    "--csVarsHist", action="store_true", help="Add CS variables to dilepton hist"
)
parser.add_argument("--axes", type=str, nargs="*", default=["mll", "ptll"], help="")
parser.add_argument(
    "--finePtBinning", action="store_true", help="Use fine binning for ptll"
)
parser.add_argument(
    "--useTheoryAgnosticBinning",
    action="store_true",
    help="Use theory agnostic binning (coarser) to produce the results",
)
parser.add_argument(
    "--useDileptonTriggerSelection",
    action="store_true",
    help="Use dilepton trigger selection (default uses the Wlike one, with one triggering muon and odd/even event selection to define its charge, staying agnostic to the other)",
)
parser.add_argument(
    "--noAuxiliaryHistograms",
    action="store_true",
    help="Remove auxiliary histograms to save memory (removed by default with --unfolding or --theoryAgnostic)",
)
parser.add_argument(
    "--muonIsolation",
    type=int,
    nargs=2,
    default=[1, 1],
    choices=[-1, 0, 1],
    help="Apply isolation cut to triggering and not-triggering muon (in this order): -1/1 for failing/passing isolation, 0 for skipping it. If using --useDileptonTriggerSelection, then the sorting is based on the muon charge as -/+",
)
parser.add_argument(
    "--flipEventNumberSplitting",
    action="store_true",
    help="Flip even with odd event numbers to consider the positive or negative muon as the W-like muon",
)
parser.add_argument(
    "--useTnpMuonVarForSF",
    action="store_true",
    help="To read efficiency scale factors, use the same muon variables as used to measure them with tag-and-probe (by default the final corrected ones are used)",
)
parser.add_argument(
    "--makeCSQuantileHists",
    action="store_true",
    help="Make hists with fine binned CS variables for producing quantiles",
)
parser.add_argument(
    "--quarkMassCorr",
    nargs="*",
    type=str,
    default=["MiNNLO_Zbb"],
    choices=theory_utils.valid_theory_corrections(),
    help="Apply quark-mass correction generators as additional theory variations.",
)
parser.add_argument(
    "--responseGenBinning",
    type=str,
    default="none",
    choices=["none", "theoryCorr"],
    help="With 'theoryCorr', also write a response matrix on the gen grid of the "
    "first --theoryCorr file ('nominal_<level>_yieldsResponse', reco x gen, and the "
    "gen total '<level>_response'), next to the unchanged --unfoldingAxes binning. "
    "Requires --unfolding --poiAsNoi.",
)
parser.add_argument(
    "--splitSampleInN",
    type=int,
    default=-1,
    help="Split the sample in N parts, useful for debugging and testing",
)
parser.add_argument(
    "--randomSeedForSplit",
    type=int,
    default=12345,
    help="Random seed for splitting the sample in N parts",
)
parser.add_argument(
    "--jackknifeN",
    type=int,
    default=0,
    help="Number of jackknife samples to use, if > 0, then the sample is split in 2*jackknifeN parts",
)
parser.add_argument(
    "--jackknifeEfficiency",
    type=float,
    default=0.5,
    help="Jackknife efficiency, used to define the size of the sample",
)
parser.add_argument(
    "--randomSeedForJackknife",
    type=int,
    default=12345,
    help="Random seed for jackknifing procedure",
)
parser.add_argument(
    "--cvhEfficiencyHists",
    action="store_true",
    help="""Make single-muon histograms of the (uncorrected) kinematics split by CVH refit pass/fail,
    to measure the CVH refit efficiency in data and MC (residual effects on top of the glued-module SF).
    Requires '--muonCorrData none --muonCorrMC none' (and preferably --noSmearing), otherwise muons with a
    failed refit are removed by the selection and the failing bin is empty.""",
)
parser.add_argument(
    "--cvhEfficiencyBranchMC",
    type=str,
    default="cvhideal",
    choices=["cvhideal", "cvh"],
    help="CVH refit branch used to define pass/fail in MC ('cvh' is always used in data). The default matches the refit actually applied to MC in the analysis (ideal geometry)",
)
parser = parsing.set_parser_default(
    parser, "aggregateGroups", ["Diboson", "Top", "Wtaunu", "Wmunu"]
)
parser = parsing.set_parser_default(parser, "excludeProcs", ["QCD", "DYlowMass"])
parser = parsing.set_parser_default(
    parser, "pt", binning.get_default_ptbins(analysis_label)
)
args = parser.parse_args()

logger = logging.setup_logger(__file__, args.verbose, args.noColorLogger)

if args.responseGenBinning != "none" and not args.unfolding:
    raise ValueError("--responseGenBinning needs --unfolding")

if args.dxybsVeto > 0 and args.dxybsVeto < args.dxybs:
    raise ValueError("When using together '--dxybsVeto X --dxybs Y' it must be X > Y.")

if args.cvhEfficiencyHists and (
    args.muonCorrData != "none" or args.muonCorrMC != "none"
):
    # the momentum corrections are built on the CVH refit, so a muon whose refit
    # failed gets a garbage corrected pt and is thrown away by the selection: the
    # CVH-failing bin would then be empty by construction
    raise ValueError(
        "'--cvhEfficiencyHists' requires '--muonCorrData none --muonCorrMC none', "
        f"got --muonCorrData {args.muonCorrData} --muonCorrMC {args.muonCorrMC}"
    )

if args.cvhEfficiencyHists and args.requirePixelHits:
    # Muon_cvhNValidPixelHits is 0 when the refit failed, same bias as above
    raise ValueError("'--cvhEfficiencyHists' is incompatible with '--requirePixelHits'")

if args.cvhEfficiencyHists and args.cvhBadModules == "veto":
    # the veto removes exactly the regions this histogram is meant to measure
    logger.warning(
        "'--cvhEfficiencyHists' is measuring the bad modules, disabling their veto "
        "(pass '--cvhBadModules none' explicitly to silence this)"
    )
    args.cvhBadModules = "none"

if args.cvhEfficiencyHists and (args.pt[1] > 25.0 or args.pt[2] < 65.0):
    logger.warning(
        f"The muon pt selection ({args.pt[1]}, {args.pt[2]}) does not cover the full pt range "
        "of the CVH efficiency histograms (25, 65), use e.g. '--pt 40 25 65' to fill it"
    )

thisAnalysis = (
    ROOT.wrem.AnalysisType.Dilepton
    if args.useDileptonTriggerSelection
    else ROOT.wrem.AnalysisType.Wlike
)
isoBranch = muon_selections.getIsoBranch(args.isolationDefinition)
era = args.era

datasets = getDatasets(
    maxFiles=args.maxFiles,
    filt=args.filterProcs,
    excl=args.excludeProcs,
    aux=args.auxiliaryProcs,
    nanoVersion=args.nanoVersion,
    base_path=args.dataPath,
    extended="msht20an3lo" not in args.pdfs,
    oneMCfileEveryN=args.oneMCfileEveryN,
    era=era,
)

# dilepton invariant mass cuts
if args.muonResponseFolded and (
    args.muonScaleVariation != "smearingWeightsSplines"
    or args.muonResponseSplines != "quantile"
    or args.noSmearing
):
    raise ValueError(
        "Option --muonResponseFolded needs '--muonScaleVariation smearingWeightsSplines' "
        "and '--muonResponseSplines quantile' (and the smearing, no --noSmearing)."
    )

mass_min, mass_max = binning.get_default_mz_window()

ewMassBins = binning.make_bw_binning(mass=91.1535, width=2.4932, initialStep=0.010)

if args.useTheoryAgnosticBinning:
    theoryAgnostic_axes, _ = binning.get_theoryAgnostic_axes(
        ptV_flow=True, absYV_flow=True, wlike=True
    )
    axis_ptV_thag = theoryAgnostic_axes[0]
    dilepton_ptV_binning = axis_ptV_thag.edges
else:
    dilepton_ptV_binning = binning.ptZ_binning if not args.finePtBinning else range(200)

if "yll" in args.axes:
    # use 20 quantiles in case "yll" is used as nominal axis
    edges_yll = binning.yll_20quantiles_binning
    edges_absYll = edges_yll[len(edges_yll) // 2 :]
    axis_yll = hist.axis.Variable(edges_yll, name="yll")
    axis_absYll = hist.axis.Variable(edges_absYll, name="absYll", underflow=False)
else:
    axis_yll = hist.axis.Regular(100, -2.5, 2.5, name="yll")
    axis_absYll = hist.axis.Regular(50, 0.0, 2.5, name="absYll", underflow=False)

# available axes for dilepton validation plots
all_axes = {
    "mll": hist.axis.Variable(
        [
            60,
            70,
            75,
            78,
            80,
            82,
            84,
            85,
            86,
            87,
            88,
            89,
            90,
            91,
            92,
            93,
            94,
            95,
            96,
            97,
            98,
            100,
            102,
            105,
            110,
            120,
        ],
        name="mll",
    ),
    "yll": axis_yll,
    "absYll": axis_absYll,
    "ptll": hist.axis.Variable(dilepton_ptV_binning, name="ptll", underflow=False),
    "etaPlus": hist.axis.Variable([-2.4, -1.2, -0.3, 0.3, 1.2, 2.4], name="etaPlus"),
    "etaMinus": hist.axis.Variable([-2.4, -1.2, -0.3, 0.3, 1.2, 2.4], name="etaMinus"),
    "etaRegionSign": hist.axis.Regular(
        3, 0, 3, name="etaRegionSign", underflow=False, overflow=False
    ),
    "etaRegionRange": hist.axis.Regular(
        3, 0, 3, name="etaRegionRange", underflow=False, overflow=False
    ),
    "absEtaPlus": hist.axis.Regular(8, 0, 2.4, name="absEtaPlus"),
    "absEtaMinus": hist.axis.Regular(8, 0, 2.4, name="absEtaMinus"),
    "etaAbsEta": hist.axis.Variable(
        [
            -2.4,
            -2.0,
            -1.6,
            -1.4,
            -1.2,
            -1.0,
            -0.6,
            0.0,
            0.6,
            1.0,
            1.2,
            1.4,
            1.6,
            2.0,
            2.4,
        ],
        name="etaAbsEta",
    ),
    "etaSum": hist.axis.Regular(12, -4.8, 4.8, name="etaSum"),
    "etaDiff": hist.axis.Variable(
        [-4.8, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 4.8], name="etaDiff"
    ),
    "ptPlus": hist.axis.Regular(int(args.pt[0]), args.pt[1], args.pt[2], name="ptPlus"),
    "ptMinus": hist.axis.Regular(
        int(args.pt[0]), args.pt[1], args.pt[2], name="ptMinus"
    ),
    "cosThetaStarll": hist.axis.Regular(
        200 if args.makeCSQuantileHists else 20,
        -1.0,
        1.0,
        name="cosThetaStarll",
        underflow=False,
        overflow=False,
    ),
    "phiStarll": hist.axis.Regular(
        200 if args.makeCSQuantileHists else 20,
        -math.pi,
        math.pi,
        circular=True,
        name="phiStarll",
    ),
    # "charge": hist.axis.Regular(2, -2., 2., underflow=False, overflow=False, name = "charge") # categorical axes in python bindings always have an overflow bin, so use a regular
    "massVgen": hist.axis.Variable(ewMassBins, name="massVgen"),
    "ewMll": hist.axis.Variable(ewMassBins, name="ewMll"),
    "ewMlly": hist.axis.Variable(ewMassBins, name="ewMlly"),
    "ewLogDeltaM": hist.axis.Regular(100, -10, 4, name="ewLogDeltaM"),
    "trigMuons_abseta0": hist.axis.Regular(
        3, 0.0, 2.4, name="trigMuons_abseta0", underflow=False
    ),
    "nonTrigMuons_eta0": hist.axis.Regular(
        int(args.eta[0]), args.eta[1], args.eta[2], name="nonTrigMuons_eta0"
    ),
    "nonTrigMuons_pt0": hist.axis.Regular(
        int(args.pt[0]), args.pt[1], args.pt[2], name="nonTrigMuons_pt0"
    ),
    "nonTrigMuons_charge0": hist.axis.Regular(
        2, -2.0, 2.0, underflow=False, overflow=False, name="nonTrigMuons_charge0"
    ),
    "ptll_resolution": hist.axis.Regular(1000, -1, 1, name="ptll_resolution"),
}

auxiliary_gen_axes = [
    "massVgen",  # preFSR variables
    "ewMll",
    "ewMlly",
    "ewLogDeltaM",  # ew variables
]

for a in args.axes:
    if a not in all_axes.keys():
        logger.error(
            f" {a} is not a known axes! Supported axes choices are {list(all_axes.keys())}"
        )

nominal_cols = args.axes

if args.csVarsHist:
    # in case CS variables are added to the main histogram, use optimized binning
    # CS variables will be binned in nxn quantiles; quantiles are computed in each bin of args.axes as provided by the quantile_file
    n_quantiles = 8
    all_axes["cosThetaStarll_quantile"] = hist.axis.Regular(
        n_quantiles,
        0,
        1,
        name="cosThetaStarll_quantile",
        underflow=False,
        overflow=False,
    )
    all_axes["phiStarll_quantile"] = hist.axis.Regular(
        n_quantiles,
        0,
        1,
        name="phiStarll_quantile",
        underflow=False,
        overflow=False,
    )

    quantile_file = f"{common.data_dir}/angularCoefficients/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_csQuantiles.hdf5"
    quantile_helper_csVars = make_quantile_helper(
        quantile_file,
        ["cosThetaStarll", "phiStarll"],
        ["ptll", "absYll"],
        name="nominal_csQuantiles",
        processes=["Zmumu_2016PostVFP"],
        n_quantiles=[n_quantiles],
    )

    nominal_cols += ["cosThetaStarll_quantile", "phiStarll_quantile"]

nominal_axes = [all_axes[a] for a in nominal_cols]

if args.unfolding:
    add_helicity_axis = "helicitySig" in args.unfoldingAxes

    if args.unfoldingInclusive:
        cutsmap = {"fiducial": "masswindow"}
    else:
        cutsmap = {
            "pt_min": args.pt[1],
            "pt_max": args.pt[2],
            "abseta_max": args.eta[2],
            "mass_min": mass_min,
            "mass_max": mass_max,
        }

    response_gen_edges = None
    response_corr_edges = None
    if args.responseGenBinning == "theoryCorr":
        if not args.theoryCorr or not args.poiAsNoi:
            raise ValueError(
                "--responseGenBinning theoryCorr needs --theoryCorr and --poiAsNoi "
                "(the reco x gen histogram only exists in the poi-as-noi path)"
            )
        # The correction is applied as a bin lookup on its own grid, so a response
        # on that grid folds a prediction of the same correction exactly. qT keeps
        # the correction's full range; |Y| stops at the gen acceptance edge.
        response_corr_edges = theory_corrections.get_corr_grid_edges(
            args.theoryCorr[0], "Z"
        )
        y_max = max(all_axes["yll"].edges)
        abs_y_edges = [e for e in response_corr_edges["absY"] if e <= y_max + 1e-9]
        if abs(abs_y_edges[-1] - y_max) > 1e-9:
            raise ValueError(
                f"The |Y| acceptance edge {y_max} is not an edge of the absY grid of "
                f"{args.theoryCorr[0]}"
            )
        response_gen_edges = {
            "ptVGen": list(response_corr_edges["qT"]),
            "absYVGen": abs_y_edges,
        }

    unfolder_z = unfolding_tools.UnfolderZ(
        reco_axes_edges={a: all_axes[a].edges for a in args.axes},
        unfolding_axes_names=args.unfoldingAxes,
        unfolding_levels=args.unfoldingLevels,
        poi_as_noi=args.poiAsNoi,
        fitresult=args.fitresult,
        cutsmap=cutsmap,
        response_gen_edges=response_gen_edges,
        response_corr_edges=response_corr_edges,
    )

    if not args.poiAsNoi:
        datasets = unfolding_tools.add_out_of_acceptance(datasets, group="Zmumu")

# define helpers
muon_prefiring_helper, muon_prefiring_helper_stat, muon_prefiring_helper_syst = (
    muon_prefiring.make_muon_prefiring_helpers(era=era)
)

if args.skipByHelicityCorrection:
    helicity_smoothing_helpers_procs = {}
else:
    procs = [
        p
        for p, grp in (("W", samples.wprocs), ("Z", samples.zprocs))
        if any(d.name in grp for d in datasets)
    ]
    helicity_smoothing_helpers_procs = (
        theory_corrections.make_helicity_smoothing_helpers(
            args.pdfs, args.theoryCorr, procs=procs
        )
    )

# extra axes which can be used to label tensor_axes
if args.binnedScaleFactors:
    logger.info("Using binned scale factors and uncertainties")
    # might never use it really anymore, but let's warn the user that this is obsolete
    logger.warning(
        "Only SF with no uT dependence are implemented, and the treatment for trigger is like Wlike"
    )
    # add usePseudoSmoothing=True for tests with Asimov
    muon_efficiency_helper, muon_efficiency_helper_syst, muon_efficiency_helper_stat = (
        muon_efficiencies_binned.make_muon_efficiency_helpers_binned(
            filename=args.sfFile, era=era, max_pt=args.pt[2], is_w_like=True
        )
    )
else:
    logger.info("Using smoothed scale factors and uncertainties")
    muon_efficiency_helper, muon_efficiency_helper_syst, muon_efficiency_helper_stat = (
        muon_efficiencies_smooth.make_muon_efficiency_helpers_smooth(
            filename=args.sfFile,
            era=era,
            max_pt=args.pt[2],
            what_analysis=thisAnalysis,
            isoEfficiencySmoothing=args.isoEfficiencySmoothing,
            smooth3D=args.smooth3dsf,
            isoDefinition=args.isolationDefinition,
        )
    )
logger.info(f"SF file: {args.sfFile}")

muon_efficiency_helper_syst_altBkg = {}
for es in common.muonEfficiency_altBkgSyst_effSteps:
    altSFfile = args.sfFile.replace(".root", "_altBkg.root")
    logger.info(f"Additional SF file for alternate syst with {es}: {altSFfile}")
    muon_efficiency_helper_syst_altBkg[es] = (
        muon_efficiencies_smooth.make_muon_efficiency_helpers_smooth_altSyst(
            filename=altSFfile,
            era=era,
            what_analysis=thisAnalysis,
            max_pt=args.pt[2],
            effStep=es,
        )
    )

pileup_helper = pileup.make_pileup_helper(era=era)
vertex_helper = vertex.make_vertex_helper(era=era)

calib_filepaths = common.calib_filepaths
closure_filepaths = common.closure_filepaths
diff_weights_helper = (
    muon_calibration.make_response_weight_helper(args)
    if (args.muonScaleVariation == "smearingWeightsSplines" or args.validationHists)
    else None
)
(
    mc_jpsi_crctn_helper,
    data_jpsi_crctn_helper,
    mc_jpsi_crctn_unc_helper,
    data_jpsi_crctn_unc_helper,
) = muon_calibration.make_jpsi_crctn_helpers(
    calib_filepaths,
    muon_corr_mc=args.muonCorrMC,
    muon_corr_data=args.muonCorrData,
    scale_var_method=args.muonScaleVariation,
    scale_A=args.scale_A,
    scale_e=args.scale_e,
    scale_M=args.scale_M,
    make_uncertainty_helper=True,
    smearing=not args.noSmearing,
)
z_non_closure_parametrized_helper, z_non_closure_binned_helper = (
    muon_calibration.make_Z_non_closure_helpers(
        args, calib_filepaths, closure_filepaths
    )
)

mc_calibration_helper, data_calibration_helper, calibration_uncertainty_helper = (
    muon_calibration.make_muon_calibration_helpers(args, era=era)
)

closure_unc_helper = muon_calibration.make_closure_uncertainty_helper(
    common.closure_filepaths["parametrized"],
    scale_var_method=args.muonScaleVariation,
    smearing=not args.noSmearing,
)
closure_unc_helper_A = muon_calibration.make_uniform_closure_uncertainty_helper(
    0,
    common.correlated_variation_base_size["A"],
    scale_var_method=args.muonScaleVariation,
    smearing=not args.noSmearing,
)
closure_unc_helper_M = muon_calibration.make_uniform_closure_uncertainty_helper(
    2,
    common.correlated_variation_base_size["M"],
    scale_var_method=args.muonScaleVariation,
    smearing=not args.noSmearing,
)

smearing_helper, smearing_uncertainty_helper = (
    (None, None)
    if args.noSmearing
    else muon_calibration.make_muon_smearing_helpers(
        scale_var_method=args.muonScaleVariation,
    )
)

folded_response_helpers = (
    muon_calibration.make_folded_response_helpers(
        diff_weights_helper,
        resolution_helper=smearing_uncertainty_helper,
        scale_helpers={
            "muonScaleSyst_responseWeights": data_jpsi_crctn_unc_helper,
            "muonScaleClosSyst_responseWeights": closure_unc_helper,
            "muonScaleClosASyst_responseWeights": closure_unc_helper_A,
            "muonScaleClosMSyst_responseWeights": closure_unc_helper_M,
        },
        ipw=args.muonResponseFoldedPWindowFloor > 0,
        pwindow_floor=max(args.muonResponseFoldedPWindowFloor, 0.0),
        n_legs=2,
    )
    if args.muonResponseFolded
    else None
)

smearinggradhelper = muon_calibration.make_smearing_grad_helper()

bias_helper = muon_calibration.make_muon_bias_helpers(args)

(
    pixel_multiplicity_helper,
    pixel_multiplicity_uncertainty_helper,
    pixel_multiplicity_uncertainty_helper_stat,
) = muon_calibration.make_pixel_multiplicity_helpers(
    reverse_variations=args.reweightPixelMultiplicity,
    weights=args.pixelMultiplicityWeights,
    require_pixel_hits=args.requirePixelHits,
)

if args.nToysMC > 0:
    seed_data = 2 * args.randomSeedForToys
    seed_mc = 2 * args.randomSeedForToys + 1
    toy_helper_data = ROOT.wrem.ToyHelper(
        args.nToysMC, seed_data, 1, ROOT.ROOT.GetThreadPoolSize()
    )
    toy_helper_mc = ROOT.wrem.ToyHelper(
        args.nToysMC,
        seed_mc,
        args.varianceScalingForToys,
        ROOT.ROOT.GetThreadPoolSize(),
    )
    axis_toys = hist.axis.Integer(
        0, args.nToysMC, underflow=False, overflow=False, name="toys"
    )
if args.splitSampleInN > 1:
    seed_mc_split = 2 * args.randomSeedForSplit + 2
    rand_helper_mc = ROOT.wrem.RandomUniformHelper(
        args.splitSampleInN, seed_mc_split, ROOT.ROOT.GetThreadPoolSize()
    )
    axis_split = hist.axis.Integer(
        0,
        args.splitSampleInN,
        underflow=False,
        overflow=False,
        name="sample_split",
    )
if args.jackknifeN > 0:
    seed_mc_jackknife = 2 * args.randomSeedForJackknife + 1
    jackknife_helper = ROOT.wrem.JackknifeHelper(
        args.jackknifeN,
        args.jackknifeEfficiency,
        seed_mc_jackknife,
        ROOT.ROOT.GetThreadPoolSize(),
    )
    axis_jackknife = hist.axis.Integer(
        0, args.jackknifeN, underflow=False, overflow=False, name="jackknife_sample"
    )

procs_v = [d.name for d in datasets if d.name in samples.vprocs]
theory_corrs = [*args.theoryCorr, *args.ewTheoryCorr]
corr_helpers = theory_corrections.load_corr_helpers(procs_v, theory_corrs)
if args.quarkMassCorr:
    procs_z = [d.name for d in datasets if d.name in samples.zprocs]
    corr_helpers_quark_mass = theory_corrections.load_corr_helpers(
        procs_z, args.quarkMassCorr
    )
    for proc, helper_map in corr_helpers_quark_mass.items():
        corr_helpers.setdefault(proc, {})
        corr_helpers[proc].update(helper_map)

# recoil calibration inputs and validation histograms (--recoilHists), as in the W-like
recoilHelper = None
if args.recoilHists and not args.noRecoil:
    from wremnants.production import recoil_tools

    recoilHelper = recoil_tools.Recoil("highPU", args, flavor="mumu")


def build_graph(df, dataset):
    logger.info(f"build graph for dataset: {dataset.name}")
    results = []
    df = nano_compat.define_nano_compat(df, args.nanoVersion)
    isW = dataset.name in samples.wprocs
    isZ = dataset.name in samples.zprocs
    isWorZ = isW or isZ

    if isWorZ and dataset.name[0] in helicity_smoothing_helpers_procs.keys():
        helicity_smoothing_helpers = helicity_smoothing_helpers_procs[dataset.name[0]]
    else:
        helicity_smoothing_helpers = {}

    cvh_helper = data_calibration_helper if dataset.is_data else mc_calibration_helper
    jpsi_helper = data_jpsi_crctn_helper if dataset.is_data else mc_jpsi_crctn_helper
    if dataset.is_data:
        df = df.DefinePerSample("weight", "1.0")
    else:
        df = df.Define("weight", "std::copysign(1.0, genWeight)")

    df = df.DefinePerSample("unity", "1.0")
    df = df.Define(
        "isEvenEvent", f"event % 2 {'!=' if args.flipEventNumberSplitting else '=='} 0"
    )

    if args.nToysMC > 0:
        if dataset.is_data:
            df = df.Define("toyIdxs", toy_helper_data, ["rdfslot_"])
        else:
            df = df.Define("toyIdxs", toy_helper_mc, ["rdfslot_"])

    if args.splitSampleInN > 1 and not dataset.is_data:
        df = df.Define("sample_n", rand_helper_mc, ["rdfslot_"])

    if args.jackknifeN > 0 and not dataset.is_data:
        df = df.Define("jackknife_sample", jackknife_helper, ["rdfslot_"])

    weightsum = df.SumAndCount("weight")

    axes = nominal_axes
    cols = nominal_cols

    if args.addRunAxis and dataset.is_data:
        run_edges = binning.run_edges
        axes = [
            *axes,
            hist.axis.Variable(
                run_edges + 0.5, name="run", underflow=False, overflow=False
            ),
        ]
        cols = [*cols, "run"]

    if args.unfolding and dataset.group == "Zmumu":
        df = unfolder_z.add_gen_histograms(
            args,
            df,
            results,
            dataset,
            corr_helpers,
            helicity_smoothing_helpers=helicity_smoothing_helpers,
        )

        if not unfolder_z.poi_as_noi:
            axes = [
                *nominal_axes,
                *unfolder_z.unfolding_axes[unfolder_z.unfolding_levels[-1]],
            ]
            cols = [
                *nominal_cols,
                *unfolder_z.unfolding_cols[unfolder_z.unfolding_levels[-1]],
            ]

    if args.xnormOnly:
        return results, weightsum

    if not args.noAuxiliaryHistograms and isZ and len(auxiliary_gen_axes):
        # gen level variables before selection
        df_gen = df
        df_gen = df_gen.DefinePerSample("exp_weight", "1.0")
        df_gen = theory_corrections.define_theory_weights_and_corrs(
            df_gen,
            dataset.name,
            corr_helpers,
            args,
            helicity_smoothing_helpers=helicity_smoothing_helpers,
        )

        for obs in auxiliary_gen_axes:
            results.append(
                df_gen.HistoBoost(
                    f"gen_{obs}", [all_axes[obs]], [obs, "nominal_weight"]
                )
            )
            systematics.add_theory_hists(
                results,
                df_gen,
                args,
                dataset.name,
                corr_helpers,
                helicity_smoothing_helpers,
                [all_axes[obs]],
                [obs],
                base_name=f"gen_{obs}",
                for_wmass=False,
            )

    df = df.Filter(muon_selections.hlt_string(era))

    df = muon_selections.veto_electrons(df)
    df = muon_selections.apply_met_filters(df)

    df = muon_calibration.define_corrected_muons(
        df, cvh_helper, jpsi_helper, args, dataset, smearing_helper, bias_helper
    )

    if args.cvhBadModules == "veto":
        # CVH refit efficiency holes (badly aligned modules, incl. TIB-L2 detId
        # 369141860): remove the affected (eta,phi') rectangles from data and MC
        # alike, so the data-only refit inefficiency needs no correction.
        # Disabled by the checks above when measuring that inefficiency.
        df = muon_efficiencies_cvh.apply_bad_module_veto(df, etaCut=args.vetoRecoEta)

    df = muon_selections.select_veto_muons(
        df,
        nMuons=2,
        etaCut=args.vetoRecoEta,
        staPtCut=args.vetoRecoStaPt,
        dxybsCut=args.dxybsVeto if args.dxybsVeto > 0 else args.dxybs,
    )
    isoThreshold = args.isolationThreshold
    passIsoBoth = args.muonIsolation[0] + args.muonIsolation[1] == 2
    df = muon_selections.select_good_muons(
        df,
        args.pt[1],
        args.pt[2],
        dataset.group,
        nMuons=2,
        use_trackerMuons=args.trackerMuons,
        use_isolation=passIsoBoth,
        isoBranch=isoBranch,
        isoThreshold=isoThreshold,
        requirePixelHits=args.requirePixelHits,
        dxybsCut=args.dxybs,
    )

    df = muon_selections.define_trigger_muons(
        df, dilepton=args.useDileptonTriggerSelection
    )

    # iso cut applied here, if requested, because it needs the definition of trigMuons and nonTrigMuons from muon_selections.define_trigger_muons
    if not passIsoBoth:
        df = muon_selections.apply_iso_muons(
            df, args.muonIsolation[0], args.muonIsolation[1], isoBranch, isoThreshold
        )

    df = df.Define("trigMuons_passIso0", f"{isoBranch}[trigMuons][0] < {isoThreshold}")
    df = df.Define(
        "nonTrigMuons_passIso0", f"{isoBranch}[nonTrigMuons][0] < {isoThreshold}"
    )

    df = muon_selections.select_z_candidate(df, mass_min, mass_max)

    df = muon_selections.select_standalone_muons(
        df, dataset, args.trackerMuons, "trigMuons"
    )
    df = muon_selections.select_standalone_muons(
        df, dataset, args.trackerMuons, "nonTrigMuons"
    )

    if args.useDileptonTriggerSelection:
        df = muon_selections.apply_triggermatching_muon(
            df, dataset, "trigMuons", "nonTrigMuons", era=era
        )
        df = df.Alias("muonsMinus_pt0", "trigMuons_pt0")
        df = df.Alias("muonsPlus_pt0", "nonTrigMuons_pt0")
        df = df.Alias("muonsMinus_eta0", "trigMuons_eta0")
        df = df.Alias("muonsPlus_eta0", "nonTrigMuons_eta0")
        df = df.Alias("muonsMinus_mom4", "trigMuons_mom4")
        df = df.Alias("muonsPlus_mom4", "nonTrigMuons_mom4")
    else:
        df = muon_selections.apply_triggermatching_muon(
            df, dataset, "trigMuons", era=era
        )
        df = df.Define("trigMuon_isNegative", "trigMuons_charge0 == -1")
        df = df.Define(
            "muonsMinus_pt0", "trigMuon_isNegative ? trigMuons_pt0 : nonTrigMuons_pt0"
        )
        df = df.Define(
            "muonsPlus_pt0", "trigMuon_isNegative ? nonTrigMuons_pt0 : trigMuons_pt0"
        )
        df = df.Define(
            "muonsMinus_eta0",
            "trigMuon_isNegative ? trigMuons_eta0 : nonTrigMuons_eta0",
        )
        df = df.Define(
            "muonsPlus_eta0", "trigMuon_isNegative ? nonTrigMuons_eta0 : trigMuons_eta0"
        )
        df = df.Define(
            "muonsMinus_mom4",
            "trigMuon_isNegative ? trigMuons_mom4 : nonTrigMuons_mom4",
        )
        df = df.Define(
            "muonsPlus_mom4", "trigMuon_isNegative ? nonTrigMuons_mom4 : trigMuons_mom4"
        )

    useTnpMuonVarForSF = args.useTnpMuonVarForSF
    # in principle these are only needed for MC,
    # but one may want to compare tnp and corrected variables also for data
    if useTnpMuonVarForSF:
        df = df.Define("trigMuons_tnpPt0", "Muon_pt[trigMuons][0]")
        df = df.Define("trigMuons_tnpEta0", "Muon_eta[trigMuons][0]")
        df = df.Define("trigMuons_tnpCharge0", "Muon_charge[trigMuons][0]")
        df = df.Define("nonTrigMuons_tnpPt0", "Muon_pt[nonTrigMuons][0]")
        df = df.Define("nonTrigMuons_tnpEta0", "Muon_eta[nonTrigMuons][0]")
        df = df.Define("nonTrigMuons_tnpCharge0", "Muon_charge[nonTrigMuons][0]")
    else:
        df = df.Alias("trigMuons_tnpPt0", "trigMuons_pt0")
        df = df.Alias("trigMuons_tnpEta0", "trigMuons_eta0")
        df = df.Alias("trigMuons_tnpCharge0", "trigMuons_charge0")
        df = df.Alias("nonTrigMuons_tnpPt0", "nonTrigMuons_pt0")
        df = df.Alias("nonTrigMuons_tnpEta0", "nonTrigMuons_eta0")
        df = df.Alias("nonTrigMuons_tnpCharge0", "nonTrigMuons_charge0")
        #

    df = df.Define("ptll", "ll_mom4.pt()")
    df = df.Define("yll", "ll_mom4.Rapidity()")
    df = df.Define("absYll", "std::fabs(yll)")
    # "renaming" to write out corresponding axis
    df = df.Alias("ptMinus", "muonsMinus_pt0")
    df = df.Alias("ptPlus", "muonsPlus_pt0")
    df = df.Alias("etaMinus", "muonsMinus_eta0")
    df = df.Alias("etaPlus", "muonsPlus_eta0")
    df = df.Define("absEtaMinus", "std::fabs(etaMinus)")
    df = df.Define("absEtaPlus", "std::fabs(etaPlus)")
    df = df.Define("etaAbsEta", "absEtaMinus > absEtaPlus ? etaMinus : etaPlus")

    df = df.Define(
        "etaRegionRange",
        "(std::abs(muonsPlus_eta0) > 0.9) + (std::abs(muonsMinus_eta0) > 0.9)",
    )  # eta region: 0: barrel-barrel, 1: endcap-barrel, 2: endcap-endcap
    df = df.Define(
        "etaRegionSign", "(muonsPlus_eta0 > 0) + (muonsMinus_eta0 > 0)"
    )  # eta region: 0: both muons in negative eta, 1: one muon in negative eta, 2: both muons in positive eta

    df = df.Define("etaSum", "muonsPlus_eta0 + muonsMinus_eta0")
    df = df.Define("etaDiff", "muonsPlus_eta0 - muonsMinus_eta0")  # plus - minus

    df = df.Define(
        "csSineCosThetaPhill",
        "wrem::csSineCosThetaPhi(muonsPlus_mom4, muonsMinus_mom4)",
    )
    df = df.Define("cosThetaStarll", "csSineCosThetaPhill.costheta")
    df = df.Define("phiStarll", "csSineCosThetaPhill.phi()")

    if args.csVarsHist:
        for c, h, a in (
            (
                "phiStarll_quantile",
                quantile_helper_csVars[0],
                ["phiStarll", "ptll", "absYll"],
            ),
            (
                "cosThetaStarll_quantile",
                quantile_helper_csVars[1],
                ["cosThetaStarll", "phiStarll", "ptll", "absYll"],
            ),
        ):
            if [a for a in h.axes.name] != a:
                raise RuntimeError(
                    f"Invalid helper axes: {[a for a in h.axes.name]} != {a}"
                )

            df = df.Define(c, h, a)

    # TODO might need to add an explicit cut on trigMuons_pt0 in case nominal pt range
    # extends below 26 GeV e.g. for calibration test purposes
    df = df.Define("trigMuons_abseta0", "std::fabs(trigMuons_eta0)")

    if dataset.is_data:
        df = df.DefinePerSample("nominal_weight", "1.0")
        cvhName = "cvh"
    else:
        cvhName = "cvhideal"

    axis_eta = hist.axis.Regular(int(args.eta[0]), args.eta[1], args.eta[2], name="eta")
    axis_pt = hist.axis.Regular(int(args.pt[0]), args.pt[1], args.pt[2], name="pt")
    axis_charge = binning.axis_charge
    axis_nvalidpixel = hist.axis.Integer(0, 10, name="nvalidpixel")

    df = df.Define(
        f"trigMuons_{cvhName}NValidPixelHits0",
        f"Muon_{cvhName}NValidPixelHits[trigMuons][0]",
    )
    df = df.Define(
        f"nonTrigMuons_{cvhName}NValidPixelHits0",
        f"Muon_{cvhName}NValidPixelHits[nonTrigMuons][0]",
    )

    logger.debug(f"Define weights and store nominal histograms")

    if dataset.is_data:
        if args.nToysMC > 0:
            axes = [*axes, axis_toys]
            cols = [*cols, "toyIdxs"]
        results.append(df.HistoBoost("nominal", axes, cols))
    else:
        df = df.Define("weight_pu", pileup_helper, ["Pileup_nTrueInt"])
        df = df.Define("weight_vtx", vertex_helper, ["GenVtx_z", "Pileup_nTrueInt"])

        if era == "2016PostVFP":
            df = df.Define(
                "weight_newMuonPrefiringSF",
                muon_prefiring_helper,
                [
                    "Muon_correctedEta",
                    "Muon_correctedPt",
                    "Muon_correctedPhi",
                    "Muon_correctedCharge",
                    "Muon_looseId",
                ],
            )
            weight_expr = (
                "weight_pu*weight_newMuonPrefiringSF*L1PreFiringWeight_ECAL_Nom"
            )
        else:
            weight_expr = (
                "weight_pu*L1PreFiringWeight_Muon_Nom*L1PreFiringWeight_ECAL_Nom"
            )

        if not args.noVertexWeight:
            weight_expr += "*weight_vtx"

        muonVarsForSF = [
            "tnpPt0",
            "tnpEta0",
            "SApt0",
            "SAeta0",
            "tnpUT0",
            "tnpCharge0",
            "passIso0",
        ]
        if args.useDileptonTriggerSelection:
            muonVarsForSF.append("passTrigger0")
        # careful, first all trig variables, then all nonTrig
        columnsForSF = [
            f"{t}Muons_{v}" for t in ["trig", "nonTrig"] for v in muonVarsForSF
        ]

        df = muon_selections.define_muon_uT_variable(
            df,
            isWorZ,
            smooth3dsf=args.smooth3dsf,
            colNamePrefix="trigMuons",
            addWithTnpMuonVar=useTnpMuonVarForSF,
        )
        df = muon_selections.define_muon_uT_variable(
            df,
            isWorZ,
            smooth3dsf=args.smooth3dsf,
            colNamePrefix="nonTrigMuons",
            addWithTnpMuonVar=useTnpMuonVarForSF,
        )
        # ut is defined in muon_selections.define_muon_uT_variable
        if not useTnpMuonVarForSF:
            df = df.Alias("trigMuons_tnpUT0", "trigMuons_uT0")
            df = df.Alias("nonTrigMuons_tnpUT0", "nonTrigMuons_uT0")

        if not args.smooth3dsf:
            columnsForSF.remove("trigMuons_tnpUT0")
            columnsForSF.remove("nonTrigMuons_tnpUT0")

        if not args.noScaleFactors:
            # FIXME: add flags for pass_trigger for both leptons
            df = df.Define(
                "weight_fullMuonSF_withTrackingReco",
                muon_efficiency_helper,
                columnsForSF,
            )
            weight_expr += "*weight_fullMuonSF_withTrackingReco"

            if args.cvhBadModules == "sf":
                # alternative to the geometric veto applied above: downweight MC
                # in the affected (eta,phi') cells by the measured data/MC
                # efficiency ratio. See muon_efficiencies_cvh.hpp; charge/pt undo
                # the track bending.
                df, _ = muon_efficiencies_cvh.define_cvh_weight(
                    df,
                    [
                        (
                            "trigMuons_eta0",
                            "trigMuons_phi0",
                            "trigMuons_charge0",
                            "trigMuons_pt0",
                        ),
                        (
                            "nonTrigMuons_eta0",
                            "nonTrigMuons_phi0",
                            "nonTrigMuons_charge0",
                            "nonTrigMuons_pt0",
                        ),
                    ],
                )
                weight_expr += "*weight_cvhSF"

        # prepare inputs for pixel multiplicity helpers
        df, pixel_multiplicity_cols = (
            muon_calibration.define_pixel_multiplicity_cols_dimuon(
                df,
                cvhName,
                prob_helper=pixel_multiplicity_helper.prob_helper,
                require_prompt="tau" not in dataset.name,
            )
        )

        if args.reweightPixelMultiplicity:
            df = df.Define(
                "weight_pixel_multiplicity",
                pixel_multiplicity_helper,
                pixel_multiplicity_cols.of(pixel_multiplicity_helper),
            )
            weight_expr += "*weight_pixel_multiplicity"

        if dataset.group == "Top":
            # NNLO QCD + NLO EW over POWHEG+Pythia8, applied to the ttbar samples
            df = top_corrections.define_top_pt_weight(df, dataset.name)
            weight_expr += "*topPtWeight"

        logger.debug(f"Experimental weight defined: {weight_expr}")
        df = df.Define("exp_weight", weight_expr)
        df = theory_corrections.define_theory_weights_and_corrs(
            df,
            dataset.name,
            corr_helpers,
            args,
            helicity_smoothing_helpers=helicity_smoothing_helpers,
        )

        results.append(
            df.HistoBoost(
                "weight",
                [hist.axis.Regular(100, -2, 2)],
                ["nominal_weight"],
                storage=hist.storage.Double(),
            )
        )

        if args.nToysMC > 0 or args.splitSampleInN > 1 or args.jackknifeN > 1:
            results.append(
                df.HistoBoost("nominal_asimov", axes, [*cols, "nominal_weight"])
            )
        if args.nToysMC > 0:
            axes = [*axes, axis_toys]
            cols = [*cols, "toyIdxs"]
        if args.splitSampleInN > 1:
            axes = [*axes, axis_split]
            cols = [*cols, "sample_n"]
        if args.jackknifeN > 1:
            axes = [*axes, axis_jackknife]
            cols = [*cols, "jackknife_sample"]
        if args.mcStatFolds > 1:
            # the nominal and all its variations booked from axes and cols below
            df, axes, cols = mcstat_folds.add_mc_stat_fold_axis(
                df, axes, cols, args.mcStatFolds, args.mcStatFoldSeed
            )

        results.append(df.HistoBoost("nominal", axes, [*cols, "nominal_weight"]))

        if dataset.group == "Top":
            # the size of the top pt reweighting itself is taken as its uncertainty
            df = df.Define("nominal_weight_noTopPt", "nominal_weight/topPtWeight")
            systematics.add_syst_hist(
                results,
                df,
                "nominal_topPtNNLO",
                axes,
                [*cols, "nominal_weight_noTopPt"],
            )

        if isZ:
            # theory agnostic stuff
            theoryAgnostic_axes, theoryAgnostic_cols = binning.get_theoryAgnostic_axes(
                ptV_bins=[],
                absYV_bins=[],
                ptV_flow=True,
                absYV_flow=True,
                wlike=True,
            )
            axis_helicity = binning.axis_helicity_multidim

            df_theory_agnostic = theoryAgnostic_tools.define_helicity_weights(
                df, is_z=True
            )
            noiAsPoiHistName = common.hist_name("nominal", syst="yieldsTheoryAgnostic")
            logger.debug(
                f"Creating special histogram '{noiAsPoiHistName}' for theory agnostic to treat POIs as NOIs"
            )
            results.append(
                df_theory_agnostic.HistoBoost(
                    noiAsPoiHistName,
                    [*axes, *theoryAgnostic_axes],
                    [*cols, *theoryAgnostic_cols, "nominal_weight_helicity"],
                    tensor_axes=[axis_helicity],
                )
            )

    if recoilHelper is not None:
        df = recoilHelper.recoil_Z_muons(df, results, dataset)

    # histograms for corrections/uncertainties for pixel hit multiplicity

    # hNValidPixelHitsTrig = df.HistoBoost("hNValidPixelHitsTrig", [axis_eta, axis_nvalidpixel], ["trigMuons_eta0", f"trigMuons_{cvhName}NValidPixelHits0", "nominal_weight"])
    # results.append(hNValidPixelHitsTrig)
    #
    # hNValidPixelHitsNonTrig = df.HistoBoost("hNValidPixelHitsNonTrig", [axis_eta, axis_nvalidpixel], ["nonTrigMuons_eta0", f"nonTrigMuons_{cvhName}NValidPixelHits0", "nominal_weight"])
    # results.append(hNValidPixelHitsNonTrig)

    hNValidPixelHitsTrig = df.HistoBoost(
        "hNValidPixelHitsTrig",
        [axis_eta, axis_pt, axis_charge, axis_nvalidpixel],
        [
            "trigMuons_eta0",
            "trigMuons_pt0",
            "trigMuons_charge0",
            f"trigMuons_{cvhName}NValidPixelHits0",
            "nominal_weight",
        ],
    )
    results.append(hNValidPixelHitsTrig)

    hNValidPixelHitsNonTrig = df.HistoBoost(
        "hNValidPixelHitsNonTrig",
        [axis_eta, axis_pt, axis_charge, axis_nvalidpixel],
        [
            "nonTrigMuons_eta0",
            "nonTrigMuons_pt0",
            "nonTrigMuons_charge0",
            f"nonTrigMuons_{cvhName}NValidPixelHits0",
            "nominal_weight",
        ],
    )
    results.append(hNValidPixelHitsNonTrig)

    if args.cvhEfficiencyHists:
        # Single-muon CVH refit efficiency: kinematics vs refit pass/fail, for data
        # and MC, to look for residual data/MC differences on top of the glued-module
        # hotspot correction (see muon_efficiencies_cvh.hpp).
        # Everything (selection and axes) uses the uncorrected muon kinematics, since
        # the corrected ones are undefined when the refit failed; this is enforced by
        # requiring '--muonCorr{Data,MC} none' above.
        # Filled once per muon, i.e. both muons of the Z candidate enter.
        cvhEffBranch = "cvh" if dataset.is_data else args.cvhEfficiencyBranchMC
        logger.info(
            f"CVH refit efficiency histograms using Muon_{cvhEffBranch}Pt > 0 as pass condition"
        )

        for mu in ["trigMuons", "nonTrigMuons"]:
            df = df.Define(f"{mu}_uncorrPt0", f"Muon_pt[{mu}][0]")
            df = df.Define(f"{mu}_uncorrEta0", f"Muon_eta[{mu}][0]")
            # nanoAOD phi is in [-pi,pi], the tracker modules are naturally in [0,2pi)
            df = df.Define(
                f"{mu}_uncorrPhi0",
                f"static_cast<float>(Muon_phi[{mu}][0] < 0.f ? Muon_phi[{mu}][0] + 2.f*M_PI : Muon_phi[{mu}][0])",
            )
            df = df.Define(f"{mu}_uncorrCharge0", f"Muon_charge[{mu}][0]")
            df = df.Define(
                f"{mu}_passCVH0", f"Muon_{cvhEffBranch}Pt[{mu}][0] > 0.f ? 1 : 0"
            )

        for v, t in (
            ("uncorrPt0", "float"),
            ("uncorrEta0", "float"),
            ("uncorrPhi0", "float"),
            ("uncorrCharge0", "int"),
            ("passCVH0", "int"),
        ):
            df = df.Define(
                f"cvhEffMuons_{v}",
                f"ROOT::VecOps::RVec<{t}>{{trigMuons_{v}, nonTrigMuons_{v}}}",
            )

        if dataset.is_data or args.noScaleFactors or args.cvhBadModules != "sf":
            df = df.Alias("cvhEff_weight", "nominal_weight")
        else:
            # undo the hotspot scale factor, this histogram is meant to measure it
            df = df.Define("cvhEff_weight", "nominal_weight/weight_cvhSF")

        results.append(
            df.HistoBoost(
                "cvhEfficiency",
                [
                    hist.axis.Regular(8, 25.0, 65.0, name="pt"),
                    hist.axis.Regular(96, -2.4, 2.4, name="eta"),
                    hist.axis.Regular(
                        72,
                        0.0,
                        2.0 * math.pi,
                        name="phi",
                        underflow=False,
                        overflow=False,
                    ),
                    axis_charge,
                    hist.axis.Integer(
                        0, 2, name="passCVH", underflow=False, overflow=False
                    ),
                ],
                [
                    "cvhEffMuons_uncorrPt0",
                    "cvhEffMuons_uncorrEta0",
                    "cvhEffMuons_uncorrPhi0",
                    "cvhEffMuons_uncorrCharge0",
                    "cvhEffMuons_passCVH0",
                    "cvhEff_weight",
                ],
            )
        )

    if args.unfolding and args.poiAsNoi and dataset.group == "Zmumu":
        unfolder_z.add_poi_as_noi_histograms(
            df,
            results,
            nominal_axes,
            nominal_cols,
        )

    if args.makeCSQuantileHists:
        results.append(
            df.HistoBoost(
                f"nominal_csQuantiles",
                [
                    all_axes[o]
                    for o in ["ptll", "absYll", "phiStarll", "cosThetaStarll"]
                ],
                ["ptll", "absYll", "phiStarll", "cosThetaStarll"],
            )
        )

    if not args.noAuxiliaryHistograms:
        for obs in [
            ["ptll", "yll"],
            "mll",
            "cosThetaStarll",
            "phiStarll",
            "etaPlus",
            "etaMinus",
            "ptPlus",
            "ptMinus",
        ]:
            if isinstance(obs, str):
                obs = [obs]
            obs_name = f"nominal_{'_'.join(obs)}"
            obs_axes = [all_axes[o] for o in obs]

            if dataset.is_data:
                results.append(df.HistoBoost(obs_name, obs_axes, obs))
            else:
                results.append(
                    df.HistoBoost(obs_name, obs_axes, [*obs, "nominal_weight"])
                )
                if isWorZ and not args.onlyMainHistograms:
                    df = systematics.add_theory_hists(
                        results,
                        df,
                        args,
                        dataset.name,
                        corr_helpers,
                        helicity_smoothing_helpers,
                        obs_axes,
                        obs,
                        base_name=obs_name,
                        for_wmass=False,
                    )

    if not args.noAuxiliaryHistograms and isZ:
        # gen level variables
        for obs in auxiliary_gen_axes:
            results.append(
                df.HistoBoost(
                    f"nominal_{obs}", [all_axes[obs]], [obs, "nominal_weight"]
                )
            )
            if not args.onlyMainHistograms:
                df = systematics.add_theory_hists(
                    results,
                    df,
                    args,
                    dataset.name,
                    corr_helpers,
                    helicity_smoothing_helpers,
                    [all_axes[obs]],
                    [obs],
                    base_name=f"nominal_{obs}",
                    for_wmass=False,
                )

    # test plots
    if args.validationHists:
        # resolution plot
        df = df.Define("ptll_relResolution", "(ptll - postfsrPTV)/postfsrPTV")
        df = df.Define("ptll_resolution", "(ptll - postfsrPTV)")
        results.append(
            df.HistoBoost(
                f"nominal_relResolution",
                [all_axes["ptll_resolution"], all_axes["ptll"], axis_absYll],
                ["ptll_resolution", "postfsrPTV", "absYll", "nominal_weight"],
            )
        )
        results.append(
            df.HistoBoost(
                f"nominal_resolution",
                [all_axes["ptll_resolution"], all_axes["ptll"], axis_absYll],
                ["ptll_resolution", "postfsrPTV", "absYll", "nominal_weight"],
            )
        )

    if args.validationHists and args.useDileptonTriggerSelection:
        df_plusTrig = df.Filter("trigMuons_passTrigger0")
        df_minusTrig = df.Filter("nonTrigMuons_passTrigger0")
        df_bothTrig = df.Filter("trigMuons_passTrigger0 && nonTrigMuons_passTrigger0")
        df_plusTrigOnly = df.Filter(
            "trigMuons_passTrigger0 && !nonTrigMuons_passTrigger0"
        )
        df_minusTrigOnly = df.Filter(
            "nonTrigMuons_passTrigger0 && !trigMuons_passTrigger0"
        )
        for obs in ["etaPlus", "etaMinus", "ptPlus", "ptMinus"]:
            if dataset.is_data:
                results.append(
                    df_plusTrig.HistoBoost(
                        f"nominal_{obs}_plusTrig", [all_axes[obs]], [obs]
                    )
                )
                results.append(
                    df_minusTrig.HistoBoost(
                        f"nominal_{obs}_minusTrig", [all_axes[obs]], [obs]
                    )
                )
                results.append(
                    df_bothTrig.HistoBoost(
                        f"nominal_{obs}_bothTrig", [all_axes[obs]], [obs]
                    )
                )
                results.append(
                    df_plusTrigOnly.HistoBoost(
                        f"nominal_{obs}_plusTrigOnly", [all_axes[obs]], [obs]
                    )
                )
                results.append(
                    df_minusTrigOnly.HistoBoost(
                        f"nominal_{obs}_minusTrigOnly", [all_axes[obs]], [obs]
                    )
                )
            else:
                results.append(
                    df_plusTrig.HistoBoost(
                        f"nominal_{obs}_plusTrig",
                        [all_axes[obs]],
                        [obs, "nominal_weight"],
                    )
                )
                results.append(
                    df_minusTrig.HistoBoost(
                        f"nominal_{obs}_minusTrig",
                        [all_axes[obs]],
                        [obs, "nominal_weight"],
                    )
                )
                results.append(
                    df_bothTrig.HistoBoost(
                        f"nominal_{obs}_bothTrig",
                        [all_axes[obs]],
                        [obs, "nominal_weight"],
                    )
                )
                results.append(
                    df_plusTrigOnly.HistoBoost(
                        f"nominal_{obs}_plusTrigOnly",
                        [all_axes[obs]],
                        [obs, "nominal_weight"],
                    )
                )
                results.append(
                    df_minusTrigOnly.HistoBoost(
                        f"nominal_{obs}_minusTrigOnly",
                        [all_axes[obs]],
                        [obs, "nominal_weight"],
                    )
                )

    if not dataset.is_data:

        df = df.Define(
            "Mupluscor_mom4",
            "trigMuons_charge0 == 1 ? trigMuons_mom4 : nonTrigMuons_mom4",
        )
        df = df.Define(
            "Muminuscor_mom4",
            "trigMuons_charge0 == -1 ? trigMuons_mom4 : nonTrigMuons_mom4",
        )

        df = df.Define(
            "parmgrads_k7",
            "wrem::parmgrads_k7_t(Mupluscor_mom4, Muminuscor_mom4, nominal_weight)",
        )
        df = df.Define(
            "parmgradsres_k3",
            smearinggradhelper,
            ["Mupluscor_mom4", "Muminuscor_mom4", "nominal_weight"],
        )

        df = df.Define(
            "etav", "std::array<double, 2>{Mupluscor_mom4.eta(), Muminuscor_mom4.eta()}"
        )
        df = df.Define(
            "phiv", "std::array<double, 2>{Mupluscor_mom4.phi(), Muminuscor_mom4.phi()}"
        )
        df = df.Define(
            "ptv", "std::array<double, 2>{Mupluscor_mom4.pt(), Muminuscor_mom4.pt()}"
        )

        axis_corr_eta = hist.axis.Regular(48, -2.4, 2.4, name="corr_eta")
        axis_corr_phi = hist.axis.Regular(
            1, -np.pi, np.pi, circular=True, name="corr_phi"
        )
        axis_corr_parms = hist.axis.StrCategory(
            ["A_k", "e_k", "M_k", "M_lambda", "A_phi", "e_phi", "M_phi"],
            name="corr_parms",
        )
        axis_res_parms = hist.axis.StrCategory(["a", "c", "b"], name="res_parms")

        # without the MC-stat fold axis, which would otherwise be the one dropped
        fold = common.mc_stat_fold_axis_name
        axes_nofold = [a for a in axes if a.name != fold]
        cols_nofold = [c for c in cols if c != fold]
        parmgrad_axes = [*axes_nofold[:-1], axis_corr_eta, axis_corr_phi]
        parmgrad_cols = [*cols_nofold[:-1], "etav", "phiv", "parmgrads_k7"]

        hparmgrads = df.HistoBoost(
            "hparmgrads", parmgrad_axes, parmgrad_cols, tensor_axes=[axis_corr_parms]
        )
        results.append(hparmgrads)

        parmgradres_axes = parmgrad_axes
        parmgradres_cols = [*cols_nofold[:-1], "etav", "phiv", "parmgradsres_k3"]

        hparmgradsres = df.HistoBoost(
            "hparmgradsres",
            parmgradres_axes,
            parmgradres_cols,
            tensor_axes=[axis_res_parms],
        )
        results.append(hparmgradsres)

    if not dataset.is_data and not args.onlyMainHistograms:

        df = systematics.add_muon_efficiency_unc_hists(
            results,
            df,
            muon_efficiency_helper_stat,
            muon_efficiency_helper_syst,
            axes,
            cols,
            what_analysis=thisAnalysis,
            smooth3D=args.smooth3dsf,
        )
        for es in common.muonEfficiency_altBkgSyst_effSteps:
            df = systematics.add_muon_efficiency_unc_hists_altBkg(
                results,
                df,
                muon_efficiency_helper_syst_altBkg[es],
                axes,
                cols,
                what_analysis=thisAnalysis,
                step=es,
            )

        df = systematics.add_L1Prefire_unc_hists(
            results,
            df,
            axes,
            cols,
            helper_stat=muon_prefiring_helper_stat,
            helper_syst=muon_prefiring_helper_syst,
        )

        if isWorZ:

            df = systematics.add_theory_hists(
                results,
                df,
                args,
                dataset.name,
                corr_helpers,
                helicity_smoothing_helpers,
                axes,
                cols,
                for_wmass=False,
            )

            reco_sel = "vetoMuonsPre"
            require_prompt = "tau" not in dataset.name
            df = muon_calibration.define_genFiltered_recoMuonSel(
                df, reco_sel, require_prompt
            )
            reco_sel_GF = muon_calibration.getColName_genFiltered_recoMuonSel(
                reco_sel, require_prompt
            )
            df = muon_calibration.define_matched_gen_muons_kinematics(df, reco_sel_GF)
            df = muon_calibration.calculate_matched_gen_muon_kinematics(df, reco_sel_GF)
            df = muon_calibration.define_matched_reco_muon_kinematics(df, reco_sel_GF)

            ####################################################
            # nuisances from the muon momemtum scale calibration
            if args.muonCorrData in ["massfit", "lbl_massfit"]:
                # The SplinesDifferentialWeightsHelper still takes the
                # 6-column basic kinematics list (no φ / muon_source /
                # response_weight). The J/psi-style helpers below pick
                # up their own column lists via ``jpsi_style_cols`` based
                # on whether they're the analytic Splines or ONNX-backed
                # reweight variant.
                input_kinematics = [
                    f"{reco_sel_GF}_recoPt",
                    f"{reco_sel_GF}_recoEta",
                    f"{reco_sel_GF}_recoCharge",
                    f"{reco_sel_GF}_genPt",
                    f"{reco_sel_GF}_genEta",
                    f"{reco_sel_GF}_genCharge",
                ]
                response_weight_col = f"{reco_sel_GF}_response_weight"
                if diff_weights_helper:
                    df = df.Define(
                        response_weight_col,
                        diff_weights_helper,
                        [*input_kinematics],
                    )

                # muon scale variation from stats. uncertainty on the jpsi massfit
                df, _scale_cols = muon_calibration.jpsi_style_cols(
                    df,
                    data_jpsi_crctn_unc_helper,
                    reco_sel_GF,
                    response_weight_col,
                )
                df = df.Define(
                    "nominal_muonScaleSyst_responseWeights_tensor",
                    data_jpsi_crctn_unc_helper,
                    [*_scale_cols, "nominal_weight"],
                )
                muonScaleSyst_responseWeights = df.HistoBoost(
                    "nominal_muonScaleSyst_responseWeights",
                    axes,
                    [*cols, "nominal_muonScaleSyst_responseWeights_tensor"],
                    tensor_axes=data_jpsi_crctn_unc_helper.tensor_axes,
                    storage=hist.storage.Double(),
                )
                results.append(muonScaleSyst_responseWeights)

                df = muon_calibration.add_resolution_uncertainty(
                    df, axes, results, cols, smearing_uncertainty_helper, reco_sel_GF
                )

                if folded_response_helpers is not None:
                    df = muon_calibration.add_folded_response_hists_dilepton(
                        df,
                        axes,
                        cols,
                        results,
                        folded_response_helpers,
                        reco_sel_GF,
                        pt_range=(args.pt[1], args.pt[2]),
                        mass_range=(mass_min, mass_max),
                        first_muon="trigMuons",
                        second_muon="nonTrigMuons",
                        iso_branch=isoBranch,
                        iso_modes=(args.muonIsolation[0], args.muonIsolation[1]),
                        iso_thresh=isoThreshold,
                        base_name="nominal",
                    )

                # pixel multiplicity uncertainties, only for the v9 CVH refit: the v15
                # track fit fixes the pixel hit multiplicity
                if args.nanoVersion == "v9":
                    df = muon_calibration.add_pixel_multiplicity_uncertainty(
                        df,
                        axes,
                        results,
                        cols,
                        pixel_multiplicity_cols,
                        pixel_multiplicity_uncertainty_helper,
                        (
                            pixel_multiplicity_uncertainty_helper_stat
                            if args.pixelMultiplicityStat
                            else None
                        ),
                    )

                # All J/psi-style scale-uncertainty Defines below pick up
                # their per-helper column list via ``jpsi_style_cols`` --
                # the ONNX-backed variants need φ + muon_source columns,
                # the analytic Splines variants don't. The shared utility
                # also creates the muon_source column on demand.
                if args.nonClosureScheme in ["A-M-separated", "A-only"]:
                    # add the ad-hoc Z non-closure nuisances from the jpsi massfit to muon scale unc
                    df = df.DefinePerSample("AFlag", "0x01")
                    df, _znc_cols = muon_calibration.jpsi_style_cols(
                        df,
                        z_non_closure_parametrized_helper,
                        reco_sel_GF,
                        response_weight_col,
                    )
                    df = df.Define(
                        "Z_non_closure_parametrized_A",
                        z_non_closure_parametrized_helper,
                        [*_znc_cols, "nominal_weight", "AFlag"],
                    )
                    hist_Z_non_closure_parametrized_A = df.HistoBoost(
                        "nominal_Z_non_closure_parametrized_A",
                        axes,
                        [*cols, "Z_non_closure_parametrized_A"],
                        tensor_axes=z_non_closure_parametrized_helper.tensor_axes,
                        storage=hist.storage.Double(),
                    )
                    results.append(hist_Z_non_closure_parametrized_A)

                if args.nonClosureScheme in [
                    "A-M-separated",
                    "binned-plus-M",
                    "M-only",
                ]:
                    df = df.DefinePerSample("MFlag", "0x04")
                    df, _znc_cols = muon_calibration.jpsi_style_cols(
                        df,
                        z_non_closure_parametrized_helper,
                        reco_sel_GF,
                        response_weight_col,
                    )
                    df = df.Define(
                        "Z_non_closure_parametrized_M",
                        z_non_closure_parametrized_helper,
                        [*_znc_cols, "nominal_weight", "MFlag"],
                    )
                    hist_Z_non_closure_parametrized_M = df.HistoBoost(
                        "nominal_Z_non_closure_parametrized_M",
                        axes,
                        [*cols, "Z_non_closure_parametrized_M"],
                        tensor_axes=z_non_closure_parametrized_helper.tensor_axes,
                        storage=hist.storage.Double(),
                    )
                    results.append(hist_Z_non_closure_parametrized_M)

                if args.nonClosureScheme == "A-M-combined":
                    df = df.DefinePerSample("AMFlag", "0x01 | 0x04")
                    df, _znc_cols = muon_calibration.jpsi_style_cols(
                        df,
                        z_non_closure_parametrized_helper,
                        reco_sel_GF,
                        response_weight_col,
                    )
                    df = df.Define(
                        "Z_non_closure_parametrized",
                        z_non_closure_parametrized_helper,
                        [*_znc_cols, "nominal_weight", "AMFlag"],
                    )
                    hist_Z_non_closure_parametrized = df.HistoBoost(
                        (
                            "Z_non_closure_parametrized_gaus"
                            if args.muonScaleVariation == "smearingWeightsGaus"
                            else "nominal_Z_non_closure_parametrized"
                        ),
                        axes,
                        [*cols, "Z_non_closure_parametrized"],
                        tensor_axes=z_non_closure_parametrized_helper.tensor_axes,
                        storage=hist.storage.Double(),
                    )
                    results.append(hist_Z_non_closure_parametrized)

                # extra uncertainties from non-closure stats
                df, _clos_cols = muon_calibration.jpsi_style_cols(
                    df,
                    closure_unc_helper,
                    reco_sel_GF,
                    response_weight_col,
                )
                df = df.Define(
                    "muonScaleClosSyst_responseWeights_tensor_splines",
                    closure_unc_helper,
                    [*_clos_cols, "nominal_weight"],
                )
                nominal_muonScaleClosSyst_responseWeights = df.HistoBoost(
                    "nominal_muonScaleClosSyst_responseWeights",
                    axes,
                    [*cols, "muonScaleClosSyst_responseWeights_tensor_splines"],
                    tensor_axes=closure_unc_helper.tensor_axes,
                    storage=hist.storage.Double(),
                )
                results.append(nominal_muonScaleClosSyst_responseWeights)

                # extra uncertainties for A (fully correlated)
                df, _closA_cols = muon_calibration.jpsi_style_cols(
                    df,
                    closure_unc_helper_A,
                    reco_sel_GF,
                    response_weight_col,
                )
                df = df.Define(
                    "muonScaleClosASyst_responseWeights_tensor_splines",
                    closure_unc_helper_A,
                    [*_closA_cols, "nominal_weight"],
                )
                nominal_muonScaleClosASyst_responseWeights = df.HistoBoost(
                    "nominal_muonScaleClosASyst_responseWeights",
                    axes,
                    [*cols, "muonScaleClosASyst_responseWeights_tensor_splines"],
                    tensor_axes=closure_unc_helper_A.tensor_axes,
                    storage=hist.storage.Double(),
                )
                results.append(nominal_muonScaleClosASyst_responseWeights)

                # extra uncertainties for M (fully correlated)
                df, _closM_cols = muon_calibration.jpsi_style_cols(
                    df,
                    closure_unc_helper_M,
                    reco_sel_GF,
                    response_weight_col,
                )
                df = df.Define(
                    "muonScaleClosMSyst_responseWeights_tensor_splines",
                    closure_unc_helper_M,
                    [*_closM_cols, "nominal_weight"],
                )
                nominal_muonScaleClosMSyst_responseWeights = df.HistoBoost(
                    "nominal_muonScaleClosMSyst_responseWeights",
                    axes,
                    [*cols, "muonScaleClosMSyst_responseWeights_tensor_splines"],
                    tensor_axes=closure_unc_helper_M.tensor_axes,
                    storage=hist.storage.Double(),
                )
                results.append(nominal_muonScaleClosMSyst_responseWeights)

            ####################################################

            # Don't think it makes sense to apply the mass weights to scale leptons from tau decays
            if not "tau" in dataset.name:
                systematics.add_muonscale_hist(
                    results,
                    df,
                    args.muonCorrEtaBins,
                    args.muonCorrMag,
                    isW,
                    axes,
                    cols,
                    muon_eta="trigMuons_eta0",
                )  ## FIXME: what muon to choose ?

    if hasattr(dataset, "out_of_acceptance"):
        # Rename dataset to not overwrite the original one
        dataset.name = dataset.name + "OOA"

    return results, weightsum


logger.debug(f"Datasets are {[d.name for d in datasets]}")
resultdict = narf.build_and_run(datasets[::-1], build_graph)
if folded_response_helpers is not None:
    muon_calibration.convert_folded_response_hists(
        resultdict, folded_response_helpers, base_names=("nominal",)
    )

if not args.noScaleToData:
    scale_to_data(resultdict)
    aggregate_groups(datasets, resultdict, args.aggregateGroups)

write_analysis_output(
    resultdict, f"{os.path.basename(__file__).replace('py', 'hdf5')}", args
)
