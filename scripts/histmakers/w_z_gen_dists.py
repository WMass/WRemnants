import os

import hist
import numpy as np

import narf
from wremnants.production import (
    generator_level_definitions,
    helicity_utils,
    systematics,
    theory_corrections,
    unfolding_tools,
)
from wremnants.production.datasets.dataset_tools import getDatasets
from wremnants.production.histmaker_tools import (
    aggregate_groups,
    scale_to_data,
    write_analysis_output,
)
from wremnants.utilities import binning, common, parsing, samples
from wums import boostHistHelpers as hh
from wums import logging

analysis_label = common.analysis_label(os.path.basename(__file__))
parser, initargs = parsing.common_parser(analysis_label)

parser.add_argument(
    "--skipHelicityXsecs",
    action="store_true",
    help="Skip the conversion of helicity helicity_xsecs to angular coeff fractions",
)
parser.add_argument(
    "--massZgenBins",
    type=float,
    nargs="+",
    default=[10, 60.0, 120.0, 13000],
    help="Bin edges of the generator Z mass in the nominal and helicity cross section "
    "histograms, e.g. '2 10' for the 2-10 GeV low-mass DY sample",
)
parser.add_argument(
    "--propagatePDFstoHelicity",
    action="store_true",
    help="Propagate PDF uncertainties to helicity xsecs",
)
parser.add_argument(
    "--useTheoryAgnosticBinning",
    action="store_true",
    help="Use theory agnostic binning (coarser) to produce the gen results",
)
parser.add_argument(
    "--useUnfoldingBinning",
    action="store_true",
    help="Use unfolding binning to produce the gen results",
)
parser.add_argument(
    "--genPtBinningAsReco",
    action="store_true",
    help="Use unfolding binning to produce the gen results",
)
parser.add_argument(
    "--singleLeptonHists",
    action="store_true",
    help="Also store single lepton kinematics",
)
parser.add_argument(
    "--photonHists", action="store_true", help="Also store photon kinematics"
)
parser.add_argument(
    "--skipEWHists",
    action="store_true",
    help="Also store histograms for EW reweighting. Use with --filter horace",
)
parser.add_argument("--signedY", action="store_true", help="use signed Y")
parser.add_argument(
    "--fiducial",
    default=None,
    choices=["masswindow", "dilepton", "singlelep"],
    help="Apply selection on leptons (No argument for inclusive)",
)
parser.add_argument(
    "--auxiliaryHistograms",
    action="store_true",
    help="Safe auxiliary histograms (mainly for ew analysis)",
)
parser.add_argument(
    "--ptqVgen",
    action="store_true",
    help="To store qt by Q variable instead of ptVgen, GEN only ",
    default=None,
)
parser.add_argument(
    "--helicity", action="store_true", help="Make qcdScaleByHelicity hist"
)
parser.add_argument(
    "--theoryCorrections", action="store_true", help="Apply default theory corrections"
)
parser.add_argument(
    "--addHelicityAxis", action="store_true", help="Add helicity to nominal axes"
)
parser.add_argument(
    "--addCharmAxis",
    action="store_true",
    help="Add axis to store info if the event has an outgoing charm quark",
)
parser.add_argument(
    "--addBottomAxis",
    action="store_true",
    help="Add axis to store info if the event has outgoing bottom quarks at LHE level",
)
parser.add_argument(
    "--finePtVBinning",
    action="store_true",
    help="Use 0.5 GeV binning for ptVgen (e.g., for theory corrections)",
)
parser.add_argument(
    "--centralBosonPDFWeight",
    action="store_true",
    help="Apply PDF reweighting using boson parameterized corrections",
)
parser.add_argument(
    "--stitchingHists",
    action="store_true",
    help="Store the boson mass (preFSR and LHE) in fine bins vs. the LHE boson pT, with PDF "
    "variations, to check the stitching of Z samples split in mass",
)
parser = parsing.set_parser_default(parser, "filterProcs", samples.vprocs)
parser = parsing.set_parser_default(parser, "era", "13TeVGen")
parser = parsing.set_parser_default(parser, "aggregateGroups", [])
args = parser.parse_args()

if not args.theoryCorrections:
    parser = parsing.set_parser_default(parser, "theoryCorr", [])
    parser = parsing.set_parser_default(parser, "ewTheoryCorr", [])
args = parser.parse_args()


logger = logging.setup_logger(__file__, args.verbose, args.noColorLogger)

datasets = getDatasets(
    maxFiles=args.maxFiles,
    filt=args.filterProcs,
    excl=args.excludeProcs,
    extended="msht20an3lo" not in args.pdfs,
    nanoVersion="v9",
    base_path=args.dataPath,
    era=args.era,
)

logger.info(f"Will process samples {[d.name for d in datasets]}")

axis_ygen = hist.axis.Regular(10, -5.0, 5.0, name="y")
col_rapidity = "yVgen" if args.signedY else "absYVgen"

axis_ptqVgen = hist.axis.Variable(
    [round(x, 4) for x in list(np.arange(0, 0.1 + 0.0125, 0.0125))]
    + [round(x, 4) for x in list(np.arange(0.1 + 0.025, 0.5 + 0.025, 0.025))],
    name="ptqVgen",
    underflow=False,
)

axis_chargeWgen = hist.axis.Regular(
    2, -2, 2, name="chargeVgen", underflow=False, overflow=False
)

axis_chargeZgen = hist.axis.Integer(
    0, 1, name="chargeVgen", underflow=False, overflow=False
)


axis_absetal_gen = hist.axis.Regular(24, 0, 2.4, name="absEtaGen")
axis_ptl_gen = hist.axis.Regular(34, 26.0, 60.0, name="ptGen")
axis_mt_gen = hist.axis.Regular(10, 0, 100, name="mtGen")
axis_chargel_gen = hist.axis.Regular(
    2,
    -2.0,
    2.0,
    name=f"qGen",
    underflow=False,
    overflow=False,
)

# fine mass bins for studies
# axis_massZgen = hist.axis.Variable(
#     [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 13000],
#     name="massVgen",
#     underflow=False,
#     overflow=False,
# )

# axis_massWgen = hist.axis.Variable([4.0, 13000.0], name="massVgen")
axis_massWgen = hist.axis.Variable([0, 75, 80, 85, 120.0, 13000], name="massVgen")
axis_massZgen = hist.axis.Variable(args.massZgenBins, name="massVgen")

theory_corrs = [*args.theoryCorr, *args.ewTheoryCorr]
procsWithTheoryCorr = [d.name for d in datasets if d.name in samples.vprocs]
if len(procsWithTheoryCorr) and len(theory_corrs):
    corr_helpers = theory_corrections.load_corr_helpers(
        procsWithTheoryCorr, theory_corrs
    )
else:
    corr_helpers = {}


corrs = []
if args.helicity and args.propagatePDFstoHelicity:
    corrs.append("qcdScale")
if args.centralBosonPDFWeight:
    corrs.append("pdf_central")
helicity_smoothing_helpers_procs = theory_corrections.make_helicity_smoothing_helpers(
    args.pdfs, args.theoryCorr, procs=["Z", "W"], corrs=corrs
)


def build_graph(df, dataset):
    logger.info("build graph")
    logger.info(dataset.name)
    results = []

    if dataset.is_data:
        raise RuntimeError("Running GEN analysis over data is not supported")

    isW = dataset.name.startswith("W") and dataset.name[1] not in [
        "W",
        "Z",
    ]  # in samples.wprocs
    isZ = dataset.name.startswith("Z") and dataset.name[1] not in [
        "W",
        "Z",
    ]  # in samples.zprocs

    if isW or isZ:
        helicity_smoothing_helpers = theory_corrections.get_helicity_smoothing_helpers(
            helicity_smoothing_helpers_procs, dataset.name
        )
    else:
        helicity_smoothing_helpers = {}

    theoryAgnostic_axes, _ = binning.get_theoryAgnostic_axes(
        ptV_flow=True, absYV_flow=True, wlike="Z" in dataset.name
    )
    axis_ptV_thag = theoryAgnostic_axes[0]
    axis_yV_thag = theoryAgnostic_axes[1]

    if (args.useUnfoldingBinning or args.fiducial) and (isW or isZ):
        unfolding_axes, unfolding_cols, unfolding_selections = (
            binning.get_unfolding_dilepton_axes(
                ["ptVGen", "absYVGen"],
                {
                    "ptll": binning.ptZ_binning,
                    "yll": binning.yll_20quantiles_binning,
                },
                "prefsr",
                add_out_of_acceptance_axis=False,
                rebin_pt=None if args.genPtBinningAsReco else unfolding_tools.rebin_pt,
            )
        )
        axis_absYVgen = hist.axis.Variable(
            unfolding_axes[1].edges,
            name="absYVgen",
            underflow=False,
        )
        axis_ptVgen = hist.axis.Variable(
            unfolding_axes[0].edges,
            name="ptVgen",
            underflow=False,
        )
    elif args.useTheoryAgnosticBinning:
        axis_absYVgen = hist.axis.Variable(
            axis_yV_thag.edges,  # same axis as theory agnostic norms
            name="absYVgen",
            underflow=False,
        )
        axis_ptVgen = hist.axis.Variable(
            axis_ptV_thag.edges,  # same axis as theory agnostic norms,
            name="ptVgen",
            underflow=False,
        )
    else:
        if args.finePtVBinning:
            edges_ptV = np.append(np.arange(0, 100.5, 0.5), 13000.0)
        else:
            edges_ptV = (
                binning.ptZgen_binning_corr if isZ else binning.ptWgen_binning_corr
            )
        edges_absYV = (
            binning.absYZgen_binning_corr if isZ else binning.absYWgen_binning_corr
        )

        axis_absYVgen = hist.axis.Variable(
            edges_absYV,
            name="absYVgen",
            underflow=False,
        )
        axis_ptVgen = hist.axis.Variable(
            edges_ptV,
            name="ptVgen",
            underflow=False,
        )

    axis_rapidity = axis_ygen if args.signedY else axis_absYVgen

    weight_expr = "std::copysign(1.0, genWeight)"

    if "reweight_h2" in dataset.name:
        weight_expr = f"{weight_expr}*H2BugFixWeight[0]"
    elif "NNLOPS" in dataset.name:
        weight_expr = f"{weight_expr}*LHEScaleWeightAltSet1[4]"

    is_zbb_sample = dataset.name.startswith("Zbb")
    has_unknown_altset1 = "UnknownWeightAltSet1" in [
        str(c) for c in df.GetColumnNames()
    ]
    if is_zbb_sample and has_unknown_altset1:
        df = df.Define("unknown_weight0", "UnknownWeightAltSet1[0]")
    else:
        df = df.Define("unknown_weight0", "1.0f")
        if is_zbb_sample:
            logger.warning(
                f"Dataset {dataset.name} is missing UnknownWeightAltSet1, leaving extra study weight at 1"
            )

    # Keep generator normalization (weight_sum) independent of this study weight.
    if not is_zbb_sample:
        df = df.DefinePerSample("extra_weight", "1.0")
    else:
        df = df.Define("extra_weight", "unknown_weight0")

    df = df.Define("weight", weight_expr)
    df = df.DefinePerSample("unity", "1.")
    # This sum should happen before any change of the weight
    weightsum = df.SumAndCount("weight")
    df = df.Define("isEvenEvent", "event % 2 == 0")

    df = theory_corrections.define_theory_weights_and_corrs(
        df, dataset.name, corr_helpers, args, helicity_smoothing_helpers
    )

    if isZ:
        nominal_axes = [
            axis_massZgen,
            axis_rapidity,
            axis_ptqVgen if args.ptqVgen else axis_ptVgen,
            axis_chargeZgen,
        ]
    else:
        nominal_axes = [
            axis_massWgen,
            axis_rapidity,
            axis_ptqVgen if args.ptqVgen else axis_ptVgen,
            axis_chargeWgen,
        ]

    nominal_cols = [
        "massVgen",
        col_rapidity,
        "ptqVgen" if args.ptqVgen else "ptVgen",
        "chargeVgen",
    ]

    if args.addCharmAxis:
        axis_charm = hist.axis.Regular(
            2, -0.5, 1.5, underflow=False, overflow=False, name="charm"
        )
        nominal_axes = [*nominal_axes, axis_charm]
        nominal_cols = [*nominal_cols, "charm"]

        df = df.Define(
            "charm",
            "Sum(abs(LHEPart_pdgId[LHEPart_status==1])==4) == 1 && Sum(abs(LHEPart_pdgId[LHEPart_status==1])==5) != 1",
        )

    if args.addBottomAxis:
        axis_bottom = hist.axis.Regular(
            2, -0.5, 1.5, underflow=False, overflow=False, name="bottom_sel"
        )
        nominal_axes = [*nominal_axes, axis_bottom]
        nominal_cols = [*nominal_cols, "bottom_sel"]

        df = df.Define(
            "n_lhe_fin_bottom",
            "Sum(LHEPart_pdgId[LHEPart_status==1]==5)",
        )
        df = df.Define(
            "n_lhe_fin_antibottom",
            "Sum(LHEPart_pdgId[LHEPart_status==1]==-5)",
        )
        df = df.Define(
            "n_lhe_fin_bbbar",
            "n_lhe_fin_bottom + n_lhe_fin_antibottom",
        )
        df = df.Define(
            "n_lhe_init_bottom",
            "Sum(LHEPart_pdgId[LHEPart_status==-1]==5)",
        )
        df = df.Define(
            "n_lhe_init_antibottom",
            "Sum(LHEPart_pdgId[LHEPart_status==-1]==-5)",
        )
        df = df.Define(
            "n_lhe_init_bbbar",
            "n_lhe_init_bottom + n_lhe_init_antibottom",
        )
        df = df.Define(
            "n_lhe_bbbar",
            "n_lhe_init_bbbar + n_lhe_fin_bbbar",
        )
        df = df.Define(
            "bottom_sel",
            "(n_lhe_bbbar > 0)",
        )

    if args.addHelicityAxis:
        # add helicity axis, indices, and weights

        # make a new axis here to avoid name collision with histograms which otherwise already
        # have a helicity axis
        axis_helicitygen = hist.axis.Integer(
            -1, 8, name="helicity", overflow=False, underflow=False
        )

        # since mutliple tensor weights are not currently supported, convert the helicity tensor to a std::array which
        # will be looped over during the filling (together with the helicity indices)
        df = df.DefinePerSample("helicity_idxs", "wrem::seq_idxs_array<9>(-1)")
        df = df.Define(
            "helicity_moments",
            "wrem::tensor_to_array(wrem::csAngularMoments(csSineCosThetaPhigen))",
        )

        nominal_axes += [axis_helicitygen]
        nominal_cols += ["helicity_idxs", "helicity_moments"]

    if args.stitchingHists and isZ:
        # across the generator mass boundaries of the DY samples (10 and 50 GeV); the LHE boson
        # pT allows a common phase space with samples that have a generator cut on the Born pT
        for col in ["massVgen", "massVlhe"]:
            axes = [
                hist.axis.Variable(binning.stitching_mass_edges, name=col),
                binning.axis_ptVlhe_stitching,
            ]
            cols = [col, "ptVlhe"]
            results.append(
                df.HistoBoost(
                    f"stitching_{col}",
                    axes,
                    [*cols, "nominal_weight"],
                    storage=hist.storage.Weight(),
                )
            )
            systematics.add_pdf_hists(
                results,
                df,
                dataset.name,
                axes,
                cols,
                args.pdfs,
                base_name=f"stitching_{col}",
            )

    if args.singleLeptonHists or args.fiducial:
        gen_levels = ["prefsr", "postfsr"]
        df = unfolding_tools.define_gen_level(
            df, dataset.name, gen_levels, mode="w_mass" if isW else "z_wlike"
        )

    if args.singleLeptonHists and (isW or isZ):
        for level in gen_levels:
            lep_axes = [axis_absetal_gen, axis_ptl_gen, axis_mt_gen, axis_chargel_gen]
            lep_cols = [
                f"{level}Lep_absEta",
                f"{level}Lep_pt",
                f"{level}V_mT",
                f"{level}Lep_charge",
            ]

            if args.addCharmAxis:
                lep_axes = [*lep_axes, axis_charm]
                lep_cols = [*lep_cols, "charm"]
            if args.addBottomAxis:
                lep_axes = [*lep_axes, axis_bottom]
                lep_cols = [*lep_cols, "bottom_sel"]

            results.append(
                df.HistoBoost(
                    f"{level}_lep",
                    lep_axes,
                    [*lep_cols, "nominal_weight"],
                    storage=hist.storage.Weight(),
                )
            )

    mode = f'{"z" if isZ else "w"}_{analysis_label}'
    if args.fiducial is not None:
        if isZ and args.fiducial == "singlelep":
            mode += "_wlike"

        df = unfolding_tools.select_fiducial_space(
            df,
            mode=mode,
            fiducial=args.fiducial,
            unfolding=True,
            selections=unfolding_selections,
            gen_level="prefsr",
        )

    if not args.skipEWHists and (isW or isZ) and "Zmumu_powheg-weak" in dataset.name:
        if isZ:
            massBins = binning.make_bw_binning(
                mass=91.1535,
                width=2.4932,
                initialStep=0.10,
                bin_edges_low=[0, 46, 50, 60, 70, 80],
                bin_edges_high=[100, 110, 120, 140, 160, 200],
            )
        else:
            massBins = binning.make_bw_binning(
                mass=80.3815, width=2.0904, initialStep=0.010
            )

        # LHE level
        df = systematics.define_weak_weights(df, dataset.name)
        axis_lheMV = hist.axis.Variable(massBins, name="massVlhe", underflow=False)
        axis_lhePtV = hist.axis.Variable(
            binning.ptV_binning, underflow=False, name="ptVlhe"
        )
        axis_lheAbsYV = hist.axis.Regular(50, 0, 5, underflow=False, name="absYVlhe")
        axis_lheYV = hist.axis.Regular(100, -5.0, 5.0, name="YVlhe")
        axis_lhechargeZ = hist.axis.Integer(
            0, 1, underflow=False, overflow=False, name="chargeVlhe"
        )
        axis_lhechargeW = hist.axis.Regular(
            2, -2.0, 2.0, underflow=False, overflow=False, name="chargeVlhe"
        )
        axis_lhechargeV = axis_lhechargeZ if isZ else axis_lhechargeW
        axis_lheCosThetaStar = hist.axis.Regular(50, -1, 1, name="cosThetaStarlhe")
        axis_lhePhiStar = hist.axis.Regular(
            8, -np.pi, np.pi, circular=True, name="phiStarlhe"
        )
        axis_weak = hist.axis.StrCategory(systematics.weakWeightNames(), name="weak")
        axis_helicity = helicity_utils.axis_helicity

        results.append(
            df.HistoBoost(
                "lhe_massVptV",
                [axis_lheMV, axis_lhePtV],
                ["massVlhe", "ptVlhe", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        results.append(
            df.HistoBoost(
                "lhe_absYVptV",
                [axis_lheAbsYV, axis_lhePtV],
                ["absYVlhe", "ptVlhe", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        results.append(
            df.HistoBoost(
                "lhe_absYVmassV",
                [axis_lheAbsYV, axis_lheMV],
                ["absYVlhe", "massVlhe", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        results.append(
            df.HistoBoost(
                "lhe_massVcosTheta",
                [axis_lheMV, axis_lheCosThetaStar],
                ["massVlhe", "csCosThetalhe", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        systematics.add_weakweights_hist(
            results,
            df,
            [axis_lheMV, axis_lheCosThetaStar],
            ["massVlhe", "csCosThetalhe"],
            proc=dataset.name,
            base_name="lhe_massVcosTheta",
        )

        results.append(
            df.HistoBoost(
                "lhe",
                [axis_lheMV, axis_lheAbsYV, axis_lhePtV, axis_lhechargeV],
                ["massVlhe", "absYVlhe", "ptVlhe", "chargeVlhe", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )

        results.append(
            df.HistoBoost(
                "lhe_angular",
                [
                    axis_lheMV,
                    axis_lheAbsYV,
                    axis_lhePtV,
                    axis_lhechargeV,
                    axis_lheCosThetaStar,
                    axis_lhePhiStar,
                ],
                [
                    "massVlhe",
                    "absYVlhe",
                    "ptVlhe",
                    "chargeVlhe",
                    "csCosThetalhe",
                    "csPhilhe",
                    "nominal_weight",
                ],
                storage=hist.storage.Weight(),
            )
        )

        hist_lhe_helicity = df.HistoBoost(
            "lhe_helicity",
            [axis_lheMV, axis_lheAbsYV, axis_lhePtV, axis_lhechargeV],
            [
                "massVlhe",
                "absYVlhe",
                "ptVlhe",
                "chargeVlhe",
                "csAngularMomentslhe_wnom",
            ],
            tensor_axes=[axis_helicity],
        )
        results.append(hist_lhe_helicity)

        hist_lhe_weak_helicity = df.HistoBoost(
            "lhe_weak_helicity",
            [axis_lheMV, axis_lheAbsYV, axis_lhePtV, axis_lhechargeV],
            [
                "massVlhe",
                "absYVlhe",
                "ptVlhe",
                "chargeVlhe",
                "weakWeight_tensor_helicity",
            ],
            tensor_axes=[axis_helicity, axis_weak],
        )
        results.append(hist_lhe_weak_helicity)

        results.append(
            df.HistoBoost(
                "lhe_weak_angular",
                [
                    axis_lheMV,
                    axis_lheAbsYV,
                    axis_lhePtV,
                    axis_lhechargeV,
                    axis_lheCosThetaStar,
                    axis_lhePhiStar,
                ],
                [
                    "massVlhe",
                    "absYVlhe",
                    "ptVlhe",
                    "chargeVlhe",
                    "csCosThetalhe",
                    "csPhilhe",
                    "weakWeight_tensor_wnom",
                ],
                storage=hist.storage.Weight(),
                tensor_axes=[axis_weak],
            )
        )

    if (
        not args.skipEWHists
        and (isW or isZ)
        and "GenPart_status" in df.GetColumnNames()
    ):
        if isZ:
            massBins = binning.make_bw_binning(
                mass=91.1535,
                width=2.4932,
                initialStep=0.010,
                bin_edges_low=[0, 50, 60],
                bin_edges_high=[120],
            )
        else:
            massBins = binning.make_bw_binning(
                mass=80.3815, width=2.0904, initialStep=0.010
            )

        # pre FSR
        axis_genMV = hist.axis.Variable(massBins, name="massVgen", underflow=False)
        axis_genPtV = hist.axis.Variable(
            binning.ptV_binning, underflow=False, name="ptVgen"
        )
        axis_genAbsYV = hist.axis.Regular(50, 0, 5, name="absYVgen")
        results.append(
            df.HistoBoost(
                "preFSR_massVptV",
                [axis_genMV, axis_genPtV],
                ["massVgen", "ptVgen", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        results.append(
            df.HistoBoost(
                "preFSR_absYVptV",
                [axis_genAbsYV, axis_genPtV],
                ["absYVgen", "ptVgen", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        results.append(
            df.HistoBoost(
                "preFSR_absYVmassV",
                [axis_genAbsYV, axis_genMV],
                ["absYVgen", "massVgen", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )

        # post FSR, pre tau decay
        axis_ewMll = hist.axis.Variable(massBins, name="ewMll", underflow=False)
        axis_ewPtll = hist.axis.Variable(
            binning.ptV_binning, underflow=False, name="ewPTll"
        )
        axis_ewAbsYll = hist.axis.Regular(50, 0, 5, name="ewAbsYll")
        results.append(
            df.HistoBoost(
                "ew_MllPTll",
                [axis_ewMll, axis_ewPtll],
                ["ewMll", "ewPTll", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        results.append(
            df.HistoBoost(
                "ew_YllPTll",
                [axis_ewAbsYll, axis_ewPtll],
                ["ewAbsYll", "ewPTll", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        results.append(
            df.HistoBoost(
                "ew_YllMll",
                [axis_ewAbsYll, axis_ewMll],
                ["ewAbsYll", "ewMll", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )

        # dressed
        axis_ewMll = hist.axis.Variable(massBins, name="ewMll", underflow=False)
        axis_ewPtll = hist.axis.Variable(
            binning.ptV_binning, underflow=False, name="ewPTll"
        )
        axis_ewAbsYll = hist.axis.Regular(50, 0, 5, name="ewAbsYll")
        df = generator_level_definitions.define_dressed_vars(df, mode=mode)
        results.append(
            df.HistoBoost(
                "dressed_MllPTll",
                [axis_ewMll, axis_ewPtll],
                ["dressed_MV", "dressed_PTV", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        results.append(
            df.HistoBoost(
                "dressed_YllPTll",
                [axis_ewAbsYll, axis_ewPtll],
                ["dressed_absYV", "dressed_PTV", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )
        results.append(
            df.HistoBoost(
                "dressed_YllMll",
                [axis_ewAbsYll, axis_ewMll],
                ["dressed_absYV", "dressed_MV", "nominal_weight"],
                storage=hist.storage.Weight(),
            )
        )

        if args.auxiliaryHistograms:
            axis_ewMlly = hist.axis.Variable(massBins, name="ewMlly")
            results.append(
                df.HistoBoost(
                    "nominal_ewMlly",
                    [axis_ewMlly],
                    ["ewMlly", "nominal_weight"],
                    storage=hist.storage.Weight(),
                )
            )
            # coarse binning
            axis_Mll = hist.axis.Regular(100, 50, 150, name="Mll")
            results.append(
                df.HistoBoost(
                    "nominal_Mll",
                    [axis_Mll],
                    ["ewMll", "nominal_weight"],
                    storage=hist.storage.Weight(),
                )
            )
            axis_Mlly = hist.axis.Regular(100, 50, 150, name="Mlly")
            results.append(
                df.HistoBoost(
                    "nominal_Mlly",
                    [axis_Mlly],
                    ["ewMlly", "nominal_weight"],
                    storage=hist.storage.Weight(),
                )
            )

            axis_PTll = hist.axis.Regular(100, 0, 100, name="PTll")
            axis_PTlly = hist.axis.Regular(100, 0, 100, name="PTlly")
            axis_Yll = hist.axis.Regular(100, -5, 5, name="Yll")
            axis_Ylly = hist.axis.Regular(100, -5, 5, name="Ylly")
            results.append(
                df.HistoBoost(
                    "nominal_PTll",
                    [axis_PTll],
                    ["ewPTll", "nominal_weight"],
                    storage=hist.storage.Weight(),
                )
            )
            results.append(
                df.HistoBoost(
                    "nominal_PTlly",
                    [axis_PTlly],
                    ["ewPTlly", "nominal_weight"],
                    storage=hist.storage.Weight(),
                )
            )
            results.append(
                df.HistoBoost(
                    "nominal_Yll",
                    [axis_Yll],
                    ["ewYll", "nominal_weight"],
                    storage=hist.storage.Weight(),
                )
            )
            results.append(
                df.HistoBoost(
                    "nominal_Ylly",
                    [axis_Ylly],
                    ["ewYlly", "nominal_weight"],
                    storage=hist.storage.Weight(),
                )
            )

            # single lepton hists
            if args.singleLeptonHists:
                if isZ:
                    # first lepton is leading in pT
                    df = df.Define("ewLepPt1", "ewLeptons[0].pt()")
                    df = df.Define("ewLepPt2", "ewLeptons[1].pt()")
                    df = df.Define("ewLepEta1", "ewLeptons[0].eta()")
                    df = df.Define("ewLepEta2", "ewLeptons[1].eta()")
                if isW:
                    # first lepton is charged
                    df = df.Define(
                        "ewLepPt1",
                        "ewLeptons[0].mass() == 0 ? ewLeptons[1].pt() : ewLeptons[0].pt()",
                    )
                    df = df.Define(
                        "ewLepPt2",
                        "ewLeptons[0].mass() == 0 ? ewLeptons[0].pt() : ewLeptons[1].pt()",
                    )
                    df = df.Define(
                        "ewLepEta1",
                        "ewLeptons[0].mass() == 0 ? ewLeptons[1].eta() : ewLeptons[0].eta()",
                    )
                    df = df.Define(
                        "ewLepEta2",
                        "ewLeptons[0].mass() == 0 ? ewLeptons[0].eta() : ewLeptons[1].eta()",
                    )

                axis_ewLepPt = hist.axis.Regular(100, 0, 100, name="pt")
                results.append(
                    df.HistoBoost(
                        "nominal_ewLepPt1",
                        [axis_ewLepPt],
                        ["ewLepPt1", "nominal_weight"],
                        storage=hist.storage.Weight(),
                    )
                )
                results.append(
                    df.HistoBoost(
                        "nominal_ewLepPt2",
                        [axis_ewLepPt],
                        ["ewLepPt2", "nominal_weight"],
                        storage=hist.storage.Weight(),
                    )
                )
                axis_ewLepEta = hist.axis.Regular(100, -5, 5, name="eta")
                results.append(
                    df.HistoBoost(
                        "nominal_ewLepEta1",
                        [axis_ewLepEta],
                        ["ewLepEta1", "nominal_weight"],
                        storage=hist.storage.Weight(),
                    )
                )
                results.append(
                    df.HistoBoost(
                        "nominal_ewLepEta2",
                        [axis_ewLepEta],
                        ["ewLepEta2", "nominal_weight"],
                        storage=hist.storage.Weight(),
                    )
                )

            if args.photonHists:
                # photon distributions
                df = df.Define("nPhotons", "ewPhotons.size()")
                df = df.Define(
                    "leadPhotonPt",
                    "ewPhotons.size() > 0 ? log10(ewPhotons[0].pt()) : -99",
                )
                df = df.Define(
                    "leadPhotonEta", "ewPhotons.size() > 0 ? ewPhotons[0].eta() : -99"
                )
                df = df.Define(
                    "sublPhotonPt",
                    "ewPhotons.size() > 1 ? log10(ewPhotons[1].pt()) : -99",
                )
                df = df.Define(
                    "sublPhotonEta", "ewPhotons.size() > 1 ? ewPhotons[1].eta() : -99"
                )
                df = df.Define(
                    "trailPhotonPt",
                    "ewPhotons.size() > 2 ? log10(ewPhotons[2].pt()) : -99",
                )
                df = df.Define(
                    "trailPhotonEta", "ewPhotons.size() > 2 ? ewPhotons[2].eta() : -99"
                )

                axis_ewNPhotons = hist.axis.Regular(5, 0, 5, name="n")
                results.append(
                    df.HistoBoost(
                        "nominal_ewPhotons",
                        [axis_ewNPhotons],
                        ["nPhotons", "nominal_weight"],
                        storage=hist.storage.Weight(),
                    )
                )

                axis_photonPt = hist.axis.Regular(100, -5, 5, name="pt")
                axis_photonEta = hist.axis.Regular(100, -5, 5, name="eta")
                results.append(
                    df.HistoBoost(
                        "nominal_leadPhoton",
                        [axis_photonPt, axis_photonEta],
                        ["leadPhotonPt", "leadPhotonEta", "nominal_weight"],
                        storage=hist.storage.Weight(),
                    )
                )
                results.append(
                    df.HistoBoost(
                        "nominal_sublPhoton",
                        [axis_photonPt, axis_photonEta],
                        ["sublPhotonPt", "sublPhotonEta", "nominal_weight"],
                        storage=hist.storage.Weight(),
                    )
                )
                results.append(
                    df.HistoBoost(
                        "nominal_trailPhoton",
                        [axis_photonPt, axis_photonEta],
                        ["trailPhotonPt", "trailPhotonEta", "nominal_weight"],
                        storage=hist.storage.Weight(),
                    )
                )

                # postfsr definition
                axis_eta = hist.axis.Regular(
                    25, 0, 2.5, name="postfsrLep_absEta", overflow=True, underflow=False
                )
                axis_pt = hist.axis.Regular(
                    50, 20, 70, name="postfsrLep_pt", overflow=True, underflow=True
                )
                results.append(
                    df.HistoBoost(
                        "nominal_postfsr",
                        [axis_eta, axis_pt],
                        ["postfsrLep_absEta", "postfsrLep_pt", "nominal_weight"],
                        storage=hist.storage.Weight(),
                    )
                )

    if "powheg" in dataset.name:
        return results, weightsum

    if (
        "horace" not in dataset.name
        and "winhac" not in dataset.name
        and "LHEScaleWeight" in df.GetColumnNames()
        and "LHEPdfWeight" in df.GetColumnNames()
        and not args.onlyMainHistograms
    ):
        df = systematics.add_theory_hists(
            results,
            df,
            args,
            dataset.name,
            corr_helpers,
            helicity_smoothing_helpers,
            nominal_axes,
            nominal_cols,
            base_name="nominal_gen",
            propagateToHelicity=args.propagatePDFstoHelicity,
        )

        if not dataset.name.startswith(("WtoNMuMass", "WtoMuNuSMEFT")):
            helicity_axes = nominal_axes[:-1] if args.addHelicityAxis else nominal_axes
            helicity_cols = nominal_cols[:-2] if args.addHelicityAxis else nominal_cols

            if args.addCharmAxis:
                helicity_axes = helicity_axes[:-1]
                helicity_cols = helicity_cols[:-1]

            df = systematics.add_helicity_hists(
                results,
                df,
                dataset.name,
                helicity_axes,
                helicity_cols,
                base_name="nominal_gen",
                storage=hist.storage.Weight(),
            )

    nominal_gen = df.HistoBoost(
        "nominal_gen",
        nominal_axes,
        [*nominal_cols, "nominal_weight"],
        storage=hist.storage.Weight(),
    )
    results.append(nominal_gen)

    if dataset.name.startswith("Zbb"):
        results.append(
            df.HistoBoost(
                "unknown_weight0",
                [hist.axis.Regular(120, 0.0, 3.0, name="unknown_weight0")],
                ["unknown_weight0", "unity"],
                storage=hist.storage.Weight(),
            )
        )

    nominal_gen_pdf_uncorr = df.HistoBoost(
        "nominal_gen_pdf_uncorr",
        nominal_axes,
        [*nominal_cols, "nominal_weight_pdf_uncorr"],
        storage=hist.storage.Weight(),
    )
    results.append(nominal_gen_pdf_uncorr)

    nominal_gen_theory_uncorr = df.HistoBoost(
        "nominal_gen_theory_uncorr",
        nominal_axes,
        [*nominal_cols, "nominal_weight_uncorr"],
        storage=hist.storage.Weight(),
    )
    results.append(nominal_gen_theory_uncorr)

    return results, weightsum


resultdict = narf.build_and_run(datasets, build_graph)
if not args.noScaleToData:
    # weight to cross section / sum(weights) * lumi with lumi=1 w/o data
    scale_to_data(resultdict)

if len(args.aggregateGroups) > 0:
    aggregate_groups(datasets, resultdict, args.aggregateGroups)
write_analysis_output(
    resultdict, f"{os.path.basename(__file__).replace('py', 'hdf5')}", args
)

# FIXME currently the addHelicityAxis functionality interferes with the prouduction
# of these histograms, so skip them in that case
if not args.addHelicityAxis and not args.skipHelicityXsecs:
    logger.info("Writing out helicity cross sections")

    helicity_xsecs_out = {}
    for dataset in datasets:
        name = dataset.name
        for var in ["", "lhe", "hardProcess", "postShower", "postBeamRemnants"]:
            if var == "":
                suffix = ""
            else:
                suffix = f"_{var}"

            histname = f"nominal_gen_helicity_xsecs_scale{suffix}"
            if histname not in resultdict[name]["output"].keys():
                logger.warning(
                    f"Failed to find '{histname}' hist for proc '{name}'. Skipping!"
                )
                continue

            helicity_xsecs = resultdict[name]["output"][histname].get()

            key = f"{name[0]}{suffix}"

            if key not in helicity_xsecs_out.keys():
                helicity_xsecs_out[key] = helicity_xsecs
            else:
                helicity_xsecs_out[key] = hh.addHists(
                    helicity_xsecs_out[key], helicity_xsecs, createNew=False
                )

        # Different PDF set predictions with alphaS variations
        for var in [
            "CT18ZalphaS002",
            "MSHT20alphaS002",
            "NNPDF31alphaS002",
            "HERAPDF20extalphaS002",
            "MSHT20an3loalphaS002",
            "PDF4LHC21alphaS001",
            "HERAPDF20alphaS002",
            "CT18alphaS002",
            "NNPDF40alphaS001",
        ]:
            histname = f"nominal_gen_helicity_nominal_gen_pdf{var}"
            if histname not in resultdict[name]["output"].keys():
                logger.warning(
                    f"Failed to find '{histname}' hist for proc '{name}'. Skipping!"
                )
                continue

            helicity_xsecs = resultdict[name]["output"][histname].get()

            key = f"{name[0]}_{var}"

            if key not in helicity_xsecs_out.keys():
                helicity_xsecs_out[key] = helicity_xsecs
            else:
                helicity_xsecs_out[key] = hh.addHists(
                    helicity_xsecs_out[key], helicity_xsecs, createNew=False
                )

    if helicity_xsecs_out:
        outfname = "w_z_helicity_xsecs"
        if args.signedY:
            outfname += "_signedY"
        if args.useTheoryAgnosticBinning:
            outfname += "_theoryAgnosticBinning"
        outfname += ".hdf5"
        write_analysis_output(helicity_xsecs_out, outfname, args)
