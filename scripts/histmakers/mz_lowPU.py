import os

from wremnants.utilities import common, lowpu_config
from wums import logging

analysis_label = common.analysis_label(os.path.basename(__file__))
args, config = lowpu_config.parse_args(analysis_label, "Z")
logger = logging.setup_logger(__file__, args.verbose, args.noColorLogger)

import hist

import narf
from wremnants.production import (
    lowpu_histmaker,
    theory_corrections,
    unfolding_tools,
)
from wremnants.production.histmaker_tools import (
    aggregate_groups,
    scale_to_data,
    write_analysis_output,
)
from wremnants.utilities import binning, samples

flavor = args.flavor
lep_pt_min = lowpu_histmaker.LEPTON_PT_MIN
datasets = lowpu_histmaker.get_datasets(args, config, logger)
recoil = lowpu_histmaker.setup_reconstruction(args, config, "Z")

base_group = f"Z{flavor}"
mass_min, mass_max = 60, 120

axis_mll = hist.axis.Regular(60, 60, 120, name="mll")
axis_ptll = hist.axis.Regular(300, 0, 300, name="ptll")

axis_ptl = hist.axis.Regular(100, 0.0, 200.0, name="ptl")
axis_etal = hist.axis.Regular(50, -2.5, 2.5, name="etal")

# axes for final cards/fitting
nominal_axes = [
    hist.axis.Variable(
        [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 40, 50, 60, 75, 90, 150],
        name="ptll",
        underflow=False,
        overflow=True,
    ),
    hist.axis.Regular(20, -2.5, 2.5, name="yll", overflow=True, underflow=True),
    binning.axis_charge,
]

# corresponding columns
nominal_cols = ["ptll", "yll", "TrigLep_charge"]

axis_mt = hist.axis.Regular(200, 0.0, 200, name="mt", underflow=False)
axis_met = hist.axis.Regular(200, 0, 200, name="MET")
axis_wlike_met = hist.axis.Regular(200, 0, 200, name="WlikeMET")
axes_mt = [axis_mt]
cols_mt = ["transverseMass"]

if not config.run3:
    helicity_smoothing_helpers_procs = (
        theory_corrections.make_helicity_smoothing_helpers(args.pdfs, args.theoryCorr)
    )

if args.unfolding:
    if args.unfoldingInclusive:
        cutsmap = {"fiducial": "masswindow"}
    else:
        cutsmap = {
            "pt_min": lep_pt_min,
            "pt_max": 9e99,
            "mass_min": mass_min,
            "mass_max": mass_max,
        }

    unfolder_z = unfolding_tools.UnfolderZ(
        reco_axes_edges={"ptll": nominal_axes[0].edges, "yll": nominal_axes[1].edges},
        unfolding_axes_names=args.unfoldingAxes,
        unfolding_levels=args.unfoldingLevels,
        poi_as_noi=args.poiAsNoi,
        cutsmap=cutsmap,
        low_pu=True,
    )

    if not args.poiAsNoi:
        datasets = unfolding_tools.add_out_of_acceptance(datasets, group=base_group)


theory_corrs = [*args.theoryCorr, *args.ewTheoryCorr]
corr_helpers = theory_corrections.load_corr_helpers(
    [d.name for d in datasets if d.name in samples.vprocs], theory_corrs
)


def add_generator_histograms(df, results, dataset, helicity_smoothing_helpers):
    axes = nominal_axes
    cols = nominal_cols

    if args.unfolding and dataset.group == base_group:
        df = unfolder_z.add_gen_histograms(
            args, df, results, dataset, corr_helpers, helicity_smoothing_helpers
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

    return df, axes, cols


def define_dilepton_kinematics(df):
    # Preserve the lepton mass convention used in each era's selection.
    second_mass = 0 if not config.run3 else 1
    df = df.Define(
        "Lep1_mom4",
        "ROOT::Math::PtEtaPhiMVector(Lep_pt[0], Lep_eta[0], Lep_phi[0], Lep_mass[0])",
    )
    df = df.Define(
        "Lep2_mom4",
        f"ROOT::Math::PtEtaPhiMVector(Lep_pt[1], Lep_eta[1], Lep_phi[1], Lep_mass[{second_mass}])",
    )
    df = df.Define(
        "ll_mom4",
        "ROOT::Math::PxPyPzEVector(Lep1_mom4) + ROOT::Math::PxPyPzEVector(Lep2_mom4)",
    )
    df = df.Define("mll", "ll_mom4.mass()")
    df = df.Filter(f"mll > {mass_min} && mll < {mass_max}")
    df = df.Define("ptll", "ll_mom4.pt()")
    df = df.Define("yll", "ll_mom4.Rapidity()")
    df = df.Define("phill", "ll_mom4.phi()")

    return df


def define_wlike_leptons(df):
    df = df.Define("TrigLep_charge", "isEvenEvent ? -1 : 1")
    df = df.Define("NonTrigLep_charge", "-TrigLep_charge")
    for prefix in ("TrigLep", "NonTrigLep"):
        mask = f"{prefix}_charge == Lep_charge"
        for field in ("pt", "eta", "phi"):
            df = df.Define(f"{prefix}_{field}", f"Lep_{field}[{mask}][0]")
        if not config.run3:
            df = df.Define(f"{prefix}_pt_uncorr", f"Lep_pt_uncorr[{mask}][0]")
    return df


def apply_recoil(df, results, dataset):
    df = lowpu_histmaker.prepare_met(df, dataset, args, config, recoil)
    if recoil is None:
        return df
    leptons = [
        f"{prefix}_{field}"
        for prefix in ("TrigLep", "NonTrigLep")
        for field in ("pt", "eta", "phi", "charge")
    ]
    uncorrected_leptons = leptons.copy()
    if not config.run3:
        uncorrected_leptons[0] = "TrigLep_pt_uncorr"
        uncorrected_leptons[4] = "NonTrigLep_pt_uncorr"
    return recoil.recoil_Z(
        df,
        results,
        dataset,
        samples.zprocs_recoil_lowpu,
        uncorrected_leptons,
        leptons,
    )


def add_run2_histograms(df, results, axes, cols):
    lowpu_histmaker.add_trigger_match_histogram(df, results)
    df = df.Define("nonTrigMatch", "wrem::inverse(trigMatch)")
    for field, axis in (("pt", axis_ptl), ("eta", axis_etal)):
        lepton = f"Lep_{field}"
        for label, expression in (
            ("leading", "Lep_pt[0] > Lep_pt[1] ? {lep}[0] : {lep}[1]"),
            ("subleading", "Lep_pt[0] > Lep_pt[1] ? {lep}[1] : {lep}[0]"),
            ("plus", "Lep_charge[0] > 0 ? {lep}[0] : {lep}[1]"),
            ("minus", "Lep_charge[0] > 0 ? {lep}[1] : {lep}[0]"),
            ("trg", "{lep}[trigMatch]"),
            ("nontrg", "{lep}[nonTrigMatch]"),
        ):
            column = f"{lepton}_{label}"
            df = df.Define(column, expression.format(lep=lepton))
            results.append(
                df.HistoBoost(
                    f"lep_{field}_{label}", [axis], [column, "nominal_weight"]
                )
            )
    axis_yll = hist.axis.Regular(50, -2.5, 2.5, name="yll")
    results.append(df.HistoBoost("yll", [axis_yll], ["yll", "nominal_weight"]))
    results.append(df.HistoBoost("nominal", axes, [*cols, "nominal_weight"]))
    results.append(
        df.HistoBoost("WlikeMET", [axis_wlike_met], ["met_wlike_pt", "nominal_weight"])
    )
    results.append(
        df.HistoBoost("MET", [axis_met], ["MET_corr_rec_pt", "nominal_weight"])
    )


def add_run3_histograms(df, results):
    axis_recoil_para = hist.axis.Regular(150, -100, 50, name="recoil_para")
    axis_recoil_perp = hist.axis.Regular(100, -50, 50, name="recoil_perp")
    axis_recoil_para_qt = hist.axis.Regular(100, -50, 50, name="recoil_para_qt")
    axis_npv = hist.axis.Regular(15, 0, 15, name="npv")
    df = df.Define(
        "recoil",
        "wrem::compute_recoil_from_met(MET_corr_rec_pt, MET_corr_rec_phi, Lep_pt, Lep_phi, ptll, phill)",
    )
    df = df.Define("recoil_para", "recoil[0]")
    df = df.Define("recoil_perp", "recoil[1]")
    df = df.Define("recoil_para_qt", "recoil_para + ptll")

    results.append(
        df.HistoBoost("met", [axis_met], ["MET_corr_rec_pt", "nominal_weight"])
    )
    results.append(
        df.HistoBoost("met_wlike", [axis_wlike_met], ["met_wlike_pt", "nominal_weight"])
    )
    results.append(
        df.HistoBoost(
            "recoil_para", [axis_recoil_para], ["recoil_para", "nominal_weight"]
        )
    )
    results.append(
        df.HistoBoost(
            "recoil_perp", [axis_recoil_perp], ["recoil_perp", "nominal_weight"]
        )
    )
    results.append(
        df.HistoBoost(
            "recoil_para_qt",
            [axis_recoil_para_qt],
            ["recoil_para_qt", "nominal_weight"],
        )
    )
    results.append(df.HistoBoost("npv", [axis_npv], ["PV_npvsGood", "nominal_weight"]))


def build_graph(df, dataset):
    logger.info(f"build graph for dataset: {dataset.name}")
    results = []
    helicity_helpers = (
        helicity_smoothing_helpers_procs[dataset.name[0]]
        if not config.run3 and dataset.name in samples.vprocs
        else {}
    )
    df, weightsum = lowpu_histmaker.event_weights(df, dataset)
    df, axes, cols = add_generator_histograms(df, results, dataset, helicity_helpers)

    df = lowpu_histmaker.select_leptons(df, dataset, args, config, count=2)
    df = define_dilepton_kinematics(df)
    df = define_wlike_leptons(df)
    df = lowpu_histmaker.nominal_weight(
        df, dataset, args, config, corr_helpers, helicity_helpers
    )

    df = apply_recoil(df, results, dataset)
    df = df.Define(
        "transverseMass",
        "wrem::get_mt_wlike(TrigLep_pt, TrigLep_phi, NonTrigLep_pt, NonTrigLep_phi, MET_corr_rec_pt, MET_corr_rec_phi)",
    )
    df = df.Define(
        "met_wlike_TV2",
        "wrem::get_met_wlike(NonTrigLep_pt, NonTrigLep_phi, MET_corr_rec_pt, MET_corr_rec_phi)",
    )
    df = df.Define("met_wlike_pt", "met_wlike_TV2.Mod()")

    for name, axis, column in (
        ("lep_pt", axis_ptl, "Lep_pt"),
        ("lep_eta", axis_etal, "Lep_eta"),
        ("mll", axis_mll, "mll"),
        ("ptll", axis_ptll, "ptll"),
        ("transverseMass", axis_mt, "transverseMass"),
    ):
        results.append(df.HistoBoost(name, [axis], [column, "nominal_weight"]))

    if not config.run3:
        add_run2_histograms(df, results, axes, cols)
        histograms = (("nominal", axes, cols), ("transverseMass", axes_mt, cols_mt))
        df = lowpu_histmaker.add_systematics(
            df,
            results,
            dataset,
            args,
            config,
            corr_helpers,
            helicity_helpers,
            recoil,
            histograms,
            "Z",
        )
    else:
        add_run3_histograms(df, results)

    if args.unfolding and args.poiAsNoi and dataset.group == base_group:
        unfolder_z.add_poi_as_noi_histograms(df, results, axes, cols)
    if hasattr(dataset, "out_of_acceptance"):
        dataset.name += "OOA"
    return results, weightsum


resultdict = narf.build_and_run(datasets, build_graph)

if not args.noScaleToData:
    scale_to_data(resultdict)
    aggregate_groups(datasets, resultdict, args.aggregateGroups)

write_analysis_output(resultdict, config.output_name(args, "Z"), args)
