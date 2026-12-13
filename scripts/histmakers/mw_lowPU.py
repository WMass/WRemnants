import math
import os

from wremnants.utilities import common, lowpu_config
from wums import logging

analysis_label = common.analysis_label(os.path.basename(__file__))
args, config = lowpu_config.parse_args(analysis_label, "W")
logger = logging.setup_logger(__file__, args.verbose, args.noColorLogger)

import hist

import narf
from wremnants.production import (
    generator_level_definitions,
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
recoil = lowpu_histmaker.setup_reconstruction(args, config, "W")

base_group = f"W{flavor}nu"
mtw_min = 40

axis_ptW = hist.axis.Variable(
    [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 40, 50, 60, 75, 90, 150],
    name="ptW",
    underflow=False,
    overflow=True,
)
axis_mt = hist.axis.Variable(
    [0, 20] + list(range(mtw_min, 150, 1)) + [150],
    name="mt",
    underflow=False,
    overflow=True,
)

lepton_cols = ["lep_pt", "lep_eta", "lep_charge"]
if not config.run3:
    lepton_axes = [
        hist.axis.Variable(
            [25, 30, 35, 40, 45, 50, 55], name="pt", underflow=False, overflow=True
        ),
        hist.axis.Regular(4, -2.4, 2.4, name="eta", underflow=False, overflow=False),
        binning.axis_charge,
    ]
    axes_mt = [*lepton_axes, axis_mt, binning.axis_passIso]
    cols_mt = [*lepton_cols, "transverseMass", "passIso"]
else:
    lepton_axes = [
        hist.axis.Regular(
            args.ptBins,
            lep_pt_min,
            config.w_pt_max,
            name="pt",
            underflow=False,
            overflow=False,
        ),
        hist.axis.Regular(
            args.etaBins, -2.4, 2.4, name="eta", underflow=False, overflow=False
        ),
        hist.axis.Regular(2, -2, 2, name="charge", underflow=False, overflow=False),
    ]
    axes_mt = [axis_mt, *lepton_axes, binning.axis_passIso]
    cols_mt = ["transverseMass", *lepton_cols, "passIso"]

nominal_axes = [*lepton_axes, axis_ptW, binning.axis_passIso, binning.axis_passMT]
nominal_cols = [*lepton_cols, "ptW", "passIso", "passMT"]

helicity_smoothing_helpers_procs = theory_corrections.make_helicity_smoothing_helpers(
    args.pdfs, args.theoryCorr, era=args.era
)

if args.unfolding:
    unfolding_axes = {}
    unfolding_cols = {}
    unfolding_selections = {}
    for level in args.unfoldingLevels:
        a, c, s = binning.get_unfolding_dilepton_axes(
            args.unfoldingAxes,
            {"ptll": axis_ptW.edges},
            level,
            add_out_of_acceptance_axis=args.poiAsNoi,
        )

        unfolding_axes[level] = a
        unfolding_cols[level] = c
        unfolding_selections[level] = s

        if not args.poiAsNoi:
            datasets = unfolding_tools.add_out_of_acceptance(datasets, group=base_group)
            if len(args.unfoldingLevels) > 1:
                logger.warning(
                    f"Exact unfolding with multiple gen level definitions is not possible, take first one: {args.unfoldingLevels[0]} and continue."
                )
                break
    args.aggregateGroups.append(f"{base_group}OOA")


theory_corrs = [*args.theoryCorr, *args.ewTheoryCorr]
corr_helpers = theory_corrections.load_corr_helpers(
    [d.name for d in datasets if d.name in samples.vprocs], theory_corrs
)


def add_generator_histograms(df, results, dataset, helicity_smoothing_helpers):
    axes = nominal_axes
    cols = nominal_cols

    if args.unfolding and dataset.group == base_group:
        df = unfolding_tools.define_gen_level(
            df, dataset.name, args.unfoldingLevels, mode=analysis_label
        )

        if hasattr(dataset, "out_of_acceptance"):
            df = unfolding_tools.select_fiducial_space(
                df,
                args.unfoldingLevels[0],
                mode="wmass",
                pt_min=args.pt[1],
                pt_max=args.pt[2],
                mtw_min=mtw_min,
                selections=unfolding_selections[args.unfoldingLevels[0]],
                accept=False,
            )
        else:
            for level in args.unfoldingLevels:
                logger.debug(f"Select events in {level} fiducial phase space")
                df = unfolding_tools.select_fiducial_space(
                    df,
                    level,
                    mode="wmass",
                    pt_min=args.pt[1],
                    pt_max=args.pt[2],
                    mtw_min=mtw_min,
                    selections=unfolding_selections[level],
                    select=not args.poiAsNoi,
                    accept=True,
                )

                if args.poiAsNoi:
                    df_xnorm = df.Filter(f"{level}_acceptance")
                else:
                    df_xnorm = df

                unfolding_tools.add_xnorm_histograms(
                    results,
                    df_xnorm,
                    args,
                    dataset.name,
                    corr_helpers,
                    helicity_smoothing_helpers,
                    [a for a in unfolding_axes[level] if a.name != "acceptance"],
                    [c for c in unfolding_cols[level] if c != f"{level}_acceptance"],
                    base_name=level,
                )
                if not args.poiAsNoi:
                    axes = [*axes, *unfolding_axes[level]]
                    cols = [*cols, *unfolding_cols[level]]
                    break

    return df, axes, cols


def define_lepton_kinematics(df):
    for field in ("pt", "eta", "phi", "charge"):
        value = f"Lep_{field}[0]"
        if field == "charge" and config.run3:
            value = f"static_cast<float>({value})"
        df = df.Define(f"lep_{field}", value)
    if not config.run3:
        df = df.Define("lep_pt_uncorr", "Lep_pt_uncorr[0]")
        df = df.Define("lep_abseta", "abs(lep_eta)")
    return df


def match_prompt_lepton(df, dataset):
    if config.run3 or dataset.is_data or dataset.group == "QCD" or args.noGenMatchMC:
        return df
    # Match to prompt leptons, including those from tau decays.
    df = generator_level_definitions.define_postfsr_vars(df)
    post_fsr_leptons = "postfsrMuons" if flavor == "mu" else "postfsrElectrons"
    return df.Filter(
        f"wrem::hasMatchDR2(lep_eta, lep_phi, GenPart_eta[{post_fsr_leptons}], GenPart_phi[{post_fsr_leptons}], 0.09)"
    )


def apply_recoil(df, results, dataset):
    df, met_columns = lowpu_histmaker.prepare_met(df, dataset, args, config, recoil)
    if recoil is None:
        return df
    if not config.run3:
        uncorrected_lepton = ["lep_pt_uncorr", "lep_eta", "lep_phi", "lep_charge"]
        fakerate = {
            "cols_fakerate": [*lepton_cols, "passIso", "transverseMass"],
            "axes_fakerate": [*lepton_axes, binning.axis_passIso, axis_mt],
        }
    else:
        uncorrected_lepton = ["lep_pt", "lep_eta", "lep_phi", "lep_charge"]
        fakerate = {}
    return recoil.recoil_W(
        df,
        results,
        dataset,
        samples.vprocs,
        uncorrected_lepton,
        ["lep_pt", "lep_eta", "lep_phi", "lep_charge"],
        mtw_min=mtw_min,
        met_columns=met_columns,
        **fakerate,
    )


def add_run2_histograms(df, results):
    axis_pt = hist.axis.Regular(
        config.w_pt_max - lep_pt_min,
        lep_pt_min,
        config.w_pt_max,
        name="pt",
        underflow=False,
        overflow=True,
    )
    axis_eta = hist.axis.Regular(
        24, -2.4, 2.4, name="eta", underflow=False, overflow=False
    )
    axis_phi = hist.axis.Regular(50, -math.pi, math.pi, name="phi", circular=True)
    lowpu_histmaker.add_trigger_match_histogram(df, results)
    results.append(
        df.HistoBoost(
            "lep_pt_eta_phi",
            [
                axis_pt,
                axis_eta,
                axis_phi,
                binning.axis_charge,
                binning.axis_passMT,
                binning.axis_passIso,
            ],
            [
                "lep_pt",
                "lep_eta",
                "lep_phi",
                "lep_charge",
                "passMT",
                "passIso",
                "nominal_weight",
            ],
        )
    )


def add_run3_histograms(df, results, dataset):
    axis_pt = hist.axis.Regular(
        config.w_pt_max - lep_pt_min,
        lep_pt_min,
        config.w_pt_max,
        name="pt",
        underflow=False,
        overflow=False,
    )
    axis_eta = hist.axis.Regular(
        24, -2.4, 2.4, name="eta", underflow=False, overflow=False
    )
    axis_met = hist.axis.Regular(100, 0, 100, name="MET")
    axis_npv = hist.axis.Regular(15, 0, 15, name="npv")
    uncorr_weight = (
        "nominal_weight_uncorr"
        if dataset.name in samples.vprocs and not dataset.is_data
        else "weight"
    )
    results.append(
        df.HistoBoost(
            "nominal_uncorr",
            nominal_axes,
            [*nominal_cols, uncorr_weight],
            storage=hist.storage.Weight(),
        )
    )

    # Finer pt/eta binning for plotting purposes (the pt/eta axes in `nominal`
    # are coarse to keep its dimensionality manageable). No mt axis, so this
    # stays small even at fine binning.
    results.append(
        df.HistoBoost(
            "lep_pt_eta",
            [
                axis_pt,
                axis_eta,
                lepton_axes[2],
                binning.axis_passIso,
                binning.axis_passMT,
            ],
            [*lepton_cols, "passIso", "passMT", "nominal_weight"],
        )
    )

    # Keep passIso/passMT as axes (like `nominal`) rather than pre-filtering to the
    # signal region, so the same plots can be made in other regions via --selection.
    results.append(
        df.HistoBoost(
            "met",
            [axis_met, binning.axis_passIso, binning.axis_passMT],
            ["MET_corr_rec_pt", "passIso", "passMT", "nominal_weight"],
        )
    )
    results.append(
        df.HistoBoost(
            "npv",
            [axis_npv, binning.axis_passIso, binning.axis_passMT],
            ["PV_npvsGood", "passIso", "passMT", "nominal_weight"],
        )
    )


def add_unfolding_yields(df, results, axes, cols):
    for level in args.unfoldingLevels:
        noiAsPoiHistName = common.hist_name("nominal", syst=f"{level}_yieldsUnfolding")
        logger.debug(
            f"Creating special histogram '{noiAsPoiHistName}' for unfolding to treat POIs as NOIs"
        )
        yield_axes = [*axes, *unfolding_axes[level]]
        yield_cols = [*cols, *unfolding_cols[level]]
        results.append(
            df.HistoBoost(
                noiAsPoiHistName,
                yield_axes,
                [*yield_cols, "nominal_weight"],
            )
        )


def add_lepton_scale_histogram(df, results):
    # dummy lepton momentum scale
    netabins = 1
    nweights = 21
    mag = 1.0e-4
    df = df.Define(
        f"leptonScaleDummy{netabins}Bins",
        f"wrem::dummyScaleFromMassWeights<{netabins}, {nweights}>(nominal_weight, massWeight_tensor, lep_abseta, {mag})",
    )
    scale_etabins_axis = hist.axis.Regular(
        netabins, -2.4, 2.4, name="scaleEtaSlice", underflow=False, overflow=False
    )
    leptonMuonScaleSyst = df.HistoBoost(
        "transverseMass_leptonScaleSyst",
        axes_mt,
        [*cols_mt, f"leptonScaleDummy{netabins}Bins"],
        tensor_axes=[binning.down_up_axis, scale_etabins_axis],
    )
    results.append(leptonMuonScaleSyst)


def build_graph(df, dataset):
    logger.info(f"build graph for dataset: {dataset.name}")
    results = []
    helicity_helpers = (
        helicity_smoothing_helpers_procs[dataset.name[0]]
        if dataset.name in samples.vprocs
        else None
    )
    df, weightsum = lowpu_histmaker.event_weights(df, dataset, config)
    df, axes, cols = add_generator_histograms(df, results, dataset, helicity_helpers)

    df = lowpu_histmaker.select_leptons(df, dataset, args, config, count=1)
    df = define_lepton_kinematics(df)
    df = lowpu_histmaker.nominal_weight(
        df, dataset, args, config, corr_helpers, helicity_helpers
    )
    df = match_prompt_lepton(df, dataset)

    df = apply_recoil(df, results, dataset)
    df = df.Define(
        "transverseMass",
        "wrem::mt_2(lep_pt, lep_phi, MET_corr_rec_pt, MET_corr_rec_phi)",
    )
    df = df.Define(
        "ptW", "wrem::pt_2(lep_pt, lep_phi, MET_corr_rec_pt, MET_corr_rec_phi)"
    )
    df = df.Define("passMT", f"transverseMass > {mtw_min}")

    histograms = (("nominal", axes, cols), ("transverseMass", axes_mt, cols_mt))
    for name, hist_axes, hist_cols in histograms:
        results.append(df.HistoBoost(name, hist_axes, [*hist_cols, "nominal_weight"]))

    if not config.run3:
        add_run2_histograms(df, results)
    else:
        add_run3_histograms(df, results, dataset)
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
        "W",
    )

    if args.unfolding and args.poiAsNoi and dataset.group == base_group:
        add_unfolding_yields(df, results, axes, cols)
    if not config.run3 and dataset.group == base_group:
        add_lepton_scale_histogram(df, results)
    if hasattr(dataset, "out_of_acceptance"):
        dataset.name += "OOA"
    return results, weightsum


resultdict = narf.build_and_run(datasets, build_graph)

if not args.noScaleToData:
    scale_to_data(resultdict)
    aggregate_groups(datasets, resultdict, args.aggregateGroups)

write_analysis_output(resultdict, config.output_name(args, "W"), args)
