"""Shared event selection and corrections for the low-pileup histmakers."""

import hist

import narf
from wremnants.production import muon_selections, systematics, theory_corrections
from wremnants.production.datasets.dataset_tools import getDatasets
from wremnants.utilities import binning, samples
from wums import logging

logger = logging.child_logger(__name__)

LEPTON_PT_MIN = 25
_MUON_ACCEPTANCE = "abs(Muon_eta) < 2.4 && abs(Muon_dxybs) < 0.05"
_ELECTRON_GAP_VETO = "!(abs(Electron_eta) > 1.4442 && abs(Electron_eta) < 1.566)"
_PREFIRE_OBJECTS = (
    "Jet_pt, Jet_eta, Jet_phi, Jet_muEF, Jet_neEmEF, Jet_chEmEF, "
    "Photon_pt, Photon_eta, Photon_phi, Lep_pt, Lep_eta, Lep_phi"
)


def get_datasets(args, config, logger):
    opposite_stream = (
        config.electron_stream if args.flavor in ("mu", "mumu") else config.muon_stream
    )
    datasets = getDatasets(
        maxFiles=args.maxFiles,
        filt=args.filterProcs,
        excl=[*args.excludeProcs, f"{opposite_stream}_{args.era}"],
        aux=args.auxiliaryProcs,
        base_path=args.dataPath,
        era=args.era,
        nanoVersion=config.nano_version,
    )
    for dataset in datasets:
        logger.info(f"Dataset {dataset.name}")
    return datasets


def setup_reconstruction(args, config, boson):
    if not config.run3:
        from wremnants.production import lowpu  # noqa: F401
    elif boson == "W":
        narf.clingutils.Declare('#include "lowpu_utils.hpp"')

    # The Z graph uses W-like MET and recoil utilities even with --noRecoil.
    if not args.noRecoil or boson == "Z":
        from wremnants.production import recoil_tools

        if not args.noRecoil:
            # Use the existing low-PU calibration, trained on 2017 data.
            return recoil_tools.Recoil("lowPU", args, args.flavor)
    return None


def event_weights(df, dataset):
    if dataset.is_data:
        df = df.DefinePerSample("weight", "1.0")
    else:
        df = df.Define("weight", "std::copysign(1.0, genWeight)")
    return df.Define("isEvenEvent", "event % 2 == 0"), df.SumAndCount("weight")


def _lepton_columns(df, particle, pt):
    df = df.Define("Lep_pt", f"{pt}[goodLeptons]")
    for field in ("eta", "phi", "mass", "charge"):
        df = df.Define(f"Lep_{field}", f"{particle}_{field}[goodLeptons]")
    return df


def _select_calibrated_leptons(df, dataset, muon, count):
    if muon:
        particle = "Muon"
        if dataset.is_data:
            df = df.Filter("HLT_HIMu17").Define(
                "Muon_pt_corr",
                "wrem::applyRochesterData(Muon_pt, Muon_eta, Muon_phi, Muon_charge)",
            )
        else:
            df = df.Filter("HLT_Mu17").Define(
                "Muon_pt_corr",
                "wrem::applyRochesterMC(Muon_pt, Muon_eta, Muon_phi, Muon_charge, Muon_genPartIdx, GenPart_pt, Muon_nTrackerLayers, run, luminosityBlock, event)",
            )
        df = df.Define(
            "vetoMuons", f"Muon_pt_corr > 10 && Muon_looseId && {_MUON_ACCEPTANCE}"
        ).Filter(f"Sum(vetoMuons) == {count}")
        df = df.Define(
            "vetoElectrons",
            "Electron_pt > 10 && Electron_cutBased > 0 && abs(Electron_eta) < 2.4",
        ).Filter("Sum(vetoElectrons) == 0")
        selection = f"vetoMuons && Muon_pt_corr > {LEPTON_PT_MIN} && Muon_mediumId"
        if count == 2:
            selection += " && Muon_pt_corr < 9e99 && Muon_pfRelIso04_all < 0.15"
        raw_pt = "Muon_pt"
    else:
        particle = "Electron"
        trigger = (
            "HLT_HIEle20_WPLoose_Gsf" if dataset.is_data else "HLT_Ele20_WPLoose_Gsf"
        )
        df = df.Filter(trigger).Define(
            "Electron_pt_corr",
            f"wrem::applyEGammaScaleSmearingUnc({int(dataset.is_data)}, Electron_pt, Electron_eta, Electron_dEscaleUp, Electron_dEscaleDown, Electron_dEsigmaUp, Electron_dEsigmaDown, 0)",
        )
        df = df.Define(
            "Electron_pt_uncorr",
            "wrem::Egamma_undoCorrection(Electron_pt, Electron_eta, Electron_ecalCorr)",
        )
        df = df.Define(
            "vetoElectrons",
            "Electron_pt_corr > 10 && Electron_cutBased > 0 && abs(Electron_eta) < 2.4",
        ).Filter(f"Sum(vetoElectrons) == {count}")
        df = df.Define(
            "vetoMuons",
            f"Muon_pt > 10 && Muon_looseId && {_MUON_ACCEPTANCE} && abs(Muon_dz) < 0.2",
        ).Filter("Sum(vetoMuons) == 0")
        selection = f"vetoElectrons && {_ELECTRON_GAP_VETO} && Electron_pt_corr > {LEPTON_PT_MIN}"
        if count == 1:
            df = df.Define(
                "Electron_MediumID",
                "wrem::electron_id::pass_cutbased_noiso<3>(Electron_vidNestedWPBitmap)",
            )
            selection += " && Electron_MediumID > 0"
        else:
            selection += " && Electron_cutBased >= 3 && Electron_pt_corr < 9e99"
        raw_pt = "Electron_pt_uncorr"

    df = df.Define("goodLeptons", selection).Filter(f"Sum(goodLeptons) == {count}")
    df = _lepton_columns(df, particle, f"{particle}_pt_corr")
    df = df.Define("Lep_pt_uncorr", f"{raw_pt}[goodLeptons]")
    if count == 1:
        isolation = (
            "Muon_pfRelIso04_all[goodLeptons] < 0.15"
            if muon
            else "wrem::electron_id::pass_iso<3>(Electron_vidNestedWPBitmap[goodLeptons])[0] > 0"
        )
        df = df.Define("passIso", isolation)
    else:
        df = df.Filter("(Lep_charge[0] + Lep_charge[1]) == 0")

    df = (
        df.Define(
            "goodTrigObjs",
            f"wrem::good{particle}TriggerCandidateLowPU(TrigObj_id, TrigObj_pt, TrigObj_l1pt, TrigObj_l2pt, TrigObj_filterBits)",
        )
        .Define(
            "trigMatch",
            "wrem::hasTriggerMatchLowPU(Lep_eta, Lep_phi, TrigObj_eta[goodTrigObjs], TrigObj_phi[goodTrigObjs])",
        )
        .Filter("Sum(trigMatch) > 0")
    )
    return df


def _select_run3_w_muon(df, pt_max):
    df = df.Define(
        "vetoMuons", f"Muon_looseId && Muon_pt > 10 && {_MUON_ACCEPTANCE}"
    ).Filter("Sum(vetoMuons) == 1")
    df = muon_selections.veto_electrons(df)
    df = df.Define(
        "goodLeptons",
        f"vetoMuons && Muon_mediumId && Muon_isGlobal && Muon_highPurity "
        f"&& Muon_pt > {LEPTON_PT_MIN} && Muon_pt < {pt_max}",
    ).Filter("Sum(goodLeptons) == 1")
    df = _lepton_columns(df, "Muon", "Muon_pt")
    return df.Define("passIso", "Muon_pfRelIso04_all[goodLeptons][0] < 0.15")


def _select_run3_leptons(df, muon, count, w_pt_max):
    if count == 1:
        if not muon:
            raise NotImplementedError(
                "Run 3 low-pileup W electron selection is unavailable"
            )
        return _select_run3_w_muon(df, w_pt_max)

    if muon:
        selection = (
            f"Muon_mediumId && Muon_pt > {LEPTON_PT_MIN} "
            f"&& Muon_pfRelIso04_all < 0.15 && {_MUON_ACCEPTANCE}"
        )
    else:
        selection = (
            f"Electron_cutBased >= 3 && Electron_pt > {LEPTON_PT_MIN} "
            "&& Electron_pfRelIso04_all < 0.15 && abs(Electron_eta) < 2.4 "
            f"&& {_ELECTRON_GAP_VETO} && abs(Electron_dxy) < 0.05"
        )

    particle = "Muon" if muon else "Electron"
    df = df.Define("goodLeptons", selection).Filter("Sum(goodLeptons) == 2")
    df = _lepton_columns(df, particle, f"{particle}_pt")
    return df.Filter("(Lep_charge[0] + Lep_charge[1]) == 0")


def select_leptons(df, dataset, args, config, count):
    muon = args.flavor in ("mu", "mumu")
    if not config.run3:
        df = _select_calibrated_leptons(df, dataset, muon, count)
    else:
        df = _select_run3_leptons(df, muon, count, config.w_pt_max)
    return muon_selections.apply_met_filters(df)


def _experimental_weight(df, muon):
    if muon:
        df = df.Define("lepSF_ISO", "wrem::lepSF(Lep_pt, Lep_eta, Lep_charge, 1)")
        df = df.Define("lepSF_IDIP", "wrem::lepSF(Lep_pt, Lep_eta, Lep_charge, 2)")
        id_iso = "lepSF_IDIP*lepSF_ISO"
    else:
        df = df.Define("lepSF_IDISO", "wrem::lepSF(Lep_pt, Lep_eta, Lep_charge, 3)")
        id_iso = "lepSF_IDISO"
    pdg_id = 13 if muon else 11
    df = df.Define(
        "lepSF_HLT", f"wrem::lepSF_HLT_q(Lep_pt, Lep_eta, Lep_charge, {pdg_id})"
    )
    df = df.Define("prefireCorr", f"wrem::prefireCorr(0, {_PREFIRE_OBJECTS})")
    return df.Define("exp_weight", f"{id_iso}*lepSF_HLT*prefireCorr")


def nominal_weight(df, dataset, args, config, corr_helpers, helicity_helpers):
    if dataset.is_data:
        return df.DefinePerSample("nominal_weight", "1.0")
    if not config.run3:
        df = _experimental_weight(df, args.flavor in ("mu", "mumu"))
    elif dataset.name not in samples.vprocs:
        return df.Define("nominal_weight", "weight")
    return theory_corrections.define_theory_weights_and_corrs(
        df,
        dataset.name,
        corr_helpers,
        args,
        helicity_smoothing_helpers=helicity_helpers,
    )


def prepare_met(df, dataset, args, config, recoil):
    met = "MET" if not config.run3 else args.met
    if config.run3 and met == "RawPFMET":
        fallback_fields = [
            field
            for field in ("pt", "phi")
            if not df.HasColumn(f"RawPFMET_{field}") and df.HasColumn(f"RawMET_{field}")
        ]
        if fallback_fields:
            logger.warning(
                f"{dataset.name}: missing RawPFMET branches for "
                f"{', '.join(fallback_fields)}. Using RawMET instead"
            )

        # NanoAODv15 uses RawPFMET; the recoil calibration reads RawMET.
        source, target = ("RawPFMET", "RawMET") if recoil else ("RawMET", "RawPFMET")
        fields = ("pt", "phi", "sumEt") if recoil else ("pt", "phi")
        for field in fields:
            if not df.HasColumn(f"{target}_{field}") and df.HasColumn(
                f"{source}_{field}"
            ):
                df = df.Alias(f"{target}_{field}", f"{source}_{field}")
    if config.run3:
        input_met = "RawMET" if recoil and met == "RawPFMET" else met
        for field in ("pt", "phi"):
            if not df.HasColumn(f"{input_met}_{field}"):
                raise RuntimeError(
                    f"Missing {input_met}_{field} in dataset {dataset.name}"
                )
    if recoil is None:
        for field in ("pt", "phi"):
            df = df.Alias(f"MET_corr_rec_{field}", f"{met}_{field}")
    return df


def add_trigger_match_histogram(df, results):
    df = df.Define("noTrigMatch", "Sum(trigMatch)")
    axis = hist.axis.Regular(5, 0, 5, name="lin")
    results.append(
        df.HistoBoost("noTrigMatch", [axis], ["noTrigMatch", "nominal_weight"])
    )


def _add_muon_efficiency_hists(df, results, name, axes, cols):
    from wremnants.production.lowpu import lepSF_systs

    variations = (("DATA_stat", 1), ("DATA_syst", 2), ("MC_stat", -1), ("MC_syst", -2))
    id_iso_variations = (("stat", 1), ("DATA_syst", 2), ("MC_syst", -2))
    for efficiency, size, shifts in (
        ("HLT", 120, variations),
        ("ISO", 36, id_iso_variations),
        ("IDIP", 36, id_iso_variations),
    ):
        for shift, index in shifts:
            df = lepSF_systs(
                df,
                results,
                f"muSF_{efficiency}_{shift}",
                size,
                f"wrem::lepSF_{efficiency}_var_mu({index}, Lep_pt, Lep_eta, Lep_charge)",
                name,
                axes,
                cols,
            )
    return df


def add_systematics(
    df,
    results,
    dataset,
    args,
    config,
    corr_helpers,
    helicity_helpers,
    recoil,
    histograms,
    boson,
):
    if dataset.is_data:
        return df
    if not config.run3:
        df = df.Define(
            "prefireCorr_syst", f"wrem::prefireCorr_syst({_PREFIRE_OBJECTS})"
        )
        df = df.Define(
            "prefireCorr_syst_tensor",
            "Eigen::TensorFixedSize<double, Eigen::Sizes<2>> res; auto w = nominal_weight*prefireCorr_syst; std::copy(std::begin(w), std::end(w), res.data()); return res;",
        )
    for name, axes, cols in histograms:
        if not config.run3:
            results.append(
                df.HistoBoost(
                    f"{name}_prefireCorr",
                    axes,
                    [*cols, "prefireCorr_syst_tensor"],
                    tensor_axes=[binning.down_up_axis],
                )
            )
        if dataset.name in samples.vprocs:
            df = systematics.add_theory_hists(
                results,
                df,
                args,
                dataset.name,
                corr_helpers,
                helicity_helpers,
                axes,
                cols,
                base_name=name,
                for_wmass=boson == "W",
            )
        if not config.run3 and args.flavor in ("mu", "mumu"):
            df = _add_muon_efficiency_hists(df, results, name, axes, cols)
        if not config.run3 and recoil is not None and args.recoilUnc:
            add_recoil_unc = (
                recoil.add_recoil_unc_W if boson == "W" else recoil.add_recoil_unc_Z
            )
            df = add_recoil_unc(df, results, dataset, cols, axes, name)
    return df
