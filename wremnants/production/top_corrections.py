import hist

from wremnants.production import systematics
from wremnants.utilities import binning, common
from wums import logging

logger = logging.child_logger(__name__)

# The corrections are derived for ttbar and must not be applied to single top or to
# ttX, see https://twiki.cern.ch/twiki/bin/view/CMS/TopPtReweighting
ttbar_procs = ["TTLeptonic", "TTSemileptonic"]

axis_topScaleVar = hist.axis.StrCategory(["muR", "muF"], name="scaleVar")

# Ratio of the NNLO QCD + NLO EW calculation to POWHEG+Pythia8 for the top quark pt
# spectrum, parametrised by the TOP PAG (JHEP 1710 (2017) 186). It has to be evaluated
# with the parton level top quark, 'isLastCopy' (after radiation and before decay), and
# is frozen above 500 GeV, beyond the range in which it was derived.
top_pt_sf = "(0.103*std::exp(-0.0118*std::min<double>({pt}, 500.)) - 0.000134*std::min<double>({pt}, 500.) + 0.973)"


def is_ttbar_dataset(dataset_name):
    return any(dataset_name.startswith(p) for p in ttbar_procs)


def define_top_pt_weight(df, dataset_name):
    """NNLO-NLO top pt reweighting, unity for the processes it does not apply to"""
    if not is_ttbar_dataset(dataset_name):
        return df.DefinePerSample("topPtWeight", "1.0")

    logger.debug(f"Define the NNLO-NLO top pt reweighting for {dataset_name}")
    # bit 13 of the status flags is 'isLastCopy'
    df = df.Define(
        "topQuark", "GenPart_pdgId == 6 && (GenPart_statusFlags & (1 << 13))"
    )
    df = df.Define(
        "antiTopQuark", "GenPart_pdgId == -6 && (GenPart_statusFlags & (1 << 13))"
    )
    # guard against events without a last-copy top or antitop, which are left unweighted
    df = df.Define(
        "topPt", "ROOT::VecOps::Any(topQuark) ? GenPart_pt[topQuark][0] : -1.f"
    )
    df = df.Define(
        "antiTopPt",
        "ROOT::VecOps::Any(antiTopQuark) ? GenPart_pt[antiTopQuark][0] : -1.f",
    )
    df = df.Define(
        "topPtWeight",
        f"topPt < 0 || antiTopPt < 0 ? 1.0 : std::sqrt({top_pt_sf.format(pt='topPt')}*{top_pt_sf.format(pt='antiTopPt')})",
    )
    return df


def define_top_theory_weights(df, dataset_name, weight_truncate=10.0):
    """Define LHE QCD scale (muR, muF), PS ISR/FSR, and b-fragmentation weight
    columns for Top datasets (TT vs ST decorrelated for muR/muF/ISR, correlated
    for FSR and b-fragmentation). Must be called after `nominal_weight` is defined.
    """
    is_tt = is_ttbar_dataset(dataset_name)
    cols = set(df.GetColumnNames())
    # UL16 amcatnlo ST_s-channel stores non-nominal LHEScaleWeight divided by 2
    non_nom_scale = 2.0 if dataset_name.startswith("SingleTschan") else 1.0

    # Unit 2x2 tensor scaled by nominal_weight for the complementary sub-process
    unit_2x2 = "wrem::top_scale_2x2_t res; res.setConstant(nominal_weight); return res;"
    active_2x2 = (
        f"auto res = wrem::makeTopMuRMuFTensor(LHEScaleWeight, {weight_truncate}, "
        f"{non_nom_scale}); res = nominal_weight * res; return res;"
        if "LHEScaleWeight" in cols
        else unit_2x2
    )
    df = df.Define("topQcdScaleTT_wnom", active_2x2 if is_tt else unit_2x2)
    df = df.Define("topQcdScaleST_wnom", unit_2x2 if is_tt else active_2x2)

    if "PSWeight" in cols:
        df = df.Define(
            "topPS_tensor",
            f"wrem::makePSWeightTensor(PSWeight, {weight_truncate})",
        )
        df = df.Define(
            "topPSISRTT_wnom",
            "nominal_weight * topPS_tensor(0)" if is_tt else "nominal_weight",
        )
        df = df.Define(
            "topPSISRST_wnom",
            "nominal_weight" if is_tt else "nominal_weight * topPS_tensor(0)",
        )
        df = df.Define("topPSFSR_wnom", "nominal_weight * topPS_tensor(1)")
    else:
        df = df.Define("topPSISRTT_wnom", "nominal_weight")
        df = df.Define("topPSISRST_wnom", "nominal_weight")
        df = df.Define("topPSFSR_wnom", "nominal_weight")

    bfrag_cols = {
        "GenPart_pdgId",
        "GenPart_genPartIdxMother",
        "GenPart_pt",
        "GenPart_eta",
        "GenPart_phi",
        "GenJet_pt",
        "GenJet_eta",
        "GenJet_phi",
        "GenJet_hadronFlavour",
    }
    if bfrag_cols.issubset(cols):
        df = df.Define(
            "topBFrag_wnom",
            "auto res = wrem::makeTopBFragTensor("
            "GenPart_pdgId, GenPart_genPartIdxMother, GenPart_pt, GenPart_eta, GenPart_phi, "
            "GenJet_pt, GenJet_eta, GenJet_phi, GenJet_hadronFlavour); "
            "res = nominal_weight * res; return res;",
        )
    else:
        df = df.Define(
            "topBFrag_wnom",
            "wrem::top_bfrag_t res; res.setConstant(nominal_weight); return res;",
        )
    return df


def add_top_theory_hists(
    results, df, axes, cols, base_name="nominal", storage_type=hist.storage.Double()
):
    """Book LHE muR/muF (TT, ST), PS ISR (TT, ST), PS FSR (correlated), and
    b-fragmentation (correlated) systematic histograms for Top datasets."""
    systematics.add_syst_hist(
        results,
        df,
        common.hist_name(base_name, syst="topQcdScaleTT"),
        axes,
        cols,
        "topQcdScaleTT_wnom",
        [axis_topScaleVar, binning.down_up_axis],
        storage_type=storage_type,
    )
    systematics.add_syst_hist(
        results,
        df,
        common.hist_name(base_name, syst="topQcdScaleST"),
        axes,
        cols,
        "topQcdScaleST_wnom",
        [axis_topScaleVar, binning.down_up_axis],
        storage_type=storage_type,
    )
    systematics.add_syst_hist(
        results,
        df,
        common.hist_name(base_name, syst="topPSISRTT"),
        axes,
        [*cols, "topPSISRTT_wnom"],
        storage_type=storage_type,
    )
    systematics.add_syst_hist(
        results,
        df,
        common.hist_name(base_name, syst="topPSISRST"),
        axes,
        [*cols, "topPSISRST_wnom"],
        storage_type=storage_type,
    )
    systematics.add_syst_hist(
        results,
        df,
        common.hist_name(base_name, syst="topPSFSR"),
        axes,
        [*cols, "topPSFSR_wnom"],
        storage_type=storage_type,
    )
    systematics.add_syst_hist(
        results,
        df,
        common.hist_name(base_name, syst="topBFrag"),
        axes,
        cols,
        "topBFrag_wnom",
        [binning.down_up_axis],
        storage_type=storage_type,
    )
    return df
