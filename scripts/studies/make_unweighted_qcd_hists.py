#!/usr/bin/env python3
"""Produce strictly UNWEIGHTED (weight = 1.0) OS and SS 4D histograms
(eta_48 x pt_17 x recoUT_quantile_10 x charge_2) from QCDmuEnrichPt15_2016PostVFP
for high-statistics AxisExpPolyModel closure tests.

Fills four selections in one RDataFrame pass (each split into OS and SS):
  1. bothID_noTrig_noIso : both muons pass ID (no trigger, no Iso)
  2. bothID_oneIso_noTrig: one muon passes ID+Iso, probe passes ID (no trigger)
  3. bothID_failHLT_noIso: tag passes ID+HLT, probe passes ID & fails HLT (no Iso)
  4. failHLT_exact       : exact failHLT (tag ID+Iso+HLT, probe ID+Iso & fail HLT)

Supports --chunk / --nchunks for parallel Slurm execution and --merge to combine.
"""

import argparse
import glob
import os
import pickle

import hist
import ROOT

import narf
from wremnants.production import muon_efficiencies_insitu, muon_selections
from wremnants.production.datasets.dataset_tools import getDatasets
from wremnants.production.histmaker_tools import make_quantile_helper

UT_QUANTILE_FILE = (
    "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/"
    "260721_inSituEfficiencies/mz_dilepton_maxFiles_m1_effMC.hdf5"
)
DEFAULT_OUTDIR = (
    "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/"
    "261211_unweighted_qcd_closure"
)


def build_and_run_chunk(files, nthreads):
    if nthreads > 1:
        ROOT.ROOT.EnableImplicitMT(nthreads)

    narf.clingutils.Declare('#include "utils.hpp"')

    quantile_helper_failHLT = make_quantile_helper(
        UT_QUANTILE_FILE,
        ["recoUT"],
        ["eta", "pt", "charge"],
        name="utQuantileInput_failHLT",
        processes=["Zmumu_2016PostVFP"],
    )[0]

    axis_eta = hist.axis.Regular(
        48, -2.4, 2.4, name="eta", underflow=False, overflow=False
    )
    axis_pt = hist.axis.Variable(
        muon_efficiencies_insitu.insitu_pt_edges(65.0),
        name="pt",
        underflow=False,
        overflow=False,
    )
    axis_utq = hist.axis.Regular(
        10, 0.0, 1.0, name="recoUT_quantile", underflow=False, overflow=False
    )
    axis_q = hist.axis.Regular(
        2, -2.0, 2.0, name="charge", underflow=False, overflow=False
    )
    axes_4d = [axis_eta, axis_pt, axis_utq, axis_q]

    df = ROOT.RDataFrame("Events", files)

    # Check which isolation branch exists
    cols = set(str(c) for c in df.GetColumnNames())
    iso_branch = (
        "Muon_vtxAgnPfRelIso04_all"
        if "Muon_vtxAgnPfRelIso04_all" in cols
        else "Muon_pfRelIso04_all"
    )

    # Good-ID muons in kinematic fiducial window [26, 65] GeV, |eta| < 2.4
    df = df.Define(
        "idMuons",
        "Muon_isGlobal && Muon_highPurity && Muon_mediumId && abs(Muon_dxybs) < 0.05 "
        "&& Muon_pt > 26.0f && Muon_pt < 65.0f && abs(Muon_eta) < 2.4f",
    )
    df = df.Filter("Sum(idMuons) == 2")

    # Extract the 2 muon indices (0 and 1 in the idMuons mask)
    df = df.Define(
        "mu_idx",
        """ROOT::VecOps::RVec<int> out;
        out.reserve(2);
        for (size_t i = 0; i < idMuons.size(); ++i) {
            if (idMuons[i]) out.push_back(int(i));
        }
        return out;""",
    )
    df = df.Define("m0_pt", "Muon_pt[mu_idx[0]]")
    df = df.Define("m0_eta", "Muon_eta[mu_idx[0]]")
    df = df.Define("m0_phi", "Muon_phi[mu_idx[0]]")
    df = df.Define("m0_q", "Muon_charge[mu_idx[0]]")
    df = df.Define("m0_iso", f"{iso_branch}[mu_idx[0]] < 0.15f")

    df = df.Define("m1_pt", "Muon_pt[mu_idx[1]]")
    df = df.Define("m1_eta", "Muon_eta[mu_idx[1]]")
    df = df.Define("m1_phi", "Muon_phi[mu_idx[1]]")
    df = df.Define("m1_q", "Muon_charge[mu_idx[1]]")
    df = df.Define("m1_iso", f"{iso_branch}[mu_idx[1]] < 0.15f")

    # Dilepton 4-vector and mass window [60, 120] GeV
    df = df.Define(
        "ll_p4",
        """ROOT::Math::PtEtaPhiMVector v0(m0_pt, m0_eta, m0_phi, 0.105658f);
        ROOT::Math::PtEtaPhiMVector v1(m1_pt, m1_eta, m1_phi, 0.105658f);
        return v0 + v1;""",
    )
    df = df.Define("mll", "ll_p4.M()")
    df = df.Filter("mll > 60.0 && mll < 120.0")
    df = df.Define("ptll", "static_cast<float>(ll_p4.Pt())")
    df = df.Define("phill", "static_cast<float>(ll_p4.Phi())")
    df = df.Define("isOS", "(m0_q * m1_q) < 0")
    df = df.Define("isSS", "(m0_q * m1_q) > 0")

    # Trigger matching per leg (2016PostVFP HLT_IsoMu24 || HLT_IsoTkMu24)
    hlt_expr = muon_selections.hlt_string("2016PostVFP")
    df = df.Define(
        "goodTrigObjs",
        "wrem::goodMuonTriggerCandidate<wrem::Era::Era_2016PostVFP>(TrigObj_id, TrigObj_filterBits)",
    )
    df = df.Define("passHLT_evt", hlt_expr)
    df = df.Define(
        "m0_hlt",
        "passHLT_evt && wrem::hasTriggerMatch(m0_eta, m0_phi, TrigObj_eta[goodTrigObjs], TrigObj_phi[goodTrigObjs])",
    )
    df = df.Define(
        "m1_hlt",
        "passHLT_evt && wrem::hasTriggerMatch(m1_eta, m1_phi, TrigObj_eta[goodTrigObjs], TrigObj_phi[goodTrigObjs])",
    )

    # Helper to attach probe columns + recoUT_quantile and book OS/SS HistoBoost (strictly unweighted!)
    def _book_selection(df_in, name, probe_is_m0_expr):
        d = (
            df_in.Define("pr_eta", f"({probe_is_m0_expr}) ? m0_eta : m1_eta")
            .Define("pr_pt", f"({probe_is_m0_expr}) ? m0_pt : m1_pt")
            .Define("pr_phi", f"({probe_is_m0_expr}) ? m0_phi : m1_phi")
            .Define("pr_q", f"({probe_is_m0_expr}) ? m0_q : m1_q")
            .Define(
                "pr_recoUT",
                "static_cast<double>(wrem::zqtproj0_boson(pr_pt, pr_phi, ptll, phill))",
            )
            .Define("pr_recoUT_c", "std::min(std::max(pr_recoUT, -30.0), 100.0 - 1e-4)")
            .Define("pr_eta_d", "static_cast<double>(pr_eta)")
            .Define("pr_pt_d", "static_cast<double>(pr_pt)")
            .Define("pr_q_d", "static_cast<double>(pr_q)")
            .Define(
                "pr_utq",
                quantile_helper_failHLT,
                ["pr_recoUT_c", "pr_eta_d", "pr_pt_d", "pr_q_d"],
            )
        )
        h_os = d.Filter("isOS").HistoBoost(
            f"{name}_OS", axes_4d, ["pr_eta", "pr_pt", "pr_utq", "pr_q"]
        )
        h_ss = d.Filter("isSS").HistoBoost(
            f"{name}_SS", axes_4d, ["pr_eta", "pr_pt", "pr_utq", "pr_q"]
        )
        return h_os, h_ss

    # 1. bothID_noTrig_noIso: randomly (event parity) pick m0 or m1 as probe
    h1_os, h1_ss = _book_selection(df, "bothID_noTrig_noIso", "(event % 2) == 0")

    # 2. bothID_oneIso_noTrig: at least one muon passes Iso; if only one passes Iso, the other is probe;
    #    if both pass Iso, pick by event parity
    df_one_iso = df.Filter("m0_iso || m1_iso")
    h2_os, h2_ss = _book_selection(
        df_one_iso,
        "bothID_oneIso_noTrig",
        "(m0_iso && !m1_iso) ? false : ((!m0_iso && m1_iso) ? true : ((event % 2) == 0))",
    )

    # 3. bothID_failHLT_noIso: exactly 1 HLT-matched muon (tag), the other fails HLT (probe), NO Iso cut
    df_1hlt_noiso = df.Filter("m0_hlt != m1_hlt")
    h3_os, h3_ss = _book_selection(df_1hlt_noiso, "bothID_failHLT_noIso", "!m0_hlt")

    # 4. failHLT_exact: both pass Iso, exactly 1 HLT-matched muon (exact failHLT selection, unweighted)
    df_failhlt = df.Filter("m0_iso && m1_iso && (m0_hlt != m1_hlt)")
    h4_os, h4_ss = _book_selection(df_failhlt, "failHLT_exact", "!m0_hlt")

    hmap = {
        "bothID_noTrig_noIso_OS": h1_os,
        "bothID_noTrig_noIso_SS": h1_ss,
        "bothID_oneIso_noTrig_OS": h2_os,
        "bothID_oneIso_noTrig_SS": h2_ss,
        "bothID_failHLT_noIso_OS": h3_os,
        "bothID_failHLT_noIso_SS": h3_ss,
        "failHLT_exact_OS": h4_os,
        "failHLT_exact_SS": h4_ss,
    }
    ROOT.RDF.RunGraphs(list(hmap.values()))
    out = {k: v.GetValue() for k, v in hmap.items()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--nchunks", type=int, default=1)
    parser.add_argument("--maxFiles", type=int, default=-1)
    parser.add_argument("-j", "--nthreads", type=int, default=8)
    parser.add_argument("-o", "--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    if args.merge:
        chunk_files = sorted(glob.glob(os.path.join(args.outdir, "chunk_*.pkl")))
        if not chunk_files:
            raise RuntimeError(f"No chunk_*.pkl files found in {args.outdir}")
        merged = None
        for cf in chunk_files:
            with open(cf, "rb") as f:
                d = pickle.load(f)
            if merged is None:
                merged = d
            else:
                for k in merged:
                    merged[k] = merged[k] + d[k]
        outpath = os.path.join(args.outdir, "unweighted_qcd_hists.pkl")
        with open(outpath, "wb") as f:
            pickle.dump(merged, f)
        print(f"Merged {len(chunk_files)} chunks -> {outpath}")
        for k, h in merged.items():
            print(f"  {k:28s}: N = {h.values().sum():.0f}")
        return

    datasets = getDatasets(
        maxFiles=args.maxFiles,
        filt=["QCDmuEnrichPt15_2016PostVFP"],
        era="2016PostVFP",
        nanoVersion="v9",
    )
    assert len(datasets) == 1, f"Expected 1 dataset, got {[d.name for d in datasets]}"
    all_files = list(datasets[0].filepaths)
    chunk_files = all_files[args.chunk :: args.nchunks]
    print(
        f"Chunk {args.chunk}/{args.nchunks}: processing {len(chunk_files)}/{len(all_files)} files with {args.nthreads} threads"
    )
    out = build_and_run_chunk(chunk_files, args.nthreads)
    outpath = os.path.join(args.outdir, f"chunk_{args.chunk:03d}.pkl")
    with open(outpath, "wb") as f:
        pickle.dump(out, f)
    print(f"Wrote {outpath}:")
    for k, h in out.items():
        print(f"  {k:28s}: N = {h.values().sum():.0f}")


if __name__ == "__main__":
    main()
