#!/usr/bin/env python3
"""Generate CMS diagnostic figures for the unified Nonprompt (prompt-only MC)
2D (pT, recoUT_quantile) study on failHLT.

Publishes PDF + PNG + .log provenance to:
  /home/submit/david_w/public_html/CMS/WMass/261212_insitu_failHLT_unified_nonprompt/
"""

import argparse
import os
import pickle

import h5py
import matplotlib

matplotlib.use("Agg")
import importlib.util

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from matplotlib.ticker import NullLocator

from wums import ioutils, output_tools, plot_tools

_spec = importlib.util.spec_from_file_location(
    "wrem_styles", "/work/submit/david_w/WRemnants/wremnants/utilities/styles/styles.py"
)
styles = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(styles)

hep.style.use(hep.style.ROOT)

SCRATCH = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch"
)
PROMPT_DIR = "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/261212_inSitu_promptSplit"
QCD_UNW_PKL = (
    "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/"
    "261211_unweighted_qcd_closure/unweighted_qcd_hists.pkl"
)
DEFAULT_OUTDIR = (
    "/home/submit/david_w/public_html/CMS/WMass/261212_insitu_failHLT_unified_nonprompt"
)
PT_COARSE_EDGES = np.array([26, 28, 30, 32, 35, 38, 42, 45, 50, 65], dtype=np.float64)
PT_FINE_EDGES = np.array(
    [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 42, 45, 50, 65],
    dtype=np.float64,
)
PT_MAP_17_TO_9 = [0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8]
LUMI_FB = 16.809100
REPO_DIR = "/work/submit/david_w/WRemnants"


def _cms_data(ax):
    hep.cms.label(
        ax=ax, text="Work in Progress", data=True, lumi=16.8, com=13, fontsize=15
    )


def _cms_mc(ax):
    hep.cms.label(ax=ax, text="Work in Progress", data=False, com=13, fontsize=15)


def _save(fig, outdir, name, args):
    plot_tools.save_pdf_and_png(outdir, name, fig)
    output_tools.write_logfile(outdir, name, args=args, wd=REPO_DIR)
    plt.close(fig)


def load_mc_np_components():
    f_os = h5py.File(
        f"{PROMPT_DIR}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_promptSplit_OS.hdf5",
        "r",
    )
    f_ssp = h5py.File(
        f"{PROMPT_DIR}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_promptSplit_SSplus.hdf5",
        "r",
    )
    f_ssm = h5py.File(
        f"{PROMPT_DIR}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_promptSplit_SSminus.hdf5",
        "r",
    )
    groups = {
        "Top": ["Top"],
        "W": ["Wmunu", "Wtaunu"],
        "Z": [
            "Zmumu_2016PostVFP",
            "Zmumu10to50_2016PostVFP",
            "Zmumu2to10_2016PostVFP",
            "Zmumu0p2to2_2016PostVFP",
            "Ztautau_2016PostVFP",
            "Ztautau10to50_2016PostVFP",
        ],
    }

    def _sum(hf, ks):
        tot = None
        for k in ks:
            if k not in hf:
                continue
            d = ioutils.pickle_load_h5py(hf[k])
            if "failHLT_nonprompt" not in d["output"]:
                continue
            h = d["output"]["failHLT_nonprompt"].get()
            tot = h if tot is None else (tot + h)
        return np.maximum(tot.values() * LUMI_FB, 0.0), np.maximum(
            tot.variances() * (LUMI_FB**2), 0.0
        )

    out = {}
    for g, ks in groups.items():
        vo, wo = _sum(f_os, ks)
        vp, wp = _sum(f_ssp, ks)
        vm, wm = _sum(f_ssm, ks)
        out[g] = ((vo, wo), (vp + vm, wp + wm))
    f_os.close()
    f_ssp.close()
    f_ssm.close()

    qh = pickle.load(open(QCD_UNW_PKL, "rb"))
    qo = qh["bothID_noTrig_noIso_OS"].values().astype(float)
    qs = qh["bothID_noTrig_noIso_SS"].values().astype(float)
    sc = 3770.0 / qs.sum()
    out["QCD"] = ((qo * sc, qo * sc**2), (qs * sc, qs * sc**2))
    return out


def proj_1d(arr, var, mode):
    if mode == "uT":
        return arr.sum(axis=(0, 1, 3)), var.sum(axis=(0, 1, 3))
    if mode == "pT":
        v = np.array(
            [
                arr[:, [i for i, m in enumerate(PT_MAP_17_TO_9) if m == j]].sum()
                for j in range(9)
            ]
        )
        w = np.array(
            [
                var[:, [i for i, m in enumerate(PT_MAP_17_TO_9) if m == j]].sum()
                for j in range(9)
            ]
        )
        return v, w
    raise ValueError(mode)


def plot_R_1d(np_comps, mode, outdir, args):
    if mode == "uT":
        x = np.arange(10, dtype=float) + 0.5
        edges = np.arange(11, dtype=float)
        xlabel = r"Recoil quantile bin $q(u_{\mathrm{T}})$"
        xlim = (0.0, 10.0)
        ylim = (0.2, 7.2)
        fname = "nonprompt_R_OSSS_vs_uT"
    else:
        edges = PT_COARSE_EDGES
        x = 0.5 * (edges[:-1] + edges[1:])
        xlabel = r"Probe muon $p_{\mathrm{T}}$ [GeV]"
        xlim = (26.0, 65.0)
        ylim = (0.4, 5.4)
        fname = "nonprompt_R_OSSS_vs_pT"

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    _cms_mc(ax)

    specs = [
        (
            "Top",
            r"Nonprompt Top (semileptonic $t\bar{t}$)",
            styles.process_colors.get("Top", "#2CA02C"),
            "o",
        ),
        (
            "W",
            r"Nonprompt $W \to \mu\nu/\tau\nu$",
            styles.process_colors.get("Wmunu", "#E42536"),
            "s",
        ),
        (
            "QCD",
            r"QCD multijet (unweighted)",
            styles.process_colors.get("Fake", "#964A8B"),
            "^",
        ),
    ]
    for g, lbl, col, mk in specs:
        (vo, wo), (vs, ws) = np_comps[g]
        o, ow = proj_1d(vo, wo, mode)
        s, sw = proj_1d(vs, ws, mode)
        r = o / np.maximum(s, 1e-12)
        re = r * np.sqrt(ow / np.maximum(o**2, 1e-12) + sw / np.maximum(s**2, 1e-12))
        ax.errorbar(x, r, yerr=re, fmt=mk + "-", color=col, ms=5.5, lw=1.6, label=lbl)

    # Combined nominal + composition envelope (W x 0.5..1.5 and Top/QCD fixed-SS trade-off)
    def _comb_r(fT, fW, fQ):
        vo = (
            fT * np_comps["Top"][0][0]
            + fW * np_comps["W"][0][0]
            + np_comps["Z"][0][0]
            + fQ * np_comps["QCD"][0][0]
        )
        vs = (
            fT * np_comps["Top"][1][0]
            + fW * np_comps["W"][1][0]
            + np_comps["Z"][1][0]
            + fQ * np_comps["QCD"][1][0]
        )
        o, _ = proj_1d(vo, vo, mode)
        s, _ = proj_1d(vs, vs, mode)
        return o / np.maximum(s, 1e-12)

    r_nom = _comb_r(1.0, 1.0, 1.0)
    r_vars = np.array(
        [
            _comb_r(1.0, 0.5, 1.0),
            _comb_r(1.0, 1.5, 1.0),
            _comb_r(0.7, 1.0, 1.68),
            _comb_r(1.3, 1.0, 0.32),
        ]
    )
    r_lo = np.min(r_vars, axis=0)
    r_hi = np.max(r_vars, axis=0)

    ax.fill_between(
        x,
        r_lo,
        r_hi,
        color="#5790FC",
        alpha=0.22,
        label=r"Combined comp. envelope ($W\!\times\!0.5$ to $1.5$, Top/QCD)",
    )
    ax.plot(
        x,
        r_nom,
        "ko-",
        ms=6.0,
        lw=2.2,
        label=r"Combined nonprompt (Top + $W$ + $Z_{\mathrm{np}}$ + QCD)",
    )
    ax.axhline(
        1.626,
        color="gray",
        ls="--",
        lw=1.1,
        label=r"Constant $R_{\mathrm{OS/SS}} = 1.63$",
    )

    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(r"$R_{\mathrm{OS/SS}}$ (failHLT nonprompt)", fontsize=15)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.legend(loc="upper right", frameon=False, fontsize=10.2)
    _save(fig, outdir, fname, args)


def plot_ss_stack(
    edges,
    data_y,
    proc_dict,
    xlabel,
    ylabel,
    note,
    outdir,
    name,
    args,
    per_gev=False,
    logy=False,
    rlim=(0.8, 1.2),
):
    widths = np.diff(edges)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    scale = (1.0 / widths) if per_gev else np.ones_like(widths)

    order = ["PhotonInduced", "Diboson", "Top", "Z", "Nonprompt"]
    color_map = {
        "PhotonInduced": styles.process_colors.get("PhotonInduced", "#F8C41C"),
        "Diboson": styles.process_colors.get("Diboson", "#7A21DD"),
        "Top": styles.process_colors.get("Top", "#2CA02C"),
        "Z": styles.process_colors.get("Zmumu", "#5790FC"),
        "Nonprompt": styles.process_colors.get("Fake", "#964A8B"),
    }
    label_map = {
        "PhotonInduced": r"$\gamma$-induced (prompt)",
        "Diboson": "Diboson (prompt)",
        "Top": "Top (prompt)",
        "Z": r"$Z/\gamma^*$ (prompt)",
        "Nonprompt": "Nonprompt (analytic 2D)",
    }

    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(8.2, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.06},
    )
    _cms_data(ax)

    bottom = np.zeros_like(data_y, dtype=float)
    for pname in order:
        if pname not in proc_dict:
            continue
        vals = proc_dict[pname] * scale
        ax.stairs(
            bottom + vals,
            edges,
            baseline=bottom,
            fill=True,
            color=color_map[pname],
            label=label_map[pname],
            alpha=0.92,
        )
        ax.stairs(
            bottom + vals, edges, baseline=bottom, color="black", lw=0.45, alpha=0.55
        )
        bottom = bottom + vals

    y_plot = data_y * scale
    y_err = np.sqrt(np.maximum(data_y, 0.0)) * scale
    ax.errorbar(
        ctrs, y_plot, yerr=y_err, fmt="ko", ms=4.5, lw=1.3, label="Data", zorder=10
    )

    if logy:
        ax.set_yscale("log")
        ymin = max(np.min(y_plot[y_plot > 0]) * 0.25, 0.5)
        ax.set_ylim(ymin, np.max(y_plot) * 35.0)
    else:
        ax.set_ylim(0.0, np.max(y_plot + y_err) * 1.55)

    ax.set_ylabel(ylabel, fontsize=15)
    ax.legend(loc="upper right", frameon=False, fontsize=10.2, ncol=1)
    ax.text(0.03, 0.94, note, transform=ax.transAxes, fontsize=10.5, va="top")

    pred_tot = sum(proc_dict.values())
    ratio = data_y / np.maximum(pred_tot, 1e-12)
    rerr = np.sqrt(np.maximum(data_y, 0.0)) / np.maximum(pred_tot, 1e-12)
    rax.axhline(1.0, color="gray", ls="--", lw=1.0)
    rax.errorbar(ctrs, ratio, yerr=rerr, fmt="ko", ms=4.0, lw=1.2)
    rax.set_ylim(*rlim)
    rax.set_ylabel("Data / Pred.", fontsize=14)
    rax.set_xlabel(xlabel, fontsize=15)
    rax.set_xlim(edges[0], edges[-1])
    _save(fig, outdir, name, args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    np_comps = load_mc_np_components()
    plot_R_1d(np_comps, "uT", args.outdir, args)
    plot_R_1d(np_comps, "pT", args.outdir, args)

    b0 = pickle.load(open(f"{SCRATCH}/unified_nonprompt_batch0.pkl", "rb"))
    b1 = pickle.load(open(f"{SCRATCH}/unified_nonprompt_batch1.pkl", "rb"))
    prev_2d = pickle.load(open(f"{SCRATCH}/exppoly2d_data1_results.pkl", "rb"))
    all_u = {**b0, **b1}

    ref_key = "48eta, 1q | 2D (3,6) | MC R(pT,uT,q)"
    ref = all_u[ref_key]

    # 3. 2D R_OS/SS(pT, uT) heatmap (charge-averaged smooth MC surface)
    R_2d = 0.5 * (
        ref["r_info"]["R_nom"][:, :, 0] + ref["r_info"]["R_nom"][:, :, 1]
    )  # (17, 10)
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    _cms_mc(ax)
    im = ax.imshow(
        R_2d, origin="lower", aspect="auto", cmap="viridis", vmin=1.05, vmax=1.95
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(
        r"Smooth MC $R_{\mathrm{OS/SS}}(p_{\mathrm{T}}, u_{\mathrm{T}})$ (charge-avg.)",
        fontsize=13.5,
    )
    ax.set_xticks(np.arange(10))
    ax.set_xticklabels([f"{j}" for j in range(10)], fontsize=11)
    pt_lbls = [f"{int(PT_FINE_EDGES[i])}-{int(PT_FINE_EDGES[i+1])}" for i in range(17)]
    ax.set_yticks(np.arange(17))
    ax.set_yticklabels(pt_lbls, fontsize=9.5)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Recoil quantile bin $q(u_{\mathrm{T}})$", fontsize=14.5)
    ax.set_ylabel(r"Probe muon $p_{\mathrm{T}}$ bin [GeV]", fontsize=14.5)
    _save(fig, args.outdir, "nonprompt_R_OSSS_2d_heatmap", args)

    # 4-6. CMS Data SS failHLT stacks (99.6% pure Nonprompt!)
    def _proj(d_bp, ax_sum):
        return {k: v.sum(axis=ax_sum) for k, v in d_bp.items()}

    plot_ss_stack(
        np.arange(11, dtype=float),
        ref["ss_data"].sum(axis=(0, 1, 3)),
        _proj(ref["ss_by_proc"], (0, 1, 3)),
        r"Recoil quantile bin $q(u_{\mathrm{T}})$",
        "Events / bin",
        f"SS failHLT (99.6% nonprompt)\n++/-- merged, 48$\\eta$ + 2D (3,6)\nMC $R(p_T,u_T,q)$, 1D $u_T$ $\\chi^2$ = {ref['ss_chi2']['uT']:.1f}/10",
        args.outdir,
        "data_ss_failHLT_unified_uT",
        args,
        per_gev=False,
        logy=False,
        rlim=(0.88, 1.12),
    )
    plot_ss_stack(
        PT_COARSE_EDGES,
        ref["ss_data"].sum(axis=(0, 2, 3)),
        _proj(ref["ss_by_proc"], (0, 2, 3)),
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failHLT (99.6% nonprompt)\n++/-- merged, 48$\\eta$ + 2D (3,6)\n{ref['n_par']} params, 1D $p_T$ $\\chi^2$ = {ref['ss_chi2']['pt']:.1f}/9",
        args.outdir,
        "data_ss_failHLT_unified_pT",
        args,
        per_gev=True,
        logy=True,
        rlim=(0.88, 1.12),
    )
    eta48_edges = np.linspace(-2.4, 2.4, 49)
    eta48_c = 0.5 * (eta48_edges[:-1] + eta48_edges[1:])
    plot_ss_stack(
        eta48_edges,
        ref["ss_data"].sum(axis=(1, 2, 3)),
        _proj(ref["ss_by_proc"], (1, 2, 3)),
        r"Probe muon $\eta$",
        "Events / 0.1",
        f"SS failHLT (99.6% nonprompt)\n++/-- merged, 48$\\eta$ + 2D (3,6)\n1D $\\eta$ $\\chi^2$ = {ref['ss_chi2']['eta']:.1f}/48",
        args.outdir,
        "data_ss_failHLT_unified_eta48",
        args,
        per_gev=False,
        logy=False,
        rlim=(0.78, 1.22),
    )

    # 7. effInsituHLT cPt0_cUt0 pull shift vs eta across unified & previous MC-Top/W models
    idx_m = np.arange(48) * 24 + 0
    idx_p = np.arange(48) * 24 + 12

    def _c00(r):
        v = 0.5 * (r["hlt_vals"][idx_m] + r["hlt_vals"][idx_p])
        e = 0.5 * np.sqrt(r["hlt_errs"][idx_m] ** 2 + r["hlt_errs"][idx_p] ** 2)
        return v, e

    v_ref, e_ref = _c00(ref)
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    _cms_data(ax)
    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.fill_between(
        eta48_c,
        -1.0,
        1.0,
        color="#5790FC",
        alpha=0.14,
        label=r"Post-fit $\pm 1\sigma$ (Unified 48$\eta$ + MC $R$)",
    )
    curves = [
        (
            "Unified 48$\\eta$, 1q + const $R$",
            all_u["48eta, 1q | 2D (3,6) | const R"],
            "#2CA02C",
            "o",
            "-",
        ),
        (
            "Unified 48$\\eta$, 1q + MC $R$ (BB full)",
            all_u["48eta, 1q | 2D (3,6) | MC R | BB full"],
            "#5790FC",
            "s",
            "--",
        ),
        (
            "Unified 48$\\eta$, 2q (charge-split)",
            all_u["48eta, 2q | 2D (3,6) | MC R(pT,uT,q)"],
            "#FF7F0E",
            "^",
            "-.",
        ),
        (
            "Unified 24$\\eta$, 1q + MC $R$",
            all_u["24eta, 1q | 2D (3,6) | MC R(pT,uT,q)"],
            "#E42536",
            "d",
            ":",
        ),
        (
            "Prev. MC Top/W + 48$\\eta$ 2D (3,4)",
            prev_2d["48eta, 9pt | 2D (3,4)"],
            "#964A8B",
            "v",
            "-",
        ),
    ]
    for lbl, r, col, mk, ls in curves:
        v, _ = _c00(r)
        ax.plot(
            eta48_c,
            (v - v_ref) / e_ref,
            color=col,
            marker=mk,
            ms=4.2,
            lw=1.5,
            ls=ls,
            label=lbl,
        )

    ax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    ax.set_ylabel(
        r"$\Delta\theta_{\mathrm{HLT}}(c_{p_T 0}, c_{u_T 0}) \,/\, \sigma_{\mathrm{post\text{-}fit}}$",
        fontsize=14.5,
    )
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-0.65, 0.85)
    ax.legend(loc="upper right", frameon=False, fontsize=9.8, ncol=2)
    ax.text(
        0.03,
        0.05,
        r"Shift relative to Unified 48$\eta$, 1q + 2D (3,6) + MC $R(p_{\mathrm{T}}, u_{\mathrm{T}}, q)$",
        transform=ax.transAxes,
        fontsize=10.5,
        va="bottom",
    )
    _save(fig, args.outdir, "data_effInsituHLT_unified_shift_vs_eta", args)

    print(f"Generated 7 CMS figures in {args.outdir}")


if __name__ == "__main__":
    main()
