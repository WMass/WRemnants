#!/usr/bin/env python3
"""Generate CMS comparison plots for Old charge-integrated (1q) vs KeepTop (in-between)
SS failHLT 2D (pT, recoUT_quantile) fits.

Publishes PDF + PNG + .log provenance to:
  /home/submit/david_w/public_html/CMS/WMass/261212_insitu_failHLT_old1q_vs_keeptop/
"""

import argparse
import importlib.util
import os
import pickle

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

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
    "/home/submit/david_w/public_html/CMS/WMass/261212_insitu_failHLT_old1q_vs_keeptop"
)
PT_COARSE_EDGES = np.array([26, 28, 30, 32, 35, 38, 42, 45, 50, 65], dtype=np.float64)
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


def plot_nontop_R_uT(outdir, args):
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

    comp = {}
    for g, ks in groups.items():
        vo, wo = _sum(f_os, ks)
        vp, wp = _sum(f_ssp, ks)
        vm, wm = _sum(f_ssm, ks)
        comp[g] = ((vo, wo), (vp + vm, wp + wm))
    f_os.close()
    f_ssp.close()
    f_ssm.close()

    qh = pickle.load(open(QCD_UNW_PKL, "rb"))
    qo = qh["bothID_noTrig_noIso_OS"].values().astype(float)
    qs = qh["bothID_noTrig_noIso_SS"].values().astype(float)
    sc = 3769.5 / qs.sum()
    comp["QCD"] = ((qo * sc, qo * sc**2), (qs * sc, qs * sc**2))

    x = np.arange(10, dtype=float) + 0.5
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    _cms_mc(ax)

    for g, lbl, col, mk in [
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
        (
            "Z",
            r"Nonprompt $Z/\gamma^*$",
            styles.process_colors.get("Zmumu", "#5790FC"),
            "d",
        ),
    ]:
        (vo, wo), (vs, ws) = comp[g]
        o, ow = vo.sum((0, 1, 3)), wo.sum((0, 1, 3))
        s, sw = vs.sum((0, 1, 3)), ws.sum((0, 1, 3))
        r = o / np.maximum(s, 1e-12)
        re = r * np.sqrt(ow / np.maximum(o**2, 1e-12) + sw / np.maximum(s**2, 1e-12))
        ax.errorbar(x, r, yerr=re, fmt=mk + "-", color=col, ms=5.5, lw=1.6, label=lbl)

    w_ss = comp["W"][1][0].sum()
    q_ss = comp["QCD"][1][0].sum()

    def _comb(fW):
        fQ = (q_ss + (1.0 - fW) * w_ss) / q_ss
        vo = fW * comp["W"][0][0] + comp["Z"][0][0] + fQ * comp["QCD"][0][0]
        vs = fW * comp["W"][1][0] + comp["Z"][1][0] + fQ * comp["QCD"][1][0]
        return vo.sum((0, 1, 3)) / vs.sum((0, 1, 3))

    r_nom = _comb(1.0)
    r_lo = np.minimum(_comb(0.5), _comb(1.5))
    r_hi = np.maximum(_comb(0.5), _comb(1.5))
    ax.fill_between(
        x,
        r_lo,
        r_hi,
        color="#2CA02C",
        alpha=0.22,
        label=r"Combined $W\!\times\!0.5$ to $1.5$ envelope",
    )
    ax.plot(
        x,
        r_nom,
        "ko-",
        ms=6.0,
        lw=2.2,
        label=r"Combined non-Top ($W_{\mathrm{np}} + Z_{\mathrm{np}} + \mathrm{QCD}$)",
    )
    ax.axhline(
        2.430,
        color="gray",
        ls="--",
        lw=1.1,
        label=r"Constant $R_{\mathrm{OS/SS}} = 2.43$",
    )
    ax.set_xlabel(r"Recoil quantile bin $q(u_{\mathrm{T}})$", fontsize=15)
    ax.set_ylabel(r"$R_{\mathrm{OS/SS}}$ (failHLT non-Top nonprompt)", fontsize=15)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.5, 7.2)
    ax.legend(loc="upper right", frameon=False, fontsize=10.2)
    _save(fig, outdir, "nontop_R_OSSS_vs_uT", args)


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
    rlim=(0.85, 1.15),
):
    widths = np.diff(edges)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    scale = (1.0 / widths) if per_gev else np.ones_like(widths)

    # Combine Top_prompt + Top_nonprompt for clean stack visual
    p_comb = dict(proc_dict)
    if "Top_prompt" in p_comb and "Top_nonprompt" in p_comb:
        p_comb["Top"] = p_comb.pop("Top_prompt") + p_comb.pop("Top_nonprompt")

    order = ["PhotonInduced", "Diboson", "Z", "Top", "FakeNonTop"]
    color_map = {
        "PhotonInduced": styles.process_colors.get("PhotonInduced", "#F8C41C"),
        "Diboson": styles.process_colors.get("Diboson", "#7A21DD"),
        "Z": styles.process_colors.get("Zmumu", "#5790FC"),
        "Top": styles.process_colors.get("Top", "#2CA02C"),
        "FakeNonTop": styles.process_colors.get("Fake", "#964A8B"),
    }
    label_map = {
        "PhotonInduced": r"$\gamma$-induced (prompt)",
        "Diboson": "Diboson (prompt)",
        "Z": r"$Z/\gamma^*$ (prompt)",
        "Top": "Top (MC)",
        "FakeNonTop": r"Non-Top fakes (analytic 2D)",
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
        if pname not in p_comb:
            continue
        vals = p_comb[pname] * scale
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
    ax.legend(loc="upper right", frameon=False, fontsize=10.0, ncol=1)
    ax.text(0.03, 0.94, note, transform=ax.transAxes, fontsize=10.3, va="top")

    pred_tot = sum(p_comb.values())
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

    plot_nontop_R_uT(args.outdir, args)

    old1q = pickle.load(open(f"{SCRATCH}/failhlt_old1q_results.pkl", "rb"))
    ktop = pickle.load(open(f"{SCRATCH}/failhlt_keeptop_results.pkl", "rb"))
    unif = pickle.load(open(f"{SCRATCH}/unified_nonprompt_batch1.pkl", "rb"))

    ref_key = "KeepTop 1q | 48eta | 2D (3,4:5) | MC R"
    ref = ktop[ref_key]

    def _proj(d_bp, ax_sum):
        return {k: v.sum(axis=ax_sum) for k, v in d_bp.items()}

    # 2-4. SS stacks for KeepTop 1q | 48eta | 2D (3,4:5) | MC R
    plot_ss_stack(
        np.arange(11, dtype=float),
        ref["ss_data"].sum((0, 1, 3)),
        _proj(ref["ss_by_proc"], (0, 1, 3)),
        r"Recoil quantile bin $q(u_{\mathrm{T}})$",
        "Events / bin",
        f"SS failHLT (Keep Top MC, ++/-- merged)\n48$\\eta$ + 2D (3,4:5), MC $R(p_T,u_T,q)$\nSS 2D $p$ = {ref['ss_chi2']['p_utpt9']:.3f}, 1D $u_T$ $\\chi^2$ = {ref['ss_chi2']['uT']:.1f}/10",
        args.outdir,
        "data_ss_keeptop_uT",
        args,
        per_gev=False,
        logy=False,
        rlim=(0.86, 1.14),
    )
    plot_ss_stack(
        PT_COARSE_EDGES,
        ref["ss_data"].sum((0, 2, 3)),
        _proj(ref["ss_by_proc"], (0, 2, 3)),
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failHLT (Keep Top MC, ++/-- merged)\n48$\\eta$ + 2D (3,4:5) ({ref['n_par']} params)\n1D $p_T$ $\\chi^2$ = {ref['ss_chi2']['pt']:.1f}/9",
        args.outdir,
        "data_ss_keeptop_pT",
        args,
        per_gev=True,
        logy=True,
        rlim=(0.86, 1.14),
    )
    eta48_edges = np.linspace(-2.4, 2.4, 49)
    eta48_c = 0.5 * (eta48_edges[:-1] + eta48_edges[1:])
    plot_ss_stack(
        eta48_edges,
        ref["ss_data"].sum((1, 2, 3)),
        _proj(ref["ss_by_proc"], (1, 2, 3)),
        r"Probe muon $\eta$",
        "Events / 0.1",
        f"SS failHLT (Keep Top MC, ++/-- merged)\n48$\\eta$ + 2D (3,4:5)\n1D $\\eta$ $\\chi^2$ = {ref['ss_chi2']['eta']:.1f}/48",
        args.outdir,
        "data_ss_keeptop_eta48",
        args,
        per_gev=False,
        logy=False,
        rlim=(0.75, 1.25),
    )

    # 5. Post-fit lnAmpl(eta48) comparison: KeepTop 1q vs Old 1q
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    _cms_data(ax)
    old_ref = old1q["Old 1q | 48eta | 2D (3,4:5) | BB lite"]
    ax.errorbar(
        eta48_c - 0.015,
        ref["lna_vals"],
        yerr=ref["lna_errs"],
        fmt="ko",
        ms=4.2,
        lw=1.3,
        label=f"KeepTop 1q: 48$\\eta$ + 2D (3,4:5) (max $\\sigma$ = {ref['lna_errs'].max():.2f})",
    )
    ax.errorbar(
        eta48_c + 0.015,
        old_ref["lna_vals"],
        yerr=old_ref["lna_errs"],
        fmt="s",
        color="#E42536",
        ms=3.8,
        lw=1.2,
        alpha=0.85,
        label=f"Old 1q (MC Top+W): 48$\\eta$ + 2D (3,4:5) (max $\\sigma$ = {old_ref['lna_errs'].max():.2f})",
    )
    for bnd in [-1.6, -1.2, -0.9, -0.25, 0.25, 0.9, 1.2, 1.6]:
        ax.axvline(bnd, color="#5790FC", ls=":", lw=1.0, alpha=0.55)
    ax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    ax.set_ylabel(r"Post-fit $\ln A(\eta)$", fontsize=15)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(
        min(ref["lna_vals"].min(), old_ref["lna_vals"].min()) - 0.8,
        max(ref["lna_vals"].max(), old_ref["lna_vals"].max()) + 0.85,
    )
    ax.legend(loc="lower center", frameon=False, fontsize=10.8)
    _save(fig, args.outdir, "data_ss_keeptop_lnAmpl_eta48", args)

    # 6. effInsituHLT cPt0_cUt0 pull shift vs eta across KeepTop, Old 1q, and Unified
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
        label=r"Post-fit $\pm 1\sigma$ (KeepTop 1q + MC $R$)",
    )
    curves = [
        (
            "KeepTop 1q + MC $R$ (BB full)",
            ktop["KeepTop 1q | 48eta | 2D (3,4:5) | MC R|full"],
            "#5790FC",
            "s",
            "--",
        ),
        (
            "KeepTop 1q + const $R$",
            ktop["KeepTop 1q | 48eta | 2D (3,4:5) | const R"],
            "#2CA02C",
            "o",
            "-",
        ),
        (
            "KeepTop 1q 24$\\eta$ + MC $R$",
            ktop["KeepTop 1q | 24eta | 2D (3,4:5) | MC R"],
            "#FF7F0E",
            "^",
            "-.",
        ),
        (
            "Old 1q (MC Top+W) BB lite",
            old1q["Old 1q | 48eta | 2D (3,4:5) | BB lite"],
            "#E42536",
            "d",
            ":",
        ),
        (
            "Old 1q (MC Top+W) BB full",
            old1q["Old 1q | 48eta | 2D (3,4:5) | BB full"],
            "#8C564B",
            "P",
            "-.",
        ),
        (
            "Unified all-nonprompt + MC $R$",
            unif["48eta, 1q | 2D (3,6) | MC R(pT,uT,q)"],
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
            ms=4.0,
            lw=1.4,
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
    ax.legend(loc="upper right", frameon=False, fontsize=9.6, ncol=2)
    ax.text(
        0.03,
        0.05,
        r"Shift relative to KeepTop 1q: 48$\eta$ + 2D (3,4:5) + MC $R(p_{\mathrm{T}}, u_{\mathrm{T}}, q)$",
        transform=ax.transAxes,
        fontsize=10.5,
        va="bottom",
    )
    _save(fig, args.outdir, "data_effInsituHLT_old1q_vs_keeptop", args)

    print(f"Generated 6 CMS figures in {args.outdir}")


if __name__ == "__main__":
    main()
