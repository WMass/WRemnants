#!/usr/bin/env python3
"""Generate CMS diagnostic plots for failID and failIso analytic nonprompt background studies.

Publishes PDF + PNG + .log provenance to:
  /home/submit/david_w/public_html/CMS/WMass/261212_insitu_failIso_failID_keeptop/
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
PS_BASE = (
    "mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_promptSplit"
)
DEFAULT_OUTDIR = (
    "/home/submit/david_w/public_html/CMS/WMass/261212_insitu_failIso_failID_keeptop"
)
PT_COARSE_EDGES = np.array([26, 28, 30, 32, 35, 38, 42, 45, 50, 65], dtype=np.float64)
PT_FINE_EDGES = np.array(
    [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 42, 45, 50, 65],
    dtype=np.float64,
)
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


def load_mc_nonprompt(cat):
    f_os = h5py.File(f"{PROMPT_DIR}/{PS_BASE}_OS.hdf5", "r")
    f_ssp = h5py.File(f"{PROMPT_DIR}/{PS_BASE}_SSplus.hdf5", "r")
    f_ssm = h5py.File(f"{PROMPT_DIR}/{PS_BASE}_SSminus.hdf5", "r")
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
        "QCD": ["QCDmuEnrichPt15_2016PostVFP"],
    }

    def _sum(hf, ks):
        tot = None
        for k in ks:
            if k not in hf:
                continue
            d = ioutils.pickle_load_h5py(hf[k])
            if f"{cat}_nonprompt" not in d["output"]:
                continue
            h = d["output"][f"{cat}_nonprompt"].get()
            tot = h if tot is None else (tot + h)
        return (
            np.maximum(tot.values() * LUMI_FB, 0.0),
            np.maximum(tot.variances() * (LUMI_FB**2), 0.0),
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
    return out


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
    fake_label="Nonprompt fakes (analytic)",
    per_gev=False,
    logy=False,
    rlim=(0.7, 1.3),
):
    widths = np.diff(edges)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    scale = (1.0 / widths) if per_gev else np.ones_like(widths)

    p_comb = dict(proc_dict)
    if "Top_prompt" in p_comb and "Top_nonprompt" in p_comb:
        p_comb["Top"] = p_comb.pop("Top_prompt") + p_comb.pop("Top_nonprompt")
    elif "Top_prompt" in p_comb:
        p_comb["Top"] = p_comb.pop("Top_prompt")

    fake_key = next(
        (k for k in ("FakeNonPrompt", "FakeNonTop", "FakeQCD") if k in p_comb), None
    )
    order = ["PhotonInduced", "Diboson", "Z", "Top"]
    if fake_key:
        order.append(fake_key)

    color_map = {
        "PhotonInduced": styles.process_colors.get("PhotonInduced", "#F8C41C"),
        "Diboson": styles.process_colors.get("Diboson", "#7A21DD"),
        "Z": styles.process_colors.get("Zmumu", "#5790FC"),
        "Top": styles.process_colors.get("Top", "#2CA02C"),
        "FakeNonPrompt": styles.process_colors.get("Fake", "#964A8B"),
        "FakeNonTop": styles.process_colors.get("Fake", "#964A8B"),
        "FakeQCD": styles.process_colors.get("Fake", "#964A8B"),
    }
    label_map = {
        "PhotonInduced": r"$\gamma$-induced (prompt)",
        "Diboson": "Diboson (prompt)",
        "Z": r"$Z/\gamma^*$ (prompt)",
        "Top": "Top (MC)" if "Top_nonprompt" in proc_dict else "Top (prompt MC)",
        "FakeNonPrompt": fake_label,
        "FakeNonTop": fake_label,
        "FakeQCD": fake_label,
    }

    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(8.4, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.06},
    )
    _cms_data(ax)

    bottom = np.zeros_like(data_y, dtype=float)
    for pname in order:
        if pname not in p_comb:
            continue
        vals = p_comb[pname] * scale
        if np.all(vals <= 0):
            continue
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
        ymin = max(np.min(y_plot[y_plot > 0]) * 0.25, 0.05)
        ax.set_ylim(ymin, np.max(y_plot) * 40.0)
    else:
        ax.set_ylim(0.0, np.max(y_plot + y_err) * 1.55)

    ax.set_ylabel(ylabel, fontsize=15)
    ax.legend(loc="upper right", frameon=False, fontsize=10.0, ncol=1)
    ax.text(0.03, 0.94, note, transform=ax.transAxes, fontsize=10.2, va="top")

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


def plot_failid_R_pT(outdir, args, fid_res):
    comp = load_mc_nonprompt("failID")
    pt_groups = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 17)]
    x = np.array(
        [0.5 * (PT_FINE_EDGES[i0] + PT_FINE_EDGES[i1]) for i0, i1 in pt_groups]
    )
    xe = np.array(
        [0.5 * (PT_FINE_EDGES[i1] - PT_FINE_EDGES[i0]) for i0, i1 in pt_groups]
    )

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    _cms_mc(ax)

    for g, lbl, col, mk in [
        (
            "Top",
            r"Nonprompt Top ($t\bar{t}$ + single $t$)",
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
            "Z",
            r"Nonprompt $Z/\gamma^*$",
            styles.process_colors.get("Zmumu", "#5790FC"),
            "d",
        ),
        (
            "QCD",
            r"QCD multijet (MC)",
            styles.process_colors.get("Fake", "#964A8B"),
            "^",
        ),
    ]:
        (vo, wo), (vs, ws) = comp[g]
        o = np.array([vo[:, i0:i1].sum() for i0, i1 in pt_groups])
        ow = np.array([wo[:, i0:i1].sum() for i0, i1 in pt_groups])
        s = np.array([vs[:, i0:i1].sum() for i0, i1 in pt_groups])
        sw = np.array([ws[:, i0:i1].sum() for i0, i1 in pt_groups])
        r = o / np.maximum(s, 1e-12)
        re = r * np.sqrt(ow / np.maximum(o**2, 1e-12) + sw / np.maximum(s**2, 1e-12))
        ax.errorbar(
            x,
            r,
            xerr=xe,
            yerr=re,
            fmt=mk + "-",
            color=col,
            ms=5.2,
            lw=1.4,
            alpha=0.85,
            label=lbl,
        )

    # Combined Unified (Top_np + W_np + Z_np + QCD_scaled)
    qs = 1290.0 / comp["QCD"][1][0].sum()
    vo_u = (
        comp["Top"][0][0] + comp["W"][0][0] + comp["Z"][0][0] + qs * comp["QCD"][0][0]
    )
    wo_u = (
        comp["Top"][0][1]
        + comp["W"][0][1]
        + comp["Z"][0][1]
        + (qs**2) * comp["QCD"][0][1]
    )
    vs_u = (
        comp["Top"][1][0] + comp["W"][1][0] + comp["Z"][1][0] + qs * comp["QCD"][1][0]
    )
    ws_u = (
        comp["Top"][1][1]
        + comp["W"][1][1]
        + comp["Z"][1][1]
        + (qs**2) * comp["QCD"][1][1]
    )
    o = np.array([vo_u[:, i0:i1].sum() for i0, i1 in pt_groups])
    ow = np.array([wo_u[:, i0:i1].sum() for i0, i1 in pt_groups])
    s = np.array([vs_u[:, i0:i1].sum() for i0, i1 in pt_groups])
    sw = np.array([ws_u[:, i0:i1].sum() for i0, i1 in pt_groups])
    r = o / np.maximum(s, 1e-12)
    re = r * np.sqrt(ow / np.maximum(o**2, 1e-12) + sw / np.maximum(s**2, 1e-12))
    ax.errorbar(
        x,
        r,
        yerr=re,
        fmt="ko-",
        ms=6.0,
        lw=2.2,
        label=r"Unified all-nonprompt (Top+$W$+$Z$+QCD)",
    )

    r_info = fid_res["Unified 1q | 48eta | 1D pT ord=1 | MC R"]["r_info"]
    pt17_c = 0.5 * (PT_FINE_EDGES[:-1] + PT_FINE_EDGES[1:])
    ax.plot(
        pt17_c,
        0.5 * r_info["R_nom"].sum(axis=1),
        "k--",
        lw=1.6,
        label=r"Smooth MC $R(p_{\mathrm{T}})$ (charge-avg.)",
    )
    ax.axhline(
        r_info["R_const"],
        color="gray",
        ls=":",
        lw=1.3,
        label=f"Constant $R = {r_info['R_const']:.2f}$",
    )

    ax.set_xlabel(r"Probe muon $p_{\mathrm{T}}$ [GeV]", fontsize=15)
    ax.set_ylabel(r"$R_{\mathrm{OS/SS}}$ (failID nonprompt)", fontsize=15)
    ax.set_xlim(26.0, 65.0)
    ax.set_ylim(0.6, 4.35)
    ax.legend(loc="upper right", frameon=False, fontsize=9.8, ncol=1)
    _save(fig, outdir, "failID_R_OSSS_vs_pT", args)


def plot_failiso_R_uT(outdir, args, fiso_res):
    comp = load_mc_nonprompt("failIso")
    x = np.arange(7, dtype=float) + 0.5

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    _cms_mc(ax)

    # Top_np
    (vo, wo), (vs, ws) = comp["Top"]
    o, ow = vo.sum((0, 1)), wo.sum((0, 1))
    s, sw = vs.sum((0, 1)), ws.sum((0, 1))
    r = o / np.maximum(s, 1e-12)
    re = r * np.sqrt(ow / np.maximum(o**2, 1e-12) + sw / np.maximum(s**2, 1e-12))
    ax.errorbar(
        x,
        r,
        yerr=re,
        fmt="o-",
        color=styles.process_colors.get("Top", "#2CA02C"),
        ms=5.5,
        lw=1.6,
        label=r"Nonprompt Top (MC)",
    )

    # W_np + Z_np combined (higher stats than separate)
    o = comp["W"][0][0].sum((0, 1)) + comp["Z"][0][0].sum((0, 1))
    ow = comp["W"][0][1].sum((0, 1)) + comp["Z"][0][1].sum((0, 1))
    s = comp["W"][1][0].sum((0, 1)) + comp["Z"][1][0].sum((0, 1))
    sw = comp["W"][1][1].sum((0, 1)) + comp["Z"][1][1].sum((0, 1))
    r = o / np.maximum(s, 1e-12)
    re = r * np.sqrt(ow / np.maximum(o**2, 1e-12) + sw / np.maximum(s**2, 1e-12))
    ax.errorbar(
        x,
        r,
        yerr=re,
        fmt="s-",
        color=styles.process_colors.get("Wmunu", "#E42536"),
        ms=5.5,
        lw=1.6,
        label=r"Nonprompt $W + Z$ (MC)",
    )

    r_info = fiso_res["KeepTop 1q | 8eta | 2D (1,2:2) | MC R(uT)"]["r_info"]
    ax.plot(
        x,
        r_info["R_wz_smooth"],
        color=styles.process_colors.get("Wmunu", "#E42536"),
        ls="--",
        lw=1.3,
        alpha=0.8,
        label=r"Smooth $R_{W+Z}(u_{\mathrm{T}})$ fit",
    )
    ax.axhline(
        r_info["R_qcd_raw"],
        color=styles.process_colors.get("Fake", "#964A8B"),
        ls="-.",
        lw=1.4,
        label=f"QCD MC inclusive $R = {r_info['R_qcd_raw']:.2f} \\pm 0.56$",
    )

    r_nom = r_info["R_nom"]
    r_lo = np.minimum(r_info["R_Wdn"], r_info["R_Wup"])
    r_hi = np.maximum(r_info["R_Wdn"], r_info["R_Wup"])
    ax.fill_between(
        x,
        r_lo,
        r_hi,
        color="#5790FC",
        alpha=0.22,
        label=r"KeepTop non-Top $W\!\times\!0.5$ to $1.5$ band",
    )
    ax.plot(
        x,
        r_nom,
        "ko-",
        ms=6.0,
        lw=2.2,
        label=r"KeepTop non-Top smooth $R(u_{\mathrm{T}})$",
    )
    ax.axhline(
        r_info["R_const"],
        color="gray",
        ls=":",
        lw=1.3,
        label=f"Constant $R = {r_info['R_const']:.2f}$",
    )

    ax.set_xlabel(r"Recoil quantile bin $q(u_{\mathrm{T}})$", fontsize=15)
    ax.set_ylabel(r"$R_{\mathrm{OS/SS}}$ (failIso nonprompt)", fontsize=15)
    ax.set_xlim(0.0, 7.0)
    ax.set_ylim(0.5, 9.5)
    ax.legend(loc="upper right", frameon=False, fontsize=9.8, ncol=1)
    _save(fig, outdir, "failIso_R_OSSS_vs_uT", args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    fid = pickle.load(open(f"{SCRATCH}/failid_keeptop_results.pkl", "rb"))
    fiso = pickle.load(open(f"{SCRATCH}/failiso_keeptop_results.pkl", "rb"))
    p2_path = f"{SCRATCH}/failiso_part2_results.pkl"
    if os.path.exists(p2_path):
        fiso.update(pickle.load(open(p2_path, "rb")))

    # ==================== failID PLOTS ====================
    plot_failid_R_pT(args.outdir, args, fid)

    ref_id_key = "Unified 1q | 48eta | 1D pT ord=1 | MC R|full"
    ref_id = fid[ref_id_key]

    def _proj(d_bp, ax_sum):
        return {k: v.sum(axis=ax_sum) for k, v in d_bp.items()}

    plot_ss_stack(
        PT_FINE_EDGES,
        ref_id["ss_data"].sum((0, 2)),
        _proj(ref_id["ss_by_proc"], (0, 2)),
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failID (Unified all-nonprompt, 1q)\n48$\\eta$ + 1D $p_T$ ord=1 ({ref_id['n_par']} params)\n1D $p_T$ $\\chi^2$ = {ref_id['ss_chi2']['pt']:.1f}/{ref_id['ss_chi2']['nd_pt']} ($p$ = {ref_id['ss_chi2']['p_pt']:.3f})",
        args.outdir,
        "failID_SS_stack_pT",
        args,
        fake_label="All nonprompt (analytic 1D)",
        per_gev=True,
        logy=True,
        rlim=(0.75, 1.25),
    )
    eta48_edges = np.linspace(-2.4, 2.4, 49)
    eta48_c = 0.5 * (eta48_edges[:-1] + eta48_edges[1:])
    plot_ss_stack(
        eta48_edges,
        ref_id["ss_data"].sum((1, 2)),
        _proj(ref_id["ss_by_proc"], (1, 2)),
        r"Probe muon $\eta$",
        "Events / 0.1",
        f"SS failID (Unified all-nonprompt, 1q)\n48$\\eta$ + 1D $p_T$ ord=1\n2D (6$\\eta\\times 9p_T$) $p$ = {ref_id['ss_chi2']['p_2d']:.3f}",
        args.outdir,
        "failID_SS_stack_eta48",
        args,
        fake_label="All nonprompt (analytic 1D)",
        per_gev=False,
        logy=False,
        rlim=(0.70, 1.30),
    )

    # failID lnAmpl(eta)
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    _cms_data(ax)
    kt24 = fid["KeepTop 1q | 24eta | 1D pT ord=1 | Top +/-15%"]
    eta24_c = 0.5 * (kt24["ss_axes_edges"][0][:-1] + kt24["ss_axes_edges"][0][1:])
    ax.errorbar(
        eta48_c,
        ref_id["lna_vals"],
        yerr=ref_id["lna_errs"],
        fmt="ko",
        ms=4.2,
        lw=1.3,
        label=f"Unified 1q: 48$\\eta$ + 1D $p_T$ ord=1 (max $\\sigma$ = {ref_id['lna_errs'].max():.2f}, coll=0)",
    )
    ax.errorbar(
        eta24_c,
        kt24["lna_vals"],
        yerr=kt24["lna_errs"],
        fmt="s",
        color="#5790FC",
        ms=4.5,
        lw=1.3,
        alpha=0.88,
        label=f"KeepTop 1q (Top $\\pm 15\\%$): 24$\\eta$ + 1D ord=1 (max $\\sigma$ = {kt24['lna_errs'].max():.2f})",
    )
    for bnd in [-1.6, -1.2, -0.9, -0.25, 0.25, 0.9, 1.2, 1.6]:
        ax.axvline(bnd, color="gray", ls=":", lw=0.9, alpha=0.55)
    ax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    ax.set_ylabel(r"Post-fit $\ln A(\eta)$ (failID)", fontsize=15)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(
        min(ref_id["lna_vals"].min(), kt24["lna_vals"].min()) - 0.9,
        max(ref_id["lna_vals"].max(), kt24["lna_vals"].max()) + 0.7,
    )
    ax.legend(loc="lower center", frameon=False, fontsize=10.5)
    _save(fig, args.outdir, "failID_lnAmpl_eta", args)

    # failID effInsituID cPt0 shifts vs eta
    idx_m = np.arange(48) * 4 + 0
    idx_p = 192 + np.arange(48) * 4 + 0

    def _id_c0(r):
        v = 0.5 * (r["eff_vals"][idx_m] + r["eff_vals"][idx_p])
        e = 0.5 * np.sqrt(r["eff_errs"][idx_m] ** 2 + r["eff_errs"][idx_p] ** 2)
        return v, e

    v_ref, e_ref = _id_c0(ref_id)
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    _cms_data(ax)
    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.fill_between(
        eta48_c,
        -1.0,
        1.0,
        color="#5790FC",
        alpha=0.14,
        label=r"Post-fit $\pm 1\sigma$ (Unified 1q + MC $R$ + BB full)",
    )
    id_curves = [
        (
            "Unified 1q + MC $R$ (BB lite)",
            fid["Unified 1q | 48eta | 1D pT ord=1 | MC R"],
            "#5790FC",
            "s",
            "--",
        ),
        (
            "Unified 1q + const $R$",
            fid["Unified 1q | 48eta | 1D pT ord=1 | const R"],
            "#2CA02C",
            "o",
            "-",
        ),
        (
            "KeepTop 1q 48$\\eta$ (Top $\\pm 15\\%$)",
            fid["KeepTop 1q | 48eta | 1D pT ord=1 | Top +/-15%"],
            "#FF7F0E",
            "^",
            "-.",
        ),
        (
            "MC-only (no analytic fake)",
            fid["no_qcd | MC-only (Top+W +/-50%)"],
            "#E42536",
            "d",
            ":",
        ),
        (
            "Old 1q 24$\\eta$ (8 collapsed bins)",
            fid["Old 1q | 24eta | 1D pT ord=1 | BB lite"],
            "#964A8B",
            "v",
            "-.",
        ),
    ]
    for lbl, r, col, mk, ls in id_curves:
        v, _ = _id_c0(r)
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
        r"$\Delta\theta_{\mathrm{ID}}(c_{p_T 0}) \,/\, \sigma_{\mathrm{post\text{-}fit}}$",
        fontsize=14.5,
    )
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-1.15, 1.55)
    ax.legend(loc="upper right", frameon=False, fontsize=9.6, ncol=2)
    ax.text(
        0.03,
        0.05,
        r"Shift relative to Unified 1q: 48$\eta$ + 1D $p_{\mathrm{T}}$ ord=1 + MC $R$ (BB full)",
        transform=ax.transAxes,
        fontsize=10.3,
        va="bottom",
    )
    _save(fig, args.outdir, "failID_effInsituID_shifts_vs_eta", args)

    # ==================== failIso PLOTS ====================
    plot_failiso_R_uT(args.outdir, args, fiso)

    ref_iso_key = "KeepTop 1q | 8eta | 2D (1,2:2) | const R|full"
    if ref_iso_key not in fiso:
        ref_iso_key = "KeepTop 1q | 8eta | 2D (1,2:2) | const R"
    ref_iso = fiso[ref_iso_key]

    plot_ss_stack(
        PT_COARSE_EDGES,
        ref_iso["ss_data"].sum((0, 2)),
        _proj(ref_iso["ss_by_proc"], (0, 2)),
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failIso (KeepTop 1q, 225 events)\n8$\\eta$ + 2D (1,2:2) ({ref_iso['n_par']} params)\n2D dev = {ref_iso['ss_chi2']['dev_2d']:.1f}/{ref_iso['ss_chi2']['nd_2d']} ($p$ = {ref_iso['ss_chi2']['p_2d']:.3f})",
        args.outdir,
        "failIso_SS_stack_pT",
        args,
        fake_label="Non-Top fakes (analytic 2D)",
        per_gev=True,
        logy=True,
        rlim=(0.3, 1.7),
    )
    plot_ss_stack(
        np.arange(8, dtype=float),
        ref_iso["ss_data"].sum((0, 1)),
        _proj(ref_iso["ss_by_proc"], (0, 1)),
        r"Recoil quantile bin $q(u_{\mathrm{T}})$",
        "Events / bin",
        f"SS failIso (KeepTop 1q, 225 events)\n8$\\eta$ + 2D (1,2:2)\n1D $u_T$ $\\chi^2$ = {ref_iso['ss_chi2']['uT']:.1f}/7",
        args.outdir,
        "failIso_SS_stack_uT",
        args,
        fake_label="Non-Top fakes (analytic 2D)",
        per_gev=False,
        logy=False,
        rlim=(0.3, 1.7),
    )
    plot_ss_stack(
        ref_iso["ss_axes_edges"][0],
        ref_iso["ss_data"].sum((1, 2)),
        _proj(ref_iso["ss_by_proc"], (1, 2)),
        r"Probe muon $\eta$",
        "Events / 0.6",
        f"SS failIso (KeepTop 1q, 225 events)\n8$\\eta$ + 2D (1,2:2)\n1D $\\eta$ $\\chi^2$ = {ref_iso['ss_chi2']['eta']:.1f}/8",
        args.outdir,
        "failIso_SS_stack_eta8",
        args,
        fake_label="Non-Top fakes (analytic 2D)",
        per_gev=False,
        logy=False,
        rlim=(0.3, 1.7),
    )

    # failIso effInsituIso cPt0_cUt0 shifts vs eta (every 12th param: 48 eta x 4 kPt x 3 mUt)
    idx_iso00 = np.arange(48) * 12 + 0
    v_ref_i = ref_iso["eff_vals"][idx_iso00]
    e_ref_i = ref_iso["eff_errs"][idx_iso00]
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    _cms_data(ax)
    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.fill_between(
        eta48_c,
        -0.5,
        0.5,
        color="#5790FC",
        alpha=0.14,
        label=r"$\pm 0.5\sigma$ band (KeepTop 8$\eta$ BB full)",
    )
    iso_curves = [
        (
            "KeepTop 8$\\eta$ const $R$ (BB lite)",
            "KeepTop 1q | 8eta | 2D (1,2:2) | const R",
            "#5790FC",
            "s",
            "--",
        ),
        (
            "KeepTop 8$\\eta$ MC $R(u_T)$",
            "KeepTop 1q | 8eta | 2D (1,2:2) | MC R(uT)",
            "#2CA02C",
            "o",
            "-",
        ),
        (
            "KeepTop 8$\\eta$ const $R$ ($\\pm 50\\%$)",
            "KeepTop 1q | 8eta | 2D (1,2:2) | const R 50%",
            "#FF7F0E",
            "^",
            "-.",
        ),
        (
            "KeepTop 1$\\eta$ const $R$",
            "KeepTop 1q | 1eta | 2D (1,2:2) | const R",
            "#8C564B",
            "P",
            ":",
        ),
        (
            "Unified 8$\\eta$ 2D (1,2:2)",
            "Unified 1q | 8eta | 2D (1,2:2) | const R",
            "#964A8B",
            "v",
            "-.",
        ),
        (
            "MC-only (no analytic fake)",
            "no_qcd | MC-only (Top+W +/-50%)",
            "#E42536",
            "d",
            ":",
        ),
    ]
    for lbl, key, col, mk, ls in iso_curves:
        if key not in fiso:
            continue
        v = fiso[key]["eff_vals"][idx_iso00]
        ax.plot(
            eta48_c,
            (v - v_ref_i) / e_ref_i,
            color=col,
            marker=mk,
            ms=4.0,
            lw=1.4,
            ls=ls,
            label=lbl,
        )
    ax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    ax.set_ylabel(
        r"$\Delta\theta_{\mathrm{Iso}}(c_{p_T 0}, c_{u_T 0}) \,/\, \sigma_{\mathrm{post\text{-}fit}}$",
        fontsize=14.5,
    )
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-0.65, 0.75)
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, ncol=2)
    ax.text(
        0.03,
        0.05,
        r"Shift relative to KeepTop 1q: 8$\eta$ + 2D (1,2:2) + const $R$ (BB full)",
        transform=ax.transAxes,
        fontsize=10.3,
        va="bottom",
    )
    _save(fig, args.outdir, "failIso_effInsituIso_shifts_vs_eta", args)

    print(f"Generated 10 CMS figures in {args.outdir}")


if __name__ == "__main__":
    main()
