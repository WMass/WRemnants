#!/usr/bin/env python3
"""CMS-style diagnostic plots for the simultaneous OS + SS failHLT
AxisExpPolyModel study (QCD MC closure + real CMS Data prototype fits).

Saves PDF + PNG + .log provenance files to ~/public_html/CMS/WMass/261211_insitu_failHLT_exppoly/.
"""

import argparse
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

sys.path.insert(0, "/work/submit/david_w/WRemnants")
from wremnants.utilities.styles import styles
from wums import output_tools, plot_tools

hep.style.use(hep.style.ROOT)

QCD_PKL = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/qcd_mc_closure_results.pkl"
)
DATA_PKL = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/data_failhlt_prototype_results.pkl"
)
DEFAULT_OUTDIR = (
    "/home/submit/david_w/public_html/CMS/WMass/261211_insitu_failHLT_exppoly"
)
WREM_DIR = "/work/submit/david_w/WRemnants"

PT_FINE_EDGES = np.array(
    [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 42, 45, 50, 65],
    dtype=np.float64,
)
PT_COARSE_EDGES = np.array([26, 28, 30, 32, 35, 38, 42, 45, 50, 65], dtype=np.float64)


def _save(fig, outdir, name, args):
    plot_tools.save_pdf_and_png(outdir, name, fig=fig)
    output_tools.write_logfile(outdir, name, args=args, wd=WREM_DIR)
    plt.close(fig)


def _cms_header(ax, lumi=16.8, extra="Work in Progress"):
    hep.cms.label(ax=ax, lumi=lumi, com=13, data=True, text=extra, fontsize=15)


def _cms_mc_header(ax, extra="Work in Progress"):
    hep.cms.label(ax=ax, com=13, data=False, text=extra, fontsize=15)


def plot_qcd_mc_1d(
    edges,
    y_mc,
    err_mc,
    models,
    xlabel,
    ylabel,
    title_note,
    outdir,
    name,
    args,
    per_gev=True,
    rlim=(0.4, 1.6),
    logy=False,
):
    """QCD MC points with exact MC error bars vs one or more fitted model curves + ratio."""
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    scale = (1.0 / widths) if per_gev else np.ones_like(widths)

    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(8.0, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.06},
    )
    _cms_mc_header(ax)

    ax.errorbar(
        centers,
        y_mc * scale,
        yerr=err_mc * scale,
        fmt="ko",
        ms=4.5,
        lw=1.4,
        label="QCD MC (failHLT)",
        zorder=10,
    )
    rax.axhline(1.0, color="gray", ls="--", lw=1.0)
    # MC stat error band around 1 in ratio
    rel_err = np.divide(err_mc, y_mc, out=np.zeros_like(y_mc), where=y_mc > 0)
    rax.errorbar(
        centers,
        np.ones_like(centers),
        yerr=rel_err,
        fmt="none",
        ecolor="black",
        elinewidth=1.2,
        alpha=0.35,
        zorder=2,
    )

    for mlabel, mvals, color, ls in models:
        ax.stairs(mvals * scale, edges, color=color, lw=2.2, ls=ls, label=mlabel)
        ratio = np.divide(y_mc, mvals, out=np.full_like(y_mc, np.nan), where=mvals > 0)
        rerr = np.divide(err_mc, mvals, out=np.zeros_like(y_mc), where=mvals > 0)
        rax.errorbar(
            centers,
            ratio,
            yerr=rerr,
            fmt="o",
            ms=3.5,
            color=color,
            lw=1.3,
            alpha=0.85,
        )

    if logy:
        ax.set_yscale("log")
        ymax = np.max((y_mc + err_mc) * scale)
        ymin = max(np.min(y_mc[y_mc > 0] * scale) * 0.4, ymax * 1e-3)
        ax.set_ylim(ymin, ymax * 12.0)
    else:
        ymax = np.max((y_mc + err_mc) * scale)
        ax.set_ylim(0.0, ymax * 1.60)

    ax.set_ylabel(ylabel, fontsize=15)
    ax.legend(loc="upper right", frameon=False, fontsize=11.0)
    if title_note:
        ax.text(0.03, 0.95, title_note, transform=ax.transAxes, fontsize=10.5, va="top")

    rax.set_ylim(*rlim)
    rax.set_ylabel("MC / Fit", fontsize=14)
    rax.set_xlabel(xlabel, fontsize=15)
    rax.set_xlim(edges[0], edges[-1])
    _save(fig, outdir, name, args)


def plot_data_stack(
    edges,
    y_data,
    by_proc,
    xlabel,
    ylabel,
    title_note,
    outdir,
    name,
    args,
    per_gev=False,
    logy=False,
    rlim=(0.65, 1.35),
    overlay_total=None,
    is_categorical=False,
    cat_labels=None,
):
    """CMS Data vs stacked post-fit MC + FakeQCD with ratio panel."""
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    scale = (1.0 / widths) if per_gev else np.ones_like(widths)

    # Bottom-to-top stack order (largest background near top for clarity)
    proc_order = [
        ("PhotonInduced", "PhotonInduced"),
        ("Diboson", "Diboson"),
        ("Z", "Z"),
        ("W", "W"),
        ("Top", "Top"),
        ("FakeQCD", "Fake"),
    ]
    # For OS failHLT where Z dominates, put FakeQCD and minor bkgs on bottom and Z on top
    if by_proc.get("Z", np.zeros(1)).sum() > 0.5 * y_data.sum():
        proc_order = [
            ("PhotonInduced", "PhotonInduced"),
            ("Diboson", "Diboson"),
            ("W", "W"),
            ("Top", "Top"),
            ("FakeQCD", "Fake"),
            ("Z", "Z"),
        ]

    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(8.2, 7.4),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.06},
    )
    _cms_header(ax)

    bottom = np.zeros_like(y_data, dtype=np.float64)
    for pkey, skey in proc_order:
        if pkey not in by_proc:
            continue
        vals = by_proc[pkey]
        if vals.sum() <= 0:
            continue
        col = styles.process_colors.get(skey, "#964A8B")
        lbl = (
            "Fake QCD (analytic)"
            if pkey == "FakeQCD"
            else styles.process_labels.get(skey, pkey)
        )
        ax.stairs(
            (bottom + vals) * scale,
            edges,
            baseline=bottom * scale,
            fill=True,
            color=col,
            edgecolor="black",
            lw=0.4,
            alpha=0.88,
            label=lbl,
        )
        bottom = bottom + vals

    tot = bottom
    ax.errorbar(
        centers,
        y_data * scale,
        yerr=np.sqrt(np.maximum(y_data, 0.0)) * scale,
        fmt="ko",
        ms=4.5,
        lw=1.4,
        label="Data",
        zorder=10,
    )

    if overlay_total is not None:
        olbl, ovals, ocol, ols = overlay_total
        ax.stairs(
            ovals * scale, edges, color=ocol, lw=2.3, ls=ols, label=olbl, zorder=9
        )

    rax.axhline(1.0, color="gray", ls="--", lw=1.0)
    ratio = np.divide(y_data, tot, out=np.full_like(y_data, np.nan), where=tot > 0)
    rerr = np.divide(
        np.sqrt(np.maximum(y_data, 0.0)), tot, out=np.zeros_like(y_data), where=tot > 0
    )
    rax.errorbar(centers, ratio, yerr=rerr, fmt="ko", ms=4.2, lw=1.3, zorder=5)

    if overlay_total is not None:
        olbl, ovals, ocol, ols = overlay_total
        oratio = np.divide(
            y_data, ovals, out=np.full_like(y_data, np.nan), where=ovals > 0
        )
        rax.stairs(oratio, edges, color=ocol, lw=2.0, ls=ols, zorder=4)

    if logy:
        ax.set_yscale("log")
        ymax = np.max((y_data + np.sqrt(np.maximum(y_data, 0))) * scale)
        pos = tot[tot > 0] * scale[tot > 0]
        ymin = max(np.min(pos) * 0.25, ymax * 1e-4)
        ax.set_ylim(ymin, ymax * 25.0)
    else:
        ymax = max(
            np.max((y_data + np.sqrt(np.maximum(y_data, 0))) * scale),
            np.max(tot * scale),
        )
        ax.set_ylim(0.0, ymax * 1.62)

    ax.set_ylabel(ylabel, fontsize=15)
    ax.legend(
        loc="upper right",
        frameon=False,
        fontsize=10.0,
        ncol=2,
        columnspacing=0.8,
        handlelength=1.4,
    )
    if title_note:
        ax.text(0.03, 0.95, title_note, transform=ax.transAxes, fontsize=10.0, va="top")

    rax.set_ylim(*rlim)
    rax.set_ylabel("Data / Pred.", fontsize=14)
    rax.set_xlabel(xlabel, fontsize=15)
    rax.set_xlim(edges[0], edges[-1])
    if is_categorical and cat_labels is not None:
        rax.set_xticks(centers)
        rax.set_xticklabels(cat_labels, fontsize=13)

    _save(fig, outdir, name, args)


def main():
    parser = argparse.ArgumentParser(
        description="Plot failHLT AxisExpPolyModel QCD MC & Data results"
    )
    parser.add_argument("-o", "--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    with open(QCD_PKL, "rb") as f:
        qcd = pickle.load(f)
    with open(DATA_PKL, "rb") as f:
        data = pickle.load(f)

    # ------------------------------------------------------------------
    # PART 1: QCD MC Simultaneous OS + SS Closure Plots
    # ------------------------------------------------------------------
    r_o1 = qcd["rabbit"]["6eta,10uT | o1 global"]
    r_o2_6 = qcd["rabbit"]["6eta,10uT | o2 per-uT,per-uT"]
    r_o2_8 = qcd["rabbit"]["8eta,10uT | o2 per-uT,per-uT"]

    # 1. OS 17-pt QCD MC
    y_os_pt = r_o2_8["v_os"].sum(axis=(0, 2, 3))
    e_os_pt = np.sqrt(r_o2_8["w_os"].sum(axis=(0, 2, 3)))
    m_os_pt_o1 = r_o1["mu_os"].sum(axis=(0, 2, 3))
    m_os_pt_o2 = r_o2_8["mu_os"].sum(axis=(0, 2, 3))
    plot_qcd_mc_1d(
        PT_FINE_EDGES,
        y_os_pt,
        e_os_pt,
        [
            (
                f"Order-1 global ($\\chi^2$/ndf = {r_o1['gof']['os_pt17']['chi2']:.1f}/{r_o1['gof']['os_pt17']['ndof']}, p = {r_o1['gof']['os_pt17']['p_chi2']:.2f})",
                m_os_pt_o1,
                "#E42536",
                "--",
            ),
            (
                f"Order-2 per-$u_T$ ($\\chi^2$/ndf = {r_o2_8['gof']['os_pt17']['chi2']:.1f}/{r_o2_8['gof']['os_pt17']['ndof']}, p = {r_o2_8['gof']['os_pt17']['p_chi2']:.2f})",
                m_os_pt_o2,
                "#5790FC",
                "-",
            ),
        ],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        "OS failHLT (simultaneous OS+SS fit)",
        args.outdir,
        "qcd_mc_failHLT_os_pt",
        args,
        per_gev=True,
        logy=True,
    )

    # 2. SS 9-pt QCD MC
    y_ss_pt = r_o2_8["v_ss"].sum(axis=(0, 2, 3))
    e_ss_pt = np.sqrt(r_o2_8["w_ss"].sum(axis=(0, 2, 3)))
    m_ss_pt_o1 = r_o1["mu_ss"].sum(axis=(0, 2, 3))
    m_ss_pt_o2 = r_o2_8["mu_ss"].sum(axis=(0, 2, 3))
    plot_qcd_mc_1d(
        PT_COARSE_EDGES,
        y_ss_pt,
        e_ss_pt,
        [
            (
                f"Order-1 global ($\\chi^2$/ndf = {r_o1['gof']['ss_pt9']['chi2']:.1f}/{r_o1['gof']['ss_pt9']['ndof']}, p = {r_o1['gof']['ss_pt9']['p_chi2']:.2f})",
                m_ss_pt_o1,
                "#E42536",
                "--",
            ),
            (
                f"Order-2 per-$u_T$ ($\\chi^2$/ndf = {r_o2_8['gof']['ss_pt9']['chi2']:.1f}/{r_o2_8['gof']['ss_pt9']['ndof']}, p = {r_o2_8['gof']['ss_pt9']['p_chi2']:.2f})",
                m_ss_pt_o2,
                "#5790FC",
                "-",
            ),
        ],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        "SS failHLT (simultaneous OS+SS fit)",
        args.outdir,
        "qcd_mc_failHLT_ss_pt",
        args,
        per_gev=True,
        logy=True,
    )

    # 3. OS qUT = 9 slice (arch-shaped curvature!)
    y_q9 = r_o2_8["v_os"][:, :, 9, :].sum(axis=(0, 2))
    e_q9 = np.sqrt(r_o2_8["w_os"][:, :, 9, :].sum(axis=(0, 2)))
    m_q9_o1 = r_o1["mu_os"][:, :, 9, :].sum(axis=(0, 2))
    m_q9_o2 = r_o2_8["mu_os"][:, :, 9, :].sum(axis=(0, 2))
    plot_qcd_mc_1d(
        PT_FINE_EDGES,
        y_q9,
        e_q9,
        [
            ("Order-1 global (misses arch)", m_q9_o1, "#E42536", "--"),
            ("Order-2 per-$u_T$ (captures curvature)", m_q9_o2, "#5790FC", "-"),
        ],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        "OS failHLT, $q(u_{\\mathrm{T}}) = 9$\n(highest recoil, 32% of QCD)",
        args.outdir,
        "qcd_mc_failHLT_os_pt_qUT9",
        args,
        per_gev=True,
        rlim=(0.2, 2.0),
        logy=False,
    )

    # 4. OS qUT = 3..6 slice (concave-up curvature!)
    y_q36 = r_o2_8["v_os"][:, :, 3:7, :].sum(axis=(0, 2, 3))
    e_q36 = np.sqrt(r_o2_8["w_os"][:, :, 3:7, :].sum(axis=(0, 2, 3)))
    m_q36_o1 = r_o1["mu_os"][:, :, 3:7, :].sum(axis=(0, 2, 3))
    m_q36_o2 = r_o2_8["mu_os"][:, :, 3:7, :].sum(axis=(0, 2, 3))
    plot_qcd_mc_1d(
        PT_FINE_EDGES,
        y_q36,
        e_q36,
        [
            ("Order-1 global", m_q36_o1, "#E42536", "--"),
            ("Order-2 per-$u_T$", m_q36_o2, "#5790FC", "-"),
        ],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        "OS failHLT, $q(u_{\\mathrm{T}}) \\in [3, 6]$\n(central recoil)",
        args.outdir,
        "qcd_mc_failHLT_os_pt_qUT3to6",
        args,
        per_gev=True,
        rlim=(0.2, 2.0),
        logy=True,
    )

    # 5. poly2(pT) vs recoUT_quantile (6 coarse uT bins): QCD MC vs real CMS Data post-fit!
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    _cms_header(ax)
    ut_idx = np.arange(6)
    ut_labels = ["0–1", "2–3", "4–5", "6–7", "8", "9"]
    r_o2_8_6u = qcd["rabbit"]["8eta,6uT  | o2 per-uT,per-uT"]
    d_o2_8 = data["o2_perUT  | 8eta,10uT,2q"]
    d_o2_8_6u_ref = data["o2_perUT  | 8eta,6uT,2q (SS6->OS10)"]
    mc_p2 = np.array(
        [
            r_o2_8_6u["x_val"][
                r_o2_8_6u["param_names"].index(f"poly2_FakeQCD_recoUT_quantile{i}")
            ]
            for i in range(6)
        ]
    )
    mc_p2_e = np.array(
        [
            r_o2_8_6u["x_err"][
                r_o2_8_6u["param_names"].index(f"poly2_FakeQCD_recoUT_quantile{i}")
            ]
            for i in range(6)
        ]
    )
    da_p2 = np.array(
        [
            d_o2_8_6u_ref["params"][f"poly2_FakeQCD_recoUT_quantile{i}"][0]
            for i in range(6)
        ]
    )
    da_p2_e = np.array(
        [
            d_o2_8_6u_ref["params"][f"poly2_FakeQCD_recoUT_quantile{i}"][1]
            for i in range(6)
        ]
    )

    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.errorbar(
        ut_idx - 0.08,
        mc_p2,
        yerr=mc_p2_e,
        fmt="s",
        ms=6.5,
        color="#5790FC",
        lw=1.8,
        label="QCD MC (8$\\eta$, 6$u_T$ OS+SS fit)",
    )
    ax.errorbar(
        ut_idx + 0.08,
        da_p2,
        yerr=da_p2_e,
        fmt="ko",
        ms=6.5,
        lw=1.8,
        label="CMS Data (8$\\eta$, 6$u_T\\to$10$u_T$ OS+SS fit)",
    )
    ax.set_xlabel(r"Recoil quantile bin $q(u_{\mathrm{T}})$", fontsize=15)
    ax.set_ylabel(r"Quadratic $p_{\mathrm{T}}$ coefficient $c_2$", fontsize=15)
    ax.set_xticks(ut_idx)
    ax.set_xticklabels(ut_labels, fontsize=13)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-1.15, 0.90)
    ax.legend(loc="lower left", frameon=False, fontsize=12)
    ax.text(
        0.04,
        0.94,
        r"failHLT: $c_2 \gtrsim 0$ at central $u_{\mathrm{T}}$, $c_2 < 0$ at high $u_{\mathrm{T}}$ (cancels if $u_{\mathrm{T}}$-integrated)",
        transform=ax.transAxes,
        fontsize=11.0,
        va="top",
    )
    _save(fig, args.outdir, "qcd_mc_vs_data_poly2_vs_uT", args)

    # 6. OS 48-eta QCD MC vs 6-eta and 8-eta piecewise models
    eta48_edges = np.linspace(-2.4, 2.4, 49)
    y_os_eta = r_o2_8["v_os"].sum(axis=(1, 2, 3))
    e_os_eta = np.sqrt(r_o2_8["w_os"].sum(axis=(1, 2, 3)))
    m_eta_6 = r_o2_6["mu_os"].sum(axis=(1, 2, 3))
    m_eta_8 = r_o2_8["mu_os"].sum(axis=(1, 2, 3))
    plot_qcd_mc_1d(
        eta48_edges,
        y_os_eta,
        e_os_eta,
        [
            (
                f"6 $\\eta$ ($\\chi^2$/ndf = {r_o2_6['gof']['os_eta48']['chi2']:.1f}/{r_o2_6['gof']['os_eta48']['ndof']}, p = {r_o2_6['gof']['os_eta48']['p_chi2']:.4f})",
                m_eta_6,
                "#E42536",
                "--",
            ),
            (
                f"8 $\\eta$ ($\\chi^2$/ndf = {r_o2_8['gof']['os_eta48']['chi2']:.1f}/{r_o2_8['gof']['os_eta48']['ndof']}, p = {r_o2_8['gof']['os_eta48']['p_chi2']:.3f})",
                m_eta_8,
                "#5790FC",
                "-",
            ),
        ],
        r"Probe muon $\eta$",
        "Events / 0.1",
        "OS failHLT\nfine-$\\eta$ closure (48 bins)",
        args.outdir,
        "qcd_mc_failHLT_os_eta48",
        args,
        per_gev=False,
        rlim=(0.2, 2.0),
        logy=False,
    )

    # ------------------------------------------------------------------
    # PART 2: Real CMS Data Simultaneous OS + SS failHLT Prototype Plots
    # ------------------------------------------------------------------
    d_noqcd = data["no_qcd (MC-only, Top/W ±50%)"]
    d_o1_eta = data["o1_perEta | 6eta,10uT,2q"]
    d_o2_6 = data["o2_perUT  | 6eta,10uT,2q"]
    d_o2_8_6u = data["o2_perUT  | 8eta,6uT,2q (SS6->OS10)"]

    def _proj_dict(d_by_proc, sum_axes):
        return {k: v.sum(axis=sum_axes) for k, v in d_by_proc.items()}

    # 7. SS failHLT pT: no_qcd baseline
    plot_data_stack(
        PT_COARSE_EDGES,
        d_noqcd["ss_data"].sum(axis=(0, 2, 3)),
        _proj_dict(d_noqcd["ss_by_proc"], (0, 2, 3)),
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failHLT, MC-only\ndev/ndf = {d_noqcd['dev_ss']:.0f}/{d_noqcd['ss_ndof']}\n1D $p_T$ $\\chi^2$ = {d_noqcd['ss_chi2']['pt']:.1f}",
        args.outdir,
        "data_ss_failHLT_pt_noqcd",
        args,
        per_gev=True,
        logy=True,
        rlim=(0.5, 1.8),
    )

    # 8. SS failHLT pT: o1_perEta
    plot_data_stack(
        PT_COARSE_EDGES,
        d_o1_eta["ss_data"].sum(axis=(0, 2, 3)),
        _proj_dict(d_o1_eta["ss_by_proc"], (0, 2, 3)),
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failHLT, Order-1 per-$\\eta$\ndev/ndf = {d_o1_eta['dev_ss']:.0f}/{d_o1_eta['ss_ndof']}\n1D $p_T$ $\\chi^2$ = {d_o1_eta['ss_chi2']['pt']:.1f}",
        args.outdir,
        "data_ss_failHLT_pt_o1_perEta",
        args,
        per_gev=True,
        logy=True,
        rlim=(0.8, 1.25),
    )

    # 9. SS failHLT pT: o2_perUT (8eta, 6uT -> OS 10uT)
    plot_data_stack(
        PT_COARSE_EDGES,
        d_o2_8_6u["ss_data"].sum(axis=(0, 2, 3)),
        _proj_dict(d_o2_8_6u["ss_by_proc"], (0, 2, 3)),
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failHLT, Order-2 per-$u_T$\n8$\\eta$, 6$u_T\\to$10$u_T$ (p = 0.11)\n1D $p_T$ $\\chi^2$ = {d_o2_8_6u['ss_chi2']['pt']:.1f}",
        args.outdir,
        "data_ss_failHLT_pt_o2_perUT",
        args,
        per_gev=True,
        logy=True,
        rlim=(0.8, 1.25),
    )

    # 10. SS failHLT in qUT = 9: o2_perUT stack vs o1_perEta overlay!
    tot_o1_q9 = sum(
        v[:, :, 9, :].sum(axis=(0, 2)) for v in d_o1_eta["ss_by_proc"].values()
    )
    plot_data_stack(
        PT_COARSE_EDGES,
        d_o2_6["ss_data"][:, :, 9, :].sum(axis=(0, 2)),
        {k: v[:, :, 9, :].sum(axis=(0, 2)) for k, v in d_o2_6["ss_by_proc"].items()},
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        "SS failHLT, $q(u_{\\mathrm{T}}) = 9$\nOrder-2 per-$u_T$\nvs Order-1 per-$\\eta$",
        args.outdir,
        "data_ss_failHLT_pt_qUT9_o1_vs_o2",
        args,
        per_gev=True,
        logy=False,
        rlim=(0.7, 1.3),
        overlay_total=("Order-1 per-$\\eta$ total", tot_o1_q9, "#FF7F0E", "--"),
    )

    # 11. SS failHLT uT post-fit (6eta, 10uT o2_perUT so all 10 uT bins are shown)
    plot_data_stack(
        np.arange(11, dtype=float),
        d_o2_6["ss_data"].sum(axis=(0, 1, 3)),
        _proj_dict(d_o2_6["ss_by_proc"], (0, 1, 3)),
        r"Recoil quantile bin $q(u_{\mathrm{T}})$",
        "Events / bin",
        f"SS failHLT, Order-2 per-$u_T$\n6$\\eta$, 10$u_T$\n1D $u_T$ $\\chi^2$ = {d_o2_6['ss_chi2']['uT']:.1f}/10",
        args.outdir,
        "data_ss_failHLT_uT_o2_perUT",
        args,
        per_gev=False,
        logy=False,
        rlim=(0.85, 1.15),
    )

    # 12. SS failHLT eta post-fit (8eta, 6uT o2_perUT)
    plot_data_stack(
        d_o2_8_6u["ss_axes_edges"][0],
        d_o2_8_6u["ss_data"].sum(axis=(1, 2, 3)),
        _proj_dict(d_o2_8_6u["ss_by_proc"], (1, 2, 3)),
        r"Probe muon $\eta$",
        "Events / bin",
        f"SS failHLT, Order-2 per-$u_T$\n8$\\eta$, 6$u_T$\n1D $\\eta$ $\\chi^2$ = {d_o2_8_6u['ss_chi2']['eta']:.1f}/8",
        args.outdir,
        "data_ss_failHLT_eta_o2_perUT",
        args,
        per_gev=False,
        logy=False,
        rlim=(0.85, 1.15),
    )

    # 13. SS failHLT charge post-fit (-- vs ++)
    plot_data_stack(
        np.array([0.0, 1.0, 2.0]),
        d_o2_8_6u["ss_data"].sum(axis=(0, 1, 2)),
        _proj_dict(d_o2_8_6u["ss_by_proc"], (0, 1, 2)),
        "Same-sign dimuon charge",
        "Events",
        "SS failHLT, Order-2 per-$u_T$\nW asymmetry constrains W norm",
        args.outdir,
        "data_ss_failHLT_charge_o2_perUT",
        args,
        per_gev=False,
        logy=False,
        rlim=(0.9, 1.1),
        is_categorical=True,
        cat_labels=[r"$\mu^-\mu^-$", r"$\mu^+\mu^+$"],
    )

    # 14. OS failHLT pT post-fit (1.93M events, log scale showing FakeQCD ~10k)
    plot_data_stack(
        PT_FINE_EDGES,
        d_o2_8_6u["os_data"].sum(axis=(0, 2, 3)),
        _proj_dict(d_o2_8_6u["os_by_proc"], (0, 2, 3)),
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"OS failHLT (1.93M Data)\nOrder-2 per-$u_T$ (8$\\eta$, 6$u_T\\to$10$u_T$)\nOS FakeQCD = {d_o2_8_6u['os_by_proc']['FakeQCD'].sum():.0f}",
        args.outdir,
        "data_os_failHLT_pt_o2_perUT",
        args,
        per_gev=True,
        logy=True,
        rlim=(0.95, 1.05),
    )

    # 15. effInsituHLT leading cPt0_cUt0 shift vs eta (charge-averaged)
    ref = d_o2_8
    idx_m = np.arange(48) * 24 + 0
    idx_p = np.arange(48) * 24 + 12
    eta_c = 0.5 * (eta48_edges[:-1] + eta48_edges[1:])

    def _c00_avg(res):
        v = 0.5 * (res["hlt_vals"][idx_m] + res["hlt_vals"][idx_p])
        e = 0.5 * np.sqrt(res["hlt_errs"][idx_m] ** 2 + res["hlt_errs"][idx_p] ** 2)
        return v, e

    v_ref, e_ref = _c00_avg(ref)
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    _cms_header(ax)
    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.fill_between(
        eta_c,
        -e_ref,
        e_ref,
        color="#5790FC",
        alpha=0.18,
        label=r"Post-fit $\pm 1\sigma$ (Order-2 per-$u_T$, 8$\eta$, 10$u_T$)",
    )
    for lbl, res, col, mk, ls in [
        ("MC-only (no FakeQCD, Top/W ±50%)", d_noqcd, "#E42536", "o", "-"),
        (r"Order-1 per-$\eta$ (6$\eta$, 10$u_T$)", d_o1_eta, "#FF7F0E", "s", "--"),
        (
            r"Order-2 per-$u_T$ (8$\eta$, 6$u_T\to$10$u_T$)",
            d_o2_8_6u,
            "#2CA02C",
            "^",
            ":",
        ),
    ]:
        v, _ = _c00_avg(res)
        ax.plot(
            eta_c, v - v_ref, color=col, marker=mk, ms=4.5, lw=1.6, ls=ls, label=lbl
        )

    ax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    ax.set_ylabel(
        r"$\Delta\theta_{\mathrm{HLT}}(c_{p_T 0}, c_{u_T 0})$ [% rel. eff. unit]",
        fontsize=14,
    )
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-1.6, 2.55)
    ax.legend(loc="upper right", frameon=False, fontsize=11.0)
    ax.text(
        0.03,
        0.05,
        r"Shift relative to Order-2 per-$u_T$ (8$\eta$, 10$u_T$, 2$q$), charge-averaged",
        transform=ax.transAxes,
        fontsize=11.0,
        va="bottom",
    )
    _save(fig, args.outdir, "data_effInsituHLT_shift_vs_eta", args)

    print(f"Generated 15 CMS figures in {args.outdir}")


if __name__ == "__main__":
    main()
