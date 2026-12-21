#!/usr/bin/env python3
"""CMS-style diagnostic plots for:
  1. High-statistics strictly unweighted (weight = 1.0) QCD MC closure
     (bothID_noTrig_noIso: 17,038 OS + 7,733 SS = 24,771 unweighted events)
  2. Real CMS Data SS failHLT low-occupancy & granularity stability scan
     (6, 8, 12, 16, 24 eta bins; 6 vs 10 uT; 9 vs 17 pt; o2 vs o3).

Outputs PDF + PNG + .log provenance files to:
  /home/submit/david_w/public_html/CMS/WMass/261211_insitu_failHLT_highstat_qcd/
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
from scipy import optimize, stats

sys.path.insert(0, "/work/submit/david_w/WRemnants")
from wums import output_tools, plot_tools

hep.style.use(hep.style.ROOT)

UNW_HISTS_PKL = (
    "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/"
    "261211_unweighted_qcd_closure/unweighted_qcd_hists.pkl"
)
UNW_CLOSURE_PKL = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/unweighted_qcd_closure_results.pkl"
)
SCAN_P0 = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/data_ss_occupancy_scan_part0.pkl"
)
SCAN_P1 = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/data_ss_occupancy_scan_part1.pkl"
)
DEFAULT_OUTDIR = (
    "/home/submit/david_w/public_html/CMS/WMass/261211_insitu_failHLT_highstat_qcd"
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


def _cms_mc(ax):
    hep.cms.label(ax=ax, com=13, data=False, text="Work in Progress", fontsize=15)


def _cms_data(ax):
    hep.cms.label(
        ax=ax, lumi=16.8, com=13, data=True, text="Work in Progress", fontsize=15
    )


def plot_r_constancy(
    edges, s_arr, o_arr, r_tot, r_err, chi2, ndof, pval, xlabel, outdir, name, args
):
    centers = 0.5 * (edges[:-1] + edges[1:])
    xerr = 0.5 * np.diff(edges)
    r = o_arr / np.maximum(s_arr, 1e-12)
    re = r * np.sqrt(1.0 / np.maximum(o_arr, 1.0) + 1.0 / np.maximum(s_arr, 1.0))

    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    _cms_mc(ax)
    ax.axhspan(
        r_tot - r_err,
        r_tot + r_err,
        color="#5790FC",
        alpha=0.22,
        label=f"Constant $R_{{\\mathrm{{OS/SS}}}} = {r_tot:.3f} \\pm {r_err:.3f}$",
    )
    ax.axhline(r_tot, color="#5790FC", ls="--", lw=1.6)
    ax.axhspan(
        r_tot * 0.75,
        r_tot * 1.25,
        color="gray",
        alpha=0.09,
        label=r"$\pm 25\%$ prior band",
    )
    ax.errorbar(
        centers,
        r,
        yerr=re,
        xerr=xerr,
        fmt="ko",
        ms=5.5,
        lw=1.6,
        label=f"Unweighted QCD MC ($\\chi^2$/ndf = {chi2:.1f}/{ndof}, p = {pval:.2f})",
    )
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(
        r"$R_{\mathrm{OS/SS}} = N_{\mathrm{OS}} / N_{\mathrm{SS}}$", fontsize=15
    )
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(1.45, 3.05)
    ax.legend(loc="upper right", frameon=False, fontsize=11.5)
    ax.text(
        0.03,
        0.94,
        "QCD MC (both ID, unweighted)\n17,038 OS + 7,733 SS events",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
    )
    _save(fig, outdir, name, args)


def plot_qut_orders(y_17, qut_idx, outdir, name, args, logy=False):
    pt_w = np.diff(PT_FINE_EDGES)
    pt_c = 0.5 * (PT_FINE_EDGES[:-1] + PT_FINE_EDGES[1:])
    t = 2.0 * (pt_c - 26.0) / (65.0 - 26.0) - 1.0
    basis = []
    for k in range(1, 4):
        v = t**k - np.mean(t**k)
        for u in basis:
            v = v - (v @ u) / (u @ u) * u
        basis.append(v / np.sqrt(np.mean(v * v)))

    fits = {}
    for order in [1, 2, 3]:

        def nll(th):
            m = pt_w * np.exp(
                th[0] + sum(th[k] * basis[k - 1] for k in range(1, order + 1))
            )
            return np.sum(m - y_17 * np.log(np.maximum(m, 1e-30)))

        r = optimize.minimize(nll, np.zeros(order + 1), method="BFGS")
        m = pt_w * np.exp(
            r.x[0] + sum(r.x[k] * basis[k - 1] for k in range(1, order + 1))
        )
        c2 = float(np.sum((y_17 - m) ** 2 / m))
        nd = 17 - (order + 1)
        fits[order] = (m, c2, nd, float(stats.chi2.sf(c2, nd)))

    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(8.0, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.06},
    )
    _cms_mc(ax)
    ax.errorbar(
        pt_c,
        y_17 / pt_w,
        yerr=np.sqrt(y_17) / pt_w,
        fmt="ko",
        ms=4.5,
        lw=1.4,
        label=f"Unweighted QCD MC (N = {y_17.sum():.0f})",
        zorder=10,
    )
    rax.axhline(1.0, color="gray", ls="--", lw=1.0)

    for order, col, ls in [
        (1, "#E42536", "--"),
        (2, "#FF7F0E", "-."),
        (3, "#5790FC", "-"),
    ]:
        m, c2, nd, pv = fits[order]
        ax.stairs(
            m / pt_w,
            PT_FINE_EDGES,
            color=col,
            lw=2.2,
            ls=ls,
            label=f"Order-{order} ($\\chi^2$/ndf = {c2:.1f}/{nd}, p = {pv:.3f})",
        )
        rax.errorbar(
            pt_c,
            y_17 / m,
            yerr=np.sqrt(y_17) / m,
            fmt="o",
            ms=3.2,
            color=col,
            lw=1.2,
            alpha=0.85,
        )

    if logy:
        ax.set_yscale("log")
        ax.set_ylim(np.min(y_17 / pt_w) * 0.4, np.max(y_17 / pt_w) * 14.0)
    else:
        ax.set_ylim(0.0, np.max((y_17 + np.sqrt(y_17)) / pt_w) * 1.62)

    ax.set_ylabel("Events / GeV (unweighted)", fontsize=15)
    ax.legend(loc="upper right", frameon=False, fontsize=10.5)
    ax.text(
        0.03,
        0.95,
        f"bothID_noTrig_noIso (OS+SS)\n$q(u_{{\\mathrm{{T}}}}) = {qut_idx}$",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
    )
    rax.set_ylim(0.45, 1.55)
    rax.set_ylabel("MC / Fit", fontsize=14)
    rax.set_xlabel(r"Probe muon $p_{\mathrm{T}}$ [GeV]", fontsize=15)
    rax.set_xlim(26, 65)
    _save(fig, outdir, name, args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    with open(UNW_HISTS_PKL, "rb") as f:
        hists = pickle.load(f)
    with open(UNW_CLOSURE_PKL, "rb") as f:
        cl = pickle.load(f)
    with open(SCAN_P0, "rb") as f:
        scan = pickle.load(f)
    with open(SCAN_P1, "rb") as f:
        scan.update(pickle.load(f))

    v_ss = hists["bothID_noTrig_noIso_SS"].values()
    v_os = hists["bothID_noTrig_noIso_OS"].values()
    c_info = cl["constancy"]["bothID_noTrig_noIso"]

    # 1-3. R_OS/SS constancy vs eta, pt, uT
    s_eta8 = v_ss.sum(axis=(1, 2, 3)).reshape(8, 6).sum(axis=1)
    o_eta8 = v_os.sum(axis=(1, 2, 3)).reshape(8, 6).sum(axis=1)
    plot_r_constancy(
        np.linspace(-2.4, 2.4, 9),
        s_eta8,
        o_eta8,
        c_info["R"],
        c_info["R_err"],
        c_info["eta (8 bins)"]["chi2"],
        7,
        c_info["eta (8 bins)"]["p"],
        r"Probe muon $\eta$",
        args.outdir,
        "unw_qcd_R_os_ss_vs_eta",
        args,
    )

    imap = (
        np.searchsorted(
            PT_COARSE_EDGES,
            0.5 * (PT_FINE_EDGES[:-1] + PT_FINE_EDGES[1:]),
            side="right",
        )
        - 1
    )
    s_pt9 = np.bincount(imap, weights=v_ss.sum(axis=(0, 2, 3)), minlength=9)
    o_pt9 = np.bincount(imap, weights=v_os.sum(axis=(0, 2, 3)), minlength=9)
    plot_r_constancy(
        PT_COARSE_EDGES,
        s_pt9,
        o_pt9,
        c_info["R"],
        c_info["R_err"],
        c_info["pt (9 bins)"]["chi2"],
        8,
        c_info["pt (9 bins)"]["p"],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        args.outdir,
        "unw_qcd_R_os_ss_vs_pt",
        args,
    )

    s_ut10 = v_ss.sum(axis=(0, 1, 3))
    o_ut10 = v_os.sum(axis=(0, 1, 3))
    plot_r_constancy(
        np.arange(11, dtype=float),
        s_ut10,
        o_ut10,
        c_info["R"],
        c_info["R_err"],
        c_info["uT (10 bins)"]["chi2"],
        9,
        c_info["uT (10 bins)"]["p"],
        r"Recoil quantile bin $q(u_{\mathrm{T}})$",
        args.outdir,
        "unw_qcd_R_os_ss_vs_uT",
        args,
    )

    # 4. OS eta48 granularity comparison (17,038 unweighted OS events)
    eta48_edges = np.linspace(-2.4, 2.4, 49)
    eta48_c = 0.5 * (eta48_edges[:-1] + eta48_edges[1:])
    y_eta48 = v_os.sum(axis=(1, 2, 3))
    # Smooth even polynomial exp(a0 + a2*eta^2)
    X_e = np.vstack([np.ones(48), eta48_c**2])
    re = optimize.minimize(
        lambda th: np.sum(np.exp(th @ X_e) - y_eta48 * (th @ X_e)),
        [5.0, -0.2],
        method="BFGS",
    )
    m_smooth = np.exp(re.x @ X_e)
    c2_sm = float(np.sum((y_eta48 - m_smooth) ** 2 / m_smooth))

    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(8.4, 7.4),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.06},
    )
    _cms_mc(ax)
    ax.errorbar(
        eta48_c,
        y_eta48,
        yerr=np.sqrt(y_eta48),
        fmt="ko",
        ms=3.8,
        lw=1.2,
        label="Unweighted QCD MC (17,038 OS)",
        zorder=10,
    )
    rax.axhline(1.0, color="gray", ls="--", lw=1.0)

    b_res = cl["bothID_noTrig_noIso"]
    for lbl_k, short, col, ls in [
        ("8eta,  10uT | o2 per-uT", "8 $\\eta$ step", "#E42536", "--"),
        ("16eta, 10uT | o2 per-uT", "16 $\\eta$ step", "#FF7F0E", "-."),
        ("24eta, 10uT | o2 per-uT", "24 $\\eta$ step", "#2CA02C", ":"),
    ]:
        m = b_res[lbl_k]["mu_os"].sum(axis=(1, 2, 3))
        g = b_res[lbl_k]["gof"]["os_eta48"]
        ax.stairs(
            m,
            eta48_edges,
            color=col,
            lw=2.0,
            ls=ls,
            label=f"{short} ($\\chi^2$/ndf = {g['chi2']:.0f}/{g['ndof']})",
        )
        rax.plot(eta48_c, y_eta48 / m, color=col, lw=1.4, ls=ls, alpha=0.85)

    ax.plot(
        eta48_c,
        m_smooth,
        color="#5790FC",
        lw=2.2,
        label=f"Smooth $\\exp(a_0+a_2\\eta^2)$ ($\\chi^2$/ndf = {c2_sm:.1f}/46)",
    )
    rax.plot(eta48_c, y_eta48 / m_smooth, color="#5790FC", lw=1.8)

    ax.set_ylim(0.0, np.max(y_eta48) * 1.65)
    ax.set_ylabel("Events / 0.1 (unweighted)", fontsize=15)
    ax.legend(loc="upper right", frameon=False, fontsize=10.5)
    ax.text(
        0.03,
        0.95,
        "bothID_noTrig_noIso\nFine-$\\eta$ (48 bins)",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
    )
    rax.set_ylim(0.6, 1.4)
    rax.set_ylabel("MC / Fit", fontsize=14)
    rax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    rax.set_xlim(-2.4, 2.4)
    _save(fig, args.outdir, "unw_qcd_os_eta48_granularity", args)

    # 5-6. qUT = 4 and qUT = 9 order 1/2/3 comparison
    y_utpt = (v_os + v_ss).sum(axis=(0, 3))
    plot_qut_orders(
        y_utpt[:, 4], 4, args.outdir, "unw_qcd_qUT4_pt_orders", args, logy=True
    )
    plot_qut_orders(
        y_utpt[:, 9], 9, args.outdir, "unw_qcd_qUT9_pt_orders", args, logy=False
    )

    # 7. Real CMS Data SS low-occupancy stability summary
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    _cms_data(ax)

    pts_6u = [
        ("6eta,  6uT,  9pt, o2", "6$\\eta$"),
        ("8eta,  6uT,  9pt, o2", "8$\\eta$"),
        ("12eta, 6uT,  9pt, o2", "12$\\eta$"),
        ("16eta, 6uT,  9pt, o2", "16$\\eta$"),
        ("24eta, 6uT,  9pt, o2", "24$\\eta$"),
    ]
    min_d = [scan[k]["occ"]["min_data_cell"] for k, _ in pts_6u]
    med_s = [float(np.nanmedian(scan[k]["lna_errs"])) for k, _ in pts_6u]
    max_s = [float(np.nanmax(scan[k]["lna_errs"])) for k, _ in pts_6u]

    ax.plot(
        min_d,
        max_s,
        "o-",
        color="#E42536",
        ms=7,
        lw=2.0,
        label=r"Max $\sigma(\ln A)$ (6 $u_{\mathrm{T}}$, 9 $p_{\mathrm{T}}$)",
    )
    ax.plot(
        min_d,
        med_s,
        "s--",
        color="#5790FC",
        ms=6,
        lw=1.8,
        label=r"Median $\sigma(\ln A)$ (6 $u_{\mathrm{T}}$, 9 $p_{\mathrm{T}}$)",
    )

    # Overlay 8eta, 10uT point
    r_8_10 = scan["8eta,  10uT, 9pt, o2"]
    ax.plot(
        [r_8_10["occ"]["min_data_cell"]],
        [float(np.nanmax(r_8_10["lna_errs"]))],
        "^",
        color="#FF7F0E",
        ms=9,
        label=r"Max $\sigma(\ln A)$ (8$\eta$, 10 $u_{\mathrm{T}}$: 1 collapsed cell)",
    )

    for (k, tag), x, y in zip(pts_6u, min_d, max_s):
        dy = 0.35 if y < 5 else -0.65
        ax.annotate(
            tag,
            (x, y),
            xytext=(0, 8 if dy > 0 else -16),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )

    ax.axvline(
        24.0,
        color="#2CA02C",
        ls=":",
        lw=1.8,
        label=r"Stability threshold: $\min N_{\mathrm{Data}}/\mathrm{cell} \gtrsim 24$ (16$\eta$, 6$u_{\mathrm{T}}$)",
    )
    ax.set_xlabel(
        r"Minimum SS Data events per $(\eta, u_{\mathrm{T}})$ cell", fontsize=15
    )
    ax.set_ylabel(r"Post-fit $\sigma(\ln A)$ [log-yield units]", fontsize=15)
    ax.set_xlim(110, 10)  # Decreasing occupancy left-to-right!
    ax.set_ylim(0.0, 9.8)
    ax.legend(loc="upper left", frameon=False, fontsize=11.0)
    ax.text(
        0.03,
        0.62,
        "Finer grids (12$\\eta$x10$u_T$, 48$\\eta$x6$u_T$)\nstall as cells hit $N_{\\mathrm{Data}} \\leq N_{\\mathrm{EWK}}$",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
        color="#555555",
    )
    _save(fig, args.outdir, "data_ss_occupancy_stability", args)

    # 8. Real CMS Data effInsituHLT shift vs eta across occupancy scan
    ref = scan["8eta,  6uT,  9pt, o2"]
    idx_m = np.arange(48) * 24 + 0
    idx_p = np.arange(48) * 24 + 12

    def _c00(r):
        v = 0.5 * (r["hlt_vals"][idx_m] + r["hlt_vals"][idx_p])
        e = 0.5 * np.sqrt(r["hlt_errs"][idx_m] ** 2 + r["hlt_errs"][idx_p] ** 2)
        return v, e

    v_ref, e_ref = _c00(ref)
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    _cms_data(ax)
    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.fill_between(
        eta48_c,
        -e_ref,
        e_ref,
        color="#5790FC",
        alpha=0.16,
        label=r"Post-fit $\pm 1\sigma$ (8$\eta$, 6$u_{\mathrm{T}}$, o2)",
    )
    for k, lbl, col, mk, ls in [
        (
            "12eta, 6uT,  9pt, o2",
            r"12$\eta$, 6$u_{\mathrm{T}}$, o2",
            "#2CA02C",
            "o",
            "-",
        ),
        (
            "16eta, 6uT,  9pt, o2",
            r"16$\eta$, 6$u_{\mathrm{T}}$, o2",
            "#5790FC",
            "s",
            "--",
        ),
        (
            "16eta, 6uT,  9pt, o3",
            r"16$\eta$, 6$u_{\mathrm{T}}$, o3",
            "#964A8B",
            "^",
            "-.",
        ),
        (
            "24eta, 6uT,  9pt, o2",
            r"24$\eta$, 6$u_{\mathrm{T}}$, o2 (1 collapsed)",
            "#E42536",
            "v",
            ":",
        ),
        (
            "8eta,  6uT, 17pt, o2",
            r"8$\eta$, 6$u_{\mathrm{T}}$, 17$p_{\mathrm{T}}$, o2",
            "#FF7F0E",
            "d",
            "-",
        ),
    ]:
        if k not in scan:
            continue
        v, _ = _c00(scan[k])
        ax.plot(
            eta48_c, v - v_ref, color=col, marker=mk, ms=4.2, lw=1.5, ls=ls, label=lbl
        )

    ax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    ax.set_ylabel(
        r"$\Delta\theta_{\mathrm{HLT}}(c_{p_T 0}, c_{u_T 0})$ [% rel. eff. unit]",
        fontsize=14,
    )
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-1.6, 1.8)
    ax.legend(loc="upper right", frameon=False, fontsize=10.5, ncol=2)
    ax.text(
        0.03,
        0.05,
        r"Shift relative to 8$\eta$, 6$u_{\mathrm{T}}$, 9$p_{\mathrm{T}}$, o2 (charge-averaged)",
        transform=ax.transAxes,
        fontsize=11.0,
        va="bottom",
    )
    _save(fig, args.outdir, "data_ss_occupancy_effHLT_vs_eta", args)

    print(f"Generated 8 CMS figures in {args.outdir}")


if __name__ == "__main__":
    main()
