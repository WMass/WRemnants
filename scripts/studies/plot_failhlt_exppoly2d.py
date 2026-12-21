#!/usr/bin/env python3
"""CMS-style diagnostic plots for the 2D AxisExpPolyModel(pt, recoUT_quantile)
with discrete per-eta-bin amplitudes lnAmpl(eta) on unweighted QCD MC and
real CMS Data (simultaneous OS + SS failHLT with 1,152 effInsituHLT).

Outputs PDF + PNG + .log provenance files to:
  /home/submit/david_w/public_html/CMS/WMass/261211_insitu_failHLT_exppoly2d/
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
sys.path.insert(0, "/work/submit/david_w/WRemnants/scripts/studies")
from plot_insitu_failhlt_exppoly import plot_data_stack

from wums import output_tools, plot_tools

hep.style.use(hep.style.ROOT)

SCRATCH = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch"
)
DEFAULT_OUTDIR = (
    "/home/submit/david_w/public_html/CMS/WMass/261211_insitu_failHLT_exppoly2d"
)
WREM_DIR = "/work/submit/david_w/WRemnants"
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    with open(f"{SCRATCH}/exppoly2d_qcd_results.pkl", "rb") as f:
        qcd = pickle.load(f)
    with open(f"{SCRATCH}/exppoly2d_data0_results.pkl", "rb") as f:
        data = pickle.load(f)
    with open(f"{SCRATCH}/exppoly2d_data1_results.pkl", "rb") as f:
        data.update(pickle.load(f))
    with open(f"{SCRATCH}/data_ss_occupancy_scan_part1.pkl", "rb") as f:
        prev_1d = pickle.load(f)

    # 1. Parsimony curve: 2D (uT, pt9) chi2/ndf vs number of 2D shape params
    order_seq = [
        ("48eta | 2D (2,2)", "48eta, 9pt | 2D (2,2)", "(2,2)"),
        ("48eta | 2D (3,3:4)", "48eta, 9pt | 2D (3,3:4)", "(3,3:4)"),
        ("48eta | 2D (3,3)", "48eta, 9pt | 2D (3,3)", "(3,3)"),
        ("48eta | 2D (3,4:5)", "48eta, 9pt | 2D (3,4:5)", "(3,4:5)"),
        ("48eta | 2D (3,4)", "48eta, 9pt | 2D (3,4)", "(3,4)"),
    ]
    n_sh = [qcd["half"][qk]["n_shape"] for qk, _, _ in order_seq]
    qcd_r = [
        qcd["half"][qk]["gof"]["utpt9"]["chi2"]
        / qcd["half"][qk]["gof"]["utpt9"]["ndof"]
        for qk, _, _ in order_seq
    ]
    dat_r = [
        data[dk]["ss_chi2"]["utpt9"] / data[dk]["ss_chi2"]["nd_utpt9"]
        for _, dk, _ in order_seq
    ]

    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    _cms_data(ax)
    ax.axhline(
        1.0, color="gray", ls="--", lw=1.1, label=r"Ideal $\chi^2/\mathrm{ndf} = 1$"
    )
    ax.plot(
        n_sh,
        qcd_r,
        "s--",
        color="#5790FC",
        ms=7,
        lw=2.0,
        label="Unweighted QCD MC (12.3k OS+SS, 180 bins)",
    )
    ax.plot(
        n_sh,
        dat_r,
        "ko-",
        ms=7,
        lw=2.0,
        label="CMS Data SS failHLT (90 bins, 48 $\\eta$)",
    )
    for x, yq, yd, tag in zip(n_sh, qcd_r, dat_r, [t for _, _, t in order_seq]):
        ax.annotate(
            tag,
            (x, yq),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=10.5,
            color="#2B5AA0",
        )
        ax.annotate(
            tag,
            (x, yd),
            xytext=(0, -15),
            textcoords="offset points",
            ha="center",
            fontsize=10.5,
        )
    ax.set_xlabel(
        r"Number of 2D $(p_{\mathrm{T}}, u_{\mathrm{T}})$ shape parameters",
        fontsize=14.5,
    )
    ax.set_ylabel(
        r"Projected 2D $(u_{\mathrm{T}}, p_{\mathrm{T}})$ $\chi^2 / \mathrm{ndf}$",
        fontsize=14.5,
    )
    ax.set_xlim(6, 21)
    ax.set_ylim(0.65, 2.65)
    ax.legend(loc="upper right", frameon=False, fontsize=11.0)
    _save(fig, args.outdir, "qcd_2d_pareto_npar_vs_chi2", args)

    # 2. Unweighted bothID_failHLT_noIso OS 48-eta closure (with real HLT gaps!)
    eta48_edges = np.linspace(-2.4, 2.4, 49)
    eta48_c = 0.5 * (eta48_edges[:-1] + eta48_edges[1:])
    r_hlt_48 = qcd["failHLT_noIso"]["48eta | 2D (3,4:5)"]
    r_hlt_16 = qcd["failHLT_noIso"]["16eta | 2D (3,3)"]
    y_e = r_hlt_48["v_os"].sum(axis=(1, 2, 3))
    m_48 = r_hlt_48["mu_os"].sum(axis=(1, 2, 3))
    m_16 = r_hlt_16["mu_os"].sum(axis=(1, 2, 3))

    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(8.4, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.06},
    )
    _cms_mc(ax)
    ax.errorbar(
        eta48_c,
        y_e,
        yerr=np.sqrt(y_e),
        fmt="ko",
        ms=4.0,
        lw=1.3,
        label="Unweighted QCD MC failHLT (1,228 OS)",
        zorder=10,
    )
    ax.stairs(
        m_16,
        eta48_edges,
        color="#E42536",
        lw=1.8,
        ls="--",
        label=f"16 $\\eta$ + 2D (3,3) ($\\chi^2$/ndf = {r_hlt_16['gof']['os_eta48']['chi2']:.1f}/{r_hlt_16['gof']['os_eta48']['ndof']})",
    )
    ax.stairs(
        m_48,
        eta48_edges,
        color="#5790FC",
        lw=2.0,
        ls="-",
        label=f"48 $\\eta$ + 2D (3,4:5) (exact $\\eta$ resolution)",
    )
    rax.axhline(1.0, color="gray", ls="--", lw=1.0)
    rax.errorbar(
        eta48_c,
        y_e / np.maximum(m_48, 1e-6),
        yerr=np.sqrt(y_e) / np.maximum(m_48, 1e-6),
        fmt="o",
        ms=3.2,
        color="#5790FC",
        lw=1.2,
    )
    ax.set_ylim(0.0, np.max(y_e + np.sqrt(y_e)) * 1.60)
    ax.set_ylabel("Events / 0.1 (unweighted)", fontsize=15)
    ax.legend(loc="upper right", frameon=False, fontsize=10.5)
    ax.text(
        0.03,
        0.95,
        "bothID_failHLT_noIso\nCaptures CMS HLT $\\eta$ gaps",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
    )
    rax.set_ylim(0.3, 1.7)
    rax.set_ylabel("MC / Fit", fontsize=14)
    rax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    rax.set_xlim(-2.4, 2.4)
    _save(fig, args.outdir, "qcd_2d_failHLT_noIso_eta48", args)

    # Choose best-fitting 48-eta model for Data stacks: 48eta, 9pt | 2D (3,4)
    d_best = data["48eta, 9pt | 2D (3,4)"]
    best_tag = r"48$\eta$ + 2D (3,4)"

    def _proj(d_bp, ax_sum):
        return {k: v.sum(axis=ax_sum) for k, v in d_bp.items()}

    # 3. Real CMS Data SS failHLT pT stack (48eta | 2D (3,4))
    plot_data_stack(
        PT_COARSE_EDGES,
        d_best["ss_data"].sum(axis=(0, 2, 3)),
        _proj(d_best["ss_by_proc"], (0, 2, 3)),
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failHLT, {best_tag}\n{d_best['n_qcd']} QCD params (0 collapsed)\n1D $p_T$ $\\chi^2$ = {d_best['ss_chi2']['pt']:.1f}/9",
        args.outdir,
        "data_ss_failHLT_2d_pt_48eta",
        args,
        per_gev=True,
        logy=True,
        rlim=(0.85, 1.15),
    )

    # 4. Real CMS Data SS failHLT uT stack (all 10 bins!)
    plot_data_stack(
        np.arange(11, dtype=float),
        d_best["ss_data"].sum(axis=(0, 1, 3)),
        _proj(d_best["ss_by_proc"], (0, 1, 3)),
        r"Recoil quantile bin $q(u_{\mathrm{T}})$",
        "Events / bin",
        f"SS failHLT, {best_tag}\nAll 10 $u_T$ bins kept\n1D $u_T$ $\\chi^2$ = {d_best['ss_chi2']['uT']:.1f}/10",
        args.outdir,
        "data_ss_failHLT_2d_uT_48eta",
        args,
        per_gev=False,
        logy=False,
        rlim=(0.85, 1.15),
    )

    # 5. Real CMS Data SS failHLT 48-bin eta stack!
    plot_data_stack(
        eta48_edges,
        d_best["ss_data"].sum(axis=(1, 2, 3)),
        _proj(d_best["ss_by_proc"], (1, 2, 3)),
        r"Probe muon $\eta$",
        "Events / 0.1",
        f"SS failHLT, {best_tag}\n1D $\\eta$ $\\chi^2$ = {d_best['ss_chi2']['eta']:.1f}/48",
        args.outdir,
        "data_ss_failHLT_2d_eta48",
        args,
        per_gev=False,
        logy=False,
        rlim=(0.7, 1.3),
    )

    # 6. Post-fit discrete lnAmpl(eta) across all 48 eta bins (showing detector jumps!)
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    _cms_data(ax)
    ax.errorbar(
        eta48_c,
        d_best["lna_vals"],
        yerr=d_best["lna_errs"],
        fmt="ko",
        ms=4.5,
        lw=1.4,
        label=r"Post-fit $\ln A(\eta)$ (48 discrete bins, max $\sigma = "
        + f"{np.max(d_best['lna_errs']):.2f}$)",
    )
    for bnd in [-1.6, -1.2, -0.9, -0.25, 0.25, 0.9, 1.2, 1.6]:
        ax.axvline(bnd, color="#5790FC", ls=":", lw=1.1, alpha=0.6)
    ax.text(
        0.03,
        0.94,
        "Vertical dotted lines mark CMS muon-chamber\nboundaries (|η| ≈ 0.25, 0.9, 1.2, 1.6)",
        transform=ax.transAxes,
        fontsize=10.5,
        va="top",
    )
    ax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    ax.set_ylabel(r"Post-fit $\ln A_{\mathrm{FakeQCD}}(\eta)$", fontsize=15)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(
        np.min(d_best["lna_vals"] - d_best["lna_errs"]) - 0.35,
        np.max(d_best["lna_vals"] + d_best["lna_errs"]) + 0.65,
    )
    ax.legend(loc="lower center", frameon=False, fontsize=11.5)
    _save(fig, args.outdir, "data_ss_failHLT_2d_lnAmpl_eta48", args)

    # 7. Fitted OS FakeQCD yield vs eta48: 48eta 2D vs 24eta 2D vs 16eta 2D
    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    _cms_data(ax)
    ax.stairs(
        d_best["os_by_proc"]["FakeQCD"].sum(axis=(1, 2, 3)),
        eta48_edges,
        color="#5790FC",
        lw=2.2,
        label=f"48$\\eta$ + 2D (3,4) (67 params, OS = {d_best['qcd_os']:.0f})",
    )
    d_24 = data["24eta, 9pt | 2D (3,3)"]
    ax.stairs(
        d_24["os_by_proc"]["FakeQCD"].sum(axis=(1, 2, 3)),
        eta48_edges,
        color="#2CA02C",
        lw=1.8,
        ls="-.",
        label=f"24$\\eta$ + 2D (3,3) (39 params, OS = {d_24['qcd_os']:.0f})",
    )
    d_16 = data["16eta, 9pt | 2D (3,3)"]
    ax.stairs(
        d_16["os_by_proc"]["FakeQCD"].sum(axis=(1, 2, 3)),
        eta48_edges,
        color="#E42536",
        lw=1.8,
        ls="--",
        label=f"16$\\eta$ + 2D (3,3) (31 params, OS = {d_16['qcd_os']:.0f})",
    )
    ax.set_xlabel(r"Probe muon $\eta$", fontsize=15)
    ax.set_ylabel("Fitted OS FakeQCD events / 0.1", fontsize=15)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(0, np.max(d_best["os_by_proc"]["FakeQCD"].sum(axis=(1, 2, 3))) * 1.45)
    ax.legend(loc="upper right", frameon=False, fontsize=11.0)
    _save(fig, args.outdir, "data_os_failHLT_2d_eta48_fakeqcd", args)

    # 8. effInsituHLT cPt0_cUt0 pull shift (Delta theta / sigma) vs eta comparing 2D models & 1D 16eta,6uT,o3
    idx_m = np.arange(48) * 24 + 0
    idx_p = np.arange(48) * 24 + 12

    def _c00(r):
        v = 0.5 * (r["hlt_vals"][idx_m] + r["hlt_vals"][idx_p])
        e = 0.5 * np.sqrt(r["hlt_errs"][idx_m] ** 2 + r["hlt_errs"][idx_p] ** 2)
        return v, e

    v_ref, e_ref = _c00(d_best)
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    _cms_data(ax)
    ax.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax.fill_between(
        eta48_c,
        -1.0,
        1.0,
        color="#5790FC",
        alpha=0.14,
        label=r"Post-fit $\pm 1\sigma$ (48$\eta$ + 2D (3,4))",
    )
    for lbl, r, col, mk, ls in [
        (
            r"48$\eta$, 9$p_{\mathrm{T}}$ + 2D (3,4:5)",
            data["48eta, 9pt | 2D (3,4:5)"],
            "#2CA02C",
            "o",
            "-",
        ),
        (
            r"48$\eta$, 9$p_{\mathrm{T}}$ + 2D (3,3)",
            data["48eta, 9pt | 2D (3,3)"],
            "#5790FC",
            "s",
            "--",
        ),
        (
            r"24$\eta$, 9$p_{\mathrm{T}}$ + 2D (3,3)",
            data["24eta, 9pt | 2D (3,3)"],
            "#FF7F0E",
            "^",
            "-.",
        ),
        (
            r"16$\eta$, 6$u_{\mathrm{T}}$ + 1D o3 (prev.)",
            prev_1d["16eta, 6uT,  9pt, o3"],
            "#964A8B",
            "v",
            ":",
        ),
    ]:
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
    ax.legend(loc="upper right", frameon=False, fontsize=10.5, ncol=2)
    ax.text(
        0.03,
        0.05,
        r"Shift relative to 48$\eta$, 9$p_{\mathrm{T}}$ + 2D (3,4) (charge-averaged)",
        transform=ax.transAxes,
        fontsize=11.0,
        va="bottom",
    )
    _save(fig, args.outdir, "data_effInsituHLT_2d_shift_vs_eta", args)

    print(f"Generated 8 CMS figures in {args.outdir}")


if __name__ == "__main__":
    main()
