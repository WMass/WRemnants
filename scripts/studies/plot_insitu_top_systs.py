#!/usr/bin/env python3
"""Generate CMS diagnostic plots for the Top theory systematics study
(Fit A: CMS_Top* removed vs Fit B: CMS_Top* floating) in the full 8-channel
W+Z+SS in-situ efficiency fit.

Publishes PDF + PNG + .log provenance to:
  /home/submit/david_w/public_html/CMS/WMass/261214_insitu_topTheorySysts/
"""

import argparse
import importlib.util
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from wums import output_tools, plot_tools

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
EVAL_PKL = os.path.join(SCRATCH, "insitu_topSysts_eval.pkl")
DEFAULT_OUTDIR = (
    "/home/submit/david_w/public_html/CMS/WMass/261214_insitu_topTheorySysts"
)
REPO_DIR = "/work/submit/david_w/WRemnants"

PROC_COLORS = {
    "Z": styles.process_colors.get("Zmumu", "#5790FC"),
    "W": styles.process_colors.get("Wmunu", "#E42536"),
    "TopVV": styles.process_colors.get("Top", "#16A085"),
    "PhotonInduced": styles.process_colors.get("PhotonInduced", "#F8C41C"),
    "Fake": styles.process_colors.get("Fake", "#9C9CA1"),
}

PROC_LABELS = {
    "Z": r"$\mathrm{Z}\to\mu\mu / \tau\tau$",
    "W": r"$\mathrm{W}\to\mu\nu / \tau\nu$",
    "TopVV": r"Top (prompt + nonprompt) + VV",
    "PhotonInduced": r"$\gamma$-induced",
    "Fake": "Non-Top nonprompt (analytic)",
}


def _cms_data(ax):
    hep.cms.label(
        ax=ax, text="Work in Progress", data=True, lumi=16.8, com=13, fontsize=15
    )


def _cms_sim(ax):
    hep.cms.label(ax=ax, text="Work in Progress", data=False, com=13, fontsize=14)


def _save(fig, outdir, name, args):
    plot_tools.save_pdf_and_png(outdir, name, fig)
    output_tools.write_logfile(outdir, name, args=args, wd=REPO_DIR)
    plt.close(fig)


def plot_stack_projection(
    proj,
    xlabel,
    ylabel,
    note,
    outdir,
    name,
    args,
    proc_order,
    per_unit=False,
    logy=False,
    rlim=(0.80, 1.20),
):
    edges = np.asarray(proj["edges"], dtype=np.float64)
    data_y = np.asarray(proj["data"], dtype=np.float64)
    pred_tot = np.asarray(proj["pred"], dtype=np.float64)
    by_proc = proj["by_proc"]
    widths = np.diff(edges)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    scale = (1.0 / widths) if per_unit else np.ones_like(widths)

    active = [p for p in proc_order if p in by_proc and np.sum(by_proc[p]) >= 1.0]
    stacks = [np.asarray(by_proc[p], dtype=np.float64) * scale for p in active]
    colors = [PROC_COLORS[p] for p in active]
    labels = [f"{PROC_LABELS[p]} ({np.sum(by_proc[p]):,.0f})" for p in active]

    fig, (ax, rax) = plt.subplots(
        2,
        1,
        figsize=(7.6, 6.6),
        gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.06},
        sharex=True,
    )
    _cms_data(ax)

    bottom = np.zeros_like(data_y)
    for arr, col, lab in zip(stacks, colors, labels):
        ax.stairs(
            bottom + arr,
            edges,
            baseline=bottom,
            fill=True,
            color=col,
            alpha=0.88,
            label=lab,
        )
        bottom = bottom + arr
    ax.stairs(pred_tot * scale, edges, color="black", lw=1.2)

    y_err = np.sqrt(np.maximum(data_y, 0.0)) * scale
    ax.errorbar(
        ctrs,
        data_y * scale,
        yerr=y_err,
        fmt="o",
        color="black",
        ms=4.5,
        lw=1.2,
        label=f"Data ({np.sum(data_y):,.0f})",
        zorder=10,
    )

    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_xlim(edges[0], edges[-1])
    if logy:
        ax.set_yscale("log")
        min_comp = min(np.min(arr[arr > 0]) for arr in stacks if np.any(arr > 0))
        ymin = max(0.5, min_comp * 0.4)
        ymax = np.max(np.maximum(data_y, pred_tot) * scale) * 180.0
        ax.set_ylim(ymin, ymax)
    else:
        ymax = np.max((data_y + np.sqrt(np.maximum(data_y, 1.0))) * scale)
        ymax = max(ymax, np.max(pred_tot * scale))
        ax.set_ylim(0.0, ymax * 1.56)

    ax.legend(frameon=False, fontsize=9.8, loc="upper right", ncol=1)
    ax.text(
        0.025,
        0.94,
        note,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.6,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="0.82", alpha=0.92),
    )

    ratio = np.divide(
        data_y, pred_tot, out=np.full_like(data_y, np.nan), where=pred_tot > 0
    )
    rerr = np.divide(
        np.sqrt(np.maximum(data_y, 0.0)),
        pred_tot,
        out=np.zeros_like(data_y),
        where=pred_tot > 0,
    )
    rax.axhline(1.0, color="black", ls="--", lw=1.0)
    rax.errorbar(ctrs, ratio, yerr=rerr, fmt="o", color="black", ms=4.2, lw=1.2)
    rax.set_ylim(*rlim)
    rax.set_ylabel("Data / Pred.", fontsize=13)
    rax.set_xlabel(xlabel, fontsize=14)
    rax.grid(axis="y", ls=":", alpha=0.45)

    _save(fig, outdir, name, args)


def plot_pulls_comparison(ev, outdir, name, args):
    pA = ev["noTopNorm"]["pmap"]
    pB = ev["withTopNorm"]["pmap"]
    frozenA = {"CMS_Top", "CMS_Top_failHLT", "CMS_Top_failIso"}
    items = [
        ("topMuRTT", r"$t\bar{t}\;\mu_R$ (LHEScale)"),
        ("topMuFTT", r"$t\bar{t}\;\mu_F$ (LHEScale)"),
        ("topMuRST", r"Single $t\;\mu_R$ (LHEScale)"),
        ("topMuFST", r"Single $t\;\mu_F$ (LHEScale)"),
        ("topPSISRTT", r"$t\bar{t}$ PS ISR (raw)"),
        ("topPSISRST", r"Single $t$ PS ISR (raw)"),
        ("topPSFSR", r"Top PS FSR (raw, noisy)"),
        ("topBFrag", r"Top $b$-fragmentation ($r_b$)"),
        ("topPtNNLO", r"Top $p_{\mathrm{T}}$ NNLO"),
        ("CMS_Top", r"CMS_Top ($\pm 6\%$ incl.)"),
        ("CMS_Top_failHLT", r"CMS_Top_failHLT ($\pm 50\%$)"),
        ("CMS_Top_failIso", r"CMS_Top_failIso ($\pm 50\%$)"),
        ("CMS_Fake_OSSS_failHLT", r"$R_{\mathrm{OS/SS}}$ failHLT ($\pm 25\%$)"),
        ("CMS_Fake_OSSS_failIso", r"$R_{\mathrm{OS/SS}}$ failIso ($\pm 25\%$)"),
        ("CMS_Fake_OSSS_failID", r"$R_{\mathrm{OS/SS}}$ failID ($\pm 25\%$)"),
        ("CMS_VV", r"Diboson norm ($\pm 16\%$)"),
        ("lumi", r"Luminosity ($\pm 1.2\%$)"),
    ]
    y = np.arange(len(items))[::-1].astype(float)

    fig, ax = plt.subplots(figsize=(9.4, 8.2))
    _cms_data(ax)
    ax.axvspan(-1.0, 1.0, color="#DDEBF7", alpha=0.65, zorder=0)
    ax.axvspan(-2.0, 2.0, color="#EEF5FC", alpha=0.55, zorder=0)
    ax.axvline(0.0, color="black", ls="--", lw=1.0, zorder=1)
    ax.axvline(-1.0, color="0.65", ls=":", lw=0.8, zorder=1)
    ax.axvline(1.0, color="0.65", ls=":", lw=0.8, zorder=1)

    dy = 0.16
    for idx, (k, _) in enumerate(items):
        yi = y[idx]
        vB, eB = pB[k]
        ax.errorbar(
            vB,
            yi - dy,
            xerr=eB,
            fmt="s",
            color="#E42536",
            ms=5.5,
            lw=1.6,
            capsize=2.8,
            zorder=5,
            label="Fit B: Top theory + CMS_Top* floating" if idx == 0 else None,
        )
        if k not in frozenA:
            vA, eA = pA[k]
            ax.errorbar(
                vA,
                yi + dy,
                xerr=eA,
                fmt="o",
                color="#16A085",
                ms=5.8,
                lw=1.6,
                capsize=2.8,
                zorder=6,
                label=(
                    "Fit A: Top theory only (CMS_Top* frozen at 0)"
                    if idx == 0
                    else None
                ),
            )
            txt = f"A:{vA:+.2f}±{eA:.2f} | B:{vB:+.2f}±{eB:.2f}"
        else:
            ax.plot(
                0.0, yi + dy, marker="x", color="#16A085", ms=6.5, mew=1.8, zorder=6
            )
            txt = f"A: frozen(0) | B:{vB:+.2f}±{eB:.2f}"
        ax.text(
            6.85,
            yi,
            txt,
            va="center",
            ha="right",
            fontsize=8.8,
            family="monospace",
            color="0.15",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in items], fontsize=10.8)
    ax.set_xlim(-3.8, 7.05)
    ax.set_ylim(-0.8, len(items) + 1.8)
    ax.set_xlabel(r"Postfit pull $(\hat{\theta} - \theta_0)/\sigma_0$", fontsize=13.5)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.82",
        fontsize=9.8,
        loc="upper left",
    )
    ax.grid(axis="x", ls=":", alpha=0.35)

    _save(fig, outdir, name, args)


def plot_psweight_noise_audit(outdir, name, args):
    # Values directly measured from the full --maxFiles -1 Top HDF5 histograms
    systs = ["topPSFSR", "topPSISRTT", "topPSISRST", "topBFrag", "topQcdScaleTT"]
    labels = [
        r"PS FSR",
        r"$t\bar{t}$ PS ISR",
        r"ST PS ISR",
        r"$b$-frag ($r_b$)",
        r"$t\bar{t}\;\mu_R$",
    ]
    channels = [
        (
            "W Top nominal",
            [591.8, 16.8, 5.3, 168.7, 5350.2],
            [25.1, 2.4, 0.2, 141.7, 5334.4],
        ),
        (
            "OS NonpromptTop failHLT",
            [387.4, 11.6, 3.6, 25.7, 68.6],
            [29.6, 0.1, 0.01, 8.8, 60.9],
        ),
        (
            "SS NonpromptTop failHLT",
            [404.4, 12.5, 2.5, 22.0, 72.1],
            [20.6, 0.1, 0.01, 4.0, 64.7],
        ),
        (
            "OS Top nominal",
            [681.6, 23.4, 4.3, 38.1, 124.3],
            [15.7, 0.6, 0.2, 5.7, 110.7],
        ),
    ]

    x = np.arange(len(systs))
    w = 0.18
    colors = ["#5790FC", "#E42536", "#16A085", "#7A21DD"]

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    _cms_sim(ax)
    for ic, (ch_lbl, raw, proj) in enumerate(channels):
        ratios = [r / max(p, 1e-3) for r, p in zip(raw, proj)]
        # Cap display for ~0 projected ISR where raw noise dominates (>80x)
        ratios_disp = [min(val, 100.0) for val in ratios]
        bars = ax.bar(
            x + (ic - 1.5) * w,
            ratios_disp,
            width=w,
            color=colors[ic],
            alpha=0.88,
            label=ch_lbl,
        )
        for b, val in zip(bars, ratios):
            lbl = f"{val:.0f}x" if val < 95 else ">80x"
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() * 1.07,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=90,
                color="0.2",
            )

    ax.axhline(1.0, color="black", ls="--", lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(0.7, 320.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12.5)
    ax.set_ylabel(r"Raw / Projected self-$\chi^2$ (MC noise inflation)", fontsize=13.0)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="0.82",
        fontsize=10.2,
        loc="upper right",
    )
    ax.grid(axis="y", ls=":", alpha=0.45)

    _save(fig, outdir, name, args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    with open(EVAL_PKL, "rb") as fp:
        ev = pickle.load(fp)

    # 1. Pulls & constraints comparison (Fit A vs Fit B)
    plot_pulls_comparison(
        ev, args.outdir, "pulls_top_theory_noTopNorm_vs_withTopNorm", args
    )

    # 2-4. SS failHLT projections in Fit A (noTopNorm)
    chA = ev["noTopNorm"]["per_ch"]["ss_failHLT"]
    ex = chA["extra"]
    plot_stack_projection(
        chA["proj"]["pt"],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failHLT (Fit A, no CMS_Top*)\n1D $p_{{\\mathrm{{T}}}}$ $\\chi^2$ = {chA['proj']['pt']['chi2']:.1f}/9\n2D $(p_{{\\mathrm{{T}}}}, u_{{\\mathrm{{T}}}})$: {ex['pt_uT'][0]:.1f}/{ex['pt_uT'][1]} ($p$ = {ex['pt_uT'][2]*100:.1f}%)",
        args.outdir,
        "ss_failHLT_noTopNorm_pT",
        args,
        proc_order=["PhotonInduced", "TopVV", "Fake"],
        per_unit=True,
        rlim=(0.82, 1.18),
    )
    plot_stack_projection(
        chA["proj"]["recoUT_quantile"],
        r"Recoil $u_{\mathrm{T}}$ quantile",
        "Events / bin",
        f"SS failHLT (Fit A, no CMS_Top*)\n1D $u_{{\\mathrm{{T}}}}$ $\\chi^2$ = {chA['proj']['recoUT_quantile']['chi2']:.1f}/10\nMC $p$ (4320 bins) = {chA['p_mc']*100:.1f}%",
        args.outdir,
        "ss_failHLT_noTopNorm_uT",
        args,
        proc_order=["PhotonInduced", "TopVV", "Fake"],
        per_unit=False,
        rlim=(0.85, 1.15),
    )
    plot_stack_projection(
        chA["proj"]["eta"],
        r"Probe muon $\eta$",
        "Events / 0.1",
        f"SS failHLT (Fit A, deg<=2 $|\\eta|$ split)\n1D $\\eta$ $\\chi^2$ = {chA['proj']['eta']['chi2']:.1f}/48\n2D $(8\\eta,10u_{{\\mathrm{{T}}}})$: {ex['eta8_uT10'][0]:.1f}/{ex['eta8_uT10'][1]} ($p$ = {ex['eta8_uT10'][2]*100:.1f}%)",
        args.outdir,
        "ss_failHLT_noTopNorm_eta",
        args,
        proc_order=["PhotonInduced", "TopVV", "Fake"],
        per_unit=False,
        rlim=(0.75, 1.25),
    )

    # 5. OS failHLT pT projection in Fit A (noTopNorm)
    ch2A = ev["noTopNorm"]["per_ch"]["ch2"]
    fk = ch2A["proc_sums"].get("Fake", 0.0)
    fk_pct = 100.0 * fk / max(ch2A["data_sum"], 1.0)
    plot_stack_projection(
        ch2A["proj"]["pt"],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"OS failHLT (Fit A, no CMS_Top*)\n$2\\Delta\\mathrm{{NLL}}$ = {ch2A['d_tot']:.1f}/{ch2A['nd_adj']} ($p$ = {ch2A['p_asym']*100:.2f}%)\nAnalytic Fake = {fk:,.0f} ({fk_pct:.2f}%)",
        args.outdir,
        "os_failHLT_noTopNorm_pT",
        args,
        proc_order=["Fake", "PhotonInduced", "TopVV", "Z"],
        per_unit=True,
        logy=True,
        rlim=(0.94, 1.06),
    )

    # 6. PSWeight MC noise inflation diagnostic
    plot_psweight_noise_audit(args.outdir, "top_psweight_noise_audit", args)

    print(f"Published all 6 diagnostic figures to {args.outdir}")


if __name__ == "__main__":
    main()
