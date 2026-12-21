#!/usr/bin/env python3
"""Generate CMS diagnostic plots for the full 8-channel W+Z+SS in-situ efficiency fit
with analytic data-driven nonprompt backgrounds.

Publishes PDF + PNG + .log provenance to:
  /home/submit/david_w/public_html/CMS/WMass/261212_insitu_full_WZ_analyticFakes/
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
EVAL_PKL = os.path.join(SCRATCH, "insitu_full_fit_eval.pkl")
DEFAULT_OUTDIR = (
    "/home/submit/david_w/public_html/CMS/WMass/261212_insitu_full_WZ_analyticFakes"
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
    "TopVV": r"Top + Diboson (MC)",
    "PhotonInduced": r"$\gamma$-induced",
    "Fake": "Nonprompt (analytic)",
}


def _cms_data(ax):
    hep.cms.label(
        ax=ax, text="Work in Progress", data=True, lumi=16.8, com=13, fontsize=15
    )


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
    fake_label="Nonprompt (analytic)",
    top_label="Top + Diboson (MC)",
    per_unit=False,
    logy=False,
    rlim=(0.75, 1.25),
):
    edges = np.asarray(proj["edges"], dtype=np.float64)
    data_y = np.asarray(proj["data"], dtype=np.float64)
    pred_tot = np.asarray(proj["pred"], dtype=np.float64)
    by_proc = proj["by_proc"]
    widths = np.diff(edges)
    ctrs = 0.5 * (edges[:-1] + edges[1:])
    scale = (1.0 / widths) if per_unit else np.ones_like(widths)

    labels_map = dict(PROC_LABELS)
    labels_map["Fake"] = fake_label
    labels_map["TopVV"] = top_label

    active = [p for p in proc_order if p in by_proc and np.sum(by_proc[p]) >= 1.0]
    stacks = [np.asarray(by_proc[p], dtype=np.float64) * scale for p in active]
    colors = [PROC_COLORS[p] for p in active]
    labels = [f"{labels_map[p]} ({np.sum(by_proc[p]):,.0f})" for p in active]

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
        # Include smallest stacked component so background bands remain visible on log scale
        min_comp = min(np.min(arr[arr > 0]) for arr in stacks if np.any(arr > 0))
        ymin = max(0.5, min_comp * 0.4)
        ymax = np.max(np.maximum(data_y, pred_tot) * scale) * 45.0
        ax.set_ylim(ymin, ymax)
    else:
        ymax = np.max((data_y + np.sqrt(np.maximum(data_y, 1.0))) * scale)
        ymax = max(ymax, np.max(pred_tot * scale))
        ax.set_ylim(0.0, ymax * 1.48)

    ax.legend(frameon=False, fontsize=10.5, loc="upper right", ncol=1)
    ax.text(
        0.03,
        0.94,
        note,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.82", alpha=0.92),
    )

    # Ratio panel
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


def plot_pulls_summary(payload, outdir, name, args):
    p_map = payload["p_map"]
    items = [
        ("CMS_Fake_OSSS_failIso", r"$R_{\mathrm{OS/SS}}$ (failIso, $\pm 25\%$)"),
        ("CMS_Fake_OSSS_failHLT", r"$R_{\mathrm{OS/SS}}$ (failHLT, $\pm 25\%$)"),
        ("CMS_Fake_OSSS_failID", r"$R_{\mathrm{OS/SS}}$ (failID, $\pm 25\%$)"),
        ("CMS_Top_failIso", r"Nonprompt Top (failIso, $\pm 50\%$)"),
        ("CMS_Top_failHLT", r"Nonprompt Top (failHLT, $\pm 50\%$)"),
        ("CMS_Top", r"Top cross section ($\pm 6\%$)"),
        ("topPtNNLO", r"Top $p_{\mathrm{T}}$ NNLO reweighting"),
        ("CMS_VV", r"Diboson cross section ($\pm 16\%$)"),
        ("CMS_PhotonInducedQG", r"$\gamma$-induced $qg$"),
        ("CMS_PhotonInducedGG", r"$\gamma$-induced $\gamma\gamma$"),
        ("lumi", r"Luminosity ($\pm 1.2\%$)"),
        ("massShiftZ2p1MeV", r"$\Delta m_{\mathrm{Z}}$ (2.1 MeV units)"),
        ("pdfAlphaSSymAvg", r"$\alpha_s$ (sym. avg.)"),
        (
            "QCDscaleWinclusive_PtV0_13000helicity_0_SymAvg",
            r"Largest pull: $\mathrm{QCDscaleW}_{\mathrm{PtV0,hel0}}$",
        ),
    ]
    items = [(k, lbl) for k, lbl in items if k in p_map]
    vals = np.array([p_map[k][0] for k, _ in items])
    errs = np.array([p_map[k][1] for k, _ in items])
    labels = [lbl for _, lbl in items]
    y = np.arange(len(items))[::-1]

    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    _cms_data(ax)
    ax.axvspan(-1.0, 1.0, color="#DDEBF7", alpha=0.65, zorder=0)
    ax.axvspan(-2.0, 2.0, color="#EEF5FC", alpha=0.55, zorder=0)
    ax.axvline(0.0, color="black", ls="--", lw=1.0, zorder=1)
    ax.axvline(-1.0, color="0.65", ls=":", lw=0.8, zorder=1)
    ax.axvline(1.0, color="0.65", ls=":", lw=0.8, zorder=1)

    colors = []
    for k, _ in items:
        if "Fake_OSSS" in k:
            colors.append("#E42536")
        elif "Top" in k or "topPt" in k:
            colors.append("#16A085")
        elif "massShift" in k or "lumi" in k or "AlphaS" in k:
            colors.append("#5790FC")
        else:
            colors.append("#7A21DD")

    for yi, v, e, c in zip(y, vals, errs, colors):
        ax.errorbar(
            v, yi, xerr=e, fmt="o", color=c, ms=6.0, lw=1.8, capsize=3.0, zorder=5
        )
        ax.text(
            5.65,
            yi,
            f"{v:+.2f} ± {e:.2f}",
            va="center",
            ha="right",
            fontsize=10.0,
            family="monospace",
            color="0.15",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.0)
    ax.set_xlim(-4.4, 5.85)
    ax.set_xlabel(r"Postfit pull $(\hat{\theta} - \theta_0)/\sigma_0$", fontsize=13.5)
    ax.grid(axis="x", ls=":", alpha=0.35)

    _save(fig, outdir, name, args)


def plot_eff_c0_shifts(payload, pfx, cat_label, outdir, name, args):
    comp = payload["comp_old"].get(pfx)
    if not comp:
        return
    names = comp["names"]
    dv = comp["dv"]
    er = comp["er"]
    eta_ctrs = np.linspace(-2.35, 2.35, 48)

    # Check if split by charge (HLT, ID) or charge-integrated (Iso)
    has_charge = any("_qminus_" in n or "_qplus_" in n for n in names)
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    _cms_data(ax)
    ax.axhline(0.0, color="black", ls="--", lw=1.0)
    ax.axhspan(-1.0, 1.0, color="#EEF5FC", alpha=0.8, zorder=0)

    if has_charge:
        for qtag, qlab, col, mk in [
            ("qminus", r"$\mu^-$ ($c_0$ shift)", "#5790FC", "o"),
            ("qplus", r"$\mu^+$ ($c_0$ shift)", "#E42536", "s"),
        ]:
            vals = np.full(48, np.nan)
            for ie in range(48):
                cand = [
                    i
                    for i, n in enumerate(names)
                    if f"_eta{ie}_{qtag}_" in n
                    and ("_cPt0_cUt0" in n or n.endswith("_cPt0"))
                ]
                if cand:
                    vals[ie] = dv[cand[0]]
            ax.plot(eta_ctrs, vals, marker=mk, ms=4.5, lw=1.3, color=col, label=qlab)
    else:
        vals = np.full(48, np.nan)
        for ie in range(48):
            cand = [i for i, n in enumerate(names) if f"_eta{ie}_cPt0_cUt0" in n]
            if cand:
                vals[ie] = dv[cand[0]]
        ax.plot(
            eta_ctrs,
            vals,
            marker="o",
            ms=5.0,
            lw=1.5,
            color="#16A085",
            label=r"Charge-integrated ($c_0$ shift)",
        )

    c0_idx = comp["c0"]
    rms_c0 = float(np.sqrt(np.mean(dv[c0_idx] ** 2)))
    max_c0 = float(np.max(np.abs(dv[c0_idx])))
    er_c0 = float(np.mean(er[c0_idx]))

    ax.set_xlim(-2.4, 2.4)
    ylim = max(2.2, max_c0 * 1.45)
    ax.set_ylim(-ylim, ylim)
    ax.set_xlabel(r"Probe muon $\eta$", fontsize=14)
    ax.set_ylabel(
        r"$(\hat{\theta}_{\mathrm{new}} - \hat{\theta}_{\mathrm{old}}) / \sigma_{\mathrm{new}}$",
        fontsize=13.5,
    )
    ax.legend(frameon=False, fontsize=11.5, loc="upper right")
    ax.text(
        0.03,
        0.06,
        f"{cat_label} leading term ($c_0$) vs. 260909 baseline\nRMS = {rms_c0:.2f}$\\sigma$, max = {max_c0:.2f}$\\sigma$, mean $\\sigma_{{\\mathrm{{new}}}}/\\sigma_{{\\mathrm{{old}}}}$ = {er_c0:.2f}",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.82", alpha=0.92),
    )
    ax.grid(ls=":", alpha=0.4)
    _save(fig, outdir, name, args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--outdir", default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    with open(EVAL_PKL, "rb") as fp:
        payload = pickle.load(fp)

    per_ch = payload["per_ch"]

    # 1-3: SS failHLT (KeepTop 1q, 2D (3,4))
    ch = per_ch["ss_failHLT"]
    e2d = ch["extra_2d"]
    plot_stack_projection(
        ch["proj"]["pt"],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failHLT (KeepTop 1q, 2D ord (3,4))\n1D $p_{{\\mathrm{{T}}}}$ $\\chi^2$ = {ch['proj']['pt']['chi2']:.1f}/9\n2D $(p_{{\\mathrm{{T}}}}, u_{{\\mathrm{{T}}}})$: $\\chi^2$ = {e2d['pt_uT']['chi2']:.1f}/{e2d['pt_uT']['ndof']} ($p$ = {e2d['pt_uT']['p']*100:.1f}%)",
        args.outdir,
        "ss_failHLT_postfit_pT",
        args,
        proc_order=["PhotonInduced", "TopVV", "Fake"],
        fake_label="Non-Top nonprompt (analytic)",
        top_label="Top (prompt + nonprompt) + VV",
        per_unit=True,
        rlim=(0.82, 1.18),
    )
    plot_stack_projection(
        ch["proj"]["recoUT_quantile"],
        r"Recoil $u_{\mathrm{T}}$ quantile",
        "Events / bin",
        f"SS failHLT (KeepTop 1q, 2D ord (3,4))\n1D $u_{{\\mathrm{{T}}}}$ $\\chi^2$ = {ch['proj']['recoUT_quantile']['chi2']:.1f}/10\nMC $p$-value (full 4320 bins) = {ch['p_mc_adj']*100:.1f}%",
        args.outdir,
        "ss_failHLT_postfit_uT",
        args,
        proc_order=["PhotonInduced", "TopVV", "Fake"],
        fake_label="Non-Top nonprompt (analytic)",
        top_label="Top (prompt + nonprompt) + VV",
        per_unit=False,
        rlim=(0.85, 1.15),
    )
    plot_stack_projection(
        ch["proj"]["eta"],
        r"Probe muon $\eta$",
        "Events / 0.1",
        f"SS failHLT (KeepTop 1q, 48 $\\eta$ bins)\n1D $\\eta$ $\\chi^2$ = {ch['proj']['eta']['chi2']:.1f}/48\n$R_{{\\mathrm{{OS/SS}}}}$ pull = {payload['p_map']['CMS_Fake_OSSS_failHLT'][0]:+.2f} $\\pm$ {payload['p_map']['CMS_Fake_OSSS_failHLT'][1]:.2f}",
        args.outdir,
        "ss_failHLT_postfit_eta",
        args,
        proc_order=["PhotonInduced", "TopVV", "Fake"],
        fake_label="Non-Top nonprompt (analytic)",
        top_label="Top (prompt + nonprompt) + VV",
        per_unit=False,
        rlim=(0.75, 1.25),
    )

    # 4-5: SS failID (Unified 1q, 1D pT ord=1)
    ch = per_ch["ss_failID"]
    e2d = ch["extra_2d"]
    plot_stack_projection(
        ch["proj"]["pt"],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failID (Unified 1q, 1D $p_{{\\mathrm{{T}}}}$ ord 1)\n1D $p_{{\\mathrm{{T}}}}$ $\\chi^2$ = {e2d['pt17']['chi2']:.1f}/{e2d['pt17']['ndof']} ($p$ = {e2d['pt17']['p']*100:.1f}%)\n2D $(6\\eta\\times 9p_{{\\mathrm{{T}}}})$: $\\chi^2$ = {e2d['eta6_pt9']['chi2']:.1f}/{e2d['eta6_pt9']['ndof']} ($p$ = {e2d['eta6_pt9']['p']*100:.1f}%)",
        args.outdir,
        "ss_failID_postfit_pT",
        args,
        proc_order=["TopVV", "Fake"],
        fake_label="All nonprompt (analytic)",
        top_label="Prompt Top + VV",
        per_unit=True,
        rlim=(0.70, 1.30),
    )
    plot_stack_projection(
        ch["proj"]["eta"],
        r"Probe muon $\eta$",
        "Events / 0.1",
        f"SS failID (Unified 1q, 48 $\\eta$ bins)\nMC $p$-value (full 816 bins) = {ch['p_mc_adj']*100:.1f}%\n$R_{{\\mathrm{{OS/SS}}}}$ pull = {payload['p_map']['CMS_Fake_OSSS_failID'][0]:+.2f} $\\pm$ {payload['p_map']['CMS_Fake_OSSS_failID'][1]:.2f}",
        args.outdir,
        "ss_failID_postfit_eta",
        args,
        proc_order=["TopVV", "Fake"],
        fake_label="All nonprompt (analytic)",
        top_label="Prompt Top + VV",
        per_unit=False,
        rlim=(0.70, 1.30),
    )

    # 6-7: SS failIso (KeepTop 1q, 2D (1,2:2))
    ch = per_ch["ss_failIso"]
    e2d = ch["extra_2d"]
    plot_stack_projection(
        ch["proj"]["pt"],
        r"Probe muon $p_{\mathrm{T}}$ [GeV]",
        "Events / GeV",
        f"SS failIso (KeepTop 1q, 2D ord (1,2:2))\n1D $p_{{\\mathrm{{T}}}}$ dev = {ch['proj']['pt']['dev']:.1f}/9\n2D $(p_{{\\mathrm{{T}}}}, u_{{\\mathrm{{T}}}})$: dev = {e2d['pt_uT']['dev']:.1f}/{e2d['pt_uT']['ndof']} ($p$ = {e2d['pt_uT']['p']*100:.1f}%)",
        args.outdir,
        "ss_failIso_postfit_pT",
        args,
        proc_order=["TopVV", "Fake"],
        fake_label="Non-Top nonprompt (analytic)",
        top_label="Top (prompt + nonprompt) + VV",
        per_unit=True,
        rlim=(0.3, 1.7),
    )
    plot_stack_projection(
        ch["proj"]["recoUT_quantile"],
        r"Recoil $u_{\mathrm{T}}$ quantile",
        "Events / bin",
        f"SS failIso (KeepTop 1q, 8$\\eta\\times 9p_{{\\mathrm{{T}}}}\\times 7u_{{\\mathrm{{T}}}}$)\n1D $u_{{\\mathrm{{T}}}}$ dev = {ch['proj']['recoUT_quantile']['dev']:.1f}/7\nMC $p$-value (full 504 bins) = {ch['p_mc_adj']*100:.1f}%",
        args.outdir,
        "ss_failIso_postfit_uT",
        args,
        proc_order=["TopVV", "Fake"],
        fake_label="Non-Top nonprompt (analytic)",
        top_label="Top (prompt + nonprompt) + VV",
        per_unit=False,
        rlim=(0.3, 1.7),
    )

    # 8-10: OS fail channels postfit pT projections (showing Fake fraction + tight Data/Pred ratio)
    for ch_key, cat_name, out_name in [
        ("ch1", "OS failIso", "os_failIso_postfit_pT"),
        ("ch2", "OS failHLT", "os_failHLT_postfit_pT"),
        ("ch3", "OS failID", "os_failID_postfit_pT"),
    ]:
        ch = per_ch[ch_key]
        fk = ch["proc_sums"].get("Fake", 0.0)
        fk_pct = 100.0 * fk / max(ch["data_sum"], 1.0)
        plot_stack_projection(
            ch["proj"]["pt"],
            r"Probe muon $p_{\mathrm{T}}$ [GeV]",
            "Events / GeV",
            f"{cat_name} postfit (full 8-ch W+Z+SS)\n$2\\Delta\\mathrm{{NLL}}$ = {ch['d_tot']:.1f} / {ch['nd_adj']} ($p$ = {ch['p_asym_adj']*100:.1f}%)\nAnalytic Fake = {fk:,.0f} ({fk_pct:.2f}%)",
            args.outdir,
            out_name,
            args,
            proc_order=["Fake", "PhotonInduced", "TopVV", "Z"],
            per_unit=True,
            logy=True,
            rlim=(0.94, 1.06),
        )

    # 11: Key pulls & constraints summary
    plot_pulls_summary(payload, args.outdir, "pulls_key_nuisances", args)

    # 12-14: effInsitu c0 shifts vs 260909 baseline
    plot_eff_c0_shifts(
        payload,
        "effInsituID_",
        "effInsituID",
        args.outdir,
        "effInsitu_c0_shift_ID",
        args,
    )
    plot_eff_c0_shifts(
        payload,
        "effInsituHLT_",
        "effInsituHLT",
        args.outdir,
        "effInsitu_c0_shift_HLT",
        args,
    )
    plot_eff_c0_shifts(
        payload,
        "effInsituIso_",
        "effInsituIso",
        args.outdir,
        "effInsitu_c0_shift_Iso",
        args,
    )

    print(f"Published all figures to {args.outdir}")


if __name__ == "__main__":
    main()
