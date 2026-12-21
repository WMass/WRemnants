#!/usr/bin/env python3
"""Same-sign control region and nonprompt background study for the in-situ muon efficiency fit."""

import argparse
import os
import pickle

import h5py
import lz4.frame
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

from wremnants.utilities.styles import styles
from wums import ioutils, logging, output_tools, plot_tools

hep.style.use(hep.style.ROOT)
logger = logging.child_logger(__name__)

DEFAULT_BASE = "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/260818_inSituEfficiencies"
DEFAULT_EFFMC = "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/260721_inSituEfficiencies/insitu_effMC_Zmumu.pkl.lz4"
DEFAULT_OUT = os.path.expanduser(
    "~/public_html/CMS/WMass/261211_insitu_sameSign_backgrounds"
)

GROUPS = [
    "Zmumu",
    "Ztautau",
    "Diboson",
    "PhotonInduced",
    "Top",
    "Wmunu",
    "Wtaunu",
    "QCD",
]
NONPROMPT_GROUPS = ["Top", "Wmunu", "Wtaunu", "QCD"]
HNAMES = [
    "nominal",
    "failIso",
    "failHLT",
    "failID",
    "nominal_mll",
    "failIso_mll",
    "failHLT_mll",
    "failID_mll",
]


def group_of(k):
    if k.startswith("SingleMuon"):
        return "Data"
    if k.startswith("Zmumu"):
        return "Zmumu"
    if k.startswith("Ztautau"):
        return "Ztautau"
    if k.startswith("QCD"):
        return "QCD"
    if k.startswith("Wmunu"):
        return "Wmunu"
    if k.startswith("Wtaunu"):
        return "Wtaunu"
    if k.startswith("Top"):
        return "Top"
    if k.startswith("Diboson"):
        return "Diboson"
    if k.startswith("GG") or k.startswith("QG"):
        return "PhotonInduced"
    return k


def load_hists_from_h5(fn, hnames):
    res = {}
    with h5py.File(fn, "r") as h5:
        lumi = None
        raw = {}
        for k in h5.keys():
            if k == "meta_info":
                continue
            d = ioutils.pickle_load_h5py(h5[k])
            raw[k] = d
            if d["dataset"].get("is_data", False):
                lumi = d["lumi"]
        for k, d in raw.items():
            ds = d["dataset"]
            is_data = ds.get("is_data", False)
            xsec = ds.get("xsec", None)
            if is_data or xsec is None:
                scale = 1.0
            else:
                gen_filter_eff = d.get("gen_filter_eff", 1.0)
                scale = xsec * 1000.0 * lumi * gen_filter_eff / d["weight_sum"]
            g = group_of(k)
            res.setdefault(g, {})
            out = d["output"]
            for hn in hnames:
                if hn in out:
                    h = out[hn].get()
                    if scale != 1.0:
                        h = h * scale
                    res[g][hn] = res[g][hn] + h if hn in res[g] else h
    return res, lumi


def load_all(args):
    if args.cache and os.path.exists(args.cache):
        with open(args.cache, "rb") as f:
            data = pickle.load(f)
        lumi = 16.8
    else:
        files = {
            "ssplus": f"{args.baseDir}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_ssplus_noBasis.hdf5",
            "ssminus": f"{args.baseDir}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_ssminus_noBasis.hdf5",
            "os_qcd": f"{args.baseDir}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2qcd_noBasis.hdf5",
            "os_mll": f"{args.baseDir}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2mll_noBasis.hdf5",
        }
        data = {}
        lumi = 16.8
        for tag, fn in files.items():
            data[tag], lumi = load_hists_from_h5(fn, HNAMES)
        ss = {}
        for g in set(data["ssplus"].keys()) | set(data["ssminus"].keys()):
            ss[g] = {}
            for hn in HNAMES:
                h1 = data["ssplus"].get(g, {}).get(hn)
                h2 = data["ssminus"].get(g, {}).get(hn)
                if h1 is not None and h2 is not None:
                    ss[g][hn] = h1 + h2
                elif h1 is not None:
                    ss[g][hn] = h1
                elif h2 is not None:
                    ss[g][hn] = h2
        data["ss_all"] = ss

    iter0_fn = f"{args.baseDir}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter0_noBasis.hdf5"
    with h5py.File(iter0_fn, "r") as h5:
        lumi0 = ioutils.pickle_load_h5py(h5["SingleMuon_2016PostVFP"])["lumi"]
        d = ioutils.pickle_load_h5py(h5["Zmumu_2016PostVFP"])
        ds = d["dataset"]
        scale = (
            ds["xsec"] * 1000.0 * lumi0 * d.get("gen_filter_eff", 1.0) / d["weight_sum"]
        )
        iter0_z = {
            ch: d["output"][ch].get() * scale for ch in ["failIso", "failHLT", "failID"]
        }

    with lz4.frame.open(args.effMCFile, "rb") as f:
        effmc_z = pickle.load(f)

    return data, iter0_z, effmc_z, lumi


def get_sf_ratio(data, iter0_z, ch):
    v2 = data["os_qcd"]["Zmumu"][ch].values()
    v0 = iter0_z[ch].values()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(v0 > 0, v2 / v0, 1.0)
    return np.where((r > 0.2) & (r < 5.0), r, 1.0)


def rebin_1d(vals, vars_, edges, new_edges, abs_val=False):
    centers = 0.5 * (edges[:-1] + edges[1:])
    if abs_val:
        centers = np.abs(centers)
    out_v = np.zeros(len(new_edges) - 1)
    out_var = np.zeros(len(new_edges) - 1)
    for i in range(len(new_edges) - 1):
        lo, hi = new_edges[i], new_edges[i + 1]
        if i == len(new_edges) - 2:
            m = (centers >= lo) & (centers <= hi)
        else:
            m = (centers >= lo) & (centers < hi)
        out_v[i] = np.sum(vals[m])
        out_var[i] = np.sum(vars_[m])
    return out_v, out_var


def plot_ss_stack(
    outdir,
    name,
    args,
    edges,
    data_v,
    stack_dict,
    var_dict,
    xlabel,
    title_label,
    corrupted_tot=None,
    scaled_tot=None,
    scaled_label=None,
    logy=False,
    ratio_ylim=(0.35, 1.85),
    divide_width=False,
    lumi=16.8,
    wd=None,
):
    """CMS-style Data/MC stacked plot with lower ratio panel."""
    widths = np.diff(edges)
    norm = widths if divide_width else np.ones_like(widths)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Stack order: Prompt (Zmumu+Ztautau+Diboson+PhotonInduced) at bottom, then W, Top, QCD
    prompt_v = (
        stack_dict.get("Zmumu", np.zeros_like(data_v))
        + stack_dict.get("Ztautau", np.zeros_like(data_v))
        + stack_dict.get("Diboson", np.zeros_like(data_v))
        + stack_dict.get("PhotonInduced", np.zeros_like(data_v))
    )
    prompt_var = (
        var_dict.get("Zmumu", np.zeros_like(data_v))
        + var_dict.get("Ztautau", np.zeros_like(data_v))
        + var_dict.get("Diboson", np.zeros_like(data_v))
        + var_dict.get("PhotonInduced", np.zeros_like(data_v))
    )
    w_v = stack_dict.get("Wmunu", np.zeros_like(data_v)) + stack_dict.get(
        "Wtaunu", np.zeros_like(data_v)
    )
    w_var = var_dict.get("Wmunu", np.zeros_like(data_v)) + var_dict.get(
        "Wtaunu", np.zeros_like(data_v)
    )
    top_v = stack_dict.get("Top", np.zeros_like(data_v))
    top_var = var_dict.get("Top", np.zeros_like(data_v))
    qcd_v = stack_dict.get("QCD", np.zeros_like(data_v))
    qcd_var = var_dict.get("QCD", np.zeros_like(data_v))

    mc_noq = prompt_v + w_v + top_v
    mc_noq_var = prompt_var + w_var + top_var
    mc_wq = mc_noq + qcd_v
    mc_wq_var = mc_noq_var + qcd_var

    components = [
        (prompt_v, styles.process_colors["Zmumu"], r"Prompt (Z, VV, $\gamma$)"),
        (w_v, styles.process_colors["Wmunu"], styles.process_labels["W"]),
        (top_v, styles.process_colors["Top"], styles.process_labels["Top"]),
        (qcd_v, styles.process_colors["QCD"], styles.process_labels["QCD"]),
    ]

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8.2, 7.6),
        gridspec_kw={"height_ratios": [3.0, 1.3], "hspace": 0.06},
        sharex=True,
    )

    hep.cms.label(
        "Preliminary",
        data=True,
        lumi=f"{lumi:.1f}",
        com=13,
        ax=ax1,
        fontsize=17,
    )

    # Stacked histogram
    hep.histplot(
        [c[0] / norm for c in components],
        edges,
        stack=True,
        histtype="fill",
        color=[c[1] for c in components],
        label=[c[2] for c in components],
        edgecolor="black",
        linewidth=0.5,
        ax=ax1,
    )

    # MC stat uncertainty band on total (w/ QCD)
    mc_err = np.sqrt(np.maximum(mc_wq_var, 0.0)) / norm
    ax1.stairs(
        mc_wq / norm + mc_err,
        edges,
        baseline=np.maximum(mc_wq / norm - mc_err, 0.0),
        fill=True,
        color="gray",
        alpha=0.35,
        hatch="///",
        edgecolor="dimgray",
        linewidth=0.0,
        label="MC stat. unc. (w/ QCD)",
    )

    # Overlay MC without QCD
    hep.histplot(
        mc_noq / norm,
        edges,
        histtype="step",
        color="#1f77b4",
        linestyle="--",
        linewidth=2.0,
        label="MC without QCD",
        ax=ax1,
    )

    if corrupted_tot is not None:
        hep.histplot(
            corrupted_tot / norm,
            edges,
            histtype="step",
            color="#d62728",
            linestyle="-.",
            linewidth=2.0,
            label=r"MC w/ prompt $f_{\mathrm{fail}}$ bug",
            ax=ax1,
        )

    if scaled_tot is not None:
        hep.histplot(
            scaled_tot / norm,
            edges,
            histtype="step",
            color="#2ca02c",
            linestyle=":",
            linewidth=2.4,
            label=scaled_label or r"0.75$\times$(Top+W+QCD) + prompt",
            ax=ax1,
        )

    # Data points
    data_err = np.sqrt(np.maximum(data_v, 0.0))
    ax1.errorbar(
        centers,
        data_v / norm,
        yerr=data_err / norm,
        fmt="ko",
        markersize=5,
        linewidth=1.5,
        label="Data (SS)",
        zorder=10,
    )

    ax1.set_ylabel("Events / GeV" if divide_width else "Events", fontsize=17)
    if logy:
        ax1.set_yscale("log")
        ymax = max(np.max(mc_wq / norm), np.max(data_v / norm))
        ymin = max(0.5, np.min((mc_noq / norm)[mc_noq > 0]) * 0.25)
        ax1.set_ylim(ymin, ymax * 12.0)
    else:
        ymax = max(
            np.max((mc_wq + mc_err * norm) / norm), np.max((data_v + data_err) / norm)
        )
        if corrupted_tot is not None:
            ymax = max(ymax, np.max(corrupted_tot / norm))
        ax1.set_ylim(0.0, ymax * 1.58)

    ax1.text(
        0.03,
        0.95,
        title_label,
        transform=ax1.transAxes,
        fontsize=12.5,
        fontweight="bold",
        va="top",
        linespacing=1.25,
    )
    ax1.legend(
        loc="upper right", ncol=2, fontsize=10.5, frameon=False, columnspacing=1.0
    )

    # Ratio panel: Data / MC
    ax2.axhline(1.0, color="black", linestyle="-", linewidth=1.0)

    # Band for MC stat unc on MC (w/ QCD)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_err_wq = np.where(
            mc_wq > 0, np.sqrt(np.maximum(mc_wq_var, 0.0)) / mc_wq, 0.0
        )
        r_wq = np.where(mc_wq > 0, data_v / mc_wq, np.nan)
        r_wq_err = np.where(mc_wq > 0, data_err / mc_wq, np.nan)
        r_noq = np.where(mc_noq > 0, data_v / mc_noq, np.nan)
        r_noq_err = np.where(mc_noq > 0, data_err / mc_noq, np.nan)

    ax2.stairs(
        1.0 + rel_err_wq,
        edges,
        baseline=1.0 - rel_err_wq,
        fill=True,
        color="gray",
        alpha=0.30,
        linewidth=0.0,
    )

    ax2.errorbar(
        centers,
        r_wq,
        yerr=r_wq_err,
        fmt="ko",
        markersize=4.5,
        linewidth=1.3,
        label="Data / MC (w/ QCD)",
        zorder=10,
    )
    ax2.errorbar(
        centers,
        r_noq,
        yerr=r_noq_err,
        fmt="s",
        color="#1f77b4",
        markersize=4.2,
        linewidth=1.2,
        alpha=0.85,
        label="Data / MC (no QCD)",
        zorder=8,
    )

    if corrupted_tot is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            r_corr = np.where(corrupted_tot > 0, data_v / corrupted_tot, np.nan)
        ax2.plot(
            centers,
            r_corr,
            "^",
            color="#d62728",
            markersize=5.0,
            alpha=0.9,
            label=r"Data / MC (w/ SF bug)",
            zorder=9,
        )

    if scaled_tot is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            r_sc = np.where(scaled_tot > 0, data_v / scaled_tot, np.nan)
        ax2.plot(
            centers,
            r_sc,
            "D",
            color="#2ca02c",
            markersize=4.2,
            alpha=0.9,
            label="Data / 0.75-scaled",
            zorder=9,
        )

    ax2.set_ylabel("Data / MC", fontsize=16)
    ax2.set_xlabel(xlabel, fontsize=17)
    ax2.set_ylim(*ratio_ylim)
    ax2.set_xlim(edges[0], edges[-1])
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(
        loc="upper left",
        ncol=2,
        fontsize=9.5,
        frameon=True,
        framealpha=0.85,
        edgecolor="none",
    )

    plot_tools.save_pdf_and_png(outdir, name)
    output_tools.write_logfile(outdir, name, args=args, wd=wd)
    plt.close(fig)
    logger.info(f"Saved {name}")


def build_uncorrupted_ss(data, iter0_z):
    uncorr = {}
    for ch in ["failIso", "failHLT", "failID"]:
        ratio = get_sf_ratio(data, iter0_z, ch)
        uncorr[ch] = {}
        for g in ["Data"] + GROUPS:
            h = data["ss_all"][g][ch].copy()
            if g in NONPROMPT_GROUPS:
                h.view().value = h.view().value / ratio
                h.view().variance = h.view().variance / (ratio**2)
            uncorr[ch][g] = h
    return uncorr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseDir", default=DEFAULT_BASE)
    parser.add_argument("--effMCFile", default=DEFAULT_EFFMC)
    parser.add_argument(
        "--cache",
        default="/home/submit/david_w/.gemini/antigravity-cli/brain/4df9df7c-7230-4b02-99ac-d01251da7113/scratch/insitu_ss_os_cache.pkl",
    )
    parser.add_argument("-o", "--outpath", default=DEFAULT_OUT)
    args = parser.parse_args()

    os.makedirs(args.outpath, exist_ok=True)
    wd = os.path.dirname(os.path.abspath(__file__))

    data, iter0_z, effmc_z, lumi = load_all(args)
    uncorr_ss = build_uncorrupted_ss(data, iter0_z)

    pt_rebin = np.array([26, 28, 30, 32, 35, 38, 42, 45, 50, 65], dtype=float)
    eta_rebin = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4], dtype=float)
    mll_rebin = np.array([60, 70, 80, 86, 96, 105, 120], dtype=float)

    # 1 & 2. SS failHLT and failID vs |eta| (showing prompt-SF bug vs uncorrupted!)
    for ch, rlim in [("failHLT", (0.25, 2.25)), ("failID", (0.20, 2.25))]:
        edges_raw = uncorr_ss[ch]["Data"].project("eta").axes[0].edges
        d_v, _ = rebin_1d(
            uncorr_ss[ch]["Data"].project("eta").values(),
            uncorr_ss[ch]["Data"].project("eta").variances(),
            edges_raw,
            eta_rebin,
            abs_val=True,
        )
        s_dict, v_dict = {}, {}
        corr_tot = np.zeros_like(d_v)
        for g in GROUPS:
            h_u = uncorr_ss[ch][g].project("eta")
            s_dict[g], v_dict[g] = rebin_1d(
                h_u.values(), h_u.variances(), edges_raw, eta_rebin, abs_val=True
            )
            h_c = data["ss_all"][g][ch].project("eta")
            cv, _ = rebin_1d(
                h_c.values(), h_c.variances(), edges_raw, eta_rebin, abs_val=True
            )
            corr_tot += cv
        plot_ss_stack(
            args.outpath,
            f"ss_{ch}_eta",
            args,
            eta_rebin,
            d_v,
            s_dict,
            v_dict,
            xlabel=r"Probe $|\eta|$",
            title_label=f"Same-sign {ch}\n(prompt $f_{{\\mathrm{{fail}}}}$ removed)",
            corrupted_tot=corr_tot,
            ratio_ylim=rlim,
            lumi=lumi,
            wd=wd,
        )

    # 3, 6, 7. SS failHLT, failID, failIso vs probe pt
    for ch, sc_fac, rlim in [
        ("failHLT", 0.75, (0.45, 2.15)),
        ("failID", 0.90, (0.45, 2.25)),
        ("failIso", 0.60, (0.20, 3.10)),
    ]:
        edges_raw = uncorr_ss[ch]["Data"].project("pt").axes[0].edges
        d_v, _ = rebin_1d(
            uncorr_ss[ch]["Data"].project("pt").values(),
            uncorr_ss[ch]["Data"].project("pt").variances(),
            edges_raw,
            pt_rebin,
        )
        s_dict, v_dict = {}, {}
        for g in GROUPS:
            h_u = uncorr_ss[ch][g].project("pt")
            s_dict[g], v_dict[g] = rebin_1d(
                h_u.values(), h_u.variances(), edges_raw, pt_rebin
            )
        prompt_v = sum(
            s_dict[g] for g in ["Zmumu", "Ztautau", "Diboson", "PhotonInduced"]
        )
        np_v = sum(s_dict[g] for g in NONPROMPT_GROUPS)
        scaled_tot = prompt_v + sc_fac * np_v if ch == "failHLT" else None
        plot_ss_stack(
            args.outpath,
            f"ss_{ch}_pt",
            args,
            pt_rebin,
            d_v,
            s_dict,
            v_dict,
            xlabel=r"Probe $p_{\mathrm{T}}$ (GeV)",
            title_label=f"Same-sign {ch}\n(prompt $f_{{\\mathrm{{fail}}}}$ removed)",
            scaled_tot=scaled_tot,
            scaled_label=r"0.75$\times$(Top+W+QCD) + prompt",
            divide_width=True,
            ratio_ylim=rlim,
            lumi=lumi,
            wd=wd,
        )

    # 4 & 7b. SS failHLT and failIso vs recoUT_quantile
    for ch, sc_fac, rlim in [
        ("failHLT", 0.75, (0.45, 2.15)),
        ("failIso", None, (0.15, 3.20)),
    ]:
        edges_q = uncorr_ss[ch]["Data"].project("recoUT_quantile").axes[0].edges
        d_v = uncorr_ss[ch]["Data"].project("recoUT_quantile").values()
        s_dict = {
            g: uncorr_ss[ch][g].project("recoUT_quantile").values() for g in GROUPS
        }
        v_dict = {
            g: uncorr_ss[ch][g].project("recoUT_quantile").variances() for g in GROUPS
        }
        prompt_v = sum(
            s_dict[g] for g in ["Zmumu", "Ztautau", "Diboson", "PhotonInduced"]
        )
        np_v = sum(s_dict[g] for g in NONPROMPT_GROUPS)
        scaled_tot = prompt_v + sc_fac * np_v if sc_fac is not None else None
        plot_ss_stack(
            args.outpath,
            f"ss_{ch}_recoUT_quantile",
            args,
            edges_q,
            d_v,
            s_dict,
            v_dict,
            xlabel=r"Probe $u_{\mathrm{T}}$ quantile",
            title_label=f"Same-sign {ch}\n(prompt $f_{{\\mathrm{{fail}}}}$ removed)",
            scaled_tot=scaled_tot,
            scaled_label=r"0.75$\times$(Top+W+QCD) + prompt",
            ratio_ylim=rlim,
            lumi=lumi,
            wd=wd,
        )

    # 5 & 8. SS failHLT_mll (approx div 1.15) and SS nominal_mll
    for ch, sf_div, rlim in [
        ("failHLT_mll", 1.15, (0.45, 1.95)),
        ("nominal_mll", 1.0, (0.40, 2.40)),
    ]:
        edges_raw = data["ss_all"]["Data"][ch].axes[0].edges
        d_v, _ = rebin_1d(
            data["ss_all"]["Data"][ch].values(),
            data["ss_all"]["Data"][ch].variances(),
            edges_raw,
            mll_rebin,
        )
        s_dict, v_dict = {}, {}
        for g in GROUPS:
            h = data["ss_all"][g][ch]
            vals = h.values() / (sf_div if g in NONPROMPT_GROUPS else 1.0)
            vars_ = h.variances() / ((sf_div**2) if g in NONPROMPT_GROUPS else 1.0)
            s_dict[g], v_dict[g] = rebin_1d(vals, vars_, edges_raw, mll_rebin)
        prompt_v = sum(
            s_dict[g] for g in ["Zmumu", "Ztautau", "Diboson", "PhotonInduced"]
        )
        np_v = sum(s_dict[g] for g in NONPROMPT_GROUPS)
        scaled_tot = prompt_v + 0.75 * np_v if ch == "failHLT_mll" else None
        plot_ss_stack(
            args.outpath,
            f"ss_{ch}",
            args,
            mll_rebin,
            d_v,
            s_dict,
            v_dict,
            xlabel=r"$m_{\mu\mu}$ (GeV)",
            title_label=f"Same-sign {ch.replace('_mll', '')}",
            scaled_tot=scaled_tot,
            scaled_label=r"0.75$\times$(Top+W+QCD) + prompt",
            divide_width=True,
            ratio_ylim=rlim,
            lumi=lumi,
            wd=wd,
        )

    # 9. OS nonprompt background fraction vs probe pt ([60,120] vs [80,100]) for failHLT and failID
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    hep.cms.label(
        "Preliminary", data=True, lumi=f"{lumi:.1f}", com=13, ax=ax, fontsize=17
    )
    pt_edges = data["os_mll"]["Data"]["failHLT"].axes[1].edges
    pt_c = 0.5 * (pt_edges[:-1] + pt_edges[1:])

    for ch, color, label_base in [
        ("failHLT", "#e42536", "failHLT"),
        ("failID", "#5790fc", "failID"),
        ("failIso", "#2ca02c", "failIso"),
    ]:
        ratio = get_sf_ratio(data, iter0_z, ch)
        r_mll = ratio[..., np.newaxis]
        h_d = data["os_mll"]["Data"][ch].values()
        wt = (
            data["os_mll"]["Top"][ch].values()
            + data["os_mll"]["Wmunu"][ch].values()
            + data["os_mll"]["Wtaunu"][ch].values()
        ) / r_mll
        sum_ax = tuple(i for i in range(h_d.ndim - 1) if i != 1)
        d_60 = np.sum(h_d, axis=sum_ax + (h_d.ndim - 1,))
        d_80 = np.sum(h_d[..., 1], axis=sum_ax)
        wt_60 = np.sum(wt, axis=sum_ax + (h_d.ndim - 1,))
        wt_80 = np.sum(wt[..., 1], axis=sum_ax)
        q_60 = np.sum(data["os_qcd"]["QCD"][ch].values() / ratio, axis=sum_ax)
        ret = np.where(wt_60 > 0, wt_80 / wt_60, 0.32)
        q_80 = q_60 * ret

        f_60 = 100.0 * (0.75 * wt_60 + 0.75 * q_60) / d_60
        f_80 = 100.0 * (0.75 * wt_80 + 0.75 * q_80) / d_80
        ax.step(
            pt_edges,
            np.r_[f_60, f_60[-1]],
            where="post",
            color=color,
            linewidth=2.2,
            linestyle="-",
            label=f"{label_base}: $m_{{\\mu\\mu}} \\in [60, 120]$ GeV",
        )
        ax.step(
            pt_edges,
            np.r_[f_80, f_80[-1]],
            where="post",
            color=color,
            linewidth=2.0,
            linestyle="--",
            label=f"{label_base}: $m_{{\\mu\\mu}} \\in [80, 100]$ GeV",
        )

    ax.set_xlabel(r"Probe $p_{\mathrm{T}}$ (GeV)", fontsize=17)
    ax.set_ylabel(
        r"OS nonprompt fraction $0.75\times(\mathrm{Top+W+QCD})$ (%)", fontsize=15
    )
    ax.set_xlim(26, 65)
    ax.set_ylim(0.05, 25.0)
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", ncol=1, fontsize=11.5, frameon=False)
    plot_tools.save_pdf_and_png(args.outpath, "os_nonprompt_fraction_pt")
    output_tools.write_logfile(
        args.outpath, "os_nonprompt_fraction_pt", args=args, wd=wd
    )
    plt.close(fig)
    logger.info("Saved os_nonprompt_fraction_pt")

    # 10. Propagated relative trigger efficiency bias |Delta eff_HLT / eff_HLT| vs pt
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    hep.cms.label(
        "Preliminary", data=True, lumi=f"{lumi:.1f}", com=13, ax=ax, fontsize=17
    )
    ratio = get_sf_ratio(data, iter0_z, "failHLT")
    r_mll = ratio[..., np.newaxis]
    one_minus_eff = 1.0 - np.nanmean(
        effmc_z["Zmumu"]["effMC"]["trigger"].values(), axis=(0, 2, 3)
    )

    d_all = data["os_mll"]["Data"]["failHLT"].values()
    wt_all = (
        data["os_mll"]["Top"]["failHLT"].values()
        + data["os_mll"]["Wmunu"]["failHLT"].values()
        + data["os_mll"]["Wtaunu"]["failHLT"].values()
    ) / r_mll
    wt_corrupt = (
        data["os_mll"]["Top"]["failHLT"].values()
        + data["os_mll"]["Wmunu"]["failHLT"].values()
        + data["os_mll"]["Wtaunu"]["failHLT"].values()
    )
    q_all = data["os_qcd"]["QCD"]["failHLT"].values() / ratio

    # Inclusive over uT
    d_60 = np.sum(d_all, axis=(0, 2, 3, 4))
    d_80 = np.sum(d_all[..., 1], axis=(0, 2, 3))
    wt_60 = np.sum(wt_all, axis=(0, 2, 3, 4))
    wt_80 = np.sum(wt_all[..., 1], axis=(0, 2, 3))
    bug_60 = np.sum(wt_corrupt, axis=(0, 2, 3, 4)) - wt_60
    q_60 = np.sum(q_all, axis=(0, 2, 3))
    ret = np.where(wt_60 > 0, wt_80 / wt_60, 0.31)
    q_80 = q_60 * ret

    curves = [
        (
            1e4 * one_minus_eff * (0.7 * q_60 / d_60),
            "#964a8b",
            "-",
            r"Omitted $0.7\times$QCD ($m_{\mu\mu} \in [60, 120]$ GeV)",
        ),
        (
            1e4 * one_minus_eff * (0.7 * q_80 / d_80),
            "#964a8b",
            "--",
            r"Omitted $0.7\times$QCD ($m_{\mu\mu} \in [80, 100]$ GeV)",
        ),
        (
            1e4 * one_minus_eff * (0.3 * wt_60 / d_60),
            "#e42536",
            "-",
            r"30% unc. on Top+W ($m_{\mu\mu} \in [60, 120]$ GeV)",
        ),
        (
            1e4 * one_minus_eff * (0.3 * wt_80 / d_80),
            "#e42536",
            "--",
            r"30% unc. on Top+W ($m_{\mu\mu} \in [80, 100]$ GeV)",
        ),
        (
            1e4 * one_minus_eff * (bug_60 / d_60),
            "#5790fc",
            ":",
            r"Prompt $f_{\mathrm{fail}}$ bug on Top+W ($[60, 120]$ GeV)",
        ),
    ]
    for y, col, ls, lbl in curves:
        ax.step(
            pt_edges,
            np.r_[y, y[-1]],
            where="post",
            color=col,
            linestyle=ls,
            linewidth=2.2,
            label=lbl,
        )

    ax.axhline(
        1.0,
        color="gray",
        linestyle="-.",
        linewidth=1.2,
        alpha=0.8,
        label=r"$10^{-4}$ reference",
    )
    ax.set_xlabel(r"Probe $p_{\mathrm{T}}$ (GeV)", fontsize=17)
    ax.set_ylabel(
        r"$|\Delta\varepsilon_{\mathrm{HLT}} / \varepsilon_{\mathrm{HLT}}|\;\;[\times 10^{-4}]$",
        fontsize=16,
    )
    ax.set_xlim(26, 65)
    ax.set_ylim(0, 62)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=11.5, frameon=False)
    plot_tools.save_pdf_and_png(args.outpath, "eff_bias_failHLT_pt")
    output_tools.write_logfile(args.outpath, "eff_bias_failHLT_pt", args=args, wd=wd)
    plt.close(fig)
    logger.info("Saved eff_bias_failHLT_pt")


if __name__ == "__main__":
    main()
