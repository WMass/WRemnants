"""Plot shape, binning and closure diagnostics for the dimuon mass study.

All data/MC stacks are made by rabbit_study.py via rabbit_plot_hists.py.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import pandas as pd
from inputs import FAIL, VARIABLE
from massfit import Shape, indices, merge
from matplotlib import ticker
from prepare import BASE
from response import DETECTOR
from scipy.stats import chi2

from wremnants.utilities.styles.styles import process_colors
from wums import logging, output_tools, plot_tools

hep.style.use(hep.style.ROOT)
logger = logging.child_logger(__name__)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LABELS = ("Exponential", "Log-quadratic", "Log-cubic")
COLORS = ("#E42536", "#DB8F00", process_colors["Fake"])
CATEGORIES = {k: c for k, c in zip(FAIL, ("#2264BE", "#C75518", "#964A8B"))}
STYLES = ("--", ":", "-")
MASS = r"$m_{\mu\mu}$ (GeV)"


def banner(ax, right, kind="Work in progress"):
    hep.cms.label(kind, data=True, ax=ax, loc=0, fontsize=16, rlabel="")
    right.text(
        1,
        1.016,
        r"16.81 fb$^{-1}$ (13 TeV)",
        transform=right.transAxes,
        va="bottom",
        ha="right",
        fontsize=16,
    )


def get_plot(data, cat, sign, order, name, tails=False, binning="variable"):
    key = f"{cat}_{sign}_{binning}_{order}_{'tails' if tails else 'all'}_base__{name}"
    return data[key]


def ss_density(base):
    """Plot the residual in events/GeV with physical horizontal error bars."""
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.4), sharex=True, gridspec_kw=dict(wspace=0.22)
    )
    with np.load(base / "spectra.npz") as f:
        for ax, cat in zip(axes, FAIL):

            def get(name, order=1):
                return get_plot(f, cat, "SS", order, name)

            edges = get("edges")
            w = np.diff(edges)
            y = get("data")
            mc = get("prompt_mc").sum(axis=0)
            var = get("variance").sum(axis=0)
            lo = 0.5 * chi2.ppf(0.158655, 2 * np.maximum(1, y)) * (y > 0)
            hi = 0.5 * chi2.ppf(0.841345, 2 * (y + 1))
            yerr = np.sqrt(np.array([y - lo, hi - y]) ** 2 + var) / w
            dense = np.linspace(edges[0], edges[-1], 601)
            for k in (1, 2, 3):
                x = get("values", k)
                p = Shape(dense, k).evaluate(x[1 : k + 1])[0]
                ax.plot(
                    (dense[1:] + dense[:-1]) / 2,
                    x[0] * p / np.diff(dense),
                    color=COLORS[k - 1],
                    ls=STYLES[k - 1],
                    lw=2.5,
                    label=LABELS[k - 1],
                )
            ax.errorbar(
                edges[:-1] + w / 2,
                (y - mc) / w,
                xerr=w / 2,
                yerr=yerr,
                color=process_colors["Data"],
                fmt="o",
                markersize=4.5,
                lw=1.2,
                label="SS data minus prompt MC",
            )
            ax.text(
                0.95,
                0.93,
                cat,
                fontsize=19,
                transform=ax.transAxes,
                ha="right",
                va="top",
            )
            ax.set_ylim(min(0, np.min((y - mc) / w - yerr[0])), ax.get_ylim()[1] * 1.12)
            ax.set_xlim(60, 120)
            ax.set_xlabel(MASS, fontsize=18)
            ax.tick_params(labelsize=15)
    axes[0].set_ylabel("Events / GeV", fontsize=18)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        fontsize=16,
        bbox_to_anchor=(0.5, -0.18),
    )
    banner(axes[0], axes[-1])
    return fig


def yields(base):
    fit = pd.read_csv(base / "fits.csv")
    fit = fit[
        (fit.variant == "base") & (fit.sign == "OS") & (fit.binning == "variable")
    ]
    bench = pd.read_csv(base / "by_pt.csv")
    bench = bench[(bench.pt_low == 26) & (bench.pt_high == 65)].set_index("category")
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.8), sharey=True, gridspec_kw=dict(wspace=0.14)
    )
    cases = [(tails, k) for tails in (False, True) for k in (1, 2, 3)]
    positions = np.array([6, 5, 4, 2, 1, 0])
    for cat, ax in zip(FAIL, axes):
        ax.axhspan(-0.55, 2.55, fc="#F0F2F5", zorder=0)
        nominal = bench.loc[cat, "direct"]
        ax.axvline(
            nominal, c="black", lw=1.5, ls=(0, (4, 3)), label="Direct SS transfer"
        )
        xmax = nominal
        for y, (tails, order) in zip(positions, cases):
            row = fit[
                (fit.category == cat) & (fit.tails == tails) & (fit.order == order)
            ].iloc[0]
            b = row.yield_np
            ax.errorbar(
                b,
                y,
                xerr=[[max(0, b - row.lo)], [max(0, row.hi - b)]],
                fmt="o",
                mfc="white" if tails else COLORS[order - 1],
                color=COLORS[order - 1],
                mew=2,
                markersize=7,
                lw=2.2,
                capsize=4,
            )
            xmax = max(xmax, row.hi)
        ax.set_xlim(-0.03 * xmax, 1.08 * xmax)
        ax.set_ylim(-0.6, 7.5)
        ax.text(
            0.95,
            0.95,
            cat,
            ha="right",
            va="top",
            fontsize=19,
            transform=ax.transAxes,
            bbox=dict(facecolor="white", alpha=0.9, edgecolor="none", pad=2),
        )
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel("Nonprompt events", fontsize=17)
        ax.tick_params(labelsize=15)
        ax.yaxis.set_minor_locator(ticker.NullLocator())
    axes[0].set_yticks(
        positions, [LABELS[o - 1] + (" (tails)" if t else " (full)") for t, o in cases]
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        fontsize=16,
        bbox_to_anchor=(0.5, -0.16),
    )
    banner(axes[0], axes[-1])
    return fig


def occupancy(base):
    df = pd.read_csv(base / "occupancy.csv")
    df = df[(df.grid == "native") & (df.sign == "OS")]
    rows = [
        ("fine", "0.5 GeV"),
        ("uniform2", "2 GeV"),
        ("variable", "Variable, 18"),
        ("anchored18", "Anchored quantiles, 18"),
        ("coarse", "Variable, 9"),
        ("quantile9", "Quantiles, 9"),
        ("anchored9", "Anchored quantiles, 9"),
        ("uniform10", "10 GeV"),
        ("three", "20 GeV"),
    ]
    names, labels = zip(*rows)
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(
        1, 2, figsize=(13.5, 7.5), sharey=True, gridspec_kw=dict(wspace=0.1)
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(labelsize=15)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, len(y) - 0.4)
        ax.yaxis.set_minor_locator(ticker.NullLocator())
    for i, (cat, color) in enumerate(CATEGORIES.items()):
        sub = df[df.category == cat].set_index("binning").loc[list(names)]
        size = sub.expected_rel_error
        ypos = y + (1 - i) * 0.2
        for ax, v in zip(axes, [100 * sub.frac_zero, size / size.loc["fine"]]):
            ax.scatter(v, ypos, label=cat, color=color, marker=("o", "s", "^")[i], s=66)
    axes[0].set_xlim(-2, 102)
    axes[0].set_yticks(y, labels)
    axes[0].set_xlabel("Empty OS bins (%)", fontsize=17)
    axes[1].axvline(1.0, lw=1.4, color="black", linestyle="--", zorder=0)
    axes[1].set_xlabel(
        r"Expected $\sigma(B)$ / $\sigma(B)_{0.5\ \mathrm{GeV}}$", fontsize=17
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        fontsize=16,
        bbox_to_anchor=(0.5, -0.10),
    )
    banner(axes[0], axes[-1])
    return fig


def mass_cuts(base):
    cuts = json.loads((base / "edges.json").read_text())
    fig, ax = plt.subplots(figsize=(11, 6))
    y, labels = [], []
    for k, cat in enumerate(FAIL):
        for j, (name, desc) in enumerate(
            [("quantile9", "Quantiles"), ("anchored9", "Anchored")]
        ):
            edges = np.asarray(cuts[f"{cat}_OS_{name}"])
            yc = 7 - 3 * k - j
            y.append(yc)
            labels.append(f"{cat}   {desc}")
            ax.barh(
                yc,
                np.diff(edges),
                left=edges[:-1],
                height=0.78,
                edgecolor="white",
                lw=1.2,
                color=CATEGORIES[cat],
                alpha=0.78,
            )
            ax.vlines(edges, yc - 0.39, yc + 0.39, lw=1.0, color="#282828")
    for x in (80, 100):
        ax.axvline(x, ls="--", color="black", zorder=0, lw=1.8)
    ax.set_yticks(y, labels)
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel(MASS, fontsize=19)
    ax.set_xlim(59, 121)
    ax.tick_params(labelsize=15)
    banner(ax, ax)
    return fig


def recoil(base):
    """Map median support and measured SS fractions at fixed probe pT and uT."""
    with np.load(base / "geometry.npz") as f:
        bound = f["failHLT_bound"]
        pt = f["failHLT_pt"]
        ss = f["failHLT_counts"][..., 1].sum(axis=(0, 3))
    total = ss.sum(axis=-1)
    low = np.divide(
        100 * ss[:, :, 0], total, out=np.full_like(total, np.nan), where=total > 0
    )
    floor = np.maximum(60.0, np.median(bound, axis=(0, 3)))
    nt = floor.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw=dict(wspace=0.28))
    for i, (ax, data, lim, title) in enumerate(
        zip(
            axes,
            (floor, low),
            ((60, 95), (0, 100)),
            ("Median lower mass bound (GeV)", "SS events below 80 GeV (%)"),
        )
    ):
        # Unit spacing shows the discrete probe cells, with their physical
        # pT edges as tick labels. A grey box means no SS observations.
        ax.set_facecolor("#cccccc")
        img = ax.imshow(
            data.T,
            origin="lower",
            vmin=lim[0],
            vmax=lim[1],
            cmap="viridis",
            interpolation="nearest",
            aspect="auto",
        )
        ax.set_xticks(np.arange(len(pt)) - 0.5, [f"{p:g}" for p in pt], rotation=65)
        ax.set_yticks(np.arange(nt + 1) - 0.5, [f"{q/nt:.1f}" for q in range(nt + 1)])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.tick_params(labelsize=14, direction="out", top=False, right=False)
        ax.set_xlabel(r"Probe $p_\mathrm{T}$ bin (GeV)", fontsize=18)
        if not i:
            ax.set_ylabel(r"Reconstructed $u_\mathrm{T}$ quantile", fontsize=17)
        cb = fig.colorbar(img, ax=ax, orientation="horizontal", pad=0.27, fraction=0.07)
        cb.set_label(title, fontsize=17)
        cb.ax.tick_params(labelsize=14)
        cb.ax.xaxis.set_minor_locator(ticker.NullLocator())
    banner(axes[0], axes[-1])
    axes[0].text(
        1.14,
        1.016,
        "failHLT",
        transform=axes[0].transAxes,
        va="bottom",
        ha="center",
        fontsize=17,
    )
    return fig


def prompt_check(base):
    df = pd.read_csv(base / "projection.csv")
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.4), sharex=True, gridspec_kw=dict(wspace=0.28)
    )
    for i, (ax, cat) in enumerate(zip(axes, FAIL)):
        ax.axhline(0.0, color="black", ls="--", lw=1.3, zorder=0)
        ax.axvspan(75, 84, color="#E42536", alpha=0.075, zorder=0)
        for level, color, marker, label in [
            ("inclusive", "black", "o", "One Z normalization"),
            (
                "native",
                process_colors["Zmumu"],
                "s",
                "One Z normalization per probe cell",
            ),
        ]:
            rows = df[(df.grid == level) & (df.category == cat)].set_index(
                ["left", "right"]
            )
            rows = rows.loc[list(zip(VARIABLE[:-1], VARIABLE[1:]))]
            w = np.diff(VARIABLE)
            ax.errorbar(
                VARIABLE[:-1] + 0.5 * w,
                rows.residual / w,
                xerr=w / 2,
                yerr=rows.error / w,
                marker=marker,
                color=color,
                markersize=4.7,
                linestyle="none",
                lw=1.35,
                label=label,
                mfc="white" if level == "native" else color,
            )
        ax.tick_params(labelsize=14)
        ax.set_xlim(60, 120)
        ax.set_xlabel(MASS, fontsize=18)
        ax.text(
            0.96, 0.95, cat, va="top", ha="right", fontsize=19, transform=ax.transAxes
        )
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.12 * (high - low))
    axes[0].set_ylabel("OS data minus prompt / GeV", fontsize=17)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        fontsize=16,
        bbox_to_anchor=(0.5, -0.18),
    )
    banner(axes[0], axes[-1])
    return fig


def photon_check(base):
    """Compare associated-photon fractions without subtracting backgrounds."""
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.4), sharex=True, gridspec_kw=dict(wspace=0.22)
    )
    with np.load(base / "response.npz") as f:
        idx = indices(f["edges"], VARIABLE)
        widths = np.diff(VARIABLE)
        x = VARIABLE[:-1] + widths / 2
        for ax, sub, title in zip(
            axes,
            ("probe", "tag", "probe_noniso"),
            ("Probe", "Tag", "Nonisolated probe"),
        ):
            keep = DETECTOR[sub]
            ax.axvspan(75, 84, color="#E42536", alpha=0.075, zorder=0)
            for key, label, color, marker in (
                ("data", "Data (all sources)", process_colors["Data"], "o"),
                ("nominal", r"Prompt $Z\to\mu\mu$", process_colors["Zmumu"], "s"),
                ("beforeInsitu", r"Prompt $Z$ before in-situ SF", "#DB8F00", None),
            ):
                a = f["failHLT_" + key]
                values, variances = (a, a) if key == "data" else a.sum(axis=3)

                def total(arr, sel):
                    return merge(arr[:, sel].sum(axis=1), idx)

                yes = total(values, keep)
                all_events = yes + total(values, ~keep)
                fraction = yes / all_events
                # Disjoint numerator and complement, including signed MC.
                var = (1 - fraction) ** 2 * total(
                    variances, keep
                ) + fraction**2 * total(variances, ~keep)
                if marker:
                    ax.errorbar(
                        x,
                        100 * fraction,
                        xerr=widths / 2,
                        yerr=100 * np.sqrt(var) / all_events,
                        color=color,
                        marker=marker,
                        label=label,
                        lw=1.4,
                        ms=5.2,
                        ls="none",
                        zorder=3 if key == "data" else 2,
                        mfc=color if key == "data" else "white",
                    )
                else:
                    ax.stairs(
                        100 * fraction,
                        VARIABLE,
                        color=color,
                        label=label,
                        ls="--",
                        lw=2.4,
                        baseline=None,
                        zorder=1,
                    )
            ax.tick_params(labelsize=15)
            ax.set_xlim(60, 120)
            ax.set_ylim(bottom=0.0, top=ax.get_ylim()[1] * 1.18)
            ax.set_xlabel(MASS, fontsize=18)
            ax.text(
                0.95,
                0.94,
                title,
                va="top",
                ha="right",
                fontsize=18,
                transform=ax.transAxes,
            )
    axes[0].set_ylabel("Events with associated photon (%)", fontsize=17)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        fontsize=16,
        bbox_to_anchor=(0.5, -0.18),
    )
    banner(axes[0], axes[-1])
    axes[1].text(
        0.5,
        1.017,
        "OS failHLT",
        ha="center",
        va="bottom",
        transform=axes[1].transAxes,
        fontsize=17,
    )
    return fig


def by_pt(base):
    """Compare the direct SS transfer and OS mass fits in four disjoint intervals."""
    from matplotlib.patches import Patch

    df = pd.read_csv(base / "merged_regions.csv")
    df = df[
        (df.grid == "pt")
        & (df.sharing == "pt")
        & (df.source == "data")
        & (df.sign == "OS")
    ]
    ss = pd.read_csv(base / "by_pt.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.35), gridspec_kw=dict(wspace=0.24))
    x = np.arange(4)
    for ax, cat in zip(axes, ("failHLT", "failID")):
        ref = ss[(ss.category == cat) & (ss.pt_high - ss.pt_low < 39)].sort_values(
            "pt_low"
        )
        ax.bar(
            x,
            ref.ratio_up - ref.ratio_down,
            bottom=ref.direct + ref.ratio_down,
            width=0.81,
            color="#DFE5EB",
            zorder=0,
        )
        ax.errorbar(
            x - 0.2,
            ref.direct,
            yerr=ref.stat,
            fmt="s",
            markersize=6.5,
            lw=1.6,
            capsize=3,
            color="black",
            label="Direct SS transfer",
        )
        for k, offset, marker in ((2, 0.0, "o"), (3, 0.2, "^")):
            d = df[(df.category == cat) & (df.order == k)].sort_values("pt_low")
            ax.errorbar(
                x + offset,
                d.yield_np,
                yerr=d.error,
                fmt=marker,
                markersize=7,
                lw=1.8,
                capsize=3,
                color=COLORS[k - 1],
                label="OS " + LABELS[k - 1].lower(),
            )
        ax.set_xticks(x, [f"{lo:g}–{hi:g}" for lo, hi in zip(ref.pt_low, ref.pt_high)])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(0.0, ax.get_ylim()[1] * 1.1)
        ax.tick_params(labelsize=15)
        ax.set_xlabel(r"Probe $p_\mathrm{T}$ (GeV)", fontsize=18)
        ax.text(
            0.95, 0.93, cat, fontsize=19, transform=ax.transAxes, ha="right", va="top"
        )
    axes[0].set_ylabel("Nonprompt OS events", fontsize=18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles + [Patch(color="#DFE5EB")],
        labels + ["SS ratio variation"],
        loc="lower center",
        ncol=4,
        fontsize=15,
        bbox_to_anchor=(0.5, -0.18),
    )
    banner(axes[0], axes[-1])
    return fig


def merged_windows(base):
    """Effect of changing the one central bin while retaining the tail resolution."""
    df = pd.read_csv(base / "merged.csv")
    df = df[df.width == 2.5]
    ss = pd.read_csv(base / "by_pt.csv")
    ss = ss[(ss.pt_low == 26) & (ss.pt_high == 65)].set_index("category")
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5.7), gridspec_kw=dict(wspace=0.12), sharey=True
    )
    for ax, cat in zip(axes, FAIL):
        ax.axhline(
            1.0, color="black", ls="--", lw=1.5, label="Direct SS transfer", zorder=0
        )
        transfer = ss.loc[cat, "direct"]
        for k in ([1] if cat == "failIso" else [1, 2, 3]):
            d = df[(df.category == cat) & (df.order == k)]
            x = np.arange(len(d))
            y = d.yield_np / transfer
            err = np.stack([d.yield_np - d.lo, d.hi - d.yield_np]) / transfer
            offset = 0.0 if cat == "failIso" else 0.19 * (k - 2)
            for good in (True, False):
                use = ((d.asymptotic_p >= 0.05) & d.boundary.isna()).to_numpy() == good
                ax.errorbar(
                    x[use] + offset,
                    y.to_numpy()[use],
                    yerr=err[:, use],
                    fmt=("s", "o", "^")[k - 1],
                    markersize=6.5,
                    markerfacecolor=COLORS[k - 1] if good else "white",
                    markeredgewidth=1.6,
                    color=COLORS[k - 1],
                    capsize=2.5,
                    lw=1.5,
                    label=LABELS[k - 1] if good else None,
                )
        ax.set_xticks(
            x,
            [f"{lo:g}–{hi:g}" for lo, hi in zip(d.left, d.right)],
            rotation=29,
            ha="right",
        )
        ax.tick_params(labelsize=14)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_ylim(0.0, 1.85)
        ax.text(
            0.95, 0.93, cat, fontsize=19, transform=ax.transAxes, ha="right", va="top"
        )
        ax.set_xlabel("Central mass bin (GeV)", fontsize=17)
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Fitted OS yield / direct SS transfer", fontsize=17)
    fig.legend(
        *axes[1].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        fontsize=15,
        bbox_to_anchor=(0.5, -0.24),
    )
    banner(axes[0], axes[-1])
    return fig


def pooling(base):
    """Check the prediction for each withheld SS count after pooling across fail classes."""
    df = pd.read_csv(base / "pooling_bins.csv")
    df = df[(df.sharing == "pt") & (df.binning == "variable")]
    x = np.arange(4)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.25), gridspec_kw=dict(wspace=0.22))
    for ax, cat in zip(axes, FAIL):
        for k, offset, marker in ((1, -0.18, "s"), (3, 0.0, "^")):
            d = df[(df.category == cat) & (df.order == k)].sort_values("pt_low")
            ax.errorbar(
                x + offset,
                d.predicted,
                yerr=d.pred_error,
                fmt=marker,
                markersize=7,
                capsize=3,
                color=COLORS[k - 1],
                lw=1.7,
                label=LABELS[k - 1] + " prediction",
            )
        y = d.observed.to_numpy()
        lo = 0.5 * chi2.ppf(0.158655, 2 * y)
        hi = 0.5 * chi2.ppf(0.841345, 2 * (y + 1.0))
        ax.errorbar(
            x + 0.18,
            y,
            yerr=[y - lo, hi - y],
            fmt="o",
            markersize=6,
            capsize=3,
            lw=1.6,
            color=process_colors["Data"],
            label="Withheld SS data",
        )
        ax.set_xticks(x, [f"{lo:g}–{hi:g}" for lo, hi in zip(d.pt_low, d.pt_high)])
        ax.set_xlim(-0.5, 3.5)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_ylim(0.0, ax.get_ylim()[1] * 1.10)
        ax.text(
            0.95, 0.93, cat, fontsize=19, transform=ax.transAxes, ha="right", va="top"
        )
        ax.set_xlabel(r"Probe $p_\mathrm{T}$ (GeV)", fontsize=18)
        ax.tick_params(labelsize=15)
    axes[0].set_ylabel("Events in 80–100 GeV", fontsize=18)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        fontsize=16,
        bbox_to_anchor=(0.5, -0.18),
    )
    banner(axes[0], axes[-1])
    return fig


def stability(base):
    """Precision and identifiability for paired curved injection ensembles."""
    df = pd.read_csv(base / "toys.csv")
    df = df[(df.test == "curved") & (df.order == 3) & ~df.tails]
    keys = ["fine", "variable", "anchored9", "quantile9"]
    labels = ["0.5 GeV", "Variable, 18", "Anchored quantiles, 9", "Quantiles, 9"]
    fig, axes = plt.subplots(
        1, 2, figsize=(13.2, 5.25), sharey=True, gridspec_kw=dict(wspace=0.12)
    )
    y = np.arange(len(keys))[::-1]
    for ax in axes:
        ax.set_axisbelow(True)
        ax.set_ylim(-0.52, len(keys) - 0.48)
        ax.tick_params(labelsize=15)
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(axis="y", alpha=0.25)
    for i, (cat, color) in enumerate(CATEGORIES.items()):
        rows = df[df.category == cat].set_index("binning").loc[keys]
        offset = y + (1 - i) * 0.215
        for ax, arr in zip(
            axes, (rows.sd / rows.sd.iloc[0], 100 * rows.boundary_shape)
        ):
            ax.scatter(
                arr, offset, marker=("o", "s", "^")[i], color=color, s=67, label=cat
            )
    axes[0].set_yticks(y, labels)
    axes[0].axvline(1.0, color="black", lw=1.3, ls="--", zorder=0)
    axes[0].set_xlabel("Yield spread / spread at 0.5 GeV", fontsize=16)
    axes[0].set_xticks([1, 1.5, 2, 2.5])
    axes[1].set_xlim(-3, 103)
    axes[1].set_xlabel("Shape at a limit (%)", fontsize=16)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        fontsize=16,
        bbox_to_anchor=(0.5, -0.18),
    )
    hep.cms.label(
        "Work in progress", data=False, ax=axes[0], loc=0, fontsize=15, rlabel=""
    )
    axes[1].text(
        1,
        1.016,
        "1,000 trials per category",
        va="bottom",
        ha="right",
        fontsize=16,
        transform=axes[1].transAxes,
    )
    return fig


def common_transfer(base):
    """How frequently does a constant true OS/SS ratio look pT dependent?"""
    df = pd.read_csv(base / "transfer_toys.csv")
    fig, axes = plt.subplots(
        1, 2, figsize=(13.2, 5.3), sharey=True, gridspec_kw=dict(wspace=0.12)
    )
    x = np.linspace(0.0, 21.0, 211)
    with np.load(base / "toys" / "ratio_checked.npz") as data:
        for ax, cat in zip(axes, ("failHLT", "failID")):
            frame = df[df.category == cat].set_index("source")
            observed = frame.loc["fitted", "observed"]
            ax.axvline(
                observed,
                lw=1.8,
                color=process_colors["Data"],
                ls="--",
                label=r"Data $\Delta D$",
            )
            for source, legend, color in [
                ("fitted", "Fitted model", COLORS[0]),
                ("mix", "Simulated mixture", COLORS[1]),
                ("ss_data", "SS shape", COLORS[2]),
            ]:
                values = np.sort(data[cat + "_" + source][:, 2])

                def tail(x):
                    return 1.0 - np.searchsorted(values, x) / (1.0 + len(values))

                np.testing.assert_allclose(tail(observed), frame.loc[source, "tail"])
                ax.plot(x, tail(x), lw=2.4, color=color, label=legend)
                ax.scatter([observed], [tail(observed)], s=50, zorder=4, color=color)
            ax.set_yscale("log")
            ax.set_xlim(0.0, 21.0)
            ax.set_ylim(0.0008, 1.1)
            ax.set_xticks([0, 4, 8, 12, 16, 20])
            ax.text(
                0.95,
                0.92,
                cat,
                fontsize=19,
                transform=ax.transAxes,
                ha="right",
                va="top",
            )
            ax.set_xlabel(r"$\Delta D$ for one OS/SS ratio", fontsize=17)
            ax.tick_params(labelsize=15)
            ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Fraction at or above threshold", fontsize=17)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        fontsize=15,
        bbox_to_anchor=(0.5, -0.19),
    )
    banner(axes[0], axes[-1])
    return fig


def save(args, name, fig):
    out = Path(args.outdir) if args.outdir else Path(args.base) / "diagnostics"
    out.mkdir(exist_ok=True, parents=True)
    plot_tools.save_pdf_and_png(str(out), name, fig)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(HERE.glob("*.py"))
    }
    output_tools.write_logfile(
        str(out),
        name,
        args=args,
        wd=str(REPO),
        meta_info={"figure": name, "study_code_sha256": hashes},
    )
    plt.close(fig)
    logger.info("Wrote %s", name)


if __name__ == "__main__":
    plots = dict(
        ss_density=ss_density,
        os_yield=yields,
        occupancy=occupancy,
        mass_cuts=mass_cuts,
        recoil_support=recoil,
        prompt_check=prompt_check,
        photon_check=photon_check,
        stability=stability,
        pooling=pooling,
        merged_windows=merged_windows,
        by_pt=by_pt,
        common_transfer=common_transfer,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=str(BASE))
    parser.add_argument("-o", "--outdir")
    parser.add_argument("--plots", nargs="+", choices=plots, default=list(plots))
    args = parser.parse_args()
    for plot in args.plots:
        save(args, plot, plots[plot](Path(args.base)))
