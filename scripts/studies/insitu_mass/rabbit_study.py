"""Build independent mass channels, cross-check the solver and plot with Rabbit."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import hist
import numpy as np
from inputs import FAIL, SIGNS, VARIABLE, Grid
from massfit import PROCS, RATE_FACTORS, MassModel, Shape, indices, merge
from merged import EXAMPLE, ORDER, edges_for
from prepare import BASE, csv_write

from rabbit import io_tools, tensorwriter
from wums import output_tools

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FOLDER = "rabbit"
PROCNAME = {"QG": "PhotonInducedQG", "GG": "PhotonInducedGG"}


def scaled_hist(axis, values, var):
    h = hist.Hist(axis, storage=hist.storage.Weight())
    h.values()[...] = values
    h.variances()[...] = var
    return h


def grid_and_mask(base, cat, selected):
    if selected:
        from enriched import enriched

        grid = Grid(base / "tags", cat)
        return grid, enriched(grid)
    return Grid(base, cat), slice(None)


def setup(base, out, order, merged=False, selected=False):
    writer = tensorwriter.TensorWriter(allow_negative_expectation=True)
    seeds = {}
    edges = edges_for(*EXAMPLE) if merged else VARIABLE
    axis = hist.axis.Variable(edges, name="mll", underflow=False, overflow=False)
    for cat in FAIL:
        if merged and ORDER[cat] != order:
            continue
        grid, mask = grid_and_mask(base, cat, selected)
        for j, sign in enumerate(SIGNS):
            if (merged or selected) and sign != "OS":
                continue
            s = grid.spectrum(sign, mask).rebin(edges)
            ch = f"{sign}_{cat}"
            # Rabbit floats the shape without hard bounds. Only compare
            # equivalent interior optima. Keep every fit in the scan table.
            diagnostic = MassModel(s, order).fit()
            if diagnostic.boundary or diagnostic.edm >= 1.0e-5:
                print(
                    "Excluding from the unconstrained cross-check",
                    ch,
                    diagnostic.boundary,
                    diagnostic.edm,
                    flush=True,
                )
                continue
            writer.add_channel([axis], ch)
            writer.add_data(scaled_hist(axis, s.data, s.data), ch)
            for proc, values, var in zip(PROCS, s.mc, s.var):
                if proc == "Other":
                    for small in ("Ztautau", "W"):
                        pair = grid.origin("prompt", small)[..., j][:, mask, :].sum(
                            axis=1
                        )
                        v, w = merge(pair, indices(grid.edges, edges))
                        writer.add_process(scaled_hist(axis, v, w), small, ch)
                    continue
                label = PROCNAME.get(proc, proc)
                writer.add_process(scaled_hist(axis, values, var), label, ch)
                if proc == "Zmumu" and sign == "OS":
                    writer.add_norm_systematic(
                        f"{ch}_logZ", label, ch, np.exp(0.01), constrained=False
                    )
                elif proc in RATE_FACTORS:
                    writer.add_norm_systematic(
                        f"{ch}_{proc}", label, ch, RATE_FACTORS[proc], constrained=True
                    )
            # A flat density in events/GeV, including the width exactly once.
            # Its integral only sets the initial value of the free log rate.
            seeds[ch] = float(s.data.sum()) * (
                0.1 if selected else 0.01 if sign == "OS" else 1.0
            )
            flat = np.diff(edges) / np.ptp(edges) * seeds[ch]
            writer.add_process(scaled_hist(axis, flat, flat * 0), "Fake", ch)
        del grid
    if not seeds:
        raise ValueError("No interior channel for the requested model")
    meta = output_tools.make_meta_info_dict(wd=str(REPO))
    meta["seeds"] = seeds
    meta["source"] = json.loads(
        ((base / "tags" if selected else base) / "production.json").read_text()
    )
    if selected:
        meta["probe_selection"] = "relative isolation >= 0.30, Muon_fsrPhotonIdx < 0"
    writer.write(str(out), f"mass_exp{order}.hdf5", meta_data_dict={"meta_info": meta})
    (out / f"seeds_exp{order}.json").write_text(json.dumps(seeds, indent=2))


def call(script, *options):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE) + ":" + env.get("PYTHONPATH", "")
    cmd = [sys.executable, str(REPO / "rabbit/bin" / script), *map(str, options)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True, cwd=REPO)


def run(out, order):
    channels = json.loads((out / f"seeds_exp{order}.json").read_text())
    call(
        "rabbit_fit.py",
        out / f"mass_exp{order}.hdf5",
        "-o",
        out,
        "-p",
        f"exp{order}",
        "--paramModel",
        "integrated_model.IntegratedMassModel",
        ",".join(channels),
        "Fake",
        "mll",
        order,
        "--binByBinStatType",
        "normal-multiplicative",
        "--binByBinStatMode",
        "full",
        "--minimizerMethod",
        "trust-exact",
        "--jitCompile",
        "off",
        "--hvpBatch",
        8,
        "--saveHists",
        "--saveHistsPerProcess",
        "--computeHistErrors",
        "--noChi2",
        "-t",
        0,
    )


def check(base, out, order, merged=False, selected=False):
    edges = edges_for(*EXAMPLE) if merged else VARIABLE
    seeds = json.loads((out / f"seeds_exp{order}.json").read_text())
    rows = []
    with h5py.File(out / f"fitresults_exp{order}.hdf5") as f:
        result = io_tools.get_fitresult(f)
        h = result["parms"].get()
        vals = dict(zip(h.axes[0], h.values()))
        errors = dict(zip(h.axes[0], np.sqrt(h.variances())))
        edm = float(result["edmval"])
        total_nll = float(result["nllvalreduced"])
        independent = 0
        for cat in FAIL:
            grid, mask = grid_and_mask(base, cat, selected)
            for sign in SIGNS:
                ch = f"{sign}_{cat}"
                if ch not in seeds:
                    continue
                s = grid.spectrum(sign, mask).rebin(edges)
                model = MassModel(s, order)
                sol = model.fit()
                independent += sol.nll
                name = f"{ch}_Fake_logRate"
                b = np.exp(vals[name]) * seeds[ch]
                err = b * errors[name]
                coeffs = [vals[f"{ch}_Fake_{a}"] for a in "abc"[:order]]
                q = Shape(s.edges, order).evaluate(coeffs)[0]
                channel = result["mappings"]["BaseMapping"]["channels"][ch]
                prediction = channel["hist_postfit_inclusive"].get().values()
                fitted = model.expected(sol.x)
                rows.append(
                    dict(
                        channel=ch,
                        order=order,
                        rabbit=b,
                        error=err,
                        standalone=sol.x[0],
                        standalone_error=sol.err[0],
                        diff=b - sol.x[0],
                        max_bin_diff=max(abs(b * q - fitted[0])),
                        max_total_bin_diff=max(abs(prediction - fitted[-1])),
                        edm=edm,
                        standalone_edm=sol.edm,
                    )
                )
                print(rows[-1], flush=True)
            del grid
    print(
        f"2ΔNLL comparison {2 * total_nll=:.7f} {2 * independent=:.7f} EDM={edm:.3g}",
        flush=True,
    )
    csv_write(out / f"check_exp{order}.csv", rows)
    if not edm < 1e-5:
        raise RuntimeError("High EDM in the Rabbit cross-check")
    np.testing.assert_allclose(
        [r["rabbit"] for r in rows],
        [r["standalone"] for r in rows],
        atol=0.15,
        rtol=5e-5,
    )
    np.testing.assert_allclose(
        [r["error"] for r in rows],
        [r["standalone_error"] for r in rows],
        atol=0.1,
        rtol=2.0e-3,
    )
    assert max(r["max_bin_diff"] for r in rows) < 0.10
    assert max(r["max_total_bin_diff"] for r in rows) < 0.10
    np.testing.assert_allclose(total_nll, independent, atol=0.005)


def plot(out, order, merged=False, selected=False):
    file = out / f"fitresults_exp{order}.hdf5"
    with h5py.File(file) as f:
        channels = io_tools.get_fitresult(f)["mappings"]["BaseMapping"]["channels"]
        for ch in channels:
            sign, cat = ch.split("_")
            obs = channels[ch]["hist_nobs"].get().values()
            pred = channels[ch]["hist_postfit_inclusive"].get()
            rel = (
                np.abs(obs - pred.values()) + np.sqrt(obs + pred.variances())
            ) / pred.values()
            width = np.ceil(max(0.02, 1.25 * rel.max()) * 100) / 100
            call(
                "rabbit_plot_hists.py",
                file,
                "-o",
                out / "plots",
                "-p",
                f"exp{order}",
                "--channels",
                ch,
                "--config",
                REPO / "wremnants/utilities/styles/styles.py",
                "--processGrouping",
                "sv",
                "--title",
                "CMS",
                "--subtitle",
                "Work in progress",
                "--lumi",
                16.809083707,
                "--chisq",
                "none",
                "--rrange",
                max(0.0, 1 - width),
                1 + width,
                "--legCols",
                2,
                "--scaleTextSize",
                0.85,
                "--yscale",
                12.0 if merged else (4.5 if sign == "OS" else 1.35),
                "--xlabel",
                r"$m_{\mu\mu}$ (GeV)"
                + f", {sign} {cat}"
                + (r", $I_\mathrm{rel}\geq0.30$, no $\gamma$" if selected else ""),
                "--ylabel",
                "Events / GeV",
                *(["--logy"] if sign == "OS" else []),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["setup", "fit", "check", "plot", "all"])
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--order", type=int, default=1)
    projection = parser.add_mutually_exclusive_group()
    projection.add_argument(
        "--enriched",
        action="store_true",
        help="Restrict to high isolation with no probe photon",
    )
    projection.add_argument(
        "--merged",
        action="store_true",
        help="OS example with one 70–105 GeV bin and 2.5 GeV tails",
    )
    args = parser.parse_args()
    out = args.base / FOLDER
    if args.merged:
        out = out / "merged"
    if args.enriched:
        out = out / "enriched"
    out.mkdir(exist_ok=True, parents=True)
    if args.stage in ("setup", "all"):
        setup(args.base, out, args.order, args.merged, args.enriched)
    if args.stage in ("fit", "all"):
        run(out, args.order)
    if args.stage in ("check", "all"):
        check(args.base, out, args.order, args.merged, args.enriched)
    if args.stage in ("plot", "all"):
        plot(out, args.order, args.merged, args.enriched)
