"""OS mass in a class enriched in nonprompt pairs, with SS for the complement.

The partition was explored on data. Within it the OS mass measurement has no
SS constraint. The estimate in the complement assumes the inclusive transfer
factor applies there. Test that assumption against the simulated composition.
"""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from closure import evaluate
from differential import np_components, regions
from inputs import FAIL, VARIABLE, Grid, choices
from massfit import MassModel, indices, merge
from merged import EXAMPLE, WIDTHS, WINDOWS, edges_for, solve
from prepare import BASE, csv_write
from scan import pass_ratio, summarise
from tags import flags
from toys import generate, refit

SOURCES = ("fitted", "mix", "ss_data")


def enriched(grid):
    iso, photon = flags(grid)
    return (iso == 2) & (photon == 0)


def rates(base, cat):
    with open(base / "by_pt.csv") as f:
        return next(
            r
            for r in csv.DictReader(f)
            if r["category"] == cat
            and float(r["pt_low"]) == 26.0
            and float(r["pt_high"]) == 65.0
        )


def inputs(base, cat):
    g = Grid(base / "tags", cat)
    top = (
        g.origin("identified", "Top") + g.origin("unmatched", "Top")
        if cat != "failID"
        else None
    )
    known = rates(base, cat)
    factor = float(known["ratio"])
    return g, top, factor, float(known["direct"])


def transfer(g, mask, top, ratio):
    os, ss = g.spectrum("OS", mask), g.spectrum("SS", mask)
    (to, ts), (vo, vs) = (
        top[:, mask].sum(axis=(1, 2)) if top is not None else np.zeros((2, 2))
    )
    denom = ss.data.sum() - ss.mc.sum() - ts
    stat = np.sqrt(ratio**2 * (ss.data.sum() + ss.var.sum() + vs) + vo)
    return (
        os,
        ss,
        dict(
            os_data=os.data.sum(),
            ss_data=ss.data.sum(),
            ss_prompt=ss.mc.sum(),
            os_top=to,
            ss_top=ts,
            residual=denom,
            ratio=ratio,
            direct=ratio * denom + to,
            stat=stat,
        ),
    )


def injections(ss, weights, raw_edges):
    edges = ss.edges
    y = ss.data - ss.mc.sum(axis=0)
    w = ss.data + ss.var.sum(axis=0)
    yield "mix", *merge(weights, indices(raw_edges, edges))
    yield "ss_data", y, w


def variations(os, ratio_pass):
    """Change one aspect of the resolved mass measurement at a time."""
    s = os.rebin(VARIABLE)
    for key in (
        "fine",
        "uniform2",
        "uniform5",
        "coarse",
        "anchored9",
        "quantile9",
        "anchored18",
    ):
        yield key, os.rebin(choices(os)[key])
    for key, change, left, right in (
        ("tail_up", 0.01, 80.0, 100.0),
        ("tail_down", -0.01, 80.0, 100.0),
        ("outer_up", 0.01, 70.0, 105.0),
        ("outer_down", -0.01, 70.0, 105.0),
        ("pass_shape", 0.0, 80.0, 100.0),
    ):
        outer = (VARIABLE[1:] <= left) | (VARIABLE[:-1] >= right)
        f = ratio_pass if change == 0 else 1.0 + change * outer
        mc, var = s.mc.copy(), s.var.copy()
        mc[0] *= f
        var[0] *= f**2
        yield key, replace(s, mc=mc, var=var)


def study(base):
    measurements, comparisons, models = [], [], []
    edges = {
        f"merged_{lo:g}_{hi:g}_{step:g}": edges_for(lo, hi, step).tolist()
        for lo, hi in WINDOWS
        for step in WIDTHS
    }
    ratio_pass = pass_ratio(Grid(base, "nominal"))
    for cat in FAIL:
        grid, top, ratio, ref = inputs(base, cat)
        selected = enriched(grid)
        iso, photon = flags(grid)
        group, cuts = regions(grid, "pt")
        nps = np_components(grid, (~selected).astype(int), both=True)
        truth = grid.np_mc("OS")
        np.testing.assert_allclose(nps[..., 0].sum(axis=1), truth, atol=1.0e-7)
        cumulative = 0.0
        for i, (name, mask) in enumerate(
            [
                ("enriched", selected),
                ("rest", ~selected),
                ("high", iso == 2),
                ("noPhotonNoniso", (iso > 0) & (photon == 0)),
            ]
        ):
            os, ss, info = transfer(grid, mask, top, ratio)
            common = dict(category=cat, selection=name)
            if i < 2:
                cumulative += info["direct"]
                np_os, np_ss = nps[0, i].sum(axis=0)
                # Subtract disjoint top moments also from the MC comparison.
                (to, ts), (vo, vs) = (
                    top[:, mask].sum(axis=(1, 2))
                    if top is not None
                    else np.zeros((2, 2))
                )
                v_os, v_ss = nps[1, i].sum(axis=0) - np.array([vo, vs])
                r_mc = (np_os - to) / (np_ss - ts)
                rerr = np.sqrt(v_os + r_mc**2 * v_ss) / (np_ss - ts)
                comparisons.append(
                    dict(
                        **common,
                        **info,
                        np_os=np_os,
                        np_ss=np_ss,
                        mc_ratio=r_mc,
                        mc_ratio_err=rerr,
                    )
                )
                print(
                    cat,
                    name,
                    "SS",
                    info["ss_data"],
                    "direct",
                    round(info["direct"], 1),
                    "MC R",
                    round(r_mc, 2),
                    "±",
                    round(rerr, 2),
                    flush=True,
                )
            s = os.rebin(VARIABLE)
            variants = [("variable", s), ("merged", os.rebin(edges_for(*EXAMPLE)))]
            if i == 0:
                variants.extend(variations(os, ratio_pass))
                for key, bins in choices(os).items():
                    edges[f"{cat}_OS_enriched_{key}"] = bins.tolist()
                for order in (1, 3):
                    model = MassModel(s, order, tails=True)
                    sol = model.fit()
                    if sol.edm > 1.0e-6 or (order > 1 and sol.boundary):
                        sol = model.refined(sol)
                    row = summarise(model, sol, interval=True)
                    measurements.append(
                        dict(
                            **common,
                            pt_low=26.0,
                            pt_high=65.0,
                            direct=info["direct"],
                            order=order,
                            variant="tails",
                            **row,
                        )
                    )
                for source, w, v in injections(
                    ss.rebin(VARIABLE), nps[:, i, :, 0], grid.edges
                ):
                    projected = np.maximum(0.0, w)
                    row = evaluate(s, source, projected, v, info["direct"], 3)
                    models.append(
                        dict(
                            **common, source=source, negative=int((w < 0).sum()), **row
                        )
                    )
            for key, spectrum in variants:
                for order in ((1, 2, 3) if key in ("variable", "merged") else (3,)):
                    interval = i == 0 and key == "variable" and order == 3
                    _, _, row = solve(spectrum, order, interval=interval)
                    measurements.append(
                        dict(
                            **common,
                            pt_low=26.0,
                            pt_high=65.0,
                            direct=info["direct"],
                            order=order,
                            variant=key,
                            **row,
                        )
                    )
                    if key == "variable" and order == 3:
                        print(
                            cat,
                            name,
                            "B",
                            round(row["yield_np"], 1),
                            "D",
                            round(row["dev"], 1),
                            row["boundary"],
                            flush=True,
                        )
            if i == 0:
                for j, cut in enumerate(cuts):
                    pt, _, r = transfer(grid, mask & (group == j), top, ratio)
                    for k in (2, 3):
                        _, _, row = solve(pt.rebin(VARIABLE), k)
                        measurements.append(
                            dict(
                                **common,
                                pt_low=cut["pt_low"],
                                pt_high=cut["pt_high"],
                                direct=r["direct"],
                                order=k,
                                variant="variable",
                                **row,
                            )
                        )
        np.testing.assert_allclose(cumulative, ref, rtol=1.0e-8)
    csv_write(base / "enriched.csv", comparisons)
    csv_write(base / "enriched_fits.csv", measurements)
    csv_write(base / "enriched_injections.csv", models)
    (base / "enriched_edges.json").write_text(json.dumps(edges, indent=2))


def trials(base, slot, n):
    cat, source = FAIL[slot % 3], SOURCES[slot // 3]
    grid, top, r, _ = inputs(base, cat)
    mask = enriched(grid)
    os, ss, info = transfer(grid, mask, top, r)
    s = os.rebin(VARIABLE)
    m, sol, _ = solve(s, 3)
    if sol.edm > 1.0e-6 or sol.boundary:
        raise ValueError("Check the enriched fit before generating trials")
    if source == "fitted":
        _, _, mp, lam = m.expected(sol.x)
        truth = mp / np.exp(sol.x[m.i_rate :] @ m.rates)[:, None]
        centres = sol.x[m.i_pull :]
        target = sol.x[0]
    else:
        nps = np_components(grid, (~mask).astype(int), both=True)
        raw = next(
            w
            for name, w, v in injections(
                ss.rebin(VARIABLE), nps[:, 0, :, 0], grid.edges
            )
            if name == source
        )
        b = np.maximum(0.0, raw)
        target = info["direct"]
        truth = s.mc
        lam = truth.sum(axis=0) + b * (target / b.sum())
        centres = np.zeros_like(m.aux)
    rng = np.random.default_rng([261221, 937, slot])
    store = []
    for i in range(n):
        toy, aux = generate(s, rng, truth, lam, centres)
        row = refit(toy, 3, aux, target=target)
        store.append(row)
        if row[4] >= 1.0e-5 or row[3] < -1.0e-4:
            print("Check", i, row, flush=True)
        if (i + 1) % 250 == 0:
            print(cat, source, i + 1, flush=True)
    out = base / "toys"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"enriched_{slot}.npz",
        category=cat,
        source=source,
        target=target,
        observed=2 * sol.nll,
        values=store,
    )


def summary(base):
    rows = []
    for slot in range(9):
        with np.load(base / "toys" / f"enriched_{slot}.npz") as f:
            cat, source = str(f["category"]), str(f["source"])
            assert cat == FAIL[slot % 3] and source == SOURCES[slot // 3]
            target, observed = float(f["target"]), float(f["observed"])
            b, _, dev, lr, edm, zero, shape, _ = f["values"].T
        good = (
            (edm < 1.0e-5)
            & np.isfinite(b)
            & np.isfinite(lr)
            & np.isfinite(dev)
            & (lr >= -1.0e-4)
        )
        p = (
            (1 + (dev[good] >= observed).sum()) / (1 + good.sum())
            if source == "fitted"
            else np.nan
        )
        rows.append(
            dict(
                category=cat,
                source=source,
                target=target,
                n=len(b),
                failed=(~good).sum(),
                bias=b[good].mean() - target,
                sd=b[good].std(ddof=1),
                coverage=(lr[good] <= 1.0).mean(),
                zero=zero[good].mean(),
                shape=shape[good].mean(),
                observed_dev=observed,
                pvalue=p,
            )
        )
        print(rows[-1], flush=True)
    csv_write(base / "enriched_toys.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--slot", type=int)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.slot is not None:
        trials(args.base, args.slot, args.trials)
    elif args.summary:
        summary(args.base)
    else:
        study(args.base)
