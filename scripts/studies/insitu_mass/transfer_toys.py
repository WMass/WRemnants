"""Test the common transfer factor by repeating the four-pT likelihood.

Both signs and all MC auxiliaries fluctuate. Compare common and independent
R and check coverage of the generating R without a transfer prior.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from differential import Joint
from inputs import Grid
from massfit import profiled_poisson
from prepare import BASE, csv_write
from pt_validation import CATEGORIES, TRUTH
from transfer_fit import Transfer, samples, variation


def generate(base, cat, source):
    with open(base / "by_pt.csv") as f:
        ref = next(
            float(row["ratio"]) for row in csv.DictReader(f) if row["category"] == cat
        )
    os, raw, mix, _ = samples(Grid(base, cat), "pt")
    ss = [s.rebin([60.0, 120.0]) for s in raw]
    data = list(variation(os, raw, mix, ref, "data"))
    model = Transfer(data, ss, 2)
    sol = model.fit()
    independent = Transfer(data, ss, 2, separate=True).fit()
    observed = 2 * (sol.nll - independent.nll)
    if sol.boundary or independent.boundary or max(sol.edm, independent.edm) >= 1.0e-5:
        raise ValueError("Check the data solution before generating toys")
    if source != "fitted":
        truth = list(variation(os, raw, mix, ref, source))
        for s, c in zip(truth, ss, strict=True):
            b = s.data - s.mc.sum(axis=0)
            assert b.min() >= 0.0
            np.testing.assert_allclose(b.sum(), ref * (c.data.sum() - c.mc.sum()))
        return truth, ss, np.zeros_like(model.pulls, dtype=float), ref, observed
    # At the common fit, calculate the profiled true templates for the two
    # disjoint selections. Keep the same constrained rates across both signs.
    u, _, m, v = model.parts(sol.x)
    centres = sol.x[model.pulls]
    truth = []
    for local, idx in zip(model.locals, model.mapping):
        x = u[idx]
        _, _, mp, lam = local.expected(x)
        scale = np.exp(x[local.i_rate :] @ local.rates)
        truth.append(replace(local.s, mc=mp / scale[:, None], data=lam))
    _, score, lam = profiled_poisson(
        model.ss_data, m.sum(axis=0) + sol.x[model.yields], v.sum(axis=0)
    )
    scale = np.exp(centres @ model.rates)[:, None]
    mp = (m - v * score) / scale
    ss_truth = [
        replace(s, mc=mp[:, i : i + 1], data=lam[i : i + 1]) for i, s in enumerate(ss)
    ]
    return truth, ss_truth, centres, sol.x[-1], observed


def experiment(os, ss, aux, target, crosscheck=False):
    def fit(m, *starts):
        m.locals[0].aux = aux
        return m.fit(starts)

    common = Transfer(os, ss, 2)
    reference = Transfer(os, ss, 2, fixed=target)
    free = fit(common)
    fixed = fit(reference)
    # With four free ratios all SS totals can be saturated at the OS-only
    # optimum when the four SS residuals are positive.
    saturated = Joint(os, list(range(len(os))), 2)
    full = fit(saturated)
    rate = np.exp(full.x[common.pulls] @ common.rates)
    if np.any(common.ss_data <= rate @ common.ss_mc):
        saturated = Transfer(os, ss, 2, separate=True)
        full = fit(saturated)
    # Each more constrained solution is also a valid starting point for
    # its parent fit. Retry inconsistent minima on the exact same draw.
    if (
        crosscheck
        or fixed.nll < free.nll - 1.0e-6
        or free.nll < full.nll - 1.0e-6
        or max(free.edm, full.edm, fixed.edm) > 1.0e-6
    ):
        seed = free.x.copy()
        if isinstance(saturated, Transfer):
            seed[:-1] = full.x[: -common.ns]
        else:
            seed[:-1] = full.x
            seed[common.yields] = common.ss_data - rate @ common.ss_mc
        free = fit(common, fixed.x, seed)
        fixed = fit(reference, free.x, seed)
        if fixed.nll < free.nll - 1.0e-6:
            free = fit(common, fixed.x, free.x)
        if isinstance(saturated, Transfer):
            candidate = np.r_[free.x[:-1], np.repeat(free.x[-1], common.ns)]
        else:
            candidate = common.parts(free.x)[0]
        full = fit(saturated, candidate)
    return (
        free.x[-1],
        2 * free.nll,
        2 * (free.nll - full.nll),
        2 * (fixed.nll - free.nll),
        max(free.edm, full.edm, fixed.edm),
        len(free.boundary),
        len(full.boundary),
    )


def trials(base, slot, n, retry=None):
    cat = CATEGORIES[slot % 2]
    source = TRUTH[(slot // 2) % 3]
    os, ss, centres, target, observed = generate(base, cat, source)
    rng = np.random.default_rng([261221, 718, slot])

    def draw(arr):
        return [
            replace(
                s,
                data=rng.poisson(s.data).astype(float),
                mc=rng.normal(s.mc, np.sqrt(s.var)),
            )
            for s in arr
        ]

    entries = []
    for i in range(n):
        args = draw(os), draw(ss), rng.normal(centres, 1.0), target
        if retry is not None and i not in retry:
            continue
        row = experiment(*args, crosscheck=retry is not None)
        if row[4] > 1.0e-5 or min(row[2:4]) < -1.0e-5:
            print("Check fit", slot, i, row, flush=True)
        entries.append(row)
        if retry is None and (i + 1) % 100 == 0:
            print(slot, cat, source, i + 1, flush=True)
    if retry is not None:
        return entries
    out = base / "toys"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"ratio_{slot}.npz",
        cat=cat,
        source=source,
        slot=slot,
        observed=observed,
        target=target,
        store=np.array(entries),
    )


def summary(base):
    rows = []
    checked = {}
    for i in range(6):
        arrays = []
        for slot in [i, i + 6]:
            with np.load(base / "toys" / f"ratio_{slot}.npz") as f:
                assert int(f["slot"]) == slot
                if not arrays:
                    source, cat = str(f["source"]), str(f["cat"])
                    target, observed = float(f["target"]), float(f["observed"])
                assert cat == str(f["cat"]) and source == str(f["source"])
                np.testing.assert_allclose(target, f["target"], atol=1.0e-5)
                np.testing.assert_allclose(observed, f["observed"], atol=1.0e-5)
                chunk = f["store"]
                bad = (
                    (chunk[:, 4] > 1.0e-6)
                    | (chunk[:, 2:4].min(axis=1) < -1.0e-6)
                    | ~np.isfinite(chunk).all(axis=1)
                )
                ids = np.flatnonzero(bad)
                if ids.size:
                    print("Recheck", slot, ids, flush=True)
                    chunk[ids] = trials(base, slot, len(chunk), retry=set(ids))
                arrays.append(chunk)
        a = np.concatenate(arrays)
        ok = (
            (a[:, 4] < 1.0e-5)
            & (a[:, 2:4].min(axis=1) >= -1.0e-5)
            & np.isfinite(a).all(axis=1)
        )
        r, _, delta, test, _, bounds, limits = a[ok].T
        checked[f"{cat}_{source}"] = a[ok]
        row = dict(
            category=cat,
            source=source,
            n=len(a),
            failed=(~ok).sum(),
            target=target,
            bias=r.mean() - target,
            sd=r.std(ddof=1),
            coverage=(test <= 1.0).mean(),
            observed=observed,
            median=np.median(delta),
            tail=(1 + (delta >= observed).sum()) / (len(delta) + 1),
            limit=(bounds > 0).mean(),
            limit_split=(limits > 0).mean(),
        )
        rows.append(row)
        print(row, flush=True)
    np.savez_compressed(base / "toys" / "ratio_checked.npz", **checked)
    csv_write(base / "transfer_toys.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--slot", type=int)
    parser.add_argument("--trials", type=int, default=500)
    args = parser.parse_args()
    if args.slot is not None:
        trials(args.base, args.slot, args.trials)
    else:
        summary(args.base)
