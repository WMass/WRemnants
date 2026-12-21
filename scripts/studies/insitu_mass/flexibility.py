"""Test additional continuum curvature in the enriched trigger and ID samples.

Use Legendre polynomials of the physical mass coordinate in the exponent.
They span the same space as monomials and reduce parameter correlations.
Compare degrees using identical pseudo-data and independent MC auxiliaries.
"""

import argparse
from pathlib import Path

import numpy as np
from closure import influence
from differential import np_components
from enriched import SOURCES, enriched, injections, inputs, transfer
from inputs import FAIL, VARIABLE
from massfit import MassModel
from merged import solve
from prepare import BASE, csv_write
from toys import generate, refit

CATS = ("failHLT", "failID")


def spectra(base, cat):
    grid, top, r, _ = inputs(base, cat)
    mask = enriched(grid)
    os, ss, info = transfer(grid, mask, top, r)
    s = os.rebin(VARIABLE)
    m, sol, _ = solve(s, 3)
    assert not sol.boundary
    _, _, mp, lam = m.expected(sol.x)
    truth = mp / np.exp(sol.x[m.i_rate :] @ m.rates)[:, None]
    centres = sol.x[m.i_pull :]
    yield "fitted", s, truth, lam, centres, sol.x[0], None
    nps = np_components(grid, (~mask).astype(int), both=True)
    for source, raw, variance in injections(
        ss.rebin(VARIABLE), nps[:, 0, :, 0], grid.edges
    ):
        assert raw.min() >= 0.0
        b = raw * info["direct"] / raw.sum()
        yield source, s, s.mc, s.mc.sum(axis=0) + b, np.zeros_like(centres), info[
            "direct"
        ], (raw, variance)


def fit(s, k):
    m = MassModel(s, k, legendre=True)
    sol = m.fit()
    if sol.edm > 1.0e-6 or sol.boundary:
        sol = m.refined(sol)
    return m, sol


def study(base):
    from dataclasses import replace

    rows = []
    for cat in CATS:
        for source, s, mc, lam, ctr, target, template in spectra(base, cat):
            observed = s if source == "fitted" else replace(s, data=lam)
            for k in (3, 4, 5, 6):
                m, sol = fit(observed, k)
                if k == 3 and source == "fitted":
                    np.testing.assert_allclose(sol.x[0], target, atol=0.01)
                lo, hi, noise = np.nan, np.nan, np.nan
                if source == "fitted":
                    lo, hi = m.interval(sol)
                else:
                    w, v = template
                    response = influence(m, sol)
                    response -= (response @ w) / w.sum()
                    noise = np.sqrt(v @ response**2) * target / w.sum()
                rows.append(
                    dict(
                        category=cat,
                        source="data" if source == "fitted" else source,
                        order=k,
                        yield_np=sol.x[0],
                        error=sol.err[0],
                        lo=lo,
                        hi=hi,
                        dev=2 * sol.nll,
                        ndof=m.ndof,
                        zscale=np.exp(sol.x[m.i_rate]),
                        target=target if template is not None else np.nan,
                        difference=sol.x[0] - target,
                        template_err=noise,
                        edm=sol.edm,
                        boundary=" ".join(sol.boundary),
                    )
                )
                print(
                    cat,
                    source,
                    k,
                    round(sol.x[0], 1),
                    round(sol.err[0], 1),
                    "change",
                    round(sol.x[0] - target, 1),
                    "dev",
                    round(2 * sol.nll, 2),
                    sol.boundary,
                    flush=True,
                )
    csv_write(base / "flexibility.csv", rows)


def trials(base, slot, n):
    cat = CATS[slot % 2]
    source = SOURCES[(slot // 2) % 3]
    degree = 4 + slot // 6
    _, s, mc, lam, ctr, target, _ = next(
        row for row in spectra(base, cat) if row[0] == source
    )
    # Reproduce the exact Poisson observations and MC fluctuations used in
    # enriched.py, which includes isolation as the first category.
    other = FAIL.index(cat) + 3 * SOURCES.index(source)
    rng = np.random.default_rng([261221, 937, other])
    store = []
    for i in range(n):
        toy, aux = generate(s, rng, mc, lam, ctr)
        row = refit(toy, degree, aux, target=target, legendre=True)
        if row[4] >= 1.0e-5 or row[3] < -1.0e-4:
            print("Check", i, row, flush=True)
        store.append(row)
        if (i + 1) % 250 == 0:
            print(cat, source, degree, i + 1, flush=True)
    out = base / "toys"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"degree_{slot}.npz",
        category=cat,
        source=source,
        target=target,
        values=store,
        degree=degree,
        previous=other,
    )


def summary(base):
    rows = []
    for slot in range(18):
        with np.load(base / "toys" / f"degree_{slot}.npz") as f:
            cat, source = str(f["category"]), str(f["source"])
            target, k = float(f["target"]), int(f["degree"])
            assert (
                cat == CATS[slot % 2]
                and source == SOURCES[(slot // 2) % 3]
                and k == 4 + slot // 6
            )
            b, _, dev, lr, edm, zero, shape, _ = f["values"].T
            with np.load(base / "toys" / f"enriched_{int(f['previous'])}.npz") as prev:
                assert source == str(prev["source"]) and cat == str(prev["category"])
                np.testing.assert_allclose(target, prev["target"], atol=0.01)
                cubic = prev["values"][: len(b), 0]
        ok = (
            (edm < 1.0e-5)
            & np.isfinite(b)
            & np.isfinite(lr)
            & np.isfinite(dev)
            & (lr >= -1.0e-4)
        )
        rows.append(
            dict(
                category=cat,
                source=source,
                order=k,
                n=len(b),
                failed=(~ok).sum(),
                bias=b[ok].mean() - target,
                sd=b[ok].std(ddof=1),
                coverage=(lr[ok] <= 1.0).mean(),
                at_limit=((zero[ok] + shape[ok]) > 0).mean(),
                sd_change=(b[ok] - cubic[ok]).std(ddof=1),
            )
        )
        print(rows[-1], flush=True)
    csv_write(base / "flexibility_toys.csv", rows)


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
