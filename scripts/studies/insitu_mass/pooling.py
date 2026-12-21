"""Test sharing the SS mass shape across disjoint fail categories within pT.

All shape comparisons give each sample an independent yield. No opposite-sign
counts or transfer factors enter this fit or the withheld-bin predictions.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from differential import Joint, regions
from inputs import FAIL, Grid, choices
from massfit import in_sidebands
from prepare import BASE, csv_write


def spectra(base):
    grouped = {}
    for cat in FAIL:
        grid = Grid(base, cat)
        group, cuts = regions(grid, "pt")
        for i, cut in enumerate(cuts):
            key = (cut["pt_low"], cut["pt_high"], cat)
            grouped[key] = grid.spectrum("SS", group == i)
    return grouped


def inputs(grouped, strategy="variable", sharing="pt", order=3):
    data, labels = [], []
    for i, ((low, _, cat), s) in enumerate(grouped.items()):
        data.append(s.rebin(choices(s)[strategy]))
        options = dict(
            pt=low,
            category=cat,
            independent=i,
            all=0,
            iso_slope=((low + 100 if cat == "failIso" else low), low, low)[:order],
        )
        labels.append(options[sharing])
    return data, labels


def predict(model, sol):
    """Predict each excluded count and propagate shared shape and rate errors."""
    rows, gradients = [], []
    for m, idx in zip(model.locals, model.mapping):
        x = sol.x[idx]
        p, dp, mc, var = m.components(x)
        core = ~in_sidebands(m.s.edges)
        obs = m.s.data[core].sum()
        pred = x[0] * p[core].sum() + mc[:, core].sum()
        g = np.zeros_like(sol.x)
        g[idx[0]] = p[core].sum()
        g[idx[1 : m.i_rate]] = x[0] * dp[:, core].sum(axis=1)
        g[idx[m.i_rate :]] = m.rates @ mc[:, core].sum(axis=1)
        gradients.append(g)
        rows.append(
            dict(
                yield_np=x[0],
                error=sol.err[idx[0]],
                observed=obs,
                predicted=pred,
                mc_var=var[:, core].sum(),
                difference=obs - pred,
                data=m.s.data.sum(),
                nfit=m.s.data[m.mask].sum(),
                empty=(m.s.data[m.mask] == 0).sum(),
            )
        )
    jac = np.asarray(gradients)
    cov = jac @ sol.cov @ jac.T + np.diag([r["mc_var"] for r in rows])
    for r, v in zip(rows, cov.diagonal()):
        r["pred_error"] = np.sqrt(v)
        r["pull"] = r["difference"] / np.sqrt(v + r["predicted"])
    return rows, cov


def study(base):
    rows, summary = [], []
    grouped = spectra(base)
    for strategy in ["variable", "anchored9", "anchored18"]:
        for sharing in ["pt", "category", "iso_slope", "independent", "all"]:
            for order in (1, 2, 3):
                if (strategy != "variable" or sharing != "pt") and order != 3:
                    continue
                data, labels = inputs(grouped, strategy, sharing, order)
                for tails in (False, True):
                    m = Joint(data, labels, order, tails=tails)
                    sol = m.fit()
                    args = dict(
                        binning=strategy, sharing=sharing, order=order, tails=tails
                    )
                    r = dict(
                        **args,
                        dev=2 * sol.nll,
                        ndof=m.ndof,
                        edm=sol.edm,
                        boundary=" ".join(sol.boundary),
                    )
                    summary.append(r)
                    if tails:
                        stats, _ = predict(m, sol)
                        for (low, high, cat), rec in zip(grouped, stats):
                            rows.append(
                                dict(
                                    **args,
                                    category=cat,
                                    pt_low=low,
                                    pt_high=high,
                                    **rec,
                                )
                            )
                    print(
                        strategy,
                        order,
                        sharing,
                        "tails",
                        tails,
                        round(2 * sol.nll, 2),
                        m.ndof,
                        "EDM",
                        sol.edm,
                        sol.boundary,
                        flush=True,
                    )
    csv_write(base / "pooling.csv", summary)
    csv_write(base / "pooling_bins.csv", rows)


def simulate(base, slot, n):
    """Bootstrap the SS tails, conditioning on the simultaneous fitted model."""
    grouped = spectra(base)
    data, labels = inputs(grouped)
    m = Joint(data, labels, 3, tails=True)
    fit = m.fit()
    if fit.boundary or fit.edm > 1.0e-6:
        raise RuntimeError("Invalid fitted model for bootstrap")
    obs, cov = predict(m, fit)
    target = np.array([r["difference"] for r in obs])
    # A fixed metric for all trials. Refitting after each fluctuation
    # calibrates the distribution including correlations and small counts.
    weight = np.linalg.inv(cov + np.diag([r["predicted"] for r in obs]))
    truth = []
    for local, idx in zip(m.locals, m.mapping):
        x = fit.x[idx]
        _, _, mp, lam = local.expected(x)
        scales = np.exp(x[local.i_rate :] @ local.rates)
        truth.append((mp / scales[:, None], lam))
    centres = fit.x[m.mapping[0][m.locals[0].i_pull :]]
    rng = np.random.default_rng([261221, 411, slot])
    store = []
    for i in range(n):
        toy = [
            replace(
                s,
                data=rng.poisson(lam).astype(float),
                mc=rng.normal(mc, np.sqrt(s.var)),
            )
            for s, (mc, lam) in zip(data, truth)
        ]
        model = Joint(toy, labels, 3, tails=True)
        model.locals[0].aux = rng.normal(centres, 1.0)
        sol = model.fit()
        rows, _ = predict(model, sol)
        delta = np.array([r["difference"] for r in rows])
        store.append(
            [sol.edm, len(sol.boundary), 2 * sol.nll, delta @ weight @ delta, *delta]
        )
        if (i + 1) % 25 == 0:
            print(slot, i + 1, flush=True)
    dest = base / "toys"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        dest / f"pool_{slot}.npz",
        observed=[2 * fit.nll, target @ weight @ target, *target],
        cov=cov,
        weight=weight,
        store=store,
        slot=slot,
    )


def summary(base):
    records = []
    for slot in range(10):
        with np.load(base / "toys" / f"pool_{slot}.npz") as f:
            if int(f["slot"]) != slot:
                raise AssertionError(slot)
            if not records:
                test = f["observed"].copy()
            np.testing.assert_allclose(f["observed"], test, rtol=1.0e-4, atol=1.0e-3)
            records.append(f["store"])
    store = np.concatenate(records)
    good = (store[:, 0] < 1.0e-5) & np.isfinite(store).all(axis=1)
    common = dict(n=len(store), failed=(~good).sum(), limit=(store[good, 1] > 0).sum())
    rows = []

    def add(name, value, arr, two_sided=False):
        tail = abs(arr) >= abs(value) if two_sided else arr >= value
        q = np.quantile(arr, [0.16, 0.5, 0.84])
        rows.append(
            dict(
                test=name,
                observed=value,
                pvalue=(1 + tail.sum()) / (1 + len(arr)),
                q16=q[0],
                median=q[1],
                q84=q[2],
                **common,
            )
        )

    add("tails", test[0], store[good, 2])
    add("withheld", test[1], store[good, 3])
    grouped = spectra(base)
    for i, (lo, hi, cat) in enumerate(grouped):
        add(f"{cat}_{lo:g}_{hi:g}", test[2 + i], store[good, 4 + i], True)
    for cat in FAIL:
        select = np.array([key[2] == cat for key in grouped])
        add(cat, test[2:][select].sum(), store[good, 4:][:, select].sum(axis=1), True)
    csv_write(base / "pooling_toys.csv", rows)
    for r in rows[:2] + rows[-3:]:
        print(r["test"], r["observed"], "p", r["pvalue"], common)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--slot", type=int)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.slot is not None:
        simulate(args.base, args.slot, args.trials)
    elif args.summary:
        summary(args.base)
    else:
        study(args.base)
