"""Reproducible coverage, bias and goodness-of-fit checks including MC statistics.

The binning comparisons use paired Poisson experiments. Edges are frozen
before fluctuation. At fixed mass templates their signed MC auxiliary
measurements and constrained nuisance centres fluctuate independently.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from inputs import FAIL, VARIABLE, Grid, choices
from massfit import MassModel, Shape
from prepare import BASE, csv_write


def generate(s, rng, true_mc, expected, pulls):
    toy = replace(
        s,
        data=rng.poisson(expected).astype(float),
        mc=rng.normal(true_mc, np.sqrt(s.var)),
    )
    return toy, rng.normal(pulls, 1.0)


def heldout(model, sol):
    """Observed minus predicted count for the bins excluded from the fit."""
    if model.mask.all():
        return np.nan
    omitted = ~model.mask
    return (model.s.data[omitted] - model.expected(sol.x)[-1][omitted]).sum()


def refit(s, order, aux, start=None, tails=False, target=None, legendre=False):
    model = MassModel(s, order, tails=tails, legendre=legendre)
    model.aux = aux
    if start is not None and start[0] < 1:
        start = None
    sol = model.fit(start=start, multistart=False)
    if sol.edm >= 1e-6 or sol.boundary or sol.x[0] < 0.4 * sol.err[0]:
        sol = model.fit()
    if sol.edm >= 1.0e-6 or (order > 1 and sol.boundary):
        sol = model.refined(sol)
    lr = np.nan
    if target is not None:
        if sol.boundary:
            cond, val = model.conditional(sol, target)
        else:
            cond, val = model.minimize(sol.x, fix=target)
        if val < sol.nll - 1e-5:
            # Any conditional solution is also a valid starting point for
            # the unconditional fit. A negative statistic flags a local mode.
            other = model.refined(model.fit(cond))
            if other.nll < sol.nll:
                sol = other
            cond, val = model.conditional(sol, target)
        lr = 2 * (val - sol.nll)
    return (
        sol.x[0],
        sol.err[0],
        2 * sol.nll,
        lr,
        sol.edm,
        int("B" in sol.boundary),
        int(
            any(c in sol.boundary for c in model.names[1 : model.i_rate])
            and "B" not in sol.boundary
        ),
        heldout(model, sol),
    )


def run(base, slot, n, seed):
    cat, mode = FAIL[slot % 3], slot // 3
    grid = Grid(base, cat)
    rng = np.random.default_rng([seed, slot])
    out = base / "toys"
    out.mkdir(exist_ok=True)
    store, checks = {}, {}
    if mode in (0, 3):
        s = grid.spectrum("OS")
        with np.load(base / "transfer.npz") as ref:
            target = ref[cat].sum()
        binnings = choices(s)
        points = [
            ("fine", 1, False),
            ("uniform10", 1, False),
            ("quantile9", 1, False),
            ("coarse", 1, False),
            ("anchored9", 1, False),
            ("variable", 1, False),
            ("variable", 2, False),
            ("variable", 1, True),
        ]
        # First compare binning with a correctly specified exponential. Then
        # inject a broad low-mass maximum inspired by the raw SS spectrum.
        label, coeff = (
            ("inject", [-0.8]) if mode == 0 else ("curved", [-1.0, -0.5, 0.4])
        )
        if mode == 3:
            points = [
                ("variable", 1, False),
                ("variable", 2, False),
                ("variable", 3, False),
                ("variable", 1, True),
                ("variable", 3, True),
                ("anchored9", 3, False),
                ("quantile9", 3, False),
                ("fine", 3, False),
            ]
        expected = (
            s.mc.sum(axis=0) + target * Shape(s.edges, len(coeff)).evaluate(coeff)[0]
        )
        for i in range(n):
            toy, aux = generate(s, rng, s.mc, expected, np.zeros(4))
            for name, order, tails in points:
                result = refit(
                    toy.rebin(binnings[name]), order, aux, target=target, tails=tails
                )
                key = f"{label}_OS_{name}_{order}_{int(tails)}"
                store.setdefault(key, []).append(result)
                checks[key] = target
            if i % 100 == 0:
                print(cat, mode, i, flush=True)
    elif mode in (1, 2):
        sign = "SS" if mode == 1 else "OS"
        for order, tails in (
            (1, False),
            (2, False),
            (3, False),
            (1, True),
            (2, True),
            (3, True),
        ):
            s = grid.spectrum(sign).rebin(VARIABLE)
            model = MassModel(s, order, tails=tails)
            fit = model.fit()
            if fit.edm >= 1.0e-6 or (order > 1 and fit.boundary):
                fit = model.refined(fit)
            _, _, mp, lam = model.expected(fit.x)
            scales = np.exp(fit.x[model.i_rate :] @ model.rates)
            true_mc = mp / scales[:, None]
            key = f"gof_{sign}_variable_{order}_{int(tails)}"
            checks[key] = 2 * fit.nll
            if tails:
                checks["withheld_" + key] = heldout(model, fit)
            for i in range(n):
                toy, aux = generate(s, rng, true_mc, lam, fit.x[model.i_pull :])
                result = refit(toy, order, aux, start=fit.x, tails=tails)
                store.setdefault(key, []).append(result)
            print(cat, key, "completed", n, flush=True)
    else:
        raise ValueError("slot must be 0 to 11")
    np.savez_compressed(
        out / f"toys_{slot}.npz",
        seed=seed,
        n=n,
        **store,
        **{f"target_{k}": v for k, v in checks.items()},
    )


def summary(base):
    rows = []
    for slot in range(12):
        cat = FAIL[slot % 3]
        with np.load(base / "toys" / f"toys_{slot}.npz") as data:
            for key in (
                k for k in data.files if k.startswith(("inject_", "gof_", "curved_"))
            ):
                mode, sign, binning, order, tails = key.split("_")
                target = float(data["target_" + key])
                b, err, dev, lr, edm, zero, shape, diff = data[key].T
                good = (edm < 1e-5) & np.isfinite(b) & np.isfinite(dev)
                if mode != "gof":
                    good &= np.isfinite(lr) & (lr >= -1e-4)
                valid = good & np.isfinite(err) & (err > 0) & (shape == 0)
                residual = (b[valid] - target) / err[valid]
                p, cov, bias, rms, pm, ps = [np.nan] * 6
                residual_data, residual_p, q16, q50, q84 = [np.nan] * 5
                if mode == "gof":
                    p = (1 + np.sum(dev[good] >= target)) / (1 + good.sum())
                    if int(tails):
                        residual_data = float(data["target_withheld_" + key])
                        delta = diff[good]
                        q16, q50, q84 = np.quantile(delta, [0.16, 0.50, 0.84])
                        residual_p = (1 + np.sum(abs(delta) >= abs(residual_data))) / (
                            1 + len(delta)
                        )
                else:
                    cov = np.mean(lr[good] <= 1)
                    bias = np.mean(b[good]) - target
                    rms = b[good].std(ddof=1)
                    pm, ps = residual.mean(), residual.std(ddof=1)
                rows.append(
                    dict(
                        category=cat,
                        sign=sign,
                        test=mode,
                        binning=binning,
                        order=order,
                        tails=bool(int(tails)),
                        seed=int(data["seed"]),
                        n=len(b),
                        valid=good.sum(),
                        failed=(~good).sum(),
                        boundary_zero=zero[good].mean(),
                        boundary_shape=shape[good].mean(),
                        target=target,
                        bias=bias,
                        sd=rms,
                        coverage=cov,
                        pull_mean_interior=pm,
                        pull_width_interior=ps,
                        pvalue=p,
                        withheld_diff=residual_data,
                        withheld_q16=q16,
                        withheld_q50=q50,
                        withheld_q84=q84,
                        withheld_p=residual_p,
                    )
                )
    csv_write(base / "toys.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--slot", type=int)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=261221)
    args = parser.parse_args()
    if args.slot is None:
        summary(args.base)
    else:
        run(args.base, args.slot, args.trials, args.seed)
