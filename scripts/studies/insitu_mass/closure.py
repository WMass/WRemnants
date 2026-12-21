"""Inject nonprompt mass shapes into nominal prompt MC and refit the mixture."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from inputs import FAIL, SIGNS, Grid, choices
from massfit import MassModel, Shape, indices, merge
from prepare import BASE, csv_write
from scan import summarise


def influence(model, sol):
    """Derivative of the fitted B wrt data by implicit differentiation."""
    x = sol.x
    p, dp, m, v = model.components(x)
    mu = p * x[0] + m.sum(axis=0)
    var = v.sum(axis=0)
    n = model.s.data
    lam = model.expected(x)[-1]
    denom = np.sqrt((mu - var) ** 2 + 4 * n * var)
    r = 1 - n / np.maximum(1.0e-20, lam)
    rates = model.rates @ (m - 2 * r * v)
    jac = np.vstack([p, x[0] * dp, rates])
    return ((sol.cov[0] @ jac) / np.maximum(denom, 1.0e-20)) * model.mask


def shapes(grid, sign):
    """Return shape templates in raw event units and diagonal variances.

    The nonprompt templates are used only for closure and are not supplied
    to the OS data fits. The SS residual uses different events than OS.
    """
    exp = Shape(grid.edges, 1).evaluate([-0.8])[0]
    yield "exp", exp, np.zeros_like(exp)
    quad = Shape(grid.edges, 2).evaluate([-0.8, -0.55])[0]
    yield "exp2", quad, np.zeros_like(exp)
    cubic = Shape(grid.edges, 3).evaluate([-1.0, -0.5, 0.4])[0]
    yield "exp3", cubic, np.zeros_like(exp)
    yield "mix", *grid.np_mc(sign)
    for name, groups in [
        ("top_w", ["Top", "W"]),
        ("top", ["Top"]),
        ("qcd", ["QCD"]),
        ("wjets", ["W"]),
        ("non_dy", ["Top", "W", "QCD", "Diboson", "PhotonInduced"]),
    ]:
        yield name, *grid.np_mc(sign, groups)
    if sign == "OS":
        ss = grid.spectrum("SS")
        yield "ss_data", ss.data - ss.mc.sum(axis=0), ss.data + ss.var.sum(axis=0)


def evaluate(s, source, weights, variance, total, order, tails=False):
    """First-order shape-template uncertainty removes the fixed integral mode."""
    injected = weights * (total / weights.sum())
    y = s.mc.sum(axis=0) + injected
    if np.any(y < 0) or weights.sum() <= 0:
        raise ValueError(f"Negative Asimov support for {source}")
    model = MassModel(replace(s, data=y), order=order, tails=tails)
    sol = model.fit()
    stats = summarise(model, sol)
    response = influence(model, sol)
    response -= (response @ weights) / weights.sum()
    noise = np.sqrt(variance @ (response**2)) * total / weights.sum()
    bias = sol.x[0] - total
    return dict(
        target=total,
        fitted=sol.x[0],
        bias=bias,
        bias_pct=100 * bias / total,
        stat=sol.err[0],
        bias_sigma=bias / sol.err[0],
        template_err=noise,
        dev=2 * sol.nll,
        ndof=model.ndof,
        a=stats["a"],
        b=stats["b"],
        edm=sol.edm,
        boundary=stats["boundary"],
    )


def main(base):
    rows = []
    with np.load(base / "transfer.npz") as baseline:
        for cat in FAIL:
            grid = Grid(base, cat)
            for sign in SIGNS:
                spectrum = grid.spectrum(sign)
                total = (
                    baseline[cat].sum()
                    if sign == "OS"
                    else spectrum.data.sum() - spectrum.mc.sum()
                )
                for source, weights, variance in shapes(grid, sign):
                    binnings = choices(spectrum)
                    for name in (
                        "variable",
                        "uniform2",
                        "coarse",
                        "quantile9",
                        "anchored9",
                    ):
                        extensive = name == "variable"
                        if not extensive and source not in ("exp", "mix", "ss_data"):
                            continue
                        edges = binnings[name]
                        idx = indices(spectrum.edges, edges)
                        w, v = merge(weights, idx), merge(variance, idx)
                        s = spectrum.rebin(edges)
                        # Never truncate negative template fluctuations bin by
                        # bin. Skip unphysical expected means and flag them.
                        if w.sum() <= 0 or np.any(
                            s.mc.sum(axis=0) + total * w / w.sum() < 0
                        ):
                            print(
                                "Skipped negative Asimov support",
                                cat,
                                sign,
                                name,
                                source,
                                flush=True,
                            )
                            continue
                        for order in (1, 2, 3):
                            for tails in (False, True) if extensive else (False,):
                                stats = evaluate(s, source, w, v, total, order, tails)
                                rows.append(
                                    dict(
                                        category=cat,
                                        sign=sign,
                                        source=source,
                                        binning=name,
                                        order=order,
                                        tails=tails,
                                        **stats,
                                    )
                                )
                                if source == "exp" and order == 1:
                                    np.testing.assert_allclose(
                                        stats["fitted"], total, rtol=1e-5
                                    )
                                if (
                                    extensive
                                    and source in ("mix", "ss_data")
                                    and not tails
                                ):
                                    print(
                                        cat,
                                        sign,
                                        source,
                                        order,
                                        "bias %",
                                        round(stats["bias_pct"], 2),
                                        "template spread",
                                        round(stats["template_err"], 2),
                                        flush=True,
                                    )
            del grid
    csv_write(base / "closure.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    main(parser.parse_args().base)
