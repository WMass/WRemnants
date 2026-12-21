"""Infer the OS/SS ratio from OS mass spectra and SS counts.

The likelihood for each pT range has a free residual SS yield S and
an OS analytic continuum with yield R*S. No prior on R, no SS shape
information. For trigger and isolation, move nonprompt top to the MC
prediction in both signs before relating their residual yields.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from differential import Joint, np_components, regions
from inputs import FAIL, Grid
from massfit import PROCS, indices, merge, profiled_poisson
from merged import EXAMPLE, ORDER, edges_for
from prepare import BASE, csv_write
from scipy.optimize import brentq


class Transfer(Joint):
    def __init__(self, os, ss, order, separate=False, fixed=None):
        if (
            not os
            or len(os) != len(ss)
            or any(s.sign != "OS" for s in os)
            or any(s.sign != "SS" for s in ss)
        ):
            raise ValueError("Pair each OS spectrum with its SS control")
        super().__init__(os, list(range(len(os))), order)
        self.ss_data = np.array([s.data.sum() for s in ss])
        self.ss_mc, self.ss_var = [
            np.stack([getattr(s, k).sum(axis=1) for s in ss], axis=1)
            for k in ("mc", "var")
        ]
        self.pulls = self.mapping[0][self.locals[0].i_pull :]
        self.rates = self.locals[0].rates[1:]
        self.ns = len(ss)
        self.nr = self.ns if separate else 1
        self.which = np.arange(self.ns) if separate else np.zeros(self.ns, dtype=int)
        self.ndof += self.ns - (self.nr if fixed is None else 0)
        for i in self.yields:
            self.names[i] = "S" + self.names[i][1:]
        self.names.extend([f"R_{i}" for i in range(self.nr)])
        self.bounds.extend([(0.0, None) if fixed is None else (fixed, fixed)] * self.nr)
        if fixed == 0:
            for k in self.shape_yields:
                self.bounds[k] = (0.0, 0.0)

    def initial(self):
        x = super().initial()
        x[self.yields] = np.maximum(1.0, self.ss_data - self.ss_mc.sum(axis=0))
        x[-self.nr :] = 1.6
        return x

    def parts(self, x):
        u = x[: -self.nr].copy()
        r = x[-self.nr :][self.which]
        u[self.yields] *= r
        scale = np.exp(x[self.pulls] @ self.rates)[:, None]
        m = self.ss_mc * scale
        v = self.ss_var * scale**2
        return u, r, m, v

    def loss(self, x):
        u, r, m, v = self.parts(x)
        value, g = super().loss(u)
        ss = x[self.yields]
        extra, score, _ = profiled_poisson(
            self.ss_data, m.sum(axis=0) + ss, v.sum(axis=0)
        )
        gr = np.bincount(self.which, weights=ss * g[self.yields])
        g[self.yields] = r * g[self.yields] + score
        g[self.pulls] += self.rates @ (m @ score - v @ score**2)
        return value + extra.sum(), np.r_[g, gr]

    def scale(self, x):
        u, r, m, v = self.parts(x)
        info = super().scale(u) ** -2
        ss = x[self.yields]
        inv = 1.0 / np.maximum(0.1, (m + v).sum(axis=0) + ss)
        ir = np.bincount(self.which, weights=ss**2 * info[self.yields])
        info[self.yields] = r**2 * info[self.yields] + inv
        info[self.pulls] += (self.rates @ m) ** 2 @ inv
        return 1.0 / np.sqrt(np.maximum(1.0e-10, np.r_[info, ir]))


def samples(g, level):
    group, cuts = (
        regions(g, level)
        if level == "pt"
        else (
            np.zeros(g.ncell, dtype=int),
            [dict(pt_low=26.0, pt_high=65.0, ut_low=0.0, ut_high=1.0)],
        )
    )
    np_mc = np_components(g, group)
    top = (
        g.origin("identified", "Top") + g.origin("unmatched", "Top")
        if g.cat != "failID"
        else None
    )
    observed, control, residual = [], [], []
    for i in range(len(cuts)):
        sel = group == i
        for j, (sign, out) in enumerate([("OS", observed), ("SS", control)]):
            s = g.spectrum(sign, sel)
            if top is not None:
                t, v = top[..., j][:, sel, :].sum(axis=1)
                s.mc[PROCS.index("Top")] += t
                s.var[PROCS.index("Top")] += v
                np_mc[i, :, j] -= t
            out.append(s)
        residual.append(np_mc[i, :, 0])
    return observed, control, residual, cuts


def variation(os, ss, nonprompt, ref, kind):
    left, right, width = EXAMPLE
    edges = edges_for(left, 110.0 if kind == "wide" else right, width)
    tails = (edges[1:] <= left) | (edges[:-1] >= right)
    for s, c, w in zip(os, ss, nonprompt, strict=True):
        d = s.rebin(edges)
        if kind in ("mix", "ss_data"):
            raw = w if kind == "mix" else c.data - c.mc.sum(axis=0)
            b = merge(raw, indices(s.edges, edges))
            n = ref * (c.data.sum() - c.mc.sum())
            # Subtraction in one isolation bin leaves -0.04 events. Use
            # a physical source density only for these illustrative injections.
            b = np.maximum(b, 0.0)
            if n <= 0 or b.sum() <= 0:
                raise ValueError("Need a positive residual in each transfer bin")
            d = replace(d, data=d.mc.sum(axis=0) + b * (n / b.sum()))
        if kind in ("up", "down"):
            f = 1.0 + (0.01 if kind == "up" else -0.01)
            d.mc[0, tails] *= f
            d.var[0, tails] *= f**2
        yield d


def analyse(spectra, ss, order, reference, interval):
    def solve(**kwargs):
        model = Transfer(spectra, ss, order, **kwargs)
        result = model.fit()
        if result.edm > 1.0e-5 or not np.isfinite(result.edm):
            raise RuntimeError(
                f"Bad ratio fit {kwargs} EDM {result.edm}, {result.boundary}"
            )
        return model, result

    model, sol = solve()
    independent = solve(separate=True)[1] if len(ss) > 1 else sol
    fixed = solve(fixed=reference)[1]
    os = Joint(spectra, list(range(len(spectra))), order).fit()
    if not np.isclose(independent.nll, os.nll, atol=1.0e-5, rtol=1.0e-6):
        raise AssertionError(
            f"Independent ratios should saturate the SS counts, {independent.nll} vs {os.nll}"
        )
    if independent.nll > sol.nll + 1.0e-6 or sol.nll > fixed.nll + 1.0e-6:
        raise AssertionError("Nonnested optima")
    r = sol.x[-1]
    low, high = np.nan, np.nan
    if interval:

        def score(r):
            return 2 * (solve(fixed=r)[1].nll - sol.nll) - 1.0

        low = 0.0 if score(0.0) <= 0.0 else brentq(score, 0.0, r, xtol=1.0e-5)
        h = r + max(1.0, sol.err[-1])
        while score(h) < 0.0 and h < 50:
            h = r + 2.0 * (h - r)
        high = brentq(score, r, h, xtol=1.0e-5)
    summary = dict(
        reference=reference,
        ratio=r,
        error=sol.err[-1],
        lo=low,
        hi=high,
        dev=2 * sol.nll,
        ndof=model.ndof,
        delta_common=2 * (sol.nll - independent.nll),
        delta_reference=2 * (fixed.nll - sol.nll),
        top_pull=sol.x[model.pulls[0]],
        edm=sol.edm,
        boundary=" ".join(sol.boundary),
    )
    rows = [
        dict(
            reference=reference,
            ratio=x,
            error=err,
            ss_residual=u,
            os_residual=u * x,
            boundary=" ".join(independent.boundary),
            edm=independent.edm,
        )
        for x, err, u in zip(
            independent.x[-len(ss) :],
            independent.err[-len(ss) :],
            independent.x[model.yields],
        )
    ]
    return summary, rows


def study(base):
    with open(base / "by_pt.csv") as f:
        factors = {r["category"]: float(r["ratio"]) for r in csv.DictReader(f)}
    tests, results = [], []
    for cat in FAIL:
        grid = Grid(base, cat)
        for level in (["pooled"] if cat == "failIso" else ["pooled", "pt"]):
            os, ss, mix, cuts = samples(grid, level)
            for kind in ("data", "mix", "ss_data", "up", "down", "wide"):
                obs = list(variation(os, ss, mix, factors[cat], kind))
                summary, values = analyse(
                    obs, ss, ORDER[cat], factors[cat], kind == "data"
                )
                key = dict(category=cat, level=level, source=kind)
                tests.append(dict(**key, **summary))
                results.extend(
                    dict(**key, **cut, **row)
                    for cut, row in zip(cuts, values, strict=True)
                )
                print(
                    cat,
                    level,
                    kind,
                    "R",
                    round(summary["ratio"], 3),
                    "D / dof",
                    round(summary["dev"], 2),
                    summary["ndof"],
                    "D common",
                    round(summary["delta_common"], 2),
                    summary["boundary"],
                    flush=True,
                )
    csv_write(base / "transfer_fit.csv", tests)
    csv_write(base / "transfer_regions.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    study(parser.parse_args().base)
