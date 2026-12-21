"""An exponential with a smooth low-mass turn-on as an alternative to a log polynomial."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from closure import influence
from inputs import FAIL, SIGNS, Grid, choices
from massfit import MassModel, Shape, indices, merge
from prepare import BASE, csv_write
from scipy.special import expit
from toys import heldout


class Shoulder(Shape):
    """f(m) ∝ exp(a*x) sigmoid((m-m0)/w), x=(m-90)/30.

    Internally b=(m0-90)/30, c=log(w/10). Reuse the per-bin quadrature.
    """

    def __init__(self, edges):
        super().__init__(edges, 3)

    def evaluate(self, coeffs):
        a, b, c = coeffs
        x = self.basis[0]
        scale = 3 * np.exp(-c)
        u = (x - b) * scale
        gate = expit(u)
        terms = self.weights * np.exp(a * x) * gate
        raw = terms.sum(axis=1)
        p = raw / raw.sum()
        partial = np.stack([x, (gate - 1) * scale, (gate - 1) * u])
        q = np.einsum("ijk,jk->ij", partial, terms) / raw.sum()
        return p, q - q.sum(axis=1, keepdims=True) * p


class ShoulderFit(MassModel):
    def __init__(self, spectrum, tails=False):
        super().__init__(spectrum, order=3, tails=tails)
        self.shape = Shoulder(spectrum.edges)
        # A falling high-mass tail, a turn-on centred below 90 GeV, and a
        # width between 1 and 30 GeV. A limit signals a weakly determined fit.
        self.bounds[1:4] = [(-6.0, 0.0), (-2.0, 0.0), (np.log(0.1), np.log(3.0))]

    def initial(self):
        x = super().initial()
        x[1:4] = [-1.15, -0.95, -0.5]
        return x


def fit(s, label, tails, target, weights=None, variance=None):
    if weights is not None:
        s = replace(s, data=s.mc.sum(axis=0) + target * weights / weights.sum())
    model = ShoulderFit(s, tails)
    sol = model.fit()
    if weights is None and label == "variable":
        lo, hi = model.interval(sol)
    else:
        lo, hi = np.nan, np.nan
    noise = np.nan
    if weights is not None and not sol.boundary:
        response = influence(model, sol)
        response -= (response @ weights) / weights.sum()
        noise = np.sqrt(variance @ (response**2)) * target / weights.sum()
    x = sol.x
    return dict(
        yield_np=x[0],
        error=sol.err[0],
        lo=lo,
        hi=hi,
        target=target,
        difference=x[0] - target,
        template_err=noise,
        decay_per_gev=-x[1] / 30,
        centre=90 + 30 * x[2],
        width=10 * np.exp(x[3]),
        dev=2 * sol.nll,
        ndof=model.ndof,
        edm=sol.edm,
        observed=s.data[~model.mask].sum() if tails else np.nan,
        withheld_difference=heldout(model, sol),
        boundary=" ".join(sol.boundary),
    )


def study(base):
    rows = []
    with np.load(base / "transfer.npz") as ref:
        for cat in FAIL:
            grid = Grid(base, cat)
            for sign in SIGNS:
                original = grid.spectrum(sign)
                target = (
                    ref[cat].sum()
                    if sign == "OS"
                    else original.data.sum() - original.mc.sum()
                )
                shapes = {"mix": grid.np_mc(sign)}
                if sign == "OS":
                    ss = grid.spectrum("SS")
                    shapes["ss_data"] = np.stack(
                        [ss.data - ss.mc.sum(axis=0), ss.data + ss.var.sum(axis=0)]
                    )
                for label in ("variable", "uniform2", "anchored9"):
                    edges = choices(original)[label]
                    s = original.rebin(edges)
                    for source in ["data", *shapes]:
                        args = (
                            []
                            if source == "data"
                            else merge(shapes[source], indices(grid.edges, edges))
                        )
                        for tails in (
                            (True, False) if label != "anchored9" else (False,)
                        ):
                            stats = fit(s, label, tails, target, *args)
                            rows.append(
                                dict(
                                    category=cat,
                                    sign=sign,
                                    source=source,
                                    binning=label,
                                    tails=tails,
                                    **stats
                                )
                            )
                            if label == "variable" and source == "data":
                                print(
                                    cat,
                                    sign,
                                    "tails",
                                    tails,
                                    "B",
                                    round(stats["yield_np"], 1),
                                    "D/dof",
                                    round(stats["dev"], 1),
                                    stats["ndof"],
                                    stats["boundary"],
                                    flush=True,
                                )
    csv_write(base / "turnon.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    study(p.parse_args().base)
