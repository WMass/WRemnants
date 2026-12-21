"""Can an inclusive OS fit describe the measured photon and isolation counts?

In each mass bin give the split between the two probe samples complete
freedom. Only the sum of the two nonnegative continua follows the analytic
density. This is a necessary test, with no MC prior on the split.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from inputs import VARIABLE, Grid
from massfit import MassModel, indices, merge, profiled_poisson
from prepare import BASE, csv_write
from response import DETECTOR
from scan import pass_ratio
from tags import flags


def allocate(data, prompt, var, b):
    """Profile a separate fraction of the nonprompt yield in each bin.

    For positive counts an interior solution equalizes the two Poisson
    scores. Thus the means after the MC pulls have to be proportional to
    the observed counts. The unconstrained solution follows from the
    inclusive profiled mean. Convexity gives the nearest physical endpoint
    when this would require a negative contribution in one class.
    """
    n = data.sum(axis=0)
    if np.any(data <= 0):
        raise ValueError("Use populated classes for this auxiliary fit")
    _, score, lam = profiled_poisson(n, prompt.sum(axis=0) + b, var.sum(axis=0))
    required = data[0] / n * lam - prompt[0] + var[0] * score
    allocated = np.clip(required, 0.0, b)
    parts = np.stack([allocated, b - allocated])
    loss, scores, fitted = profiled_poisson(data, prompt + parts, var)
    return required, parts, loss, scores, fitted


class PartitionFit(MassModel):
    """Same parameters as the pooled model, with a class-resolved likelihood."""

    def __init__(self, selected, rest, split_z, order=3):
        np.testing.assert_equal(selected.edges, rest.edges)
        data, mc, var = (
            np.stack([getattr(s, k) for s in (selected, rest)])
            for k in ("data", "mc", "var")
        )
        pooled = replace(
            selected, data=data.sum(axis=0), mc=mc.sum(axis=0), var=var.sum(axis=0)
        )
        super().__init__(pooled, order, split_z=split_z)
        self.counts = data
        if split_z is not None:

            def separate(values, main):
                other = values.copy()
                other[0, 0] -= main
                part = np.stack([main, np.zeros_like(main)])
                return np.concatenate([other, part[:, None, :]], axis=1)

            mc, var = separate(mc, split_z[0]), separate(var, split_z[1])
        if np.min(var) < -1.0e-7:
            raise ValueError("Invalid main Z partition")
        self.by_class, self.var_class = mc, np.maximum(var, 0.0)
        np.testing.assert_allclose(self.by_class.sum(axis=0), self.mc, atol=1.0e-7)
        np.testing.assert_allclose(self.var_class.sum(axis=0), self.var, atol=1.0e-7)

    def terms(self, x):
        p, dp = self.shape.evaluate(x[1 : self.i_rate])
        scales = np.exp(x[self.i_rate :] @ self.rates)[None, :, None]
        m, v = self.by_class * scales, self.var_class * scales**2
        return (
            p,
            dp,
            m,
            v,
            allocate(self.counts, m.sum(axis=1), v.sum(axis=1), x[0] * p),
        )

    def loss(self, x, constrain=True):
        p, dp, m, v, terms = self.terms(x)
        _, _, ll, r, _ = terms
        # At a constrained optimum any extra yield goes to the class
        # with the smaller score. In the interior the scores coincide.
        score = r.min(axis=0)
        g = np.empty_like(x)
        g[0] = p @ score
        g[1 : self.i_rate] = x[0] * (dp @ score)
        g[self.i_rate :] = self.rates @ (
            (m * r[:, None, :] - v * r[:, None, :] ** 2).sum(axis=(0, 2))
        )
        if not constrain:
            return ll.sum(), g
        u = x[self.i_pull :] - self.aux
        g[self.i_pull :] += u
        return ll.sum() + 0.5 * (u @ u), g


def study(base):
    cat = "failHLT"
    tag = Grid(base / "tags", cat)
    iso, photon = flags(tag)
    pick = (iso > 0) & (photon == 1)
    spectra = [tag.spectrum("OS", mask).rebin(VARIABLE) for mask in (pick, ~pick)]
    ratio = pass_ratio(Grid(base, "nominal"))
    with np.load(base / "response.npz") as f:
        idx = indices(f["edges"], VARIABLE)
        array = f[cat + "_nominal"]
        main = [
            merge(array[:, :, mask, :].sum(axis=(2, 3)), idx)
            for mask in (DETECTOR["probe_noniso"], ~DETECTOR["probe_noniso"])
        ]
    with open(base / "response_fits.csv") as f:
        original = {
            (r["shift"], r["split"]): r
            for r in csv.DictReader(f)
            if r["category"] == cat and r["order"] == "3"
        }
    rows, detail = [], []
    for shift, corr in [("nominal", np.ones_like(ratio)), ("pass_shape", ratio)]:
        modified = []
        factors = np.stack([corr, corr**2])
        for s, z in zip(spectra, main):
            mc, var = s.mc.copy(), s.var.copy()
            mc[0] += z[0] * (corr - 1.0)
            var[0] += z[1] * (corr**2 - 1.0)
            modified.append(replace(s, mc=mc, var=var))
        for split, zpart in [("none", None), ("probe_noniso", factors * main[0])]:
            joint = PartitionFit(*modified, zpart)
            pooled = MassModel(joint.s, 3, split_z=zpart)
            start = pooled.fit()
            previous = original[shift, split]
            np.testing.assert_allclose(
                2 * start.nll, float(previous["dev"]), atol=1.0e-4
            )
            np.testing.assert_allclose(
                start.x[0], float(previous["yield_np"]), atol=0.1
            )
            best = min((joint.fit(start.x), joint.fit()), key=lambda s: s.nll)
            for fit, sol in [("pooled", start), ("split", best)]:
                p, _, m, v, terms = joint.terms(sol.x)
                required, parts, ll, _, fitted = terms
                b = sol.x[0] * p
                dev = 2 * pooled.loss(sol.x)[0]
                full = 2 * joint.loss(sol.x)[0]
                delta = full - dev
                if delta < -1.0e-5 or best.nll < start.nll - 1.0e-5:
                    raise AssertionError(
                        "A more constrained fit cannot improve the pooled likelihood"
                    )
                inner = (required >= 0.0) & (required <= b)
                r = (
                    np.exp(sol.x[joint.names.index("logZpart")])
                    if zpart is not None
                    else 1.0
                )
                info = dict(category=cat, shift=shift, split=split, fit=fit)
                rows.append(
                    dict(
                        **info,
                        yield_np=sol.x[0],
                        error=sol.err[0],
                        zscale=np.exp(sol.x[joint.i_rate]),
                        relative=r,
                        selected=parts[0].sum(),
                        bins=inner.size,
                        impossible=(~inner).sum(),
                        negative=np.maximum(-required, 0.0).sum(),
                        excess=np.maximum(required - b, 0.0).sum(),
                        pooled_dev=dev,
                        dev=full,
                        delta=delta,
                        edm=sol.edm,
                        boundary=" ".join(sol.boundary)
                    )
                )
                print(
                    shift,
                    split,
                    fit,
                    "B",
                    round(sol.x[0], 1),
                    "D pooled / split",
                    round(dev, 1),
                    round(full, 1),
                    "at endpoint",
                    (~inner).sum(),
                    "EDM",
                    sol.edm,
                    flush=True,
                )
                for i, (lo, hi) in enumerate(zip(VARIABLE[:-1], VARIABLE[1:])):
                    detail.append(
                        dict(
                            **info,
                            left=lo,
                            right=hi,
                            data=joint.counts[0, i],
                            prompt=m[0, :, i].sum(),
                            prompt_var=v[0, :, i].sum(),
                            total_b=b[i],
                            required=required[i],
                            assigned=parts[0, i],
                            fitted=fitted[0, i],
                            data_rest=joint.counts[1, i],
                            prompt_rest=m[1, :, i].sum(),
                            fitted_rest=fitted[1, i],
                            dev=2 * ll[:, i].sum()
                        )
                    )
    csv_write(base / "partition.csv", rows)
    csv_write(base / "partition_bins.csv", detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    study(parser.parse_args().base)
