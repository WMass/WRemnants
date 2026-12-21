"""Fit disjoint probe regions with local normalizations and shared mass shapes."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from inputs import FAIL, SIGNS, Grid, choices
from massfit import MassModel, curvature, indices, merge
from occupancy import cells, pool
from prepare import BASE, csv_write
from scipy.optimize import minimize


class Joint:
    """Combine multiple MassModels without duplicating the rate constraints."""

    def __init__(self, spectra, labels, order=1, tails=False, minima=None):
        if len(labels) != len(spectra) or not spectra:
            raise ValueError("One shape label is required per region")
        if minima is None:
            minima = np.full(len(spectra), 60.0)
        if len(minima) != len(spectra):
            raise ValueError("Need one lower bound per region")
        self.locals = [
            MassModel(s, order, tails=tails, minimum=lo)
            for s, lo in zip(spectra, minima)
        ]
        self.names, self.bounds, self.mapping = [], [], []
        self.shape_yields = defaultdict(list)
        for i, (local, tag) in enumerate(zip(self.locals, labels)):
            idx = []
            for k, (name, bounds) in enumerate(zip(local.names, local.bounds)):
                if name in ("B", "logZ"):
                    name += f"_{i}"
                elif 0 < k < local.i_rate:
                    tag_k = tag[k - 1] if isinstance(tag, tuple) else tag
                    name += f"_{tag_k}"
                if name not in self.names:
                    self.names.append(name)
                    self.bounds.append(bounds)
                idx.append(self.names.index(name))
                if 0 < k < local.i_rate:
                    self.shape_yields[idx[-1]].append(idx[0])
            self.mapping.append(np.array(idx))
        self.yields = np.array([idx[0] for idx in self.mapping])
        self.ndof = (
            sum(m.mask.sum() for m in self.locals)
            - len(self.names)
            + len(self.locals[0].aux)
        )

    def loss(self, x):
        value, grad = 0.0, np.zeros_like(x)
        for i, (local, idx) in enumerate(zip(self.locals, self.mapping)):
            nll, g = local.loss(x[idx], constrain=(i == 0))
            value += nll
            grad[idx] += g
        return value, grad

    def scale(self, x):
        info = np.zeros_like(x)
        for i, (local, idx) in enumerate(zip(self.locals, self.mapping)):
            info[idx] += local.scale(x[idx]) ** -2
            if i:
                info[idx[local.i_pull :]] -= 1.0
        return 1.0 / np.sqrt(np.maximum(info, 1.0e-10))

    def initial(self):
        x = np.zeros(len(self.names))
        for m, idx in zip(self.locals, self.mapping):
            x[idx] = m.initial()
        return x

    def fit(self, starts=()):
        start = self.initial()
        scale = self.scale(start)
        bounds = [
            (a / s, b / s if b is not None else None)
            for (a, b), s in zip(self.bounds, scale)
        ]

        def scaled(u):
            value, g = self.loss(scale * u)
            return value, g * scale

        seeds = []
        for a in (-0.8, -2.5, 0.8):
            x = start.copy()
            for k in self.shape_yields:
                if self.names[k].startswith("a_"):
                    x[k] = a
                elif a != -0.8:
                    x[k] = -0.5
            seeds.append(x)
        trials = []
        for x in [*seeds, *starts]:
            trials.append(
                minimize(
                    scaled,
                    x / scale,
                    jac=True,
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={
                        "ftol": 1.0e-13,
                        "gtol": 1.0e-8,
                        "maxiter": 800,
                        "maxls": 50,
                    },
                )
            )
        best = min(trials, key=lambda r: r.fun).x * scale
        sol = curvature(
            self.loss,
            best,
            self.scale(best),
            self.names,
            self.bounds,
            self.shape_yields,
        )
        # Sparse regions can land far from their starting rates. Rescale after
        # the first pass so very weak shape directions do not stall the fit.
        if sol.edm >= 1.0e-7:
            scale = np.clip(self.scale(best), 1.0e-7, 20 * self.scale(start))
            bounds = [
                (a / s, b / s if b is not None else None)
                for (a, b), s in zip(self.bounds, scale)
            ]
            refined = minimize(
                scaled,
                best / scale,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={
                    "ftol": 1.0e-14,
                    "gtol": 1.0e-9,
                    "maxiter": 2500,
                    "maxls": 80,
                    "maxcor": 40,
                },
            )
            if refined.fun <= sol.nll + 1.0e-10:
                y = refined.x * scale
                sol = curvature(
                    self.loss,
                    y,
                    self.scale(y),
                    self.names,
                    self.bounds,
                    self.shape_yields,
                )
        return sol


def regions(grid, level="kinematic"):
    group = cells(grid, level)
    result = []
    for i in np.unique(group):
        mask = group == i
        bounds = []
        for name in ("pt", "recoUT_quantile"):
            if name not in grid.axes:
                bounds.extend([0.0, 1.0])
                continue
            e = grid.axes[name]
            x = grid.centres[name][mask]
            bounds.extend(
                [e[np.searchsorted(e, x.min()) - 1], e[np.searchsorted(e, x.max())]]
            )
        result.append(
            dict(
                pt_low=bounds[0], pt_high=bounds[1], ut_low=bounds[2], ut_high=bounds[3]
            )
        )
    return group, result


def np_components(grid, group, both=False):
    v = np.zeros((2 if both else 1, int(group.max()) + 1, len(grid.edges) - 1, 2))
    with np.load(grid.file) as f:
        for name in f.files:
            if name.startswith(("identified_", "unmatched_")):
                values = f[name].reshape(2, grid.ncell, -1, 2)
                for k in range(len(v)):
                    v[k] += pool(values[k], group)
    return v if both else v[0]


def study(grid, reference, summary, detail, bounds, level, merged=False):
    group, cuts = regions(grid, level)
    minima = [bounds.ravel()[group == i].min() for i in range(len(cuts))]
    np_mc = np_components(grid, group)
    reference = pool(reference.ravel(), group)
    for j, sign in enumerate(SIGNS):
        raw = [grid.spectrum(sign, group == i) for i in range(len(cuts))]
        assert sum(s.data.sum() for s in raw) == grid.data[..., j].sum()
        strategies = ("merged",) if merged else ("variable", "anchored9", "quantile9")
        for strategy in strategies:
            if merged:
                from merged import EXAMPLE, edges_for

                rebinned = [s.rebin(edges_for(*EXAMPLE)) for s in raw]
            else:
                rebinned = [s.rebin(choices(s)[strategy]) for s in raw]
            for source in ("data", "mix"):
                if source != "data" and (
                    strategy not in ("variable", "merged") or sign == "SS"
                ):
                    continue
                specs, comparison = [], []
                for i, s in enumerate(rebinned):
                    if source == "mix":
                        b = merge(np_mc[i, :, j], indices(grid.edges, s.edges))
                        b *= reference.sum() / np_mc[..., j].sum()
                        s = replace(s, data=s.mc.sum(axis=0) + b)
                        target = b.sum()
                    elif sign == "SS":
                        target = s.data.sum() - s.mc.sum()
                    else:
                        target = reference[i]
                    comparison.append(target)
                    specs.append(s)
                configs = [("common", 1), ("common", 2), ("common", 3)]
                if merged:
                    configs = [
                        ("common", 1),
                        ("common", 2),
                        ("pt", 1),
                        ("slope_pt", 2),
                        ("pt", 2),
                    ]
                    if level == "pt":
                        configs += [("pt", 3)]
                elif strategy == "variable":
                    configs += [("pt", 1), ("pt", 2), ("pt", 3)]
                    if level == "kinematic":
                        configs += [
                            ("ut", 1),
                            ("ut", 3),
                            ("independent", 1),
                            ("no_threshold", 3),
                        ]
                for sharing, order in configs:
                    label = [
                        dict(
                            common=0,
                            no_threshold=0,
                            pt=r["pt_low"],
                            ut=r["ut_low"],
                            independent=i,
                            slope_pt=(r["pt_low"], 0),
                        )[sharing]
                        for i, r in enumerate(cuts)
                    ]
                    model = Joint(
                        specs,
                        label,
                        order,
                        minima=None if sharing == "no_threshold" else minima,
                    )
                    sol = model.fit()
                    bidx = model.yields
                    total = sol.x[bidx].sum()
                    cov = sol.cov[np.ix_(bidx, bidx)]
                    error = np.sqrt(cov.sum())
                    args = dict(
                        category=grid.cat,
                        sign=sign,
                        source=source,
                        grid=level,
                        binning=strategy,
                        sharing=sharing,
                        order=order,
                    )
                    summary.append(
                        dict(
                            **args,
                            regions=len(cuts),
                            yield_np=total,
                            error=error,
                            reference=sum(comparison),
                            zero=int((sol.x[bidx] < 1e-6).sum()),
                            dev=2 * sol.nll,
                            ndof=model.ndof,
                            edm=sol.edm,
                            boundary=" ".join(sol.boundary),
                        )
                    )
                    print(
                        grid.cat,
                        sign,
                        source,
                        strategy,
                        sharing,
                        order,
                        f"B={total:.1f} ± {error:.1f} D={2*sol.nll:.1f}/{model.ndof:d}",
                        f"EDM={sol.edm:.3g}",
                        sol.boundary,
                        flush=True,
                    )
                    for i, (m, idx) in enumerate(zip(model.locals, model.mapping)):
                        x, err = sol.x[idx], sol.err[idx]
                        detail.append(
                            dict(
                                **args,
                                region=i,
                                **cuts[i],
                                minimum=m.shape.minimum,
                                reference=comparison[i],
                                total=m.s.data.sum(),
                                min_count=m.s.data.min(),
                                empty=(m.s.data == 0).sum(),
                                yield_np=x[0],
                                error=err[0],
                                a=x[1],
                                a_err=err[1],
                                b=x[2] if order >= 2 else 0.0,
                                c=x[3] if order == 3 else 0.0,
                                zscale=np.exp(x[m.i_rate]) if m.free_z else 1.0,
                                dev=2 * m.loss(x, constrain=False)[0],
                            )
                        )


def main(base, merged=False):
    summary, detail = [], []
    with np.load(base / "transfer.npz") as ref, np.load(
        base / "geometry.npz"
    ) as domain:
        for category in FAIL:
            grid = Grid(base, category)
            for level in ["pt", "kinematic"] if category != "failID" else ["pt"]:
                study(
                    grid,
                    ref[category],
                    summary,
                    detail,
                    domain[category + "_bound"],
                    level,
                    merged,
                )
            del grid
    prefix = "merged_" if merged else ""
    csv_write(base / f"{prefix}differential.csv", summary)
    csv_write(base / f"{prefix}regions.csv", detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument(
        "--merged",
        action="store_true",
        help="Use one wide central count and 2.5 GeV tails",
    )
    args = parser.parse_args()
    main(args.base, args.merged)
