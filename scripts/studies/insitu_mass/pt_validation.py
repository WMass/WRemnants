"""Validate the opposite-sign wide-bin fit with a separate continuum in each pT range."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from differential import Joint, np_components, regions
from inputs import VARIABLE, Grid
from massfit import indices, merge
from merged import EXAMPLE, WINDOWS, edges_for
from prepare import BASE, csv_write
from scan import pass_ratio

CATEGORIES = ("failHLT", "failID")
TRUTH = ("fitted", "mix", "ss_data")


def inputs(base, cat):
    g = Grid(base, cat)
    group, cuts = regions(g, "pt")
    samples = [g.spectrum("OS", group == i) for i in range(len(cuts))]
    with open(base / "by_pt.csv") as f:
        selected = [
            row
            for row in csv.DictReader(f)
            if row["category"] == cat
            and float(row["pt_high"]) - float(row["pt_low"]) < 39
        ]
    for r, c in zip(selected, cuts, strict=True):
        assert (float(r["pt_low"]), float(r["pt_high"])) == (c["pt_low"], c["pt_high"])
    return g, group, samples, np.array([float(r["direct"]) for r in selected])


def fit(samples, order=2, aux=None):
    m = Joint(samples, list(range(len(samples))), order)
    if aux is not None:
        m.locals[0].aux = aux
    sol = m.fit()
    return m, sol


def info(model, sol):
    variance = sol.cov[np.ix_(model.yields, model.yields)].sum()
    return dict(
        yield_np=sol.x[model.yields].sum(),
        error=np.sqrt(variance) if not sol.boundary else np.nan,
        dev=2 * sol.nll,
        ndof=model.ndof,
        edm=sol.edm,
        boundary=" ".join(sol.boundary),
    )


def variations(base):
    """Repeat the real-data four-pT fit with alternative edges or prompt shapes."""
    rows = []
    control = Grid(base, "nominal")
    correction = pass_ratio(control)
    for cat in CATEGORIES:
        grid, group, samples, ref = inputs(base, cat)
        for left, right in WINDOWS:
            for width in (0.5, 2.5, 5.0):
                edges = edges_for(left, right, width)
                spectra = [s.rebin(edges) for s in samples]
                # The broadest central bin and 5 GeV tails leave only five
                # bins per spectrum. Do not fit an exactly saturated cubic.
                for order in (1, 2, 3):
                    if len(edges) - 1 <= order + 2:
                        continue
                    models = {"base": spectra}
                    if (left, right, width) == EXAMPLE and order == 2:
                        for key, shift in [
                            ("tail_up", 0.01),
                            ("tail_down", -0.01),
                            ("pass_shape", 0.0),
                        ]:
                            changed = []
                            for i, s in enumerate(spectra):
                                outside = (edges[1:] <= left) | (edges[:-1] >= right)
                                ratio = 1.0 + outside * shift
                                if key == "pass_shape":
                                    # Transfer the shape-only correction from
                                    # the independent pooled pass control.
                                    corr = np.repeat(
                                        correction,
                                        np.diff(indices(grid.edges, VARIABLE)),
                                    )
                                    z = samples[i].mc[0]
                                    ratio = (
                                        merge(z * corr, indices(grid.edges, edges))
                                        / s.mc[0]
                                    )
                                mc, var = s.mc.copy(), s.var.copy()
                                mc[0] *= ratio
                                var[0] *= ratio**2
                                changed.append(replace(s, mc=mc, var=var))
                            models[key] = changed
                    for name, altered in models.items():
                        m, sol = fit(altered, order)
                        row = dict(
                            category=cat,
                            left=left,
                            right=right,
                            width=width,
                            variation=name,
                            order=order,
                            reference=ref.sum(),
                            **info(m, sol),
                        )
                        rows.append(row)
                        print(
                            cat,
                            left,
                            right,
                            width,
                            name,
                            order,
                            round(row["yield_np"]),
                            row["dev"],
                            row["ndof"],
                            row["edm"],
                            row["boundary"],
                            flush=True,
                        )
    csv_write(base / "pt_variations.csv", rows)


def trials(base, slot, n):
    cat = CATEGORIES[slot % 2]
    source = TRUTH[(slot // 2) % 3]
    grid, group, raw, ref = inputs(base, cat)
    edges = edges_for(*EXAMPLE)
    s = [x.rebin(edges) for x in raw]
    m, sol = fit(s)
    if sol.boundary or sol.edm > 1.0e-6:
        raise ValueError("Check the data fit")
    if source == "fitted":
        truth = []
        for local, idx in zip(m.locals, m.mapping):
            x = sol.x[idx]
            _, _, mp, lam = local.expected(x)
            scales = np.exp(x[local.i_rate :] @ local.rates)
            truth.append((mp / scales[:, None], lam))
        centres = sol.x[m.mapping[0][m.locals[0].i_pull :]]
        target = sol.x[m.yields]
    else:
        if source == "mix":
            vals = np_components(grid, group)[:, :, 0]
            b = merge(vals, indices(grid.edges, edges))
            with np.load(base / "transfer.npz") as f:
                b *= f[cat].sum() / b.sum()
        else:
            ss = [grid.spectrum("SS", group == i).rebin(edges) for i in range(len(s))]
            b = np.stack([x.data - x.mc.sum(axis=0) for x in ss])
            b *= (ref / b.sum(axis=1))[:, None]
        truth = [(x.mc, x.mc.sum(axis=0) + y) for x, y in zip(s, b)]
        target = b.sum(axis=1)
        centres = np.zeros(4)
    rng = np.random.default_rng([261221, 608, slot])
    entries = []
    for i in range(n):
        toys = [
            replace(
                x,
                data=rng.poisson(lam).astype(float),
                mc=rng.normal(mc, np.sqrt(x.var)),
            )
            for x, (mc, lam) in zip(s, truth)
        ]
        mod, result = fit(toys, aux=rng.normal(centres, 1.0))
        r = info(mod, result)
        entries.append(
            [
                r["edm"],
                r["dev"],
                len(result.boundary),
                r["yield_np"],
                r["error"],
                *result.x[mod.yields],
            ]
        )
        if (i + 1) % 100 == 0:
            print(slot, cat, source, i + 1, flush=True)
    out = base / "toys"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"pt_{slot}.npz",
        observed=2 * sol.nll,
        store=entries,
        source=source,
        cat=cat,
        target=target,
        slot=slot,
    )


def summary(base):
    rows = []
    for i in range(6):
        chunks = []
        for slot in (i, i + 6):
            with np.load(base / "toys" / f"pt_{slot}.npz") as f:
                assert slot == int(f["slot"])
                if not chunks:
                    target, observed = f["target"], float(f["observed"])
                    cat, source = str(f["cat"]), str(f["source"])
                assert cat == str(f["cat"]) and source == str(f["source"])
                np.testing.assert_allclose(target, f["target"], rtol=1.0e-4)
                np.testing.assert_allclose(observed, float(f["observed"]), atol=0.001)
                chunks.append(f["store"])
        a = np.concatenate(chunks)
        good = (a[:, 0] < 1.0e-5) & np.isfinite(a[:, 1]) & np.isfinite(a[:, 3])
        d, limit, b = a[good, 1], a[good, 2], a[good, 3]
        q = np.quantile(b, [0.16, 0.50, 0.84])
        p = (1 + np.sum(d >= observed)) / (len(d) + 1) if source == "fitted" else np.nan
        details = {
            f"bias_{k}": v for k, v in enumerate(a[good, 5:].mean(axis=0) - target)
        }
        rows.append(
            dict(
                category=cat,
                source=source,
                n=len(a),
                failed=(~good).sum(),
                limit=(limit > 0).mean(),
                target=target.sum(),
                bias=b.mean() - target.sum(),
                sd=b.std(ddof=1),
                q16=q[0],
                q50=q[1],
                q84=q[2],
                pvalue=p,
                observed_dev=observed,
                **details,
            )
        )
        print(
            cat,
            source,
            "p",
            p,
            "bias",
            rows[-1]["bias"],
            "failed",
            rows[-1]["failed"],
            "limit",
            rows[-1]["limit"],
        )
    csv_write(base / "pt_toys.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--slot", type=int)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.slot is not None:
        trials(args.base, args.slot, args.trials)
    elif args.summary:
        summary(args.base)
    else:
        variations(args.base)
