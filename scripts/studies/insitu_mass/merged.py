"""Keep a single central OS count and resolve only the two mass tails.

The central count determines the overall normalization together with the
tails. No relative information inside the central interval is available
to the fit. This is distinct from excluding those events altogether.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from closure import evaluate, shapes
from inputs import FAIL, Grid
from massfit import MassModel, indices, merge
from prepare import BASE, csv_write
from scan import summarise, variations
from toys import generate, refit

WINDOWS = [(80.0, 100.0), (75.0, 100.0), (75.0, 105.0), (70.0, 105.0), (70.0, 110.0)]
WIDTHS = (0.5, 2.5, 5.0)
ORDER = {"failIso": 1, "failHLT": 2, "failID": 2}
EXAMPLE = (70.0, 105.0, 2.5)


def edges_for(left, right, width):
    """Keep the entire domain. The most populated interval becomes one bin."""
    left_tail = np.arange(60.0, left + width / 2, width)
    right_tail = np.arange(right, 120.0 + width / 2, width)
    if left_tail[-1] != left or right_tail[-1] != 120.0 or right <= left:
        raise ValueError("Incompatible tail width or central interval")
    return np.r_[left_tail, right_tail]


def solve(s, order, interval=False):
    model = MassModel(s, order)
    sol = model.fit()
    if sol.edm >= 1.0e-6 or (order > 1 and sol.boundary):
        sol = model.refined(sol)
    return model, sol, summarise(model, sol, interval=interval)


def templates(grid, passed):
    """Replace only the main prompt Z sample for detector-response stresses."""
    for key, s in variations(grid, passed):
        if key in (
            "before_insitu",
            "pass_shape",
            "dy_unmatched_in_mc",
            "no_mc_stat",
            "tilt_1pct",
        ):
            yield key, s
    s = grid.spectrum("OS")
    with np.load(grid.base / "response.npz") as f:
        nominal = f[grid.cat + "_nominal"]
        for name in ("scaleUp", "scaleDown", "resolutionUp", "resolutionDown"):
            change = (f[grid.cat + "_" + name] - nominal).sum(axis=(2, 3))
            mc, var = s.mc.copy(), s.var.copy()
            mc[0] += change[0]
            var[0] += change[1]
            yield name, replace(s, mc=mc, var=var)


def sensitivity(grid, passed, bench):
    s = grid.spectrum("OS")
    modes = dict(templates(grid, passed))
    for left, right in WINDOWS:
        edges = edges_for(left, right, 2.5)
        spec = s.rebin(edges)
        checks = {key: x.rebin(edges) for key, x in modes.items()}
        outer = (edges[1:] <= left) | (edges[:-1] >= right)
        assert outer.sum() == len(spec.data) - 1
        for label, shift in [("tail_up", 0.01), ("tail_down", -0.01)]:
            mc, var = spec.mc.copy(), spec.var.copy()
            mc[0, outer] *= 1.0 + shift
            var[0, outer] *= (1.0 + shift) ** 2
            checks[label] = replace(spec, mc=mc, var=var)
        for order in [1, 2, 3]:
            _, _, central = solve(spec, order)
            for key, sample in checks.items():
                _, _, r = solve(sample, order)
                yield dict(
                    category=grid.cat,
                    left=left,
                    right=right,
                    width=2.5,
                    order=order,
                    variation=key,
                    reference=bench,
                    central=central["yield_np"],
                    change=r["yield_np"] - central["yield_np"],
                    **r,
                )


def study(base, all_checks):
    data, closure, changes = [], [], []
    passed = Grid(base, "nominal")
    with np.load(base / "transfer.npz") as ref:
        for cat in FAIL:
            grid = Grid(base, cat)
            total = ref[cat].sum()
            s = grid.spectrum("OS")
            mixtures = {
                key: (w, v)
                for key, w, v in shapes(grid, "OS")
                if key in ("mix", "ss_data", "non_dy")
            }
            for left, right in WINDOWS:
                for width in WIDTHS:
                    edges = edges_for(left, right, width)
                    spec = s.rebin(edges)
                    np.testing.assert_allclose(spec.data.sum(), s.data.sum())
                    target = spec.data[np.where(edges == left)[0][0]]
                    for order in (1, 2, 3):
                        if len(spec.data) <= order + 2:
                            continue
                        primary = width == 2.5 and (
                            order == 1 if cat == "failIso" else order in (1, 2, 3)
                        )
                        m, sol, r = solve(spec, order, interval=primary and all_checks)
                        args = dict(
                            category=cat,
                            left=left,
                            right=right,
                            width=width,
                            order=order,
                        )
                        data.append(
                            dict(**args, reference=total, central_data=target, **r)
                        )
                        if width == 2.5:
                            print(
                                cat,
                                left,
                                right,
                                order,
                                "B",
                                round(sol.x[0], 1),
                                "±",
                                round(sol.err[0], 1),
                                "D / dof",
                                round(2 * sol.nll, 2),
                                m.ndof,
                                sol.boundary,
                                flush=True,
                            )
                            if all_checks:
                                for source, (w, v) in mixtures.items():
                                    idx = indices(s.edges, edges)
                                    row = evaluate(
                                        spec,
                                        source,
                                        merge(w, idx),
                                        merge(v, idx),
                                        total,
                                        order,
                                    )
                                    closure.append(dict(**args, source=source, **row))
            if all_checks:
                changes.extend(sensitivity(grid, passed, total))
    csv_write(base / "merged.csv", data)
    if all_checks:
        csv_write(base / "merged_closure.csv", closure)
        csv_write(base / "merged_changes.csv", changes)


def bootstrap(base, slot, n):
    """Repeat the OS example with generated auxiliary data and refitted rates."""
    cat = FAIL[slot % 3]
    source = ["fitted", "exp3", "mix", "ss_data"][slot // 3]
    grid = Grid(base, cat)
    s = grid.spectrum("OS").rebin(edges_for(*EXAMPLE))
    k = ORDER[cat]
    m, sol, _ = solve(s, k)
    if sol.boundary or sol.edm > 1.0e-6:
        raise ValueError("Check the data fit before repeating it")
    if source == "fitted":
        _, _, mp, lam = m.expected(sol.x)
        scales = np.exp(sol.x[m.i_rate :] @ m.rates)
        truth = mp / scales[:, None]
        centres = sol.x[m.i_pull :]
        target = sol.x[0]
    else:
        with np.load(base / "transfer.npz") as ref:
            target = ref[cat].sum()
        raw = next(w for key, w, v in shapes(grid, "OS") if key == source)
        b = merge(raw, indices(grid.edges, s.edges))
        truth = s.mc
        lam = truth.sum(axis=0) + target * b / b.sum()
        centres = np.zeros_like(m.aux)
    rng = np.random.default_rng([261221, 512, slot])
    store = []
    for i in range(n):
        toy, aux = generate(s, rng, truth, lam, centres)
        store.append(refit(toy, k, aux, target=target))
        if (i + 1) % 250 == 0:
            print(cat, source, i + 1, flush=True)
    out = base / "toys"
    out.mkdir(exist_ok=True)
    np.savez_compressed(
        out / f"merged_{slot}.npz",
        category=cat,
        order=k,
        source=source,
        target=target,
        observed_dev=2 * sol.nll,
        values=store,
    )


def summary(base):
    rows = []
    for slot in range(12):
        with np.load(base / "toys" / f"merged_{slot}.npz") as f:
            cat, source = str(f["category"]), str(f["source"])
            assert cat == FAIL[slot % 3] and int(f["order"]) == ORDER[cat]
            b, err, dev, lr, edm, zero, shape, _ = f["values"].T
            target = float(f["target"])
            observed_dev = float(f["observed_dev"])
        good = (
            (edm < 1.0e-5)
            & np.isfinite(lr)
            & np.isfinite(dev)
            & np.isfinite(b)
            & (lr >= -1.0e-4)
        )
        p = (
            ((1 + np.sum(dev[good] >= observed_dev)) / (1 + good.sum()))
            if source == "fitted"
            else np.nan
        )
        row = dict(
            category=cat,
            source=source,
            order=ORDER[cat],
            target=target,
            observed_dev=observed_dev,
            n=len(b),
            failed=(~good).sum(),
            bias=b[good].mean() - target,
            sd=b[good].std(ddof=1),
            coverage=(lr[good] <= 1).mean(),
            zero=zero[good].mean(),
            shape=shape[good].mean(),
            pvalue=p,
        )
        rows.append(row)
        print(
            cat,
            source,
            "p",
            p,
            "bias",
            row["bias"],
            "coverage",
            row["coverage"],
            "failed",
            row["failed"],
        )
    csv_write(base / "merged_toys.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--slot", type=int)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.slot is not None:
        bootstrap(args.base, args.slot, args.trials)
    elif args.summary:
        summary(args.base)
    else:
        study(args.base, not args.data_only)
