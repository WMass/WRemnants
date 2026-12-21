"""Mass bin occupancy and an expected-information comparison on real probe grids."""

import argparse
from pathlib import Path

import numpy as np
from inputs import COARSE, FAIL, SIGNS, VARIABLE, Grid
from massfit import PROCS, RATE_FACTORS, Shape, indices
from prepare import BASE, csv_write


def cells(grid, level):
    """Return a contiguous group index for each native probe cell."""
    centre = grid.centres
    if level == "native":
        return np.arange(grid.ncell)
    if level == "inclusive":
        return np.zeros(grid.ncell, dtype=int)
    axes = []
    if level == "regional":
        axes += [np.digitize(abs(centre["eta"]), [0.6, 1.2, 1.8])]
        if "charge" in centre:
            axes += [centre["charge"].astype(int)]
    axes += [np.digitize(centre["pt"], [32, 38, 45])]
    if "recoUT_quantile" in centre and level != "pt":
        axes += [np.digitize(centre["recoUT_quantile"], [0.3, 0.7])]
    return np.unique(np.column_stack(axes), axis=0, return_inverse=True)[1].ravel()


def pool(array, index):
    result = np.zeros((int(index.max()) + 1, *array.shape[1:]), dtype=float)
    np.add.at(result, index, array)
    return result


def adaptive(expected, edges, n, anchors=()):
    """Quantiles in each row. Repeated cuts are flagged as zero-width slots."""
    bounds = indices(edges, [60, *anchors, 120])
    cuts = [np.zeros((len(expected), 1), dtype=int)]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        rate = np.maximum(expected[:, lo:hi], 0)
        empty = rate.sum(axis=1) == 0
        rate[empty] = np.diff(edges[lo : hi + 1])
        cdf = np.column_stack([np.zeros(len(rate)), np.cumsum(rate, axis=1)])
        for k in range(1, n):
            target = cdf[:, -1:] * (k / n)
            cuts.append(lo + np.abs(cdf - target).argmin(axis=1, keepdims=True))
        cuts.append(np.full((len(rate), 1), hi, dtype=int))
    return np.concatenate(cuts, axis=1)


def partition(array, cuts):
    """Sum bins for arbitrary per-row cuts. Axis 0 is the probe cell."""
    cs = np.cumsum(array, axis=-1)
    cs = np.concatenate([np.zeros_like(cs[..., :1]), cs], axis=-1)
    idx = cuts.reshape((len(cuts),) + (1,) * (cs.ndim - 2) + (-1,))
    return np.diff(np.take_along_axis(cs, idx, axis=-1), axis=-1)


def information(os_mc, variance, fake, slope, free_z):
    """Local Gaussian/Fisher precision for a design study, not a fit.

    Float a common continuum rate and slope. Profile one Z normalization per
    OS cell and the four smaller MC rate nuisances. Only the *design* clamps
    negative individual predictions to zero when constructing expected counts.
    """
    others = np.stack(
        [os_mc[:, PROCS.index(k)] * np.log(v) for k, v in RATE_FACTORS.items()], axis=1
    )
    deriv = np.concatenate([fake[:, None], slope[:, None], others], axis=1)
    mu = np.maximum(os_mc, 0).sum(axis=1) + fake
    w = np.divide(
        1, mu + variance, out=np.zeros_like(mu), where=(mu + variance) > 1e-10
    )
    info = np.einsum("nia,nja,na->nij", deriv, deriv, w, optimize=True)
    if free_z:
        z = os_mc[:, 0]
        cross = np.einsum("nia,na->ni", deriv, z * w)
        norm = (z * z * w).sum(axis=1)
        info -= (
            cross[:, :, None]
            * cross[:, None, :]
            / np.maximum(norm[:, None, None], 1e-12)
        )
    joint = info.sum(axis=0)
    joint[2:, 2:] += np.eye(len(RATE_FACTORS))
    prec = np.linalg.inv(joint)
    # Individual rates here get the benefit of a known slope and fixed
    # minor backgrounds. Small values illustrate weak local separation.
    return np.sqrt(prec[0, 0]), np.sqrt(prec[1, 1]), np.mean(info[:, 0, 0] < 1.0)


def expected_continuum(grid, transfer, bounds):
    """Illustrative exponential per cell restricted to accessible mass.

    The bound is necessary but does not model the full selection efficiency.
    Pool these predictions only after integrating in each native cell.
    """
    unique, idx = np.unique(np.maximum(bounds.ravel(), 60.0), return_inverse=True)
    probabilities, gradients = [], []
    for minimum in unique:
        p, dp = Shape(grid.edges, 1, minimum=minimum).evaluate([-0.8])
        probabilities.append(p)
        gradients.append(dp[0])
    rate = transfer.reshape(-1, 1)
    return rate * np.asarray(probabilities)[idx], rate * np.asarray(gradients)[idx]


def run_one(grid, sign, level, transfer, continuum):
    j = SIGNS.index(sign)
    cell = cells(grid, level)
    y = pool(grid.data[..., j], cell)
    total = y.sum(axis=1)
    m = pool(np.moveaxis(grid.prompt[0, ..., j], 1, 0), cell)
    v = pool(grid.prompt[1, ..., j].sum(axis=0), cell)
    p = Shape(grid.edges, 1).evaluate([-0.8])[0]
    # OS reference is the nominal prefit template from the previous setup.
    # SS is an occupancy comparison only, using a fixed exponential to set cuts.
    rate = pool(transfer.ravel(), cell)
    b, db = (pool(v, cell) for v in continuum)
    expected = m.sum(axis=1) + b if sign == "OS" else np.broadcast_to(p, y.shape)

    def fixed(edges):
        return np.broadcast_to(indices(grid.edges, edges), (len(y), len(edges)))

    strategies = {
        "one": fixed([60, 120]),
        "fine": fixed(grid.edges),
        "uniform2": fixed(np.linspace(60, 120, 31)),
        "uniform5": fixed(np.linspace(60, 120, 13)),
        "variable": fixed(VARIABLE),
        "three": fixed([60, 80, 100, 120]),
        "uniform10": fixed(np.linspace(60, 120, 7)),
        "quantile6": adaptive(expected, grid.edges, 6),
        "anchored6": adaptive(expected, grid.edges, 2, (80, 100)),
        "coarse": fixed(COARSE),
        "quantile9": adaptive(expected, grid.edges, 9),
        "anchored9": adaptive(expected, grid.edges, 3, (80, 100)),
        "anchored18": adaptive(expected, grid.edges, 6, (80, 100)),
    }
    for name, cut in strategies.items():
        positive = np.diff(cut) > 0
        obs = partition(y, cut)
        np.testing.assert_array_equal(obs.sum(axis=1), total)
        count = obs[positive]
        rel, slope, poor = np.nan, np.nan, np.nan
        if sign == "OS" and name != "one":
            f = partition(b, cut)
            np.testing.assert_allclose(f.sum(axis=1), rate, atol=1e-9)
            rel, slope, poor = information(
                partition(m, cut), partition(v, cut), f, partition(db, cut), True
            )
        yield dict(
            category=grid.cat,
            sign=sign,
            grid=level,
            binning=name,
            cells=len(total),
            bins=count.size,
            median_bins=np.median(positive.sum(axis=1)),
            median=np.median(count),
            p05=np.quantile(count, 0.05),
            mean=count.mean(),
            frac_zero=np.mean(count == 0),
            frac_lt5=np.mean(count < 5),
            frac_cell_any_empty=np.mean(((obs == 0) & positive).any(axis=1)),
            frac_cells_lt3bins=np.mean(positive.sum(axis=1) < 3),
            expected_rel_error=rel,
            expected_slope_error=slope,
            weak_cells=poor,
        )


def main(base):
    rows = []
    with np.load(base / "transfer.npz") as transfer, np.load(
        base / "geometry.npz"
    ) as domain:
        for cat in FAIL:
            grid = Grid(base, cat)
            # The comparison includes signed nonprompt Top MC. The design
            # needs physical continuum probabilities, preserving the total.
            reference = np.maximum(0.0, transfer[cat])
            reference *= transfer[cat].sum() / reference.sum()
            continuum = expected_continuum(grid, reference, domain[cat + "_bound"])
            for sign in SIGNS:
                for level in ("inclusive", "pt", "kinematic", "regional", "native"):
                    rows.extend(run_one(grid, sign, level, reference, continuum))
                    print(cat, sign, level, flush=True)
            del grid
    csv_write(base / "occupancy.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    main(parser.parse_args().base)
