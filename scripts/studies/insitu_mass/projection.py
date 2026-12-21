"""Shape-independent necessary conditions on the nonprompt yield.

Project out one free Z normalization per probe region using its observed
count. At a specified total B the data remaining in any mass interval
after subtracting the other prompt and renormalized Z must be nonnegative.
The inclusive test needs no assumption about the distribution of B. The
native-cell version fixes the integrated probe fractions to a reference.
"""

import argparse
from pathlib import Path

import numpy as np
from inputs import FAIL, VARIABLE, Grid
from massfit import PROCS, RATE_FACTORS, indices, merge
from occupancy import cells, pool
from prepare import BASE, csv_write


def project(data, mc, var, reference):
    """Return signed residuals, their covariance and the Z subtraction.

    Arrays have dimensions (region, mass) or (region, process, mass).
    Conditional on the specified nonprompt totals, propagate the data,
    signed MC template fluctuations and correlated minor-rate priors through
    the subtraction. Common overall Z normalization drops out exactly.
    """
    z = mc[:, 0]
    znorm = z.sum(axis=1)
    if (znorm <= 0).any():
        raise ValueError("Missing Z MC support for a local normalization")
    p = z / znorm[:, None]
    other = mc[:, 1:].sum(axis=1)
    zdata = (data - other).sum(axis=1) - reference
    zfit = zdata @ p
    remaining = (data - other).sum(axis=0) - zfit
    # Each independent bin k in region j has response e_k - p_j.
    v = data + var[:, 1:].sum(axis=1) + (zdata / znorm)[:, None] ** 2 * var[:, 0]
    vx = v.T @ p
    cov = np.diag(v.sum(axis=0)) - vx - vx.T + p.T @ (v.sum(axis=1)[:, None] * p)
    for proc, factor in RATE_FACTORS.items():
        m = mc[:, PROCS.index(proc)]
        shift = (m.sum(axis=0) - m.sum(axis=1) @ p) * np.log(factor)
        cov += np.outer(shift, shift)
    np.testing.assert_allclose(
        remaining.sum(), reference.sum(), rtol=1.0e-8, atol=1.0e-6
    )
    np.testing.assert_allclose(cov.sum(axis=0), 0.0, atol=1.0e-6)
    return remaining, cov, zfit, reference @ p, zdata


def study(grid, ref):
    idx = indices(grid.edges, VARIABLE)
    y = merge(grid.data[:, :, 0], idx)
    m, v = [merge(np.moveaxis(a[..., 0], 1, 0), idx) for a in grid.prompt]
    # Physical reference fractions for this diagnostic only. No nonprompt
    # shape in mass is imposed, even when probing the yield inside the Z peak.
    ref_pos = np.maximum(ref.ravel(), 0.0)
    ref_pos *= ref.sum() / ref_pos.sum()
    intervals = list(zip(VARIABLE[:-1], VARIABLE[1:])) + [
        (75, 84),
        (70, 84),
        (80, 100),
        (87, 95),
    ]
    for level in ("inclusive", "pt", "kinematic", "regional", "native"):
        group = cells(grid, level)
        data, mc, var, rate = [pool(a, group) for a in (y, m, v, ref_pos)]
        rem, cov, z, added, zdata = project(data, mc, var, rate)
        for left, right in intervals:
            mask = (VARIABLE[:-1] >= left) & (VARIABLE[1:] <= right)
            b = rem[mask].sum()
            err = np.sqrt(mask @ cov @ mask)
            fraction = added[mask].sum() / rate.sum()
            # A central-value inequality, not a confidence interval.
            minimum = max(0.0, rate.sum() - b / fraction)
            yield dict(
                category=grid.cat,
                grid=level,
                cells=len(data),
                left=left,
                right=right,
                reference=rate.sum(),
                data=data[:, mask].sum(),
                z=z[mask].sum(),
                other=mc[:, 1:, mask].sum(),
                residual=b,
                error=err,
                ratio=b / err,
                fraction=fraction,
                minimum=minimum,
                negative_z=(zdata < 0).sum(),
            )


def main(base):
    rows = []
    with np.load(base / "transfer.npz") as ref:
        for cat in FAIL:
            rows.extend(study(Grid(base, cat), ref[cat]))
    csv_write(base / "projection.csv", rows)
    for row in rows:
        if row["grid"] in ("inclusive", "native") and (row["left"], row["right"]) == (
            75,
            84,
        ):
            print(
                row["category"],
                row["grid"],
                "residual",
                round(row["residual"], 1),
                "±",
                round(row["error"], 1),
                "minimum B",
                round(row["minimum"], 1),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    main(parser.parse_args().base)
