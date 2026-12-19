"""Check the deployed quantile model across complete polynomial patches and joins."""

from math import comb
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import BSpline

from wremnants.production import muon_calibration
from wremnants.utilities import common


def bernstein_transform(n):
    """Map samples at n+1 equally spaced points to Bernstein coefficients."""
    x = np.linspace(0, 1, n + 1)
    return np.linalg.inv(
        np.column_stack([comb(n, i) * x**i * (1 - x) ** (n - i) for i in range(n + 1)])
    )


P = bernstein_transform(3)
T = bernstein_transform(4)


def spans(knots, low, high):
    knots = np.unique(np.clip(knots, low, high))
    return zip(knots[:-1], knots[1:])


def lower_bound(u, dv, reach, limits, margin, a, b, l, h, depth=0):
    # The cubic reach bounds both moving junctions over this entire pT span.
    pt = np.linspace(a, b, 4)
    lower, upper = np.clip((P @ reach(pt)).max(axis=0), 1.5, limits) - margin
    l, h = max(l, -lower), min(h, upper)
    if l >= h:
        return np.inf
    # Q' has bidegree (3,4). Its range lies in the convex hull of these
    # coefficients. Subdivide if that hull does not establish positivity.
    slope = u(pt) @ dv(np.linspace(l, h, 5)).T
    bound = np.min(P @ slope @ T.T)
    if bound > 1.0e-9 or depth == 10 or slope[1, 2] <= 0:
        return bound
    return min(
        lower_bound(u, dv, reach, limits, margin, x, y, s, t, depth + 1)
        for x, y in [(a, (a + b) / 2), ((a + b) / 2, b)]
        for s, t in [(l, (l + h) / 2), ((l + h) / 2, h)]
    )


def test_core_monotonicity():
    with np.load(common.calib_filepaths["quantile_splines_file"]) as z:
        variant = z["variants"][0]
        for name in ("pix", "nopix"):
            (rank,) = z[f"ranks_{name}_{variant}"]
            prefix = f"{name}_{variant}_r{rank}_"
            data = {k[len(prefix) :]: z[k] for k in z if k.startswith(prefix)}
            pk = z[name + "_pknots"]
            margin = z[name + "_junction_margin"]
            assert data["ok"].all()
            for cell in np.ndindex(data["ok"].shape):
                nt = data["nt"][cell]
                tk = data["tknots"][cell][:nt]
                dv = BSpline(tk, data["V"][cell][: nt - 6], 5).derivative()
                u = BSpline(pk, data["U"][cell], 3)
                reach = BSpline(pk, data["Tcoef"][cell].T, 3)
                limits = data["T"][cell]
                bound = min(
                    lower_bound(u, dv, reach, limits, margin, a, b, l, h)
                    for a, b in spans(pk, *data["prange"][cell])
                    for l, h in spans(tk, -limits[0], limits[1])
                )
                assert np.isfinite(bound) and bound > 1.0e-9, (name, cell, bound)


def test_tail_joins():
    # A C3 quantile with positive slope has continuous f, f' and f''.
    helper = muon_calibration.make_response_weight_helper(SimpleNamespace())
    model = helper.response()
    with np.load(common.calib_filepaths["quantile_splines_file"]) as z:
        for name in ("pix", "nopix"):
            variant = z["variants"][0]
            (rank,) = z[f"ranks_{name}_{variant}"]
            prefix = f"{name}_{variant}_r{rank}_"
            for cell in [(0, 0), (24, 1), (47, 0)]:
                pk = z[name + "_pknots"]
                nt = z[prefix + "nt"][cell]
                v = BSpline(
                    z[prefix + "tknots"][cell][:nt], z[prefix + "V"][cell][: nt - 6], 5
                )
                pt = 38.0
                u = BSpline(pk, z[prefix + "U"][cell], 3)(pt)
                m = BSpline(pk, z[prefix + "M"][cell], 3)(pt)
                reach = BSpline(pk, z[prefix + "Tcoef"][cell].T, 3)(pt)
                joins = (
                    np.clip(reach, 1.5, z[prefix + "T"][cell])
                    - z[name + "_junction_margin"]
                )
                evaluate = model.muon(pt, *cell)
                for t in (-joins[0], joins[1]):
                    q = m + v(t) @ u
                    left, right = evaluate(q - 1.0e-12), evaluate(q + 1.0e-12)
                    assert left.f > 0 and right.f > 0
                    np.testing.assert_allclose(
                        [left.F, left.f, left.fp, left.fpp],
                        [right.F, right.f, right.fp, right.fpp],
                        rtol=1.0e-5,
                        atol=1.0e-6,
                    )
