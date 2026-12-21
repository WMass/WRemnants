"""Fast unit and Asimov tests for the mass-sideband likelihood."""

import unittest
from dataclasses import replace

import numpy as np
from differential import Joint
from massfit import (
    PROCS,
    MassModel,
    Shape,
    Spectrum,
    in_sidebands,
    indices,
    merge,
    profiled_poisson,
    quantiles,
)
from merged import EXAMPLE, WINDOWS, edges_for
from occupancy import adaptive, partition
from partition import PartitionFit, allocate
from projection import project
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import xlogy
from toys import heldout
from transfer_fit import Transfer
from turnon import Shoulder, ShoulderFit

EDGES = np.array([60, 64, 75, 80, 86, 89, 90, 91, 91.5, 92, 96, 100, 105, 120.0])


def asimov(sign, coeff=(-1.4,), yield_=1200.0):
    mid = (EDGES[1:] + EDGES[:-1]) / 2
    z = np.diff(EDGES) / (1 + ((mid - 91) / 2) ** 2)
    z = z / z.sum() * (100000 if sign == "OS" else 25)
    mc = np.stack(
        [z] + [np.diff(EDGES) * 0.05 * (i + 1) for i in range(len(PROCS) - 1)]
    )
    b = yield_ * Shape(EDGES, len(coeff)).evaluate(coeff)[0]
    data = mc.sum(axis=0) + b
    return Spectrum(EDGES, data, mc, 0.13 * mc, sign)


class TransferTest(unittest.TestCase):
    def test_infer_common_ratio(self):
        ss = [asimov("SS", yield_=400.0), asimov("SS", yield_=750.0)]
        os = [
            asimov("OS", coeff=[a], yield_=2.3 * y)
            for a, y in [(-0.45, 400.0), (-1.1, 750.0)]
        ]
        model = Transfer(os, ss, 1)
        x = model.initial()
        # Test the coupled score away from the minimum and nominal priors.
        x[model.pulls] = [0.4, -0.3, 0.2, -0.1]
        x[model.yields] *= 0.93
        step = np.maximum(np.abs(x), 1.0) * 1.0e-5
        numeric = np.array(
            [
                (model.loss(x + d)[0] - model.loss(x - d)[0]) / (2 * h)
                for d, h in zip(np.diag(step), step)
            ]
        )
        np.testing.assert_allclose(model.loss(x)[1], numeric, rtol=1.0e-6, atol=1.0e-5)
        result = model.fit()
        self.assertLess(result.nll, 1.0e-7)
        np.testing.assert_allclose(result.x[model.yields], [400.0, 750.0], rtol=1.0e-6)
        self.assertAlmostEqual(result.x[-1], 2.3, places=5)
        separate = Transfer(os, ss, 1, separate=True).fit()
        np.testing.assert_allclose(separate.x[-2:], [2.3, 2.3], rtol=1.0e-6)
        fixed = Transfer(os, ss, 1, fixed=1.3).fit()
        self.assertGreater(fixed.nll, 1.0)
        self.assertAlmostEqual(fixed.x[-1], 1.3)


class Integrals(unittest.TestCase):
    def test_orthogonal_shape(self):
        a, b, c = -0.8, -0.5, 0.35
        p, _ = Shape(EDGES, 3).evaluate([a, b, c])
        alternative = Shape(EDGES, 3, legendre=True)
        q, _ = alternative.evaluate([a + 3 * c / 5, 2 * b / 3, 2 * c / 5])
        np.testing.assert_allclose(p, q, atol=1.0e-13)
        coeff = np.array([a, b, c, 0.06, -0.14, 0.08])
        for degree in (4, 5, 6):
            shape = Shape(EDGES, degree, legendre=True)
            x = coeff[:degree]
            p, g = shape.evaluate(x)

            def f(m):
                return np.exp(
                    np.polynomial.legendre.legval((m - 90.0) / 30.0, np.r_[0.0, x])
                )

            y = np.array([quad(f, l, r)[0] for l, r in zip(EDGES, EDGES[1:])])
            np.testing.assert_allclose(p, y / y.sum(), rtol=1.0e-11)
            for k, d in enumerate(np.eye(degree) * 1.0e-5):
                np.testing.assert_allclose(
                    g[k],
                    (shape.evaluate(x + d)[0] - shape.evaluate(x - d)[0]) / 2.0e-5,
                    atol=1.0e-9,
                )
            s = asimov("SS")
            model = MassModel(
                replace(s, data=s.mc.sum(axis=0) + 3000.0 * p), degree, legendre=True
            )
            fit = model.fit()
            self.assertLess(fit.nll, 1.0e-8)
            np.testing.assert_allclose(
                fit.x[: 1 + degree], np.r_[3000.0, x], atol=5.0e-5, rtol=1.0e-6
            )

    def test_smooth_turn_on(self):
        shape = Shoulder(EDGES)
        coeff = np.array([-1.4, -0.91, -0.35])
        p, dp = shape.evaluate(coeff)

        def f(m):
            x = (m - 90) / 30
            return np.exp(coeff[0] * x) / (
                1 + np.exp(-3 * (x - coeff[1]) * np.exp(-coeff[2]))
            )

        w = np.array([quad(f, l, r)[0] for l, r in zip(EDGES[:-1], EDGES[1:])])
        np.testing.assert_allclose(p, w / w.sum(), rtol=1.0e-12)
        for k, step in enumerate(1.0e-5 * np.eye(3)):
            num = (
                shape.evaluate(coeff + step)[0] - shape.evaluate(coeff - step)[0]
            ) / 2.0e-5
            np.testing.assert_allclose(dp[k], num, atol=1.0e-8)
        s = asimov("SS")
        sol = ShoulderFit(replace(s, data=s.mc.sum(axis=0) + 15500 * p)).fit()
        np.testing.assert_allclose(sol.x[:4], [15500, *coeff], rtol=1.0e-5)

    def test_unequal_bins(self):
        for coeff in ([0], [1e-12], [-2.5], [5.9], [-4, -3], [1.0, 0.8, -1.6]):
            edges = np.array([60, 60.5, 90, 91, 120])
            obj = Shape(edges, len(coeff))
            p, dp = obj.evaluate(coeff)

            def density(m):
                return np.exp(np.polyval([*coeff[::-1], 0], (m - 90) / 30))

            integ = np.array(
                [
                    quad(density, a, b, epsabs=1e-12)[0]
                    for a, b in zip(edges[:-1], edges[1:])
                ]
            )
            np.testing.assert_allclose(p, integ / integ.sum(), rtol=5e-12)
            np.testing.assert_allclose(dp.sum(axis=1), 0, atol=1e-14)
            for k, d in enumerate(np.eye(len(coeff)) * 1.0e-5):
                num = (obj.evaluate(coeff + d)[0] - obj.evaluate(coeff - d)[0]) / 2.0e-5
                np.testing.assert_allclose(dp[k], num, atol=5e-10)

    def test_rebinning_and_quantiles(self):
        p, dp = Shape(EDGES, 1).evaluate([-0.7])
        edges = quantiles(EDGES, p, 2, anchors=[80, 100])
        self.assertTrue({60, 80, 100, 120} <= set(edges))
        idx = indices(EDGES, edges)
        expected, deriv = Shape(edges, 1).evaluate([-0.7])
        np.testing.assert_allclose(merge(p, idx), expected)
        np.testing.assert_allclose(merge(dp, idx), deriv)
        np.testing.assert_allclose(
            Shape(edges, 1).evaluate([0])[0], np.diff(edges) / 60
        )
        with self.assertRaises(ValueError):
            indices(EDGES, [60, 74.5, 120])
        with self.assertRaises(ValueError):
            in_sidebands(np.array([60, 81, 100, 120]))
        with self.assertRaises(ValueError):
            Shape([60, 80, 80, 120], 1)

    def test_kinematic_bound(self):
        for k in (1, 2, 3):
            obj = Shape(EDGES, k, minimum=81.2)
            p, dp = obj.evaluate([0.0] * k)
            np.testing.assert_allclose(
                p, np.diff(np.maximum(EDGES, 81.2)) / (120.0 - 81.2)
            )
            np.testing.assert_allclose(dp.sum(axis=1), 0.0, atol=1.0e-12)
            np.testing.assert_array_equal(dp[:, :3], 0.0)
            p, dp = obj.evaluate([-1.2] * k)
            self.assertAlmostEqual(p.sum(), 1.0)
            np.testing.assert_array_equal(p[:3], 0.0)

    def test_collapsed_quantiles(self):
        concentrated = np.zeros(len(EDGES) - 1)
        concentrated[5] = 1.0
        edges = quantiles(EDGES, concentrated, 9)
        # Cuts below the jump tie with the left endpoint at CDF=0.
        np.testing.assert_equal(edges, [60.0, 90.0, 120.0])
        anchored = quantiles(EDGES, concentrated, 3, (80.0, 100.0))
        self.assertTrue({60, 80, 100, 120} <= set(anchored))
        self.assertTrue((np.diff(anchored) > 0).all())
        self.assertLess(len(anchored), 10)

    def test_cell_quantiles(self):
        weights = np.stack(
            [np.diff(EDGES), np.zeros(len(EDGES) - 1), np.eye(len(EDGES) - 1)[4]]
        )
        cuts = adaptive(weights, EDGES, 3, (80, 100))
        self.assertTrue(np.all(np.diff(cuts, axis=1) >= 0))
        self.assertTrue(np.any(np.diff(cuts[2]) == 0))
        yields = partition(weights, cuts)
        np.testing.assert_allclose(yields.sum(axis=1), weights.sum(axis=1))
        for w, idx, y in zip(weights, cuts, yields):
            edges = quantiles(EDGES, w, 3, anchors=[80, 100])
            np.testing.assert_equal(EDGES[np.unique(idx)], edges)
            np.testing.assert_allclose(y[np.diff(idx) > 0], merge(w, np.unique(idx)))


class Likelihood(unittest.TestCase):
    def test_analytic_profile(self):
        for n, mu, v in [(0, 1, 2), (0, 9, 1), (3, -1.5, 4), (9, 10, 1), (100, 2, 3)]:
            ll, r, lam = profiled_poisson(np.array([n]), np.array([mu]), np.array([v]))

            def objective(x):
                return x - n + xlogy(n, n / max(x, 1e-100)) + (x - mu) ** 2 / (2 * v)

            result = minimize_scalar(
                objective, bounds=(0, 200), method="bounded", options={"xatol": 1e-10}
            )
            self.assertAlmostEqual(result.fun, ll[0], places=7)
            self.assertAlmostEqual(lam[0], mu - v * r[0], places=10)
        n = np.array([0.0, 0.0, 4.0])
        ll, r, lam = profiled_poisson(n, np.array([0.0, 3.0, 2.0]), np.zeros_like(n))
        np.testing.assert_equal(ll[:2], [0, 3])
        np.testing.assert_equal(r, [1, 1, -1])

    def test_gradients(self):
        for sign in ("SS", "OS"):
            for tails in (True, False):
                model = MassModel(asimov(sign), 2, tails=tails)
                x = model.initial()
                x[1:3] = [-0.5, -0.8]
                x[model.i_pull :] = [0.2, -0.4, 0.17, 0.63]
                steps = 1e-5 * np.maximum(1.0, np.abs(x))
                check = [
                    (model.loss(x + d)[0] - model.loss(x - d)[0]) / (2 * s)
                    for d, s in zip(np.diag(steps), steps)
                ]
                np.testing.assert_allclose(
                    model.loss(x)[1], check, rtol=2e-6, atol=5e-6
                )

    def test_recovery(self):
        for sign in ("SS", "OS"):
            for coeff in ([0.0], [-0.9], [-1.05, -0.45]):
                for tails in (True, False):
                    s = asimov(sign, coeff)
                    model = MassModel(s, len(coeff), tails=tails)
                    sol = model.fit()
                    self.assertLess(sol.edm, 1.0e-6)
                    self.assertFalse(sol.boundary)
                    np.testing.assert_allclose(
                        sol.x[: 1 + len(coeff)], [1200, *coeff], atol=5e-4, rtol=2e-6
                    )
                    self.assertLess(abs(sol.nll), 1.0e-6)
                    self.assertAlmostEqual(
                        model.expected(sol.x)[0].sum(), 1200.0, places=2
                    )

    def test_tail_fit_is_blind_to_core(self):
        s = asimov("OS")
        for window in [(80, 100), (86, 96)]:
            core = ~in_sidebands(s.edges, window)
            altered = replace(s, data=s.data + core * 1.0e7)
            x1 = MassModel(s, tails=True, window=window).fit().x
            x2 = MassModel(altered, tails=True, window=window).fit().x
            np.testing.assert_allclose(x1, x2, atol=1e-8)
            model = MassModel(altered, tails=True, window=window)
            self.assertAlmostEqual(
                heldout(model, model.fit()), 1.0e7 * core.sum(), delta=0.02
            )

    def test_profile_interval_and_zero(self):
        model = MassModel(asimov("SS"))
        sol = model.fit()
        lo, hi = model.interval(sol)
        self.assertLess(lo, sol.x[0])
        self.assertGreater(hi, sol.x[0])
        for b in [lo, hi]:
            self.assertAlmostEqual(model.profile(sol, b), 1.0, places=4)
        model = MassModel(asimov("OS", yield_=0))
        sol = model.fit()
        self.assertLess(sol.x[0], 1e-3)
        self.assertEqual(model.interval(sol)[0], 0.0)

    def test_joint_with_different_edges(self):
        spectra = [
            asimov("OS", [-1.2], 200.0),
            asimov("OS", [-1.2], 3000.0).rebin([60, 80, 90, 92, 100, 120]),
            asimov("OS", [0.1], 2000.0),
        ]
        model = Joint(spectra, [0, 0, 1])
        sol = model.fit()
        np.testing.assert_allclose(
            sol.x[model.yields], [200.0, 3000.0, 2000.0], atol=1.0e-3
        )
        self.assertFalse(sol.boundary)
        self.assertLess(sol.edm, 1.0e-6)
        self.assertAlmostEqual(sol.x[model.names.index("a_0")], -1.2, places=5)
        self.assertAlmostEqual(sol.x[model.names.index("a_1")], 0.1, places=5)
        x = sol.x.copy()
        x[model.names.index("Top")] = 1.7
        nll = sum(
            m.loss(x[idx], constrain=False)[0]
            for m, idx in zip(model.locals, model.mapping)
        )
        self.assertAlmostEqual(model.loss(x)[0] - nll, 0.5 * 1.7**2, places=6)

    def test_local_z_subtraction(self):
        mc = np.zeros((2, len(PROCS), 3))
        mc[:, 0] = [[15.0, 250.0, 50.0], [50.0, 140.0, 30.0]]
        mc[:, -1] = [[10.0, 20.0, 10.0], [2.0, 7.0, 3.0]]
        continuum = np.array([[55.0, 18.0, 12.0], [6.0, 20.0, 9.0]])
        z = mc[:, 0] * np.array([[1.6], [0.6]])
        obs = mc[:, -1] + z + continuum
        rates = continuum.sum(axis=1)
        residual, cov, pred, _, _ = project(obs, mc, np.zeros_like(mc), rates)
        np.testing.assert_allclose(residual, continuum.sum(axis=0))
        np.testing.assert_allclose(pred, z.sum(axis=0))
        np.testing.assert_allclose(cov.sum(axis=0), 0.0, atol=1.0e-10)
        self.assertTrue(np.all(np.linalg.eigvalsh(cov) > -1.0e-10))
        jac = []
        for d in np.eye(obs.size).reshape(-1, *obs.shape):
            jac.append(project(obs + d, mc, np.zeros_like(mc), rates)[0] - residual)
        np.testing.assert_allclose(
            np.array(jac).T @ np.diag(obs.ravel()) @ jac, cov, atol=1.0e-9
        )

    def test_prompt_split(self):
        s = asimov("OS", [-0.8])
        f = np.where(s.edges[1:] <= 86.0, 0.6, 0.05)
        part = np.stack((s.mc[0], s.var[0])) * f
        model = MassModel(replace(s, data=s.data - 0.25 * part[0]), split_z=part)
        sol = model.fit()
        self.assertFalse(sol.boundary)
        self.assertAlmostEqual(sol.x[0], 1200.0, places=3)
        self.assertAlmostEqual(
            np.exp(sol.x[model.names.index("logZpart")]), 0.75, places=6
        )
        np.testing.assert_allclose(model.mc.sum(axis=0), s.mc.sum(axis=0))
        np.testing.assert_allclose(model.var.sum(axis=0), s.var.sum(axis=0))

    def test_weak_shape_restarts(self):
        coeff = [-1.0, -0.5, 0.4]
        s = asimov("OS", coeff)
        model = MassModel(s, 3)
        start = model.initial()
        start[0] = 0.0
        start[1:4] = [-6.0, -6.0, 6.0]
        sol = model.refined(model.fit(start=start, multistart=False))
        np.testing.assert_allclose(sol.x[:4], [1200.0, *coeff], atol=1.0e-3)
        self.assertLess(sol.edm, 1.0e-6)
        self.assertAlmostEqual(model.profile(sol, 1200.0), 0.0, places=6)

    def test_merged_peak(self):
        edges = np.linspace(60.0, 120.0, 121)
        coeff = [-0.8, -0.55]
        mid = (edges[:-1] + edges[1:]) * 0.5
        z = 1.0 / (1.0 + ((mid - 91.0) / 2.0) ** 2)
        z *= 1.0e6 / z.sum()
        mc = np.stack([z] + [np.ones_like(z) for _ in PROCS[1:]])
        npart = 15000.0 * Shape(edges, len(coeff)).evaluate(coeff)[0]
        s = Spectrum(edges, mc.sum(axis=0) + npart, mc, 0.2 * mc, "OS")
        for left, right in WINDOWS:
            e = edges_for(left, right, 2.5)
            idx = indices(edges, e)
            np.testing.assert_allclose(
                merge(npart, idx), 15000.0 * Shape(e, len(coeff)).evaluate(coeff)[0]
            )
            self.assertEqual(np.count_nonzero(np.diff(e) > 2.5), 1)
        e = edges_for(*EXAMPLE)
        # A migration *inside* the central bin must leave the fit unchanged.
        alternate = s.data.copy()
        alternate[55] -= 100.0
        alternate[85] += 100.0
        merged = s.rebin(e)
        np.testing.assert_allclose(
            merged.data, replace(s, data=alternate).rebin(e).data, atol=1.0e-8
        )
        m = MassModel(merged, 2)
        self.assertEqual(m.mask.sum(), 11)
        np.testing.assert_allclose(
            m.fit().x[:3], [15000.0, *coeff], rtol=1.0e-6, atol=1.0e-4
        )
        with self.assertRaises(ValueError):
            edges_for(70.0, 105.0, 4.0)

    def test_free_partition(self):
        obs = np.array([[8.0, 36.0, 98.0], [92.0, 64.0, 2.0]])
        mu = np.array([[25.0, 25.0, 25.0], [45.0, 45.0, 45.0]])
        var = np.array([[2.0, 2.0, 2.0], [6.0, 6.0, 6.0]])
        b = np.array([32.0, 32.0, 32.0])
        required, parts, loss, _, _ = allocate(obs, mu, var, b)
        self.assertLess(required[0], 0.0)
        self.assertGreater(required[2], b[2])
        self.assertTrue(np.all(parts >= 0))
        np.testing.assert_allclose(parts.sum(axis=0), b)
        for i, total in enumerate(b):

            def objective(x):
                return profiled_poisson(
                    obs[:, i], mu[:, i] + [x, total - x], var[:, i]
                )[0].sum()

            result = minimize_scalar(objective, bounds=(0.0, total), method="bounded")
            best = min(result.fun, objective(0.0), objective(total))
            self.assertAlmostEqual(loss[:, i].sum(), best, places=7)
        with self.assertRaises(ValueError):
            allocate(0.0 * obs, mu, var, b)

    def test_partition_gradient(self):
        s = asimov("OS", [-1.0, -0.5, 0.4])
        f = np.where(s.edges[1:] <= 86.0, 0.6, 0.05)
        selected, rest = [
            replace(s, mc=s.mc * a, var=s.var * a, data=s.data * a)
            for a in (f, 1.0 - f)
        ]
        split = np.stack([selected.mc[0], selected.var[0]])
        model = PartitionFit(selected, rest, split)
        x = model.initial()
        x[:6] = [1200.0, -1.0, -0.5, 0.4, 0.0, 0.0]
        self.assertAlmostEqual(model.loss(x)[0], 0.0, places=7)
        x[model.i_rate : model.i_pull] = [-0.01, 0.1]
        x[model.i_pull :] = [0.14, 0.25, -0.16, 0.09]
        steps = 1.0e-5 * np.maximum(1.0, np.abs(x))
        check = [
            (model.loss(x + d)[0] - model.loss(x - d)[0]) / (2 * k)
            for d, k in zip(np.diag(steps), steps)
        ]
        np.testing.assert_allclose(model.loss(x)[1], check, rtol=2.0e-6, atol=5.0e-6)
        self.assertGreater(model.loss(x)[0], MassModel(s, 3, split_z=split).loss(x)[0])


if __name__ == "__main__":
    unittest.main()
