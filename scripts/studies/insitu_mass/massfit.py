"""Integrated mass shapes and profiled extended Poisson fits.

Yields always refer to the entire mass window, even when only the tails are
fitted. Input MC histograms are bin counts with sum-of-weights-squared errors.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import xlogy

LO, HI = 60.0, 120.0
PROCS = ("Zmumu", "Top", "Diboson", "QG", "GG", "Other")
RATE_FACTORS = {"Top": 1.06, "Diboson": 1.16, "QG": 1.25, "GG": 1.10}
QUAD_NODES, QUAD_WEIGHTS = np.polynomial.legendre.leggauss(20)


def check_edges(edges):
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("Expected strictly increasing mass edges")
    if not np.allclose(edges[[0, -1]], [LO, HI], rtol=0, atol=1e-8):
        raise ValueError("Mass edges must span the full 60–120 GeV window")
    return edges


def indices(original, target):
    """Every output edge must be an original bin boundary."""
    target = check_edges(target)
    original = check_edges(original)
    idx = np.abs(original[:, None] - target).argmin(axis=0)
    if not np.allclose(original[idx], target, rtol=0, atol=1e-8) or np.any(
        np.diff(idx) <= 0
    ):
        raise ValueError(f"Rebinning would split an existing bin at {target}")
    return idx


def merge(values, idx):
    if values.shape[-1] != idx[-1] or idx[0] != 0 or np.any(np.diff(idx) <= 0):
        raise ValueError("Indices must partition the last axis")
    return np.add.reduceat(values, idx[:-1], axis=-1)


def quantiles(edges, expected, n, anchors=()):
    """Nearest CDF cuts, separately within each interval delimited by anchors.

    n is the number of bins per interval. The reference is independent of
    observed counts. Signed MC fluctuations are truncated only for choosing
    edges. Do not invent sub-bin information if quantiles coincide.
    """
    edges = check_edges(edges)
    bounds = indices(edges, [LO, *anchors, HI])
    expected = np.asarray(expected, dtype=float)
    if n < 1 or len(expected) != len(edges) - 1 or not np.isfinite(expected).all():
        raise ValueError("Invalid quantile request")
    out = [0]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        mc = np.maximum(0.0, expected[lo:hi])
        if mc.sum() == 0:
            mc = np.diff(edges[lo : hi + 1])
        cdf = np.r_[0, mc.cumsum()]
        cuts = np.linspace(0.0, cdf[-1], n + 1)[1:-1]
        out.extend(lo + np.abs(cdf[:, None] - cuts).argmin(axis=0))
        out.append(hi)
    return edges[np.unique(out)]


def in_sidebands(edges, window=(80.0, 100.0)):
    left, right = window
    indices(edges, [LO, left, right, HI])
    return (edges[1:] <= left + 1e-8) | (edges[:-1] >= right - 1e-8)


def sinhc_log_derivative(t):
    """sinh(t)/t and its logarithmic derivative, regular through t=0."""
    t = np.asarray(t)
    small = np.abs(t) < 0.01
    u = np.where(small, 1.0, t)
    t2 = t * t
    val = np.where(small, 1 + t2 * (1 / 6 + t2 * (1 / 120 + t2 / 5040)), np.sinh(u) / u)
    deriv = np.where(
        small, t * (1 / 3 + t2 * (-1 / 45 + t2 * 2 / 945)), 1 / np.tanh(u) - 1 / u
    )
    return val, deriv


class Shape:
    """f(m) proportional to exp(a*x + b*x² + ...), x = (m-90)/30.

    For order one, use the exact integral including at zero slope. For higher
    orders use Gauss–Legendre integration in each physical mass interval.
    With legendre=True, replace x^k by the Legendre polynomial P_k(x).
    This keeps the same polynomial space with differently scaled coefficients.
    """

    def __init__(self, edges, order, midpoint=False, minimum=LO, legendre=False):
        self.edges = check_edges(edges)
        if order not in (1, 2, 3) and not (legendre and order in (4, 5, 6)):
            raise ValueError("Use order 1 to 3 or a Legendre expansion up to degree 6")
        self.legendre = legendre
        self.order = order
        if not np.isfinite(minimum) or minimum >= HI:
            raise ValueError("No available continuum phase space")
        # A known kinematic threshold can lie inside a measured mass bin.
        self.minimum = max(minimum, LO)
        x = (np.maximum(self.edges, self.minimum) - 90.0) / 30.0
        self.mid = (x[1:] + x[:-1]) / 2
        self.half = np.diff(x) / 2
        self.midpoint = midpoint
        if order > 1 or midpoint:
            nodes, weights = ([0.0], [2.0]) if midpoint else (QUAD_NODES, QUAD_WEIGHTS)
            coords = self.mid[:, None] + self.half[:, None] * nodes
            if legendre:
                # The constant is redundant once the integral is normalized.
                self.basis = np.moveaxis(
                    np.polynomial.legendre.legvander(coords, order), -1, 0
                )[1:]
            else:
                self.basis = np.array([coords**k for k in range(1, order + 1)])
            self.weights = self.half[:, None] * weights

    def evaluate(self, coeffs):
        if len(coeffs) != self.order:
            raise ValueError("Wrong number of shape parameters")
        if self.order == 1 and not self.midpoint:
            a = coeffs[0]
            factor, derivative = sinhc_log_derivative(a * self.half)
            raw = 2 * self.half * np.exp(a * self.mid) * factor
            means = (self.mid + self.half * derivative)[None, :]
        else:
            w = np.exp(np.einsum("i,ijk->jk", coeffs, self.basis)) * self.weights
            raw = w.sum(axis=1)
            means = np.einsum("ijk,jk->ij", self.basis, w) / np.where(raw > 0, raw, 1.0)
        prob = raw / raw.sum()
        return prob, prob * (means - (means @ prob)[:, None])


@dataclass
class Spectrum:
    edges: np.ndarray
    data: np.ndarray
    mc: np.ndarray
    var: np.ndarray
    sign: str

    def __post_init__(self):
        self.edges = check_edges(self.edges)
        if (
            self.mc.shape != (len(PROCS), len(self.edges) - 1)
            or self.mc.shape != self.var.shape
        ):
            raise ValueError("Inconsistent MC arrays")
        if self.data.shape != self.mc.shape[1:] or self.sign not in ("OS", "SS"):
            raise ValueError("Inconsistent data or sign")
        if np.any(self.data < 0) or np.any(self.var < 0):
            raise ValueError("Negative observations or variances")
        if not all(np.isfinite(v).all() for v in (self.data, self.mc, self.var)):
            raise ValueError("Nonfinite inputs")

    def rebin(self, target):
        idx = indices(self.edges, target)
        return replace(
            self,
            edges=np.asarray(target),
            data=merge(self.data, idx),
            mc=merge(self.mc, idx),
            var=merge(self.var, idx),
        )


def profiled_poisson(n, mu, var):
    """Poisson with independent Gaussian template errors, analytically profiled.

    Full multiplicative normal MC statistics give the same total variance
    for nonzero templates. Gaussian pulls can have either sign. The expected
    total is nonnegative. Return NLL relative to saturated data, dNLL/dmu and
    fitted counts. By the envelope theorem dNLL/dvar = -0.5*(dNLL/dmu)^2.
    """
    b = mu - var
    root = np.sqrt(b * b + 4 * n * var)
    lam = np.where(b >= 0, (b + root) / 2, 2 * n * var / np.where(b < 0, root - b, 1.0))
    safe = np.maximum(lam, 1e-100)
    score = np.where(lam > 0, 1 - n / safe, mu / np.where(var > 0, var, 1.0))
    score = np.where((n == 0) & (var == 0), 1.0, score)
    ll = lam - n + xlogy(n, n / safe) + 0.5 * var * score**2
    # A positive observation with no template support has infinite NLL at
    # zero continuum. Give the optimizer a direction back into the domain.
    bad = (var == 0) & ((mu < 0) | ((mu == 0) & (n > 0)))
    return np.where(bad, 1e8 - 1e8 * mu, ll), np.where(bad, -1e8, score), lam


def hessian(gradient, x, step):
    h = np.empty((len(x), len(x)))
    for i, delta in enumerate(step):
        shift = np.zeros_like(x)
        shift[i] = delta
        h[:, i] = (gradient(x + shift) - gradient(x - shift)) / (2 * delta)
    return (h + h.T) / 2


@dataclass
class Solution:
    x: np.ndarray
    nll: float
    cov: np.ndarray
    edm: float
    boundary: tuple
    condition: float

    @property
    def err(self):
        return np.sqrt(np.maximum(0, self.cov.diagonal()))


def curvature(loss, x, scale, names, bounds, shape_yields):
    """Hessian on the free subspace. Mark unidentifiable shapes explicitly."""
    value, g = loss(x)
    boundary = np.array(
        [
            ((xi - lo) < s * 1.0e-6 and gi >= -1.0e-6 / s)
            or (hi is not None and hi - xi < s * 1.0e-6 and gi <= 1.0e-6 / s)
            for xi, (lo, hi), gi, s in zip(x, bounds, g, scale)
        ]
    )
    for k, rates in shape_yields.items():
        if boundary[rates].all():
            boundary[k] = True
    free = ~boundary
    cov = np.full((len(x), len(x)), np.nan)
    edm, cond = np.inf, np.inf
    if free.any():
        h = hessian(
            lambda u: loss(u)[1], x, 1e-4 * np.minimum(scale, np.maximum(1, np.abs(x)))
        )
        h = h[free][:, free] * np.outer(scale[free], scale[free])
        ev = np.linalg.eigvalsh(h)
        if ev[0] > 0:
            cond = ev[-1] / ev[0]
            c = np.linalg.inv(h) * np.outer(scale[free], scale[free])
            cov[np.ix_(free, free)] = c
            edm = 0.5 * (g[free] @ c @ g[free])
    else:
        edm = 0.0
    return Solution(x, value, cov, edm, tuple(np.asarray(names)[boundary]), cond)


class MassModel:
    """Free nonnegative continuum yield, free OS Z rate, constrained smaller MC.

    Parameters are in event counts (B), dimensionless powers of x, log(Z/Z0)
    and unit Gaussian pulls for the background rate uncertainties.
    """

    def __init__(
        self,
        spectrum,
        order=1,
        tails=False,
        midpoint=False,
        falling=False,
        rates=True,
        shape_fixed=None,
        free_z=None,
        minimum=LO,
        window=(80.0, 100.0),
        split_z=None,
        legendre=False,
    ):
        self.s = spectrum
        self.shape = Shape(
            spectrum.edges, order, midpoint, minimum=minimum, legendre=legendre
        )
        self.window = window
        self.mask = (
            in_sidebands(spectrum.edges, window)
            if tails
            else np.ones_like(spectrum.data, bool)
        )
        if minimum > LO:
            forbidden = spectrum.edges[1:] < minimum - 0.001
            if (
                np.any(spectrum.data[forbidden])
                or np.any(spectrum.var[:, forbidden])
                or np.any(spectrum.mc[:, forbidden])
            ):
                raise ValueError("Selected events below an imposed kinematic bound")
            self.mask &= ~forbidden
        self.free_z = self.s.sign == "OS" if free_z is None else free_z
        self.fixed = None if shape_fixed is None else np.asarray(shape_fixed)
        self.k = order if self.fixed is None else 0
        self.names = ["B"] + list("abcdef"[: self.k])
        self.bounds = [(0.0, None)] + [(-6.0, 6.0)] * self.k
        if falling:
            if self.k != 1:
                raise ValueError("Sign restriction applies to a free exponential slope")
            self.bounds[1] = (-6.0, 0.0)
        self.i_rate = len(self.names)
        modes = []
        if self.free_z:
            self.names.append("logZ")
            self.bounds.append((-3, 3))
            modes.append(np.eye(len(PROCS))[0])
        self.i_pull = len(self.names)
        if rates:
            for proc, factor in RATE_FACTORS.items():
                modes.append(np.eye(len(PROCS))[PROCS.index(proc)] * np.log(factor))
                self.names.append(proc)
                self.bounds.append((-8.0, 8.0))
        self.rates = np.array(modes).reshape(-1, len(PROCS))
        self.mc, self.var = self.s.mc, self.s.var
        if split_z is not None:
            # A mutually exclusive subset of the prompt template can get
            # an extra relative normalization. Subtract both moments first.
            if not self.free_z:
                raise ValueError("The split needs a floating Z normalization")
            self.mc = np.vstack([self.s.mc, split_z[0]])
            self.var = np.vstack([self.s.var, split_z[1]])
            self.mc[0] -= split_z[0]
            self.var[0] -= split_z[1]
            if self.var.min() < -1.0e-7:
                raise ValueError(
                    "The selected contribution is not a subset of the Z template"
                )
            self.var = np.maximum(self.var, 0.0)
            self.rates = np.column_stack((self.rates, self.rates[:, 0]))
            self.rates = np.insert(self.rates, 1, np.eye(self.mc.shape[0])[-1], axis=0)
            self.names.insert(self.i_pull, "logZpart")
            self.bounds.insert(self.i_pull, (-2.0, 2.0))
            self.i_pull += 1
        self.aux = np.zeros(len(self.names) - self.i_pull)
        self.ndof = int(self.mask.sum()) - self.i_pull
        if self.ndof < 0:
            raise ValueError("Fewer mass bins than unconstrained parameters")

    def components(self, x):
        coeff = x[1 : self.i_rate] if self.fixed is None else self.fixed
        p, dp = self.shape.evaluate(coeff)
        scales = np.exp(x[self.i_rate :] @ self.rates)
        m = self.mc * scales[:, None]
        v = self.var * (scales**2)[:, None]
        return p, dp[: self.k], m, v

    def loss(self, x, constrain=True):
        p, dp, m, v = self.components(x)
        ll, r, _ = profiled_poisson(
            self.s.data, m.sum(axis=0) + x[0] * p, v.sum(axis=0)
        )
        r[~self.mask] = 0.0
        g = np.empty_like(x)
        g[0] = p @ r
        g[1 : self.i_rate] = x[0] * (dp @ r)
        g[self.i_rate :] = self.rates @ (m @ r - v @ (r * r))
        if not constrain:
            return ll[self.mask].sum(), g
        u = x[self.i_pull :] - self.aux
        g[self.i_pull :] += u
        return ll[self.mask].sum() + 0.5 * (u @ u), g

    def expected(self, x):
        p, _, m, v = self.components(x)
        b = p * x[0]
        mu = b + m.sum(axis=0)
        _, r, lam = profiled_poisson(self.s.data, mu, v.sum(axis=0))
        return b, m, m - v * (r * self.mask), np.where(self.mask, lam, mu)

    def initial(self):
        start = np.zeros(len(self.names))
        if self.k:
            start[1] = -0.8
        p, _, m, _ = self.components(start)
        y = self.s.data - m[1 : len(PROCS)].sum(axis=0)
        # Starting values from sideband and core sums, restricted to fit bins.
        # For a tails-only fit do not even use the withheld counts at startup.
        if self.free_z:
            a = np.column_stack((p, self.rates[0] @ m))[self.mask]
            w = 1 / np.sqrt(1 + np.maximum(m.sum(axis=0)[self.mask], 0))
            nb, z = np.linalg.lstsq(a * w[:, None], y[self.mask] * w, rcond=None)[0]
            start[0] = max(nb, 0.5 * np.sqrt(max(1, y[self.mask].sum())))
            start[self.i_rate] = np.log(np.clip(z, 0.2, 2.0))
        else:
            start[0] = max(1, (y - m[0])[self.mask].sum() / p[self.mask].sum())
        return start

    def scale(self, x):
        p, dp, m, v = self.components(x)
        total = m.sum(axis=0) + v.sum(axis=0) + x[0] * p
        jac = np.vstack((p, x[0] * dp, self.rates @ m))
        info = jac**2 @ (self.mask / np.maximum(total, 0.1))
        info[self.i_pull :] += 1.0
        return 1 / np.sqrt(np.maximum(info, 1e-10))

    def minimize(self, start, fix=None):
        """Fit either with free B or conditional on B=fix."""
        x = start.copy()
        first = 0
        if fix is not None:
            x[0] = fix
            first = 1
            if fix == 0:
                first = self.i_rate
        if first == len(x):
            return x, self.loss(x)[0]
        scale = self.scale(x)[first:]

        def f(u):
            x[first:] = u * scale
            value, grad = self.loss(x)
            return value, grad[first:] * scale

        bounds = [
            (a / s, b / s if b is not None else None)
            for (a, b), s in zip(self.bounds[first:], scale)
        ]
        result = minimize(
            f,
            x[first:] / scale,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 600, "maxls": 50},
        )
        x[first:] = result.x * scale
        return x, self.loss(x)[0]

    def fit(self, start=None, multistart=True):
        guess = self.initial() if start is None else start.copy()
        candidates = [self.minimize(guess)]
        if multistart and self.k:
            for a in (-2.5, 0.0, 1.5):
                seed = guess.copy()
                seed[1] = min(a, self.bounds[1][1])
                if self.k > 1:
                    seed[2] = -1.0 if a == 0 else 0.5
                candidates.append(self.minimize(seed))
        x, _ = min(candidates, key=lambda p: p[1])
        return curvature(
            self.loss,
            x,
            self.scale(x),
            self.names,
            self.bounds,
            {k: [0] for k in range(1, self.i_rate)},
        )

    def refined(self, sol):
        """Recheck weakly determined log polynomials from different shapes.

        Extreme coefficients in a sparse cell can suppress the derivative
        of a second shape coefficient. Restart with the information scale
        at the minimum, as well as with mass shapes on either side of it.
        """
        candidates = [sol]
        if sol.edm >= 1.0e-6:
            x = sol.x.copy()
            for i, (lo, hi) in enumerate(self.bounds[1 : self.i_rate], 1):
                if x[i] - lo < 1.0e-3:
                    x[i] = lo
                elif hi - x[i] < 1.0e-3:
                    x[i] = hi
            candidates.append(self.fit(x, multistart=False))
        if self.k >= 2:
            y = max(self.initial()[0], np.sqrt(self.s.data[self.mask].sum()))
            for coeffs in [
                (-1.0, -3.0, 1.0),
                (4.0, -3.0, -1.0),
                (-2.0, 1.0, 4.0),
                (0.75, -0.5, -4.0),
            ]:
                x = sol.x.copy()
                x[0] = y
                x[1 : self.i_rate] = 0.0
                x[1 : min(self.i_rate, 4)] = coeffs[: self.k]
                candidates.append(self.fit(x, multistart=False))
        best = min(candidates, key=lambda s: s.nll)
        stable = [s for s in candidates if s.nll < best.nll + 1.0e-8 and s.edm < 1.0e-6]
        return min(stable, key=lambda s: s.nll) if stable else best

    def conditional(self, sol, b):
        x, val = self.minimize(sol.x, b)
        if b and self.k:
            # At B=0 the slope is undefined. Re-seed to find the envelope.
            for a in (-1.8, 0.8):
                trial = sol.x.copy()
                trial[1] = min(a, self.bounds[1][1])
                if self.k > 1:
                    trial[2] = 0.0
                alt, test = self.minimize(trial, b)
                if test < val:
                    x, val = alt, test
        return x, val

    def profile(self, sol, b):
        return 2 * (self.conditional(sol, b)[1] - sol.nll)

    def interval(self, sol, threshold=1.0):
        """Connected profile interval with the physical boundary at B=0."""
        best = sol.x[0]
        err = (
            sol.err[0]
            if np.isfinite(sol.err[0])
            else np.sqrt(max(1, self.s.data[self.mask].sum()))
        )

        def f(b):
            return self.profile(sol, b) - threshold

        lo = 0.0 if f(0) <= 0 else brentq(f, 0, best, xtol=1e-4)
        hi = best + max(err, 1)
        while f(hi) < 0:
            hi = best + 2 * (hi - best)
            if hi > 1e9:
                raise RuntimeError("Unbounded upper profile")
        return lo, brentq(f, best, hi, xtol=1e-4)
