#!/usr/bin/env python3
"""Tests of the approximate curvature of wremnants/postprocessing/scetlib_ad.

    pytest scripts/tests/test_scetlib_ad_approximate_curvature.py

runs what is available: part 1 always (CI runs it), part 2 when scetlib_tf is
importable, parts 2 (legacy) and 3 only when given through the environment
(SCETLIB_AD_TEST_LEGACY, os.pathsep-separated scetlib_tf.py files;
SCETLIB_AD_TEST_CONF and SCETLIB_AD_TEST_CACHE); the rest skips. Or, printing
every check:

    python scripts/tests/test_scetlib_ad_approximate_curvature.py \\
        [--legacy-scetlib-tf <scetlib_tf.py without the switch> ...] \\
        [--conf <runcard> --cache <cache.npz>]

SCETlibADParamModel implements rabbit's optional ParamModel interface
(has_curvature_approximation, approximate_curvature()): inside the context the
cached cross section hands the tape zero second derivatives, while values and
first derivatives are unchanged. rabbit enters it only around minimisations
(--minimizerParamModelCurvature approximate), so every result Hessian is exact.

  1. The interface: the class declares it; the old process-wide token
     gauss_newton is gone (an unknown spec token, refused before any cache).
  2. The backend switch on a quadratic stand-in for the cached cross section
     (needs scetlib_tf on PYTHONPATH, else skipped), with the scetlib_tf on the
     path and with each --legacy-scetlib-tf (a build without the native switch,
     where ScetlibADXsec installs it): off, the loss Hessian is J^T W J by
     nested tapes, forward-over-reverse and a dense tape.jacobian, with and
     without the hoisted full-Hessian path, and values, gradients, hvp() and
     hessian() are unchanged; on, it is exact. An off pass at p neither reads
     nor writes the per-point HVP memo, so the exact Hessian at p afterwards
     equals a fresh one bitwise. A traced function follows the switch without
     a retrace. The context restores on exit (nested, on an exception) and is
     shared by deep copies of the param model (the backend is shared).
     The same on an emulated build from before the HVP memo (_uhvp_py calls
     hvp() directly): the switch wraps the payload, never hvp() or hessian(),
     so direct numpy calls stay exact; a no-memo layout with the later
     payloads is refused.
  3. With --conf and --cache (a small cache): the same on ScetlibADXsec.
Exits 1 on any failure."""

import argparse
import copy
import importlib.util
import os
import sys
import types

import numpy as np
import pytest

FAIL = []


def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}", flush=True)
    if not ok:
        FAIL.append(name)


def refusal(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None


def assert_checks(fn, *args):
    """Run ``fn`` (which reports through check()) and fail on any FAIL."""
    n = len(FAIL)
    fn(*args)
    assert not FAIL[n:], f"failed checks: {FAIL[n:]}"


def interface_checks():
    from wremnants.postprocessing.scetlib_ad import SCETlibADParamModel

    check(
        "interface: SCETlibADParamModel offers a curvature approximation",
        SCETlibADParamModel.has_curvature_approximation is True
        and callable(SCETlibADParamModel.approximate_curvature),
    )
    indata = types.SimpleNamespace(sparse=False)
    spec = ["cache=/nonexistent/cache.npz", "conf=/nonexistent/cache.conf"]
    msg = refusal(
        SCETlibADParamModel.parse_args,
        indata,
        *spec,
        "gauss_newton=1",
        jitCompile="off",
    )
    check(
        "interface: the old gauss_newton token is an unknown spec token",
        msg is not None and "unknown spec token 'gauss_newton'" in msg,
        msg or "",
    )
    import wremnants.postprocessing.scetlib_ad.param_model as pm
    import wremnants.postprocessing.scetlib_ad.xsec_backend as xb

    check(
        "interface: the minimisation-only guard and the hvp swap are gone",
        not hasattr(pm, "_GAUSS_NEWTON_REFUSED")
        and not hasattr(pm.SCETlibADParamModel, "_require_minimisation_only")
        and not hasattr(xb, "_drop_second_order"),
    )


def load_scetlib_tf(path):
    """A scetlib_tf.py loaded from ``path`` under its own module name."""
    name = f"scetlib_tf_legacy_{abs(hash(path))}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def loss_parts(fn, p0, weights, data, route):
    """(value, gradient, Hessian) of 1/2 sum_n w_n (fn(p)_n - d_n)^2 via TF."""
    import tensorflow as tf

    p = tf.Variable(p0, dtype=tf.float64)
    w = tf.constant(weights)
    d = tf.constant(data)

    def loss():
        return 0.5 * tf.reduce_sum(w * tf.square(fn(p) - d))

    if route == "dense":
        with tf.GradientTape(persistent=True) as t2:
            with tf.GradientTape() as t1:
                val = loss()
            grad = t1.gradient(val, p)
        hess = t2.jacobian(grad, p, experimental_use_pfor=False)
        return val.numpy(), grad.numpy(), hess.numpy()
    cols = []
    for k in range(p0.size):
        v = tf.constant(np.eye(p0.size)[k])
        if route == "revrev":
            with tf.GradientTape() as t2:
                with tf.GradientTape() as t1:
                    val = loss()
                grad = t1.gradient(val, p)
            cols.append(t2.gradient(grad, p, output_gradients=v).numpy())
        else:
            with tf.autodiff.ForwardAccumulator(p, v) as acc:
                with tf.GradientTape() as t1:
                    val = loss()
                grad = t1.gradient(val, p)
            cols.append(acc.jvp(grad).numpy())
    return val.numpy(), grad.numpy(), np.stack(cols, axis=1)


def stand_in_core(base, full_hessian, rng_seed=7):
    """A ScetlibADXsec around a quadratic _XsecTFBase stand-in, with the switch
    installed as the constructor does."""
    from wremnants.postprocessing.scetlib_ad.xsec_backend import (
        ScetlibADXsec,
        _install_second_order_switch,
    )

    rng = np.random.default_rng(rng_seed)
    n, npar = 5, 4
    a = rng.normal(size=n) + 5.0
    b = rng.normal(size=(n, npar))
    c = rng.normal(size=(n, npar, npar))
    c = 0.5 * (c + np.swapaxes(c, 1, 2))

    class Quadratic(base):
        """sigma_n(p) = a_n + b_n.p + 1/2 p^T C_n p, counting second-order calls."""

        n_points, n_params = n, npar

        def __init__(self):
            self.n_second = 0

        def values_and_jacobian(self, p):
            return (
                a + b @ p + 0.5 * np.einsum("i,nij,j->n", p, c, p),
                b + np.einsum("nij,j->ni", c, p),
            )

        def hvp(self, p, v):
            self.n_second += 1
            return np.einsum("nij,j->ni", c, v)

        def hessian(self, p):
            self.n_second += 1
            return c

        def _hessian_matrix_available(self):
            return full_hessian

    fn = Quadratic()
    _install_second_order_switch(fn)
    core = ScetlibADXsec.__new__(ScetlibADXsec)
    core._fn = fn
    return core, c


def stand_in_checks(base, tag, routes=("revrev", "fwdrev", "dense")):
    import tensorflow as tf

    from wremnants.postprocessing.scetlib_ad import SCETlibADParamModel

    native = hasattr(base, "second_order_enabled")
    rng = np.random.default_rng(3)
    p0 = rng.normal(size=4)
    for full_hessian in (False, True):
        kind = "hoisted" if full_hessian else "per-seed"
        core, c = stand_in_core(base, full_hessian)
        fn = core.tf_fn
        check(
            f"{tag} {kind}: switch {'native' if native else 'installed'}",
            native == ("second_order_enabled" not in vars(fn)),
        )
        vals, jac = fn.values_and_jacobian(p0)
        weights = rng.uniform(0.5, 2.0, size=vals.size)
        data = vals + rng.normal(size=vals.size)
        gn = jac.T @ (weights[:, None] * jac)
        exact = gn + np.einsum("n,nij->ij", weights * (vals - data), c)
        for route in routes:
            v1, g1, h1 = loss_parts(fn, p0, weights, data, route)
            fn.n_second = 0
            with core.second_order(False):
                v0, g0, h0 = loss_parts(fn, p0, weights, data, route)
                hv = fn.hvp(p0, np.ones(4))
                fn.n_second -= 1  # the direct numpy call above
            check(
                f"{tag} {kind} {route}: on exact, off J^T W J",
                np.allclose(h1, exact, rtol=1e-12, atol=1e-12)
                and np.allclose(h0, gn, rtol=1e-12, atol=1e-12),
                f"max |off - GN| {np.abs(h0 - gn).max():.1e}",
            )
            check(
                f"{tag} {kind} {route}: off, value and gradient bitwise equal, "
                "no second-order backend call, numpy hvp() exact",
                v0 == v1
                and np.array_equal(g0, g1)
                and fn.n_second == 0
                and np.allclose(hv, np.einsum("nij,j->ni", c, np.ones(4))),
                f"(second-order calls {fn.n_second})",
            )
            check(f"{tag} {kind} {route}: restored", fn.second_order_enabled is True)

        # the memo hazard: exact at p, off at p, exact at p == fresh
        core2, _ = stand_in_core(base, full_hessian)
        _, _, fresh = loss_parts(core2.tf_fn, p0, weights, data, "dense")
        loss_parts(fn, p0, weights, data, "revrev")
        with core.second_order(False):
            for route in routes:
                loss_parts(fn, p0, weights, data, route)
        _, _, after = loss_parts(fn, p0, weights, data, "dense")
        check(
            f"{tag} {kind}: exact dense Hessian after an off pass == fresh, bitwise",
            np.array_equal(after, fresh),
            f"max diff {np.abs(after - fresh).max():.1e}",
        )

        # traced once, switched at run time
        x = tf.Variable(p0)
        w = tf.constant(weights)
        d = tf.constant(data)
        traces = [0]

        @tf.function
        def hessp(v):
            traces[0] += 1
            with tf.GradientTape() as t2:
                with tf.GradientTape() as t1:
                    val = 0.5 * tf.reduce_sum(w * tf.square(fn(x) - d))
                g = t1.gradient(val, x)
            return t2.gradient(g, x, output_gradients=v)

        v = tf.constant(np.array([1.0, -0.5, 0.25, 2.0]))
        a1 = hessp(v).numpy()
        with core.second_order(False):
            a0 = hessp(v).numpy()
        a2 = hessp(v).numpy()
        check(
            f"{tag} {kind}: one trace follows on/off/on",
            traces[0] == 1
            and np.allclose(a1, exact @ v.numpy(), rtol=1e-12)
            and np.allclose(a0, gn @ v.numpy(), rtol=1e-12)
            and np.array_equal(a1, a2),
            f"(traces {traces[0]})",
        )

    # scoping, through the param model's interface
    core, _ = stand_in_core(base, False)
    model = SCETlibADParamModel.__new__(SCETlibADParamModel)
    model.core = core
    twin = copy.deepcopy(model)
    fn = core.tf_fn
    with model.approximate_curvature():
        shared = twin.core.tf_fn.second_order_enabled is False
        with model.approximate_curvature():
            inner = fn.second_order_enabled
        mid = fn.second_order_enabled
        with core.second_order(True):
            reenabled = fn.second_order_enabled
        after_on = fn.second_order_enabled
    check(
        f"{tag}: deep copies share the state; nesting restores",
        twin.core is core
        and shared
        and inner is False
        and mid is False
        and reenabled is True
        and after_on is False
        and fn.second_order_enabled is True,
    )
    try:
        with model.approximate_curvature():
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    check(f"{tag}: restored after an exception", fn.second_order_enabled is True)
    other, _ = stand_in_core(base, False)
    with model.approximate_curvature():
        untouched = other.tf_fn.second_order_enabled
    check(f"{tag}: another backend is untouched", untouched is True)


def no_memo_base(base):
    """``base`` rearranged into the payload layout of a scetlib_tf from before
    the HVP memo (scetlib-cms 1ef282e^): no _hvp_memo and no native switch,
    _uhvp_py calls hvp() directly, _uh_py hessian(); without the payloads of
    the forward-over-reverse route, which that layout did not have."""
    drop = {
        "second_order_enabled",
        "second_order",
        "_tape_hvp",
        "_hvp_memo",
        "_hvp_memo_entries",
        "_uhvp_vjp_py",
        "_hvp_dot_py",
        "__dict__",
        "__weakref__",
    }
    ns = {k: v for k, v in vars(base).items() if k not in drop}

    def _uhvp_py(self, p, u, w):
        return u.numpy() @ self.hvp(p.numpy(), w.numpy())

    def _uh_py(self, p, u):
        return np.einsum("n,nij->ij", u.numpy(), self.hessian(p.numpy()))

    ns.update(_uhvp_py=_uhvp_py, _uh_py=_uh_py)
    return type("NoMemoXsecTFBase", base.__bases__, ns)


def no_memo_checks(base):
    from wremnants.postprocessing.scetlib_ad.xsec_backend import (
        _install_second_order_switch,
    )

    nm = no_memo_base(base)
    check(
        "no-memo layout: emulated (no memo, no native switch)",
        not hasattr(nm, "_hvp_memo") and not hasattr(nm, "second_order_enabled"),
    )
    core, _ = stand_in_core(nm, False)
    check(
        "no-memo layout: the switch wraps the payload, not hvp() or hessian()",
        "_uhvp_py" in vars(core.tf_fn)
        and "hvp" not in vars(core.tf_fn)
        and "hessian" not in vars(core.tf_fn),
    )
    stand_in_checks(nm, "stand-in (no-memo layout)", routes=("revrev", "dense"))

    class LaterPayloads(nm):
        n_points, n_params = 2, 2

        def _hvp_dot_py(self, p, w, a):
            return self.hvp(p.numpy(), w.numpy()) @ a.numpy()

    msg = refusal(_install_second_order_switch, LaterPayloads())
    check(
        "no-memo layout with the later payloads: refused",
        msg is not None and "neither an HVP memo" in msg,
        msg or "",
    )


def cache_checks(conf, cache):
    try:
        from wremnants.postprocessing.scetlib_ad.xsec_backend import (
            ScetlibADXsec,
            _import_cached_xsec,
        )

        _import_cached_xsec()
    except ImportError as e:
        print(f"[SKIP] ScetlibADXsec on a cache: {e}")
        return
    import tensorflow as tf

    core = ScetlibADXsec(conf, cache, threads=8)
    fresh_core = ScetlibADXsec(conf, cache, threads=8)
    fn = core.tf_fn
    check(
        "cache: the switch is native or installed, on by default",
        fn.second_order_enabled is True,
        "native" if "second_order_enabled" not in vars(fn) else "installed",
    )
    rng = np.random.default_rng(11)
    p0 = np.array(core.anchor, dtype=np.float64)
    p0[core.param_names.index("alphas")] += 1e-3
    v = np.zeros_like(p0)
    v[core.param_names.index("alphas")] = 1.0
    v0, j0 = core.values_and_jacobian(p0)
    h_np = fn.hvp(p0, v)
    hs_np = core.hessian(p0)
    with core.second_order(False):
        v1, j1 = core.values_and_jacobian(p0)
        h_np_off = fn.hvp(p0, v)
        hs_np_off = core.hessian(p0)
    check(
        "cache: off, values, Jacobian, numpy hvp() and hessian() bitwise equal",
        np.array_equal(v0, v1)
        and np.array_equal(j0, j1)
        and np.array_equal(h_np, h_np_off)
        and np.array_equal(hs_np, hs_np_off)
        and np.abs(h_np).max() > 0,
    )
    weights = 1.0 / np.square(v0)
    data = v0 * (1.0 + 0.05 * rng.normal(size=v0.size))
    gn = j0.T @ (weights[:, None] * j0)
    exact = gn + np.einsum("n,nij->ij", weights * (v0 - data), hs_np)
    # per-entry scale from the Gauss-Newton diagonal (positive semi-definite)
    scale = np.sqrt(np.outer(np.diag(gn), np.diag(gn)))
    scale[scale == 0] = 1.0
    cols = [
        core.param_names.index(n)
        for n in ("alphas", "np_gnu_lambda2", "resumTransition2")
        if n in core.param_names
    ]

    def columns(c, fresh=False):
        p = tf.Variable(p0)
        w = tf.constant(weights)
        d = tf.constant(data)
        out = []
        for k in cols:
            e = tf.constant(np.eye(p0.size)[k])
            with tf.GradientTape() as t2:
                with tf.GradientTape() as t1:
                    val = 0.5 * tf.reduce_sum(w * tf.square(c.tf_fn(p) - d))
                grad = t1.gradient(val, p)
            out.append(t2.gradient(grad, p, output_gradients=e).numpy())
        return grad.numpy(), np.stack(out, axis=1)

    g_on, h_on = columns(core)
    with core.second_order(False):
        g_off, h_off = columns(core)
    g_after, h_after = columns(core)
    g_fresh, h_fresh = columns(fresh_core)
    check(
        "cache: loss gradient bitwise equal on/off",
        np.array_equal(g_on, g_off) and np.array_equal(g_on, g_after),
    )
    check(
        "cache: on, Hessian columns exact",
        np.abs((h_on - exact[:, cols]) / scale[:, cols]).max() < 1e-8,
        f"max scaled {np.abs((h_on - exact[:, cols]) / scale[:, cols]).max():.1e}",
    )
    check(
        "cache: off, Hessian columns are J^T W J (and differ from exact)",
        np.abs((h_off - gn[:, cols]) / scale[:, cols]).max() < 1e-10
        and np.abs((h_on - h_off) / scale[:, cols]).max() > 1e-6,
        f"max scaled exact-off {np.abs((h_on - h_off) / scale[:, cols]).max():.1e}",
    )
    check(
        "cache: exact columns after an off pass at the same point == fresh, bitwise",
        np.array_equal(h_after, h_fresh) and np.array_equal(h_after, h_on),
    )


# pytest entry points: the interface always; the rest skip unless available


def scetlib_tf_base():
    try:
        from scetlib_tf import _XsecTFBase
    except ImportError as e:
        pytest.skip(f"scetlib_tf not importable ({e})")
    return _XsecTFBase


def test_interface():
    assert_checks(interface_checks)


def test_stand_in():
    base = scetlib_tf_base()
    tag = "native" if hasattr(base, "second_order_enabled") else "path"
    assert_checks(stand_in_checks, base, f"stand-in ({tag} scetlib_tf)")


def test_no_memo_layout():
    assert_checks(no_memo_checks, scetlib_tf_base())


def test_legacy_scetlib_tf():
    paths = [
        p for p in os.environ.get("SCETLIB_AD_TEST_LEGACY", "").split(os.pathsep) if p
    ]
    if not paths:
        pytest.skip("no SCETLIB_AD_TEST_LEGACY")
    scetlib_tf_base()
    for path in paths:
        base = load_scetlib_tf(path)._XsecTFBase
        assert not hasattr(base, "second_order_enabled"), path
        assert_checks(stand_in_checks, base, f"stand-in (legacy {path})")


def test_cache():
    conf = os.environ.get("SCETLIB_AD_TEST_CONF")
    cache = os.environ.get("SCETLIB_AD_TEST_CACHE")
    if not (conf and cache):
        pytest.skip("no SCETLIB_AD_TEST_CONF / SCETLIB_AD_TEST_CACHE")
    scetlib_tf_base()
    assert_checks(cache_checks, conf, cache)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--legacy-scetlib-tf",
        nargs="*",
        default=[],
        help="scetlib_tf.py files of builds without the native switch",
    )
    parser.add_argument("--conf", default=None, help="SCETlib runcard of --cache")
    parser.add_argument("--cache", default=None, help="a small cache .npz")
    args = parser.parse_args()

    interface_checks()
    try:
        from scetlib_tf import _XsecTFBase
    except ImportError as e:
        print(f"[SKIP] backend switch on a stand-in: scetlib_tf not importable ({e})")
    else:
        tag = "native" if hasattr(_XsecTFBase, "second_order_enabled") else "path"
        stand_in_checks(_XsecTFBase, f"stand-in ({tag} scetlib_tf)")
        no_memo_checks(_XsecTFBase)
    for path in args.legacy_scetlib_tf:
        base = load_scetlib_tf(path)._XsecTFBase
        check(
            f"legacy {path}: has no native switch",
            not hasattr(base, "second_order_enabled"),
        )
        stand_in_checks(base, f"stand-in (legacy {path})")
    if args.conf and args.cache:
        cache_checks(args.conf, args.cache)
    else:
        print("[SKIP] ScetlibADXsec on a cache: no --conf / --cache")

    if FAIL:
        print(f"\n{len(FAIL)} FAILED: {FAIL}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
