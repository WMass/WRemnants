#!/usr/bin/env python3
"""Tests of the gauss_newton option of wremnants/postprocessing/scetlib_ad.

    python scripts/tests/test_scetlib_ad_gauss_newton.py [--conf <runcard> --cache <cache.npz>]

  1. The guard, on the option namespaces of rabbit's own parsers: the
     minimisation-only set is accepted; a missing --noHessian or --noEDM, each
     refused option, a rabbit_limit.py call and a caller passing no options are
     refused; every refused name is an option of rabbit_fit.py or
     rabbit_limit.py.
  2. The constructor: gauss_newton=1 is refused before any cache is touched;
     without the token the same options are not.
  3. The backend switch on a quadratic stand-in for the cached cross section
     (needs scetlib_tf on PYTHONPATH, else skipped): off, the loss Hessian is
     the exact one; on, hvp is zero, values, Jacobian and loss gradient are
     unchanged and the loss Hessian is J^T W J, by nested tapes and by
     forward-over-reverse, with and without a full-Hessian backend.
  4. With --conf and --cache (a small cache): the same on ScetlibADXsec, and
     the function loaded without the option is the stock one.
Exits 1 on any failure."""

import argparse
import importlib.util
import os
import sys
import types

import numpy as np

FAIL = []


def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}", flush=True)
    if not ok:
        FAIL.append(name)


def rabbit_parser(script):
    """make_parser() of a rabbit bin script, loaded by path."""
    import rabbit

    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(rabbit.__file__))),
        "bin",
        script,
    )
    spec = importlib.util.spec_from_file_location(script[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.make_parser()


# how each refused option is switched on, on the rabbit_fit.py command line
REFUSED_ARGV = {
    "doImpacts": ["--doImpacts"],
    "globalImpacts": ["--globalImpacts"],
    "gaussianGlobalImpacts": ["--gaussianGlobalImpacts"],
    "nonProfiledImpacts": ["--nonProfiledImpacts"],
    "asymImpacts": ["--asymImpacts"],
    "globalAsymImpacts": ["--globalAsymImpacts"],
    "computeHistErrors": ["--computeHistErrors"],
    "computeHistErrorsPerProcess": ["--computeHistErrorsPerProcess"],
    "computeHistCov": ["--computeHistCov"],
    "computeHistImpacts": ["--computeHistImpacts"],
    "computeHistGaussianImpacts": ["--computeHistGaussianImpacts"],
    "computeVariations": ["--computeVariations"],
    "computeSaturatedProjectionTests": ["--computeSaturatedProjectionTests"],
    "scan": ["--scan"],
    "scan2D": ["--scan2D", "a", "b"],
    "contourScan": ["--contourScan"],
    "contourScan2D": ["--contourScan2D", "a", "b"],
    "significance": ["--significance"],
    "lCurveScan": ["--lCurveScan"],
    "lCurveOptimize": ["--lCurveOptimize"],
    "forceLinear": ["--forceLinear"],
    "diagnostics": ["--diagnostics"],
}
MINIMISE = ["card.hdf5", "--noHessian", "--noEDM"]


def refusal(fn, *args, **kwargs):
    """The ValueError message ``fn`` raises, or None."""
    try:
        fn(*args, **kwargs)
    except ValueError as e:
        return str(e)
    return None


def test_guard():
    from wremnants.postprocessing.scetlib_ad import param_model as pm

    guard = pm.SCETlibADParamModel._require_minimisation_only
    fit = rabbit_parser("rabbit_fit.py")
    limit = rabbit_parser("rabbit_limit.py")

    def opts(argv, parser=fit):
        return vars(parser.parse_args(argv))

    check("guard: --noHessian --noEDM accepted", refusal(guard, opts(MINIMISE)) is None)
    extra = [
        *"-t 0 --jitCompile off --minimizerMethod trust-constr --maxRestarts 0".split(),
        *"--externalPostfit start.hdf5 --saveHists --noChi2 --fullNll".split(),
        *"--precondition --freezeParameters lambda4_nu".split(),
        *"--constraints some.module.Constraints margin=0".split(),
    ]
    check(
        "guard: a minimisation-only call with its other options accepted",
        refusal(guard, opts(MINIMISE + extra)) is None,
    )
    for drop in ("--noHessian", "--noEDM"):
        msg = refusal(guard, opts([a for a in MINIMISE if a != drop]))
        check(f"guard: without {drop} refused", msg is not None and drop in msg)
    msg = refusal(guard, opts(["card.hdf5"]))
    check(
        "guard: the default call refused, both options named",
        msg is not None and "--noHessian" in msg and "--noEDM" in msg,
    )

    check(
        "guard: every refused option has a command line here",
        set(pm._GAUSS_NEWTON_REFUSED) == set(REFUSED_ARGV) | {"asymptoticLimits"},
    )
    known = set(opts(MINIMISE)) | set(opts(["card.hdf5"], limit))
    check(
        "guard: every refused name is a rabbit option",
        set(pm._GAUSS_NEWTON_REFUSED) <= known,
        str(sorted(set(pm._GAUSS_NEWTON_REFUSED) - known)),
    )
    for name, argv in REFUSED_ARGV.items():
        msg = refusal(guard, opts(MINIMISE + argv))
        check(f"guard: {argv[0]} refused", msg is not None and f"--{name}" in msg)
    msg = refusal(guard, opts(MINIMISE + ["--scan", "alphaS"]))
    check("guard: --scan <param> refused", msg is not None and "--scan" in msg)
    msg = refusal(guard, opts(MINIMISE, limit))
    check(
        "guard: rabbit_limit.py refused",
        msg is not None and "--asymptoticLimits" in msg,
    )
    check("guard: no options refused", refusal(guard, {}) is not None)


def test_constructor():
    from wremnants.postprocessing.scetlib_ad import SCETlibADParamModel

    indata = types.SimpleNamespace(sparse=False)
    spec = ["cache=/nonexistent/cache.npz", "conf=/nonexistent/cache.conf"]
    forbidden = dict(jitCompile="off", noHessian=True, noEDM=True, doImpacts=True)

    msg = refusal(
        SCETlibADParamModel.parse_args, indata, *spec, "gauss_newton=1", **forbidden
    )
    check(
        "constructor: gauss_newton=1 with --doImpacts refused before the cache",
        msg is not None and "gauss_newton" in msg and "--doImpacts" in msg,
    )
    for token in ((), ("gauss_newton=0",)):
        try:
            SCETlibADParamModel.parse_args(indata, *spec, *token, **forbidden)
            err = None
        except Exception as e:
            err = str(e)
        check(
            f"constructor: {token[0] if token else 'no token'}, same options: "
            "not the guard's refusal",
            err is not None and "gauss_newton" not in err,
        )
    try:
        SCETlibADParamModel.parse_args(
            indata,
            *spec,
            "gauss_newton=1",
            jitCompile="off",
            noHessian=True,
            noEDM=True,
        )
        err = None
    except Exception as e:
        err = str(e)
    check(
        "constructor: gauss_newton=1, minimisation only: passes the guard",
        err is not None and "gauss_newton" not in err,
    )


def loss_hessian(fn, p0, weights, data, route):
    """(gradient, Hessian) of 1/2 sum_n w_n (fn(p)_n - d_n)^2 through TF."""
    import tensorflow as tf

    p = tf.Variable(p0, dtype=tf.float64)
    w = tf.constant(weights)
    d = tf.constant(data)

    def loss():
        return 0.5 * tf.reduce_sum(w * tf.square(fn(p) - d))

    cols = []
    for k in range(p0.size):
        v = tf.constant(np.eye(p0.size)[k])
        if route == "revrev":
            with tf.GradientTape() as t2:
                with tf.GradientTape() as t1:
                    val = loss()
                grad = t1.gradient(val, p)
                gv = tf.reduce_sum(grad * v)
            cols.append(t2.gradient(gv, p).numpy())
        else:
            with tf.autodiff.ForwardAccumulator(p, v) as acc:
                with tf.GradientTape() as t1:
                    val = loss()
                grad = t1.gradient(val, p)
            cols.append(acc.jvp(grad).numpy())
    return grad.numpy(), np.stack(cols, axis=1)


def test_mock_backend():
    try:
        import tensorflow as tf
        from scetlib_tf import _XsecTFBase
    except ImportError as e:
        print(f"[SKIP] backend switch on a stand-in: scetlib_tf not importable ({e})")
        return
    from wremnants.postprocessing.scetlib_ad.xsec_backend import _drop_second_order

    rng = np.random.default_rng(7)
    n, npar = 5, 4
    a = rng.normal(size=n) + 5.0
    b = rng.normal(size=(n, npar))
    c = rng.normal(size=(n, npar, npar))
    c = 0.5 * (c + np.swapaxes(c, 1, 2))

    class Quadratic(_XsecTFBase):
        """sigma_n(p) = a_n + b_n.p + 1/2 p^T C_n p."""

        n_points, n_params = n, npar

        def __init__(self, full_hessian):
            self._full_hessian = full_hessian

        def values_and_jacobian(self, p):
            return (
                a + b @ p + 0.5 * np.einsum("i,nij,j->n", p, c, p),
                b + np.einsum("nij,j->ni", c, p),
            )

        def hvp(self, p, v):
            return np.einsum("nij,j->ni", c, v)

        def hessian(self, p):
            return c

        def _hessian_matrix_available(self):
            return self._full_hessian

    p0 = rng.normal(size=npar)
    weights = rng.uniform(0.5, 2.0, size=n)
    data = a + rng.normal(size=n)
    ref = Quadratic(False)
    vals, jac = ref.values_and_jacobian(p0)
    grad_ref = jac.T @ (weights * (vals - data))
    gn_ref = jac.T @ (weights[:, None] * jac)
    exact_ref = gn_ref + np.einsum("n,nij->ij", weights * (vals - data), c)
    check(
        "stand-in: the second-order term is not small",
        np.abs(exact_ref - gn_ref).max() > 0.1,
    )

    for full_hessian in (False, True):
        tag = "full-Hessian backend" if full_hessian else "HVP backend"
        for route in ("revrev", "fwdrev"):
            grad, hess = loss_hessian(Quadratic(full_hessian), p0, weights, data, route)
            check(
                f"off, {tag}, {route}: exact gradient and Hessian",
                np.allclose(grad, grad_ref, rtol=1e-12, atol=1e-12)
                and np.allclose(hess, exact_ref, rtol=1e-12, atol=1e-12),
            )
            fn = Quadratic(full_hessian)
            _drop_second_order(fn)
            grad, hess = loss_hessian(fn, p0, weights, data, route)
            check(
                f"on, {tag}, {route}: exact gradient, Gauss-Newton Hessian",
                np.allclose(grad, grad_ref, rtol=1e-12, atol=1e-12)
                and np.allclose(hess, gn_ref, rtol=1e-12, atol=1e-12),
                f"max |H - J^T W J| = {np.abs(hess - gn_ref).max():.1e}",
            )

    fn = Quadratic(True)
    _drop_second_order(fn)
    v = rng.normal(size=npar)
    u = rng.normal(size=n)
    out = fn.hvp(p0, v)
    check(
        "on: hvp is zeros of shape (n_points, n_params)",
        out.shape == (n, npar) and not out.any(),
    )
    v2, j2 = fn.values_and_jacobian(p0)
    check(
        "on: values and Jacobian unchanged",
        np.array_equal(v2, vals) and np.array_equal(j2, jac),
    )
    tp, tu, tv = (tf.constant(x) for x in (p0, u, v))
    check(
        "on: the bridge's second-order payloads carry no Hessian",
        not fn._uhvp_py(tp, tu, tv).any()
        and not fn._hvp_dot_py(tp, tv, tv).any()
        and np.allclose(fn._uhvp_vjp_py(tp, tu, tv, tu), u @ jac),
    )
    check(
        "off: another instance of the class is untouched",
        np.array_equal(Quadratic(True).hvp(p0, v), np.einsum("nij,j->ni", c, v)),
    )


def test_cache(conf, cache):
    try:
        from wremnants.postprocessing.scetlib_ad.xsec_backend import (
            ScetlibADXsec,
            _import_cached_xsec,
        )

        _import_cached_xsec()
    except ImportError as e:
        print(f"[SKIP] ScetlibADXsec on a cache: {e}")
        return
    exact = ScetlibADXsec(conf, cache, threads=8)
    gn = ScetlibADXsec(conf, cache, threads=8, gauss_newton=True)
    check("cache: the flag is recorded", gn.gauss_newton and not exact.gauss_newton)
    check(
        "cache: off, the loaded function is the stock one",
        not {"hvp", "hoist_second_order"} & set(vars(exact.tf_fn)),
    )
    check(
        "cache: on, hvp and the hoist switch are set on the instance only",
        {"hvp", "hoist_second_order"} <= set(vars(gn.tf_fn))
        and type(gn.tf_fn).hoist_second_order is True,
    )
    rng = np.random.default_rng(11)
    p0 = np.array(exact.anchor, dtype=np.float64)
    v = np.zeros_like(p0)
    v[exact.param_names.index("alphas")] = 1e-3
    (v0, j0), (v1, j1) = exact.values_and_jacobian(p0), gn.values_and_jacobian(p0)
    check(
        "cache: values and Jacobian bitwise equal",
        np.array_equal(v0, v1) and np.array_equal(j0, j1),
    )
    h0, h1 = exact.tf_fn.hvp(p0, v), gn.tf_fn.hvp(p0, v)
    check(
        "cache: hvp exact when off, zeros when on",
        h0.shape == h1.shape == (exact.n_bins, exact.n_params)
        and np.abs(h0).max() > 0
        and not h1.any(),
    )
    check(
        "cache: hessian() stays exact",
        np.array_equal(exact.hessian(p0), gn.hessian(p0)),
    )
    weights = 1.0 / np.square(v0)
    data = v0 * (1.0 + 0.05 * rng.normal(size=v0.size))
    grad_ref = j0.T @ (weights * (v0 - data))
    gn_ref = j0.T @ (weights[:, None] * j0)
    scale = np.sqrt(np.outer(np.diag(gn_ref), np.diag(gn_ref)))
    scale[scale == 0] = 1.0
    cols = [exact.param_names.index(n) for n in ("alphas", "np_gnu_lambda2")]

    def columns(core):
        import tensorflow as tf

        p = tf.Variable(p0)
        out = []
        for k in cols:
            e = tf.constant(np.eye(p0.size)[k])
            with tf.GradientTape() as t2:
                with tf.GradientTape() as t1:
                    val = 0.5 * tf.reduce_sum(
                        tf.constant(weights) * tf.square(core.tf_fn(p) - data)
                    )
                grad = t1.gradient(val, p)
                ge = tf.reduce_sum(grad * e)
            out.append(t2.gradient(ge, p).numpy())
        return grad.numpy(), np.stack(out, axis=1)

    g0, hx = columns(exact)
    g1, hg = columns(gn)
    check(
        "cache: loss gradient bitwise equal, == J^T W r",
        np.array_equal(g0, g1) and np.allclose(g0, grad_ref, rtol=1e-10, atol=0),
    )
    check(
        "cache: on, the loss Hessian columns are J^T W J",
        np.abs((hg - gn_ref[:, cols]) / scale[:, cols]).max() < 1e-10,
    )
    check(
        "cache: off, they are not",
        np.abs((hx - gn_ref[:, cols]) / scale[:, cols]).max() > 1e-6,
        f"max scaled difference {np.abs((hx - gn_ref[:, cols]) / scale[:, cols]).max():.2e}",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conf", default=None, help="SCETlib runcard of --cache")
    parser.add_argument("--cache", default=None, help="a small cache .npz")
    args = parser.parse_args()

    test_guard()
    test_constructor()
    test_mock_backend()
    if args.conf and args.cache:
        test_cache(args.conf, args.cache)
    else:
        print("[SKIP] ScetlibADXsec on a cache: no --conf / --cache")

    if FAIL:
        print(f"\n{len(FAIL)} FAILED: {FAIL}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
