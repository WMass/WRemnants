#!/usr/bin/env python3
"""Checks of the C^2 ramp (``smooth=c2``, the default) of
wremnants/postprocessing/scetlib_ad/np_damping_wall.py.

No cache, no card: a stand-in ``indata`` carrying a tanh_2 / tanh_2 correction
runcard and a gen |Y| axis to 2.5.

    python scripts/tests/test_np_damping_wall_c2.py

  1. c2_ramp: P, P', P'' continuous at 0 and delta (analytic and finite
     differences); P'' == 2 and P == x^2 - delta x + delta^2/3 for x >= delta;
     P == 0 for x <= 0.
  2. TF autodiff of c2_ramp == the analytic P', P''.
  3. The per-condition raw ramp width is delta / scale at b_max = 12.6 GeV^-1.
  4. The full NPDampingWall through the -r parse path: penalty == a numpy
     reference; TF gradient and Hessian-vector product == finite differences.
  5. No smooth= on tanh_2 is bitwise the smooth=c2 wall; smooth=relu2 is
     bitwise the relu^2 sum.
  6. 1D equilibrium of -g x + k P(x): x* = g/(2k) + delta/2 for g >= k delta,
     sqrt(g delta / k) below.
  7. Refusals: delta=/bmax= with smooth=relu2; a bad smooth= value; delta <= 0;
     an explicit smooth=c2 on tanh_6 (its interior discriminants have no
     constant scale).
  8. The default on tanh_6 (TMD and CS): relu^2 on the interior discriminants,
     C^2 elsewhere, no condition registered twice, penalty == the mixed numpy
     reference, one INFO line.
  9. PR #756 review reproducers, through the real param-model registration
     (stub_model) and, for the hard constraints, rabbit's scipy adapter:
     A the wall evaluates the model's SCETlib vector (a held lambda pinned by
     xparam_default, a fitted one's anchor_override), and refuses without a
     model; B the tanh_6 CS row survives the adapter with lambda6_nu held at
     0; C the |Y| = 0 rows do not depend on delta_lambda2; D a frozen
     lambda_inf below the 1e-3 floor is refused; E (also 2.) the autodiff
     slope and curvature exactly at the ramp join.
Exits 1 on any failure."""

import contextlib
import io
import sys
import types

import numpy as np

FAIL = []


def check(name, ok, msg=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {msg}", flush=True)
    if not ok:
        FAIL.append(name)


def fake_indata(np_model="tanh_2", np_model_nu="tanh_2", **card):
    import tensorflow as tf

    npsec = {
        "np_model_nu": np_model_nu,
        "lambda2_nu": "0.15",
        "lambda4_nu": "0.",
        "lambda_inf_nu": "2.",
        "b0_over_bmax_nu": "1.",
        "np_model": np_model,
        "lambda2": "0.4",
        "delta_lambda2": "0.0",
        "lambda4": "0.4",
        "lambda_inf": "1.",
    }
    if np_model == "tanh_6":
        npsec["lambda6"] = "0.1"
    if np_model_nu == "tanh_6":
        npsec["lambda6_nu"] = "0.1"
    npsec.update({k: str(v) for k, v in card.items()})
    axis = types.SimpleNamespace(
        name="absYVGen",
        edges=np.array([0, 0.15, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.8, 2, 2.5]),
    )
    return types.SimpleNamespace(
        metadata={
            "scetlib_corr_config": {
                "Z": {"tag": "fake_cardA", "config": {"Nonperturbative": npsec}}
            }
        },
        channel_info={"ch0": {"axes": [axis]}},
        auxiliary=None,
        procs=np.array(["Z"]),
        dtype=tf.float64,
    )


def stub_model(
    indata, fit_params, xparam_default=None, anchor_override=None, freeze=None
):
    """A SCETlibADParamModel with no cache: the REAL _register_params and
    scetlib_full_vector_tf on a registry of the card's lambdas + alphaS +
    pdfEig0, anchored at the card (``anchor_override`` as _resolve_anchor
    applies it). Registered on ``indata`` for the wall, where the module can.
    """
    from wremnants.postprocessing.scetlib_ad import np_damping_wall as W
    from wremnants.postprocessing.scetlib_ad import params as adp
    from wremnants.postprocessing.scetlib_ad.param_model import SCETlibADParamModel

    cfg = indata.metadata["scetlib_corr_config"]["Z"]["config"]
    lams = [k for k in cfg["Nonperturbative"] if k.startswith(("lambda", "delta"))]
    m = SCETlibADParamModel.__new__(SCETlibADParamModel)
    m.indata = indata
    m.rabbit_names = ["alphaS"] + lams + ["pdfEig0"]
    anchor = {"alphaS": 0.118, "pdfEig0": 0.0}
    anchor.update({n: adp.corr_anchor_value(cfg, n) for n in lams})
    anchor.update(anchor_override or {})
    m._anchor = np.array([anchor[n] for n in m.rabbit_names], dtype=np.float64)
    m._env_spec = None
    m.pdf_coeff_scale = 1.0
    # rabbit's --freezeParameters, as the model records it from its kwargs
    m.rabbit_freeze_parameters = list(freeze or [])
    fit = [n for n in fit_params if n in m.rabbit_names]  # others: not the model's
    with contextlib.redirect_stdout(io.StringIO()):
        m._register_params(",".join(fit), "alphaS", xparam_default)
    reg = getattr(W, "register_param_model", None)
    if reg is not None:  # the pre-fix module has no registry and ignores it
        reg(indata, m)
    return m


def analytic(x, d):
    """P, P', P'' of the C^2 ramp, written piecewise.

    Independent of c2_ramp's branch-free form.
    """
    x = np.asarray(x, dtype=np.float64)
    p = np.where(
        x <= 0, 0.0, np.where(x < d, x**3 / (3 * d), x * x - d * x + d * d / 3)
    )
    p1 = np.where(x <= 0, 0.0, np.where(x < d, x * x / d, 2 * x - d))
    p2 = np.where(x <= 0, 0.0, np.where(x < d, 2 * x / d, 2.0))
    return p, p1, p2


def main():
    import tensorflow as tf

    from wremnants.postprocessing.scetlib_ad import np_damping_wall as W

    # ---- 1. continuity of the ramp itself
    for d in (1e-3, 3.15e-6, 5.95e-8):
        xs = np.concatenate([np.linspace(-2 * d, 3 * d, 1001), [d * 10, d * 1e3]])
        p_ref, _, _ = analytic(xs, d)
        p = W.c2_ramp(xs, d)
        check(
            f"c2_ramp == piecewise P (d={d:g})",
            np.allclose(p, p_ref, rtol=1e-12, atol=1e-30 * d * d),
        )
        check(f"P == 0 for x <= 0 (d={d:g})", np.all(p[xs <= 0] == 0.0))
        big = xs >= d
        check(
            f"P == x^2 - d x + d^2/3 for x >= d (d={d:g})",
            np.allclose(p[big], xs[big] ** 2 - d * xs[big] + d * d / 3, rtol=1e-12),
        )
        # one-sided limits at the knots, analytic
        for knot in (0.0, d):
            eps = d * 1e-9
            lo = analytic(knot - eps, d)
            hi = analytic(knot + eps, d)
            for k, nm in enumerate(("P", "P'", "P''")):
                scale = (d * d, d, 1.0)[k]
                check(
                    f"{nm} continuous at x={'0' if knot == 0 else 'd'} (d={d:g})",
                    abs(float(lo[k]) - float(hi[k])) < 1e-6 * scale,
                    f"left {float(lo[k]):.6g} right {float(hi[k]):.6g}",
                )
        # one-sided finite differences of c2_ramp's own values (step h = 1e-4 d)
        h = 1e-4 * d
        for knot in (0.0, d):
            f = lambda x: float(W.c2_ramp(np.float64(x), d))  # noqa: E731
            dl = (f(knot) - f(knot - h)) / h
            dr = (f(knot + h) - f(knot)) / h
            d2l = (f(knot) - 2 * f(knot - h) + f(knot - 2 * h)) / h**2
            d2r = (f(knot + 2 * h) - 2 * f(knot + h) + f(knot)) / h**2
            check(
                f"FD slope continuous at {'0' if knot == 0 else 'd'} (d={d:g})",
                abs(dl - dr) < 1e-3 * d,
                f"{dl:.6g} vs {dr:.6g}",
            )
            check(
                f"FD curvature continuous at {'0' if knot == 0 else 'd'} (d={d:g})",
                abs(d2l - d2r) < 2e-3 * 2,
                f"{d2l:.6g} vs {d2r:.6g}",
            )

    # ---- 2. TF autodiff of the ramp
    import inspect

    tf_ops = {
        k: getattr(tf, k)
        for k in inspect.signature(W.c2_ramp).parameters
        if k in ("maximum", "minimum", "where")
    }
    d = 3.15e-6
    xs = np.array(
        [-d, 1e-3 * d, 0.5 * d, (1 - 1e-6) * d, (1 + 1e-6) * d, 2 * d, 100 * d]
    )
    x = tf.Variable(xs, dtype=tf.float64)
    with tf.GradientTape() as t2:
        with tf.GradientTape() as t1:
            p = W.c2_ramp(x, d, **tf_ops)
            s = tf.reduce_sum(p)
        g = t1.gradient(s, x)
    hdiag = t2.gradient(g, x)
    p_ref, p1_ref, p2_ref = analytic(xs, d)
    check("TF P == analytic", np.allclose(p.numpy(), p_ref, rtol=1e-12, atol=1e-30))
    check("TF P' == analytic", np.allclose(g.numpy(), p1_ref, rtol=1e-10, atol=1e-20))
    check(
        "TF P'' == analytic",
        np.allclose(hdiag.numpy(), p2_ref, rtol=1e-8, atol=1e-12),
        f"{hdiag.numpy()} vs {p2_ref}",
    )

    # ---- 2b. TF autodiff EXACTLY at the knots (kdlong, PR #756): a min/max
    # clip passes the gradient through both terms at x == delta (2 delta, 4)
    for knot, p1_ref, p2_ref in ((d, d, 2.0), (0.0, 0.0, 0.0)):
        xv = tf.Variable(knot, dtype=tf.float64)
        with tf.GradientTape() as t2:
            with tf.GradientTape() as t1:
                p = W.c2_ramp(xv, d, **tf_ops)
            g = t1.gradient(p, xv)
        h2 = t2.gradient(g, xv)
        at = "delta" if knot else "0"
        check(
            f"TF P' exactly at x = {at}",
            g is not None and np.isclose(float(g), p1_ref, rtol=1e-12, atol=1e-300),
            f"{None if g is None else float(g)!r} vs {p1_ref!r}",
        )
        check(
            f"TF P'' exactly at x = {at}",
            h2 is not None and np.isclose(float(h2), p2_ref, rtol=1e-12, atol=1e-300),
            f"{None if h2 is None else float(h2)!r} vs {p2_ref!r}",
        )

    # ---- 3. per-condition raw widths
    conds = W.damping_conditions("tanh_2", "tanh_2", 2.5)
    widths = {c.label: 1e-3 / c.scale for c in conds}
    exp = {
        "lambda2 + delta_lambda2*Y^2 >= 0 at |Y|=2.5 (TMD small-b turn-on)": 1e-3
        / (2 * 12.6**2),
        "lambda2_nu >= 0 (CS small-b turn-on)": 1e-3 / 12.6**2,
        "3*lambda_inf^2*lambda4 + L2^3 >= 0 at |Y|=2.5 (TMD large-b)": 1e-3
        / (2 * 12.6**4 / 3),
        "lambda4_nu >= 0 (CS large-b leading)": 1e-3 / 12.6**4,
    }
    for lab, v in exp.items():
        check(
            f"raw width {lab}",
            np.isclose(widths[lab], v, rtol=1e-12),
            f"{widths[lab]:.4g}",
        )
    print(
        "   raw C^2 widths at delta=1e-3, b_max=12.6:",
        {k[:40]: f"{v:.3g}" for k, v in widths.items()},
    )

    # ---- 4./5. full wall through the -r path
    indata = fake_indata()
    names = np.array(
        [
            "alphaS",
            "lambda2",
            "lambda4",
            "delta_lambda2",
            "lambda2_nu",
            "lambda4_nu",
            "pdfEig0",
        ]
    )
    stub_model(indata, list(names))
    Map = W.NPDampingMapping
    Wall = W.NPDampingWall

    def make(*args):
        m = Map.parse_args(indata, *args)
        w = Wall(m, tf.float64)
        w.set_expectations(None, None, parms=names)
        return m, w

    # theta points: physical = anchor + width*theta. lambda2 = 0.4 + 0.5 t,
    # delta_lambda2 = 0.5 t, lambda2_nu = 0.15 + 0.1 t, lambda4_nu = 0.5 t.
    # Violations chosen across and beyond the ramps.
    def theta_for(l2, dl2, l4, l2nu, l4nu):
        return np.array(
            [
                0.3,
                (l2 - 0.4) / 0.5,
                (l4 - 0.4) / 0.5,
                dl2 / 0.5,
                (l2nu - 0.15) / 0.1,
                l4nu / 0.5,
                -0.2,
            ]
        )

    pts = {
        # L2(2.5) = 0.026 + 6.25 dl2: -1.5e-6 (inside its 3.15e-6 ramp) or
        # -2e-5 (beyond it)
        "L2(2.5) in ramp": theta_for(0.026, (-0.026 - 1.5e-6) / 6.25, 0.05, 0.1, 1e-3),
        "L2(2.5) beyond ramp + l4nu in ramp": theta_for(
            0.026, (-0.026 - 2e-5) / 6.25, 0.05, 0.1, -2e-8
        ),
        "several faces beyond": theta_for(-1e-4, -0.01, -0.3, -1e-4, -1e-6),
        "interior (no penalty)": theta_for(0.3, 0.01, 0.2, 0.2, 0.1),
    }

    def numpy_penalty(theta, smooth, delta=1e-3):
        v = {
            "lambda2": 0.4 + 0.5 * theta[1],
            "lambda4": 0.4 + 0.5 * theta[2],
            "delta_lambda2": 0.5 * theta[3],
            "lambda2_nu": 0.15 + 0.1 * theta[4],
            "lambda4_nu": 0.5 * theta[5],
            "lambda_inf": 1.0,
            "lambda_inf_nu": 2.0,
        }
        tot = 0.0
        for c in W.damping_conditions("tanh_2", "tanh_2", 2.5):
            if c.names in (("lambda_inf",), ("lambda_inf_nu",)):
                continue  # held -> dropped by the wall
            x = c.bound - c.value(v, W.numpy_relu2)
            tot += float(
                W.numpy_relu2(x) if smooth == "relu2" else W.c2_ramp(x, delta / c.scale)
            )
        return tot

    check(
        "test points violate where intended",
        numpy_penalty(pts["L2(2.5) in ramp"], "relu2") > 0
        and numpy_penalty(pts["L2(2.5) beyond ramp + l4nu in ramp"], "relu2") > 0
        and numpy_penalty(pts["interior (no penalty)"], "relu2") == 0,
    )
    _, wc2 = make("margin=0", "smooth=c2")
    _, wc2b = make("margin=0", "smooth=c2", "delta=1e-2", "bmax=10")
    _, wdef = make("margin=0")
    _, wrel = make("margin=0", "smooth=relu2")
    check(
        "default mapping smooth == c2 (not explicit); relu2 explicit",
        wdef.smooth == "c2"
        and not wdef.smooth_explicit
        and wrel.smooth == "relu2"
        and wrel.smooth_explicit
        and wc2.smooth_explicit,
    )
    check(
        "default tanh_2: C^2 on every active condition",
        all(fn is not None for fn in wdef._outer) and len(wdef._outer) > 0,
    )

    check(
        "c2 mapping parsed",
        wc2.smooth == "c2" and wc2.delta == 1e-3 and wc2.bmax == 12.6,
    )
    check("delta=/bmax= parsed", wc2b.delta == 1e-2 and wc2b.bmax == 10.0)

    def tf_pen(w, theta):
        return float(
            w.compute_nll_penalty(tf.constant(theta, tf.float64), None).numpy()
        )

    def tf_grad_hvp(w, theta, vec):
        x = tf.Variable(theta, dtype=tf.float64)
        with tf.GradientTape() as t2:
            with tf.GradientTape() as t1:
                p = w.compute_nll_penalty(x, None)
            g = t1.gradient(p, x)
            gv = tf.reduce_sum(g * tf.constant(vec, tf.float64))
        hv = t2.gradient(gv, x)
        return g.numpy(), hv.numpy()

    rng = np.random.default_rng(1)
    for lab, th in pts.items():
        # smooth=relu2 vs the relu^2 sum built by hand from the active conditions
        x = tf.constant(th, tf.float64)
        vals = wdef._physical(x)
        old = float(
            tf.add_n([c.penalty(vals, wdef._relu2_tf) for c in wdef._active]).numpy()
        )
        check(
            f"[{lab}] smooth=relu2 == relu2 sum, bitwise",
            tf_pen(wrel, th) == old,
        )
        check(
            f"[{lab}] default == explicit smooth=c2, bitwise",
            tf_pen(wdef, th) == tf_pen(wc2, th),
        )
        check(
            f"[{lab}] relu2 == numpy reference",
            np.isclose(
                tf_pen(wrel, th), numpy_penalty(th, "relu2"), rtol=1e-12, atol=1e-300
            ),
        )
        pc2 = tf_pen(wc2, th)
        check(
            f"[{lab}] c2 penalty == numpy reference",
            np.isclose(pc2, numpy_penalty(th, "c2"), rtol=1e-11, atol=1e-300),
            f"{pc2:.6g}",
        )
        vec = rng.normal(size=th.size)
        g, hv = tf_grad_hvp(wc2, th, vec)
        # central FD of the penalty along each coordinate; the step is far
        # below the smallest active ramp
        h = 1e-11
        fd = np.array(
            [
                (tf_pen(wc2, th + h * e) - tf_pen(wc2, th - h * e)) / (2 * h)
                for e in np.eye(th.size)
            ]
        )
        ok = np.abs(g - fd).max() <= 1e-5 * np.abs(g).max() + 1e-14
        check(
            f"[{lab}] c2 gradient == central FD",
            ok,
            f"max|g-fd| {np.abs(g - fd).max():.3g}, max|g| {np.abs(g).max():.3g}",
        )
        gp, _ = tf_grad_hvp(wc2, th + h * vec, vec)
        gm, _ = tf_grad_hvp(wc2, th - h * vec, vec)
        hfd = (gp - gm) / (2 * h)
        ok = np.abs(hv - hfd).max() <= 1e-4 * np.abs(hv).max() + 1e-12
        check(
            f"[{lab}] c2 HVP == FD of gradient",
            ok,
            f"max|hv-fd| {np.abs(hv - hfd).max():.3g}, max|hv| {np.abs(hv).max():.3g}",
        )

    # ---- 6. 1D equilibrium of -g x + k P(x)
    from scipy.optimize import minimize_scalar

    k = np.exp(16.0)
    d = 3.15e-6
    for g in (16.3, 100.0, 1.0):
        res = minimize_scalar(
            lambda x: -g * x + k * float(W.c2_ramp(x, d)),
            bounds=(0, 1e-3),
            method="bounded",
            options={"xatol": 1e-16},
        )
        xs = g / (2 * k) + d / 2 if g >= k * d else np.sqrt(g * d / k)
        check(
            f"equilibrium g={g:g} (k d = {k * d:.3g})",
            np.isclose(res.x, xs, rtol=1e-4),
            f"{res.x:.5g} vs {xs:.5g}",
        )

    # ---- 7. refusals
    def raises(fn, exc):
        try:
            fn()
        except exc:
            return True
        except Exception as e:  # noqa: BLE001
            print("   unexpected", type(e).__name__, e)
            return False
        return False

    check(
        "delta= with smooth=relu2 refused",
        raises(
            lambda: Map.parse_args(indata, "smooth=relu2", "delta=1e-3"), ValueError
        ),
    )
    check(
        "bmax= with smooth=relu2 refused",
        raises(lambda: Map.parse_args(indata, "smooth=relu2", "bmax=12"), ValueError),
    )
    m = Map.parse_args(indata, "delta=2e-3", "bmax=11")
    check(
        "delta=/bmax= accepted with the default (c2)",
        m.smooth == "c2" and m.delta == 2e-3 and m.bmax == 11.0,
    )
    check(
        "smooth=cubic refused",
        raises(lambda: Map.parse_args(indata, "smooth=cubic"), ValueError),
    )
    check(
        "delta=0 refused",
        raises(lambda: Map.parse_args(indata, "smooth=c2", "delta=0"), ValueError),
    )
    ind6 = fake_indata("tanh_6", "tanh_2")
    names6 = np.array(list(names) + ["lambda6"])
    stub_model(ind6, list(names6))

    def t6():
        w = Wall(Map.parse_args(ind6, "smooth=c2"), tf.float64)
        w.set_expectations(None, None, parms=names6)

    check("explicit smooth=c2 on tanh_6 (TMD) refused", raises(t6, NotImplementedError))

    # ---- 8. the DEFAULT on tanh_6: relu^2 on the discriminants, C^2 elsewhere
    names66 = np.array(list(names) + ["lambda6", "lambda6_nu"])
    for forms in (("tanh_6", "tanh_2"), ("tanh_2", "tanh_6"), ("tanh_6", "tanh_6")):
        ind = fake_indata(*forms)
        parms = names6 if forms == ("tanh_6", "tanh_2") else names66
        stub_model(ind, list(parms))
        tag = f"np_model={forms[0]}, np_model_nu={forms[1]}"

        def arm(*args, ind=ind, parms=parms):
            w = Wall(Map.parse_args(ind, *args), tf.float64)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                w.set_expectations(None, None, parms=parms)
            return w, buf.getvalue()

        def t6c2(arm=arm):
            arm("smooth=c2")

        check(f"[{tag}] explicit smooth=c2 refused", raises(t6c2, NotImplementedError))
        try:
            w6, out = arm("margin=0")
        except Exception as e:  # noqa: BLE001
            check(f"[{tag}] default arms", False, f"{type(e).__name__}: {e}")
            continue
        check(f"[{tag}] default arms", w6.smooth == "c2" and not w6.smooth_explicit)
        labels = [c.label for c in w6._active]
        check(
            f"[{tag}] every condition registered once",
            len(labels) == len(set(labels)),
            str(sorted({x for x in labels if labels.count(x) > 1})),
        )
        disc = [c for c in w6._active if c.scale is None]
        n_disc = (forms[0] == "tanh_6") * 2 + (forms[1] == "tanh_6")
        check(
            f"[{tag}] relu^2 on exactly the {n_disc} discriminant(s), C^2 elsewhere",
            len(disc) == n_disc
            and all(
                (fn is None) == (c.scale is None)
                for c, fn in zip(w6._active, w6._outer)
            ),
        )
        info = [ln for ln in out.splitlines() if "INFO" in ln]
        check(
            f"[{tag}] one INFO line naming the relu^2 conditions",
            len(info) == 1
            and all(c.label in info[0] for c in disc)
            and "(default)" in info[0],
            info[0] if info else "(none)",
        )
        print("   " + info[0] if info else "   (no INFO line)")
        # penalty == mixed numpy reference (relu^2 on scale None, C^2 else)
        wr6, _ = arm("margin=0", "smooth=relu2")
        idx = {n: i for i, n in enumerate(parms)}
        if forms[1] == "tanh_6":
            # ONLY the CS interior discriminant violated: lambda4_nu = -0.1,
            # lambda2_nu = 0.15, lambda6_nu = 0.01 -> 4*0.15*0.01 - 0.01 = -4e-3.
            # The default must charge exactly relu^2 of it.
            th = np.zeros(parms.size)
            th[idx["lambda4_nu"]] = -0.1 / 0.5
            th[idx["lambda6_nu"]] = (0.01 - 0.1) / 0.1
            got = tf_pen(w6, th)
            check(
                f"[{tag}] CS discriminant alone violated: default == relu^2 of it",
                np.isclose(got, 4e-3**2, rtol=1e-9) and got == tf_pen(wr6, th),
                f"{got!r} vs {4e-3 ** 2!r}",
            )
        rng6 = np.random.default_rng(6)
        for trial in range(4):
            th = rng6.normal(scale=1.5, size=parms.size)
            v = {
                n: float(W.physical_from_theta(w6.inputs["specs"][n], th[idx[n]]))
                for n in w6._idx
            }
            v.update(w6._held)
            ref = 0.0
            for c in w6._active:
                x = c.bound - c.value(v, W.numpy_relu2)
                ref += float(
                    W.numpy_relu2(x)
                    if c.scale is None
                    else W.c2_ramp(x, w6.delta / c.scale)
                )
            got = tf_pen(w6, th)
            check(
                f"[{tag}] trial {trial}: default penalty == mixed numpy reference",
                np.isclose(got, ref, rtol=1e-11, atol=1e-300) and np.isfinite(got),
                f"{got:.6g} vs {ref:.6g}",
            )
            got_r = tf_pen(wr6, th)
            ref_r = sum(
                float(W.numpy_relu2(c.bound - c.value(v, W.numpy_relu2)))
                for c in wr6._active
            )
            check(
                f"[{tag}] trial {trial}: smooth=relu2 == relu^2 numpy reference",
                np.isclose(got_r, ref_r, rtol=1e-11, atol=1e-300),
            )

    # ---- 9. PR #756 review reproducers (kdlong 2026-11-30, davidwalter2
    # 2026-12-08): each through the real param-model registration and, for
    # the hard constraints, through rabbit's own scipy adapter.
    from rabbit.constraints.scipy_adapter import build_nonlinear_constraints

    lam5 = ["lambda2", "lambda4", "delta_lambda2", "lambda2_nu", "lambda4_nu"]

    def quiet(fn, *a):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*a)

    def arm_wall(ind, parms, *args):
        w = Wall(Map.parse_args(ind, *args), tf.float64)
        quiet(lambda: w.set_expectations(None, None, parms=np.asarray(parms)))
        return w

    def domain(ind, parms, *args):
        c = W.NPDomainConstraints(ind, *args)
        quiet(c.set_layout, np.asarray(parms))
        return c

    def adapter(con, x0, frozen=()):
        """(live labels, their Jacobian rows) as rabbit's adapter keeps them.

        ``frozen``: positions frozen as rabbit freezes them (stop_gradient in
        get_x, Jacobian columns zeroed in eval_physical).
        """
        if not len(con.labels):
            return [], np.zeros((0, x0.size))
        mask = tf.constant(np.isin(np.arange(x0.size), list(frozen)))

        def val_jac(x):
            xv = tf.Variable(x, dtype=tf.float64)
            with tf.GradientTape() as t:
                v = con.values(tf.where(mask, tf.stop_gradient(xv), xv))
            j = t.jacobian(v, xv, unconnected_gradients=tf.UnconnectedGradients.ZERO)
            j = j.numpy()
            j[:, list(frozen)] = 0.0
            return v.numpy(), j

        _, info = build_nonlinear_constraints(
            val_jac, lambda x, v: None, x0, con.lower, con.upper, con.labels
        )
        live = info["live"]
        return [lab for lab, k in zip(con.labels, live) if k], val_jac(x0)[1][live]

    def model_parms(m):
        return [p.decode() if isinstance(p, bytes) else str(p) for p in m.params]

    # A (P1, :779): lambda4_nu NOT fitted, pinned by xparam_default at -0.1
    # (anti-damping); the card says 0.
    indA = fake_indata()
    mA = stub_model(
        indA,
        ["alphaS", "lambda2", "lambda4", "delta_lambda2", "lambda2_nu", "pdfEig0"],
        xparam_default="lambda4_nu=-0.1",
    )
    pA = model_parms(mA)
    fullA = mA.scetlib_full_vector_tf(tf.zeros(len(pA), tf.float64)).numpy()
    check(
        "[A] precondition: the model evaluates lambda4_nu = -0.1",
        fullA[mA.rabbit_names.index("lambda4_nu")] == -0.1,
    )
    check(
        "[A] wall refuses the anti-damping held lambda4_nu",
        raises(lambda: arm_wall(indA, pA), ValueError),
    )
    check(
        "[A] NPDomainConstraints refuses it too",
        raises(lambda: domain(indA, pA, "margin=0"), ValueError),
    )
    check(
        "[A] wall refuses a fit with no SCETlibADParamModel registered",
        raises(lambda: arm_wall(fake_indata(), pA), ValueError),
    )
    # A, fitted lambdas: a model anchor off the card (anchor_override) must
    # reach the wall; the fit vector is permuted to check name resolution.
    indA2 = fake_indata()
    mA2 = stub_model(
        indA2,
        ["alphaS"] + lam5 + ["pdfEig0"],
        anchor_override={"lambda4_nu": 0.05, "lambda2": 0.3, "lambda_inf": 0.8},
    )
    pA2 = model_parms(mA2)
    perm = list(reversed(pA2)) + ["someNuisance"]
    try:
        wA2 = arm_wall(indA2, perm)
        thA2 = np.random.default_rng(2).normal(size=len(perm))
        full = mA2.scetlib_full_vector_tf(
            tf.constant([thA2[perm.index(n)] for n in pA2], tf.float64)
        ).numpy()
        vals = wA2._physical(tf.constant(thA2, tf.float64))
        bad = {
            n: (float(vals[n]), float(full[mA2.rabbit_names.index(n)]))
            for n in wA2.inputs["names"]
            if not np.isclose(
                float(vals[n]), full[mA2.rabbit_names.index(n)], rtol=1e-14, atol=0
            )
        }
        check("[A] wall lambdas == the model's SCETlib vector", not bad, str(bad))
    except Exception as e:  # noqa: BLE001
        check("[A] wall lambdas == the model's SCETlib vector", False, repr(e))

    # B (P1, :412): tanh_6 CS, lambda4_nu floated from 0, lambda6_nu held at 0
    indB = fake_indata("tanh_2", "tanh_6", lambda6_nu=0.0)
    mB = stub_model(indB, ["alphaS"] + lam5 + ["pdfEig0"])
    pB = model_parms(mB)
    x0B = np.zeros(len(pB))
    try:
        labB, jB = adapter(domain(indB, pB, "margin=0"), x0B)
        col = pB.index("lambda4_nu")
        check(
            "[B] a row that moves lambda4_nu reaches trust-constr",
            bool(np.any(jB[:, col] != 0.0)),
            str(labB),
        )
        conB = domain(indB, pB, "margin=0")
        xbad = x0B.copy()
        xbad[col] = -0.2  # lambda4_nu = -0.1
        vbad = conB.values(tf.constant(xbad, tf.float64)).numpy()
        rows = [i for i, lab in enumerate(conB.labels) if lab in labB]
        check(
            "[B] lambda4_nu = -0.1 violates a live row",
            bool(np.any(vbad[rows] < conB.lower[rows])),
        )
    except Exception as e:  # noqa: BLE001
        check("[B] a row that moves lambda4_nu reaches trust-constr", False, repr(e))

    # C (P2, :466): lambda2 held at 0, delta_lambda2 floated, margin=0.01
    indC = fake_indata(lambda2=0.0)
    mC = stub_model(
        indC,
        ["alphaS", "lambda4", "delta_lambda2", "lambda2_nu", "lambda4_nu", "pdfEig0"],
    )
    pC = model_parms(mC)
    try:
        adapter(domain(indC, pC, "margin=0.01"), np.zeros(len(pC)))
        check("[C] margin=0.01 hard constraints pass rabbit's adapter", True)
    except Exception as e:  # noqa: BLE001
        check("[C] margin=0.01 hard constraints pass rabbit's adapter", False, repr(e))
    wC = arm_wall(indC, pC, "margin=0.01")
    thC = np.zeros(len(pC))
    thC[pC.index("delta_lambda2")] = 0.02  # L2(2.5) = 6.25*0.01 >= 0.01
    thC[pC.index("lambda4_nu")] = 0.04  # lambda4_nu = 0.02 >= 0.01
    check(
        "[C] soft wall: no penalty at a point satisfying every margin",
        tf_pen(wC, thC) == 0.0,
        f"{tf_pen(wC, thC)!r}",
    )
    for tmd in ("tanh_2", "tanh_6"):
        y0 = [
            c for c in W.damping_conditions(tmd, "tanh_2", 2.5) if "|Y|=0 " in c.label
        ]
        check(
            f"[C] no |Y|=0 row lists delta_lambda2 ({tmd})",
            len(y0) == 2 and all("delta_lambda2" not in c.names for c in y0),
            str([c.names for c in y0]),
        )

    # D (kdlong, :802): a frozen lambda_inf below the 1e-3 floor
    for linf, bad in ((0.0005, True), (1e-3, False)):
        indD = fake_indata(lambda_inf=linf)
        stub_model(indD, ["alphaS"] + lam5 + ["pdfEig0"])
        pD = ["alphaS"] + lam5 + ["pdfEig0"]
        if bad:
            ok = raises(lambda: arm_wall(indD, pD), ValueError)
        else:
            try:
                arm_wall(indD, pD)
                ok = True
            except Exception as e:  # noqa: BLE001
                ok = False
                print("   unexpected", repr(e))
        check(
            f"[D] frozen lambda_inf = {linf:g} {'refused' if bad else 'accepted'}",
            ok,
        )

    # E through the wall: the lambda4_nu face exactly at its ramp join
    indE = fake_indata()
    stub_model(indE, ["alphaS"] + lam5 + ["pdfEig0"])
    pE = ["alphaS"] + lam5 + ["pdfEig0"]
    wE = arm_wall(indE, pE)
    cE = [c for c in wE._active if c.label.startswith("lambda4_nu")][0]
    dE = wE.delta / cE.scale
    thE = np.zeros(len(pE))
    thE[pE.index("lambda4_nu")] = -2.0 * dE  # bound - coeff = d exactly
    gE, hE = tf_grad_hvp(wE, thE, np.eye(len(pE))[pE.index("lambda4_nu")])
    iE = pE.index("lambda4_nu")
    check(
        "[E] wall gradient / curvature exactly at a ramp join",
        np.isclose(gE[iE], -0.5 * dE, rtol=1e-12)
        and np.isclose(hE[iE], 0.5, rtol=1e-12),
        f"g {gE[iE]!r} (want {-0.5 * dE!r}), h {hE[iE]!r} (want 0.5)",
    )

    # ---- 10. rows rabbit's adapter dropped beyond item B (follow-up): a
    # tanh_6 discriminant P - relu(-x)^2 >= 0 with P constant (held or frozen
    # by rabbit's --freezeParameters) must reach trust-constr as its exact
    # equivalent x >= -sqrt(P), and must not move the region.
    def live_check(tag, ind, fit, name, bad, good, freeze=(), live_label=None):
        """A live row moves ``name`` (or: ``live_label`` is live); theta ``bad``
        violates a live row, each ``good`` satisfies them all (theta = 0
        elsewhere)."""
        try:
            m = stub_model(ind, fit, freeze=freeze)
            pp = model_parms(m)
            con = domain(ind, pp, "margin=0")
            fz = [pp.index(n) for n in freeze]
            x0 = np.zeros(len(pp))
            labs, jac = adapter(con, x0, fz)
            col = pp.index(name)
            moves = (
                any(lab.startswith(live_label) for lab in labs)
                if live_label is not None
                else bool(np.any(jac[:, col] != 0.0))
            )
            check(
                f"[{tag}] a live row moves {name}"
                + (f" ({live_label})" if live_label else ""),
                moves and bool(np.all(np.isfinite(jac))),
                str(labs),
            )
            rows = [i for i, lab in enumerate(con.labels) if lab in labs]

            def ok_at(theta):
                x = x0.copy()
                x[col] = theta
                v = con.values(tf.constant(x, tf.float64)).numpy()
                return bool(np.all(v[rows] >= con.lower[rows] - 1e-12))

            check(f"[{tag}] {name} theta={bad:g} violates a live row", not ok_at(bad))
            for g_ in good:
                check(f"[{tag}] {name} theta={g_:g} still allowed", ok_at(g_))
        except Exception as e:  # noqa: BLE001
            check(f"[{tag}] a live row moves {name}", False, repr(e))

    fit_cs = ["alphaS"] + lam5 + ["pdfEig0"]
    # 1a. tanh_6 TMD, lambda6 held at 0: cubic = 3*lambda4 + 0.064 >= 0, i.e.
    # lambda4 >= -0.0213 (theta = (lambda4 - 0.4)/0.5 >= -0.843)
    live_check(
        "1a TMD l6 held 0",
        fake_indata("tanh_6", "tanh_2", lambda6=0.0),
        fit_cs,
        "lambda4",
        -0.9,
        (-0.8, 0.0),
    )
    # 1a-b. tanh_6 TMD, lambda2, delta_lambda2, lambda6 held (0.4, 0, 0.1):
    # P = 36*0.4*0.1 = 1.44 -> cubic >= -1.2, lambda4 >= -0.4213 (theta -1.643)
    live_check(
        "1a TMD P held 1.44",
        fake_indata("tanh_6", "tanh_2"),
        ["alphaS", "lambda4", "lambda2_nu", "lambda4_nu", "pdfEig0"],
        "lambda4",
        -1.7,
        (-1.6, 0.0),
    )
    # 1b. tanh_6 CS, lambda2_nu and lambda6_nu held (0.15, 0.1): P = 0.06 ->
    # lambda4_nu >= -0.2449 (theta -0.4899)
    live_check(
        "1b CS P held 0.06",
        fake_indata("tanh_2", "tanh_6"),
        ["alphaS", "lambda2", "lambda4", "delta_lambda2", "lambda4_nu", "pdfEig0"],
        "lambda4_nu",
        -0.5,
        (-0.48, 0.0),
    )
    # 2a. lambda6_nu FITTED but frozen by --freezeParameters at 0
    fit66 = fit_cs + ["lambda6_nu"]
    live_check(
        "2a CS l6nu frozen 0",
        fake_indata("tanh_2", "tanh_6", lambda6_nu=0.0),
        fit66,
        "lambda4_nu",
        -0.02,
        (0.0, 0.1),
        freeze=("lambda6_nu",),
    )
    # 2b. frozen at 0.1 (non-degenerate): the original row stays, so
    # lambda4_nu = -0.1 (lambda4_nu^2 = 0.01 <= 4*0.15*0.1) is still allowed
    live_check(
        "2b CS l6nu frozen 0.1",
        fake_indata("tanh_2", "tanh_6"),
        fit66,
        "lambda4_nu",
        -0.5,
        (-0.2, 0.0),
        freeze=("lambda6_nu",),
        live_label="4*lambda2_nu*lambda6_nu - relu(-lambda4_nu)^2 >= 0 (CS interior)",
    )
    # 2c. lambda2_nu and lambda6_nu both frozen (0.15, 0.1): lambda4_nu >=
    # -0.2449, decided at run time
    live_check(
        "2c CS l2nu+l6nu frozen",
        fake_indata("tanh_2", "tanh_6"),
        fit66,
        "lambda4_nu",
        -0.5,
        (-0.48, 0.0),
        freeze=("lambda2_nu", "lambda6_nu"),
    )
    # 2d. tanh_6 TMD, lambda6 fitted but frozen at 0
    live_check(
        "2d TMD l6 frozen 0",
        fake_indata("tanh_6", "tanh_2", lambda6=0.0),
        fit_cs + ["lambda6"],
        "lambda4",
        -0.9,
        (-0.8, 0.0),
        freeze=("lambda6",),
    )
    # 2e. the soft wall with lambda6_nu frozen at 0: a penalty for
    # lambda4_nu < 0, and a finite gradient (frozen as rabbit freezes)
    ind2 = fake_indata("tanh_2", "tanh_6", lambda6_nu=0.0)
    m2 = stub_model(ind2, fit66, freeze=("lambda6_nu",))
    p2 = model_parms(m2)
    w2 = arm_wall(ind2, p2)
    th2 = np.zeros(len(p2))
    th2[p2.index("lambda4_nu")] = -0.02
    mask2 = tf.constant([n == "lambda6_nu" for n in p2])
    x2 = tf.Variable(th2, dtype=tf.float64)
    with tf.GradientTape() as t2_:
        pen2 = w2.compute_nll_penalty(tf.where(mask2, tf.stop_gradient(x2), x2), None)
    g2 = t2_.gradient(pen2, x2).numpy()
    check(
        "[2e] soft wall, frozen lambda6_nu = 0: penalty > 0, finite gradient",
        float(pen2) > 0.0 and bool(np.all(np.isfinite(g2))),
        f"{float(pen2)!r}",
    )

    print(f"\n{len(FAIL)} failure(s)" + (f": {FAIL}" if FAIL else ""))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
