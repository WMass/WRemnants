#!/usr/bin/env python3
"""Tests of wremnants/postprocessing/scetlib_ad/np_damping_wall.py.

No SCETlib cache: a stand-in card (tanh_2 or tanh_6 forms, gen |Y| to 2.5) and
a SCETlibADParamModel without a cache (its real _register_params and
scetlib_full_vector_tf), armed by a stand-in for rabbit's Fitter.

    python scripts/tests/test_np_damping_wall_c2.py

  1. c2_ramp: P, P', P'' continuous at 0 and delta; the piecewise form.
  2. TF autodiff of c2_ramp, including exactly at x = 0 and x = delta.
  3. Per-condition ramp width delta / scale.
  4. NPDampingWall: penalty == a numpy reference; gradient and
     Hessian-vector product == finite differences.
  5. Equilibrium of -g x + k P(x).
  6. tanh_6: relu^2 on the discriminants, C^2 elsewhere, each condition once,
     penalty == the numpy reference.
  7. The lambdas are the model's: a held lambda pinned off the card is
     refused when anti-damping, anchors off the card reach the wall, the
     composite (saturated test) layout, no model -> refused.
  8. Rows that reach rabbit's constraint adapter: a tanh_6 discriminant with a
     held or frozen constant product, the |Y| = 0 rows without delta_lambda2;
     held lambda_inf below the floor refused; the wall at a ramp join.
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
    for k, v in card.items():  # None drops the key
        if v is None:
            npsec.pop(k, None)
        else:
            npsec[k] = str(v)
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


def stub_model(indata, fit_params, xparam_default=None, anchor_override=None):
    """SCETlibADParamModel without a cache: registry = the card's lambdas +
    alphaS + pdfEig0, anchored at the card (``anchor_override`` applied)."""
    from wremnants.postprocessing.scetlib_ad import params as adp
    from wremnants.postprocessing.scetlib_ad.param_model import SCETlibADParamModel

    cfg = indata.metadata["scetlib_corr_config"]["Z"]["config"]
    lams = [k for k in cfg["Nonperturbative"] if k.startswith(("lambda", "delta"))]
    lams += [
        n for n in (anchor_override or {}) if n not in lams + ["alphaS", "pdfEig0"]
    ]
    m = SCETlibADParamModel.__new__(SCETlibADParamModel)
    m.indata = indata
    m.rabbit_names = ["alphaS"] + lams + ["pdfEig0"]
    anchor = {"alphaS": 0.118, "pdfEig0": 0.0}
    anchor.update({n: adp.corr_anchor_value(cfg, n) for n in lams})
    anchor.update(anchor_override or {})
    m._anchor = np.array([anchor[n] for n in m.rabbit_names], dtype=np.float64)
    m._env_spec = None
    m._qed_selected = ()  # a cache without QED order steps
    m.pdf_coeff_scale = 1.0
    fit = [n for n in fit_params if n in m.rabbit_names]
    with contextlib.redirect_stdout(io.StringIO()):
        m._register_params(",".join(fit), "alphaS", xparam_default)
    return m


def model_parms(m):
    return [p.decode() if isinstance(p, bytes) else str(p) for p in m.params]


class FakeFitter:
    """What the wall reads from rabbit's Fitter, armed as Fitter.arm_regularizers
    arms (regularizers, then constraints)."""

    def __init__(self, pm, parms, regularizers=(), constraints=(), frozen=()):
        self.tau = 8.0
        self.param_model = pm
        self.parms = np.asarray(parms)
        self.regularizers = list(regularizers)
        self.constraints = list(constraints)
        self.frozen_indices = np.array([list(parms).index(n) for n in frozen], int)

    def arm_regularizers(self):
        for reg in self.regularizers:
            reg.set_expectations(None, None, parms=self.parms)
        for con in self.constraints:
            con.set_layout(self.parms)


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def analytic(x, d):
    """P, P', P'' of the C^2 ramp, piecewise."""
    x = np.asarray(x, dtype=np.float64)
    p = np.where(
        x <= 0, 0.0, np.where(x < d, x**3 / (3 * d), x * x - d * x + d * d / 3)
    )
    p1 = np.where(x <= 0, 0.0, np.where(x < d, x * x / d, 2 * x - d))
    p2 = np.where(x <= 0, 0.0, np.where(x < d, 2 * x / d, 2.0))
    return p, p1, p2


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        print("   unexpected", type(e).__name__, e)
        return False
    return False


def main():
    import tensorflow as tf

    from rabbit.constraints.scipy_adapter import build_nonlinear_constraints
    from wremnants.postprocessing.scetlib_ad import np_damping_wall as W

    Map, Wall = W.NPDampingMapping, W.NPDampingWall

    def arm_wall(ind, m, *args, extra=(), frozen=(), pm=None):
        w = Wall(quiet(Map.parse_args, ind, *args), tf.float64)
        parms = model_parms(m) + list(extra)
        fitter = FakeFitter(m if pm is None else pm, parms, [w], frozen=frozen)
        quiet(fitter.arm_regularizers)
        return w, parms

    def domain(ind, m, *args, frozen=()):
        con = quiet(W.NPDomainConstraints, ind, *args)
        parms = model_parms(m)
        quiet(FakeFitter(m, parms, constraints=[con], frozen=frozen).arm_regularizers)
        return con, parms

    def adapter(con, x0, frozen=()):
        """(live labels, their Jacobian rows) as rabbit's adapter keeps them,
        frozen positions treated as rabbit treats them."""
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

    def tf_pen(w, theta):
        return float(w.compute_nll_penalty(tf.constant(theta, tf.float64), None))

    def tf_grad_hvp(w, theta, vec):
        x = tf.Variable(theta, dtype=tf.float64)
        with tf.GradientTape() as t2:
            with tf.GradientTape() as t1:
                p = w.compute_nll_penalty(x, None)
            g = t1.gradient(p, x)
            gv = tf.reduce_sum(g * tf.constant(vec, tf.float64))
        return g.numpy(), t2.gradient(gv, x).numpy()

    # ---- 1. the ramp
    for d in (1e-3, 3.15e-6, 5.95e-8):
        xs = np.concatenate([np.linspace(-2 * d, 3 * d, 1001), [d * 10, d * 1e3]])
        p = W.c2_ramp(xs, d)
        check(
            f"c2_ramp == piecewise P (d={d:g})",
            np.allclose(p, analytic(xs, d)[0], rtol=1e-12, atol=1e-30 * d * d),
        )
        h = 1e-4 * d
        f = lambda x: float(W.c2_ramp(np.float64(x), d))  # noqa: E731
        for knot in (0.0, d):
            dl, dr = (f(knot) - f(knot - h)) / h, (f(knot + h) - f(knot)) / h
            d2l = (f(knot) - 2 * f(knot - h) + f(knot - 2 * h)) / h**2
            d2r = (f(knot + 2 * h) - 2 * f(knot + h) + f(knot)) / h**2
            at = "0" if knot == 0 else "d"
            check(f"FD slope continuous at {at} (d={d:g})", abs(dl - dr) < 1e-3 * d)
            check(f"FD curvature continuous at {at} (d={d:g})", abs(d2l - d2r) < 4e-3)

    # ---- 2. TF autodiff, including exactly at the knots
    d = 3.15e-6
    xs = np.array(
        [-d, 0.0, 1e-3 * d, 0.5 * d, (1 - 1e-6) * d, d, (1 + 1e-6) * d, 2 * d, 100 * d]
    )
    x = tf.Variable(xs, dtype=tf.float64)
    with tf.GradientTape() as t2:
        with tf.GradientTape() as t1:
            s = tf.reduce_sum(W.c2_ramp(x, d, maximum=tf.maximum, where=tf.where))
        g = t1.gradient(s, x)
    hdiag = t2.gradient(g, x)
    _, p1_ref, p2_ref = analytic(xs, d)
    check("TF P' == analytic", np.allclose(g.numpy(), p1_ref, rtol=1e-10, atol=1e-20))
    check(
        "TF P'' == analytic (x = 0 and x = delta included)",
        np.allclose(hdiag.numpy(), p2_ref, rtol=1e-8, atol=1e-12),
        f"{hdiag.numpy()}",
    )

    # ---- 3. ramp widths
    widths = {
        c.label: 1e-3 / c.scale for c in W.damping_conditions("tanh_2", "tanh_2", 2.5)
    }
    for lab, v in {
        "lambda2 + delta_lambda2*Y^2 >= 0 at |Y|=2.5 (TMD small-b turn-on)": 1e-3
        / (2 * 12.6**2),
        "lambda2_nu >= 0 (CS small-b turn-on)": 1e-3 / 12.6**2,
        "3*lambda_inf^2*lambda4 + L2^3 >= 0 at |Y|=2.5 (TMD large-b)": 1e-3
        / (2 * 12.6**4 / 3),
        "lambda4_nu >= 0 (CS large-b leading)": 1e-3 / 12.6**4,
    }.items():
        check(f"ramp width {lab}", np.isclose(widths[lab], v, rtol=1e-12))

    # ---- 4. the wall: penalty, gradient, HVP
    lam5 = ["lambda2", "lambda4", "delta_lambda2", "lambda2_nu", "lambda4_nu"]
    fit7 = ["alphaS"] + lam5 + ["pdfEig0"]
    indata = fake_indata()
    m4 = stub_model(indata, fit7)
    wc2, p4 = arm_wall(indata, m4, "margin=0")

    # physical = anchor + width*theta: lambda2 = 0.4 + 0.5 t, lambda4 = 0.4 +
    # 0.5 t, delta_lambda2 = 0.5 t, lambda2_nu = 0.15 + 0.1 t, lambda4_nu = 0.5 t
    def theta_for(l2, dl2, l4, l2nu, l4nu):
        return np.array(
            [0.3, (l2 - 0.4) / 0.5, (l4 - 0.4) / 0.5, dl2 / 0.5, (l2nu - 0.15) / 0.1]
            + [l4nu / 0.5, -0.2]
        )

    pts = {
        "L2(2.5) in ramp": theta_for(0.026, (-0.026 - 1.5e-6) / 6.25, 0.05, 0.1, 1e-3),
        "L2(2.5) beyond ramp + l4nu in ramp": theta_for(
            0.026, (-0.026 - 2e-5) / 6.25, 0.05, 0.1, -2e-8
        ),
        "several faces beyond": theta_for(-1e-4, -0.01, -0.3, -1e-4, -1e-6),
        "interior (no penalty)": theta_for(0.3, 0.01, 0.2, 0.2, 0.1),
    }

    def numpy_penalty(theta):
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
                continue  # held
            tot += float(W.c2_ramp(c.bound - c.value(v, W.numpy_relu2), 1e-3 / c.scale))
        return tot

    check(
        "test points violate where intended",
        numpy_penalty(pts["L2(2.5) in ramp"]) > 0
        and numpy_penalty(pts["interior (no penalty)"]) == 0,
    )
    rng = np.random.default_rng(1)
    for lab, th in pts.items():
        pc2 = tf_pen(wc2, th)
        check(
            f"[{lab}] penalty == numpy reference",
            np.isclose(pc2, numpy_penalty(th), rtol=1e-11, atol=1e-300),
            f"{pc2:.6g}",
        )
        vec = rng.normal(size=th.size)
        g, hv = tf_grad_hvp(wc2, th, vec)
        h = 1e-11
        fd = np.array(
            [
                (tf_pen(wc2, th + h * e) - tf_pen(wc2, th - h * e)) / (2 * h)
                for e in np.eye(th.size)
            ]
        )
        check(
            f"[{lab}] gradient == central FD",
            np.abs(g - fd).max() <= 1e-5 * np.abs(g).max() + 1e-14,
        )
        gp, _ = tf_grad_hvp(wc2, th + h * vec, vec)
        gm, _ = tf_grad_hvp(wc2, th - h * vec, vec)
        hfd = (gp - gm) / (2 * h)
        check(
            f"[{lab}] HVP == FD of gradient",
            np.abs(hv - hfd).max() <= 1e-4 * np.abs(hv).max() + 1e-12,
        )

    # ---- 5. 1D equilibrium of -g x + k P(x)
    from scipy.optimize import minimize_scalar

    k, d = np.exp(16.0), 3.15e-6
    for g_ in (16.3, 100.0, 1.0):
        res = minimize_scalar(
            lambda x: -g_ * x + k * float(W.c2_ramp(x, d)),
            bounds=(0, 1e-3),
            method="bounded",
            options={"xatol": 1e-16},
        )
        xs_ = g_ / (2 * k) + d / 2 if g_ >= k * d else np.sqrt(g_ * d / k)
        check(f"equilibrium g={g_:g}", np.isclose(res.x, xs_, rtol=1e-4))

    # ---- 6. tanh_6
    for forms in (("tanh_6", "tanh_2"), ("tanh_2", "tanh_6"), ("tanh_6", "tanh_6")):
        ind = fake_indata(*forms)
        tag = f"np_model={forms[0]}, np_model_nu={forms[1]}"
        m6 = stub_model(ind, fit7 + ["lambda6", "lambda6_nu"])
        w6, parms = arm_wall(ind, m6)
        labels = [c.label for c in w6._active]
        check(f"[{tag}] every condition once", len(labels) == len(set(labels)))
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
        idx = {n: i for i, n in enumerate(parms)}
        if forms[1] == "tanh_6":
            # only the CS discriminant violated: 4*0.15*0.01 - 0.1^2 = -4e-3
            th = np.zeros(len(parms))
            th[idx["lambda4_nu"]] = -0.1 / 0.5
            th[idx["lambda6_nu"]] = (0.01 - 0.1) / 0.1
            check(
                f"[{tag}] CS discriminant alone violated: relu^2 of it",
                np.isclose(tf_pen(w6, th), 4e-3**2, rtol=1e-9),
            )
        card6 = W.resolve_wall_inputs(ind)
        rng6 = np.random.default_rng(6)
        for trial in range(4):
            th = rng6.normal(scale=1.5, size=len(parms))
            v = {
                n: float(W.physical_from_theta(card6["specs"][n], th[idx[n]]))
                for n in w6._idx
            }
            v.update(w6._held)
            ref = 0.0
            for c in w6._active:
                x_ = c.bound - c.value(v, W.numpy_relu2)
                ref += float(
                    W.numpy_relu2(x_)
                    if c.scale is None
                    else W.c2_ramp(x_, W.NP_WALL_C2_DELTA / c.scale)
                )
            got = tf_pen(w6, th)
            check(
                f"[{tag}] trial {trial}: penalty == numpy reference",
                np.isclose(got, ref, rtol=1e-11, atol=1e-300) and np.isfinite(got),
            )

    # ---- 7. the lambdas are the model's
    # a held lambda4_nu at -0.1 by anchor_override (the card says 0)
    indA = fake_indata()
    mA = stub_model(indA, fit7[:5] + ["pdfEig0"], anchor_override={"lambda4_nu": -0.1})
    fullA = mA.scetlib_full_vector_tf(tf.zeros(len(mA.params), tf.float64)).numpy()
    check(
        "[A] the model evaluates lambda4_nu = -0.1",
        fullA[mA.rabbit_names.index("lambda4_nu")] == -0.1,
    )
    check("[A] wall refuses it", raises(lambda: arm_wall(indA, mA), ValueError))
    check(
        "[A] NPDomainConstraints refuses it",
        raises(lambda: domain(indA, mA, "margin=0"), ValueError),
    )
    # anchors off the card reach the wall, plain and inside a composite
    from rabbit.param_models.param_model import CompositeParamModel

    class Toy:
        npoi, npou, nparams = 2, 1, 3
        params = np.array([b"sat0", b"sat1", b"toynui"])
        xparamdefault = tf.zeros([3], dtype=tf.float64)
        allowNegativeParam = True
        is_linear = True

        def compute(self, param, full=False):
            return tf.ones([], dtype=tf.float64)

    indA2 = fake_indata()
    mA2 = stub_model(
        indA2,
        fit7,
        anchor_override={"lambda4_nu": 0.05, "lambda2": 0.3, "lambda_inf": 0.8},
    )
    pA2 = model_parms(mA2)
    for layout in ("plain", "composite"):
        try:
            if layout == "plain":
                wA2, parms = arm_wall(indA2, mA2, extra=["someNuisance"])
                sub_th = lambda th: th[: len(pA2)]  # noqa: E731
            else:
                comp = CompositeParamModel([Toy(), mA2])
                parms = [str(n) for n in np.asarray(comp.params).astype(str)]
                parms += ["someNuisance"]
                w = Wall(quiet(Map.parse_args, indA2), tf.float64)
                quiet(FakeFitter(comp, parms, [w]).arm_regularizers)
                wA2 = w
                sub_th = lambda th: np.array(  # noqa: E731
                    [th[parms.index(n)] for n in pA2]
                )
            th = np.random.default_rng(2).normal(size=len(parms))
            full = mA2.scetlib_full_vector_tf(tf.constant(sub_th(th))).numpy()
            vals = wA2._physical(tf.constant(th, tf.float64))
            bad = {
                n: (float(vals[n]), float(full[mA2.rabbit_names.index(n)]))
                for n in wA2.inputs["names"]
                if not np.isclose(
                    float(vals[n]), full[mA2.rabbit_names.index(n)], rtol=1e-14, atol=0
                )
            }
            check(
                f"[A] {layout}: wall lambdas == the model's vector", not bad, str(bad)
            )
        except Exception as e:  # noqa: BLE001
            check(f"[A] {layout}: wall lambdas == the model's vector", False, repr(e))

    def no_model():
        w = Wall(quiet(Map.parse_args, indA2), tf.float64)
        w.set_expectations(None, None, parms=np.array(pA2))

    check("[A] no fitter and no override refused", raises(no_model, ValueError))
    wo = Wall(quiet(Map.parse_args, indA2), tf.float64)
    wo.param_model_override = mA2
    quiet(lambda: wo.set_expectations(None, None, parms=np.array(pA2)))
    check("[A] param_model_override arms without a fitter", len(wo._active) > 0)

    # ---- 8. rows reaching rabbit's adapter
    def live_check(tag, ind, fit, name, bad, good, frozen=(), live_label=None):
        """A live row moves ``name`` (or ``live_label`` is live); theta ``bad``
        violates a live row, each ``good`` satisfies them all."""
        try:
            m = stub_model(ind, fit)
            con, pp = domain(ind, m, "margin=0", frozen=frozen)
            x0 = np.zeros(len(pp))
            labs, jac = adapter(con, x0, [pp.index(n) for n in frozen])
            col = pp.index(name)
            moves = (
                any(lab.startswith(live_label) for lab in labs)
                if live_label
                else bool(np.any(jac[:, col] != 0.0))
            )
            check(
                f"[{tag}] a live row moves {name}",
                moves and bool(np.all(np.isfinite(jac))),
                str(labs),
            )
            rows = [i for i, lab in enumerate(con.labels) if lab in labs]

            def ok_at(theta):
                x_ = x0.copy()
                x_[col] = theta
                v = con.values(tf.constant(x_, tf.float64)).numpy()
                return bool(np.all(v[rows] >= con.lower[rows] - 1e-12))

            check(f"[{tag}] {name} theta={bad:g} violates a live row", not ok_at(bad))
            for g_ in good:
                check(f"[{tag}] {name} theta={g_:g} still allowed", ok_at(g_))
        except Exception as e:  # noqa: BLE001
            check(f"[{tag}] a live row moves {name}", False, repr(e))

    # B. tanh_6 CS, lambda6_nu held at 0: lambda4_nu >= 0
    live_check(
        "B CS l6nu held 0",
        fake_indata("tanh_2", "tanh_6", lambda6_nu=0.0),
        fit7,
        "lambda4_nu",
        -0.2,
        (0.0,),
    )
    # tanh_6 TMD, lambda6 held at 0: cubic = 3*lambda4 + 0.064 >= 0
    live_check(
        "TMD l6 held 0",
        fake_indata("tanh_6", "tanh_2", lambda6=0.0),
        fit7,
        "lambda4",
        -0.9,
        (-0.8, 0.0),
    )
    # tanh_6 TMD, lambda2, delta_lambda2, lambda6 held: cubic >= -sqrt(1.44)
    live_check(
        "TMD product held 1.44",
        fake_indata("tanh_6", "tanh_2"),
        ["alphaS", "lambda4", "lambda2_nu", "lambda4_nu", "pdfEig0"],
        "lambda4",
        -1.7,
        (-1.6, 0.0),
    )
    # tanh_6 CS, lambda2_nu and lambda6_nu held: lambda4_nu >= -sqrt(0.06)
    live_check(
        "CS product held 0.06",
        fake_indata("tanh_2", "tanh_6"),
        ["alphaS", "lambda2", "lambda4", "delta_lambda2", "lambda4_nu", "pdfEig0"],
        "lambda4_nu",
        -0.5,
        (-0.48, 0.0),
    )
    fit66 = fit7 + ["lambda6_nu"]
    # lambda6_nu fitted but frozen by rabbit at 0
    live_check(
        "CS l6nu frozen 0",
        fake_indata("tanh_2", "tanh_6", lambda6_nu=0.0),
        fit66,
        "lambda4_nu",
        -0.02,
        (0.0, 0.1),
        frozen=("lambda6_nu",),
    )
    # frozen at 0.1: the original row, lambda4_nu = -0.1 still allowed
    live_check(
        "CS l6nu frozen 0.1",
        fake_indata("tanh_2", "tanh_6"),
        fit66,
        "lambda4_nu",
        -0.5,
        (-0.2, 0.0),
        frozen=("lambda6_nu",),
        live_label="4*lambda2_nu*lambda6_nu - relu(-lambda4_nu)^2 >= 0 (CS interior)",
    )
    live_check(
        "CS l2nu+l6nu frozen",
        fake_indata("tanh_2", "tanh_6"),
        fit66,
        "lambda4_nu",
        -0.5,
        (-0.48, 0.0),
        frozen=("lambda2_nu", "lambda6_nu"),
    )
    live_check(
        "TMD l6 frozen 0",
        fake_indata("tanh_6", "tanh_2", lambda6=0.0),
        fit7 + ["lambda6"],
        "lambda4",
        -0.9,
        (-0.8, 0.0),
        frozen=("lambda6",),
    )
    # the soft wall with lambda6_nu frozen at 0: penalised, finite gradient
    ind2 = fake_indata("tanh_2", "tanh_6", lambda6_nu=0.0)
    m2 = stub_model(ind2, fit66)
    w2, p2 = arm_wall(ind2, m2, frozen=("lambda6_nu",))
    th2 = np.zeros(len(p2))
    th2[p2.index("lambda4_nu")] = -0.02
    mask2 = tf.constant([n == "lambda6_nu" for n in p2])
    x2 = tf.Variable(th2, dtype=tf.float64)
    with tf.GradientTape() as tape:
        pen2 = w2.compute_nll_penalty(tf.where(mask2, tf.stop_gradient(x2), x2), None)
    g2 = tape.gradient(pen2, x2).numpy()
    check(
        "soft wall, lambda6_nu frozen at 0: penalty > 0, finite gradient",
        float(pen2) > 0.0 and bool(np.all(np.isfinite(g2))),
    )

    # C. lambda2 held at 0, delta_lambda2 fitted, margin=0.01
    indC = fake_indata(lambda2=0.0)
    mC = stub_model(
        indC,
        ["alphaS", "lambda4", "delta_lambda2", "lambda2_nu"]
        + ["lambda4_nu", "pdfEig0"],
    )
    try:
        conC, pC = domain(indC, mC, "margin=0.01")
        adapter(conC, np.zeros(len(pC)))
        check("[C] margin=0.01 rows pass rabbit's adapter", True)
    except Exception as e:  # noqa: BLE001
        check("[C] margin=0.01 rows pass rabbit's adapter", False, repr(e))
    wC, pC = arm_wall(indC, mC, "margin=0.01")
    thC = np.zeros(len(pC))
    thC[pC.index("delta_lambda2")] = 0.02  # L2(2.5) = 0.0625
    thC[pC.index("lambda4_nu")] = 0.04  # lambda4_nu = 0.02
    check("[C] no penalty where every margin holds", tf_pen(wC, thC) == 0.0)
    for tmd in ("tanh_2", "tanh_6"):
        y0 = [
            c for c in W.damping_conditions(tmd, "tanh_2", 2.5) if "|Y|=0 " in c.label
        ]
        check(
            f"[C] no |Y|=0 row reads delta_lambda2 ({tmd})",
            len(y0) == 2 and all("delta_lambda2" not in c.names for c in y0),
        )

    # D. a held lambda_inf below the floor
    for linf, bad in ((0.0005, True), (1e-3, False)):
        indD = fake_indata(lambda_inf=linf)
        mD = stub_model(indD, fit7)
        if bad:
            ok = raises(lambda: arm_wall(indD, mD), ValueError)
        else:
            try:
                arm_wall(indD, mD)
                ok = True
            except Exception as e:  # noqa: BLE001
                ok = False
                print("   unexpected", repr(e))
        check(f"[D] held lambda_inf = {linf:g} {'refused' if bad else 'accepted'}", ok)

    # E. the wall exactly at a ramp join
    indE = fake_indata()
    wE, pE = arm_wall(indE, stub_model(indE, fit7))
    cE = [c for c in wE._active if c.label.startswith("lambda4_nu")][0]
    dE = W.NP_WALL_C2_DELTA / cE.scale
    iE = pE.index("lambda4_nu")
    thE = np.zeros(len(pE))
    thE[iE] = -2.0 * dE  # bound - coeff = d
    gE, hE = tf_grad_hvp(wE, thE, np.eye(len(pE))[iE])
    check(
        "[E] wall gradient / curvature at a ramp join",
        np.isclose(gE[iE], -0.5 * dE, rtol=1e-12)
        and np.isclose(hE[iE], 0.5, rtol=1e-12),
        f"g {gE[iE]!r}, h {hE[iE]!r}",
    )

    # F. the card's theta -> physical map is not needed: a lambda the card
    # lacks, supplied by anchor_override, arms the wall and the constraints
    indF = fake_indata("tanh_2", "tanh_6", lambda6_nu=None)
    mF = stub_model(indF, fit7 + ["lambda6_nu"], anchor_override={"lambda6_nu": 0.1})
    for what, arm in (
        ("wall", lambda: arm_wall(indF, mF)),
        ("constraints", lambda: domain(indF, mF, "margin=0")),
    ):
        try:
            arm()
            check(f"[F] lambda6_nu from anchor_override only: {what} arms", True)
        except Exception as e:  # noqa: BLE001
            check(
                f"[F] lambda6_nu from anchor_override only: {what} arms", False, repr(e)
            )
    check(
        "[F] resolve_wall_inputs (other callers) still returns the card map",
        "specs" in W.resolve_wall_inputs(fake_indata()),
    )
    # the ramp widths use the model's lambda_inf (card 1, model 2)
    cubic = "3*lambda_inf^2*lambda4 + L2^3 >= 0 at |Y|=2.5 (TMD large-b)"
    want = 1e-3 / (2 * 12.6**4 / (3 * 2.0**2))
    for how, kw in (
        ("anchor_override", dict(anchor_override={"lambda_inf": 2.0})),
        ("xparam_default", dict(xparam_default="lambda_inf=2")),
    ):
        indG = fake_indata()
        try:
            wG, _ = arm_wall(indG, stub_model(indG, fit7, **kw))
            cG = [c for c in wG._active if c.label == cubic][0]
            got = W.NP_WALL_C2_DELTA / cG.scale
            ok = np.isclose(got, want, rtol=1e-12)
        except Exception as e:  # noqa: BLE001
            got, ok = repr(e), False
        check(
            f"[F] lambda_inf = 2 by {how}: cubic ramp width from the model",
            ok,
            f"{got}",
        )

    print(f"\n{len(FAIL)} failure(s)" + (f": {FAIL}" if FAIL else ""))
    return 1 if FAIL else 0


def test_damping_wall_regressions():
    FAIL.clear()
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
