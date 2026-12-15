#!/usr/bin/env python3
"""Softplus runcard, plot and existing hard-constraint checks without a cache."""

import numpy as np
import pytest
import tensorflow as tf
from test_np_damping_wall_c2 import FakeFitter, fake_indata, model_parms, stub_model

from wremnants.postprocessing.scetlib_ad import np_damping_wall as wall
from wremnants.postprocessing.scetlib_ad import params as adp
from wremnants.postprocessing.scetlib_ad.np_function_plots import Tune, f_eff_curve


def runcard(s=None, model="tanh_2_softplus"):
    cfg = {"Nonperturbative": {"np_model": model, "np_model_nu": "tanh_2"}}
    if s is not None:
        cfg["Nonperturbative"]["softplus_s"] = str(s)
    return cfg


def main():
    s = 0.08
    for invalid in (0.0, -0.1, np.nan, np.inf):
        np.testing.assert_raises(ValueError, adp.softplus_settings, runcard(invalid))
    assert adp.compare_corr_config(runcard(), runcard(0.02))[0] == []
    assert adp.compare_corr_config(runcard(0.02), runcard(s))[0] == [
        ("Nonperturbative.softplus_s", 0.02, s)
    ]
    assert adp.compare_corr_config(runcard(s), runcard(s, "tanh_2"))[0]
    assert (
        adp.compare_corr_config(runcard(s, "tanh_2"), runcard(None, "tanh_2"))[0] == []
    )

    y_sq = np.array([0.0, 1.44, 6.25])
    bt = np.array([0.4, 1.0, 2.0])
    slot, slope, quartic = 0.35, -0.055, 0.1
    q = -np.expm1(-0.4 / s)
    l2 = s * np.logaddexp(
        0, 0.4 / s + np.log(q) + (slot - 0.4 + slope * y_sq) / (s * q)
    )
    reference = np.exp(
        -2.0 * bt * np.tanh((l2 + quartic * bt**2) * bt + (l2 * bt) ** 3 / 3)
    )
    tune = Tune(
        "tanh_2_softplus",
        "tanh_2",
        {
            "lambda2": slot,
            "delta_lambda2": slope,
            "lambda4": quartic,
            "lambda_inf": 1.0,
        },
        s,
    )
    np.testing.assert_allclose(
        f_eff_curve(bt, np.sqrt(y_sq), tune.eff), reference, rtol=2e-14
    )
    np.testing.assert_allclose(wall.l2_rapidity(0.4, 0.0, y_sq, s), 0.4, rtol=2e-14)
    coord = tf.constant([0.4, 0.0], tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(coord)
        result = wall.l2_rapidity(coord[0], coord[1], y_sq, s, tf)
    np.testing.assert_allclose(
        tape.jacobian(result, coord), np.c_[np.ones(3), y_sq], rtol=2e-14
    )

    vals = dict(lambda_inf=1.0, lambda2=0.4, lambda4=0.0, delta_lambda2=0.0)
    cs = dict(lambda_inf_nu=2.0, lambda2_nu=0.15, lambda4_nu=0.0)
    cases = (
        ((0.01, -0.01), True),
        ((0.0, -0.01), True),
        ((0.01, -0.03), False),
        ((-0.01, -0.01), False),
        ((-0.01, 0.0), True),
        ((-0.01, 0.01), True),
        ((0.0, 0.0), True),
        ((-1.0, -1e-30), False),
        ((-1.0, +1e-30), True),
    )
    for horizon in (1.0, 2.5, np.inf):
        rows = wall.damping_conditions(
            "tanh_2_softplus", "tanh_2", horizon, softplus_s=s
        )
        for (d, l4), expected in cases:
            point = dict(vals, **cs)
            point.update(delta_lambda2=d, lambda4=l4)
            assert (
                all(c.value(point, wall.numpy_relu2) >= c.bound for c in rows)
                == expected
            )

    zero = tf.constant([0.0, 0.0], tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(zero)
        corner = wall._softplus_union(zero[0], zero[1], tf)
    np.testing.assert_array_equal(tape.gradient(corner, zero), [1.0, 1.0])

    ind = fake_indata("tanh_2_softplus", softplus_s=s)
    ind.channel_info = {}  # all-Y needs no reconstructed or generator end point
    fit = stub_model(
        ind,
        ["alphaS", "lambda2", "lambda4", "delta_lambda2", "lambda2_nu", "lambda4_nu"],
    )
    con = wall.NPDomainConstraints(ind, "margin=0")
    fitter = FakeFitter(fit, model_parms(fit), constraints=[con], frozen=["lambda4_nu"])
    fitter.arm_regularizers()
    assert any("TMD all-Y" in label for label in con.labels)
    assert not any("at |Y|=" in label for label in con.labels)
    p = tf.zeros(len(fitter.parms), dtype=tf.float64)
    with tf.GradientTape() as tape:
        tape.watch(p)
        values = con.values(p)
    assert np.all(np.isfinite(values)) and np.all(np.isfinite(tape.jacobian(values, p)))
    print("tanh_2_softplus runcard, curves, derivatives and native constraints passed")


def test_softplus_model():
    main()


def test_refuse_softplus_wall_and_explicit_ymax():
    ind = fake_indata("tanh_2_softplus")
    mapping = wall.NPDampingMapping.parse_args(ind, "margin=0")
    with pytest.raises(ValueError, match="use NPDomainConstraints"):
        wall.NPDampingWall(mapping, ind.dtype)
    with pytest.raises(ValueError, match="ymax= is incompatible"):
        wall.NPDomainConstraints(ind, "margin=0", "ymax=2.5")
    with pytest.raises(ValueError, match="ymax= is incompatible"):
        wall.resolve_wall_inputs(ind, ymax=2.5)
    assert wall.resolve_wall_inputs(fake_indata(), ymax=1.75)["ymax"] == 1.75


@pytest.mark.parametrize("width", [None, np.nan, np.inf, 0.0, -0.1])
def test_softplus_plot_requires_resolved_width(width):
    with pytest.raises(ValueError, match="softplus_s must be finite and positive"):
        Tune("tanh_2_softplus", "tanh_2", softplus_s=width)


def test_scetlib_softplus_formula_parity():
    qt = pytest.importorskip("scetlib_qT")
    if not hasattr(qt.NPModelEffectiveModel, "tanh_2_softplus"):
        pytest.skip("SCETlib build predates the tanh_2_softplus model")

    assert adp.SOFTPLUS_ANCHOR == qt.NP_SOFTPLUS_ANCHOR
    assert adp.DEFAULT_SOFTPLUS_S == qt.DEFAULT_NP_SOFTPLUS_S
    squared_y = np.array([0.0, 0.9, 6.25, 16.0])
    for s in (adp.DEFAULT_SOFTPLUS_S, 0.08):
        for slot, slope in ((adp.SOFTPLUS_ANCHOR, 0.0), (0.25, -0.09), (0.05, 0.12)):
            quadratic = slot + slope * squared_y
            observed = wall.l2_rapidity(slot, slope, squared_y, s)
            expected = [qt.np_softplus_l2(x, s) for x in quadratic]
            np.testing.assert_allclose(observed, expected, rtol=2e-14, atol=1e-18)
            tf_observed = wall.l2_rapidity(
                tf.constant(slot, tf.float64), slope, squared_y, s, tf
            )
            np.testing.assert_allclose(tf_observed, expected, rtol=2e-14, atol=1e-18)


if __name__ == "__main__":
    main()
