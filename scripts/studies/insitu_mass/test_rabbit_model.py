"""Independent integrated shape and TensorFlow gradient tests for Rabbit."""

import unittest
from types import SimpleNamespace

import hist
import numpy as np
import tensorflow as tf
from integrated_model import IntegratedMassModel
from massfit import Shape


class IntegratedTest(unittest.TestCase):
    def test_full_window_rates(self):
        # Exercise the wide bin, two distinct channel grids and a mass axis
        # that precedes another axis in Rabbit's flattened representation.
        grids = [
            np.array(
                [
                    60.0,
                    62.5,
                    65.0,
                    67.5,
                    70.0,
                    105.0,
                    107.5,
                    110.0,
                    112.5,
                    115.0,
                    117.5,
                    120.0,
                ]
            ),
            np.array([60.0, 88.0, 89.0, 90.0, 90.5, 91.0, 91.5, 92.0, 94.5, 120.0]),
        ]
        pt = hist.axis.Regular(2, 26, 65, name="pt")
        info = {
            name: dict(axes=[hist.axis.Variable(edges, name="mll"), pt], masked=False)
            for name, edges in zip(["ID", "HLT"], grids)
        }
        data = SimpleNamespace(
            dtype=tf.float64, channel_info=info, procs=["Fake", "Zmumu"], nproc=2
        )
        for order in (1, 2, 3):
            model = IntegratedMassModel(data, "HLT,ID", order=order)
            coeffs = [[0.0, 0.0, 0.0], [-1.3, -0.5, 0.9]]
            rates = [0.3, 1.8]
            params = np.concatenate(
                [[np.log(r), *c[:order]] for r, c in reversed(list(zip(rates, coeffs)))]
            )
            factors = model.compute(tf.constant(params, dtype=tf.float64)).numpy()
            np.testing.assert_equal(factors[:, 1], 1.0)
            offset = 0
            for r, c, edges in zip(rates, coeffs, grids):
                size = len(edges) - 1
                x = factors[offset : offset + 2 * size, 0].reshape(size, 2)
                pred = x * np.diff(edges)[:, None] / 60.0
                np.testing.assert_allclose(pred.sum(axis=0), r, rtol=1.0e-12)
                np.testing.assert_allclose(
                    pred[:, 0],
                    r * Shape(edges, order).evaluate(c[:order])[0],
                    rtol=1.0e-12,
                )
                np.testing.assert_allclose(pred[:, 0], pred[:, 1])
                offset += 2 * size

    def test_density_and_derivatives(self):
        edges = np.array(
            [60.0, 62.0, 75.0, 80.0, 90.0, 91.0, 95.0, 100.0, 107.0, 120.0]
        )
        mass = hist.axis.Variable(edges, name="mll")
        pt = hist.axis.Regular(3, 26, 65, name="pt")
        info = {
            "OS": dict(axes=[pt, mass], masked=False),
            "other": dict(axes=[pt], masked=False),
            "masked": dict(axes=[mass], masked=True),
        }
        data = SimpleNamespace(
            dtype=tf.float64, channel_info=info, procs=["Zmumu", "Fake"], nproc=2
        )
        for a in ([0.0], [-0.7], [2.0], [-0.7, -0.24], [0.3, -0.1, -0.4]):
            model = IntegratedMassModel(data, "OS", order=len(a))
            param = tf.Variable([0.0, *a], dtype=tf.float64)
            weight = np.diff(edges) / 60
            with tf.GradientTape() as outer:
                with tf.GradientTape() as inner:
                    scale = model.compute(param)
                    prob = scale[: mass.size, 1] * weight
                    value = tf.reduce_sum(prob * np.arange(mass.size))
                grad = inner.gradient(value, param)
            hessian = outer.jacobian(grad, param)
            p, dp = Shape(edges, len(a)).evaluate(a)
            np.testing.assert_allclose(prob, p, rtol=1e-12)
            np.testing.assert_allclose(
                grad, np.vstack([p, dp]) @ np.arange(mass.size), atol=1e-11
            )
            self.assertTrue(np.isfinite(hessian.numpy()).all())
            np.testing.assert_allclose(hessian, tf.transpose(hessian), atol=1e-12)
            np.testing.assert_allclose(scale[:, 0], 1)
            np.testing.assert_allclose(scale[-3:], 1)
            np.testing.assert_allclose(
                scale[:-3, 1] * np.tile(weight, 3), np.tile(p, 3)
            )
            self.assertEqual(
                model.compute(param, full=True).shape[0], scale.shape[0] + mass.size
            )


if __name__ == "__main__":
    unittest.main()
