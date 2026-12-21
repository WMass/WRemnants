"""Synthetic checks of nonprompt rates shared between OS and SS probe grids."""

import unittest
from types import SimpleNamespace

import hist
import numpy as np
import tensorflow as tf

from rabbit.param_models.helpers import load_model

MODEL = "wremnants.postprocessing.insitu_axes.InsituProbeModel"


def probe_grid(eta_bins, pt_edges, recoil_bins):
    return [
        hist.axis.Regular(eta_bins, -2.4, 2.4, name="eta"),
        hist.axis.Variable(pt_edges, name="pt"),
        hist.axis.Regular(recoil_bins, 0, 1, name="recoUT_quantile"),
    ]


class TestInsituProbeModel(unittest.TestCase):
    def setUp(self):
        self.ss = probe_grid(8, [26, 30, 35, 42, 50, 65], 5)
        self.os = probe_grid(16, [26, 28, 30, 32, 35, 38, 42, 45, 50, 58, 65], 10)
        self.inputs = SimpleNamespace(
            dtype=tf.float64,
            procs=np.array([b"Z", b"Fake"]),
            nproc=2,
            channel_info={
                "ss": dict(axes=self.ss, masked=False),
                "os": dict(axes=self.os, masked=False),
                "nominal": dict(axes=self.ss[:1], masked=False),
                "masked": dict(axes=self.ss[:1], masked=True),
            },
        )

    def model(self, orders, *grouping, channels="ss,os"):
        return load_model(
            MODEL,
            self.inputs,
            channels,
            "Fake@hlt",
            "pt,recoUT_quantile",
            "eta",
            orders,
            *grouping,
        )

    def test_tensor_product_basis_and_order_cap(self):
        capped = self.model("2,2:3", "none")
        self.assertEqual(
            capped.poly_terms,
            [(0, 1), (1, 0), (0, 2), (1, 1), (2, 0), (1, 2), (2, 1)],
        )
        basis = np.array([b.numpy().ravel() for b in capped.p_k])
        np.testing.assert_allclose(basis.mean(axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            basis @ basis.T / basis.shape[1], np.eye(7), atol=1e-12
        )
        full = self.model("2,2", "none")
        self.assertEqual(full.poly_terms[-1], (2, 2))
        params = np.linspace(-0.3, 0.4, capped.npou)
        np.testing.assert_allclose(
            capped.compute(tf.constant(params)),
            full.compute(tf.constant(np.append(params, 0.0))),
            rtol=1e-12,
        )

    def test_coarse_rates_and_grouped_shape_on_each_grid(self):
        model = self.model("1,1:1", "eta:abs:0:1.2:2.4")
        self.assertEqual(model.npou, 12)
        self.assertEqual(
            list(model.params.astype(str)[8:]),
            [
                "poly0x1_Fake_hlt_abseta0",
                "poly0x1_Fake_hlt_abseta1",
                "poly1x0_Fake_hlt_abseta0",
                "poly1x0_Fake_hlt_abseta1",
            ],
        )
        np.testing.assert_allclose(model.compute(model.xparamdefault), 1.0)
        param = np.array(
            [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.05, -0.15, 0.4, -0.3, -0.6, -0.2]
        )
        values = model.compute(tf.constant(param)).numpy()
        np.testing.assert_allclose(values[:, 0], 1)
        offset = 0
        for grid in (self.ss, self.os):
            eta, pt, ut = grid
            parent = self.ss[0].index(eta.centers)
            region = (np.abs(eta.centers) >= 1.2).astype(int)
            # Both grids evaluate the polynomial standardized on the SS centers.
            pt1 = (pt.centers - self.ss[1].centers.mean()) / self.ss[1].centers.std()
            ut1 = (ut.centers - self.ss[2].centers.mean()) / self.ss[2].centers.std()
            expected = np.exp(
                param[parent, None, None]
                + param[8 + region, None, None] * ut1[None, None, :]
                + param[10 + region, None, None] * pt1[None, :, None]
            )
            np.testing.assert_allclose(
                values[offset : offset + expected.size, 1], expected.ravel(), rtol=1e-12
            )
            offset += expected.size
        self.assertEqual(values.shape[0] - offset, 8)
        np.testing.assert_allclose(values[offset:], 1)
        with_mask = model.compute(tf.constant(param), full=True).numpy()
        self.assertEqual(len(with_mask), len(values) + 8)
        np.testing.assert_allclose(with_mask[-8:], 1)

    def test_signed_and_global_groupings(self):
        model = self.model("1,1:1", "eta:bins:-2.4:0:2.4", "none")
        self.assertEqual(
            list(model.params.astype(str)[8:]),
            [
                "poly0x1_Fake_hlt_etabin0",
                "poly0x1_Fake_hlt_etabin1",
                "poly1x0_Fake_hlt_global",
            ],
        )
        param = tf.Variable(model.xparamdefault)
        with tf.GradientTape() as tape:
            rate = tf.reduce_sum(model.compute(param))
        grad = tape.gradient(rate, param)
        self.assertTrue(np.isfinite(grad.numpy()).all())
        np.testing.assert_allclose(grad[:8], 5 * 5 + 2 * 10 * 10)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "more than once"):
            self.model("1,2", "none", channels="ss,ss")
        with self.assertRaisesRegex(ValueError, "not found in tensor"):
            self.model("1,2", "none", channels="ss,missing")
        with self.assertRaisesRegex(ValueError, "degenerate"):
            self.model("1,5", "none")
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            self.model("1,2", "eta:abs:0:1.2:1.2")


if __name__ == "__main__":
    unittest.main()
