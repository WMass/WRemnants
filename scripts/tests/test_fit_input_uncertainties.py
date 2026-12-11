"""Small numerical checks for nonprompt templates and theory uncertainties."""

import unittest
from unittest.mock import Mock, patch

import hist
import numpy as np
import pandas as pd

from wremnants.postprocessing.histselections import FakeSelector1DExtendedABCD
from wremnants.postprocessing.rabbit_theory_helper import TheoryHelper
from wremnants.postprocessing.syst_tools import symmetrize_unc_matrix


def sideband_histogram():
    axis = hist.axis.Variable
    noflow = dict(underflow=False, overflow=False)
    return hist.Hist(
        axis([-1, 1], name="eta", **noflow),
        axis([26, 27, 29, 32], name="pt", **noflow),
        axis([-2, 2], name="charge", **noflow),
        axis([-1, 0, 1], name="utAngleSign", **noflow),
        axis([0, 20, 40], name="mt", underflow=False),
        axis([0, 0.15], name="relIso", underflow=False),
        storage=hist.storage.Weight(),
    )


def selector(h):
    return FakeSelector1DExtendedABCD(
        h,
        ABCDmode="extended1D",
        fakerate_axes=["eta", "pt", "charge", "utAngleSign"],
        smoothing_order_spectrum=0,
        rebin_smoothing_axis=None,
    )


class FitInputUncertainties(unittest.TestCase):
    def test_smoothing_alternates_are_yields(self):
        h = sideband_histogram()
        widths = h.axes["pt"].widths
        # The populated sidebands have constant density and relative uncertainty.
        values = h.values(flow=True)
        values[:, :, :, 1, :, :] = 10 * widths[None, :, None, None, None]
        h.variances(flow=True)[...] = (0.1 * values) ** 2
        fake = selector(h)
        fake.fakeTransferAxis = "utAngleSign"
        fake.fakeTransferTensor = hist.Hist(*h.axes[:3])
        fake.fakeTransferTensor.values()[...] = 0.5

        # The deliberately empty sideband triggers the transfer fallback.
        with np.errstate(divide="ignore"):
            nominal, alternate = fake.calculate_fullABCD_smoothed(
                h, syst_variations=True
            )
        # With an order-zero fit the alternative density is constant across pt.
        densities = alternate[0, :, 0, 1] / widths[:, None, None]
        np.testing.assert_allclose(densities[1:], np.repeat(densities[:1], 2, axis=0))
        np.testing.assert_allclose(nominal[..., 0], 0.5 * nominal[..., 1])
        np.testing.assert_allclose(
            alternate[..., 0, :, :], 0.5 * alternate[..., 1, :, :]
        )

    def test_nonclosure_variance(self):
        h = sideband_histogram()
        h.values(flow=True)[...] = 10.0
        h.variances(flow=True)[...] = 1.0
        fake = selector(h)
        y, var = fake.compute_fakeratefactor(h, smoothing=False)
        fake.hCorr = hist.Hist(*h.axes[:4], storage=hist.storage.Weight())
        fake.hCorr.values()[...] = 2.0
        fake.hCorr.variances()[...] = 0.25
        corrected, corrected_var = fake.compute_fakeratefactor(h, smoothing=False)
        np.testing.assert_allclose(corrected, 2 * y)
        np.testing.assert_allclose(corrected_var, 4 * var + 0.25 * y**2)

    def test_tnp_scale(self):
        groups = Mock(
            procGroups={
                "signal_samples": [],
                "signal_samples_inctau": [],
                "single_v_samples": [],
            }
        )
        groups.args_from_metadata.return_value = ["test"]
        theory = TheoryHelper("W", groups, args=None)
        theory.resumUnc = "tnp"
        theory.tnp_nuisances = theory.tnp_nuisance_names = ["s+1.", "s-1."]
        theory.corr_hist = hist.Hist(
            hist.axis.StrCategory(theory.tnp_nuisances, name="vars")
        )
        theory.propagate_to_fakes = theory.transitionUnc = False
        with patch.object(theory, "add_transition_fo_scale_uncertainties"):
            theory.add_resum_unc(scale=2.5)
        self.assertEqual(groups.addSystematic.call_args.kwargs["scale"], 2.5)

    def test_quadratic_pdf_matrix(self):
        matrix = np.array([[-1.0, 3.0, -2.0, 2.0]])
        labels = ["pdf1Avg", "pdf2Avg", "pdf1Diff", "pdf2Diff"]
        result = symmetrize_unc_matrix(matrix, labels, "quadratic")
        np.testing.assert_allclose(result, [[2, 2, np.sqrt(3), 0]])

    def test_invalid_pdf_labels(self):
        matrix = np.array([[-1.0, 3.0]])
        with self.assertRaises(ValueError):
            symmetrize_unc_matrix(matrix, ["pdf1Diff", "pdf2Diff"], "quadratic")
        np.testing.assert_array_equal(matrix, [[-1, 3]])

    def test_pdf_dataframe(self):
        index = pd.MultiIndex.from_tuples([(0.1, 2)], names=["x", "flavor"])
        columns = pd.Index([1, 2, 3, 4], name="member")
        matrix = pd.DataFrame([[-1.0, 3.0, -2.0, 2.0]], index=index, columns=columns)
        original = matrix.copy()
        cases = [
            ("average", ["pdf1", "pdf2"], [2.0, 2.0]),
            (
                "quadratic",
                ["pdf1Avg", "pdf2Avg", "pdf1Diff", "pdf2Diff"],
                [2.0, 2.0, np.sqrt(3), 0.0],
            ),
        ]
        for mode, labels, values in cases:
            with self.subTest(mode=mode):
                result = symmetrize_unc_matrix(matrix, labels, mode)
                expected = pd.DataFrame(
                    [values], index=index, columns=columns[: len(labels)]
                )
                pd.testing.assert_frame_equal(result, expected)
                pd.testing.assert_frame_equal(matrix, original)


if __name__ == "__main__":
    unittest.main()
