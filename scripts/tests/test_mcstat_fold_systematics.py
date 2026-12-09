#!/usr/bin/env python3
"""Small writer integration checks; run with the WRemnants Python environment.

python scripts/tests/test_mcstat_fold_systematics.py
"""

import unittest

import hist
import numpy as np

from rabbit.tensorwriter import TensorWriter
from wremnants.postprocessing.datagroups.datagroup import Datagroup
from wremnants.postprocessing.datagroups.datagroups import Datagroups


class MCStatFoldSystematicsTest(unittest.TestCase):
    def make_inputs(self, sparse):
        groups = Datagroups.__new__(Datagroups)
        groups.writer = TensorWriter(sparse=sparse)
        groups.mcStatFoldSummary = {}
        nominal = hist.Hist(
            hist.axis.Integer(0, 2, name="x", underflow=False, overflow=False),
            hist.axis.Integer(0, 2, name="mcStatFold", underflow=False, overflow=False),
            storage=hist.storage.Weight(),
        )
        nominal.values()[...] = [[40.0, 60.0], [70.0, 50.0]]
        nominal.variances()[...] = nominal.values()
        up, down = nominal.copy(), nominal.copy()
        up *= np.array([[1.10, 1.20], [1.05, 1.15]])
        down *= np.array([[0.95, 0.90], [0.85, 0.92]])
        groups.writer.add_channel([nominal.axes["x"]], name="ch0")
        groups.writer.add_process(nominal, "signal", fold_axis="mcStatFold")
        return groups, [up.project("x"), down.project("x")], [up, down]

    def test_writer_modes(self):
        for sparse in (False, True):
            for mode in (None, "average", "conservative"):
                for pair in (False, True):
                    with self.subTest(sparse=sparse, mode=mode, pair=pair):
                        groups, full, folded = self.make_inputs(sparse)
                        if not pair:
                            full, folded = full[0], folded[0]
                        split = groups.checkMCStatFoldSystematic(
                            "signal", "shape", full, folded, mode
                        )
                        expected_split = not (sparse and pair and mode is None)
                        self.assertEqual(split, expected_split)
                        groups.writer.add_systematic(
                            folded if split else full,
                            "shape",
                            "signal",
                            "ch0",
                            symmetrize=mode,
                            fold_axis="mcStatFold" if split else None,
                        )
                        stored = groups.writer.dict_logkavg_folds["ch0"].get(
                            "signal", {}
                        )
                        self.assertEqual("shape" in stored, expected_split)
                        if pair and mode is None:
                            # Sharing must preserve the asymmetric full response.
                            self.assertFalse(groups.writer.symmetric_tensor)
                        if not split:
                            self.assertIn(
                                "shape", groups.mcStatFoldSummary["sparse asymmetric"]
                            )

    def test_nominal_members_skip_variation_preop(self):
        groups = Datagroups.__new__(Datagroups)
        nominal = hist.Hist(
            hist.axis.Integer(0, 2, name="x"),
            hist.axis.Integer(0, 2, name="mcStatFold", underflow=False, overflow=False),
            storage=hist.storage.Weight(),
        )
        nominal.values()[...] = [[1, 2], [3, 4]]
        nominal.variances()[...] = nominal.values()
        groups.results = {
            name: {
                "dataset": {"xsec": None},
                "weight_sum": 1,
                "output": {"nominal": nominal},
            }
            for name in ("varied", "forced", "missing")
        }
        for name in ("varied", "forced"):
            groups.results[name]["output"]["nominal_shape"] = nominal * 2
        group = Datagroup("signal", members=groups.results)
        groups.groups = {"signal": group}
        groups.nominalName, groups.dataName, groups.fakeName = "nominal", "Data", "Fake"
        groups.flowToExplicitBinsAxes = []
        groups.sum_gen_axes = []
        groups.globalAction = groups.rebinOp = None
        groups.lumiScale = 1
        groups.mcStatFolds = -1

        groups.loadHistsForDatagroups(
            "nominal",
            "shape",
            forceToNominal=["forced"],
            preOpMap={name: lambda h: h * 3 for name in groups.results},
        )
        # Only the varied member gets the factor 3. Each nominal member enters once.
        expected = nominal * 6 + nominal + nominal
        for actual, reference in (
            (group.hists["shape"], expected.project("x")),
            (group.hists_folds["shape"], expected),
        ):
            np.testing.assert_array_equal(actual.values(), reference.values())
            np.testing.assert_array_equal(actual.variances(), reference.variances())

    def test_unsupported_symmetrization_is_shared(self):
        groups, full, folded = self.make_inputs(True)
        self.assertFalse(
            groups.checkMCStatFoldSystematic(
                "signal", "shape", full, folded, "unsupported"
            )
        )

    def test_advertised_symmetric_modes_remain_eligible(self):
        groups, full, folded = self.make_inputs(True)
        # Newer rabbit writers advertise these as two symmetric responses.
        groups.writer.fold_symmetrize_modes = ["linear", "quadratic", None]
        for mode in ("linear", "quadratic"):
            with self.subTest(mode=mode):
                self.assertTrue(
                    groups.checkMCStatFoldSystematic(
                        "signal", "shape", full, folded, mode
                    )
                )
        self.assertFalse(
            groups.checkMCStatFoldSystematic("signal", "shape", full, folded, None)
        )

    def test_nonlinear_variation_is_shared(self):
        groups, full, folded = self.make_inputs(False)
        full[0] *= 1.1
        self.assertFalse(
            groups.checkMCStatFoldSystematic("signal", "shape", full, folded, "average")
        )
        self.assertIn("shape", groups.mcStatFoldSummary["non-linear processing"])


if __name__ == "__main__":
    unittest.main()
