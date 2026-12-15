import unittest
from types import SimpleNamespace

import hist
import numpy as np

from wremnants.postprocessing.datagroups.datagroup import Datagroup
from wremnants.postprocessing.datagroups.datagroups import Datagroups


class TestHistSubstitution(unittest.TestCase):
    def test_registered_missing_weight_is_required(self):
        member = SimpleNamespace(name="Zmumu2to10_2016PostVFP")
        group = Datagroup("Z", members=[member])
        datagroups = Datagroups.__new__(Datagroups)
        datagroups.results = {member.name: {"output": {}}}
        datagroups.groups = {"Z": group}
        datagroups.histSubstitutions = {}
        datagroups.mcStatFolds = 0
        datagroups.fakeName = "Fake"
        corr = "scetlib_Corr"
        weight = "pdfCT18ZalphaS002"

        with self.assertRaises(ValueError):
            datagroups.readHistOrSubstitute("nominal", member, corr)

        datagroups.addHistSubstitution(
            [member.name], corr, weight, "alphasVar", "vars", ["central", "down", "up"]
        )
        with self.assertRaisesRegex(RuntimeError, weight):
            datagroups.loadHistsForDatagroups("nominal", corr, procsToRead=["Z"])

    def test_substitution_preserves_mc_stat_folds(self):
        member = SimpleNamespace(name="Zmumu0p2to2_2016PostVFP")
        h_weight = hist.Hist(
            hist.axis.Integer(0, 2, name="x", underflow=False, overflow=False),
            hist.axis.Integer(0, 2, name="mcStatFold", underflow=False, overflow=False),
            hist.axis.StrCategory(["nom", "dn", "up"], name="alphasVar"),
            storage=hist.storage.Weight(),
        )
        h_weight.values()[...] = np.arange(1, 13, dtype=float).reshape(2, 2, 3)
        h_weight.variances()[...] = h_weight.values()

        datagroups = Datagroups.__new__(Datagroups)
        datagroups.results = {
            member.name: {"output": {"nominal_pdfCT18ZalphaS002": h_weight}}
        }
        datagroups.flowToExplicitBinsAxes = []
        datagroups.histSubstitutions = {}
        datagroups.addHistSubstitution(
            [member.name],
            "scetlib_Corr",
            "pdfCT18ZalphaS002",
            "alphasVar",
            "vars",
            ["central", "down", "up"],
        )

        h_folded = datagroups.readHistOrSubstitute(
            "nominal", member, "scetlib_Corr", keepMCStatFolds=True
        )
        self.assertEqual(h_folded.axes.name, ("x", "mcStatFold", "vars"))
        self.assertEqual(list(h_folded.axes["vars"]), ["central", "down", "up"])
        np.testing.assert_allclose(h_folded.values(), h_weight.values())

        h_summed = datagroups.readHistOrSubstitute(
            "nominal", member, "scetlib_Corr", keepMCStatFolds=False
        )
        self.assertEqual(h_summed.axes.name, ("x", "vars"))
        np.testing.assert_allclose(h_summed.values(), h_weight.values().sum(axis=1))


if __name__ == "__main__":
    unittest.main()
