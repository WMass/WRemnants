import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import hist
import numpy as np

from wremnants.postprocessing.datagroups.datagroup import Datagroup
from wremnants.postprocessing.datagroups.datagroups import Datagroups


class TestHistSubstitution(unittest.TestCase):
    def test_split_group_without_correction_stays_nominal(self):
        dg = Datagroups.__new__(Datagroups)
        dg.writer = Mock()
        dg.channel = "ch0"
        dg.fit_axes = ["x"]
        dg.nominalName, dg.dataName, dg.fakeName = "nominal", "Data", "Fake"
        dg.procGroups = {}
        dg.flowToExplicitBinsAxes = []
        dg.sum_gen_axes = []
        dg.globalAction = dg.rebinOp = dg.excludeSyst = dg.absorbSyst = None
        dg.lumiScale = 1
        dg.mcStatFolds = 0
        dg.mcStatFoldNominals = {}
        dg.force_asymmetric = False

        nominal = hist.Hist(
            hist.axis.Integer(0, 1, name="x"), storage=hist.storage.Weight()
        )
        nominal.values()[...] = 10
        corr = hist.Hist(
            *nominal.axes,
            hist.axis.StrCategory(["down", "up"], name="vars"),
            storage=hist.storage.Weight(),
        )
        corr.values()[...] = [[9, 11]]
        dg.results = {
            name: {
                "dataset": {"xsec": None},
                "weight_sum": 1,
                "output": {"nominal": nominal},
            }
            for name in ("Zmumu", "Zmumu2to10")
        }
        dg.results["Zmumu"]["output"]["nominal_corr"] = corr
        dg.groups = {
            "Zmumu": Datagroup("Zmumu", {"Zmumu": dg.results["Zmumu"]}),
            "ZmumuLowMass": Datagroup(
                "ZmumuLowMass", {"Zmumu2to10": dg.results["Zmumu2to10"]}
            ),
            "Fake": Datagroup("Fake", dg.results, scale=lambda m: -1),
        }

        dg.addSystematic(
            "corr",
            processes=["Zmumu", "ZmumuLowMass"],
            passToFakes=True,
            systAxes=["vars"],
            outNames=["npDown", "npUp"],
        )
        self.assertEqual(
            [call.args[2] for call in dg.writer.add_systematic.call_args_list],
            ["Zmumu", "Fake"],
        )
        np.testing.assert_array_equal(
            dg.groups["Fake"].hists["syst"].values(), [[-19, -21]]
        )
        with self.assertRaisesRegex(ValueError, "Did not find systematic"):
            dg.addSystematic("absent", processes=["ZmumuLowMass"], passToFakes=True)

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
