import unittest
from types import SimpleNamespace

from wremnants.postprocessing.datagroups.datagroups import Datagroups


class TestHistSubstitution(unittest.TestCase):
    def test_registered_missing_weight_is_required(self):
        member = SimpleNamespace(name="Zmumu2to10_2016PostVFP")
        group = SimpleNamespace(members=[member], hists={})
        datagroups = Datagroups.__new__(Datagroups)
        datagroups.results = {member.name: {"output": {}}}
        datagroups.groups = {"Z": group}
        datagroups.histSubstitutions = {}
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


if __name__ == "__main__":
    unittest.main()
