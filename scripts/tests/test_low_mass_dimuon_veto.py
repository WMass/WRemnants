"""Run with python scripts/tests/test_low_mass_dimuon_veto.py in the analysis environment."""

import math
import unittest

import hist
import numpy as np
import ROOT

from wremnants.production.low_mass_dimuon import LowMassDimuonTemplates
from wremnants.production.muon_selections import apply_low_mass_dimuon_veto


class TestLowMassDimuonVeto(unittest.TestCase):
    def test_event_selection(self):
        mass = 0.1056583745
        candidate = dict(
            pt=4.0, eta=0.0, phi=0.0, mass=mass, charge=-1, looseId=1, dz=0.0
        )

        # With a 40 GeV tag, these pair masses straddle 12 GeV inside the cone.
        def at_mass(mll):
            cos_phi = (
                math.hypot(40.0, mass) * math.hypot(9.0, mass) + mass**2 - mll**2 / 2
            ) / (40.0 * 9.0)
            return dict(pt=9.0, phi=math.acos(cos_phi))

        # Tested-leg direction and dz, then overrides for each additional KF muon.
        cases = [
            ("tag only", False, 0.0, 0.0, 0.0, []),
            ("nearby loose OS", True, 0.0, 0.0, 0.0, [{}]),
            ("pT boundary", False, 0.0, 0.0, 0.0, [dict(pt=3.0)]),
            ("eta boundary", False, 1.8, 0.0, 0.0, [dict(eta=2.4)]),
            (
                "negative eta outside acceptance",
                False,
                -1.8,
                0.0,
                0.0,
                [dict(eta=-2.5)],
            ),
            ("same sign", False, 0.0, 0.0, 0.0, [dict(charge=1)]),
            ("neutral", False, 0.0, 0.0, 0.0, [dict(charge=0)]),
            ("invalid charge", False, 0.0, 0.0, 0.0, [dict(charge=-99)]),
            ("fails loose ID", False, 0.0, 0.0, 0.0, [dict(looseId=0)]),
            ("cone boundary", False, 0.0, 0.0, 0.0, [dict(eta=1.0)]),
            ("dz boundary", False, 0.0, 0.0, 0.0, [dict(dz=0.2)]),
            ("signed dz", False, 0.0, 0.0, 0.15, [dict(dz=-0.1)]),
            ("inside dz", True, 0.0, 0.0, -0.35, [dict(dz=-0.151)]),
            ("wrapped phi", True, 0.0, 3.13, 0.0, [dict(phi=-3.13)]),
            ("below mass threshold", True, 0.0, 0.0, 0.0, [at_mass(11.999)]),
            ("above mass threshold", False, 0.0, 0.0, 0.0, [at_mass(12.001)]),
            ("KF mass branch", False, 0.0, 0.0, 0.0, [dict(mass=8.0)]),
            ("split mass and dz", False, 0.0, 0.0, 0.0, [dict(dz=1.0), dict(mass=8.0)]),
            ("lowest mass first", True, 0.0, 0.0, 0.0, [at_mass(3.10), at_mass(9.46)]),
            ("lowest mass last", True, 0.0, 0.0, 0.0, [at_mass(9.46), at_mass(3.10)]),
            ("later passing candidate", True, 0.0, 0.0, 0.0, [dict(dz=1.0), {}]),
        ]

        muons = []
        for _, _, eta, phi, dz, companions in cases:
            # The last muon is the tag; its KF charge disagrees with the analysis
            # charge, so failing to exclude its original index produces a veto.
            tag = candidate | dict(pt=40.0, eta=eta, phi=phi, dz=dz)
            muons.append([candidate | changes for changes in companions] + [tag])

        def array(values):
            return "{" + ",".join(map(str, values)) + "}"

        df = ROOT.RDataFrame(len(cases)).Define("goodMuons_pt0", "40.")
        df = df.Define("goodMuons_charge0", "1")
        for index, field in ((2, "eta"), (3, "phi")):
            values = array(case[index] for case in cases)
            df = df.Define(
                f"goodMuons_{field}0", f"std::vector<double>{values}[rdfentry_]"
            )
        for field in (*candidate, "goodMuons"):
            dtype = {"charge": "int", "looseId": "bool", "goodMuons": "int"}.get(
                field, "float"
            )
            if field == "goodMuons":
                rows = [[0] * (len(event) - 1) + [1] for event in muons]
                name = field
            else:
                rows = [[mu[field] for mu in event] for event in muons]
                name = f"Muon_{field}"
            values = array(array(row) for row in rows)
            df = df.Define(name, f"std::vector<ROOT::RVec<{dtype}>>{values}[rdfentry_]")

        negative_tag = df.Redefine("goodMuons_charge0", "-1").Redefine(
            "Muon_charge", "-Muon_charge"
        )
        for charge, events in ((1, df), (-1, negative_tag)):
            for invert in (False, True):
                with self.subTest(charge=charge, invert=invert):
                    selected = apply_low_mass_dimuon_veto(events, invert=invert)
                    entries = selected.Take["ULong64_t"]("rdfentry_").GetValue()
                    self.assertEqual(
                        {cases[i][0] for i in entries},
                        {name for name, fails, *_ in cases if fails == invert},
                    )

        selected = apply_low_mass_dimuon_veto(df, invert=True)
        masses = selected.AsNumpy(["rdfentry_", "lowMassDimuonMass"])
        for i, mll in zip(masses["rdfentry_"], masses["lowMassDimuonMass"]):
            if cases[i][0].startswith("lowest mass"):
                self.assertAlmostEqual(mll, 3.10, places=5)

        # Exercise the same narf booking path used by the W histmaker, including
        # separate RDF branches, mT migrations, tensor weights and sumw2.
        selected = selected.Define("mt", "10.").Define("isolation", "0.1")
        selected = selected.Define("weight", "2.").Define("shiftedMt", "60.")
        selected = selected.Define("shiftedPt", "36.")
        selected = selected.Define(
            "weights",
            "Eigen::TensorFixedSize<double, Eigen::Sizes<2>> w; w(0)=1.; w(1)=3.; return w;",
        )

        def axis(name, bins, lo, hi):
            return hist.axis.Regular(
                bins, lo, hi, name=name, underflow=False, overflow=False
            )

        eta, pt, q = (
            axis("eta", 1, -2.4, 2.4),
            axis("pt", 2, 25, 55),
            axis("charge", 2, -2, 2),
        )
        mt, iso = axis("mt", 2, 0, 100), axis("relIso", 2, 0, 1)
        axes = [eta, pt, q, mt, iso]
        cols = [
            "goodMuons_eta0",
            "goodMuons_pt0",
            "goodMuons_charge0",
            "mt",
            "isolation",
        ]
        results = []
        templates = LowMassDimuonTemplates(selected, results, pt, [mt, iso])
        nominal = templates.HistoBoost("nominal", axes, [*cols, "weight"])
        varied = templates.Filter("rdfentry_ % 2 == 0").HistoBoost(
            "nominal_shift",
            axes,
            [cols[0], "shiftedPt", cols[2], "shiftedMt", "isolation", "weights"],
            tensor_axes=[axis("variation", 2, 0, 2)],
            storage=hist.storage.Double(),
        )
        mass, shift = (res.GetValue() for res in results)
        self.assertEqual(
            (mass.name, shift.name), ("lowMassDimuon", "lowMassDimuon_shift")
        )
        self.assertEqual(mass.axes.name, ("mllCompanion", "pt", "mt", "relIso"))
        np.testing.assert_allclose(
            mass.axes["mllCompanion"].edges, np.linspace(0.0, 12.0, 61)
        )
        np.testing.assert_allclose(
            mass.project("mt", "relIso").values(),
            nominal.GetValue().project("mt", "relIso").values(),
        )
        np.testing.assert_allclose(
            mass.project("mt", "relIso").variances(),
            nominal.GetValue().project("mt", "relIso").variances(),
        )
        np.testing.assert_allclose(
            shift.project("mt", "relIso", "variation").values(),
            varied.GetValue().project("mt", "relIso", "variation").values(),
        )
        # The 3.10 GeV pair migrates into [2.8, 3.0) for a 36 GeV tag.
        self.assertGreater(shift.project("mllCompanion")[hist.loc(2.9)], 0.0)


if __name__ == "__main__":
    unittest.main()
