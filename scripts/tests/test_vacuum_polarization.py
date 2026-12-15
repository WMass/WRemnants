"""Regression checks for SCETLib photon-rate interpolation in the two histmakers."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wremnants.vacuum_polarization import (
    REFERENCE_MASS_GEV,
    applies_to_dataset,
    load_vacuum_polarization,
)


class TestVacuumPolarization(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "table.csv"
        self.q = np.array([2.0, REFERENCE_MASS_GEV - 1, REFERENCE_MASS_GEV + 1])
        self.weight = np.array([0.81, 0.99, 1.01])

    def write_table(self, q, amplitude, rate):
        np.savetxt(
            self.path,
            np.column_stack((q, amplitude, rate)),
            header="Q_GeV,amplitude_ratio,pure_photon_weight",
            comments="",
            delimiter=",",
        )

    def test_dataset_selection(self):
        self.assertTrue(applies_to_dataset("Zmumu10to50_2016PostVFP"))
        for name in (
            "Zmumu0p2to2_unregistered",
            "Zmumu2to10_unregistered",
            "Zmumu_2016PostVFP",
            "Zee10to50_2017H",
            "Wplusmunu_2016PostVFP",
            "SingleMuon_2016PostVFP",
        ):
            with self.subTest(dataset=name):
                self.assertFalse(applies_to_dataset(name))

    @unittest.skipUnless(importlib.util.find_spec("ROOT"), "requires PyROOT")
    def test_low_mass_production_datasets(self):
        from wremnants.production.datasets.datasetDict_2016PostVFP import dataDict

        # All <10 GeV dimuon productions must be selected once available for production.
        for name in (
            "Zmumu0p2to2_2016PostVFP",
            "Zmumu2to10_2016PostVFP",
            "Zmumu2to10DefaultScales_2016PostVFP",
        ):
            with self.subTest(dataset=name):
                self.assertEqual(applies_to_dataset(name), name in dataDict)

    def test_rate_and_domain(self):
        self.write_table(self.q, np.sqrt(self.weight), self.weight)
        lookup = load_vacuum_polarization(self.path)
        np.testing.assert_array_equal(lookup(self.q), self.weight)
        self.assertAlmostEqual(lookup(REFERENCE_MASS_GEV), 1.0)
        self.assertAlmostEqual(lookup(self.q[:2].mean()), self.weight[:2].mean())
        for mass in (1, 95, np.nan, np.inf):
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                lookup(mass)

    def test_input_validation(self):
        self.path.write_text("version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "LFS pointer"):
            load_vacuum_polarization(self.path)
        for q, amplitude, rate, message in (
            (self.q, self.weight, self.weight, "amplitude_ratio squared"),
            (self.q, np.sqrt(self.weight * 1.02), self.weight * 1.02, "unit rate"),
            (self.q / 2, np.sqrt(self.weight), self.weight, "reference mass"),
            (self.q[::-1], np.sqrt(self.weight), self.weight, "increasing Q"),
        ):
            self.write_table(q, amplitude, rate)
            with self.subTest(message=message), self.assertRaisesRegex(
                ValueError, message
            ):
                load_vacuum_polarization(self.path)

    @unittest.skipUnless(importlib.util.find_spec("ROOT"), "requires PyROOT")
    def test_rdataframe_matches_numpy(self):
        import ROOT

        self.write_table(self.q, np.sqrt(self.weight), self.weight)
        lookup = load_vacuum_polarization(self.path)
        q = np.linspace(self.q[0], self.q[-1], 200)
        df = ROOT.RDF.FromNumpy({"q": q}).Define("rate", lookup.rdf_helper(), ["q"])
        event = df.AsNumpy(["rate", "q"])
        np.testing.assert_allclose(event["rate"], lookup(event["q"]), rtol=2e-15)


if __name__ == "__main__":
    unittest.main()
