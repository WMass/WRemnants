"""Run with python scripts/tests/test_muon_weight_helpers.py in the analysis environment."""

import unittest

import ROOT

from wremnants.production import (  # noqa: F401
    generator_level_definitions,
    muon_calibration,
)


class TestMuonWeightHelpers(unittest.TestCase):
    def test_motherless_hard_process_leptons(self):
        # A motherless status-23 lepton still qualifies through its status.
        df = ROOT.RDataFrame(1).Define(
            "leptons",
            "wrem::prefsrLeptons({21,23,23}, {0,256,256}, {1,-13,14}, {-1,-1,-1})",
        )
        self.assertEqual(
            df.Filter("leptons(0)==2 && leptons(1)==1").Count().GetValue(), 1
        )

    def test_gen_match(self):
        df = ROOT.RDataFrame(1)
        for prompt in (True, False):
            selected = df.Define(
                "mask",
                "wrem::filterRecoMuonsByGenTruth({true,true,true,true}, {-1,2,0,1}, "
                "{13,-13}, {0,1}, {1,1}, " + str(prompt).lower() + ")",
            )
            self.assertEqual(
                list(selected.AsNumpy(["mask"])["mask"][0]),
                [False, False, not prompt, True],
            )

    def test_covariance_blocks(self):
        df = ROOT.RDataFrame(1).Define(
            "mask", "wrem::filterRecoMuonsByCovMat({true,true,true}, {0.1f}, {0,1,0})"
        )
        self.assertEqual(list(df.AsNumpy(["mask"])["mask"][0]), [False, True, False])

    def test_event_smearing(self):
        df = ROOT.RDataFrame(2).Define("run", "1u").Define("luminosityBlock", "1u")
        df = df.Define("event", "1ull + (rdfentry_ << 32)")
        for sel, mask, n in [("both", "1,1", 2), ("second", "0,1", 1)]:
            df = df.Define(sel, f"ROOT::RVec<int>{{{mask}}}")
            df = df.Define(f"{sel}_genQop", f"ROOT::RVec<double>({n}, 0.01)")
            df = df.Define(
                f"{sel}_covMat", f"ROOT::RVec<ROOT::RVec<float>>({n}, {{1e-8f}})"
            )
            for var in ("Pt", "Eta", "Phi", "Charge", "Theta"):
                df = df.Define(f"{sel}_gen{var}", f"ROOT::RVec<double>({n}, 1.)")
            df = muon_calibration.define_matched_genSmeared_muon_kinematics(df, sel)
        self.assertEqual(
            df.Filter("both_genSmearedQop[1] == second_genSmearedQop[0]")
            .Count()
            .GetValue(),
            2,
        )
        samples = df.Define("smeared", "second_genSmearedQop[0]").AsNumpy(["smeared"])
        self.assertNotEqual(*samples["smeared"])

    def test_mass_weight_boundaries(self):
        self.assertTrue(ROOT.gInterpreter.Declare('#include "muonCorr.hpp"'))
        df = ROOT.RDataFrame(1).Define(
            "weights",
            "Eigen::TensorFixedSize<double, Eigen::Sizes<21>> w; "
            "for (int i=0; i<21; ++i) w(i)=i+1; return w;",
        )
        for eta, eta_bin in [(-3.0, 0), (0.0, 1), (2.4, 1), (3.0, 1)]:
            selected = df.Define(
                "out",
                f"wrem::dummyScaleFromMassWeights<2,21>(1., weights, {eta}, 100./80351.81229)",
            )
            self.assertEqual(
                selected.Filter(
                    f"out(0,{eta_bin}) == 1. && std::abs(out(1,{eta_bin})-21.) < 1e-10 "
                    f"&& out(1,{1-eta_bin}) == 1."
                )
                .Count()
                .GetValue(),
                1,
            )
        self.assertEqual(
            df.Filter(
                "try { wrem::dummyScaleFromMassWeights<2,21>(1.,weights,0.,0.01); } "
                "catch (const std::out_of_range &) { return true; } return false;"
            )
            .Count()
            .GetValue(),
            1,
        )


if __name__ == "__main__":
    unittest.main()
