"""Check the combined in-situ production against separate OS and SS selections."""

import unittest
from types import SimpleNamespace

import hist
import numpy as np
import ROOT

from wremnants.production import insitu_mass, muon_selections


def mass_axis(edges=(), window=(60, 120), **flags):
    args = SimpleNamespace(insituEffMCFile="test.pkl.lz4", insituMassBins=edges)
    vars(args).update(flags)
    return insitu_mass.production_axis(args, window)


class TestMassAxis(unittest.TestCase):
    def test_default_and_custom(self):
        axis = mass_axis()
        self.assertEqual(axis.name, "mll")
        self.assertEqual(axis.size, 11)
        self.assertEqual(axis.extent, axis.size)
        np.testing.assert_equal(axis.edges[[0, 4, 5, -1]], [60, 70, 105, 120])
        edges = [65, 80, 90.5, 105]
        np.testing.assert_equal(mass_axis(edges, (65, 105)).edges, edges)

    def test_invalid_edges(self):
        for edges in (
            [60],
            [60, np.nan, 120],
            [60, np.inf, 120],
            [60, 80, 80, 120],
            [60, 80, 70, 120],
            [61, 120],
            [60, 121],
        ):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                mass_axis(edges)

    def test_incompatible_modes(self):
        with self.assertRaisesRegex(ValueError, "--insituEffMCFile"):
            mass_axis(insituEffMCFile=None)
        for flag in (
            "dileptonSameSign",
            "splitPromptNonprompt",
            "insituMassStudy",
            "makeInsituEffMC",
            "makeUTQuantileHists",
            "makeCSQuantileHists",
            "unfolding",
            "xnormOnly",
            "cvhEfficiencyHists",
            "nToysMC",
        ):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, flag):
                mass_axis(**{flag: True})

    def test_kinematic_support(self):
        eta = hist.axis.Regular(
            2, -2.4, 2.4, name="eta", underflow=False, overflow=False
        )
        pt = hist.axis.Variable(
            [26, 50, 65], name="pt", underflow=False, overflow=False
        )
        q = hist.axis.Regular(
            3, 0, 1, name="recoUT_quantile", underflow=False, overflow=False
        )
        charge = hist.axis.Regular(
            2, -2, 2, name="charge", underflow=False, overflow=False
        )
        u = hist.axis.Variable(
            [-30, -10, 5, 100], name="recoUT", underflow=False, overflow=False
        )
        m = mass_axis([60, 80, 105, 120])
        cdf = hist.Hist(u, eta, pt, charge)
        cdf.values()[...] = np.array([0.1, 0.5, 0.95])[:, None, None, None]
        grid = hist.Hist(eta, pt, q, charge, m)
        volume = insitu_mass.mass_volume(grid.axes, cdf)
        # For p >= 50 and u <= -10, m >= sqrt(4*50*60) > 105.
        np.testing.assert_equal(volume.values()[:, 1, 0, :, :2], 0)
        self.assertTrue(np.all(volume.values()[:, 1, 0, :, 2] > 0))
        np.testing.assert_allclose(
            volume.values()[0, 1, 2, 0], 2.4 * 15 / 3 / 2 * np.diff(m.edges)
        )
        # A quantile skipped by the CDF cannot contain events. A clipped high
        # recoil maps to the last occupied quantile even for a nonmonotone CDF.
        cdf.values()[...] = np.array([0.6, 0.05, 0.6])[:, None, None, None]
        volume = insitu_mass.mass_volume(grid.axes, cdf)
        np.testing.assert_equal(volume.values()[:, :, 2], 0)
        self.assertTrue(np.all(volume.values()[:, :, 1] > 0))
        direct = insitu_mass.mass_volume(hist.Hist(eta, pt, u, charge, m).axes)
        np.testing.assert_equal(direct.values()[:, 1, 0, :, :2], 0)
        self.assertAlmostEqual(
            insitu_mass.mass_volume(hist.Hist(eta, pt, charge, m).axes).sum(),
            4.8 * 39 * 60,
        )


def toy_events():
    # Each category contains -+, +-, ++ and -- pairs. The middle muon has the
    # highest pT but is outside the probe selection. The two accepted muons
    # alternate their pT ordering across the sidebands and peak.
    df = ROOT.RDataFrame(4 * 4 * 7)
    df = df.Define("toyCategory", "int(rdfentry_ % 4)")
    df = df.Define("toyPair", "int((rdfentry_ / 4) % 4)")
    df = df.Define("toyK", "int(rdfentry_ / 16)")
    df = df.Filter("toyK < 5 || toyCategory == 3")
    df = df.Define("insituProbeMuons", "ROOT::RVec<bool>{true,false,true}")
    df = df.Define(
        "Muon_correctedCharge",
        "ROOT::RVec<int>{toyPair==0 || toyPair==3 ? -1 : 1, 1, "
        "toyPair==0 || toyPair==2 ? 1 : -1}",
    )
    df = df.Define(
        "Muon_correctedPt",
        "ROOT::RVec<float>{ROOT::RVec<float>{30,49,55,38,51,40,40}[toyK], "
        "100.f, ROOT::RVec<float>{34,41,60,51,38,65,66}[toyK]}",
    )
    df = df.Define("Muon_correctedEta", "ROOT::RVec<float>{-0.1f,0.f,0.1f}")
    df = df.Define("Muon_correctedPhi", "ROOT::RVec<float>{0.f,0.f,3.14159f}")
    return df


def toy_regions(df, data):
    df = muon_selections.select_z_candidate(
        df, 60, 120, name_first="firstMuons", name_second="secondMuons"
    )
    # Include a probe exactly at, and one above, the failID upper pT edge.
    df = df.Define("probeFirst", "toyCategory == 3 ? bool(firstMuons[2]) : toyK%2 == 0")
    df = df.Define("pt", "probeFirst ? firstMuons_pt0 : secondMuons_pt0")
    df = df.Define("eta", "probeFirst ? firstMuons_eta0 : secondMuons_eta0")
    df = df.Define("charge", "probeFirst ? firstMuons_charge0 : secondMuons_charge0")
    if not data:
        df = df.Define("tagMuons_isPrompt0", "toyK != 3")
        df = df.Define("probeMuons_isPrompt0", "toyK != 4")
        df = df.Define("weight", "(toyK == 1 ? -0.5 : 2.) * (toyPair >= 2 ? 2. : 1.)")
        df = df.Define(
            "shift",
            "Eigen::TensorFixedSize<double, Eigen::Sizes<2>> w; "
            "w(0)=weight; w(1)=weight*pt; return w;",
        )
    axes = [
        hist.axis.Regular(2, -2.4, 2.4, name="eta", underflow=False, overflow=False),
        hist.axis.Variable(
            [26, 35, 50, 65], name="pt", underflow=False, overflow=False
        ),
        hist.axis.Regular(2, -2, 2, name="charge", underflow=False, overflow=False),
    ]
    return {
        name: dict(
            df=df.Filter(f"toyCategory == {i}"), axes=axes, cols=["eta", "pt", "charge"]
        )
        for i, name in enumerate(("nominal", "failIso", "failHLT", "failID"))
    }


def book(regions, data):
    results = {}
    for name, region in regions.items():
        df, axes, cols = region["df"], region["axes"], region["cols"]
        results[name] = df.HistoBoost(name, axes, cols if data else [*cols, "weight"])
        if not data:
            results[name + "_shift"] = df.HistoBoost(
                name + "_shift",
                axes,
                [*cols, "shift"],
                tensor_axes=[
                    hist.axis.Integer(
                        0, 2, name="variation", underflow=False, overflow=False
                    )
                ],
                storage=hist.storage.Double(),
            )
    return results


class TestFailTemplates(unittest.TestCase):
    def test_combined_matches_separate(self):
        events = toy_events()
        combined = insitu_mass.define_pair(events)
        separate = {
            prefix: muon_selections.define_two_muons(
                events, dilepton=True, muons="insituProbeMuons", same_sign_charge=sign
            )
            for prefix, sign in (("", None), ("ss_", 0))
        }
        mass = mass_axis([60, 70, 105, 120])
        for data in (True, False):
            dataset = SimpleNamespace(is_data=data, group="Data" if data else "Top")
            regions = insitu_mass.prompt_fail_regions(
                toy_regions(combined, data), dataset, mass
            )
            observed = book(regions, data)
            expected = {}
            for prefix, df in separate.items():
                old = insitu_mass.prompt_fail_regions(toy_regions(df, data), dataset)
                for key, region in old.items():
                    if prefix and key == "nominal":
                        continue
                    expected[prefix + key] = region
            reference = book(expected, data)
            self.assertEqual(set(reference), set(observed))
            for key, result in observed.items():
                with self.subTest(channel=key, data=data):
                    new = result.GetValue()
                    old = reference[key].GetValue()
                    if key.startswith("nominal"):
                        self.assertEqual(new.axes.name, old.axes.name)
                    else:
                        self.assertIn("mll", new.axes.name)
                        new = new.project(*old.axes.name)
                    np.testing.assert_equal(new.values(), old.values())
                    if not key.endswith("_shift"):
                        np.testing.assert_equal(new.variances(), old.variances())

            # Check the absolute populations independently of the legacy path.
            self.assertEqual(
                observed["nominal"].GetValue().values().sum(), 10 if data else 15
            )
            for prefix, scale in (("", 1), ("ss_", 2)):
                for cat in ("failIso", "failHLT", "failID"):
                    key = prefix + cat
                    self.assertEqual(regions[key]["category"], cat)
                    has_top = not data and cat != "failID"
                    self.assertEqual(key + "_nonprompt" in regions, has_top)
                    if has_top:
                        extra = key + "_nonprompt"
                        self.assertEqual(regions[extra]["category"], cat)
                        values = observed[extra].GetValue().project("mll").values()
                        np.testing.assert_equal(values, [0, 8 * scale, 0])
                    if data:
                        target = [2, 8 if cat == "failID" else 6, 2]
                    else:
                        target = scale * np.array([4, 3 if cat == "failID" else -1, 4])
                    values = observed[key].GetValue().project("mll").values()
                    np.testing.assert_equal(values, target)

    def test_top_extraction(self):
        for name, target in (("Top", "NonpromptTop"), ("TT", "NonpromptTop_TT")):
            with self.subTest(sample=name):
                keep = {"nominal": 1, "failIso": 2, "ss_failHLT": 3}
                moved = {
                    "ss_failHLT_nonprompt": 4,
                    "failIso_nonprompt_muonInsituEff": 5,
                }
                top = dict(
                    dataset=dict(name=name, xsec=8.0),
                    output=keep | moved,
                    weight_sum=-20.0,
                )
                results = {name: top}
                insitu_mass.extract_nonprompt_top(results, ["absent", name])
                self.assertEqual(top["output"], keep)
                self.assertEqual(top["dataset"]["name"], name)
                self.assertEqual(
                    results[target]["dataset"], dict(name=target, xsec=8.0)
                )
                self.assertEqual(results[target]["weight_sum"], top["weight_sum"])
                self.assertEqual(
                    results[target]["output"],
                    {"ss_failHLT": 4, "failIso_muonInsituEff": 5},
                )


if __name__ == "__main__":
    unittest.main()
