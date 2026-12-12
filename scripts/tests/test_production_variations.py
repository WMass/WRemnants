import math
import unittest
from unittest.mock import patch

import ROOT

from wremnants.production import generator_level_definitions, helicity_utils_polvar


class ProductionVariationsTest(unittest.TestCase):
    def test_width_decorrelation(self):
        # W mass grid endpoints, nominal and an interior point with two bracketing widths.
        df = ROOT.RDataFrame(1).Define(
            "weights",
            """wrem::MassWeightHelper<4> helper(
                80.379, 2.0911383956149385, {80.279, 80.379, 80.389, 80.479},
                {2.09053, 2.09173, 2.043, 2.085, 2.127});
            return helper({1.f, 1.5f, 1.f, 1.f}, {0.75f, 1.125f, 0.875f, 1.25f, 1.5f});""",
        )
        for i, mass, width, weight in [
            (0, 80.279, 2.127, 1.5),
            (2, 80.389, 2.085, 1.25),
            (3, 80.479, 2.043, 0.875),
        ]:
            power = -3 * math.log(mass / 80.379) / math.log(width / 2.0911383956149385)
            self.assertTrue(0 < power <= 1)
            value = df.Define("w", f"weights({i})").Sum("w").GetValue()
            self.assertAlmostEqual(value, weight**power)
        self.assertEqual(df.Define("w", "weights(1)").Sum("w").GetValue(), 1.5)

    def test_width_target_beyond_grid(self):
        df = ROOT.RDataFrame(1).Define(
            "weight",
            """wrem::MassWeightHelper<1> helper(10., 2., {9.}, {2.4, 2.1, 2.});
            return helper({1.f}, {1.25f, 1.125f, 1.f})(0);""",
        )
        power = -3 * math.log(9.0 / 10.0) / math.log(2.4 / 2.0)
        self.assertGreater(power, 1)
        self.assertAlmostEqual(df.Sum("weight").GetValue(), 1.25**power)

    def test_nominal_width_cannot_supply_a_shift(self):
        df = ROOT.RDataFrame(1).Define(
            "weight",
            """wrem::MassWeightHelper<1> helper(10., 2., {9.9}, {2.4, 2.});
            return helper({1.f}, {1.25f, 1.f})(0);""",
        )
        power = -3 * math.log(9.9 / 10.0) / math.log(2.4 / 2.0)
        self.assertAlmostEqual(df.Sum("weight").GetValue(), 1.25**power)

    def test_polvar_file_charge(self):
        for charge, tag in [(-1, "wm"), (1, "wp"), (0, "z")]:
            with patch.object(
                helicity_utils_polvar.root_io,
                "safeOpenRootFile",
                side_effect=FileNotFoundError,
            ) as open_file:
                with self.assertRaises(FileNotFoundError):
                    helicity_utils_polvar.makehelicityWeightHelper_polvar(
                        charge, "test", "."
                    )
                open_file.assert_called_once_with(f"./fout_syst_{tag}_test.root")

    def test_z_postfsr_charge(self):
        df = ROOT.RDataFrame(2)
        for name, expr in {
            "GenPart_pt": "ROOT::RVecD{40., 45.}",
            "GenPart_eta": "ROOT::RVecD{0., 0.}",
            "GenPart_phi": "ROOT::RVecD{0., 3.}",
            "GenPart_pdgId": "ROOT::RVecI{13, -13}",
            "GenPart_status": "ROOT::RVecI{1, 1}",
            "GenPart_statusFlags": "ROOT::RVecI{1, 1}",
            "isEvenEvent": "rdfentry_ % 2 == 0",
        }.items():
            df = df.Define(name, expr)
        df = generator_level_definitions.define_postfsr_vars(df, mode="z_dilepton")
        events = df.AsNumpy(["postfsrLep_pt", "postfsrLep_charge"])
        self.assertCountEqual(
            zip(events["postfsrLep_pt"], events["postfsrLep_charge"]),
            [(40.0, -1), (45.0, 1)],
        )


if __name__ == "__main__":
    unittest.main()
