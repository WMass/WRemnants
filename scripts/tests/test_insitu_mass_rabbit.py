"""Exercise the two Rabbit setups on one small synthetic production file."""

import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import hist
import numpy as np
import tensorflow as tf

from rabbit.param_models import helpers
from wremnants.production import insitu_mass
from wremnants.production.muon_efficiencies_insitu import insitu_pt_edges
from wums import ioutils

MODEL = "wremnants.postprocessing.insitu_mass.InsituMassModel"


def write_toy(path):
    opts = dict(underflow=False, overflow=False)
    eta = hist.axis.Regular(8, -2.4, 2.4, name="eta", **opts)
    pt = hist.axis.Variable(insitu_pt_edges(65), name="pt", **opts)
    charge = hist.axis.Regular(2, -2, 2, name="charge", **opts)
    ut = hist.axis.Regular(5, 0, 1, name="recoUT_quantile", **opts)
    mass = hist.axis.Variable([60, 70, 105, 110, 120], name="mll", **opts)
    grids = {
        "failIso": [eta, pt, ut, mass],
        "failHLT": [eta, pt, ut, charge, mass],
        "failID": [eta, pt, charge, mass],
    }
    with h5py.File(path, "w") as f:
        meta = dict(
            command="scripts/histmakers/mz_dilepton.py --insituMassBins",
            args=dict(
                era="2016PostVFP",
                insituMassBins=mass.edges.tolist(),
                insituPromptOnlyFails=True,
                dileptonSameSign=None,
            ),
        )
        ioutils.pickle_dump_h5py("meta_info", meta, f)
        for name, value in (
            ("SingleMuon", 100),
            ("Zmumu", 30),
            ("Wmunu", 1),
            ("TTLeptonic", 2),
            ("NonpromptTop_TTLeptonic", 5),
        ):
            data = name == "SingleMuon"
            output = {}
            cdfs = {}
            for cat, axes in grids.items():
                if name.startswith("NonpromptTop") and cat == "failID":
                    continue
                for prefix, scale in (("", 1), ("ss_", 0.1)):
                    h = hist.Hist(*axes, storage=hist.storage.Weight())
                    h.values()[...] = value * scale
                    h.variances()[...] = value * scale
                    output[prefix + cat] = ioutils.H5PickleProxy(h)
                if data and cat != "failID":
                    # The toy populates every bin. Give every quantile at least
                    # one high-uT interval so all mass bins are accessible.
                    recoil = hist.axis.Regular(ut.size, 65, 100, name="recoUT", **opts)
                    cdf = hist.Hist(
                        recoil, *(a for a in axes if a.name not in ("mll", ut.name))
                    )
                    shape = (ut.size,) + (1,) * (cdf.ndim - 1)
                    cdf.values()[...] = ut.centers.reshape(shape)
                    cdfs[cat] = SimpleNamespace(hist=cdf)
            info = dict(
                dataset=dict(name=name, is_data=data, xsec=1),
                output=output,
                weight_sum=1000,
            )
            if data:
                info["lumi"] = 1.0
                insitu_mass.add_mass_volumes(info, cdfs)
            ioutils.pickle_dump_h5py(name, info, f)
    return grids


def setup(path, grids, use_ss, *options):
    fitvars = [
        "-".join(a.name for a in axes if not use_ss or a.name != "mll")
        for axes in grids.values()
    ]
    argv = [
        "setupRabbit.py",
        "-i",
        *([str(path)] * 3),
        "--baseName",
        *grids,
        "--fitvar",
        *fitvars,
        "--muonInsituEfficiency",
        "--fakeEstimation",
        "none",
        "--realData",
        "--doStatOnly",
        "--massVariation",
        "0",
        "-o",
        str(path.parent / ("ss" if use_ss else "mass")),
        *(["--insituSSFile", str(path)] if use_ss else ["--insituMassFit"]),
        *options,
    ]
    with patch.object(sys, "argv", argv):
        return runpy.run_module("scripts.rabbit.setupRabbit", run_name="__main__")[
            "writer"
        ]


class TestRabbitInputs(unittest.TestCase):
    def test_invalid_mass_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.hdf5"
            axes = write_toy(path)["failIso"]
            with self.assertRaisesRegex(ValueError, "recoil axis"):
                setup(path, {"failIso": [axes[0], axes[1], axes[-1]]}, False)
            with self.assertRaisesRegex(ValueError, "original mll bins"):
                setup(path, {"failIso": axes}, False, "--rebin", "1", "1", "1", "2")

    def test_both_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.hdf5"
            grids = write_toy(path)
            ss = setup(path, grids, True)
            mass = setup(path, grids, False)
            self.assertEqual(len(ss.channels), 6)
            self.assertEqual(len(mass.channels), 3)
            for i, (category, axes) in enumerate(grids.items()):
                ch = f"ch{i}"
                ctrl = "ss_" + category
                self.assertNotIn("mll", [a.name for a in ss.channels[ch]["axes"]])
                self.assertNotIn("mll", [a.name for a in ss.channels[ctrl]["axes"]])
                self.assertAlmostEqual(
                    ss.dict_data_obs[ctrl].sum() * 10, ss.dict_data_obs[ch].sum()
                )
                self.assertAlmostEqual(
                    ss.dict_data_obs[ch].sum(), mass.dict_data_obs[ch].sum()
                )
                self.assertNotIn("Z", ss.dict_norm[ctrl])
                self.assertNotIn("W", ss.dict_norm[ch])
                self.assertIn("W", mass.dict_norm[ch])
                np.testing.assert_allclose(mass.dict_norm[ch]["TopVV"], 2)
                np.testing.assert_allclose(
                    ss.dict_norm[ch]["TopVV"], 8 if i == 2 else 28
                )
                fake = mass.dict_norm[ch]["Fake"].reshape(-1, axes[-1].size)
                np.testing.assert_allclose(
                    fake[0] / fake[0].sum(), np.diff(axes[-1].edges) / 60
                )
                self.assertAlmostEqual(
                    ss.dict_norm[ch]["Fake"].sum() / ss.dict_norm[ctrl]["Fake"].sum(),
                    [1.98, 2.43, 1.44][i],
                )

            inputs = SimpleNamespace(
                dtype=tf.float64,
                channel_info=mass.channels,
                procs=np.array([b"Fake", b"Z"]),
                nproc=2,
            )
            model = helpers.load_models(
                [[MODEL, f"ch{i}", cat] for i, cat in enumerate(grids)], inputs
            )
            self.assertEqual(len(set(model.params)), model.nparams)
            self.assertFalse(any("logRate" in str(name) for name in model.params))
            np.testing.assert_allclose(model.compute(model.xparamdefault), 1.0)
            # Explicit exponential check at unequal widths, holding all probe rates fixed.
            params = model.xparamdefault.numpy().copy()
            params[list(np.asarray(model.params).astype(str)).index("ch0_Fake_a")] = -1
            scale = model.compute(tf.constant(params)).numpy()
            edges = grids["failIso"][-1].edges
            pred = scale[: len(edges) - 1, 0] * np.diff(edges)
            exact = -np.diff(np.exp(-edges / 30))
            np.testing.assert_allclose(
                pred / pred.sum(), exact / exact.sum(), rtol=1.0e-12
            )
            np.testing.assert_allclose(scale[:, 1], 1.0)


if __name__ == "__main__":
    unittest.main()
