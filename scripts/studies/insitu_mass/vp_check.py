"""Reproduce the pre-6f306d9f reference treatment of dimuon DY below 2 GeV."""

import argparse
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
from inputs import FAIL, SIGNS, VARIABLE, Grid
from massfit import MassModel, indices, merge
from prepare import BASE, PREVIOUS, csv_write, weights

from wums import ioutils

SAMPLE = "Zmumu0p2to2_2016PostVFP"
REPO = Path(__file__).resolve().parents[3]


def rerun(base, threads):
    eff = PREVIOUS / "260721_inSituEfficiencies"
    central = REPO.parent / "engaging_stage/sf/insitu_effSF_iter2.pkl.lz4"
    cmd = [
        sys.executable,
        "-u",
        "scripts/histmakers/mz_dilepton.py",
        "-o",
        str(base / "hist"),
        "-p",
        "vpcheck",
        "--forceDefaultName",
        "--insituMassStudy",
        "grid",
        "--pt",
        "39",
        "26",
        "65",
        "--mll",
        "60",
        "120",
        "--mllBinWidth",
        "0.5",
        "--axes",
        "ptll",
        "yll",
        "--insituEffMCFile",
        str(eff / "insitu_effMC_Zmumu.pkl.lz4"),
        "--utQuantileFile",
        str(eff / "mz_dilepton_maxFiles_m1_effMC.hdf5"),
        "--insituSFFile",
        str(central),
        "--dataPath",
        str(base / "dy_snapshot"),
        "--excludeProcs",
        "DYlowMass",
        "Quarkonia",
        "--filterProcs",
        SAMPLE,
        "--noDyVacuumPolarization",
        "--noScaleToData",
        "--maxFiles",
        "-1",
        "-j",
        str(threads),
    ]
    subprocess.run(cmd, cwd=REPO, check=True)


def compare(base):
    rows = []
    with h5py.File(base / "hist/mz_dilepton_otherdy.hdf5") as now, h5py.File(
        base / "hist/mz_dilepton_vpcheck.hdf5"
    ) as test, np.load(base / "reference.npz") as prev:
        raw, old = [ioutils.pickle_load_h5py(f[SAMPLE]) for f in (now, test)]
        assert sorted(raw["dataset"]["filepaths"]) == sorted(
            old["dataset"]["filepaths"]
        )
        np.testing.assert_allclose(raw["weight_sum"], old["weight_sum"], rtol=1.0e-10)
        factor = prev["lumi"] * 1000 * raw["dataset"]["xsec"] / raw["weight_sum"]
        for cat in FAIL:
            diff = weights(old["output"][cat].get(), factor) - weights(
                raw["output"][cat].get(), factor
            )
            grid = Grid(base, cat)
            change = diff[..., 0].reshape(2, grid.ncell, -1, 2).sum(axis=1)
            for i, sign in enumerate(SIGNS):
                s = grid.spectrum(sign).rebin(VARIABLE)
                mc, var = s.mc.copy(), s.var.copy()
                shift = merge(change[..., i], indices(grid.edges, VARIABLE))
                mc[0] += shift[0]
                var[0] += shift[1]
                ref = replace(s, mc=mc, var=var)
                cp = grid.origin("prompt", "Zmumu")[..., i].sum(axis=-1)
                cb = sum(
                    grid.origin(label, "Zmumu")[..., i].sum(axis=-1)
                    for label in ("identified", "unmatched")
                )
                new = np.stack([cp, cb])
                old_grid = np.stack(
                    [
                        prev[f"{cat}_{sign}_{k}_Zmumu"].reshape(2, -1)
                        for k in ("prompt", "nonprompt")
                    ]
                )
                correction = diff[..., i, :].reshape(2, grid.ncell, -1, 3).sum(axis=2)
                adjusted = new + np.stack(
                    [correction[..., 0], correction[..., 1:].sum(axis=-1)]
                )
                np.testing.assert_allclose(adjusted, old_grid, atol=1.0e-7, rtol=1.0e-9)
                for order in (1, 3):
                    a, b = [MassModel(sp, order).fit().x[0] for sp in (s, ref)]
                    rows.append(
                        dict(
                            category=cat,
                            sign=sign,
                            order=order,
                            current=a,
                            old=b,
                            difference=a - b,
                            prompt_change=-shift[0].sum(),
                            nonprompt_change=(new - old_grid)[1, 0].sum(),
                            max_check=np.max(np.abs(adjusted - old_grid)),
                        )
                    )
    csv_write(base / "vp_check.csv", rows)
    print("Largest corrected residual", max(r["max_check"] for r in rows))
    print("Largest yield change", max(abs(r["difference"]) for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if not args.check_only:
        rerun(args.base, args.threads)
    compare(args.base)
