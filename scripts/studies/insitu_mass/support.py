"""Trace the empty low-mass bins to the reconstructed recoil definition."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from differential import regions
from inputs import FAIL, Grid
from occupancy import pool
from prepare import BASE, DATA, PREVIOUS, csv_write

from wremnants.utilities.quantiles import marginal_cdf
from wums import ioutils


def lower_bound(h, source):
    """Conservative cell-wise mass bound, ignoring the positive muon mass.

    p = probe pT, t = tag pT and u = p + t cos(dphi). From cosh(deta) >= 1
    and t >= p-u, m^2 >= 2p(t+p-u) >= 4p(p-u). Use the smallest p and
    largest u allowed in each cell. Look up the actual histogram CDF at
    every 1 GeV bin, including non-monotone fluctuations and skipped cells.
    """
    q = h.axes["recoUT_quantile"]
    coordinates = [k for k in h.axes.name if k in ("eta", "pt", "charge")]
    source = source.project("recoUT", *coordinates)
    for name in coordinates:
        np.testing.assert_allclose(source.axes[name].edges, h.axes[name].edges)
    cdf = marginal_cdf(source.values())
    qidx = q.index(cdf.ravel()).reshape(cdf.shape)
    high = source.axes["recoUT"].edges[1:].copy()
    high[-1] = np.inf  # the histmaker clips all larger uT to this last slot
    high = high.reshape((-1,) + (1,) * len(coordinates))
    max_u = np.stack(
        [np.where(qidx == i, high, -np.inf).max(axis=0) for i in range(q.size)],
        axis=h.axes.name.index("recoUT_quantile"),
    )
    p = h.axes["pt"].edges[:-1].reshape((1, -1) + (1,) * (max_u.ndim - 2))
    return 2 * np.sqrt(np.maximum(0.0, p * (p - max_u)))


def study(base, utfile):
    out, rows, grouped = {}, [], []
    with h5py.File(base / "hist/mz_dilepton_data.hdf5") as f, h5py.File(utfile) as ref:
        data = ioutils.pickle_load_h5py(f[DATA])["output"]
        z = ioutils.pickle_load_h5py(ref["Zmumu_2016PostVFP"])["output"]
        for cat in FAIL:
            h = data[cat].get()
            shape = h.values().shape[:-2]
            if "recoUT_quantile" in h.axes.name:
                bound = lower_bound(h, z["utQuantileInput_" + cat].get())
            else:
                bound = np.zeros(shape)
            assert bound.shape == shape
            edges = h.axes["mll"].edges
            forbidden = edges[1:] < bound[..., None] - 0.001
            assert np.sum(h.values()[forbidden]) == 0
            prepared = base / f"{cat}.npz"
            if prepared.exists():
                with np.load(prepared) as inputs:
                    for name in inputs.files:
                        if name.startswith(("identified_", "unmatched_", "prompt_")):
                            assert not np.any(inputs[name][1][forbidden]), name
            grid = SimpleNamespace(
                axes={a.name: a.edges for a in h.axes[:-2]}, ncell=bound.size
            )
            grid.centres = Grid.centres.func(grid)
            group, labels = regions(grid)
            counts = h.values().reshape(bound.size, 3, 40, 2).sum(axis=2)
            totals = pool(counts, group)
            out[cat + "_bound"] = bound
            out[cat + "_counts"] = counts.reshape(shape + (3, 2))
            out[cat + "_pt"] = h.axes["pt"].edges
            for i, cuts in enumerate(labels):
                y = totals[i]
                b = bound.ravel()[group == i]
                grouped.append(
                    dict(
                        category=cat,
                        region=i,
                        **cuts,
                        cells=len(b),
                        min_bound=b.min(),
                        median_bound=np.median(b),
                        forbidden_low=int(np.sum(b > 80.001)),
                        os_low=y[0, 0],
                        os_core=y[1, 0],
                        os_high=y[2, 0],
                        ss_low=y[0, 1],
                        ss_core=y[1, 1],
                        ss_high=y[2, 1],
                    )
                )
                if y[0, 0] == 0:
                    print(
                        cat,
                        i,
                        len(b),
                        "cells with no OS data below 80 GeV. Minimum kinematic bound",
                        b.min(),
                        "GeV. Fully forbidden in",
                        (b > 80.001).sum(),
                        "cells",
                    )
            rows.append(
                dict(
                    category=cat,
                    cells=bound.size,
                    inaccessible_cells=np.isinf(bound).sum(),
                    low_forbidden=(bound > 80.001).sum(),
                    frac_forbidden=forbidden.mean(),
                    n_os_forbidden=h.values()[forbidden, 0].sum(),
                    n_ss_forbidden=h.values()[forbidden, 1].sum(),
                )
            )
            print(rows[-1])
    csv_write(base / "support.csv", rows)
    csv_write(base / "kinematics.csv", grouped)
    np.savez_compressed(base / "geometry.npz", **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument(
        "--utfile",
        type=Path,
        default=PREVIOUS
        / "260721_inSituEfficiencies"
        / "mz_dilepton_maxFiles_m1_effMC.hdf5",
    )
    args = parser.parse_args()
    study(args.base, args.utfile)
