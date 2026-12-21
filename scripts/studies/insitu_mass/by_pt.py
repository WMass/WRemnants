"""Compare direct SS transfers to OS-only mass fits by probe pT.

The W+Z tensor initializes its analytic Fake process at a *flat density*.
Transfer measured counts for the comparison instead of using that starting
distribution. This uses no W observations or fitted W+Z parameters.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
from differential import regions
from inputs import FAIL, Grid
from prepare import BASE, csv_write

from wums import ioutils


def project_card(f):
    """Read only the Z fail control channels, preserving the stored axes."""
    meta = ioutils.pickle_load_h5py(f["meta"])
    args = meta["meta_info"]["args"]
    proc = list(f["hprocs"].asstr()[:])
    want = proc.index("Fake")
    projections = {}
    offset = 0
    for key, info in meta["channel_info"].items():
        axes = info["axes"]
        shape = tuple(a.size for a in axes)
        end = offset + np.prod(shape)
        if key in ("ch1", "ch2", "ch3") or key.startswith("ss_fail"):
            if f["hnorm"].ndim == 1:
                norm = f["hnorm"][offset * len(proc) : end * len(proc)].reshape(
                    *shape, len(proc)
                )
            else:
                norm = f["hnorm"][offset:end].reshape(*shape, len(proc))
            y = f["hdata_obs"][offset:end].reshape(shape)
            pt = next(a for a in axes if a.name == "pt")
            others = tuple(i for i, a in enumerate(axes) if a.name != "pt")
            totals = norm.sum(axis=others)
            projections[key] = (
                pt.edges,
                y.sum(axis=others),
                totals[:, want],
                totals.sum(axis=1) - totals[:, want],
            )
        offset = end
    assert offset == len(f["hdata_obs"])
    return projections, args["insituFakeOSSS"], args["insituFakeOSSSUnc"]


def band(card, left, right):
    edges, data, fake, other = card
    assert left in edges and right in edges
    sel = (edges[:-1] >= left) & (edges[1:] <= right)
    return [array[sel].sum() for array in (data, fake, other)]


def compare(base):
    rows = []
    with np.load(base / "transfer.npz") as ref, h5py.File(str(ref["card"])) as f:
        projected, ratios, factor = project_card(f)
        for i, cat in enumerate(FAIL, 1):
            grid = Grid(base, cat)
            group, cuts = regions(grid, "pt")
            top = grid.origin("identified", "Top") + grid.origin("unmatched", "Top")
            if cat == "failID":
                top[:] = 0.0
            ratio = ratios[i - 1]
            subtotal = []
            for j, cut in enumerate([*cuts, dict(pt_low=26.0, pt_high=65.0)]):
                low, high = cut["pt_low"], cut["pt_high"]
                select = group == j if j < len(cuts) else np.ones(grid.ncell, bool)
                os, ss = [grid.spectrum(s, select) for s in ("OS", "SS")]
                (os_top, ss_top), (vo, vs) = top[:, select].sum(axis=(1, 2))
                os_data, os_flat, _ = band(projected[f"ch{i}"], low, high)
                ss_data, ss_flat, ss_minor = band(projected["ss_" + cat], low, high)
                np.testing.assert_equal(os_data, os.data.sum())
                np.testing.assert_equal(ss_data, ss.data.sum())
                np.testing.assert_allclose(os_flat, ratio * ss_flat, rtol=1.0e-8)
                np.testing.assert_allclose(
                    os_flat + os_top, ref[cat].ravel()[select].sum(), atol=0.1
                )
                card = (ss_data - ss_minor) * ratio + os_top
                transferred = (ss.data.sum() - ss.mc.sum() - ss_top) * ratio
                direct = transferred + os_top
                variance = ratio**2 * (ss_data + ss.var.sum() + vs) + vo
                row = dict(
                    category=cat,
                    pt_low=low,
                    pt_high=high,
                    os_data=os_data,
                    ss_data=ss_data,
                    ss_prompt=ss.mc.sum(),
                    ss_top=ss_top,
                    os_top=os_top,
                    ratio=ratio,
                    ratio_factor=factor,
                    card_ss_subtraction=ss_minor,
                    flat_start=os_flat + os_top,
                    card_transfer=card,
                    direct=direct,
                    stat=np.sqrt(variance),
                    ratio_up=(factor - 1.0) * transferred,
                    ratio_down=(1.0 / factor - 1.0) * transferred,
                    top_shift_6pct=0.06 * (os_top - ratio * ss_top),
                )
                print(
                    cat,
                    low,
                    high,
                    "flat / card SS / direct",
                    np.round([row["flat_start"], card, direct], 1),
                    "±",
                    round(row["stat"], 1),
                    flush=True,
                )
                if j == len(cuts):
                    for key in (
                        "os_data",
                        "ss_data",
                        "ss_prompt",
                        "ss_top",
                        "os_top",
                        "flat_start",
                        "card_transfer",
                        "direct",
                    ):
                        np.testing.assert_allclose(
                            row[key], sum(r[key] for r in subtotal)
                        )
                    np.testing.assert_allclose(
                        row["flat_start"], ref[cat].sum(), atol=0.1
                    )
                    np.testing.assert_allclose(
                        row["stat"] ** 2, sum(r["stat"] ** 2 for r in subtotal)
                    )
                else:
                    subtotal.append(row)
                rows.append(row)
            del grid
    csv_write(base / "by_pt.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    compare(parser.parse_args().base)
