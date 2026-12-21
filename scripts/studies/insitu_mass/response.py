"""Test whether the prompt template describes the reconstructed mass shoulder."""

import argparse
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
from inputs import FAIL, VARIABLE, Grid
from massfit import MassModel, indices, merge
from prepare import BASE, DATA, csv_write, weights
from scan import pass_ratio, summarise

from wums import ioutils

Z = "Zmumu_2016PostVFP"
SHIFTS = ("nominal", "scaleDown", "scaleUp", "resolutionDown", "resolutionUp")
FLAGS = np.arange(8)
DETECTOR = {
    "photon": FLAGS % 4 > 0,
    "probe": FLAGS % 2 == 1,
    "tag": (FLAGS // 2) % 2 == 1,
    "fail_offline_iso": FLAGS >= 4,
    "probe_noniso": (FLAGS % 2 == 1) & (FLAGS >= 4),
    "probe_iso": (FLAGS % 2 == 1) & (FLAGS < 4),
    "other_noniso": (FLAGS % 2 == 0) & (FLAGS >= 4),
    "other_iso": (FLAGS % 2 == 0) & (FLAGS < 4),
}


def inspect(base):
    """Validate against the first production and separate loss and photon tags."""
    rows, curves = [], {}
    with h5py.File(base / "hist/mz_dilepton_response.hdf5") as f, h5py.File(
        base / "hist/mz_dilepton_z.hdf5"
    ) as fz, h5py.File(base / "hist/mz_dilepton_data.hdf5") as fd:
        z = ioutils.pickle_load_h5py(f[Z])
        data = ioutils.pickle_load_h5py(f[DATA])
        orig = ioutils.pickle_load_h5py(fz[Z])
        obs = ioutils.pickle_load_h5py(fd[DATA])
        assert sorted(data["dataset"]["filepaths"]) == sorted(
            obs["dataset"]["filepaths"]
        )
        assert sorted(orig["dataset"]["filepaths"]) == sorted(z["dataset"]["filepaths"])
        np.testing.assert_allclose(orig["weight_sum"], z["weight_sum"], rtol=1.0e-10)
        scale = data["lumi"] * 1000 * z["dataset"]["xsec"] / z["weight_sum"]
        for cat in (*FAIL, "nominal"):
            h = z["output"][cat].get()
            edges = h.axes["mll"].edges
            y = data["output"][cat].get().values()
            expected = (
                obs["output"][cat]
                .get()
                .values()
                .reshape(-1, len(y), 2)[:, :, 0]
                .sum(axis=0)
            )
            np.testing.assert_equal(y.sum(axis=1), expected)
            before = weights(orig["output"][cat].get(), scale).reshape(
                2, -1, len(y), 2, 3
            )
            before = before[:, :, :, 0, 0].sum(axis=1)
            nominal = weights(h, scale)
            np.testing.assert_allclose(
                nominal.sum(axis=(3, 2)), before, atol=1.0e-6, rtol=1.0e-8
            )
            unweighted = weights(z["output"][f"{cat}_beforeInsitu"].get(), scale)
            if y.shape != (len(edges) - 1, len(FLAGS)):
                raise ValueError(
                    "Expected a separate photon flag for the probe and tag"
                )
            curves[cat + "_data"] = y
            curves[cat + "_nominal"] = nominal
            curves[cat + "_beforeInsitu"] = unweighted
            for name in SHIFTS[1:]:
                variation = weights(z["output"][f"{cat}_{name}"].get(), scale)
                np.testing.assert_allclose(
                    variation.sum(axis=1), nominal.sum(axis=1), rtol=1.0e-9, atol=1.0e-6
                )
                curves[cat + "_" + name] = variation
            for lo, hi in [
                (60, 120),
                (60, 75),
                (75, 84),
                (84, 87),
                (87, 95),
                (95, 100),
                (100, 120),
            ]:
                window = (edges[:-1] >= lo) & (edges[1:] <= hi)
                mc = nominal[0, window].sum(axis=0)
                var = nominal[1, window].sum(axis=0)
                prior = unweighted[0, window].sum(axis=0)
                d = y[window].sum(axis=0)
                totals = {}
                for label, keep in DETECTOR.items():
                    totals[label + "_data"] = d[keep].sum()
                    totals[label + "_z"] = mc[keep].sum()
                    totals[label + "_z_stat"] = np.sqrt(var[keep].sum())
                    totals[label + "_before"] = prior[keep].sum()
                rows.append(
                    dict(
                        category=cat,
                        left=lo,
                        right=hi,
                        data=d.sum(),
                        main_z=mc.sum(),
                        main_z_stat=np.sqrt(var.sum()),
                        before=prior.sum(),
                        no_match=mc[:, 0].sum(),
                        loss_ge2=mc[:, 2:].sum(),
                        loss_ge5=mc[:, 3:].sum(),
                        loss_ge10=mc[:, 4:].sum(),
                        loss_ge15=mc[:, 5:].sum(),
                        **totals,
                    )
                )
                if (lo, hi) == (75, 84):
                    print(
                        cat,
                        "75-84 GeV",
                        {
                            key: round(val, 1)
                            for key, val in rows[-1].items()
                            if key != "category" and not key.endswith("_stat")
                        },
                        flush=True,
                    )
    csv_write(base / "response_windows.csv", rows)
    np.savez_compressed(base / "response.npz", edges=edges, **curves)


def scan(base):
    rows = []
    ratio_pass = pass_ratio(Grid(base, "nominal"))
    with np.load(base / "response.npz") as f:
        idx = indices(f["edges"], VARIABLE)
        for cat in (*FAIL, "nominal"):
            spec = Grid(base, cat).spectrum("OS").rebin(VARIABLE)
            original = f[cat + "_nominal"]
            default = merge(original.sum(axis=(2, 3)), idx)
            # Replace only the specified subset by the corresponding template
            # before application of the iteration-2 weights. These are
            # exploratory stresses, not alternative efficiency prescriptions.
            shifts = {key: f[f"{cat}_{key}"] for key in SHIFTS}
            shifts["beforeInsitu"] = f[cat + "_beforeInsitu"]
            if cat != "nominal":
                # Use the independent pass control as a template distortion.
                # Fix this empirical ratio only for a stress test.
                correction = np.repeat(ratio_pass, np.diff(idx))
                shifts["pass_shape"] = (
                    original * np.stack([correction, correction**2])[:, :, None, None]
                )
            if cat in ("failHLT", "failID"):
                for tag in ("probe", "probe_noniso", "fail_offline_iso"):
                    use = DETECTOR[tag][None, None, :, None]
                    shifts["before_" + tag] = np.where(
                        use, shifts["beforeInsitu"], original
                    )
            for shift, spectrum in shifts.items():
                arr = spectrum.sum(axis=2)
                full = merge(arr.sum(axis=2), idx)
                mc, var = spec.mc.copy(), spec.var.copy()
                mc[0] += full[0] - default[0]
                var[0] += full[1] - default[1]
                s = replace(spec, mc=mc, var=var)
                checks = [("none", 0, None)]
                for threshold, slot in [(2, 2), (5, 3), (10, 4), (15, 5)]:
                    if shift == "nominal" or (
                        threshold == 5 and shift in (*SHIFTS, "pass_shape")
                    ):
                        checks.append(
                            (
                                "loss",
                                threshold,
                                merge(arr[:, :, slot:].sum(axis=2), idx),
                            )
                        )
                if shift in ("nominal", "pass_shape"):
                    for label, keep in DETECTOR.items():
                        if label.startswith("other"):
                            continue
                        if cat in ("nominal", "failIso") and label not in (
                            "photon",
                            "probe",
                            "tag",
                        ):
                            continue
                        subset = spectrum[:, :, keep, :].sum(axis=(2, 3))
                        checks.append((label, 0, merge(subset, idx)))
                for split, threshold, zpart in checks:
                    for order in (1, 3):
                        model = MassModel(s, order, split_z=zpart)
                        sol = model.fit()
                        stats = summarise(model, sol)
                        ratio = 1.0
                        err = 0.0
                        if zpart is not None:
                            k = model.names.index("logZpart")
                            ratio = np.exp(sol.x[k])
                            err = ratio * sol.err[k]
                        rows.append(
                            dict(
                                category=cat,
                                shift=shift,
                                split=split,
                                loss=threshold,
                                order=order,
                                relative=ratio,
                                relative_error=err,
                                **stats,
                            )
                        )
                        if shift == "nominal" and threshold in (0, 5) and order == 3:
                            print(
                                cat,
                                split,
                                threshold,
                                "B",
                                round(sol.x[0], 1),
                                "relative",
                                round(ratio, 3),
                                "D/dof",
                                round(2 * sol.nll, 2),
                                model.ndof,
                                sol.boundary,
                                flush=True,
                            )
    csv_write(base / "response_fits.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    inspect(args.base)
    if not args.inspect_only:
        scan(args.base)
