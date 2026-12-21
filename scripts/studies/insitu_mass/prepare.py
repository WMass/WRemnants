"""Prepare signed-weight mass inputs and check them against the current fail grids."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from wums import ioutils

PROJECT = Path("/ceph/submit/data/user/d/david_w/WMassAnalysis")
BASE = PROJECT / "261221_insitu_mass"
PREVIOUS = PROJECT / "histmaker_results"
CATEGORIES = ("failIso", "failHLT", "failID")
SIGNS = ("OS", "SS")
GROUPS = ("Zmumu", "Ztautau", "Top", "Diboson", "PhotonInduced", "W", "QCD")
DATA = "SingleMuon_2016PostVFP"
PREFIX = "mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_"
ORIGINS = ("prompt", "identified", "unmatched")


def csv_write(filename, rows):
    with open(filename, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze_dy(base):
    """Use the reference file list for the still-growing low-mass DY production.

    The shared directory has several empty files newer than the reference.
    Point --dataPath at a private tree of links, without changing the inputs.
    """
    snapshot = PREVIOUS / "261212_inSitu_promptSplit" / f"{PREFIX}promptSplit_OS.hdf5"
    source = Path("/scratch/submit/cms/wmass/NanoAOD")
    destination = base / "dy_snapshot"
    destination.mkdir(exist_ok=True, parents=True)
    pinned = "Zmumu2to10_2016PostVFP"
    with h5py.File(snapshot) as hf:
        for sample in (
            pinned,
            "Zmumu0p2to2_2016PostVFP",
            "Zmumu10to50_2016PostVFP",
            "Ztautau_2016PostVFP",
            "Ztautau10to50_2016PostVFP",
        ):
            info = ioutils.pickle_load_h5py(hf[sample])["dataset"]
            files = {Path(p) for p in info["filepaths"]}
            if not files or any(p.stat().st_size == 0 for p in files):
                raise ValueError(f"Missing or empty reference input for {sample}")
            dirs = set()
            for p in sorted(files):
                if not p.is_relative_to(source):
                    # Ztautau10to50 is addressed by absolute Ceph path.
                    if sample != "Ztautau10to50_2016PostVFP":
                        raise ValueError(p)
                    continue
                top = source / p.relative_to(source).parts[0]
                dirs.add(top)
                if sample != pinned:
                    continue
                link = destination / p.relative_to(source)
                link.parent.mkdir(exist_ok=True, parents=True)
                if not link.is_symlink():
                    link.symlink_to(p)
                if not link.samefile(p):
                    raise ValueError(f"Unexpected symlink {link}")
            if sample == pinned:
                view = {
                    q.resolve()
                    for d in dirs
                    for q in (destination / d.name).rglob("*.root")
                }
                if view != {p.resolve() for p in files}:
                    raise ValueError("Reference and frozen low-mass file sets differ")
            else:
                for d in dirs:
                    link = destination / d.name
                    if not link.is_symlink():
                        link.symlink_to(d, target_is_directory=True)
                    if not link.samefile(d):
                        raise ValueError(f"Unexpected symlink {link}")
            print(f"{sample}: {len(files)} reference files")


def group(sample):
    if sample.startswith(("SingleT", "TT", "Top")):
        return "Top"
    if sample.startswith(("WW", "WZ", "ZZ", "Diboson")):
        return "Diboson"
    if sample.startswith(("GG", "QG")):
        return "PhotonInduced"
    if sample == DATA:
        return "Data"
    return next(p for p in GROUPS if sample.startswith(p))


def weights(h, scale):
    v = h.values() * scale
    w = h.variances() * scale**2
    if not (np.isfinite(v).all() and np.isfinite(w).all() and (w >= 0).all()):
        raise ValueError("Nonfinite weight or invalid variance")
    return np.stack([v, w], axis=0)


def reference(base):
    """Independent rate and bin-by-bin checks. Dec 12 MC was scaled to 1/fb."""
    store = {}
    files = []
    for sign in SIGNS:
        suffix = "OS" if sign == "OS" else "SSboth"
        filename = (
            PREVIOUS
            / "261214_inSitu_topTheorySysts"
            / f"{PREFIX}topSysts_{suffix}.hdf5"
        )
        files.append(str(filename))
        with h5py.File(filename) as f:
            data = ioutils.pickle_load_h5py(f[DATA])
            lumi = data["lumi"]
            for cat in CATEGORIES:
                h = data["output"][cat].get()
                store[f"{cat}_{sign}_data"] = h.values().copy()
                for axis in h.axes:
                    store[f"{cat}_{axis.name}"] = axis.edges
        for suffix in (["OS"] if sign == "OS" else ["SSplus", "SSminus"]):
            filename = (
                PREVIOUS
                / "261212_inSitu_promptSplit"
                / f"{PREFIX}promptSplit_{suffix}.hdf5"
            )
            files.append(str(filename))
            with h5py.File(filename) as f:
                if DATA in f:
                    raise ValueError("Expected MC with a 1/fb normalization")
                for sample in sorted(set(f) - {"meta_info"}):
                    r = ioutils.pickle_load_h5py(f[sample])
                    if not np.isclose(r["dataset"]["xsec"] * 1000, r["weight_sum"]):
                        raise ValueError(f"Unexpected normalization for {sample}")
                    for cat in CATEGORIES:
                        for tag in ("prompt", "nonprompt"):
                            key = f"{cat}_{sign}_{tag}_{group(sample)}"
                            h = r["output"][f"{cat}_{tag}"].get()
                            store[key] = store.get(key, 0) + weights(h, lumi)
    store["lumi"] = np.array(lumi)
    store["files"] = np.array(files)
    np.savez_compressed(base / "reference.npz", **store)
    rows = []
    for cat in CATEGORIES:
        for sign in SIGNS:
            prefix = f"{cat}_{sign}"
            print(prefix, "data", store[f"{prefix}_data"].sum())
            for tag in ("prompt", "nonprompt"):
                for g in GROUPS:
                    v, w = store[f"{prefix}_{tag}_{g}"].reshape(2, -1).sum(axis=1)
                    rows.append(
                        dict(
                            category=cat,
                            sign=sign,
                            process=g,
                            origin=tag,
                            events=v,
                            mc_error=np.sqrt(w),
                        )
                    )
                    print(f"  {g:14s} {tag:10s} {v:10.2f} ± {np.sqrt(w):7.2f}")
    csv_write(base / "reference.csv", rows)


def compare_files(base, raw):
    """Account for every input, including samples grouped in the reference."""
    expected, actual = Counter(), Counter()
    snapshot = PREVIOUS / "261212_inSitu_promptSplit" / f"{PREFIX}promptSplit_OS.hdf5"
    datafile = PREVIOUS / "261214_inSitu_topTheorySysts" / f"{PREFIX}topSysts_OS.hdf5"
    with h5py.File(snapshot) as hf, h5py.File(datafile) as data:
        for key in sorted(set(hf) - {"meta_info"}):
            expected.update(ioutils.pickle_load_h5py(hf[key])["dataset"]["filepaths"])
        expected.update(ioutils.pickle_load_h5py(data[DATA])["dataset"]["filepaths"])
    for sample, path in raw.items():
        with h5py.File(path) as hf:
            ds = ioutils.pickle_load_h5py(hf[sample])["dataset"]
            actual.update(
                p.replace(
                    str(base / "dy_snapshot"), "/scratch/submit/cms/wmass/NanoAOD"
                )
                for p in ds["filepaths"]
            )
    if actual != expected:
        raise ValueError(
            f"File differences vs reference, missing {list((expected-actual).items())[:3]}, "
            f"extra {list((actual-expected).items())[:3]}"
        )
    print(
        f"Matched all {len(actual)} files in the December reference, including multiplicities",
        flush=True,
    )


def transfer(base):
    """Read the actual nominal SS→OS template from the previous W+Z tensor.

    In failIso and failHLT the previous model kept nonprompt top separately
    in TopVV. Add it back once to compare like with like. No post-fit pulls.
    """
    histfile = PREVIOUS / "261214_inSitu_topTheorySysts" / f"{PREFIX}topSysts_OS.hdf5"
    card = (
        PROJECT
        / "rabbit_results/261214_inSitu_topTheorySysts_WZ"
        / "Combination_ZMassDileptonWMass/Combination.hdf5"
    )
    rows, grids = [], {}
    with h5py.File(card) as f, h5py.File(histfile) as hf:
        top = ioutils.pickle_load_h5py(hf["NonpromptTop"])
        lumi = ioutils.pickle_load_h5py(hf[DATA])["lumi"]
        ktop = lumi * 1000 * top["dataset"]["xsec"] / top["weight_sum"]
        channels = ioutils.pickle_load_h5py(f["meta"])["channel_info"]
        procs = list(f["hprocs"].asstr()[:])
        norm = np.array(f["hnorm"]).reshape(-1, len(procs))
        offset, parts = 0, {}
        for key, v in channels.items():
            shape = tuple(a.size for a in v["axes"])
            stop = offset + np.prod(shape)
            parts[key] = norm[offset:stop, procs.index("Fake")].reshape(shape)
            offset = stop
        assert offset == len(norm)
        for i, cat in enumerate(CATEGORIES, 1):
            os_fake, ss_fake = parts[f"ch{i}"], parts[f"ss_{cat}"]
            os_top = np.zeros_like(os_fake)
            if cat != "failID":
                os_top = top["output"][cat].get().values() * ktop
            grids[cat] = os_top + os_fake
            rows.append(
                dict(
                    category=cat,
                    fake_ss=ss_fake.sum(),
                    ratio=os_fake.sum() / ss_fake.sum(),
                    fake_os=os_fake.sum(),
                    top_np_os=os_top.sum(),
                    total_os=grids[cat].sum(),
                )
            )
            print(rows[-1])
    csv_write(base / "transfer.csv", rows)
    np.savez_compressed(
        base / "transfer.npz", card=str(card), topfile=str(histfile), **grids
    )


def read_raw(files, base, smoke=False, tagged=False):
    """Reduce one sample at a time, retaining sumw2, sign and native probe cells."""
    raw = {}
    meta = {}
    for fpath in files:
        with h5py.File(fpath) as f:
            info = ioutils.pickle_load_h5py(f["meta_info"])
            if not info["args"]["noScaleToData"] or not info["args"]["insituMassStudy"]:
                raise ValueError(
                    f"Expected raw in-situ mass study histograms in {fpath}"
                )
            if (info["args"]["insituMassStudy"] == "tags") != tagged:
                raise ValueError(f"Wrong mass projection in {fpath}")
            meta[str(fpath)] = {k: info[k] for k in ("time", "command", "git_hash")}
            for sample in sorted(set(f) - {"meta_info"}):
                if sample in raw:
                    raise ValueError(f"Duplicate sample {sample}")
                raw[sample] = fpath
            if DATA in f:
                lumi = ioutils.pickle_load_h5py(f[DATA])["lumi"]
    raw_rows, checks = [], []
    truth = {}
    if smoke:
        reference_data = {}
    else:
        grid_dir = base.parent if tagged else base
        compare_files(grid_dir, raw)
        with np.load(grid_dir / "reference.npz") as ref:
            reference_data = dict(ref)
        if not np.isclose(float(reference_data["lumi"]), lumi, atol=1e-7, rtol=0):
            raise ValueError(f"Reference and new luminosities differ, {lumi}")
    for cat in (*CATEGORIES, "nominal"):
        output = {}
        for sample in sorted(raw):
            with h5py.File(raw[sample]) as f:
                r = ioutils.pickle_load_h5py(f[sample])
                ds = r["dataset"]
                name = group(sample)
                h = r["output"][cat].get()
                kind = "data" if ds["is_data"] else "mc"
                tail = ["mll", "sameSign"] + ([] if kind == "data" else ["origin"])
                assert list(h.axes.name[-len(tail) :]) == tail
                axes = list(h.axes.name[: -len(tail)])
                if "axes" in output:
                    assert list(output["axes"]) == axes
                output["axes"] = np.array(axes)
                for axis in h.axes:
                    if axis.name in output:
                        np.testing.assert_allclose(output[axis.name], axis.edges)
                    output[axis.name] = axis.edges
                if kind == "data":
                    output["data"] = h.values().copy()
                    np.testing.assert_array_equal(
                        output["data"], np.rint(output["data"])
                    )
                    np.testing.assert_array_equal(output["data"], h.variances())
                    continue
                scale = (
                    lumi
                    * 1000
                    * ds["xsec"]
                    * r.get("gen_filter_eff", 1.0)
                    / r["weight_sum"]
                )
                moments = weights(h, scale)
                if name == "PhotonInduced":
                    component = "prompt_" + sample[:2]
                    output[component] = output.get(component, 0) + moments[..., 0]
                for i, origin in enumerate(ORIGINS):
                    key = f"{origin}_{name}"
                    if key not in output:
                        output[key] = np.zeros_like(moments[..., i])
                    output[key] += moments[..., i]
                    for j, sign in enumerate(SIGNS):
                        spectrum = (
                            moments[..., j, i]
                            .reshape(2, -1, h.axes["mll"].size)
                            .sum(axis=1)
                        )
                        truth[f"{cat}_{sign}_{origin}_{sample}"] = spectrum
                        v, w = spectrum.sum(axis=1)
                        raw_rows.append(
                            dict(
                                category=cat,
                                sign=sign,
                                sample=sample,
                                group=name,
                                origin=origin,
                                events=v,
                                mc_error=np.sqrt(w),
                                neff=v**2 / w if w else 0.0,
                                files=len(ds["filepaths"]),
                                ngen=r["event_count"],
                                weight_sum=r["weight_sum"],
                                scale=scale,
                            )
                        )
                del moments
        if "data" not in output:
            raise ValueError("Missing SingleMuon data")
        for j, sign in enumerate(SIGNS):
            d = output["data"][..., j].sum(axis=-1)
            prefix = f"{cat}_{sign}"
            print(prefix, d.shape, f"data={d.sum():g}", flush=True)
            if smoke or tagged or cat == "nominal":
                continue
            for axis in axes:
                np.testing.assert_allclose(
                    output[axis], reference_data[f"{cat}_{axis}"]
                )
            np.testing.assert_array_equal(d, reference_data[f"{prefix}_data"])
            for tag in ("prompt", "nonprompt"):
                for g in GROUPS:
                    old = reference_data[f"{prefix}_{tag}_{g}"]
                    origins = (
                        ["prompt"] if tag == "prompt" else ["identified", "unmatched"]
                    )
                    new = sum(output[f"{o}_{g}"][..., j].sum(axis=-1) for o in origins)
                    diff = new - old
                    checks.append(
                        dict(
                            category=cat,
                            sign=sign,
                            group=g,
                            origin=tag,
                            new=new[0].sum(),
                            previous=old[0].sum(),
                            delta=diff[0].sum(),
                            max_abs_cell=np.abs(diff[0]).max(),
                            l1=np.abs(diff[0]).sum(),
                            var_new=new[1].sum(),
                            var_previous=old[1].sum(),
                        )
                    )
        np.savez_compressed(base / f"{cat}.npz", lumi=lumi, **output)
        del output
    np.savez_compressed(base / "truth.npz", **truth)
    csv_write(base / "composition.csv", raw_rows)
    if checks:
        csv_write(base / "checks.csv", checks)
    (base / "production.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--freeze-dy", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tagged", action="store_true")
    parser.add_argument(
        "--tags", nargs="+", default=["data", "z", "otherdy", "ewk", "w", "top", "qcd"]
    )
    args = parser.parse_args()
    if args.tagged:
        args.base = args.base / "tags"
    if args.freeze_dy:
        freeze_dy(args.base)
    elif args.reference:
        reference(args.base)
        transfer(args.base)
    elif args.transfer:
        transfer(args.base)
    elif args.smoke:
        test = args.base / "smoke"
        test.mkdir(exist_ok=True)
        read_raw([args.base / "hist/mz_dilepton_smoke.hdf5"], test, True, args.tagged)
    else:
        read_raw(
            [args.base / f"hist/mz_dilepton_{t}.hdf5" for t in args.tags],
            args.base,
            tagged=args.tagged,
        )
