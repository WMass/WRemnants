"""Resolve the fail categories by probe isolation and associated-photon flag.

Compare mutually exclusive data and prompt templates. Give each subset its own
prompt Z rate in OS. The MC nonprompt mixtures are for injection tests only.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from differential import Joint, np_components
from inputs import FAIL, SIGNS, VARIABLE, Grid, choices
from massfit import MassModel, indices, merge
from prepare import BASE, csv_write
from projection import project
from scan import summarise


def check(base, tag):
    """Match counts and both weight moments after projecting out the new axes."""
    cat = tag.cat
    with np.load(base / f"{cat}.npz") as a, np.load(tag.file) as b:
        coord = [k for k in ("pt", "recoUT_quantile") if k in a["axes"]]
        assert list(b["axes"]) == coord + ["probeIso", "probePhoton"]
        for axis in coord + ["mll", "sameSign"]:
            np.testing.assert_equal(a[axis], b[axis])
        for key in a.files:
            if key != "data" and not key.startswith(
                ("prompt_", "identified_", "unmatched_")
            ):
                continue
            offset = int(key != "data")
            i = tuple(
                k + offset for k, name in enumerate(a["axes"]) if name not in coord
            )
            j = tuple(
                k + offset for k, name in enumerate(b["axes"]) if name not in coord
            )
            x = a[key].sum(axis=i)
            y = b[key].sum(axis=j)
            if key == "data":
                np.testing.assert_array_equal(x, y)
            else:
                np.testing.assert_allclose(
                    x, y, atol=1.0e-7, rtol=1.0e-8, err_msg=cat + " " + key
                )
    with np.load(base / "response.npz") as response:
        iso, photon = flags(tag)
        for isolated in (False, True):
            for bit in (False, True):
                mask = ((iso == 0) == isolated) & (photon == bit)
                keep = ((np.arange(8) < 4) == isolated) & (np.arange(8) % 2 == bit)
                expected = response[cat + "_data"][:, keep].sum(axis=1)
                np.testing.assert_equal(tag.data[mask, :, 0].sum(axis=0), expected)


def flags(tag):
    return tuple(tag.centres[k].astype(int) for k in ("probeIso", "probePhoton"))


def partitions(tag):
    iso, photon = flags(tag)
    # No isolated probe can enter failIso, by definition.
    levels = (1, 2) if tag.cat == "failIso" else (0, 1, 2)
    photon_names = ["noPhoton", "photon"]
    iso_names = ["isolated", "moderate", "high"]
    yield "photon", photon, photon_names
    if tag.cat != "failIso":
        yield "iso", (iso > 0).astype(int), ["isolated", "nonisolated"]
        yield "both", 2 * (iso > 0) + photon, [
            "isolated_" + k for k in photon_names
        ] + ["nonisolated_" + k for k in photon_names]
    yield "fine", 2 * (iso - min(levels)) + photon, [
        iso_names[i] + "_" + k for i in levels for k in photon_names
    ]


def summary_rows(tag, mode, group, names, nps, sign):
    """Per-subset spectra and independent fits. No relation between signs."""
    j = SIGNS.index(sign)
    for i, name in enumerate(names):
        s = tag.spectrum(sign, group == i).rebin(VARIABLE)
        b, v = merge(nps[:, i, :, j], indices(tag.edges, VARIABLE))
        band = (VARIABLE[:-1] >= 75) & (VARIABLE[1:] <= 84)
        kwargs = {}
        for label, mask in (("all", np.ones(len(b), bool)), ("low", band)):
            y = s.data[mask].sum()
            p = s.mc[:, mask].sum()
            kwargs.update(
                {
                    label + "_observed": y,
                    label + "_prompt": p,
                    label + "_z": s.mc[0, mask].sum(),
                    label + "_np_mc": b[mask].sum(),
                    label + "_np_mc_stat": np.sqrt(v[mask].sum()),
                    label + "_remaining": y - p,
                    label + "_remaining_stat": np.sqrt(y + s.var[:, mask].sum()),
                }
            )
        for order in (1, 3):
            model = MassModel(s, order)
            sol = model.fit()
            yield dict(
                category=tag.cat,
                sign=sign,
                grouping=mode,
                selection=name,
                order=order,
                **kwargs,
                **summarise(model, sol),
            )


def closure_data(spectra, tag, nps, target):
    """Rescale the total MC nonprompt yield once. Keep relative populations."""
    result = []
    for s, raw in zip(spectra, nps):
        b = merge(raw, indices(tag.edges, s.edges))
        y = s.mc.sum(axis=0) + b * (target / nps.sum())
        if np.any(y < 0):
            return None
        result.append(replace(s, data=y))
    return result


def fits(tag, mode, group, names, nps, sign, bench):
    raw = [tag.spectrum(sign, group == i) for i in range(len(names))]
    integrated = sum(s.data.sum() for s in raw)
    np.testing.assert_equal(integrated, tag.spectrum(sign).data.sum())
    os = sign == "OS"
    target = bench if os else integrated - sum(s.mc.sum() for s in raw)
    for bins in ("variable", "anchored9"):
        spectra = [s.rebin(choices(s)[bins]) for s in raw]
        mixtures = [("data", spectra)]
        if os and bins == "variable":
            injected = closure_data(spectra, tag, nps[0, :, :, 0], target)
            if injected is None:
                print(
                    tag.cat, mode, "skipping unphysical signed MC mixture", flush=True
                )
            else:
                mixtures.append(("mix", injected))
        for source, samples in mixtures:
            for sharing in ("common", "independent"):
                if bins != "variable" and sharing == "independent":
                    continue
                labels = (
                    [0] * len(samples)
                    if sharing == "common"
                    else list(range(len(samples)))
                )
                for order in (1, 2, 3):
                    m = Joint(samples, labels, order)
                    sol = m.fit()
                    idx = m.yields
                    b = sol.x[idx].sum()
                    cov = sol.cov[np.ix_(idx, idx)]
                    err = np.sqrt(cov.sum()) if not sol.boundary else np.nan
                    yield dict(
                        category=tag.cat,
                        sign=sign,
                        grouping=mode,
                        source=source,
                        binning=bins,
                        sharing=sharing,
                        order=order,
                        observed=integrated,
                        selections=len(samples),
                        yield_np=b,
                        error=err,
                        reference=target,
                        difference=b - target,
                        lowest_count=min(s.data.min() for s in samples),
                        zero=int((sol.x[idx] < 1.0e-6).sum()),
                        dev=2 * sol.nll,
                        ndof=m.ndof,
                        edm=sol.edm,
                        boundary=" ".join(sol.boundary),
                    )


def projection(tag, mode, group, names, nps, bench):
    """Repeat the normalization-only OS residual test within observed flags."""
    spectra = [
        tag.spectrum("OS", group == i).rebin(VARIABLE) for i in range(len(names))
    ]
    data, mc, var = (
        np.stack([getattr(s, k) for s in spectra]) for k in ("data", "mc", "var")
    )
    weights = nps[0, :, :, 0].sum(axis=1)
    if weights.min() < 0:
        raise ValueError("Unphysical integrated subset in the MC mixture")
    assigned = bench * weights / weights.sum()
    band = (VARIABLE[:-1] >= 75) & (VARIABLE[1:] <= 84)
    for i, name in enumerate(names + ["total"]):
        pick = slice(i, i + 1) if i < len(names) else slice(None)
        r, cov, z, _, _ = project(data[pick], mc[pick], var[pick], assigned[pick])
        yield dict(
            category=tag.cat,
            grouping=mode,
            selection=name,
            reference=assigned[pick].sum(),
            observed=data[pick][:, band].sum(),
            z=z[band].sum(),
            other=mc[pick][:, 1:, band].sum(),
            residual=r[band].sum(),
            error=np.sqrt(band @ cov @ band),
        )


def study(base):
    rows, joint, residuals = [], [], []
    with np.load(base / "transfer.npz") as ref:
        for cat in (*FAIL, "nominal"):
            tag = Grid(base / "tags", cat)
            check(base, tag)
            print(cat, "verified all data and MC projections", flush=True)
            if cat == "nominal":
                continue
            bench = ref[cat].sum()
            for mode, group, names in partitions(tag):
                nps = np_components(tag, group, both=True)
                for sign in SIGNS:
                    rows.extend(summary_rows(tag, mode, group, names, nps, sign))
                    joint.extend(fits(tag, mode, group, names, nps, sign, bench))
                residuals.extend(projection(tag, mode, group, names, nps, bench))
                r = residuals[-1]
                print(
                    cat,
                    mode,
                    "75-84 residual",
                    round(r["residual"], 1),
                    "±",
                    round(r["error"], 1),
                    flush=True,
                )
    csv_write(base / "tags.csv", rows)
    csv_write(base / "tag_fits.csv", joint)
    csv_write(base / "tag_projection.csv", residuals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    study(parser.parse_args().base)
