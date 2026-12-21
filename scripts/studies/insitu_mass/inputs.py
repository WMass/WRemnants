"""Read the prepared arrays. All spectrum methods keep the physical mass axis."""

from functools import cached_property

import numpy as np
from massfit import PROCS, Shape, Spectrum, quantiles

FAIL = ("failIso", "failHLT", "failID")
SIGNS = ("OS", "SS")
# Edges chosen independently of the observed data. The outer panels are
# subdivided even for spectra dominated by a narrow peak.
VARIABLE = np.array(
    [60, 65, 70, 75, 80, 84, 87, 89, 90, 91, 92, 93, 95, 97, 100, 105, 110, 115, 120],
    dtype=float,
)
COARSE = np.array([60, 70, 80, 86, 90, 92, 96, 100, 110, 120], dtype=float)


def choices(s):
    """Use only MC for quantile cuts, or an illustrative fixed SS slope."""
    if s.sign == "OS":
        ref = s.mc.sum(axis=0)
    else:
        ref = Shape(s.edges, 1).evaluate([-0.8])[0]
    return {
        "fine": s.edges,
        "uniform2": np.linspace(60, 120, 31),
        "uniform5": np.linspace(60, 120, 13),
        "uniform10": np.linspace(60, 120, 7),
        "three": np.array([60.0, 80.0, 100.0, 120.0]),
        "variable": VARIABLE,
        "coarse": COARSE,
        "quantile9": quantiles(s.edges, ref, 9),
        "anchored9": quantiles(s.edges, ref, 3, (80, 100)),
        "anchored18": quantiles(s.edges, ref, 6, (80, 100)),
    }


class Grid:
    """One category, flattened across probe cells only. Keep MC signs intact."""

    def __init__(self, base, category):
        self.cat = category
        self.base = base
        self.file = base / f"{category}.npz"
        with np.load(self.file) as f:
            self.edges = f["mll"]
            self.lumi = float(f["lumi"])
            self.axes = {a: f[a] for a in f["axes"]}
            self.data = f["data"].reshape(-1, len(self.edges) - 1, 2)
        self.ncell = len(self.data)

    @cached_property
    def centres(self):
        grids = np.meshgrid(
            *[(a[:-1] + a[1:]) / 2 for a in self.axes.values()], indexing="ij"
        )
        return {name: grid.ravel() for name, grid in zip(self.axes, grids)}

    @cached_property
    def prompt(self):
        # MadGraph/Pythia QCD prompt pairs can overlap with the EW samples.
        # Leave QCD-prompt out of the baseline and keep it for a variation.
        with np.load(self.file) as f:
            mc = []
            for g in PROCS:
                pair = (
                    f[f"prompt_{g}"]
                    if g != "Other"
                    else f["prompt_Ztautau"] + f["prompt_W"]
                )
                mc.append(pair.reshape(2, self.ncell, -1, 2))
            return np.stack(mc, axis=1)

    def origin(self, label, process):
        with np.load(self.file) as f:
            return f[f"{label}_{process}"].reshape(2, self.ncell, -1, 2)

    @cached_property
    def truth(self):
        out = {}
        with np.load(self.file) as f:
            for key in f.files:
                if key.startswith(("identified_", "unmatched_", "prompt_")):
                    out[key] = f[key].reshape(2, self.ncell, -1, 2).sum(axis=1)
        return out

    def np_mc(self, sign, groups=None):
        j = SIGNS.index(sign)
        return sum(
            v[..., j]
            for k, v in self.truth.items()
            if not k.startswith("prompt_")
            and (groups is None or k.split("_")[1] in groups)
        )

    def spectrum(self, sign, select=slice(None)):
        j = SIGNS.index(sign)
        y = self.data[select, :, j].sum(axis=0)
        mc, var = self.prompt[..., j][:, :, select, :].sum(axis=2)
        return Spectrum(self.edges, y, mc, var, sign)
