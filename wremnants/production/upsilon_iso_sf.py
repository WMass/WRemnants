"""Upsilon-specific conditional isolation scale factors and eigenvector variations."""

import os
import pickle

import hist
import lz4.frame
import ROOT

import narf
from wremnants.utilities import binning, common, samples
from wums import logging

logger = logging.child_logger(__name__)

narf.clingutils.Declare('#include "upsilon_iso_sf.hpp"')

DEFAULT_UPSILON_ISO_SF_FILES = {
    "2016PostVFP": f"{common.data_dir}/muonSF/upsilonIsoSF_2016PostVFP.pkl.lz4",
}


def default_upsilon_iso_sf_file(era):
    path = DEFAULT_UPSILON_ISO_SF_FILES.get(era)
    if path and os.path.exists(path):
        return path
    return None


def make_upsilon_iso_sf_helpers(filename):
    """Load per-state Upsilon isolation SF nominal and eigenvector helpers.

    Returns
    -------
    nom_helpers : dict[str, ROOT.wrem.upsilon_iso_sf_helper]
        Keyed by dataset name (e.g. ``Upsilon1SToMuMu_2016PostVFP``).
    syst_helpers : dict[str, ROOT.wrem.upsilon_iso_sf_syst_helper]
        Same keys; each carries ``.tensor_axes = [upsilonIsoEigen, downUpVar]``.
    """
    with lz4.frame.open(filename, "rb") as f:
        payload = pickle.load(f)

    hists_by_state = payload["sf_hists"]
    n_eigen = int(payload["n_eigen"])

    axis_eigen = hist.axis.Integer(
        0, n_eigen, underflow=False, overflow=False, name="upsilonIsoEigen"
    )
    tensor_axes = [axis_eigen, binning.down_up_axis]

    nom_helpers = {}
    syst_helpers = {}
    for proc in samples.upsilon_procs:
        state = proc.split("ToMuMu")[0]
        if state not in hists_by_state:
            raise KeyError(
                f"State '{state}' (for {proc}) missing from {filename}; "
                f"available: {list(hists_by_state.keys())}"
            )
        bh_sf = hists_by_state[state]
        pyroot_hist = narf.hist_to_pyroot_boost(bh_sf)
        h_type = type(pyroot_hist)
        nom = ROOT.wrem.upsilon_iso_sf_helper[h_type](ROOT.std.move(pyroot_hist))
        syst = ROOT.wrem.upsilon_iso_sf_syst_helper[n_eigen, h_type](nom)
        syst.tensor_axes = tensor_axes
        nom_helpers[proc] = nom
        syst_helpers[proc] = syst

    logger.info(
        f"Loaded Upsilon isolation SF helpers ({n_eigen} eigenvectors) from {filename}"
    )
    return nom_helpers, syst_helpers
