#!/usr/bin/env python3
"""Unit tests for Upsilon-specific isolation SF helpers and production bundle."""

import os
import pickle

import lz4.frame
import numpy as np

from wremnants.production import upsilon_iso_sf
from wremnants.utilities import samples


def test_upsilon_iso_sf_bundle_and_helpers():
    sf_path = upsilon_iso_sf.default_upsilon_iso_sf_file("2016PostVFP")
    assert sf_path is not None and os.path.exists(
        sf_path
    ), f"Missing default Upsilon iso SF file: {sf_path}"

    with lz4.frame.open(sf_path, "rb") as f:
        payload = pickle.load(f)

    n_eigen = payload["n_eigen"]
    assert (
        n_eigen == 30
    ), f"Expected 30 eigenvectors for 2D (eta, pT) decorr fit, got {n_eigen}"
    eigvecs = np.asarray(payload["eigenvectors"], dtype=float)
    assert np.allclose(
        eigvecs.T @ eigvecs, np.eye(n_eigen), atol=1e-10
    ), "Eigenvectors are not orthonormal"
    assert all(
        ev > 0.0 for ev in payload["eigenvalues"]
    ), f"Non-positive eigenvalues: {payload['eigenvalues']}"

    # Verify signed eta axis covers [-2.4, 2.4]
    h_1s = payload["sf_hists"]["Upsilon1S"]
    assert (
        h_1s.axes[0].name == "eta"
    ), f"Expected signed 'eta' axis, got {h_1s.axes[0].name}"
    assert h_1s.axes[0].edges[0] < 0.0 and h_1s.axes[0].edges[-1] > 0.0

    nom_helpers, syst_helpers = upsilon_iso_sf.make_upsilon_iso_sf_helpers(sf_path)
    assert set(nom_helpers.keys()) == set(samples.upsilon_procs)
    assert set(syst_helpers.keys()) == set(samples.upsilon_procs)

    # Check signed-eta lookup, flow clamping, and pass/fail anti-correlation
    for proc in samples.upsilon_procs:
        nom = nom_helpers[proc]
        syst = syst_helpers[proc]
        assert len(syst.tensor_axes) == 2
        assert syst.tensor_axes[0].name == "upsilonIsoEigen"
        assert syst.tensor_axes[0].size == n_eigen
        assert syst.tensor_axes[1].name == "downUpVar"

        found_eta_diff = False
        for pt in [24.0, 27.5, 35.0, 50.0, 70.0]:
            for eta in [-2.5, -2.2, -1.0, 0.3, 1.0, 2.2, 2.5]:
                sf_p = nom(pt, eta, True)
                sf_p_opp = nom(pt, -eta, True)
                sf_f = nom(pt, eta, False)
                if not np.isclose(sf_p, sf_p_opp, rtol=1e-6):
                    found_eta_diff = True
                assert 0.5 < sf_p < 1.1, f"Unexpected SF_pass={sf_p}"
                assert 1.0 < sf_f < 5.0, f"Unexpected SF_fail={sf_f}"

                w0 = 2.5
                raw_p = syst(pt, eta, True, w0)
                raw_f = syst(pt, eta, False, w0)
                t_p = np.array([[raw_p(k, 0), raw_p(k, 1)] for k in range(n_eigen)])
                t_f = np.array([[raw_f(k, 0), raw_f(k, 1)] for k in range(n_eigen)])
                assert t_p.shape == (n_eigen, 2)
                assert t_f.shape == (n_eigen, 2)
                # For every eigenvector, up and down must move passIso and failIso in opposite directions
                for k in range(n_eigen):
                    dp = t_p[k, 1] - t_p[k, 0]
                    df = t_f[k, 1] - t_f[k, 0]
                    assert (
                        dp * df <= 1e-12
                    ), f"Pass/fail not anti-correlated for {proc}, k={k}: dp={dp}, df={df}"
        assert found_eta_diff, f"Signed eta lookup appears folded for {proc}"

    print("PASS: test_upsilon_iso_sf_bundle_and_helpers")


if __name__ == "__main__":
    test_upsilon_iso_sf_bundle_and_helpers()
