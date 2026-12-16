#!/usr/bin/env python3
"""Build production Upsilon isolation SF + orthogonal eigenvector boost histograms
from a converged 2D (eta or |eta|, pT) linear-Chebyshev Rabbit fit bundle.

Output format (``upsilonIsoSF_2016PostVFP.pkl.lz4``):
  {
    "sf_hists": {
      "Upsilon1S": hist.Hist(eta_or_abseta, pt, passIso, var),
      "Upsilon2S": ...,
      "Upsilon3S": ...,
    },
    "n_eigen": int,
    "eigenvalues": list[float],
    "eigenvectors": list[list[float]],
    "param_names": list[str],
    "theta": list[float],
    "cov_theta": list[list[float]],
    "meta": dict,
  }
where ``passIso`` is 0=failIso, 1=passIso and ``var`` is 0=nominal,
1+2*k=eigen k down (-1 sigma), 2+2*k=eigen k up (+1 sigma).
"""

import argparse
import os
import pickle

import hist
import lz4.frame
import numpy as np

UPSILON_STATES = ["Upsilon1S", "Upsilon2S", "Upsilon3S"]


def eval_linear_sf(e_mc, p_val):
    """PR #709 linear-Chebyshev pass and fail SFs conserving pass+fail yield."""
    e_mc = np.clip(e_mc, 1e-4, 0.9995)
    eps_data = np.clip(e_mc * (1.0 + p_val), 1e-4, 0.9995)
    sf_pass = eps_data / e_mc
    sf_fail = (1.0 - eps_data) / (1.0 - e_mc)
    return sf_pass, sf_fail


def build_production_bundle(sf_bundle_path, out_path):
    with lz4.frame.open(sf_bundle_path, "rb") as f:
        bundle = pickle.load(f)

    summary = bundle["summary"]
    if summary["mode"] != "cheb_linear":
        raise ValueError(f"Expected cheb_linear bundle, got mode={summary['mode']}")

    kin_axes = bundle["kin_axes"]
    axis_names = [a.name for a in kin_axes]
    if axis_names not in (["eta", "pt"], ["abseta", "pt"]):
        raise ValueError(
            f"Expected 2D axes ['eta', 'pt'] or ['abseta', 'pt'], got {axis_names}"
        )

    eta_ax_name = axis_names[0]
    eta_axis = hist.axis.Variable(
        kin_axes[0].edges, name=eta_ax_name, underflow=False, overflow=False
    )
    pt_axis = hist.axis.Variable(
        kin_axes[1].edges, name="pt", underflow=False, overflow=False
    )
    iso_axis = hist.axis.Integer(0, 2, name="passIso", underflow=False, overflow=False)

    theta = np.asarray(bundle["theta"], dtype=float)
    cov = np.asarray(bundle["cov_theta"], dtype=float)
    cov = 0.5 * (cov + cov.T)

    # Eigendecomposition sorted descending by eigenvalue
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    n_eigen = len(theta)

    var_axis = hist.axis.Integer(
        0, 1 + 2 * n_eigen, name="var", underflow=False, overflow=False
    )

    cell_coords = bundle["cell_coords"]
    B_state = bundle["B_state"]
    cells = summary["cells"]

    # Reconstruct per-state e_mc from cell rows (fall back to combined eps_mc
    # if not stored per-state)
    sf_hists = {}
    for s_idx, state in enumerate(UPSILON_STATES):
        h = hist.Hist(
            eta_axis, pt_axis, iso_axis, var_axis, storage=hist.storage.Double()
        )
        arr = h.view(flow=False)
        arr[...] = 1.0

        B = np.asarray(B_state[s_idx], dtype=float)
        # Extract per-cell e_mc for this state
        e_mc = np.array(
            [
                c["eps_mc_per_state"][s_idx] if "eps_mc_per_state" in c else c["eps_mc"]
                for c in cells
            ],
            dtype=float,
        )

        p_nom = B @ theta
        sf_p_nom, sf_f_nom = eval_linear_sf(e_mc, p_nom)

        for ic, (ie, ip) in enumerate(cell_coords):
            arr[ie, ip, 0, 0] = sf_f_nom[ic]
            arr[ie, ip, 1, 0] = sf_p_nom[ic]

        for k in range(n_eigen):
            dtheta = np.sqrt(eigvals[k]) * eigvecs[:, k]
            sf_p_dn, sf_f_dn = eval_linear_sf(e_mc, B @ (theta - dtheta))
            sf_p_up, sf_f_up = eval_linear_sf(e_mc, B @ (theta + dtheta))
            for ic, (ie, ip) in enumerate(cell_coords):
                arr[ie, ip, 0, 1 + 2 * k] = sf_f_dn[ic]
                arr[ie, ip, 1, 1 + 2 * k] = sf_p_dn[ic]
                arr[ie, ip, 0, 2 + 2 * k] = sf_f_up[ic]
                arr[ie, ip, 1, 2 + 2 * k] = sf_p_up[ic]

        sf_hists[state] = h

    payload = {
        "sf_hists": sf_hists,
        "n_eigen": n_eigen,
        "eigenvalues": [float(x) for x in eigvals],
        "eigenvectors": eigvecs.tolist(),
        "param_names": list(summary["param_names"]),
        "theta": [float(x) for x in theta],
        "cov_theta": cov.tolist(),
        "meta": {
            "source_bundle": os.path.abspath(sf_bundle_path),
            "tag": summary["tag"],
            "mode": summary["mode"],
            "edmval": summary["edmval"],
            "chi2_sat": summary["chi2_sat"],
            "ndof": summary["ndof"],
            "avg_eps_mc": summary["avg_eps_mc"],
            "avg_eps_data": summary["avg_eps_data"],
            "avg_sf_pass": summary["avg_sf_pass"],
            "avg_sf_fail": summary["avg_sf_fail"],
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with lz4.frame.open(out_path, "wb") as f:
        pickle.dump(payload, f)

    print(f"Wrote production Upsilon iso SF file -> {out_path}")
    print(
        f"  n_eigen={n_eigen}, avg_SF_pass={summary['avg_sf_pass']:.4f}, "
        f"avg_SF_fail={summary['avg_sf_fail']:.4f}"
    )
    for k in range(n_eigen):
        print(f"  eigen {k}: sigma={np.sqrt(eigvals[k]):.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sf_bundle", help="Input sf_2d_*.pkl.lz4 from fit_upsilon_iso_efficiency.py"
    )
    parser.add_argument(
        "-o", "--out", required=True, help="Output upsilonIsoSF_*.pkl.lz4"
    )
    args = parser.parse_args()
    build_production_bundle(args.sf_bundle, args.out)


if __name__ == "__main__":
    main()
