"""Build WRemnants by-helicity correction files for Y(1S), Y(2S), Y(3S) from the
simultaneous MuOnia unfolding (excluding the DY 8 < m < 12 GeV channel).

The output files follow the standard WRemnants CentralCorrByHelicityHelper
7D histogram layout:
    (massVgen, absYVgen, ptVgen, chargeVgen, helicity[-1..7], corr[False, True], vars)
where:
- corr = False encodes the isotropic Pythia8 reference (A_UL = 1, A_0 = 2/3, A_1..7 = 0),
- corr = True encodes H_h / sigma_source for h in (UL, 0, 1, 2) and 0 for h in (3..7).

Evaluating CentralCorrByHelicityHelper on an event gives:
    w = (sum_h corr[h] * P_h(cos theta*, phi*)) / (sum_h uncorr[h] * P_h(cos theta*, phi*))
      = (3/4) * (H_UL P_UL + H_0 P_0 + H_1 P_1 + H_2 P_2) / sigma_source,
matching the exact pre-FSR Collins-Soper angular basis of the unfolding.
"""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import hist
import numpy as np

from wremnants.utilities import common
from wums import logging, output_tools

logger = logging.setup_logger(__file__, 3, False)

STATE_LABELS = ("Upsilon1S", "Upsilon2S", "Upsilon3S")
EXPECTED_UNFOLDED_STATES = ("Y1S", "Y2S", "Y3S")
EXPECTED_SOURCE_SAMPLES = (
    "Upsilon1SToMuMu_2016PostVFP",
    "Upsilon2SToMuMu_2016PostVFP",
    "Upsilon3SToMuMu_2016PostVFP",
)
PT_TOP_EDGE_GEV = 13000.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unfolded",
        type=Path,
        default=Path(
            "/work/submit/david_w/WRemnants/.upsilon_barrel/kalman_calibrated/barrel_observed.hdf5"
        ),
        help="Simultaneous MuOnia unfolding HDF5 (Y1S, Y2S, Y3S, DY).",
    )
    parser.add_argument(
        "--sourceReference",
        type=Path,
        default=Path(
            "/work/submit/david_w/WRemnants/wremnants-data/data/reweighting/upsilon_prefsr_2016postVFP.json"
        ),
        help="JSON containing unfiltered Pythia8 MuFilterPt20 reference cross sections and covariance.",
    )
    parser.add_argument(
        "--outpath",
        type=Path,
        default=Path(common.data_dir) / "TheoryCorrections",
        help="Output directory for the *_CorrUpsilon{1,2,3}S.pkl.lz4 files.",
    )
    parser.add_argument(
        "--generator",
        type=str,
        default="upsilonUnfoldedHelicity",
        help="Correction name prefix (must contain 'Helicity' for CentralCorrByHelicityHelper).",
    )
    parser.add_argument(
        "--noCovarianceVars",
        action="store_true",
        help="Store only the nominal variation (omit orthogonal covariance eigenmodes).",
    )
    parser.add_argument(
        "--maxEigenModes",
        type=int,
        default=None,
        help="Optional cap on the number of covariance eigenmodes (sorted by descending eigenvalue).",
    )
    return parser.parse_args()


def check_positive_density(helicities_pb):
    """Verify positive angular density everywhere on the sphere for all states and bins."""
    ul, h0, h1, h2 = np.moveaxis(helicities_pb, -1, 0)
    quad = np.zeros(ul.shape + (3, 3))
    quad[..., 0, 0] = 0.5 * h2
    quad[..., 1, 1] = -0.5 * h2
    quad[..., 2, 2] = ul - 1.5 * h0
    quad[..., 0, 2] = quad[..., 2, 0] = h1
    minimum = 0.75 * (ul + 0.5 * h0 + np.linalg.eigvalsh(quad)[..., 0])
    if np.any(ul <= 0) or np.any(minimum <= 0):
        raise ValueError(
            f"Non-positive unfolded cross section or angular density: "
            f"min(UL)={ul.min():.6g}, min(density)={minimum.min():.6g}"
        )
    return (minimum / ul).min(axis=(1, 2)).tolist()


def build_ratio_covariance(H_upsilon, cov_H, source_pb, cov_source):
    """Linearly propagate unfolded helicity covariance and unfiltered Pythia8 reference
    covariance into r = H / sigma_source across all 3 resonances (324 observables)."""
    n_states, n_pt, n_y, n_hel = H_upsilon.shape
    n_obs = n_states * n_pt * n_y * n_hel
    n_cells = n_states * n_pt * n_y
    if cov_H.shape != (n_obs, n_obs):
        raise ValueError(
            f"Expected {n_obs}x{n_obs} unfolded covariance, got {cov_H.shape}"
        )
    if cov_source.shape != (n_cells, n_cells):
        raise ValueError(
            f"Expected {n_cells}x{n_cells} source covariance, got {cov_source.shape}"
        )

    inv_src = np.repeat((1.0 / source_pb).ravel(), n_hel)
    cov_from_unfolded = cov_H * np.outer(inv_src, inv_src)

    j_src = np.zeros((n_obs, n_cells), dtype=float)
    for cell in range(n_cells):
        s, p, y = np.unravel_index(cell, (n_states, n_pt, n_y))
        j_src[n_hel * cell : n_hel * (cell + 1), cell] = -H_upsilon[s, p, y, :] / (
            source_pb[s, p, y] ** 2
        )
    cov_from_source = j_src @ cov_source @ j_src.T

    cov_total = 0.5 * (cov_from_unfolded + cov_from_source)
    cov_total = cov_total + cov_total.T
    return cov_total, cov_from_unfolded, cov_from_source


def make_state_corr_hist(
    ratio_nom,
    delta_modes,
    pt_edges,
    absy_edges,
    var_names,
):
    """Build the 7D CentralCorrByHelicityHelper histogram for one Upsilon state.

    ratio_nom: shape (n_pt, n_y, 4) -> H_{UL,0,1,2} / sigma_source
    delta_modes: shape (n_modes, n_pt, n_y, 4) -> +1 sigma shifts per eigenmode
    """
    n_pt, n_y, n_hel = ratio_nom.shape
    assert n_hel == 4

    pt_axis_edges = np.array(
        [PT_TOP_EDGE_GEV if not np.isfinite(e) else float(e) for e in pt_edges],
        dtype=float,
    )
    mass_ax = hist.axis.Variable(
        [8.0, 12.0], name="massVgen", underflow=True, overflow=True
    )
    absy_ax = hist.axis.Variable(
        absy_edges, name="absYVgen", underflow=True, overflow=True
    )
    pt_ax = hist.axis.Variable(
        pt_axis_edges, name="ptVgen", underflow=True, overflow=True
    )
    charge_ax = hist.axis.Integer(
        0, 1, name="chargeVgen", underflow=False, overflow=False
    )
    helicity_ax = hist.axis.Integer(
        -1, 8, name="helicity", underflow=False, overflow=False
    )
    corr_ax = hist.axis.Boolean(name="corr")
    vars_ax = hist.axis.StrCategory(var_names, name="vars", overflow=False)

    corrh = hist.Hist(
        mass_ax,
        absy_ax,
        pt_ax,
        charge_ax,
        helicity_ax,
        corr_ax,
        vars_ax,
        storage=hist.storage.Double(),
    )

    # Initialize ALL bins (including underflow and overflow on mass, |Y|, pT) to the
    # isotropic reference (A_UL = 1, A_0 = 2/3, A_1..7 = 0) for both corr=False and
    # corr=True, so out-of-domain or invalid events receive an exact unit weight (1.0)
    # with denominator sum = 4/3 > 0 everywhere on the sphere.
    view = corrh.values(flow=True)
    view[...] = 0.0
    view[..., 0, :, :] = 1.0
    view[..., 1, :, :] = 2.0 / 3.0

    # Transpose ratio_nom from (n_pt, n_y, 4) -> (n_y, n_pt, 4) to match
    # (massVgen, absYVgen, ptVgen, chargeVgen, helicity, corr, vars).
    nom_ypt = np.transpose(ratio_nom, (1, 0, 2))
    # Fill nominal (var index 0) into corr=True (index 1), helicity indices 0..3
    corrh.values(flow=False)[0, :, :, 0, :4, 1, 0] = nom_ypt
    corrh.values(flow=False)[0, :, :, 0, 4:, 1, 0] = 0.0

    # Fill eigenmodes (var indices 1..n_modes)
    for k in range(delta_modes.shape[0]):
        shift_ypt = np.transpose(delta_modes[k], (1, 0, 2))
        corrh.values(flow=False)[0, :, :, 0, :4, 1, k + 1] = nom_ypt + shift_ypt
        corrh.values(flow=False)[0, :, :, 0, 4:, 1, k + 1] = 0.0

    # Extend the open upper pT bin ([48, inf)) into the ptVgen overflow bin so events
    # above PT_TOP_EDGE_GEV (if any) use the same last bin.
    # Flow indices: massVgen in-domain is 1, absYVgen in-domain is 1:1+n_y,
    # ptVgen last in-domain bin is n_pt, ptVgen overflow bin is n_pt + 1.
    view[1, 1 : 1 + n_y, n_pt + 1, 0, :, 1, :] = view[1, 1 : 1 + n_y, n_pt, 0, :, 1, :]

    return corrh


def main():
    args = parse_args()
    if "Helicity" not in args.generator:
        raise ValueError(
            f"--generator must contain 'Helicity' to dispatch CentralCorrByHelicityHelper, got {args.generator!r}"
        )

    with h5py.File(args.unfolded, "r") as fit:
        raw_states = [
            s.decode("utf-8") if isinstance(s, bytes) else str(s)
            for s in fit["states"][:]
        ]
        if tuple(raw_states[:3]) != EXPECTED_UNFOLDED_STATES:
            raise ValueError(
                f"Expected first 3 unfolded states {EXPECTED_UNFOLDED_STATES}, got {raw_states}"
            )
        pt_edges = fit["gen_pt_edges"][:]
        absy_edges = fit["gen_absy_edges"][:]
        H_upsilon = fit["helicity_pb"][:3].astype(float)
        n_obs = H_upsilon.size
        cov_H = fit["helicity_covariance_pb2"][:n_obs, :n_obs].astype(float)

    min_rel_density = check_positive_density(H_upsilon)
    logger.info(
        f"Loaded {args.unfolded} (states={raw_states}, using {raw_states[:3]} only; "
        f"min angular density / isotropic = {[round(x, 4) for x in min_rel_density]})"
    )

    ref_data = json.loads(args.sourceReference.read_text())
    if tuple(ref_data["samples"]) != EXPECTED_SOURCE_SAMPLES:
        raise ValueError(f"Unexpected reference samples: {ref_data['samples']}")
    ref_pt = np.array(
        [np.inf if e is None else float(e) for e in ref_data["pt_edges_GeV"]]
    )
    ref_y = np.asarray(ref_data["abs_y_edges"], dtype=float)
    np.testing.assert_allclose(ref_pt, pt_edges)
    np.testing.assert_allclose(ref_y, absy_edges)

    source_pb = np.asarray(ref_data["unfiltered_source_pb"], dtype=float)
    cov_source = np.asarray(ref_data["source_covariance_pb2"], dtype=float)
    if source_pb.shape != H_upsilon.shape[:3]:
        raise ValueError(
            f"Source shape {source_pb.shape} does not match unfolded shape {H_upsilon.shape[:3]}"
        )

    ratio_nom = H_upsilon / source_pb[..., None]  # (3, n_pt, n_y, 4)

    cov_total, cov_unfolded_part, cov_source_part = build_ratio_covariance(
        H_upsilon, cov_H, source_pb, cov_source
    )
    evals, evecs = np.linalg.eigh(cov_total)
    # Sort largest eigenvalue first
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    if evals.min() < -1e-12 * evals.max():
        raise ValueError(
            f"Non-PSD combined covariance matrix: min eigval = {evals.min()}"
        )
    evals = np.maximum(evals, 0.0)

    if args.noCovarianceVars:
        n_modes = 0
    elif args.maxEigenModes is not None:
        n_modes = min(args.maxEigenModes, len(evals))
    else:
        n_modes = len(evals)

    var_names = ["nominal"] + [f"eigen{k}" for k in range(n_modes)]
    if n_modes > 0:
        # Shape (n_modes, 3, n_pt, n_y, 4)
        deltas_all = (evecs[:, :n_modes] * np.sqrt(evals[:n_modes])[None, :]).T.reshape(
            (n_modes,) + ratio_nom.shape
        )
    else:
        deltas_all = np.zeros((0,) + ratio_nom.shape, dtype=float)

    unfolded_sha256 = hashlib.sha256(args.unfolded.read_bytes()).hexdigest()
    source_sha256 = hashlib.sha256(args.sourceReference.read_bytes()).hexdigest()

    args.outpath.mkdir(parents=True, exist_ok=True)
    corr_hist_name = f"{args.generator.replace('Helicity', '')}_minnlo_coeffs"

    for s_idx, label in enumerate(STATE_LABELS):
        corrh = make_state_corr_hist(
            ratio_nom=ratio_nom[s_idx],
            delta_modes=deltas_all[:, s_idx],
            pt_edges=pt_edges,
            absy_edges=absy_edges,
            var_names=var_names,
        )
        # Store unfolded helicity cross sections and Pythia8 source reference for provenance
        pt_axis_edges = np.array(
            [PT_TOP_EDGE_GEV if not np.isfinite(e) else float(e) for e in pt_edges],
            dtype=float,
        )
        hel_hist = hist.Hist(
            hist.axis.Variable(absy_edges, name="absYVgen"),
            hist.axis.Variable(pt_axis_edges, name="ptVgen"),
            hist.axis.Integer(-1, 3, name="helicity", underflow=False, overflow=False),
            storage=hist.storage.Double(),
        )
        hel_hist.values()[...] = np.transpose(H_upsilon[s_idx], (1, 0, 2))

        src_hist = hist.Hist(
            hist.axis.Variable(absy_edges, name="absYVgen"),
            hist.axis.Variable(pt_axis_edges, name="ptVgen"),
            storage=hist.storage.Double(),
        )
        src_hist.values()[...] = source_pb[s_idx].T

        out_dict = {
            corr_hist_name: corrh,
            "unfolded_helicity_pb": hel_hist,
            "pythia_unfiltered_source_pb": src_hist,
        }
        meta_dict = {
            "state": label,
            "unfolded_file": str(args.unfolded),
            "unfolded_sha256": unfolded_sha256,
            "unfolded_states_in_fit": raw_states,
            "source_reference_file": str(args.sourceReference),
            "source_reference_sha256": source_sha256,
            "pt_edges_GeV": [
                None if not np.isfinite(e) else float(e) for e in pt_edges
            ],
            "abs_y_edges": absy_edges.tolist(),
            "helicity_order": ["UL", "0", "1", "2"],
            "n_eigen_modes": n_modes,
            "min_angular_density_rel_isotropic": min_rel_density[s_idx],
            "eigenvalues_included": evals[:n_modes].tolist(),
        }
        outfile = args.outpath / f"{args.generator}_Corr{label}.pkl.lz4"
        output_tools.write_lz4_pkl_output(
            str(outfile), label, out_dict, common.base_dir, args, meta_dict
        )
        logger.info(
            f"Wrote {outfile} ({corr_hist_name} shape={corrh.shape}, "
            f"sigmaUL_ratio range=[{ratio_nom[s_idx, :, :, 0].min():.3f}, "
            f"{ratio_nom[s_idx, :, :, 0].max():.3f}])"
        )


if __name__ == "__main__":
    main()
