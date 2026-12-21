#!/usr/bin/env python3
"""Systematic SS low-occupancy & eta/uT/pt granularity stability scan on real
CMS Data (simultaneous OS + SS failHLT fit with 1,152 unconstrained effInsituHLT).

Determines how granular SS failHLT can go (6, 8, 12, 16, 24, 48 eta bins;
6 vs 10 uT bins; 9 vs 17 pt bins) before low-occupancy cells destabilize the
AxisExpPolyModel fit (collapsed lnAmpl -> -inf, large sigma(lnAmpl), Hessian
ill-conditioning, or degraded edmval).
"""

import os
import pickle
import sys
import tempfile

import hist
import numpy as np
from scipy import stats

sys.path.insert(0, "/work/submit/david_w/WRemnants/scripts/studies")
from data_failhlt_exppoly_prototype import (
    PT_COARSE_EDGES,
    PT_FINE_EDGES,
    R_OS_SS_NOM,
    UT_6_GROUPS,
    load_inputs,
    make_fitter_options,
    phase_space_volume,
    rebin_4d,
)

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model


def run_one_scan_point(
    inputs, label, ss_eta_factor, ss_pt_edges, ss_ut_groups, order=2
):
    ss_d, _, ax_ss = rebin_4d(
        inputs["ss_data"],
        inputs["ss_data"],
        eta_factor=ss_eta_factor,
        pt_edges_out=ss_pt_edges,
        ut_groups=ss_ut_groups,
    )
    ss_p = {}
    for pname, (v, w) in inputs["ss_procs"].items():
        vr, wr, _ = rebin_4d(
            v,
            w,
            eta_factor=ss_eta_factor,
            pt_edges_out=ss_pt_edges,
            ut_groups=ss_ut_groups,
        )
        ss_p[pname] = (vr, wr)

    os_d, _, ax_os = rebin_4d(
        inputs["os_data"], inputs["os_data"], eta_factor=1, pt_edges_out=PT_FINE_EDGES
    )
    os_p = inputs["os_procs"]

    # Compute SS occupancy statistics (before fit)
    ss_ewk_nom = sum(ss_p[p][0] for p in ["Z", "Top", "W", "Diboson", "PhotonInduced"])
    # Per (eta, uT) cell totals (summed over pt and charge)
    cell_data = ss_d.sum(axis=(1, 3))
    cell_ewk = ss_ewk_nom.sum(axis=(1, 3))
    cell_excess = cell_data - cell_ewk
    occ = {
        "n_cells": int(cell_data.size),
        "n_bins_4d": int(ss_d.size),
        "min_data_cell": float(cell_data.min()),
        "p5_data_cell": float(np.percentile(cell_data, 5)),
        "med_data_cell": float(np.median(cell_data)),
        "min_excess_cell": float(cell_excess.min()),
        "n_nonpos_excess_cells": int(np.sum(cell_excess <= 0.0)),
        "med_data_bin": float(np.median(ss_d)),
        "frac_zero_bins": float(np.mean(ss_d == 0)),
    }

    def _mk_h(arr, axes, var=None):
        if var is None:
            h = hist.Hist(*axes, storage=hist.storage.Double())
            h.values()[...] = arr
            return h
        h = hist.Hist(*axes, storage=hist.storage.Weight())
        h.values()[...] = arr
        h.variances()[...] = np.maximum(var, 0.0)
        return h

    with tempfile.TemporaryDirectory() as outdir:
        writer = tensorwriter.TensorWriter(sparse=True)
        writer.add_channel(ax_ss, "ss_failHLT")
        writer.add_channel(ax_os, "os_failHLT")
        writer.add_data(_mk_h(ss_d, ax_ss), "ss_failHLT")
        writer.add_data(_mk_h(os_d, ax_os), "os_failHLT")

        for pname in ["Z", "Top", "W", "Diboson", "PhotonInduced"]:
            is_sig = pname == "Z"
            writer.add_process(
                _mk_h(ss_p[pname][0], ax_ss, ss_p[pname][1]),
                pname,
                "ss_failHLT",
                signal=is_sig,
            )
            writer.add_process(
                _mk_h(os_p[pname][0], ax_os, os_p[pname][1]),
                pname,
                "os_failHLT",
                signal=is_sig,
            )

        vol_ss = phase_space_volume(ax_ss)
        vol_os = R_OS_SS_NOM * phase_space_volume(ax_os)
        mean_dens = 4000.0 / vol_ss.sum()
        tmpl_ss = vol_ss * mean_dens
        tmpl_os = vol_os * mean_dens
        writer.add_process(
            _mk_h(tmpl_ss, ax_ss, np.zeros_like(tmpl_ss)),
            "FakeQCD",
            "ss_failHLT",
            signal=False,
        )
        writer.add_process(
            _mk_h(tmpl_os, ax_os, np.zeros_like(tmpl_os)),
            "FakeQCD",
            "os_failHLT",
            signal=False,
        )
        writer.add_norm_systematic(
            "CMS_FakeQCD_OSSS_failHLT", "FakeQCD", "os_failHLT", 1.25, constrained=True
        )

        for ch in ["ss_failHLT", "os_failHLT"]:
            writer.add_norm_systematic("CMS_Top", "Top", ch, 1.06, constrained=True)
            writer.add_norm_systematic("CMS_VV", "Diboson", ch, 1.16, constrained=True)
            writer.add_norm_systematic(
                "CMS_Top_failHLT", "Top", ch, 1.50, constrained=True
            )
            writer.add_norm_systematic("CMS_W_failHLT", "W", ch, 1.50, constrained=True)

        ax_hlt = hist.axis.StrCategory(inputs["hlt_labels"], name="insituEffParm")
        h_hlt = hist.Hist(*ax_os, ax_hlt, storage=hist.storage.Double())
        h_hlt.values()[...] = inputs["z_os_hlt_up"]
        writer.add_systematic(
            h_hlt,
            "",
            "Z",
            "os_failHLT",
            mirror=True,
            syst_axes=["insituEffParm"],
            constrained=False,
        )
        writer.write(outfolder=outdir, outfilename="scan")
        indata = inputdata.FitInputData(os.path.join(outdir, "scan.hdf5"))

        order_args = ["recoUT_quantile"] * order
        model = load_model(
            "wremnants.postprocessing.insitu_axes.InsituProbeModel",
            indata,
            "ss_failHLT,os_failHLT",
            "FakeQCD",
            "pt",
            "eta,recoUT_quantile",
            str(order),
            *order_args,
        )
        f = fitter.Fitter(indata, model, make_fitter_options(noBinByBinStat=False))
        f.set_nobs(indata.data_obs)
        f.minimize()
        nll, grad, hess = f.loss_val_grad_hess()
        hess_np = hess.numpy()
        eigvals = np.linalg.eigvalsh(0.5 * (hess_np + hess_np.T))
        n_nonpos_eig = int(np.sum(eigvals <= 0.0))
        min_eig = float(eigvals[0])
        max_eig = float(eigvals[-1])
        cond_h = float(max_eig / max(min_eig, 1e-30)) if min_eig > 0 else float("inf")

        try:
            edmval, cov = f.edmval_cov(grad, hess)
            edmval = float(edmval)
            x_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        except Exception as exc:
            edmval = float("nan")
            x_err = np.full(len(f.x.numpy()), np.nan)
            print(f"  [WARN] edmval_cov failed for {label}: {exc}")

        x_val = f.x.numpy()
        p_names = [p.decode() if isinstance(p, bytes) else str(p) for p in model.params]
        s_names = [s.decode() if isinstance(s, bytes) else str(s) for s in indata.systs]
        all_names = p_names + s_names
        params = {n: (float(v), float(e)) for n, v, e in zip(all_names, x_val, x_err)}

        # Inspect lnAmpl parameters for collapse/degeneracy
        lna_vals = np.array([params[n][0] for n in p_names if n.startswith("lnAmpl_")])
        lna_errs = np.array([params[n][1] for n in p_names if n.startswith("lnAmpl_")])
        n_collapsed = int(
            np.sum((lna_vals < -5.0) | (lna_errs > 5.0) | ~np.isfinite(lna_errs))
        )

        exp_tot = f.expected_yield(profile=True, full=False).numpy()
        n_ss = ss_d.size
        mu_ss = exp_tot[:n_ss].reshape(ss_d.shape)
        exp_by_proc = f._compute_yields(
            inclusive=False, profile=True, full=False
        ).numpy()
        proc_names = [
            p.decode() if isinstance(p, bytes) else str(p) for p in indata.procs
        ]
        iqcd = proc_names.index("FakeQCD")
        qcd_ss_sum = float(exp_by_proc[:n_ss, iqcd].sum())
        qcd_os_sum = float(exp_by_proc[n_ss:, iqcd].sum())

        msk = ss_d > 0
        t = np.zeros_like(ss_d, dtype=np.float64)
        t[msk] = ss_d[msk] * np.log(ss_d[msk] / np.maximum(mu_ss[msk], 1e-30))
        dev_ss = float(2.0 * np.sum(t - (ss_d - mu_ss)))
        ss_ndof = ss_d.size - model.npou

        def _get_hlt(name):
            return params[f"_{name}"] if f"_{name}" in params else params[name]

        hlt_vals = np.array([_get_hlt(n)[0] for n in inputs["hlt_labels"]])
        hlt_errs = np.array([_get_hlt(n)[1] for n in inputs["hlt_labels"]])

        bkg = {
            k: params[k]
            for k in ["CMS_Top_failHLT", "CMS_W_failHLT", "CMS_FakeQCD_OSSS_failHLT"]
        }

        print(
            f"[{label:24s}] cells={occ['n_cells']:3d} (minD={occ['min_data_cell']:4.0f}, p5D={occ['p5_data_cell']:4.0f}, "
            f"negEx={occ['n_nonpos_excess_cells']:2d}, zero4D={100*occ['frac_zero_bins']:4.1f}%) | "
            f"edm={edmval:.2e}, nonposEig={n_nonpos_eig}, minEig={min_eig:.2e} | "
            f"minLnA={lna_vals.min():+.2f}, medSigLnA={np.nanmedian(lna_errs):.2f}, maxSigLnA={np.nanmax(lna_errs):.2f}, "
            f"coll={n_collapsed:2d} | SS dev/ndf={dev_ss:.0f}/{ss_ndof} (p={stats.chi2.sf(dev_ss, max(1,ss_ndof)):.3f}) | "
            f"Top={bkg['CMS_Top_failHLT'][0]:+.2f}±{bkg['CMS_Top_failHLT'][1]:.2f}, "
            f"W={bkg['CMS_W_failHLT'][0]:+.2f}±{bkg['CMS_W_failHLT'][1]:.2f}, "
            f"R={qcd_os_sum/max(qcd_ss_sum,1e-6):.2f}",
            flush=True,
        )

        return {
            "label": label,
            "occ": occ,
            "edmval": edmval,
            "n_nonpos_eig": n_nonpos_eig,
            "min_eig": min_eig,
            "cond_h": cond_h,
            "lna_vals": lna_vals,
            "lna_errs": lna_errs,
            "n_collapsed": n_collapsed,
            "dev_ss": dev_ss,
            "ss_ndof": ss_ndof,
            "qcd_ss_sum": qcd_ss_sum,
            "qcd_os_sum": qcd_os_sum,
            "bkg": bkg,
            "hlt_vals": hlt_vals,
            "hlt_errs": hlt_errs,
        }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part", type=int, default=-1, help="0 or 1 for 2-way split, -1 for all"
    )
    args = parser.parse_args()

    inputs = load_inputs()
    print("=" * 110, flush=True)
    print(
        f"REAL CMS DATA SS failHLT LOW-OCCUPANCY & GRANULARITY STABILITY SCAN (part={args.part})",
        flush=True,
    )
    print("=" * 110, flush=True)

    scan_points = [
        ("6eta,  6uT,  9pt, o2", 8, PT_COARSE_EDGES, UT_6_GROUPS, 2),
        ("8eta,  6uT,  9pt, o2", 6, PT_COARSE_EDGES, UT_6_GROUPS, 2),
        ("12eta, 6uT,  9pt, o2", 4, PT_COARSE_EDGES, UT_6_GROUPS, 2),
        ("16eta, 6uT,  9pt, o2", 3, PT_COARSE_EDGES, UT_6_GROUPS, 2),
        ("24eta, 6uT,  9pt, o2", 2, PT_COARSE_EDGES, UT_6_GROUPS, 2),
        ("8eta,  10uT, 9pt, o2", 6, PT_COARSE_EDGES, None, 2),
        ("8eta,  6uT, 17pt, o2", 6, PT_FINE_EDGES, UT_6_GROUPS, 2),
        ("16eta, 6uT,  9pt, o3", 3, PT_COARSE_EDGES, UT_6_GROUPS, 3),
    ]
    if args.part == 0:
        scan_points = scan_points[:4]
    elif args.part == 1:
        scan_points = scan_points[4:]

    suffix = f"_part{args.part}" if args.part in (0, 1) else ""
    out_pkl = (
        "/home/submit/david_w/.gemini/antigravity-cli/brain/"
        f"4df9df7c-7230-4b02-99ac-d01251da7113/scratch/data_ss_occupancy_scan{suffix}.pkl"
    )

    results = {}
    for lbl, ef, pte, utg, ord_k in scan_points:
        results[lbl] = run_one_scan_point(inputs, lbl, ef, pte, utg, order=ord_k)
        with open(out_pkl, "wb") as f:
            pickle.dump(results, f)

    print(f"\nSaved occupancy stability scan to {out_pkl}", flush=True)


if __name__ == "__main__":
    main()
