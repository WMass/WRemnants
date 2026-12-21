#!/usr/bin/env python3
"""2D exponential-polynomial AxisExpPolyModel(pt, recoUT_quantile) study
with discrete per-eta-bin amplitudes lnAmpl(eta) (preserving detector jumps).

Modes:
  --mode qcd   : High-stat strictly unweighted QCD MC closure scan
                 (bothID_noTrig_noIso Data-matched 12.3k & full 24.8k,
                 plus bothID_failHLT_noIso with real HLT detector jumps).
  --mode data0 : Real CMS Data simultaneous OS + SS failHLT fits (part 0:
                 16 eta and 24 eta grids with 1,152 unconstrained effInsituHLT).
  --mode data1 : Real CMS Data simultaneous OS + SS failHLT fits (part 1:
                 full 48 eta grid with 1,152 unconstrained effInsituHLT).
"""

import argparse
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
    load_inputs,
)
from data_failhlt_exppoly_prototype import make_fitter_options as make_data_options
from data_failhlt_exppoly_prototype import phase_space_volume, rebin_4d
from qcd_mc_failhlt_exppoly_closure import make_fitter_options as make_qcd_options

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model

UNW_HISTS_PKL = (
    "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/"
    "261211_unweighted_qcd_closure/unweighted_qcd_hists.pkl"
)
SCRATCH = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch"
)


def run_qcd_2d_fit(
    v_ss_4d,
    v_os_4d,
    label,
    ss_eta_factor,
    ss_pt_edges,
    order_spec,
    order_axes=None,
    n_toys=300,
):
    v_ss, _, ax_ss = rebin_4d(
        v_ss_4d, v_ss_4d, eta_factor=ss_eta_factor, pt_edges_out=ss_pt_edges
    )
    v_os, _, ax_os = rebin_4d(
        v_os_4d, v_os_4d, eta_factor=1, pt_edges_out=PT_FINE_EDGES
    )

    r_init = float(v_os.sum() / v_ss.sum())
    vol_ss = phase_space_volume(ax_ss)
    vol_os = r_init * phase_space_volume(ax_os)
    mean_dens = v_ss.sum() / vol_ss.sum()
    tmpl_ss = vol_ss * mean_dens
    tmpl_os = vol_os * mean_dens

    def _h(arr, axes, is_wt=False):
        if is_wt:
            h = hist.Hist(*axes, storage=hist.storage.Weight())
            h.values()[...] = arr
            h.variances()[...] = np.zeros_like(arr)
            return h
        h = hist.Hist(*axes, storage=hist.storage.Double())
        h.values()[...] = arr
        return h

    with tempfile.TemporaryDirectory() as outdir:
        writer = tensorwriter.TensorWriter()
        writer.add_channel(ax_ss, "ss_qcd")
        writer.add_channel(ax_os, "os_qcd")
        writer.add_data(_h(v_ss, ax_ss, False), "ss_qcd")
        writer.add_data(_h(v_os, ax_os, False), "os_qcd")
        writer.add_process(_h(tmpl_ss, ax_ss, True), "FakeQCD", "ss_qcd", signal=False)
        writer.add_process(_h(tmpl_os, ax_os, True), "FakeQCD", "os_qcd", signal=False)
        writer.add_norm_systematic(
            "CMS_FakeQCD_OSSS", "FakeQCD", "os_qcd", 1.25, constrained=True
        )
        writer.write(outfolder=outdir, outfilename="qcd2d")
        indata = inputdata.FitInputData(os.path.join(outdir, "qcd2d.hdf5"))

        o_args = order_axes or ["none"]
        model = load_model(
            "wremnants.postprocessing.insitu_axes.InsituProbeModel",
            indata,
            "ss_qcd,os_qcd",
            "FakeQCD",
            "pt,recoUT_quantile",
            "eta",
            order_spec,
            *o_args,
        )
        f = fitter.Fitter(indata, model, make_qcd_options(noBinByBinStat=True))
        f.set_nobs(indata.data_obs)
        f.minimize()
        nll, grad, hess = f.loss_val_grad_hess()
        edmval, cov = f.edmval_cov(grad, hess)

        exp_flat = f.expected_yield(profile=False, full=False).numpy()
        n_ss = v_ss.size
        mu_ss = exp_flat[:n_ss].reshape(v_ss.shape)
        mu_os = exp_flat[n_ss:].reshape(v_os.shape)

        def _dev(y, m):
            msk = y > 0
            t = np.zeros_like(y, dtype=np.float64)
            t[msk] = y[msk] * np.log(y[msk] / np.maximum(m[msk], 1e-30))
            return float(2.0 * np.sum(t - (y - m)))

        dev_tot = _dev(v_ss, mu_ss) + _dev(v_os, mu_os)
        n_free = model.npou + 1
        rng = np.random.default_rng(42)
        toy_tot = np.array(
            [
                _dev(rng.poisson(mu_ss), mu_ss)
                + _dev(rng.poisson(mu_os), mu_os)
                - n_free
                for _ in range(n_toys)
            ]
        )
        p_4d_toy = float(np.mean(toy_tot >= dev_tot))

        def _gof(y, m, n_eff):
            c2 = float(np.sum((y - m) ** 2 / np.maximum(m, 1e-12)))
            dv = _dev(y, m)
            nd = max(1, y.size - n_eff)
            return {
                "chi2": c2,
                "dev": dv,
                "ndof": nd,
                "p_chi2": float(stats.chi2.sf(c2, nd)),
                "p_dev": float(stats.chi2.sf(dv, nd)),
            }

        n_eta_c = 48 // ss_eta_factor
        # Project to well-populated 2D (10 uT x 9 pt) SS+OS (180 bins) and 1D OS/SS marginals
        v_ss_9, _, _ = (
            rebin_4d(v_ss, v_ss, eta_factor=1, pt_edges_out=PT_COARSE_EDGES)
            if v_ss.shape[1] == 17
            else (v_ss, v_ss, ax_ss)
        )
        m_ss_9, _, _ = (
            rebin_4d(mu_ss, mu_ss, eta_factor=1, pt_edges_out=PT_COARSE_EDGES)
            if mu_ss.shape[1] == 17
            else (mu_ss, mu_ss, ax_ss)
        )
        v_os_9, _, _ = rebin_4d(v_os, v_os, eta_factor=1, pt_edges_out=PT_COARSE_EDGES)
        m_os_9, _, _ = rebin_4d(
            mu_os, mu_os, eta_factor=1, pt_edges_out=PT_COARSE_EDGES
        )

        n_shape = model.n_terms
        gof_utpt9 = _gof(
            np.stack([v_ss_9.sum(axis=(0, 3)), v_os_9.sum(axis=(0, 3))]),
            np.stack([m_ss_9.sum(axis=(0, 3)), m_os_9.sum(axis=(0, 3))]),
            2 + n_shape,
        )
        gof_os_pt17 = _gof(
            v_os.sum(axis=(0, 2, 3)), mu_os.sum(axis=(0, 2, 3)), 1 + model.orders[0]
        )
        gof_os_ut10 = _gof(
            v_os.sum(axis=(0, 1, 3)), mu_os.sum(axis=(0, 1, 3)), 1 + model.orders[1]
        )
        gof_os_eta48 = _gof(
            v_os.sum(axis=(1, 2, 3)), mu_os.sum(axis=(1, 2, 3)), min(47, n_eta_c)
        )
        # 2D (8 eta x 10 uT) OS+SS check for (eta, uT) factorization
        v_eu = (
            v_os.sum(axis=(1, 3))
            + np.repeat(v_ss.sum(axis=(1, 3)), ss_eta_factor, axis=0) / ss_eta_factor
        )
        # Better: check OS alone on (8 eta x 10 uT) = 80 bins
        v_os_eu = v_os.sum(axis=(1, 3)).reshape(8, 6, 10).sum(axis=1)
        m_os_eu = mu_os.sum(axis=(1, 3)).reshape(8, 6, 10).sum(axis=1)
        n_eu_eff = 8 + model.orders[1] + (7 if o_args[0] != "none" else 0)
        gof_os_etaut = _gof(v_os_eu, m_os_eu, n_eu_eff)

        print(
            f"  [{label:34s}] npar={n_free:3d} ({n_eta_c}eta+{n_shape}sh), edm={float(edmval):.1e} | "
            f"4D_toy_p={p_4d_toy:.3f} | "
            f"uT*pt9:{gof_utpt9['chi2']:5.1f}/{gof_utpt9['ndof']:3d}(p={gof_utpt9['p_chi2']:.3f}) | "
            f"OS_pt17:p={gof_os_pt17['p_chi2']:.3f} | "
            f"OS_uT10:{gof_os_ut10['chi2']:4.1f}/{gof_os_ut10['ndof']}(p={gof_os_ut10['p_chi2']:.3f}) | "
            f"OS_eta48:{gof_os_eta48['chi2']:4.1f}/{gof_os_eta48['ndof']:2d}(p={gof_os_eta48['p_chi2']:.3f}) | "
            f"OS_eu80:{gof_os_etaut['chi2']:4.1f}/{gof_os_etaut['ndof']}(p={gof_os_etaut['p_chi2']:.3f})",
            flush=True,
        )
        return {
            "label": label,
            "n_params": n_free,
            "n_eta": n_eta_c,
            "n_shape": n_shape,
            "edmval": float(edmval),
            "dev_tot": dev_tot,
            "p_4d_toy": p_4d_toy,
            "gof": {
                "utpt9": gof_utpt9,
                "os_pt17": gof_os_pt17,
                "os_ut10": gof_os_ut10,
                "os_eta48": gof_os_eta48,
                "os_etaut": gof_os_etaut,
            },
            "v_ss": v_ss,
            "v_os": v_os,
            "mu_ss": mu_ss,
            "mu_os": mu_os,
        }


def run_data_2d_fit(
    inputs, label, ss_eta_factor, ss_pt_edges, order_spec, order_axes=None
):
    ss_d, _, ax_ss = rebin_4d(
        inputs["ss_data"],
        inputs["ss_data"],
        eta_factor=ss_eta_factor,
        pt_edges_out=ss_pt_edges,
    )
    ss_p = {}
    for pname, (v, w) in inputs["ss_procs"].items():
        vr, wr, _ = rebin_4d(v, w, eta_factor=ss_eta_factor, pt_edges_out=ss_pt_edges)
        ss_p[pname] = (vr, wr)
    os_d, _, ax_os = rebin_4d(
        inputs["os_data"], inputs["os_data"], eta_factor=1, pt_edges_out=PT_FINE_EDGES
    )
    os_p = inputs["os_procs"]

    ss_ewk_nom = sum(ss_p[p][0] for p in ["Z", "Top", "W", "Diboson", "PhotonInduced"])
    cell_data = ss_d.sum(axis=(1, 2, 3))
    cell_excess = cell_data - ss_ewk_nom.sum(axis=(1, 2, 3))
    occ = {
        "n_cells": int(cell_data.size),
        "n_bins_4d": int(ss_d.size),
        "min_data_cell": float(cell_data.min()),
        "med_data_cell": float(np.median(cell_data)),
        "min_excess_cell": float(cell_excess.min()),
        "n_nonpos_excess_cells": int(np.sum(cell_excess <= 0.0)),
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
        mean_dens = 4500.0 / vol_ss.sum()
        writer.add_process(
            _mk_h(vol_ss * mean_dens, ax_ss, np.zeros_like(vol_ss)),
            "FakeQCD",
            "ss_failHLT",
            signal=False,
        )
        writer.add_process(
            _mk_h(vol_os * mean_dens, ax_os, np.zeros_like(vol_os)),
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
        writer.write(outfolder=outdir, outfilename="data2d")
        indata = inputdata.FitInputData(os.path.join(outdir, "data2d.hdf5"))

        o_args = order_axes or ["none"]
        model = load_model(
            "wremnants.postprocessing.insitu_axes.InsituProbeModel",
            indata,
            "ss_failHLT,os_failHLT",
            "FakeQCD",
            "pt,recoUT_quantile",
            "eta",
            order_spec,
            *o_args,
        )
        f = fitter.Fitter(indata, model, make_data_options(noBinByBinStat=False))
        f.set_nobs(indata.data_obs)
        f.minimize()
        nll, grad, hess = f.loss_val_grad_hess()
        hess_np = hess.numpy()
        eigvals = np.linalg.eigvalsh(0.5 * (hess_np + hess_np.T))
        n_nonpos_eig = int(np.sum(eigvals <= 0.0))
        min_eig = float(eigvals[0])

        edmval, cov = f.edmval_cov(grad, hess)
        edmval = float(edmval)
        x_val = f.x.numpy()
        x_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        p_names = [p.decode() if isinstance(p, bytes) else str(p) for p in model.params]
        s_names = [s.decode() if isinstance(s, bytes) else str(s) for s in indata.systs]
        params = {
            n: (float(v), float(e)) for n, v, e in zip(p_names + s_names, x_val, x_err)
        }

        lna_vals = np.array([params[n][0] for n in p_names if n.startswith("lnAmpl_")])
        lna_errs = np.array([params[n][1] for n in p_names if n.startswith("lnAmpl_")])
        n_collapsed = int(
            np.sum((lna_vals < -5.0) | (lna_errs > 5.0) | ~np.isfinite(lna_errs))
        )

        exp_tot = f.expected_yield(profile=True, full=False).numpy()
        n_ss = ss_d.size
        mu_ss = exp_tot[:n_ss].reshape(ss_d.shape)
        mu_os = exp_tot[n_ss:].reshape(os_d.shape)
        exp_by_proc = f._compute_yields(
            inclusive=False, profile=True, full=False
        ).numpy()
        proc_names = [
            p.decode() if isinstance(p, bytes) else str(p) for p in indata.procs
        ]
        ss_by_proc = {
            pn: exp_by_proc[:n_ss, ip].reshape(ss_d.shape)
            for ip, pn in enumerate(proc_names)
        }
        os_by_proc = {
            pn: exp_by_proc[n_ss:, ip].reshape(os_d.shape)
            for ip, pn in enumerate(proc_names)
        }

        def _dev(y, m):
            msk = y > 0
            t = np.zeros_like(y, dtype=np.float64)
            t[msk] = y[msk] * np.log(y[msk] / np.maximum(m[msk], 1e-30))
            return float(2.0 * np.sum(t - (y - m)))

        dev_ss = _dev(ss_d, mu_ss)
        dev_os = _dev(os_d, mu_os)
        ss_ndof = ss_d.size - model.npou

        # Projected well-populated SS chi2 checks (exact Poisson scale, no sparse bias!)
        def _c2(y, m, sum_axes):
            yp = y.sum(axis=sum_axes) if sum_axes else y
            mp = m.sum(axis=sum_axes) if sum_axes else m
            return float(np.sum((yp - mp) ** 2 / np.maximum(mp, 1e-12))), yp.size

        c2_pt, n_pt = _c2(ss_d, mu_ss, (0, 2, 3))
        c2_ut, n_ut = _c2(ss_d, mu_ss, (0, 1, 3))
        c2_eta, n_eta = _c2(ss_d, mu_ss, (1, 2, 3))
        c2_q, _ = _c2(ss_d, mu_ss, (0, 1, 2))
        c2_utpt, n_utpt = _c2(ss_d, mu_ss, (0, 3))
        # Also 8eta x 10uT (80 bins) in SS
        y_eu8 = ss_d.sum(axis=(1, 3)).reshape(8, ss_d.shape[0] // 8, 10).sum(axis=1)
        m_eu8 = mu_ss.sum(axis=(1, 3)).reshape(8, ss_d.shape[0] // 8, 10).sum(axis=1)
        c2_eu8 = float(np.sum((y_eu8 - m_eu8) ** 2 / np.maximum(m_eu8, 1e-12)))
        # And 2D (uT, pt9) in SS (90 bins, ~160 events/bin!)
        ss_d9, _, _ = (
            rebin_4d(ss_d, ss_d, eta_factor=1, pt_edges_out=PT_COARSE_EDGES)
            if ss_d.shape[1] == 17
            else (ss_d, ss_d, ax_ss)
        )
        mu_ss9, _, _ = (
            rebin_4d(mu_ss, mu_ss, eta_factor=1, pt_edges_out=PT_COARSE_EDGES)
            if mu_ss.shape[1] == 17
            else (mu_ss, mu_ss, ax_ss)
        )
        c2_utpt9, _ = _c2(ss_d9, mu_ss9, (0, 3))
        nd_utpt9 = 90 - (1 + model.n_terms)
        p_utpt9 = float(stats.chi2.sf(c2_utpt9, max(1, nd_utpt9)))

        def _get_hlt(name):
            return params[f"_{name}"] if f"_{name}" in params else params[name]

        hlt_vals = np.array([_get_hlt(n)[0] for n in inputs["hlt_labels"]])
        hlt_errs = np.array([_get_hlt(n)[1] for n in inputs["hlt_labels"]])
        bkg = {
            k: params[k]
            for k in ["CMS_Top_failHLT", "CMS_W_failHLT", "CMS_FakeQCD_OSSS_failHLT"]
        }
        qcd_ss = float(ss_by_proc["FakeQCD"].sum())
        qcd_os = float(os_by_proc["FakeQCD"].sum())

        print(
            f"[{label:26s}] nqcd={model.npou:3d} (minD={occ['min_data_cell']:3.0f}), edm={edmval:.1e}, "
            f"nonpos={n_nonpos_eig}, maxSigLnA={np.nanmax(lna_errs):.2f} (med={np.nanmedian(lna_errs):.2f}, coll={n_collapsed}) | "
            f"SS 2D(uT,pt9)={c2_utpt9:5.1f}/{nd_utpt9:2d}(p={p_utpt9:.3f}) | "
            f"1D: pt={c2_pt:4.1f}, uT={c2_ut:4.1f}, eta={c2_eta:4.1f}, q={c2_q:3.1f}, eu80={c2_eu8:4.1f} | "
            f"Top={bkg['CMS_Top_failHLT'][0]:+.2f}±{bkg['CMS_Top_failHLT'][1]:.2f}, "
            f"W={bkg['CMS_W_failHLT'][0]:+.2f}±{bkg['CMS_W_failHLT'][1]:.2f}, "
            f"R={qcd_os/max(qcd_ss,1e-6):.2f} (OS={qcd_os:.0f})",
            flush=True,
        )

        return {
            "label": label,
            "n_qcd": model.npou,
            "n_terms": model.n_terms,
            "occ": occ,
            "edmval": edmval,
            "n_nonpos_eig": n_nonpos_eig,
            "min_eig": min_eig,
            "lna_vals": lna_vals,
            "lna_errs": lna_errs,
            "n_collapsed": n_collapsed,
            "dev_ss": dev_ss,
            "dev_os": dev_os,
            "ss_ndof": ss_ndof,
            "ss_chi2": {
                "pt": c2_pt,
                "uT": c2_ut,
                "eta": c2_eta,
                "q": c2_q,
                "utpt": c2_utpt,
                "utpt9": c2_utpt9,
                "nd_utpt9": nd_utpt9,
                "p_utpt9": p_utpt9,
                "eu80": c2_eu8,
            },
            "bkg": bkg,
            "params": params,
            "qcd_ss": qcd_ss,
            "qcd_os": qcd_os,
            "hlt_vals": hlt_vals,
            "hlt_errs": hlt_errs,
            "ss_data": ss_d,
            "os_data": os_d,
            "ss_by_proc": ss_by_proc,
            "os_by_proc": os_by_proc,
            "ss_axes_edges": [np.asarray(a.edges) for a in ax_ss],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["qcd", "data0", "data1"])
    args = parser.parse_args()

    if args.mode == "qcd":
        with open(UNW_HISTS_PKL, "rb") as f:
            hists = pickle.load(f)
        v_os_full = hists["bothID_noTrig_noIso_OS"].values()
        v_ss_full = hists["bothID_noTrig_noIso_SS"].values()
        rng = np.random.default_rng(123)
        v_os_half = rng.binomial(v_os_full.astype(int), 0.50).astype(float)
        v_ss_half = rng.binomial(v_ss_full.astype(int), 0.50).astype(float)

        v_os_hlt = hists["bothID_failHLT_noIso_OS"].values()
        v_ss_hlt = hists["bothID_failHLT_noIso_SS"].values()

        out = {"half": {}, "full": {}, "failHLT_noIso": {}}
        qcd_specs = [
            ("16eta | 2D (2,2)", 3, PT_COARSE_EDGES, "2,2", ["none"]),
            ("16eta | 2D (3,3:4)", 3, PT_COARSE_EDGES, "3,3:4", ["none"]),
            ("16eta | 2D (3,3)", 3, PT_COARSE_EDGES, "3,3", ["none"]),
            ("16eta | 2D (3,4:5)", 3, PT_COARSE_EDGES, "3,4:5", ["none"]),
            ("16eta | 2D (3,4)", 3, PT_COARSE_EDGES, "3,4", ["none"]),
            ("16eta | 2D (4,4:5)", 3, PT_COARSE_EDGES, "4,4:5", ["none"]),
            ("24eta | 2D (3,4:5)", 2, PT_COARSE_EDGES, "3,4:5", ["none"]),
            ("48eta | 2D (2,2)", 1, PT_COARSE_EDGES, "2,2", ["none"]),
            ("48eta | 2D (3,3:4)", 1, PT_COARSE_EDGES, "3,3:4", ["none"]),
            ("48eta | 2D (3,3)", 1, PT_COARSE_EDGES, "3,3", ["none"]),
            ("48eta | 2D (3,4:5)", 1, PT_COARSE_EDGES, "3,4:5", ["none"]),
            ("48eta | 2D (3,4)", 1, PT_COARSE_EDGES, "3,4", ["none"]),
            ("48eta | 2D (4,4:5)", 1, PT_COARSE_EDGES, "4,4:5", ["none"]),
            (
                "16eta | 2D (3,4:5) + Q1(eta)",
                3,
                PT_COARSE_EDGES,
                "3,4:5",
                ["eta", "none"],
            ),
        ]

        print("=" * 115, flush=True)
        print(
            "A1. Data-matched unweighted QCD MC (bothID_noTrig_noIso 50%: 8,393 OS + 3,873 SS)",
            flush=True,
        )
        print("=" * 115, flush=True)
        for lbl, ef, pte, ospec, oax in qcd_specs:
            out["half"][lbl] = run_qcd_2d_fit(
                v_ss_half, v_os_half, lbl, ef, pte, ospec, oax
            )

        print("\n" + "=" * 115, flush=True)
        print(
            "A2. Full 2x unweighted QCD MC (bothID_noTrig_noIso: 17,038 OS + 7,733 SS)",
            flush=True,
        )
        print("=" * 115, flush=True)
        for lbl, ef, pte, ospec, oax in [
            ("48eta | 2D (2,2)", 1, PT_COARSE_EDGES, "2,2", ["none"]),
            ("48eta | 2D (3,3)", 1, PT_COARSE_EDGES, "3,3", ["none"]),
            ("48eta | 2D (3,4:5)", 1, PT_COARSE_EDGES, "3,4:5", ["none"]),
            ("48eta | 2D (4,4:5)", 1, PT_COARSE_EDGES, "4,4:5", ["none"]),
            ("48eta | 2D (4,4)", 1, PT_COARSE_EDGES, "4,4", ["none"]),
            (
                "16eta | 2D (3,4:5) + Q1(eta)",
                3,
                PT_COARSE_EDGES,
                "3,4:5",
                ["eta", "none"],
            ),
        ]:
            out["full"][lbl] = run_qcd_2d_fit(
                v_ss_full, v_os_full, lbl, ef, pte, ospec, oax
            )

        print("\n" + "=" * 115, flush=True)
        print(
            "A3. Unweighted bothID_failHLT_noIso (1,228 OS + 591 SS, WITH real CMS HLT detector jumps in eta)",
            flush=True,
        )
        print("=" * 115, flush=True)
        for lbl, ef, pte, ospec, oax in [
            ("16eta | 2D (2,2)", 3, PT_COARSE_EDGES, "2,2", ["none"]),
            ("16eta | 2D (3,3)", 3, PT_COARSE_EDGES, "3,3", ["none"]),
            ("48eta | 2D (2,2)", 1, PT_COARSE_EDGES, "2,2", ["none"]),
            ("48eta | 2D (3,3:4)", 1, PT_COARSE_EDGES, "3,3:4", ["none"]),
            ("48eta | 2D (3,3)", 1, PT_COARSE_EDGES, "3,3", ["none"]),
            ("48eta | 2D (3,4:5)", 1, PT_COARSE_EDGES, "3,4:5", ["none"]),
        ]:
            out["failHLT_noIso"][lbl] = run_qcd_2d_fit(
                v_ss_hlt, v_os_hlt, lbl, ef, pte, ospec, oax
            )

        out_pkl = f"{SCRATCH}/exppoly2d_qcd_results.pkl"
        with open(out_pkl, "wb") as f:
            pickle.dump(out, f)
        print(f"\nSaved QCD 2D results to {out_pkl}", flush=True)
        return

    inputs = load_inputs()
    if args.mode == "data0":
        specs = [
            ("16eta, 9pt | 2D (2,2)", 3, PT_COARSE_EDGES, "2,2", ["none"]),
            ("16eta, 9pt | 2D (3,3:4)", 3, PT_COARSE_EDGES, "3,3:4", ["none"]),
            ("16eta, 9pt | 2D (3,3)", 3, PT_COARSE_EDGES, "3,3", ["none"]),
            ("16eta, 9pt | 2D (3,4:5)", 3, PT_COARSE_EDGES, "3,4:5", ["none"]),
            ("24eta, 9pt | 2D (3,3)", 2, PT_COARSE_EDGES, "3,3", ["none"]),
            ("24eta, 9pt | 2D (3,4:5)", 2, PT_COARSE_EDGES, "3,4:5", ["none"]),
        ]
    else:
        specs = [
            ("48eta, 9pt | 2D (2,2)", 1, PT_COARSE_EDGES, "2,2", ["none"]),
            ("48eta, 9pt | 2D (3,3:4)", 1, PT_COARSE_EDGES, "3,3:4", ["none"]),
            ("48eta, 9pt | 2D (3,3)", 1, PT_COARSE_EDGES, "3,3", ["none"]),
            ("48eta, 9pt | 2D (3,4:5)", 1, PT_COARSE_EDGES, "3,4:5", ["none"]),
            ("48eta, 9pt | 2D (3,4)", 1, PT_COARSE_EDGES, "3,4", ["none"]),
            ("48eta,17pt | 2D (3,3)", 1, PT_FINE_EDGES, "3,3", ["none"]),
        ]

    out_pkl = f"{SCRATCH}/exppoly2d_{args.mode}_results.pkl"
    print("=" * 115, flush=True)
    print(
        f"REAL CMS DATA simultaneous OS + SS failHLT 2D exp(poly(pT, uT)) fits ({args.mode})",
        flush=True,
    )
    print("=" * 115, flush=True)
    results = {}
    for lbl, ef, pte, ospec, oax in specs:
        results[lbl] = run_data_2d_fit(inputs, lbl, ef, pte, ospec, oax)
        with open(out_pkl, "wb") as f:
            pickle.dump(results, f)
    print(f"\nSaved {args.mode} results to {out_pkl}", flush=True)


if __name__ == "__main__":
    main()
