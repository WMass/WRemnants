#!/usr/bin/env python3
"""Unified Nonprompt (Top_np + W_np + Z_np + QCD) analytic 2D (pT, recoUT_quantile)
study on real CMS Data simultaneous OS + SS failHLT.

Removes ALL MC events with nonprompt muons (keeping only bothPrompt MC:
Zmumu_prompt, Ztautau_prompt, Top_prompt, Diboson_prompt, PhotonInduced_prompt)
and models the entire nonprompt background together with AxisExpPolyModel.

Tests:
  - Constant R_OS/SS = 1.626 (+/-25%) vs smooth MC-derived R_OS/SS(pT, uT, q)
    with +/-25% norm + W_np and Top_np/QCD composition shape uncertainties
  - Charge-merged SS (++, -- combined) vs charge-split SS
  - 2D (pT, uT) polynomial orders: (3,4), (3,5), (3,6), (4,5), (4,6)
  - 48 eta vs 24 eta discrete amplitudes (plus 16 eta + Q1(eta) check)
  - Barlow-Beeston lite + gamma vs full + normal-multiplicative
"""

import argparse
import os
import pickle
import sys
import tempfile
import time

import h5py
import hist
import numpy as np
from scipy import stats
from scipy.optimize import minimize

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model
from wums import ioutils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_failhlt_exppoly_prototype import (
    CACHE_PATH,
    PT_COARSE_EDGES,
    PT_FINE_EDGES,
)
from data_failhlt_exppoly_prototype import load_inputs as load_proto_inputs
from data_failhlt_exppoly_prototype import rebin_4d
from failhlt_exppoly2d_study import make_data_options, phase_space_volume

SCRATCH = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch"
)
PROMPT_DIR = "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/261212_inSitu_promptSplit"
QCD_UNW_PKL = (
    "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/"
    "261211_unweighted_qcd_closure/unweighted_qcd_hists.pkl"
)
LUMI_FB = 16.809100
PT_MAP_17_TO_9 = [0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8]

PROMPT_GROUPS = {
    "Z": [
        "Zmumu_2016PostVFP",
        "Zmumu10to50_2016PostVFP",
        "Zmumu2to10_2016PostVFP",
        "Zmumu0p2to2_2016PostVFP",
        "Ztautau_2016PostVFP",
        "Ztautau10to50_2016PostVFP",
    ],
    "Top": ["Top"],
    "Diboson": ["Diboson"],
    "PhotonInduced": [
        "GGToLL_2016PostVFP",
        "GGToMuMuMass5to50_2016PostVFP",
        "QGToDYQTo2Mu_2016PostVFP",
        "QGToWQToMuNu_2016PostVFP",
    ],
}
NP_GROUPS = {
    "Z": PROMPT_GROUPS["Z"],
    "Top": ["Top"],
    "W": ["Wmunu", "Wtaunu"],
}


def load_prompt_split_inputs():
    f_os = h5py.File(
        f"{PROMPT_DIR}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_promptSplit_OS.hdf5",
        "r",
    )
    f_ssp = h5py.File(
        f"{PROMPT_DIR}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_promptSplit_SSplus.hdf5",
        "r",
    )
    f_ssm = h5py.File(
        f"{PROMPT_DIR}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_promptSplit_SSminus.hdf5",
        "r",
    )

    def _sum_group(hf, keys, hname):
        tot = None
        for k in keys:
            if k not in hf:
                continue
            d = ioutils.pickle_load_h5py(hf[k])
            if hname not in d["output"]:
                continue
            h = d["output"][hname].get()
            tot = h if tot is None else (tot + h)
        return np.maximum(tot.values() * LUMI_FB, 0.0), np.maximum(
            tot.variances() * (LUMI_FB**2), 0.0
        )

    os_prompt = {}
    ss_prompt = {}
    for g, ks in PROMPT_GROUPS.items():
        os_prompt[g] = _sum_group(f_os, ks, "failHLT_prompt")
        vp, wp = _sum_group(f_ssp, ks, "failHLT_prompt")
        vm, wm = _sum_group(f_ssm, ks, "failHLT_prompt")
        ss_prompt[g] = (vp + vm, wp + wm)

    np_comps = {}
    for g, ks in NP_GROUPS.items():
        vo, wo = _sum_group(f_os, ks, "failHLT_nonprompt")
        vp, wp = _sum_group(f_ssp, ks, "failHLT_nonprompt")
        vm, wm = _sum_group(f_ssm, ks, "failHLT_nonprompt")
        np_comps[g] = {"os": (vo, wo), "ss": (vp + vm, wp + wm)}

    f_os.close()
    f_ssp.close()
    f_ssm.close()

    with open(CACHE_PATH, "rb") as f:
        dc = pickle.load(f)
    ss_data = dc["ss_all"]["Data"]["failHLT"].values().astype(np.float64)
    os_data = dc["os_qcd"]["Data"]["failHLT"].values().astype(np.float64)

    # Scale high-stat unweighted QCD to match real SS Data excess over MC nonprompt + prompt
    ss_prompt_tot = sum(v[0].sum() for v in ss_prompt.values())
    ss_mc_np_tot = sum(np_comps[g]["ss"][0].sum() for g in ["Top", "W", "Z"])
    qcd_ss_target = max(float(ss_data.sum() - ss_prompt_tot - ss_mc_np_tot), 100.0)
    with open(QCD_UNW_PKL, "rb") as f:
        qh = pickle.load(f)
    q_os = qh["bothID_noTrig_noIso_OS"].values().astype(np.float64)
    q_ss = qh["bothID_noTrig_noIso_SS"].values().astype(np.float64)
    q_scale = qcd_ss_target / q_ss.sum()
    np_comps["QCD"] = {
        "os": (q_os * q_scale, q_os * (q_scale**2)),
        "ss": (q_ss * q_scale, q_ss * (q_scale**2)),
    }
    print(
        f"Loaded promptSplit inputs: SS Data={ss_data.sum():.0f}, SS prompt={ss_prompt_tot:.1f} "
        f"({100*ss_prompt_tot/ss_data.sum():.2f}%), QCD SS target={qcd_ss_target:.0f}",
        flush=True,
    )

    # Reuse exact unconstrained effInsituHLT variations from data_failhlt_exppoly_prototype,
    # rescaled cleanly to Z_prompt (ratio ~0.9995 in OS failHLT).
    proto = load_proto_inputs()
    hlt_labels = proto["hlt_labels"]
    z_proto_nom = proto["os_procs"]["Z"][0]
    ratio_up = np.where(
        z_proto_nom[..., None] > 0.0,
        proto["z_os_hlt_up"] / np.maximum(z_proto_nom[..., None], 1e-30),
        1.0,
    )
    z_os_hlt_up = os_prompt["Z"][0][..., None] * ratio_up

    return {
        "ss_data": ss_data,
        "os_data": os_data,
        "ss_prompt": ss_prompt,
        "os_prompt": os_prompt,
        "np_comps": np_comps,
        "hlt_labels": hlt_labels,
        "z_os_hlt_up": z_os_hlt_up,
    }


def fit_smooth_R_surface(vo, wo, vs, ws, merge_ss_charge=True):
    """Fit smooth log R(pT, uT, q) = poly2D(3,3) + c_q*q to MC OS / (0.5*SS_merged)
    or OS(q) / SS(q), and evaluate on fine (17 pt, 10 uT, 2 q) grid.
    """
    O9 = np.array(
        [
            vo[:, [i for i, m in enumerate(PT_MAP_17_TO_9) if m == b]].sum(axis=(0, 1))
            for b in range(9)
        ]
    )
    OW9 = np.array(
        [
            wo[:, [i for i, m in enumerate(PT_MAP_17_TO_9) if m == b]].sum(axis=(0, 1))
            for b in range(9)
        ]
    )
    if merge_ss_charge:
        S9_m = np.array(
            [
                vs[:, [i for i, m in enumerate(PT_MAP_17_TO_9) if m == b]].sum(
                    axis=(0, 1, 3)
                )
                for b in range(9)
            ]
        )
        SW9_m = np.array(
            [
                ws[:, [i for i, m in enumerate(PT_MAP_17_TO_9) if m == b]].sum(
                    axis=(0, 1, 3)
                )
                for b in range(9)
            ]
        )
        S9 = 0.5 * S9_m[:, :, None]
        SW9 = 0.25 * SW9_m[:, :, None]
    else:
        S9 = np.array(
            [
                vs[:, [i for i, m in enumerate(PT_MAP_17_TO_9) if m == b]].sum(
                    axis=(0, 1)
                )
                for b in range(9)
            ]
        )
        SW9 = np.array(
            [
                ws[:, [i for i, m in enumerate(PT_MAP_17_TO_9) if m == b]].sum(
                    axis=(0, 1)
                )
                for b in range(9)
            ]
        )

    R_obs = O9 / np.maximum(S9, 1e-12)
    R_err = R_obs * np.sqrt(
        OW9 / np.maximum(O9**2, 1e-12) + SW9 / np.maximum(S9**2, 1e-12)
    )

    pt9_c = 0.5 * (PT_COARSE_EDGES[:-1] + PT_COARSE_EDGES[1:])
    pt17_c = 0.5 * (PT_FINE_EDGES[:-1] + PT_FINE_EDGES[1:])
    mu_p, sd_p = pt9_c.mean(), pt9_c.std()
    xp9 = (pt9_c - mu_p) / sd_p
    xp17 = (pt17_c - mu_p) / sd_p
    u = np.arange(10, dtype=np.float64) + 0.5
    xu = (u - u.mean()) / u.std()
    qv = np.array([-1.0, +1.0])

    def _design(xp):
        npt = len(xp)
        cols = []
        for kp in range(4):
            for ku in range(4):
                cols.append(
                    np.broadcast_to(
                        (xp[:, None] ** kp * xu[None, :] ** ku)[:, :, None],
                        (npt, 10, 2),
                    )
                )
        cols.append(np.broadcast_to(qv[None, None, :], (npt, 10, 2)))
        return np.stack([c.ravel() for c in cols], axis=1)

    X9 = _design(xp9)
    X17 = _design(xp17)
    y = R_obs.ravel()
    sig = np.maximum(R_err.ravel(), 1e-6)
    c0 = np.zeros(X9.shape[1])
    c0[0] = np.log(vo.sum() / vs.sum())
    res = minimize(
        lambda c: np.sum(((np.exp(X9 @ c) - y) / sig) ** 2), c0, method="BFGS"
    )
    R_17 = np.exp(X17 @ res.x).reshape(17, 10, 2)
    return R_17, float(res.fun), int(y.size - X9.shape[1])


def build_R_templates(np_comps, merge_ss_charge=True):
    def _comb(fT, fW, fQ):
        vo = (
            fT * np_comps["Top"]["os"][0]
            + fW * np_comps["W"]["os"][0]
            + np_comps["Z"]["os"][0]
            + fQ * np_comps["QCD"]["os"][0]
        )
        wo = (
            (fT**2) * np_comps["Top"]["os"][1]
            + (fW**2) * np_comps["W"]["os"][1]
            + np_comps["Z"]["os"][1]
            + (fQ**2) * np_comps["QCD"]["os"][1]
        )
        vs = (
            fT * np_comps["Top"]["ss"][0]
            + fW * np_comps["W"]["ss"][0]
            + np_comps["Z"]["ss"][0]
            + fQ * np_comps["QCD"]["ss"][0]
        )
        ws = (
            (fT**2) * np_comps["Top"]["ss"][1]
            + (fW**2) * np_comps["W"]["ss"][1]
            + np_comps["Z"]["ss"][1]
            + (fQ**2) * np_comps["QCD"]["ss"][1]
        )
        return vo, wo, vs, ws

    R_nom, c2, ndf = fit_smooth_R_surface(
        *_comb(1.0, 1.0, 1.0), merge_ss_charge=merge_ss_charge
    )
    R_Wup, _, _ = fit_smooth_R_surface(
        *_comb(1.0, 1.5, 1.0), merge_ss_charge=merge_ss_charge
    )
    R_Wdn, _, _ = fit_smooth_R_surface(
        *_comb(1.0, 0.5, 1.0), merge_ss_charge=merge_ss_charge
    )
    # Fixed SS Top/QCD trade-off (Top 0.7 -> QCD +0.3*8567/3770 = 1.68; Top 1.3 -> QCD 0.32)
    R_Qup, _, _ = fit_smooth_R_surface(
        *_comb(0.7, 1.0, 1.68), merge_ss_charge=merge_ss_charge
    )
    R_Qdn, _, _ = fit_smooth_R_surface(
        *_comb(1.3, 1.0, 0.32), merge_ss_charge=merge_ss_charge
    )

    # Shape-only variations (normalize each variation's weighted mean to R_nom's mean so norm stays in CMS_Nonprompt_OSSS_failHLT)
    vo_n, _, vs_n, _ = _comb(1.0, 1.0, 1.0)
    w_os = vo_n.sum(axis=0)  # (17, 10, 2)

    def _norm_shape(R_var):
        mean_ratio = np.sum(w_os * (R_var / R_nom)) / np.sum(w_os)
        return R_var / mean_ratio

    return {
        "R_const": float(vo_n.sum() / vs_n.sum()),
        "R_nom": R_nom,
        "R_Wup": _norm_shape(R_Wup),
        "R_Wdn": _norm_shape(R_Wdn),
        "R_Qup": _norm_shape(R_Qup),
        "R_Qdn": _norm_shape(R_Qdn),
        "fit_chi2": c2,
        "fit_ndf": ndf,
    }


def run_unified_fit(
    inputs,
    label,
    ss_eta_factor=1,
    ss_pt_edges=PT_COARSE_EDGES,
    merge_ss_charge=True,
    order_spec="3,6",
    order_axes=None,
    use_mc_R=True,
    bb_mode="lite",
):
    t0 = time.time()
    ss_d, _, ax_ss = rebin_4d(
        inputs["ss_data"],
        inputs["ss_data"],
        eta_factor=ss_eta_factor,
        pt_edges_out=ss_pt_edges,
        merge_charge=merge_ss_charge,
    )
    ss_p = {}
    for pname, (v, w) in inputs["ss_prompt"].items():
        vr, wr, _ = rebin_4d(
            v,
            w,
            eta_factor=ss_eta_factor,
            pt_edges_out=ss_pt_edges,
            merge_charge=merge_ss_charge,
        )
        ss_p[pname] = (vr, wr)

    os_d, _, ax_os = rebin_4d(
        inputs["os_data"], inputs["os_data"], eta_factor=1, pt_edges_out=PT_FINE_EDGES
    )
    os_p = inputs["os_prompt"]
    r_info = build_R_templates(inputs["np_comps"], merge_ss_charge=merge_ss_charge)

    ss_prompt_nom = sum(ss_p[p][0] for p in ["Z", "Top", "Diboson", "PhotonInduced"])
    cell_data = ss_d.sum(axis=(1, 2, 3))
    cell_excess = cell_data - ss_prompt_nom.sum(axis=(1, 2, 3))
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

        for pname in ["Z", "Top", "Diboson", "PhotonInduced"]:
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

        # Base volume for unified Nonprompt
        # Note: phase_space_volume already divides by charge axis size (1 for merged SS, 2 for split OS),
        # so vol_os_raw.sum() == vol_ss.sum() directly without an extra 0.5 factor.
        vol_ss = phase_space_volume(ax_ss)
        vol_os_raw = phase_space_volume(ax_os)
        if use_mc_R:
            R_4d = r_info["R_nom"][None, :, :, :]  # (1, 17, 10, 2)
        else:
            R_4d = np.full((1, 17, 10, 2), r_info["R_const"], dtype=np.float64)
        vol_os = vol_os_raw * R_4d

        # Sanity check exact ratio when flat density is evaluated
        mean_dens = float(cell_excess.sum()) / vol_ss.sum()
        np_ss_nom = vol_ss * mean_dens
        np_os_nom = vol_os * mean_dens
        ratio_check = np_os_nom.sum() / np_ss_nom.sum()
        assert (
            abs(ratio_check - r_info["R_const"]) / r_info["R_const"] < 0.08
        ), f"Unexpected R ratio_check={ratio_check:.3f} vs R_const={r_info['R_const']:.3f}"

        writer.add_process(
            _mk_h(np_ss_nom, ax_ss, np.zeros_like(np_ss_nom)),
            "Nonprompt",
            "ss_failHLT",
            signal=False,
        )
        writer.add_process(
            _mk_h(np_os_nom, ax_os, np.zeros_like(np_os_nom)),
            "Nonprompt",
            "os_failHLT",
            signal=False,
        )

        # OS/SS transfer uncertainties on Nonprompt in os_failHLT
        writer.add_norm_systematic(
            "CMS_Nonprompt_OSSS_failHLT",
            "Nonprompt",
            "os_failHLT",
            1.25,
            constrained=True,
        )
        if use_mc_R:
            # Asymmetric up/down composition shape uncertainties (W_np x 1.5/0.5 and Top_np/QCD)
            for sname, r_up, r_dn in [
                ("CMS_Nonprompt_OSSS_Wfrac", r_info["R_Wup"], r_info["R_Wdn"]),
                ("CMS_Nonprompt_OSSS_TopQCDfrac", r_info["R_Qup"], r_info["R_Qdn"]),
            ]:
                h_up = _mk_h(np_os_nom * (r_up / r_info["R_nom"])[None, :, :, :], ax_os)
                h_dn = _mk_h(np_os_nom * (r_dn / r_info["R_nom"])[None, :, :, :], ax_os)
                writer.add_systematic(
                    [h_up, h_dn],
                    sname,
                    "Nonprompt",
                    "os_failHLT",
                    mirror=False,
                    symmetrize=None,
                    constrained=True,
                )
            # +/-5% charge-asymmetry shape uncertainty between OS q- and q+
            q_up = np.array([1.05, 0.95])[None, None, None, :]
            q_dn = np.array([0.95, 1.05])[None, None, None, :]
            writer.add_systematic(
                [_mk_h(np_os_nom * q_up, ax_os), _mk_h(np_os_nom * q_dn, ax_os)],
                "CMS_Nonprompt_OSSS_qAsym",
                "Nonprompt",
                "os_failHLT",
                mirror=False,
                symmetrize=None,
                constrained=True,
            )

        # Clean prompt-only MC normalization uncertainties (NO nonprompt Top/W +/-50%!)
        for ch in ["ss_failHLT", "os_failHLT"]:
            writer.add_norm_systematic("CMS_Top", "Top", ch, 1.06, constrained=True)
            writer.add_norm_systematic("CMS_VV", "Diboson", ch, 1.16, constrained=True)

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
        writer.write(outfolder=outdir, outfilename="unified")
        indata = inputdata.FitInputData(os.path.join(outdir, "unified.hdf5"))

        o_args = order_axes or ["none"]
        model = load_model(
            "wremnants.postprocessing.insitu_axes.InsituProbeModel",
            indata,
            "ss_failHLT,os_failHLT",
            "Nonprompt",
            "pt,recoUT_quantile",
            "eta",
            order_spec,
            *o_args,
        )
        opts = make_data_options(noBinByBinStat=False)
        opts.binByBinStatMode = bb_mode
        opts.binByBinStatType = "automatic"
        f = fitter.Fitter(indata, model, opts)
        f.set_nobs(indata.data_obs)
        f.minimize()

        nll, grad, hess = f.loss_val_grad_hess()
        hess_np = hess.numpy()
        eigvals = np.linalg.eigvalsh(0.5 * (hess_np + hess_np.T))
        n_nonpos_eig = int(np.sum(eigvals <= 0.0))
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

        def _c2(y, m, sum_axes):
            yp = y.sum(axis=sum_axes) if sum_axes else y
            mp = m.sum(axis=sum_axes) if sum_axes else m
            return float(np.sum((yp - mp) ** 2 / np.maximum(mp, 1e-12)))

        c2_pt = _c2(ss_d, mu_ss, (0, 2, 3))
        c2_ut = _c2(ss_d, mu_ss, (0, 1, 3))
        c2_eta = _c2(ss_d, mu_ss, (1, 2, 3))
        c2_utpt9 = _c2(ss_d, mu_ss, (0, 3))
        nd_utpt9 = 90 - (1 + model.n_terms)
        p_utpt9 = float(stats.chi2.sf(c2_utpt9, max(1, nd_utpt9)))
        y_eu8 = ss_d.sum(axis=(1, 3)).reshape(8, ss_d.shape[0] // 8, 10).sum(axis=1)
        m_eu8 = mu_ss.sum(axis=(1, 3)).reshape(8, ss_d.shape[0] // 8, 10).sum(axis=1)
        c2_eu8 = float(np.sum((y_eu8 - m_eu8) ** 2 / np.maximum(m_eu8, 1e-12)))

        def _get_hlt(name):
            return params[f"_{name}"] if f"_{name}" in params else params[name]

        hlt_vals = np.array([_get_hlt(n)[0] for n in inputs["hlt_labels"]])
        hlt_errs = np.array([_get_hlt(n)[1] for n in inputs["hlt_labels"]])
        np_ss = float(ss_by_proc["Nonprompt"].sum())
        np_os = float(os_by_proc["Nonprompt"].sum())
        dt = time.time() - t0
        r_pull = params["CMS_Nonprompt_OSSS_failHLT"]
        top_pull = params["CMS_Top"]
        extra_s = ""
        if use_mc_R:
            wf = params["CMS_Nonprompt_OSSS_Wfrac"][0]
            qf = params["CMS_Nonprompt_OSSS_TopQCDfrac"][0]
            qa = params["CMS_Nonprompt_OSSS_qAsym"][0]
            extra_s = f" | Wf={wf:+.2f}, TQf={qf:+.2f}, qA={qa:+.2f}"

        print(
            f"[{label:40s}] ({dt:5.1f}s) npar={model.npou:3d}, edm={edmval:.1e}, nonpos={n_nonpos_eig}, "
            f"maxSigLnA={np.nanmax(lna_errs):.2f} (med={np.nanmedian(lna_errs):.2f}, coll={n_collapsed}) | "
            f"SS 2D={c2_utpt9:5.1f}/{nd_utpt9:2d}(p={p_utpt9:.3f}) | pt={c2_pt:4.1f} uT={c2_ut:4.1f} eta={c2_eta:4.1f} eu80={c2_eu8:5.1f} | "
            f"Top={top_pull[0]:+.2f}±{top_pull[1]:.2f}, R_pull={r_pull[0]:+.2f}±{r_pull[1]:.2f} (R={np_os/np_ss:.2f}, OS={np_os:.0f}){extra_s}",
            flush=True,
        )

        return {
            "label": label,
            "n_par": model.npou,
            "n_terms": model.n_terms,
            "occ": occ,
            "edmval": edmval,
            "n_nonpos_eig": n_nonpos_eig,
            "lna_vals": lna_vals,
            "lna_errs": lna_errs,
            "n_collapsed": n_collapsed,
            "ss_chi2": {
                "pt": c2_pt,
                "uT": c2_ut,
                "eta": c2_eta,
                "utpt9": c2_utpt9,
                "nd_utpt9": nd_utpt9,
                "p_utpt9": p_utpt9,
                "eu80": c2_eu8,
            },
            "params": params,
            "np_ss": np_ss,
            "np_os": np_os,
            "hlt_vals": hlt_vals,
            "hlt_errs": hlt_errs,
            "ss_data": ss_d,
            "os_data": os_d,
            "ss_by_proc": ss_by_proc,
            "os_by_proc": os_by_proc,
            "ss_axes_edges": [ax.edges for ax in ax_ss],
            "r_info": r_info,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=["0", "1"], required=True)
    args = parser.parse_args()
    inputs = load_prompt_split_inputs()

    if args.batch == "0":
        print("=" * 120, flush=True)
        print(
            "BATCH 0: UNIFIED NONPROMPT (prompt-only MC) ORDER SCAN WITH CONSTANT R_OS/SS (charge-merged SS)",
            flush=True,
        )
        print("=" * 120, flush=True)
        specs = [
            (
                "48eta, 1q | 2D (3,4) | const R",
                1,
                PT_COARSE_EDGES,
                True,
                "3,4",
                None,
                False,
                "lite",
            ),
            (
                "48eta, 1q | 2D (3,5) | const R",
                1,
                PT_COARSE_EDGES,
                True,
                "3,5",
                None,
                False,
                "lite",
            ),
            (
                "48eta, 1q | 2D (3,6) | const R",
                1,
                PT_COARSE_EDGES,
                True,
                "3,6",
                None,
                False,
                "lite",
            ),
            (
                "48eta, 1q | 2D (4,5) | const R",
                1,
                PT_COARSE_EDGES,
                True,
                "4,5",
                None,
                False,
                "lite",
            ),
            (
                "48eta, 1q | 2D (4,6) | const R",
                1,
                PT_COARSE_EDGES,
                True,
                "4,6",
                None,
                False,
                "lite",
            ),
            (
                "24eta, 1q | 2D (3,6) | const R",
                2,
                PT_COARSE_EDGES,
                True,
                "3,6",
                None,
                False,
                "lite",
            ),
        ]
        out = {}
        for sp in specs:
            out[sp[0]] = run_unified_fit(inputs, *sp)
        out_path = os.path.join(SCRATCH, "unified_nonprompt_batch0.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(out, f)
        print(f"\nSaved batch0 to {out_path}", flush=True)
    else:
        print("=" * 120, flush=True)
        print(
            "BATCH 1: UNIFIED NONPROMPT WITH MC-DERIVED R(pT,uT,q) + SYSTS, CHARGE-SPLIT, AND BB FULL",
            flush=True,
        )
        print("=" * 120, flush=True)
        specs = [
            (
                "48eta, 1q | 2D (3,5) | MC R(pT,uT,q)",
                1,
                PT_COARSE_EDGES,
                True,
                "3,5",
                None,
                True,
                "lite",
            ),
            (
                "48eta, 1q | 2D (3,6) | MC R(pT,uT,q)",
                1,
                PT_COARSE_EDGES,
                True,
                "3,6",
                None,
                True,
                "lite",
            ),
            (
                "48eta, 1q | 2D (4,6) | MC R(pT,uT,q)",
                1,
                PT_COARSE_EDGES,
                True,
                "4,6",
                None,
                True,
                "lite",
            ),
            (
                "24eta, 1q | 2D (3,6) | MC R(pT,uT,q)",
                2,
                PT_COARSE_EDGES,
                True,
                "3,6",
                None,
                True,
                "lite",
            ),
            (
                "48eta, 2q | 2D (3,6) | MC R(pT,uT,q)",
                1,
                PT_COARSE_EDGES,
                False,
                "3,6",
                None,
                True,
                "lite",
            ),
            (
                "48eta, 1q | 2D (3,6) | MC R | BB full",
                1,
                PT_COARSE_EDGES,
                True,
                "3,6",
                None,
                True,
                "full",
            ),
        ]
        out = {}
        for sp in specs:
            out[sp[0]] = run_unified_fit(inputs, *sp)
        out_path = os.path.join(SCRATCH, "unified_nonprompt_batch1.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(out, f)
        print(f"\nSaved batch1 to {out_path}", flush=True)


if __name__ == "__main__":
    main()
