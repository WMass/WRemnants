#!/usr/bin/env python3
"""Analytic nonprompt background study for failID and failIso on real CMS Data.

Runs simultaneous OS + SS fits with full unconstrained in-situ muon efficiency parameters
active on Z (384 effInsituID for failID; 576 effInsituIso for failIso):
  --category failID  : 48 eta x 17 pt x 2 charge OS; 1D pT AxisExpPolyModel + discrete lnAmpl(eta)
  --category failIso : 48 eta x 17 pt x 7 uT OS (charge-inclusive); 2D (pT, uT) AxisExpPolyModel + lnAmpl(eta)

Compares four nonprompt strategies:
  - no_qcd  : MC-only baseline (Top + W +/-50%, no analytic fake)
  - old1q   : Top + W in MC, analytic FakeQCD (charge-integrated SS)
  - keeptop : Top_prompt (+/-6%) + Top_nonprompt (+/-50%, or constrained +/-15%) in MC;
              W_np + Z_np + QCD in analytic FakeNonTop
  - unified : Prompt-only MC (Z, Top_prompt, Diboson, PhotonInduced);
              ALL nonprompt (Top_np + W_np + Z_np + QCD) in analytic FakeNonPrompt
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
from wremnants.production.muon_efficiencies_insitu import (
    insitu_n_coeff_pt,
    insitu_n_coeff_ut,
    insitu_parameter_labels,
)
from wums import ioutils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_failhlt_exppoly_prototype import (
    CACHE_PATH,
    ITER2_FILE,
    PT_COARSE_EDGES,
    PT_FINE_EDGES,
)
from data_failhlt_exppoly_prototype import make_fitter_options as make_data_options

SCRATCH = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch"
)
PROMPT_DIR = "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/261212_inSitu_promptSplit"
PS_BASE = (
    "mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2_promptSplit"
)
LUMI_FB = 16.809100
PT_MAP_17_TO_9 = [0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8]

GROUPS = {
    "Z": [
        "Zmumu_2016PostVFP",
        "Zmumu10to50_2016PostVFP",
        "Zmumu2to10_2016PostVFP",
        "Zmumu0p2to2_2016PostVFP",
        "Ztautau_2016PostVFP",
        "Ztautau10to50_2016PostVFP",
    ],
    "Top": ["Top"],
    "W": ["Wmunu", "Wtaunu"],
    "Diboson": ["Diboson"],
    "PhotonInduced": [
        "GGToLL_2016PostVFP",
        "GGToMuMuMass5to50_2016PostVFP",
        "QGToDYQTo2Mu_2016PostVFP",
        "QGToWQToMuNu_2016PostVFP",
    ],
    "QCD": ["QCDmuEnrichPt15_2016PostVFP"],
}


def phase_space_volume_nd(axes):
    """Product of bin widths for kinematic axes, and 1/size for charge axis if present."""
    vol = np.ones([a.size for a in axes], dtype=np.float64)
    for i, a in enumerate(axes):
        if a.name == "charge":
            w = np.full(a.size, 1.0 / a.size, dtype=np.float64)
        else:
            w = np.diff(a.edges).astype(np.float64)
        shape = [1] * len(axes)
        shape[i] = a.size
        vol *= w.reshape(shape)
    return vol


def _mk_h(arr, axes, var=None):
    if var is None:
        h = hist.Hist(*axes, storage=hist.storage.Double())
        h.values()[...] = arr
        return h
    h = hist.Hist(*axes, storage=hist.storage.Weight())
    h.values()[...] = arr
    h.variances()[...] = np.maximum(var, 0.0)
    return h


def rebin_failid(vals, vars_, eta_factor=1, pt_edges_out=None, merge_charge=False):
    v = vals.copy()
    w = vars_.copy()
    if eta_factor > 1:
        n_eta = v.shape[0] // eta_factor
        v = v.reshape(n_eta, eta_factor, *v.shape[1:]).sum(axis=1)
        w = w.reshape(n_eta, eta_factor, *w.shape[1:]).sum(axis=1)
    eta_edges = np.linspace(-2.4, 2.4, v.shape[0] + 1)

    if pt_edges_out is not None and len(pt_edges_out) != len(PT_FINE_EDGES):
        idx_map = (
            np.searchsorted(
                pt_edges_out,
                0.5 * (PT_FINE_EDGES[:-1] + PT_FINE_EDGES[1:]),
                side="right",
            )
            - 1
        )
        n_pt = len(pt_edges_out) - 1
        v_new = np.zeros((v.shape[0], n_pt, v.shape[2]), dtype=np.float64)
        w_new = np.zeros_like(v_new)
        for i_in, i_out in enumerate(idx_map):
            v_new[:, i_out] += v[:, i_in]
            w_new[:, i_out] += w[:, i_in]
        v, w = v_new, w_new
        pt_edges = np.asarray(pt_edges_out, dtype=np.float64)
    else:
        pt_edges = PT_FINE_EDGES.copy()

    if merge_charge:
        v = v.sum(axis=2, keepdims=True)
        w = w.sum(axis=2, keepdims=True)
        q_edges = np.array([-2.0, 2.0], dtype=np.float64)
    else:
        q_edges = np.array([-2.0, 0.0, 2.0], dtype=np.float64)

    axes = [
        hist.axis.Variable(eta_edges, name="eta"),
        hist.axis.Variable(pt_edges, name="pt"),
        hist.axis.Variable(q_edges, name="charge"),
    ]
    return v, w, axes


def rebin_failiso(vals, vars_, eta_factor=1, pt_edges_out=None):
    v = vals.copy()
    w = vars_.copy()
    if eta_factor > 1:
        n_eta = v.shape[0] // eta_factor
        v = v.reshape(n_eta, eta_factor, *v.shape[1:]).sum(axis=1)
        w = w.reshape(n_eta, eta_factor, *w.shape[1:]).sum(axis=1)
    eta_edges = np.linspace(-2.4, 2.4, v.shape[0] + 1)

    if pt_edges_out is not None and len(pt_edges_out) != len(PT_FINE_EDGES):
        idx_map = (
            np.searchsorted(
                pt_edges_out,
                0.5 * (PT_FINE_EDGES[:-1] + PT_FINE_EDGES[1:]),
                side="right",
            )
            - 1
        )
        n_pt = len(pt_edges_out) - 1
        v_new = np.zeros((v.shape[0], n_pt, v.shape[2]), dtype=np.float64)
        w_new = np.zeros_like(v_new)
        for i_in, i_out in enumerate(idx_map):
            v_new[:, i_out] += v[:, i_in]
            w_new[:, i_out] += w[:, i_in]
        v, w = v_new, w_new
        pt_edges = np.asarray(pt_edges_out, dtype=np.float64)
    else:
        pt_edges = PT_FINE_EDGES.copy()

    ut_edges = np.linspace(0.0, 1.0, v.shape[2] + 1)
    axes = [
        hist.axis.Variable(eta_edges, name="eta"),
        hist.axis.Variable(pt_edges, name="pt"),
        hist.axis.Variable(ut_edges, name="recoUT_quantile"),
    ]
    return v, w, axes


def load_category_inputs(cat):
    f_os = h5py.File(f"{PROMPT_DIR}/{PS_BASE}_OS.hdf5", "r")
    f_ssp = h5py.File(f"{PROMPT_DIR}/{PS_BASE}_SSplus.hdf5", "r")
    f_ssm = h5py.File(f"{PROMPT_DIR}/{PS_BASE}_SSminus.hdf5", "r")

    def _sum(hf, ks, hname):
        tot = None
        for k in ks:
            if k not in hf:
                continue
            d = ioutils.pickle_load_h5py(hf[k])
            if hname not in d["output"]:
                continue
            h = d["output"][hname].get()
            tot = h if tot is None else (tot + h)
        return (
            np.maximum(tot.values() * LUMI_FB, 0.0),
            np.maximum(tot.variances() * (LUMI_FB**2), 0.0),
        )

    os_all, ss_all, os_prm, ss_prm, os_np, ss_np = {}, {}, {}, {}, {}, {}
    for g, ks in GROUPS.items():
        os_all[g] = _sum(f_os, ks, cat)
        vp, wp = _sum(f_ssp, ks, cat)
        vm, wm = _sum(f_ssm, ks, cat)
        ss_all[g] = (vp + vm, wp + wm)

        os_prm[g] = _sum(f_os, ks, f"{cat}_prompt")
        vp, wp = _sum(f_ssp, ks, f"{cat}_prompt")
        vm, wm = _sum(f_ssm, ks, f"{cat}_prompt")
        ss_prm[g] = (vp + vm, wp + wm)

        os_np[g] = _sum(f_os, ks, f"{cat}_nonprompt")
        vp, wp = _sum(f_ssp, ks, f"{cat}_nonprompt")
        vm, wm = _sum(f_ssm, ks, f"{cat}_nonprompt")
        ss_np[g] = (vp + vm, wp + wm)

    f_os.close()
    f_ssp.close()
    f_ssm.close()

    with open(CACHE_PATH, "rb") as f:
        dc = pickle.load(f)
    ss_data = dc["ss_all"]["Data"][cat].values().astype(np.float64)
    os_data = dc["os_qcd"]["Data"][cat].values().astype(np.float64)

    all_labels = insitu_parameter_labels(
        n_eta=48, n_coeff_pt=insitu_n_coeff_pt, n_coeff_ut=insitu_n_coeff_ut
    )
    if cat == "failID":
        idx_slice = slice(0, 384)
        step_prefix = "effInsituID"
    elif cat == "failIso":
        idx_slice = slice(1536, 2112)
        step_prefix = "effInsituIso"
    else:
        raise ValueError(cat)
    eff_labels = all_labels[idx_slice]
    assert all(lbl.startswith(step_prefix) for lbl in eff_labels), eff_labels[:3]

    with h5py.File(ITER2_FILE, "r") as f:
        zm = ioutils.pickle_load_h5py(f["Zmumu_2016PostVFP"])["output"]
        z_nom = zm[cat].get().values().astype(np.float64)
        z_eff = (
            zm[f"{cat}_muonInsituEff"].get().values()[..., idx_slice].astype(np.float64)
        )
    ratio_up = np.where(
        z_nom[..., None] > 0.0,
        z_eff / np.maximum(z_nom[..., None], 1e-30),
        1.0,
    )

    ss_fixed_kt = ss_all["Top"][0].sum() + sum(
        ss_prm[g][0].sum() for g in ["Z", "Diboson", "PhotonInduced"]
    )
    qcd_target = float(
        ss_data.sum() - ss_fixed_kt - ss_np["W"][0].sum() - ss_np["Z"][0].sum()
    )
    print(
        f"[{cat}] Loaded: OS Data={os_data.sum():.0f}, SS Data={ss_data.sum():.0f}, "
        f"Top_SS={ss_all['Top'][0].sum():.1f}, KT_excess={ss_data.sum()-ss_fixed_kt:.1f} "
        f"(W_np={ss_np['W'][0].sum():.1f}, Z_np={ss_np['Z'][0].sum():.1f}, QCD_target={qcd_target:.1f}), "
        f"n_eff={len(eff_labels)}",
        flush=True,
    )

    return {
        "cat": cat,
        "ss_data": ss_data,
        "os_data": os_data,
        "os_all": os_all,
        "ss_all": ss_all,
        "os_prm": os_prm,
        "ss_prm": ss_prm,
        "os_np": os_np,
        "ss_np": ss_np,
        "qcd_target": qcd_target,
        "eff_labels": eff_labels,
        "ratio_up": ratio_up,
    }


def build_failid_R_templates(inputs, include_top=False):
    """Smooth R(pT, q) for failID nonprompt (either W_np+Z_np+QCD or Top_np+W_np+Z_np+QCD)."""
    q_ss_raw = inputs["ss_np"]["QCD"][0].sum()
    w_ss_tot = inputs["ss_np"]["W"][0].sum()
    t_ss_tot = inputs["ss_np"]["Top"][0].sum()

    def _comb(fW=1.0, fT=1.0):
        delta_ss = (1.0 - fW) * w_ss_tot + (
            (1.0 - fT) * t_ss_tot if include_top else 0.0
        )
        q_target_v = max(inputs["qcd_target"] + delta_ss, 10.0)
        qs = q_target_v / q_ss_raw
        vo = (
            fW * inputs["os_np"]["W"][0]
            + inputs["os_np"]["Z"][0]
            + qs * inputs["os_np"]["QCD"][0]
        )
        wo = (
            (fW**2) * inputs["os_np"]["W"][1]
            + inputs["os_np"]["Z"][1]
            + (qs**2) * inputs["os_np"]["QCD"][1]
        )
        vs = (
            fW * inputs["ss_np"]["W"][0]
            + inputs["ss_np"]["Z"][0]
            + qs * inputs["ss_np"]["QCD"][0]
        )
        ws = (
            (fW**2) * inputs["ss_np"]["W"][1]
            + inputs["ss_np"]["Z"][1]
            + (qs**2) * inputs["ss_np"]["QCD"][1]
        )
        if include_top:
            vo = vo + fT * inputs["os_np"]["Top"][0]
            wo = wo + (fT**2) * inputs["os_np"]["Top"][1]
            vs = vs + fT * inputs["ss_np"]["Top"][0]
            ws = ws + (fT**2) * inputs["ss_np"]["Top"][1]
        return vo, wo, vs, ws

    def _fit_R_ptq(vo, wo, vs, ws):
        pt_groups = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 17)]
        O5 = np.array([vo[:, i0:i1, :].sum(axis=(0, 1)) for i0, i1 in pt_groups])
        OW5 = np.array([wo[:, i0:i1, :].sum(axis=(0, 1)) for i0, i1 in pt_groups])
        S5_m = np.array([vs[:, i0:i1, :].sum() for i0, i1 in pt_groups])
        SW5_m = np.array([ws[:, i0:i1, :].sum() for i0, i1 in pt_groups])
        S5 = 0.5 * S5_m[:, None]
        SW5 = 0.25 * SW5_m[:, None]
        R_obs = O5 / np.maximum(S5, 1e-12)
        R_err = R_obs * np.sqrt(
            OW5 / np.maximum(O5**2, 1e-12) + SW5 / np.maximum(S5**2, 1e-12)
        )

        pt5_c = np.array(
            [0.5 * (PT_FINE_EDGES[i0] + PT_FINE_EDGES[i1]) for i0, i1 in pt_groups]
        )
        pt17_c = 0.5 * (PT_FINE_EDGES[:-1] + PT_FINE_EDGES[1:])
        mu_p, sd_p = pt5_c.mean(), pt5_c.std()
        xp5 = (pt5_c - mu_p) / sd_p
        xp17 = (pt17_c - mu_p) / sd_p
        qv = np.array([-1.0, +1.0])

        def _design(xp):
            npt = len(xp)
            cols = [
                np.ones((npt, 2)),
                np.broadcast_to(xp[:, None], (npt, 2)),
                np.broadcast_to((xp**2)[:, None], (npt, 2)),
                np.broadcast_to(qv[None, :], (npt, 2)),
            ]
            return np.stack([c.ravel() for c in cols], axis=1)

        X5 = _design(xp5)
        X17 = _design(xp17)
        y = R_obs.ravel()
        sig = np.maximum(R_err.ravel(), 1e-6)
        c0 = np.array([np.log(vo.sum() / vs.sum()), 0.0, 0.0, 0.0])
        res = minimize(
            lambda c: np.sum(((np.exp(X5 @ c) - y) / sig) ** 2), c0, method="BFGS"
        )
        return (
            np.exp(X17 @ res.x).reshape(17, 2),
            float(res.fun),
            int(y.size - X5.shape[1]),
        )

    R_nom, c2, ndf = _fit_R_ptq(*_comb(1.0, 1.0))
    R_Wup, _, _ = _fit_R_ptq(*_comb(1.5, 1.0))
    R_Wdn, _, _ = _fit_R_ptq(*_comb(0.5, 1.0))
    vo_n, _, vs_n, _ = _comb(1.0, 1.0)
    w_os = vo_n.sum(axis=0)

    def _norm_shape(Rv):
        return Rv / (np.sum(w_os * (Rv / R_nom)) / np.sum(w_os))

    out = {
        "R_const": float(vo_n.sum() / vs_n.sum()),
        "R_qcd_raw": float(
            inputs["os_np"]["QCD"][0].sum() / inputs["ss_np"]["QCD"][0].sum()
        ),
        "R_nom": R_nom,
        "R_Wup": _norm_shape(R_Wup),
        "R_Wdn": _norm_shape(R_Wdn),
        "fit_chi2": c2,
        "fit_ndf": ndf,
    }
    if include_top:
        R_Tup, _, _ = _fit_R_ptq(*_comb(1.0, 1.5))
        R_Tdn, _, _ = _fit_R_ptq(*_comb(1.0, 0.5))
        out["R_Tup"] = _norm_shape(R_Tup)
        out["R_Tdn"] = _norm_shape(R_Tdn)
    return out


def build_failiso_R_templates(inputs, include_top=False):
    """Smooth R(uT) for failIso nonprompt (KeepTop or Unified)."""
    r_qcd = float(inputs["os_np"]["QCD"][0].sum() / inputs["ss_np"]["QCD"][0].sum())
    vo_wz = inputs["os_np"]["W"][0] + inputs["os_np"]["Z"][0]
    wo_wz = inputs["os_np"]["W"][1] + inputs["os_np"]["Z"][1]
    vs_wz = inputs["ss_np"]["W"][0] + inputs["ss_np"]["Z"][0]
    ws_wz = inputs["ss_np"]["W"][1] + inputs["ss_np"]["Z"][1]

    O_u = vo_wz.sum(axis=(0, 1))
    OW_u = wo_wz.sum(axis=(0, 1))
    S_u = vs_wz.sum(axis=(0, 1))
    SW_u = ws_wz.sum(axis=(0, 1))
    R_wz_obs = O_u / np.maximum(S_u, 1e-12)
    R_wz_err = R_wz_obs * np.sqrt(
        OW_u / np.maximum(O_u**2, 1e-12) + SW_u / np.maximum(S_u**2, 1e-12)
    )
    xu = (np.arange(7, dtype=np.float64) - 3.0) / 2.0
    res_wz = minimize(
        lambda c: np.sum(
            ((np.exp(c[0] + c[1] * xu) - R_wz_obs) / np.maximum(R_wz_err, 1e-6)) ** 2
        ),
        np.array([np.log(vo_wz.sum() / vs_wz.sum()), -0.3]),
        method="BFGS",
    )
    R_wz_smooth = np.exp(res_wz.x[0] + res_wz.x[1] * xu)

    t_os_u = inputs["os_np"]["Top"][0].sum(axis=(0, 1))
    t_ss_u = inputs["ss_np"]["Top"][0].sum(axis=(0, 1))
    r_top_u = t_os_u / np.maximum(t_ss_u, 1e-12)

    ss_prm_all = sum(
        inputs["ss_prm"][g][0] for g in ["Z", "Top", "Diboson", "PhotonInduced"]
    )
    ss_fixed = ss_prm_all if include_top else (ss_prm_all + inputs["ss_np"]["Top"][0])
    ex_u = np.maximum((inputs["ss_data"] - ss_fixed).sum(axis=(0, 1)), 1.0)
    w_u = inputs["ss_np"]["W"][0].sum(axis=(0, 1))
    z_u = inputs["ss_np"]["Z"][0].sum(axis=(0, 1))

    def _comb_u(fW=1.0, fT=1.0):
        wz_u = fW * w_u + z_u
        tu = (fT * t_ss_u) if include_top else np.zeros_like(w_u)
        q_u = np.maximum(ex_u - wz_u - tu, 0.0)
        tot_u = wz_u + tu + q_u
        num = wz_u * R_wz_smooth + (tu * r_top_u if include_top else 0.0) + q_u * r_qcd
        return num / np.maximum(tot_u, 1e-12)

    R_u_nom = _comb_u(1.0, 1.0)
    R_u_Wup = _comb_u(1.5, 1.0)
    R_u_Wdn = _comb_u(0.5, 1.0)

    os_tot = (
        vo_wz.sum()
        + max(inputs["qcd_target"], 1.0) * r_qcd
        + (t_os_u.sum() if include_top else 0.0)
    )
    ss_tot = (
        vs_wz.sum()
        + max(inputs["qcd_target"], 1.0)
        + (t_ss_u.sum() if include_top else 0.0)
    )
    R_const = float(os_tot / ss_tot)

    w_os_u = ex_u * R_u_nom
    R_u_Wup = R_u_Wup / (np.sum(w_os_u * (R_u_Wup / R_u_nom)) / np.sum(w_os_u))
    R_u_Wdn = R_u_Wdn / (np.sum(w_os_u * (R_u_Wdn / R_u_nom)) / np.sum(w_os_u))

    return {
        "R_const": R_const,
        "R_qcd_raw": r_qcd,
        "R_wz_smooth": R_wz_smooth,
        "R_nom": R_u_nom,
        "R_Wup": R_u_Wup,
        "R_Wdn": R_u_Wdn,
        "wz_fit_chi2": float(res_wz.fun),
    }


def run_failid_fit(
    inputs,
    mode,
    label,
    ss_eta_factor=1,
    order_spec="1",
    merge_charge=True,
    use_mc_R=False,
    bb_mode="lite",
    r_unc=1.25,
    top_unc=1.50,
):
    t0 = time.time()
    os_d, _, ax_os = rebin_failid(
        inputs["os_data"], inputs["os_data"], eta_factor=1, merge_charge=False
    )
    ss_d, _, ax_ss = rebin_failid(
        inputs["ss_data"],
        inputs["ss_data"],
        eta_factor=ss_eta_factor,
        merge_charge=merge_charge,
    )

    ss_p, os_p = {}, {}
    if mode in ("no_qcd", "old1q"):
        mc_list = ["Z", "Top", "W", "Diboson", "PhotonInduced"]
        for p in mc_list:
            ss_p[p] = rebin_failid(
                inputs["ss_all"][p][0],
                inputs["ss_all"][p][1],
                eta_factor=ss_eta_factor,
                merge_charge=merge_charge,
            )[:2]
            os_p[p] = inputs["os_all"][p]
        fake_name = "FakeQCD"
        r_info = build_failid_R_templates(inputs, include_top=False)
        r_const = r_info["R_qcd_raw"]
    elif mode == "keeptop":
        mc_list = ["Z", "Top_prompt", "Top_nonprompt", "Diboson", "PhotonInduced"]
        for p in ["Z", "Diboson", "PhotonInduced"]:
            ss_p[p] = rebin_failid(
                inputs["ss_prm"][p][0],
                inputs["ss_prm"][p][1],
                eta_factor=ss_eta_factor,
                merge_charge=merge_charge,
            )[:2]
            os_p[p] = inputs["os_prm"][p]
        ss_p["Top_prompt"] = rebin_failid(
            inputs["ss_prm"]["Top"][0],
            inputs["ss_prm"]["Top"][1],
            eta_factor=ss_eta_factor,
            merge_charge=merge_charge,
        )[:2]
        os_p["Top_prompt"] = inputs["os_prm"]["Top"]
        ss_p["Top_nonprompt"] = rebin_failid(
            inputs["ss_np"]["Top"][0],
            inputs["ss_np"]["Top"][1],
            eta_factor=ss_eta_factor,
            merge_charge=merge_charge,
        )[:2]
        os_p["Top_nonprompt"] = inputs["os_np"]["Top"]
        fake_name = "FakeNonTop"
        r_info = build_failid_R_templates(inputs, include_top=False)
        r_const = r_info["R_const"]
    elif mode == "unified":
        mc_list = ["Z", "Top_prompt", "Diboson", "PhotonInduced"]
        for p in ["Z", "Diboson", "PhotonInduced"]:
            ss_p[p] = rebin_failid(
                inputs["ss_prm"][p][0],
                inputs["ss_prm"][p][1],
                eta_factor=ss_eta_factor,
                merge_charge=merge_charge,
            )[:2]
            os_p[p] = inputs["os_prm"][p]
        ss_p["Top_prompt"] = rebin_failid(
            inputs["ss_prm"]["Top"][0],
            inputs["ss_prm"]["Top"][1],
            eta_factor=ss_eta_factor,
            merge_charge=merge_charge,
        )[:2]
        os_p["Top_prompt"] = inputs["os_prm"]["Top"]
        fake_name = "FakeNonPrompt"
        r_info = build_failid_R_templates(inputs, include_top=True)
        r_const = r_info["R_const"]
    else:
        raise ValueError(mode)

    ss_mc_nom = sum(ss_p[p][0] for p in mc_list)
    cell_axes = (1,) if not merge_charge else (1, 2)
    cell_data = ss_d.sum(axis=cell_axes)
    cell_excess = cell_data - ss_mc_nom.sum(axis=cell_axes)
    occ = {
        "n_cells": int(cell_data.size),
        "min_data_cell": float(cell_data.min()),
        "min_excess_cell": float(cell_excess.min()),
        "n_nonpos_excess_cells": int(np.sum(cell_excess <= 0.0)),
    }

    with tempfile.TemporaryDirectory() as outdir:
        writer = tensorwriter.TensorWriter(sparse=True)
        if mode != "no_qcd":
            writer.add_channel(ax_ss, "ss_failID")
            writer.add_data(_mk_h(ss_d, ax_ss), "ss_failID")
        writer.add_channel(ax_os, "os_failID")
        writer.add_data(_mk_h(os_d, ax_os), "os_failID")

        for p in mc_list:
            is_sig = p == "Z"
            if mode != "no_qcd":
                writer.add_process(
                    _mk_h(ss_p[p][0], ax_ss, ss_p[p][1]), p, "ss_failID", signal=is_sig
                )
            writer.add_process(
                _mk_h(os_p[p][0], ax_os, os_p[p][1]), p, "os_failID", signal=is_sig
            )

        if mode != "no_qcd":
            vol_ss = phase_space_volume_nd(ax_ss)
            vol_os_raw = phase_space_volume_nd(ax_os)
            R_3d = (
                r_info["R_nom"][None, :, :]
                if use_mc_R
                else np.full((1, 17, 2), r_const, dtype=np.float64)
            )
            vol_os = vol_os_raw * R_3d
            mean_dens = max(float(cell_excess.sum()), 100.0) / vol_ss.sum()
            f_ss_nom = vol_ss * mean_dens
            f_os_nom = vol_os * mean_dens
            writer.add_process(
                _mk_h(f_ss_nom, ax_ss, np.zeros_like(f_ss_nom)),
                fake_name,
                "ss_failID",
                signal=False,
            )
            writer.add_process(
                _mk_h(f_os_nom, ax_os, np.zeros_like(f_os_nom)),
                fake_name,
                "os_failID",
                signal=False,
            )
            writer.add_norm_systematic(
                f"CMS_{fake_name}_OSSS_failID",
                fake_name,
                "os_failID",
                r_unc,
                constrained=True,
            )
            if use_mc_R:
                h_up = _mk_h(
                    f_os_nom * (r_info["R_Wup"] / r_info["R_nom"])[None, :, :], ax_os
                )
                h_dn = _mk_h(
                    f_os_nom * (r_info["R_Wdn"] / r_info["R_nom"])[None, :, :], ax_os
                )
                writer.add_systematic(
                    [h_up, h_dn],
                    f"CMS_{fake_name}_OSSS_Wfrac",
                    fake_name,
                    "os_failID",
                    mirror=False,
                    symmetrize=None,
                    constrained=True,
                )
                if "R_Tup" in r_info:
                    ht_up = _mk_h(
                        f_os_nom * (r_info["R_Tup"] / r_info["R_nom"])[None, :, :],
                        ax_os,
                    )
                    ht_dn = _mk_h(
                        f_os_nom * (r_info["R_Tdn"] / r_info["R_nom"])[None, :, :],
                        ax_os,
                    )
                    writer.add_systematic(
                        [ht_up, ht_dn],
                        f"CMS_{fake_name}_OSSS_Topfrac",
                        fake_name,
                        "os_failID",
                        mirror=False,
                        symmetrize=None,
                        constrained=True,
                    )
                q_up = np.array([1.05, 0.95])[None, None, :]
                q_dn = np.array([0.95, 1.05])[None, None, :]
                writer.add_systematic(
                    [_mk_h(f_os_nom * q_up, ax_os), _mk_h(f_os_nom * q_dn, ax_os)],
                    f"CMS_{fake_name}_OSSS_qAsym",
                    fake_name,
                    "os_failID",
                    mirror=False,
                    symmetrize=None,
                    constrained=True,
                )

        ch_list = ["os_failID"] if mode == "no_qcd" else ["ss_failID", "os_failID"]
        for ch in ch_list:
            writer.add_norm_systematic("CMS_VV", "Diboson", ch, 1.16, constrained=True)
            if mode in ("no_qcd", "old1q"):
                writer.add_norm_systematic("CMS_Top", "Top", ch, 1.06, constrained=True)
                writer.add_norm_systematic(
                    "CMS_Top_failID", "Top", ch, top_unc, constrained=True
                )
                writer.add_norm_systematic(
                    "CMS_W_failID", "W", ch, 1.50, constrained=True
                )
            elif mode == "keeptop":
                writer.add_norm_systematic(
                    "CMS_Top", "Top_prompt", ch, 1.06, constrained=True
                )
                writer.add_norm_systematic(
                    "CMS_Top", "Top_nonprompt", ch, 1.06, constrained=True
                )
                writer.add_norm_systematic(
                    "CMS_Top_failID", "Top_nonprompt", ch, top_unc, constrained=True
                )
            else:
                writer.add_norm_systematic(
                    "CMS_Top", "Top_prompt", ch, 1.06, constrained=True
                )

        ax_eff = hist.axis.StrCategory(inputs["eff_labels"], name="insituEffParm")
        h_eff = hist.Hist(*ax_os, ax_eff, storage=hist.storage.Double())
        h_eff.values()[...] = os_p["Z"][0][..., None] * inputs["ratio_up"]
        writer.add_systematic(
            h_eff,
            "",
            "Z",
            "os_failID",
            mirror=True,
            syst_axes=["insituEffParm"],
            constrained=False,
        )

        writer.write(outfolder=outdir, outfilename="fit")
        indata = inputdata.FitInputData(os.path.join(outdir, "fit.hdf5"))

        if mode == "no_qcd":
            model = load_model("Ones", indata)
        else:
            cell_spec = "eta" if merge_charge else "eta,charge"
            model = load_model(
                "wremnants.postprocessing.insitu_axes.InsituProbeModel",
                indata,
                "ss_failID,os_failID",
                fake_name,
                "pt",
                cell_spec,
                order_spec,
                "none",
            )
        opts = make_data_options(noBinByBinStat=False)
        opts.binByBinStatMode = bb_mode
        opts.binByBinStatType = "automatic"
        opts.maxRestarts = 5
        f = fitter.Fitter(indata, model, opts)
        f.set_nobs(indata.data_obs)
        f.minimize()

        nll, grad, hess = f.loss_val_grad_hess()
        hess_np = hess.numpy()
        n_nonpos_eig = int(
            np.sum(np.linalg.eigvalsh(0.5 * (hess_np + hess_np.T)) <= 0.0)
        )
        edmval, cov = f.edmval_cov(grad, hess)
        edmval = float(edmval)

        x_val = f.x.numpy()
        x_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        p_names = [p.decode() if isinstance(p, bytes) else str(p) for p in model.params]
        s_names = [s.decode() if isinstance(s, bytes) else str(s) for s in indata.systs]
        params = {
            n: (float(v), float(e)) for n, v, e in zip(p_names + s_names, x_val, x_err)
        }

        def _get_eff(name):
            return params[f"_{name}"] if f"_{name}" in params else params[name]

        eff_vals = np.array([_get_eff(n)[0] for n in inputs["eff_labels"]])
        eff_errs = np.array([_get_eff(n)[1] for n in inputs["eff_labels"]])

        exp_tot = f.expected_yield(profile=True, full=False).numpy()
        exp_by_proc = f._compute_yields(
            inclusive=False, profile=True, full=False
        ).numpy()
        proc_names = [
            p.decode() if isinstance(p, bytes) else str(p) for p in indata.procs
        ]

        dt = time.time() - t0
        if mode == "no_qcd":
            os_by_proc = {
                pn: exp_by_proc[:, ip].reshape(os_d.shape)
                for ip, pn in enumerate(proc_names)
            }
            top_p = params["CMS_Top_failID"]
            w_p = params["CMS_W_failID"]
            print(
                f"[{label:48s}] ({dt:5.1f}s) edm={edmval:.1e}, nonpos={n_nonpos_eig} | "
                f"Top={top_p[0]:+.2f}±{top_p[1]:.2f}, W={w_p[0]:+.2f}±{w_p[1]:.2f}",
                flush=True,
            )
            return {
                "label": label,
                "mode": mode,
                "edmval": edmval,
                "n_nonpos_eig": n_nonpos_eig,
                "params": params,
                "eff_vals": eff_vals,
                "eff_errs": eff_errs,
                "os_data": os_d,
                "os_by_proc": os_by_proc,
            }

        lna_vals = np.array([params[n][0] for n in p_names if n.startswith("lnAmpl_")])
        lna_errs = np.array([params[n][1] for n in p_names if n.startswith("lnAmpl_")])
        n_collapsed = int(
            np.sum((lna_vals < -5.0) | (lna_errs > 5.0) | ~np.isfinite(lna_errs))
        )

        n_ss = ss_d.size
        mu_ss = exp_tot[:n_ss].reshape(ss_d.shape)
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

        c2_pt = _c2(ss_d, mu_ss, (0, 2))
        nd_pt = 17 - (1 + model.n_terms)
        p_pt = float(stats.chi2.sf(c2_pt, max(1, nd_pt)))
        c2_eta = _c2(ss_d, mu_ss, (1, 2))
        y2d = np.zeros((6, 9))
        m2d = np.zeros((6, 9))
        g_e = ss_d.shape[0] // 6
        for ie in range(6):
            for i_in, i_out in enumerate(PT_MAP_17_TO_9):
                y2d[ie, i_out] += ss_d[ie * g_e : (ie + 1) * g_e, i_in, :].sum()
                m2d[ie, i_out] += mu_ss[ie * g_e : (ie + 1) * g_e, i_in, :].sum()
        c2_2d = float(np.sum((y2d - m2d) ** 2 / np.maximum(m2d, 1e-12)))
        nd_2d = 54 - 6 - model.n_terms
        p_2d = float(stats.chi2.sf(c2_2d, max(1, nd_2d)))

        f_ss = float(ss_by_proc[fake_name].sum())
        f_os = float(os_by_proc[fake_name].sum())
        top_str = (
            f"Top={params['CMS_Top_failID'][0]:+.2f}±{params['CMS_Top_failID'][1]:.2f}, "
            if "CMS_Top_failID" in params
            else "Top=absorbed, "
        )
        r_p = params[f"CMS_{fake_name}_OSSS_failID"]
        w_str = (
            f"W={params['CMS_W_failID'][0]:+.2f}±{params['CMS_W_failID'][1]:.2f}, "
            if mode == "old1q"
            else ""
        )
        wf_str = (
            f" | Wf={params[f'CMS_{fake_name}_OSSS_Wfrac'][0]:+.2f}, qA={params[f'CMS_{fake_name}_OSSS_qAsym'][0]:+.2f}"
            if use_mc_R
            else ""
        )
        print(
            f"[{label:48s}] ({dt:5.1f}s) npar={model.npou:2d}, edm={edmval:.1e}, nonpos={n_nonpos_eig}, "
            f"maxSig={np.nanmax(lna_errs):.2f}(med={np.nanmedian(lna_errs):.2f},coll={n_collapsed}) | "
            f"SS pT={c2_pt:4.1f}/{nd_pt:2d}(p={p_pt:.3f}), 2D={c2_2d:4.1f}/{nd_2d:2d}(p={p_2d:.3f}) | "
            f"{top_str}{w_str}R_p={r_p[0]:+.2f}±{r_p[1]:.2f}(R={f_os/f_ss:.2f},OS={f_os:.0f}){wf_str}",
            flush=True,
        )

        return {
            "label": label,
            "mode": mode,
            "fake_name": fake_name,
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
                "nd_pt": nd_pt,
                "p_pt": p_pt,
                "eta": c2_eta,
                "c2_2d": c2_2d,
                "nd_2d": nd_2d,
                "p_2d": p_2d,
            },
            "params": params,
            "fake_ss": f_ss,
            "fake_os": f_os,
            "eff_vals": eff_vals,
            "eff_errs": eff_errs,
            "ss_data": ss_d,
            "os_data": os_d,
            "ss_by_proc": ss_by_proc,
            "os_by_proc": os_by_proc,
            "ss_axes_edges": [ax.edges for ax in ax_ss],
            "r_info": r_info,
        }


def run_failiso_fit(
    inputs,
    mode,
    label,
    ss_eta_factor=6,
    order_spec="1,2:2",
    use_mc_R=False,
    bb_mode="lite",
    r_unc=1.25,
):
    t0 = time.time()
    os_d, _, ax_os = rebin_failiso(inputs["os_data"], inputs["os_data"], eta_factor=1)
    ss_d, _, ax_ss = rebin_failiso(
        inputs["ss_data"],
        inputs["ss_data"],
        eta_factor=ss_eta_factor,
        pt_edges_out=PT_COARSE_EDGES,
    )

    ss_p, os_p = {}, {}
    if mode in ("no_qcd", "old1q"):
        mc_list = ["Z", "Top", "W", "Diboson", "PhotonInduced"]
        for p in mc_list:
            ss_p[p] = rebin_failiso(
                inputs["ss_all"][p][0],
                inputs["ss_all"][p][1],
                eta_factor=ss_eta_factor,
                pt_edges_out=PT_COARSE_EDGES,
            )[:2]
            os_p[p] = inputs["os_all"][p]
        fake_name = "FakeQCD"
        r_info = build_failiso_R_templates(inputs, include_top=False)
        r_const = r_info["R_qcd_raw"]
    elif mode == "keeptop":
        mc_list = ["Z", "Top_prompt", "Top_nonprompt", "Diboson", "PhotonInduced"]
        for p in ["Z", "Diboson", "PhotonInduced"]:
            ss_p[p] = rebin_failiso(
                inputs["ss_prm"][p][0],
                inputs["ss_prm"][p][1],
                eta_factor=ss_eta_factor,
                pt_edges_out=PT_COARSE_EDGES,
            )[:2]
            os_p[p] = inputs["os_prm"][p]
        ss_p["Top_prompt"] = rebin_failiso(
            inputs["ss_prm"]["Top"][0],
            inputs["ss_prm"]["Top"][1],
            eta_factor=ss_eta_factor,
            pt_edges_out=PT_COARSE_EDGES,
        )[:2]
        os_p["Top_prompt"] = inputs["os_prm"]["Top"]
        ss_p["Top_nonprompt"] = rebin_failiso(
            inputs["ss_np"]["Top"][0],
            inputs["ss_np"]["Top"][1],
            eta_factor=ss_eta_factor,
            pt_edges_out=PT_COARSE_EDGES,
        )[:2]
        os_p["Top_nonprompt"] = inputs["os_np"]["Top"]
        fake_name = "FakeNonTop"
        r_info = build_failiso_R_templates(inputs, include_top=False)
        r_const = r_info["R_const"]
    elif mode == "unified":
        mc_list = ["Z", "Top_prompt", "Diboson", "PhotonInduced"]
        for p in ["Z", "Diboson", "PhotonInduced"]:
            ss_p[p] = rebin_failiso(
                inputs["ss_prm"][p][0],
                inputs["ss_prm"][p][1],
                eta_factor=ss_eta_factor,
                pt_edges_out=PT_COARSE_EDGES,
            )[:2]
            os_p[p] = inputs["os_prm"][p]
        ss_p["Top_prompt"] = rebin_failiso(
            inputs["ss_prm"]["Top"][0],
            inputs["ss_prm"]["Top"][1],
            eta_factor=ss_eta_factor,
            pt_edges_out=PT_COARSE_EDGES,
        )[:2]
        os_p["Top_prompt"] = inputs["os_prm"]["Top"]
        fake_name = "FakeNonPrompt"
        r_info = build_failiso_R_templates(inputs, include_top=True)
        r_const = r_info["R_const"]
    else:
        raise ValueError(mode)

    ss_mc_nom = sum(ss_p[p][0] for p in mc_list)
    cell_data = ss_d.sum(axis=(1, 2))
    cell_excess = cell_data - ss_mc_nom.sum(axis=(1, 2))
    occ = {
        "n_cells": int(cell_data.size),
        "min_data_cell": float(cell_data.min()),
        "min_excess_cell": float(cell_excess.min()),
        "n_nonpos_excess_cells": int(np.sum(cell_excess <= 0.0)),
    }

    with tempfile.TemporaryDirectory() as outdir:
        writer = tensorwriter.TensorWriter(sparse=True)
        if mode != "no_qcd":
            writer.add_channel(ax_ss, "ss_failIso")
            writer.add_data(_mk_h(ss_d, ax_ss), "ss_failIso")
        writer.add_channel(ax_os, "os_failIso")
        writer.add_data(_mk_h(os_d, ax_os), "os_failIso")

        for p in mc_list:
            is_sig = p == "Z"
            if mode != "no_qcd":
                writer.add_process(
                    _mk_h(ss_p[p][0], ax_ss, ss_p[p][1]), p, "ss_failIso", signal=is_sig
                )
            writer.add_process(
                _mk_h(os_p[p][0], ax_os, os_p[p][1]), p, "os_failIso", signal=is_sig
            )

        if mode != "no_qcd":
            vol_ss = phase_space_volume_nd(ax_ss)
            vol_os_raw = phase_space_volume_nd(ax_os)
            R_3d = (
                r_info["R_nom"][None, None, :]
                if use_mc_R
                else np.full((1, 1, 7), r_const, dtype=np.float64)
            )
            vol_os = vol_os_raw * R_3d
            mean_dens = max(float(cell_excess.sum()), 20.0) / vol_ss.sum()
            f_ss_nom = vol_ss * mean_dens
            f_os_nom = vol_os * mean_dens
            writer.add_process(
                _mk_h(f_ss_nom, ax_ss, np.zeros_like(f_ss_nom)),
                fake_name,
                "ss_failIso",
                signal=False,
            )
            writer.add_process(
                _mk_h(f_os_nom, ax_os, np.zeros_like(f_os_nom)),
                fake_name,
                "os_failIso",
                signal=False,
            )
            writer.add_norm_systematic(
                f"CMS_{fake_name}_OSSS_failIso",
                fake_name,
                "os_failIso",
                r_unc,
                constrained=True,
            )
            if use_mc_R:
                h_up = _mk_h(
                    f_os_nom * (r_info["R_Wup"] / r_info["R_nom"])[None, None, :], ax_os
                )
                h_dn = _mk_h(
                    f_os_nom * (r_info["R_Wdn"] / r_info["R_nom"])[None, None, :], ax_os
                )
                writer.add_systematic(
                    [h_up, h_dn],
                    f"CMS_{fake_name}_OSSS_Wfrac",
                    fake_name,
                    "os_failIso",
                    mirror=False,
                    symmetrize=None,
                    constrained=True,
                )

        ch_list = ["os_failIso"] if mode == "no_qcd" else ["ss_failIso", "os_failIso"]
        for ch in ch_list:
            writer.add_norm_systematic("CMS_VV", "Diboson", ch, 1.16, constrained=True)
            if mode in ("no_qcd", "old1q"):
                writer.add_norm_systematic("CMS_Top", "Top", ch, 1.06, constrained=True)
                writer.add_norm_systematic(
                    "CMS_Top_failIso", "Top", ch, 1.50, constrained=True
                )
                writer.add_norm_systematic(
                    "CMS_W_failIso", "W", ch, 1.50, constrained=True
                )
            elif mode == "keeptop":
                writer.add_norm_systematic(
                    "CMS_Top", "Top_prompt", ch, 1.06, constrained=True
                )
                writer.add_norm_systematic(
                    "CMS_Top", "Top_nonprompt", ch, 1.06, constrained=True
                )
                writer.add_norm_systematic(
                    "CMS_Top_failIso", "Top_nonprompt", ch, 1.50, constrained=True
                )
            else:
                writer.add_norm_systematic(
                    "CMS_Top", "Top_prompt", ch, 1.06, constrained=True
                )

        ax_eff = hist.axis.StrCategory(inputs["eff_labels"], name="insituEffParm")
        h_eff = hist.Hist(*ax_os, ax_eff, storage=hist.storage.Double())
        h_eff.values()[...] = os_p["Z"][0][..., None] * inputs["ratio_up"]
        writer.add_systematic(
            h_eff,
            "",
            "Z",
            "os_failIso",
            mirror=True,
            syst_axes=["insituEffParm"],
            constrained=False,
        )

        writer.write(outfolder=outdir, outfilename="fit")
        indata = inputdata.FitInputData(os.path.join(outdir, "fit.hdf5"))

        if mode == "no_qcd":
            model = load_model("Ones", indata)
        else:
            model = load_model(
                "wremnants.postprocessing.insitu_axes.InsituProbeModel",
                indata,
                "ss_failIso,os_failIso",
                fake_name,
                "pt,recoUT_quantile",
                "eta",
                order_spec,
                "none",
            )
        opts = make_data_options(noBinByBinStat=False)
        opts.binByBinStatMode = bb_mode
        opts.binByBinStatType = "automatic"
        opts.maxRestarts = 5
        f = fitter.Fitter(indata, model, opts)
        f.set_nobs(indata.data_obs)
        f.minimize()

        nll, grad, hess = f.loss_val_grad_hess()
        hess_np = hess.numpy()
        n_nonpos_eig = int(
            np.sum(np.linalg.eigvalsh(0.5 * (hess_np + hess_np.T)) <= 0.0)
        )
        edmval, cov = f.edmval_cov(grad, hess)
        edmval = float(edmval)

        x_val = f.x.numpy()
        x_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        p_names = [p.decode() if isinstance(p, bytes) else str(p) for p in model.params]
        s_names = [s.decode() if isinstance(s, bytes) else str(s) for s in indata.systs]
        params = {
            n: (float(v), float(e)) for n, v, e in zip(p_names + s_names, x_val, x_err)
        }

        def _get_eff(name):
            return params[f"_{name}"] if f"_{name}" in params else params[name]

        eff_vals = np.array([_get_eff(n)[0] for n in inputs["eff_labels"]])
        eff_errs = np.array([_get_eff(n)[1] for n in inputs["eff_labels"]])

        exp_tot = f.expected_yield(profile=True, full=False).numpy()
        exp_by_proc = f._compute_yields(
            inclusive=False, profile=True, full=False
        ).numpy()
        proc_names = [
            p.decode() if isinstance(p, bytes) else str(p) for p in indata.procs
        ]

        dt = time.time() - t0
        if mode == "no_qcd":
            os_by_proc = {
                pn: exp_by_proc[:, ip].reshape(os_d.shape)
                for ip, pn in enumerate(proc_names)
            }
            top_p = params["CMS_Top_failIso"]
            w_p = params["CMS_W_failIso"]
            print(
                f"[{label:48s}] ({dt:5.1f}s) edm={edmval:.1e}, nonpos={n_nonpos_eig} | "
                f"Top={top_p[0]:+.2f}±{top_p[1]:.2f}, W={w_p[0]:+.2f}±{w_p[1]:.2f}",
                flush=True,
            )
            return {
                "label": label,
                "mode": mode,
                "edmval": edmval,
                "n_nonpos_eig": n_nonpos_eig,
                "params": params,
                "eff_vals": eff_vals,
                "eff_errs": eff_errs,
                "os_data": os_d,
                "os_by_proc": os_by_proc,
            }

        lna_vals = np.array([params[n][0] for n in p_names if n.startswith("lnAmpl_")])
        lna_errs = np.array([params[n][1] for n in p_names if n.startswith("lnAmpl_")])
        n_collapsed = int(
            np.sum((lna_vals < -5.0) | (lna_errs > 5.0) | ~np.isfinite(lna_errs))
        )

        n_ss = ss_d.size
        mu_ss = exp_tot[:n_ss].reshape(ss_d.shape)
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

        c2_pt = _c2(ss_d, mu_ss, (0, 2))
        c2_ut = _c2(ss_d, mu_ss, (0, 1))
        c2_eta = _c2(ss_d, mu_ss, (1, 2))
        y2d = ss_d.sum(axis=0)
        m2d = mu_ss.sum(axis=0)
        dev_2d = float(
            2.0
            * np.sum(
                np.where(y2d > 0, y2d * np.log(y2d / np.maximum(m2d, 1e-12)), 0.0)
                - (y2d - m2d)
            )
        )
        nd_2d = 63 - (1 + model.n_terms)
        p_2d = float(stats.chi2.sf(dev_2d, max(1, nd_2d)))

        f_ss = float(ss_by_proc[fake_name].sum())
        f_os = float(os_by_proc[fake_name].sum())
        top_str = (
            f"Top={params['CMS_Top_failIso'][0]:+.2f}±{params['CMS_Top_failIso'][1]:.2f}, "
            if "CMS_Top_failIso" in params
            else "Top=absorbed, "
        )
        r_p = params[f"CMS_{fake_name}_OSSS_failIso"]
        w_str = (
            f"W={params['CMS_W_failIso'][0]:+.2f}±{params['CMS_W_failIso'][1]:.2f}, "
            if mode == "old1q"
            else ""
        )
        wf_str = (
            f" | Wf={params[f'CMS_{fake_name}_OSSS_Wfrac'][0]:+.2f}" if use_mc_R else ""
        )
        print(
            f"[{label:48s}] ({dt:5.1f}s) npar={model.npou:2d}, edm={edmval:.1e}, nonpos={n_nonpos_eig}, "
            f"maxSig={np.nanmax(lna_errs):.2f}(med={np.nanmedian(lna_errs):.2f},coll={n_collapsed}) | "
            f"SS 2Ddev={dev_2d:4.1f}/{nd_2d:2d}(p={p_2d:.3f}) pt={c2_pt:4.1f} uT={c2_ut:4.1f} | "
            f"{top_str}{w_str}R_p={r_p[0]:+.2f}±{r_p[1]:.2f}(R={f_os/f_ss:.2f},OS={f_os:.0f}){wf_str}",
            flush=True,
        )

        return {
            "label": label,
            "mode": mode,
            "fake_name": fake_name,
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
                "dev_2d": dev_2d,
                "nd_2d": nd_2d,
                "p_2d": p_2d,
            },
            "params": params,
            "fake_ss": f_ss,
            "fake_os": f_os,
            "eff_vals": eff_vals,
            "eff_errs": eff_errs,
            "ss_data": ss_d,
            "os_data": os_d,
            "ss_by_proc": ss_by_proc,
            "os_by_proc": os_by_proc,
            "ss_axes_edges": [ax.edges for ax in ax_ss],
            "r_info": r_info,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", choices=["failID", "failIso"], required=True)
    args = parser.parse_args()
    inputs = load_category_inputs(args.category)

    if args.category == "failID":
        print("=" * 135, flush=True)
        print(
            "failID SIMULTANEOUS OS + SS REAL CMS DATA STUDY (384 unconstrained effInsituID)",
            flush=True,
        )
        print("=" * 135, flush=True)
        specs = [
            # (label, mode, eta_factor, order, merge_q, use_mc_R, bb_mode, r_unc, top_unc)
            (
                "no_qcd | MC-only (Top+W +/-50%)",
                "no_qcd",
                1,
                "1",
                True,
                False,
                "lite",
                1.25,
                1.50,
            ),
            (
                "Unified 1q | 48eta | 1D pT ord=1 | const R",
                "unified",
                1,
                "1",
                True,
                False,
                "lite",
                1.25,
                1.50,
            ),
            (
                "Unified 1q | 48eta | 1D pT ord=2 | const R",
                "unified",
                1,
                "2",
                True,
                False,
                "lite",
                1.25,
                1.50,
            ),
            (
                "Unified 1q | 24eta | 1D pT ord=1 | const R",
                "unified",
                2,
                "1",
                True,
                False,
                "lite",
                1.25,
                1.50,
            ),
            (
                "Unified 1q | 48eta | 1D pT ord=1 | MC R",
                "unified",
                1,
                "1",
                True,
                True,
                "lite",
                1.25,
                1.50,
            ),
            (
                "Unified 1q | 48eta | 1D pT ord=1 | MC R|full",
                "unified",
                1,
                "1",
                True,
                True,
                "full",
                1.25,
                1.50,
            ),
            (
                "Unified 2q | 24eta | 1D pT ord=1 | const R",
                "unified",
                2,
                "1",
                False,
                False,
                "lite",
                1.25,
                1.50,
            ),
            (
                "KeepTop 1q | 24eta | 1D pT ord=1 | Top +/-50%",
                "keeptop",
                2,
                "1",
                True,
                False,
                "lite",
                1.25,
                1.50,
            ),
            (
                "KeepTop 1q | 16eta | 1D pT ord=1 | Top +/-50%",
                "keeptop",
                3,
                "1",
                True,
                False,
                "lite",
                1.25,
                1.50,
            ),
            (
                "KeepTop 1q | 24eta | 1D pT ord=1 | Top +/-15%",
                "keeptop",
                2,
                "1",
                True,
                False,
                "lite",
                1.25,
                1.15,
            ),
            (
                "KeepTop 1q | 48eta | 1D pT ord=1 | Top +/-15%",
                "keeptop",
                1,
                "1",
                True,
                False,
                "lite",
                1.25,
                1.15,
            ),
            (
                "KeepTop 1q | 24eta | 1D pT ord=1 | MC R|15%",
                "keeptop",
                2,
                "1",
                True,
                True,
                "lite",
                1.25,
                1.15,
            ),
            (
                "Old 1q | 24eta | 1D pT ord=1 | BB lite",
                "old1q",
                2,
                "1",
                True,
                False,
                "lite",
                1.25,
                1.50,
            ),
        ]
        out = {}
        out_path = os.path.join(SCRATCH, "failid_keeptop_results.pkl")
        for lbl, md, ef, osp, mq, umr, bbm, ru, tu in specs:
            out[lbl] = run_failid_fit(inputs, md, lbl, ef, osp, mq, umr, bbm, ru, tu)
            with open(out_path, "wb") as f:
                pickle.dump(out, f)
        print(f"\nSaved failID results to {out_path}", flush=True)
    else:
        print("=" * 135, flush=True)
        print(
            "failIso SIMULTANEOUS OS + SS REAL CMS DATA STUDY (576 unconstrained effInsituIso)",
            flush=True,
        )
        print("=" * 135, flush=True)
        specs = [
            # (label, mode, eta_factor, order, use_mc_R, bb_mode, r_unc)
            (
                "no_qcd | MC-only (Top+W +/-50%)",
                "no_qcd",
                6,
                "1,2:2",
                False,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 1eta | 2D (1,1) | const R",
                "keeptop",
                48,
                "1,1",
                False,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 1eta | 2D (1,2:2) | const R",
                "keeptop",
                48,
                "1,2:2",
                False,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 4eta | 2D (1,2:2) | const R",
                "keeptop",
                12,
                "1,2:2",
                False,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 6eta | 2D (1,2:2) | const R",
                "keeptop",
                8,
                "1,2:2",
                False,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 8eta | 2D (1,1) | const R",
                "keeptop",
                6,
                "1,1",
                False,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 8eta | 2D (1,2:2) | const R",
                "keeptop",
                6,
                "1,2:2",
                False,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 8eta | 2D (2,2:2) | const R",
                "keeptop",
                6,
                "2,2:2",
                False,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 12eta | 2D (1,2:2) | const R",
                "keeptop",
                4,
                "1,2:2",
                False,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 8eta | 2D (1,2:2) | const R 50%",
                "keeptop",
                6,
                "1,2:2",
                False,
                "lite",
                1.50,
            ),
            (
                "KeepTop 1q | 8eta | 2D (1,2:2) | MC R(uT)",
                "keeptop",
                6,
                "1,2:2",
                True,
                "lite",
                1.25,
            ),
            (
                "KeepTop 1q | 8eta | 2D (1,2:2) | const R|full",
                "keeptop",
                6,
                "1,2:2",
                False,
                "full",
                1.25,
            ),
            (
                "Unified 1q | 8eta | 2D (1,2:2) | const R",
                "unified",
                6,
                "1,2:2",
                False,
                "lite",
                1.25,
            ),
            (
                "Unified 1q | 8eta | 2D (2,2:3) | const R",
                "unified",
                6,
                "2,2:3",
                False,
                "lite",
                1.25,
            ),
        ]
        out = {}
        out_path = os.path.join(SCRATCH, "failiso_keeptop_results.pkl")
        for lbl, md, ef, osp, umr, bbm, ru in specs:
            out[lbl] = run_failiso_fit(inputs, md, lbl, ef, osp, umr, bbm, ru)
            with open(out_path, "wb") as f:
                pickle.dump(out, f)
        print(f"\nSaved failIso results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
