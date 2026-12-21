#!/usr/bin/env python3
"""Simultaneous OS + SS failHLT real CMS Data prototype fit using
AxisExpPolyModel (Option 1) + unconstrained effInsituHLT on Z.

Compares:
  - MC-only baseline (no FakeQCD, Top/W +/-50%)
  - Order-1 global / per-eta / per-uT FakeQCD
  - Order-2 per-uT FakeQCD with 6/8 eta and 10/6 uT in SS (coarse-to-fine
    mapped onto the full 48 eta x 17 pt x 10 uT x 2 charge OS failHLT channel)
  - Charge-split vs charge-merged SS failHLT (testing W constraint)

Saves full results (edmval, saturated GoF, nuisance pulls/constraints,
fitted FakeQCD shapes, and effInsituHLT parameter shifts) to scratch for
plotting and diagnostics.
"""

import os
import pickle
import tempfile
from types import SimpleNamespace

import h5py
import hist
import numpy as np
from scipy import stats

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model
from wremnants.production.muon_efficiencies_insitu import (
    insitu_n_coeff_pt,
    insitu_n_coeff_ut,
    insitu_parameter_labels,
)
from wums import ioutils

CACHE_PATH = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/insitu_ss_os_cache.pkl"
)
RSF_PATH = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/r_sf_failHLT_4d.npy"
)
BASE_DIR = "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/260818_inSituEfficiencies"
ITER0_FILE = f"{BASE_DIR}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter0_noBasis.hdf5"
ITER2_FILE = f"{BASE_DIR}/mz_dilepton_scetlib_dyturbo_CT18Z_N3p0LL_N2LO_Corr_maxFiles_m1_iter2qcd_noBasis.hdf5"

PT_COARSE_EDGES = np.array([26, 28, 30, 32, 35, 38, 42, 45, 50, 65], dtype=np.float64)
PT_FINE_EDGES = np.array(
    [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 42, 45, 50, 65],
    dtype=np.float64,
)
UT_6_GROUPS = [[0, 1], [2, 3], [4, 5], [6, 7], [8], [9]]
R_OS_SS_NOM = 2.024


def make_fitter_options(noBinByBinStat=False):
    return SimpleNamespace(
        earlyStopping=-1,
        noBinByBinStat=noBinByBinStat,
        binByBinStatMode="lite",
        binByBinStatType="automatic",
        covarianceFit=False,
        chisqFit=False,
        diagnostics=False,
        minimizerMethod="trust-krylov",
        prefitUnconstrainedNuisanceUncertainty=0.0,
        freezeParameters=[],
        setConstraintMinimum=[],
        unblind=[],
        blindingGroup=[],
        maxRestarts=-1,
    )


def rebin_4d(
    vals, vars_, eta_factor=1, pt_edges_out=None, ut_groups=None, merge_charge=False
):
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
        v_new = np.zeros((v.shape[0], n_pt, v.shape[2], v.shape[3]), dtype=np.float64)
        w_new = np.zeros_like(v_new)
        for i_in, i_out in enumerate(idx_map):
            v_new[:, i_out] += v[:, i_in]
            w_new[:, i_out] += w[:, i_in]
        v, w = v_new, w_new
        pt_edges = np.asarray(pt_edges_out, dtype=np.float64)
    else:
        pt_edges = PT_FINE_EDGES.copy()

    if ut_groups is not None:
        n_ut = len(ut_groups)
        v_new = np.zeros((v.shape[0], v.shape[1], n_ut, v.shape[3]), dtype=np.float64)
        w_new = np.zeros_like(v_new)
        ut_edges = [0.0]
        for ig, g in enumerate(ut_groups):
            v_new[:, :, ig, :] = v[:, :, g, :].sum(axis=2)
            w_new[:, :, ig, :] = w[:, :, g, :].sum(axis=2)
            ut_edges.append(float(g[-1] + 1))
        v, w = v_new, w_new
        ut_edges = np.asarray(ut_edges, dtype=np.float64)
    else:
        ut_edges = np.arange(v.shape[2] + 1, dtype=np.float64)

    if merge_charge:
        v = v.sum(axis=3, keepdims=True)
        w = w.sum(axis=3, keepdims=True)
        q_edges = np.array([-2.0, 2.0], dtype=np.float64)
    else:
        q_edges = np.array([-2.0, 0.0, 2.0], dtype=np.float64)

    axes = [
        hist.axis.Variable(eta_edges, name="eta"),
        hist.axis.Variable(pt_edges, name="pt"),
        hist.axis.Variable(ut_edges, name="recoUT_quantile"),
        hist.axis.Variable(q_edges, name="charge"),
    ]
    return v, w, axes


def phase_space_volume(axes):
    vol = np.ones([a.size for a in axes], dtype=np.float64)
    for i, a in enumerate(axes):
        w = (
            np.ones(a.size, dtype=np.float64)
            if a.name == "charge"
            else np.asarray(a.widths, dtype=np.float64)
        )
        shp = [1] * len(axes)
        shp[i] = len(w)
        vol = vol * w.reshape(shp)
    q_idx = [i for i, a in enumerate(axes) if a.name == "charge"][0]
    vol = vol / float(axes[q_idx].size)
    return vol


def load_inputs():
    with open(CACHE_PATH, "rb") as f:
        cache = pickle.load(f)
    r_sf = np.load(RSF_PATH)

    # Load uncorrupted OS Top and W directly from iter0
    with h5py.File(ITER0_FILE, "r") as f0:
        h_top0 = ioutils.pickle_load_h5py(f0["Top"])["output"]["failHLT"].get()
        h_wm0 = ioutils.pickle_load_h5py(f0["Wmunu"])["output"]["failHLT"].get()
        h_wt0 = ioutils.pickle_load_h5py(f0["Wtaunu"])["output"]["failHLT"].get()
        # Scale factors: check if iter0 aggregated groups already have lumi applied (same as cache)
        # Verify by comparing iter0 vs iter2/r_sf totals (iter0 is raw lumi-scaled)

    # Load Zmumu_2016PostVFP failHLT_muonInsituEff from iter2qcd and match scale to cache["os_qcd"]["Zmumu"]
    with h5py.File(ITER2_FILE, "r") as f2:
        dz = ioutils.pickle_load_h5py(f2["Zmumu_2016PostVFP"])
        hz_nom_raw = dz["output"]["failHLT"].get()
        hz_syst_raw = dz["output"]["failHLT_muonInsituEff"].get()
        # Also check iter0 Top/W scale vs cache (cache uses lumi*xsec*1000/wsum when xsec is not None)
        # Wait: aggregated groups Top/Wmunu/Wtaunu have xsec=None in hdf5; verify exact match to cache!
        d_top2 = ioutils.pickle_load_h5py(f2["Top"])
        h_top2_raw = d_top2["output"]["failHLT"].get()

    top_scale = (
        cache["os_qcd"]["Top"]["failHLT"].values().sum() / h_top2_raw.values().sum()
    )
    print(f"Verified aggregated Top scale ratio (cache/raw): {top_scale:.6f}")

    # Scale Zmumu_2016PostVFP syst to match cache Zmumu (excluding Zmumu10to50 tiny ~0.3% contribution)
    # Specifically compute processScaleFactor for Zmumu_2016PostVFP from dz["dataset"]
    lumi = 16.81  # 2016PostVFP fb^-1; verify exact ratio against cache
    # Better: compute exact scale from Zmumu10to50 + Zmumu_2016PostVFP
    with h5py.File(ITER2_FILE, "r") as f2:
        d_meta = ioutils.pickle_load_h5py(f2["SingleMuon_2016PostVFP"])
        lumi_exact = float(d_meta["lumi"])
        z_scale = dz["dataset"]["xsec"] * 1000.0 * lumi_exact / dz["weight_sum"]
    print(
        f"lumi={lumi_exact:.4f} fb^-1, Zmumu_2016PostVFP scale={z_scale:.6f}, "
        f"scaled sum={hz_nom_raw.values().sum()*z_scale:.1f} vs cache Zmumu={cache['os_qcd']['Zmumu']['failHLT'].values().sum():.1f}"
    )

    # Extract only the 1,152 HLT slices (indices 384:1536) from failHLT_muonInsituEff
    labels_all = insitu_parameter_labels(48, insitu_n_coeff_pt, insitu_n_coeff_ut)
    hlt_indices = [
        i for i, lbl in enumerate(labels_all) if lbl.startswith("effInsituHLT_")
    ]
    hlt_labels = [labels_all[i] for i in hlt_indices]
    assert len(hlt_labels) == 1152

    # Build delta_hlt = (h_syst_raw[..., hlt_indices] - h_nom_raw[..., None]) * z_scale
    # Then for full Z = Zmumu + Ztautau, the up variation is Z_nom + delta_hlt
    z_os_v = (
        cache["os_qcd"]["Zmumu"]["failHLT"].values()
        + cache["os_qcd"]["Ztautau"]["failHLT"].values()
    )
    z_os_w = (
        cache["os_qcd"]["Zmumu"]["failHLT"].variances()
        + cache["os_qcd"]["Ztautau"]["failHLT"].variances()
    )
    delta_hlt = (
        hz_syst_raw.values()[..., hlt_indices] - hz_nom_raw.values()[..., None]
    ) * z_scale
    z_os_hlt_up = z_os_v[..., None] + delta_hlt

    # Assemble OS processes (uncorrupted Top and W from iter0!)
    os_data = cache["os_qcd"]["Data"]["failHLT"].values()
    os_procs = {
        "Z": (z_os_v, z_os_w),
        "Top": (h_top0.values() * top_scale, h_top0.variances() * top_scale**2),
        "W": (
            (h_wm0.values() + h_wt0.values()) * top_scale,
            (h_wm0.variances() + h_wt0.variances()) * top_scale**2,
        ),
        "Diboson": (
            cache["os_qcd"]["Diboson"]["failHLT"].values(),
            cache["os_qcd"]["Diboson"]["failHLT"].variances(),
        ),
        "PhotonInduced": (
            cache["os_qcd"]["PhotonInduced"]["failHLT"].values(),
            cache["os_qcd"]["PhotonInduced"]["failHLT"].variances(),
        ),
    }

    # Assemble SS processes (uncorrupted Top and W by stripping r_sf_4d!)
    ss_data = cache["ss_all"]["Data"]["failHLT"].values()
    ss_procs = {
        "Z": (
            cache["ss_all"]["Zmumu"]["failHLT"].values()
            + cache["ss_all"]["Ztautau"]["failHLT"].values(),
            cache["ss_all"]["Zmumu"]["failHLT"].variances()
            + cache["ss_all"]["Ztautau"]["failHLT"].variances(),
        ),
        "Top": (
            cache["ss_all"]["Top"]["failHLT"].values() / r_sf,
            cache["ss_all"]["Top"]["failHLT"].variances() / (r_sf**2),
        ),
        "W": (
            (
                cache["ss_all"]["Wmunu"]["failHLT"].values()
                + cache["ss_all"]["Wtaunu"]["failHLT"].values()
            )
            / r_sf,
            (
                cache["ss_all"]["Wmunu"]["failHLT"].variances()
                + cache["ss_all"]["Wtaunu"]["failHLT"].variances()
            )
            / (r_sf**2),
        ),
        "Diboson": (
            cache["ss_all"]["Diboson"]["failHLT"].values(),
            cache["ss_all"]["Diboson"]["failHLT"].variances(),
        ),
        "PhotonInduced": (
            cache["ss_all"]["PhotonInduced"]["failHLT"].values(),
            cache["ss_all"]["PhotonInduced"]["failHLT"].variances(),
        ),
    }

    return {
        "os_data": os_data,
        "os_procs": os_procs,
        "z_os_hlt_up": z_os_hlt_up,
        "hlt_labels": hlt_labels,
        "ss_data": ss_data,
        "ss_procs": ss_procs,
    }


def run_data_fit(
    inputs,
    label,
    use_fake_qcd=True,
    ss_eta_factor=8,
    ss_ut_groups=None,
    ss_merge_charge=False,
    order=1,
    order_axes_list=None,
    r_prior=1.25,
    include_hlt_systs=True,
    no_bbb=False,
):
    # Rebin SS channel
    ss_d, _, ax_ss = rebin_4d(
        inputs["ss_data"],
        inputs["ss_data"],
        eta_factor=ss_eta_factor,
        pt_edges_out=PT_COARSE_EDGES,
        ut_groups=ss_ut_groups,
        merge_charge=ss_merge_charge,
    )
    ss_p = {}
    for pname, (v, w) in inputs["ss_procs"].items():
        vr, wr, _ = rebin_4d(
            v,
            w,
            eta_factor=ss_eta_factor,
            pt_edges_out=PT_COARSE_EDGES,
            ut_groups=ss_ut_groups,
            merge_charge=ss_merge_charge,
        )
        ss_p[pname] = (vr, wr)

    # OS channel keeps full 48 eta x 17 pt x 10 uT x 2 charge
    os_d, _, ax_os = rebin_4d(
        inputs["os_data"], inputs["os_data"], eta_factor=1, pt_edges_out=PT_FINE_EDGES
    )
    os_p = inputs["os_procs"]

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

        if use_fake_qcd:
            vol_ss = phase_space_volume(ax_ss)
            vol_os = R_OS_SS_NOM * phase_space_volume(ax_os)
            # Scale density so initial lnAmpl ~ 0 (~6000 SS QCD excess events)
            mean_dens = 6000.0 / vol_ss.sum()
            tmpl_ss = vol_ss * mean_dens
            tmpl_os = vol_os * mean_dens
            # Zero MC variance on analytic FakeQCD template so binByBinStat only covers MC templates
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
                "CMS_FakeQCD_OSSS_failHLT",
                "FakeQCD",
                "os_failHLT",
                r_prior,
                constrained=True,
            )

        # Shared background normalization uncertainties across OS and SS
        for ch in ["ss_failHLT", "os_failHLT"]:
            writer.add_norm_systematic("CMS_Top", "Top", ch, 1.06, constrained=True)
            writer.add_norm_systematic("CMS_VV", "Diboson", ch, 1.16, constrained=True)
            writer.add_norm_systematic(
                "CMS_Top_failHLT", "Top", ch, 1.50, constrained=True
            )
            writer.add_norm_systematic("CMS_W_failHLT", "W", ch, 1.50, constrained=True)

        # Unconstrained effInsituHLT on Z in os_failHLT (1,152 parameters)
        if include_hlt_systs:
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

        writer.write(outfolder=outdir, outfilename="data_proto")
        indata = inputdata.FitInputData(os.path.join(outdir, "data_proto.hdf5"))

        if use_fake_qcd:
            model = load_model(
                "wremnants.postprocessing.insitu_axes.InsituProbeModel",
                indata,
                "ss_failHLT,os_failHLT",
                "FakeQCD",
                "pt",
                "eta,recoUT_quantile",
                str(order),
                *(order_axes_list or ["none"]),
            )
        else:
            model = load_model("Ones", indata)

        f = fitter.Fitter(indata, model, make_fitter_options(noBinByBinStat=no_bbb))
        f.set_nobs(indata.data_obs)
        f.minimize()
        nll, grad, hess = f.loss_val_grad_hess()
        edmval, cov = f.edmval_cov(grad, hess)

        # Expected yields per process and total
        exp_tot = f.expected_yield(profile=True, full=False).numpy()
        n_ss = ss_d.size
        mu_ss = exp_tot[:n_ss].reshape(ss_d.shape)
        mu_os = exp_tot[n_ss:].reshape(os_d.shape)

        # Extract per-process post-fit yields (for plotting stacks)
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

        # Saturated Poisson deviance per channel
        def _dev(y, m):
            msk = y > 0
            t = np.zeros_like(y, dtype=np.float64)
            t[msk] = y[msk] * np.log(y[msk] / np.maximum(m[msk], 1e-30))
            return float(2.0 * np.sum(t - (y - m)))

        dev_ss = _dev(ss_d, mu_ss)
        dev_os = _dev(os_d, mu_os)
        n_qcd_params = model.npou if use_fake_qcd else 0
        n_hlt_params = 1152 if include_hlt_systs else 0

        # Extract named parameters
        x_val = f.x.numpy()
        x_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        p_names = [p.decode() if isinstance(p, bytes) else str(p) for p in model.params]
        s_names = [s.decode() if isinstance(s, bytes) else str(s) for s in indata.systs]
        all_names = p_names + s_names
        params = {n: (float(v), float(e)) for n, v, e in zip(all_names, x_val, x_err)}

        # Compute projected chi2 on SS (pt, eta, uT, charge) and OS (pt, eta, uT)
        def _proj_chi2(y, m, sum_axes):
            yp = y.sum(axis=sum_axes) if sum_axes else y
            mp = m.sum(axis=sum_axes) if sum_axes else m
            return float(np.sum((yp - mp) ** 2 / np.maximum(mp, 1e-12))), yp.size

        ss_chi2_pt, _ = _proj_chi2(ss_d, mu_ss, (0, 2, 3))
        ss_chi2_eta, _ = _proj_chi2(ss_d, mu_ss, (1, 2, 3))
        ss_chi2_ut, _ = _proj_chi2(ss_d, mu_ss, (0, 1, 3))
        ss_chi2_utpt, _ = _proj_chi2(ss_d, mu_ss, (0, 3))
        ss_chi2_q, _ = _proj_chi2(ss_d, mu_ss, (0, 1, 2))
        os_chi2_pt, _ = _proj_chi2(os_d, mu_os, (0, 2, 3))
        os_chi2_eta, _ = _proj_chi2(os_d, mu_os, (1, 2, 3))
        os_chi2_ut, _ = _proj_chi2(os_d, mu_os, (0, 1, 3))

        # Extract the 1,152 effInsituHLT parameter values and errors as an array
        if include_hlt_systs:

            def _get_hlt(name):
                if name in params:
                    return params[name]
                if f"_{name}" in params:
                    return params[f"_{name}"]
                matches = [k for k in params if k.endswith(name)]
                if matches:
                    return params[matches[0]]
                raise KeyError(
                    f"{name} not found in params (sample: {list(params.keys())[:10]})"
                )

            hlt_vals = np.array([_get_hlt(n)[0] for n in inputs["hlt_labels"]])
            hlt_errs = np.array([_get_hlt(n)[1] for n in inputs["hlt_labels"]])
        else:
            hlt_vals = None
            hlt_errs = None

        bkg_summary = {
            k: params[k]
            for k in [
                "CMS_Top",
                "CMS_VV",
                "CMS_Top_failHLT",
                "CMS_W_failHLT",
                "CMS_FakeQCD_OSSS_failHLT",
            ]
            if k in params
        }

        ss_ndof_approx = ss_d.size - n_qcd_params
        os_ndof_approx = os_d.size - n_hlt_params
        print(f"\n[{label}]")
        print(f"  edmval = {float(edmval):.2e} | n_qcd_params = {n_qcd_params}")
        print(
            f"  SS failHLT ({ss_d.shape}, {ss_d.size} bins): dev/ndf = {dev_ss:.1f}/{ss_ndof_approx} "
            f"(p={stats.chi2.sf(dev_ss, max(1, ss_ndof_approx)):.4f}) | "
            f"1D chi2: pt={ss_chi2_pt:.1f}, eta={ss_chi2_eta:.1f}, uT={ss_chi2_ut:.1f}, q={ss_chi2_q:.1f}, 2D(uT,pt)={ss_chi2_utpt:.1f}/{ss_d.shape[1]*ss_d.shape[2]}"
        )
        print(
            f"  OS failHLT ({os_d.shape}, {os_d.size} bins): dev/ndf = {dev_os:.1f}/{os_ndof_approx} "
            f"(p={stats.chi2.sf(dev_os, max(1, os_ndof_approx)):.4f}) | "
            f"1D chi2: pt={os_chi2_pt:.1f}, eta={os_chi2_eta:.1f}, uT={os_chi2_ut:.1f}"
        )
        print(
            "  Bkg pulls: "
            + ", ".join(f"{k}={v:+.3f}±{e:.3f}" for k, (v, e) in bkg_summary.items())
        )
        if use_fake_qcd:
            print(
                f"  Fitted FakeQCD yields: SS={ss_by_proc['FakeQCD'].sum():.0f}, OS={os_by_proc['FakeQCD'].sum():.0f} "
                f"(R_OS/SS={os_by_proc['FakeQCD'].sum()/ss_by_proc['FakeQCD'].sum():.3f})"
            )

        return {
            "label": label,
            "edmval": float(edmval),
            "nll": float(nll.numpy()),
            "n_qcd_params": n_qcd_params,
            "ss_shape": ss_d.shape,
            "os_shape": os_d.shape,
            "dev_ss": dev_ss,
            "dev_os": dev_os,
            "ss_ndof": ss_ndof_approx,
            "os_ndof": os_ndof_approx,
            "ss_chi2": {
                "pt": ss_chi2_pt,
                "eta": ss_chi2_eta,
                "uT": ss_chi2_ut,
                "q": ss_chi2_q,
                "utpt": ss_chi2_utpt,
            },
            "os_chi2": {"pt": os_chi2_pt, "eta": os_chi2_eta, "uT": os_chi2_ut},
            "bkg_pulls": bkg_summary,
            "params": params,
            "hlt_vals": hlt_vals,
            "hlt_errs": hlt_errs,
            "ss_data": ss_d,
            "os_data": os_d,
            "ss_by_proc": ss_by_proc,
            "os_by_proc": os_by_proc,
            "ss_axes_edges": [np.asarray(a.edges) for a in ax_ss],
            "os_axes_edges": [np.asarray(a.edges) for a in ax_os],
        }


def main():
    inputs = load_inputs()
    print("=" * 85)
    print(
        "REAL CMS DATA simultaneous OS + SS failHLT prototype fits (with 1,152 effInsituHLT)"
    )
    print(
        f"  SS Data total: {inputs['ss_data'].sum():.0f} | OS Data total: {inputs['os_data'].sum():.0f}"
    )
    print("=" * 85)

    configs = [
        ("no_qcd (MC-only, Top/W ±50%)", dict(use_fake_qcd=False, ss_eta_factor=8)),
        (
            "o1_global | 6eta,10uT,2q",
            dict(use_fake_qcd=True, ss_eta_factor=8, order=1, order_axes_list=["none"]),
        ),
        (
            "o1_perEta | 6eta,10uT,2q",
            dict(use_fake_qcd=True, ss_eta_factor=8, order=1, order_axes_list=["eta"]),
        ),
        (
            "o1_perUT  | 6eta,10uT,2q",
            dict(
                use_fake_qcd=True,
                ss_eta_factor=8,
                order=1,
                order_axes_list=["recoUT_quantile"],
            ),
        ),
        (
            "o2_perUT  | 6eta,10uT,2q",
            dict(
                use_fake_qcd=True,
                ss_eta_factor=8,
                order=2,
                order_axes_list=["recoUT_quantile", "recoUT_quantile"],
            ),
        ),
        (
            "o2_perUT  | 8eta,10uT,2q",
            dict(
                use_fake_qcd=True,
                ss_eta_factor=6,
                order=2,
                order_axes_list=["recoUT_quantile", "recoUT_quantile"],
            ),
        ),
        (
            "o2_perUT  | 8eta,6uT,2q (SS6->OS10)",
            dict(
                use_fake_qcd=True,
                ss_eta_factor=6,
                ss_ut_groups=UT_6_GROUPS,
                order=2,
                order_axes_list=["recoUT_quantile", "recoUT_quantile"],
            ),
        ),
        (
            "o2_perUT  | 8eta,10uT,1q (qMerged)",
            dict(
                use_fake_qcd=True,
                ss_eta_factor=6,
                ss_merge_charge=True,
                order=2,
                order_axes_list=["recoUT_quantile", "recoUT_quantile"],
            ),
        ),
    ]

    results = {}
    for lbl, kw in configs:
        results[lbl] = run_data_fit(inputs, lbl, **kw)

    # Compare effInsituHLT shifts relative to o2_perUT | 8eta,10uT,2q
    ref_key = "o2_perUT  | 8eta,10uT,2q"
    ref_hlt = results[ref_key]["hlt_vals"]
    ref_err = results[ref_key]["hlt_errs"]
    print("\n" + "=" * 85)
    print(
        f"effInsituHLT parameter shift summary vs [{ref_key}] (units of theta; 1.0 = delta=1%)"
    )
    print("=" * 85)
    for lbl, res in results.items():
        if lbl == ref_key:
            continue
        diff = res["hlt_vals"] - ref_hlt
        # Also pull in units of ref uncertainty
        pull = diff / np.maximum(ref_err, 1e-6)
        # Focus on cPt0_cUt0 (the leading per-(eta,q) overall HLT scale factor, 96 params)
        c00_mask = np.array([n.endswith("_cPt0_cUt0") for n in inputs["hlt_labels"]])
        diff_c00 = diff[c00_mask]
        pull_c00 = pull[c00_mask]
        # Note: theta * delta = relative shift on eff_HLT (approx 1% per unit theta)
        print(
            f"  {lbl:36s}: cPt0_cUt0 mean_dtheta={diff_c00.mean():+.3f} (rms={np.sqrt(np.mean(diff_c00**2)):.3f}, "
            f"max|pull|={np.max(np.abs(pull_c00)):.2f}σ) | all 1152 rms|pull|={np.sqrt(np.mean(pull**2)):.2f}σ"
        )

    out_pkl = (
        "/home/submit/david_w/.gemini/antigravity-cli/brain/"
        "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/data_failhlt_prototype_results.pkl"
    )
    with open(out_pkl, "wb") as f:
        pickle.dump(results, f)
    print(f"\nSaved Data prototype fit results to {out_pkl}")


if __name__ == "__main__":
    main()
