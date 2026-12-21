#!/usr/bin/env python3
"""Simultaneous OS + SS failHLT QCD MC closure & goodness-of-fit study
for AxisExpPolyModel (Option 1).

Tests whether an exponential-polynomial in probe pT (order 1 vs order 2,
global vs per-eta slope, with shared coarse-to-fine parameters across SS and OS
and a 25% log-normal prior on R_OS/SS) gives good goodness-of-fit p-values on
pure QCD MC (QCDmuEnrichPt15PostVFP) in failHLT.
"""

import os
import pickle
import tempfile
from types import SimpleNamespace

import hist
import numpy as np
from scipy import optimize, stats

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model

CACHE_PATH = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/insitu_ss_os_cache.pkl"
)
RSF_PATH = (
    "/home/submit/david_w/.gemini/antigravity-cli/brain/"
    "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/r_sf_failHLT_4d.npy"
)

PT_COARSE_EDGES = np.array([26, 28, 30, 32, 35, 38, 42, 45, 50, 65], dtype=np.float64)
PT_FINE_EDGES = np.array(
    [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 42, 45, 50, 65],
    dtype=np.float64,
)
ETA_6_EDGES = np.array([-2.4, -1.6, -0.8, 0.0, 0.8, 1.6, 2.4], dtype=np.float64)
UT_6_GROUPS = [[0, 1], [2, 3], [4, 5], [6, 7], [8], [9]]


def make_fitter_options(noBinByBinStat=True):
    return SimpleNamespace(
        earlyStopping=-1,
        noBinByBinStat=noBinByBinStat,
        binByBinStatMode="lite",
        binByBinStatType="automatic",
        covarianceFit=False,
        chisqFit=False,
        diagnostics=False,
        minimizerMethod="trust-exact",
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
    """Rebin a 4D (eta=48, pt=17, uT=10, charge=2) array."""
    v = vals.copy()
    w = vars_.copy()

    # eta
    if eta_factor > 1:
        n_eta = v.shape[0] // eta_factor
        v = v.reshape(n_eta, eta_factor, *v.shape[1:]).sum(axis=1)
        w = w.reshape(n_eta, eta_factor, *w.shape[1:]).sum(axis=1)
    eta_edges = np.linspace(-2.4, 2.4, v.shape[0] + 1)

    # pt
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

    # uT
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

    # charge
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
    """Product of bin widths along all axes (charge width normalized to 1 per bin)."""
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
    # Normalize charge density so integrating over 2 charge bins gives same total as 1 merged bin
    q_idx = [i for i, a in enumerate(axes) if a.name == "charge"][0]
    vol = vol / float(axes[q_idx].size)
    return vol


def build_and_fit_rabbit(
    v_ss,
    w_ss,
    axes_ss,
    v_os,
    w_os,
    axes_os,
    cell_axes_csv,
    order,
    order_axes_csv,
    r_os_ss_init=2.024,
    r_prior=1.25,
    scale_to_neff=True,
    save_dir=None,
):
    """Build a 2-channel (ch_ss, ch_os) rabbit TensorWriter HDF5 and fit with AxisExpPolyModel."""
    if scale_to_neff:
        w0 = float((w_ss.sum() + w_os.sum()) / (v_ss.sum() + v_os.sum()))
    else:
        w0 = 1.0

    y_ss = v_ss / w0
    y_os = v_os / w0
    var_ss = w_ss / (w0 * w0)
    var_os = w_os / (w0 * w0)

    vol_ss = phase_space_volume(axes_ss)
    vol_os = r_os_ss_init * phase_space_volume(axes_os)

    # Scale template density so initial lnAmpl is near 0 (avoids large initial steps)
    mean_dens = y_ss.sum() / vol_ss.sum()
    tmpl_ss = vol_ss * mean_dens
    tmpl_os = vol_os * mean_dens

    def _to_hist(arr, axes, is_weight=False):
        if is_weight:
            h = hist.Hist(*axes, storage=hist.storage.Weight())
            h.values()[...] = arr
            h.variances()[...] = np.maximum(arr, 1e-12)
        else:
            h = hist.Hist(*axes, storage=hist.storage.Double())
            h.values()[...] = arr
        return h

    ctx = tempfile.TemporaryDirectory() if save_dir is None else None
    outdir = ctx.name if ctx is not None else save_dir
    os.makedirs(outdir, exist_ok=True)
    try:
        writer = tensorwriter.TensorWriter()
        writer.add_channel(axes_ss, "ss_failHLT")
        writer.add_channel(axes_os, "os_failHLT")
        writer.add_data(_to_hist(y_ss, axes_ss, False), "ss_failHLT")
        writer.add_data(_to_hist(y_os, axes_os, False), "os_failHLT")
        writer.add_process(
            _to_hist(tmpl_ss, axes_ss, True), "FakeQCD", "ss_failHLT", signal=False
        )
        writer.add_process(
            _to_hist(tmpl_os, axes_os, True), "FakeQCD", "os_failHLT", signal=False
        )
        if r_prior is not None:
            writer.add_norm_systematic(
                "CMS_FakeQCD_OSSS_failHLT",
                "FakeQCD",
                "os_failHLT",
                abs(r_prior),
                constrained=(r_prior > 0),
            )
        writer.write(outfolder=outdir, outfilename="qcd_closure")
        indata = inputdata.FitInputData(os.path.join(outdir, "qcd_closure.hdf5"))

        order_args = (
            [order_axes_csv]
            if isinstance(order_axes_csv, str)
            else list(order_axes_csv)
        )
        model = load_model(
            "wremnants.postprocessing.insitu_axes.InsituProbeModel",
            indata,
            "ss_failHLT,os_failHLT",
            "FakeQCD",
            "pt",
            cell_axes_csv,
            str(order),
            *order_args,
        )
        f = fitter.Fitter(indata, model, make_fitter_options(noBinByBinStat=True))
        f.set_nobs(indata.data_obs)
        f.minimize()
        nll, grad, hess = f.loss_val_grad_hess()
        edmval, cov = f.edmval_cov(grad, hess)

        # Compute predicted yields per channel
        exp_flat = f.expected_yield(profile=False, full=False).numpy()
        n_ss = y_ss.size
        mu_ss_eff = exp_flat[:n_ss].reshape(y_ss.shape)
        mu_os_eff = exp_flat[n_ss:].reshape(y_os.shape)

        # Saturated Poisson deviance (on effective counts)
        def _dev(y, mu):
            mask = y > 0
            t = np.zeros_like(y, dtype=np.float64)
            t[mask] = y[mask] * np.log(y[mask] / np.maximum(mu[mask], 1e-30))
            return float(2.0 * np.sum(t - (y - mu)))

        dev_ss = _dev(y_ss, mu_ss_eff)
        dev_os = _dev(y_os, mu_os_eff)
        dev_tot = dev_ss + dev_os

        # Extract parameters and uncertainties
        x_val = f.x.numpy()
        x_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        param_names = [
            p.decode() if isinstance(p, bytes) else str(p) for p in model.params
        ]
        syst_names = [
            s.decode() if isinstance(s, bytes) else str(s) for s in indata.systs
        ]
        all_names = param_names + syst_names

        # Convert back to physical sumw
        mu_ss = mu_ss_eff * w0
        mu_os = mu_os_eff * w0

        return {
            "w0": w0,
            "nll": float(nll.numpy()),
            "edmval": float(edmval),
            "n_params": len(all_names),
            "n_pou": model.npou,
            "n_syst": len(syst_names),
            "param_names": all_names,
            "x_val": x_val,
            "x_err": x_err,
            "y_ss_eff": y_ss,
            "y_os_eff": y_os,
            "var_ss_eff": var_ss,
            "var_os_eff": var_os,
            "mu_ss_eff": mu_ss_eff,
            "mu_os_eff": mu_os_eff,
            "mu_ss": mu_ss,
            "mu_os": mu_os,
            "v_ss": v_ss,
            "v_os": v_os,
            "w_ss": w_ss,
            "w_os": w_os,
            "dev_ss": dev_ss,
            "dev_os": dev_os,
            "dev_tot": dev_tot,
            "r_os_ss_init": r_os_ss_init,
            "r_prior": r_prior,
        }
    finally:
        if ctx is not None:
            ctx.cleanup()


def projected_chisq(v, w, mu, sum_axes, n_eff_params=0):
    """Exact-MC-variance chi2 and Poisson-effective deviance on a projection."""
    vp = v.sum(axis=sum_axes) if sum_axes else v
    wp = w.sum(axis=sum_axes) if sum_axes else w
    mp = mu.sum(axis=sum_axes) if sum_axes else mu

    # Exact weighted-MC Pearson chi2 using variance = wp (where wp > 0)
    # Wait: for bins with vp == 0 (no MC events), wp == 0; estimate empty-bin variance as w0_proj * mp
    w0_proj = float(wp.sum() / vp.sum()) if vp.sum() > 0 else 1.0
    # Model-based variance (expected variance under true model = w0_proj * mp) avoids downward bias of small-N Neyman chi2
    var_model = w0_proj * np.maximum(mp, 1e-12)
    chi2_model = float(np.sum((vp - mp) ** 2 / var_model))

    # Effective-count saturated deviance
    y_eff = vp / w0_proj
    m_eff = mp / w0_proj
    mask = y_eff > 0
    t = np.zeros_like(y_eff)
    t[mask] = y_eff[mask] * np.log(y_eff[mask] / np.maximum(m_eff[mask], 1e-30))
    dev_eff = float(2.0 * np.sum(t - (y_eff - m_eff)))

    nbins = vp.size
    ndof = max(1, nbins - n_eff_params)
    p_chi2 = float(stats.chi2.sf(chi2_model, ndof))
    p_dev = float(stats.chi2.sf(dev_eff, ndof))
    return {
        "nbins": nbins,
        "ndof": ndof,
        "min_neff": float(m_eff.min()),
        "med_neff": float(np.median(m_eff)),
        "chi2": chi2_model,
        "p_chi2": p_chi2,
        "dev": dev_eff,
        "p_dev": p_dev,
    }


def compound_poisson_toy_pvalue(res, n_toys=500, seed=42):
    """Calibrate the saturated deviance p-value on the actual bin grid using
    Poisson toys at effective counts (exact for sparse bins where chi2_ndf fails),
    keeping the fitted model parameters fixed as a fast upper-bound diagnostic,
    PLUS full refit toys on the dense (eta, pt) projection."""
    rng = np.random.default_rng(seed)
    mu_ss = res["mu_ss_eff"]
    mu_os = res["mu_os_eff"]

    def _dev(y, mu):
        mask = y > 0
        t = np.zeros_like(y, dtype=np.float64)
        t[mask] = y[mask] * np.log(y[mask] / np.maximum(mu[mask], 1e-30))
        return float(2.0 * np.sum(t - (y - mu)))

    # Note: for fixed mu, toy deviance exceeds refitted deviance by ~n_params;
    # so we compare observed deviance vs toy deviance shifted by -n_params (and also report unshifted).
    devs_ss = np.empty(n_toys)
    devs_os = np.empty(n_toys)
    for it in range(n_toys):
        y_ss_t = rng.poisson(mu_ss)
        y_os_t = rng.poisson(mu_os)
        devs_ss[it] = _dev(y_ss_t, mu_ss)
        devs_os[it] = _dev(y_os_t, mu_os)
    devs_tot = devs_ss + devs_os
    # Subtract expected df reduction from free parameters for total deviance
    n_free = res["n_pou"] + (1 if res["r_prior"] is not None else 0)
    devs_tot_adj = devs_tot - n_free
    p_raw = float(np.mean(devs_tot >= res["dev_tot"]))
    p_adj = float(np.mean(devs_tot_adj >= res["dev_tot"]))
    return {
        "obs_dev": res["dev_tot"],
        "toy_mean": float(devs_tot.mean()),
        "toy_mean_adj": float(devs_tot_adj.mean()),
        "toy_std": float(devs_tot.std()),
        "p_toy_unshifted": p_raw,
        "p_toy_df_adj": p_adj,
    }


def dense_refit_toy_pvalue(
    v_ss,
    w_ss,
    axes_ss,
    v_os,
    w_os,
    axes_os,
    order=1,
    per_eta_slope=True,
    n_toys=400,
    seed=42,
):
    """Exact refitted toy p-value on the dense (eta_6, pt_9) simultaneous SS+OS grid
    (108 bins, ~13 effective MC events/bin) using fast analytic Poisson MLE refits."""
    # Project to (eta, pt)
    vs = v_ss.sum(axis=(2, 3))
    ws = w_ss.sum(axis=(2, 3))
    vo = v_os.sum(axis=(2, 3))
    wo = w_os.sum(axis=(2, 3))
    w0 = float((ws.sum() + wo.sum()) / (vs.sum() + vo.sum()))
    ys = vs / w0
    yo = vo / w0

    neta, npt = ys.shape
    pt_edges = np.asarray(axes_ss[1].edges, dtype=np.float64)
    pt_w = np.diff(pt_edges)
    pt_c = 0.5 * (pt_edges[:-1] + pt_edges[1:])
    t = 2.0 * (pt_c - pt_edges[0]) / (pt_edges[-1] - pt_edges[0]) - 1.0
    p1 = (t - t.mean()) / np.std(t)
    basis = [p1]
    if order >= 2:
        p2 = t**2 - np.mean(t**2)
        p2 = p2 - (p2 @ p1) / (p1 @ p1) * p1
        p2 = p2 / np.sqrt(np.mean(p2**2))
        basis.append(p2)

    vol = pt_w[None, :]  # eta widths are equal (0.8)

    def _eval(theta):
        lnA = theta[:neta][:, None]
        idx = neta
        expo = np.broadcast_to(lnA, (neta, npt)).copy()
        for k in range(order):
            if per_eta_slope:
                ck = theta[idx : idx + neta][:, None]
                idx += neta
            else:
                ck = theta[idx]
                idx += 1
            expo += ck * basis[k][None, :]
        lnR = theta[idx]
        mu_s = vol * np.exp(expo)
        mu_o = vol * np.exp(expo + lnR)
        return mu_s, mu_o

    def _fit_one(y_s, y_o, theta0):
        def _nll(th):
            ms, mo = _eval(th)
            return float(
                np.sum(ms - y_s * np.log(np.maximum(ms, 1e-30)))
                + np.sum(mo - y_o * np.log(np.maximum(mo, 1e-30)))
            )

        r = optimize.minimize(_nll, theta0, method="BFGS", options={"gtol": 1e-8})
        ms, mo = _eval(r.x)

        def _dev(y, m):
            msk = y > 0
            return float(
                2.0
                * np.sum(
                    np.where(
                        msk,
                        y * np.log(np.maximum(y, 1e-30) / np.maximum(m, 1e-30)),
                        0.0,
                    )
                    - (y - m)
                )
            )

        return r.x, ms, mo, _dev(y_s, ms) + _dev(y_o, mo)

    n_slope = neta if per_eta_slope else 1
    th0 = np.zeros(neta + order * n_slope + 1)
    th0[neta : neta + n_slope] = -0.85
    th0[-1] = np.log(2.0)

    th_obs, ms_obs, mo_obs, dev_obs = _fit_one(ys, yo, th0)
    ndof = 2 * neta * npt - len(th_obs)
    p_asymp = float(stats.chi2.sf(dev_obs, ndof))

    # Also exact weighted-MC chi2 using true bin variances
    # Use model variance w0 * mu (exact variance under H0)
    chi2_obs = float(
        np.sum((ys - ms_obs) ** 2 / ms_obs) + np.sum((yo - mo_obs) ** 2 / mo_obs)
    )
    p_chi2_asymp = float(stats.chi2.sf(chi2_obs, ndof))

    # Refitted Poisson toys at effective counts
    rng = np.random.default_rng(seed)
    toy_devs = np.empty(n_toys)
    for it in range(n_toys):
        yt_s = rng.poisson(ms_obs)
        yt_o = rng.poisson(mo_obs)
        _, _, _, toy_devs[it] = _fit_one(yt_s, yt_o, th_obs)
    p_toy = float(np.mean(toy_devs >= dev_obs))

    # Also check actual compound-Poisson (random per-event weight ~ Gamma with mean=1, CV=0.5)
    # Empirical weight variance: check Var(w_event)/E[w_event]^2 from single-event bins
    return {
        "dev_obs": dev_obs,
        "chi2_obs": chi2_obs,
        "ndof": ndof,
        "p_dev_asymp": p_asymp,
        "p_chi2_asymp": p_chi2_asymp,
        "p_toy_refit": p_toy,
        "toy_mean": float(toy_devs.mean()),
        "R_os_ss": float(np.exp(th_obs[-1])),
        "slopes": th_obs[neta : neta + n_slope].tolist(),
        "ms_obs": ms_obs * w0,
        "mo_obs": mo_obs * w0,
        "vs": vs,
        "vo": vo,
        "ws": ws,
        "wo": wo,
        "w0": w0,
    }


def main():
    with open(CACHE_PATH, "rb") as f:
        cache = pickle.load(f)
    r_sf = np.load(RSF_PATH)

    h_ss = cache["ss_all"]["QCD"]["failHLT"]
    h_os = cache["os_qcd"]["QCD"]["failHLT"]

    # Uncorrupt by dividing out the 4D iter2 prompt-SF distortion
    v_ss_4d = h_ss.values() / r_sf
    w_ss_4d = h_ss.variances() / (r_sf**2)
    v_os_4d = h_os.values() / r_sf
    w_os_4d = h_os.variances() / (r_sf**2)

    neff_ss = v_ss_4d.sum() ** 2 / w_ss_4d.sum()
    neff_os = v_os_4d.sum() ** 2 / w_os_4d.sum()
    r_true = v_os_4d.sum() / v_ss_4d.sum()
    r_err = r_true * np.hypot(
        np.sqrt(w_os_4d.sum()) / v_os_4d.sum(), np.sqrt(w_ss_4d.sum()) / v_ss_4d.sum()
    )
    print("=" * 80)
    print("QCD MC failHLT (uncorrupted, prompt-SF bug stripped)")
    print(
        f"  SS: sumw={v_ss_4d.sum():.1f}, Neff={neff_ss:.1f}, w0={w_ss_4d.sum()/v_ss_4d.sum():.2f}"
    )
    print(
        f"  OS: sumw={v_os_4d.sum():.1f}, Neff={neff_os:.1f}, w0={w_os_4d.sum()/v_os_4d.sum():.2f}"
    )
    print(f"  True R_OS/SS = {r_true:.3f} +/- {r_err:.3f}")
    print("=" * 80)

    # 1. Dense (eta_6, pt_9) simultaneous SS+OS closure with exact refitted toys
    v_ss_69, w_ss_69, ax_ss_69 = rebin_4d(
        v_ss_4d, w_ss_4d, eta_factor=8, pt_edges_out=PT_COARSE_EDGES
    )
    v_os_69, w_os_69, ax_os_69 = rebin_4d(
        v_os_4d, w_os_4d, eta_factor=8, pt_edges_out=PT_COARSE_EDGES
    )
    print(
        "\n--- 1. Dense 2D (6 eta x 9 pt) simultaneous SS+OS fit (108 bins, Neff~13/bin) ---"
    )
    dense_results = {}
    for label, order, per_eta in [
        ("order1_globalSlope", 1, False),
        ("order1_perEtaSlope", 1, True),
        ("order2_globalSlope", 2, False),
        ("order2_perEtaSlope", 2, True),
    ]:
        dr = dense_refit_toy_pvalue(
            v_ss_69,
            w_ss_69,
            ax_ss_69,
            v_os_69,
            w_os_69,
            ax_os_69,
            order=order,
            per_eta_slope=per_eta,
            n_toys=400,
        )
        dense_results[label] = dr
        print(
            f"  {label:20s}: dev/ndof = {dr['dev_obs']:6.2f}/{dr['ndof']:3d} "
            f"(p_asymp={dr['p_dev_asymp']:.3f}, p_toy_refit={dr['p_toy_refit']:.3f}), "
            f"chi2/ndof = {dr['chi2_obs']:6.2f}/{dr['ndof']:3d} (p={dr['p_chi2_asymp']:.3f}), "
            f"R={dr['R_os_ss']:.3f}"
        )
    # Nested LRT p-values on the dense 2D grid
    d_o1g = dense_results["order1_globalSlope"]["dev_obs"]
    d_o1e = dense_results["order1_perEtaSlope"]["dev_obs"]
    d_o2g = dense_results["order2_globalSlope"]["dev_obs"]
    print(
        f"  LRT (order1 global -> per-eta, 5 dof): dDev = {d_o1g - d_o1e:.2f}, p = {stats.chi2.sf(d_o1g - d_o1e, 5):.3f}"
    )
    print(
        f"  LRT (order1 global -> order2 global, 1 dof): dDev = {d_o1g - d_o2g:.2f}, p = {stats.chi2.sf(d_o1g - d_o2g, 1):.3f}"
    )

    # 2. Exact rabbit AxisExpPolyModel simultaneous fits on the real 4D grids
    print(
        "\n--- 2. Rabbit AxisExpPolyModel simultaneous 4D fits (SS coarse + OS fine/coarse) ---"
    )
    v_os_fine, w_os_fine, ax_os_fine = rebin_4d(
        v_os_4d, w_os_4d, eta_factor=1, pt_edges_out=PT_FINE_EDGES
    )
    v_ss_69_10u_2q, w_ss_69_10u_2q, ax_ss_69_10u_2q = rebin_4d(
        v_ss_4d,
        w_ss_4d,
        eta_factor=8,
        pt_edges_out=PT_COARSE_EDGES,
        ut_groups=None,
        merge_charge=False,
    )
    v_ss_89_10u_2q, w_ss_89_10u_2q, ax_ss_89_10u_2q = rebin_4d(
        v_ss_4d,
        w_ss_4d,
        eta_factor=6,
        pt_edges_out=PT_COARSE_EDGES,
        ut_groups=None,
        merge_charge=False,
    )
    v_ss_89_6u_2q, w_ss_89_6u_2q, ax_ss_89_6u_2q = rebin_4d(
        v_ss_4d,
        w_ss_4d,
        eta_factor=6,
        pt_edges_out=PT_COARSE_EDGES,
        ut_groups=UT_6_GROUPS,
        merge_charge=False,
    )
    v_os_fine_6u, w_os_fine_6u, ax_os_fine_6u = rebin_4d(
        v_os_4d,
        w_os_4d,
        eta_factor=1,
        pt_edges_out=PT_FINE_EDGES,
        ut_groups=UT_6_GROUPS,
        merge_charge=False,
    )

    rabbit_configs = [
        (
            "6eta,10uT | o1 global",
            8,
            v_ss_69_10u_2q,
            w_ss_69_10u_2q,
            ax_ss_69_10u_2q,
            v_os_fine,
            w_os_fine,
            ax_os_fine,
            "eta,recoUT_quantile",
            1,
            ["none"],
        ),
        (
            "6eta,10uT | o1 per-eta",
            8,
            v_ss_69_10u_2q,
            w_ss_69_10u_2q,
            ax_ss_69_10u_2q,
            v_os_fine,
            w_os_fine,
            ax_os_fine,
            "eta,recoUT_quantile",
            1,
            ["eta"],
        ),
        (
            "6eta,10uT | o1 per-uT",
            8,
            v_ss_69_10u_2q,
            w_ss_69_10u_2q,
            ax_ss_69_10u_2q,
            v_os_fine,
            w_os_fine,
            ax_os_fine,
            "eta,recoUT_quantile",
            1,
            ["recoUT_quantile"],
        ),
        (
            "6eta,10uT | o2 per-uT,per-uT",
            8,
            v_ss_69_10u_2q,
            w_ss_69_10u_2q,
            ax_ss_69_10u_2q,
            v_os_fine,
            w_os_fine,
            ax_os_fine,
            "eta,recoUT_quantile",
            2,
            ["recoUT_quantile", "recoUT_quantile"],
        ),
        (
            "8eta,10uT | o2 per-uT,per-uT",
            6,
            v_ss_89_10u_2q,
            w_ss_89_10u_2q,
            ax_ss_89_10u_2q,
            v_os_fine,
            w_os_fine,
            ax_os_fine,
            "eta,recoUT_quantile",
            2,
            ["recoUT_quantile", "recoUT_quantile"],
        ),
        (
            "8eta,6uT  | o1 per-uT",
            6,
            v_ss_89_6u_2q,
            w_ss_89_6u_2q,
            ax_ss_89_6u_2q,
            v_os_fine_6u,
            w_os_fine_6u,
            ax_os_fine_6u,
            "eta,recoUT_quantile",
            1,
            ["recoUT_quantile"],
        ),
        (
            "8eta,6uT  | o2 per-uT,per-uT",
            6,
            v_ss_89_6u_2q,
            w_ss_89_6u_2q,
            ax_ss_89_6u_2q,
            v_os_fine_6u,
            w_os_fine_6u,
            ax_os_fine_6u,
            "eta,recoUT_quantile",
            2,
            ["recoUT_quantile", "recoUT_quantile"],
        ),
    ]

    rabbit_results = {}
    for (
        label,
        eta_fac,
        vss,
        wss,
        axss,
        vos,
        wos,
        axos,
        cell_csv,
        order,
        ord_list,
    ) in rabbit_configs:
        res = build_and_fit_rabbit(
            vss,
            wss,
            axss,
            vos,
            wos,
            axos,
            cell_axes_csv=cell_csv,
            order=order,
            order_axes_csv=ord_list,
            r_os_ss_init=r_true,
            r_prior=1.25,
            scale_to_neff=True,
        )
        toy = compound_poisson_toy_pvalue(res, n_toys=400)
        res["toy_4d"] = toy

        n_eta_c = 48 // eta_fac
        n_ut = vos.shape[2]
        mu_os_c, _, _ = rebin_4d(
            res["mu_os"], res["mu_os"], eta_factor=eta_fac, pt_edges_out=PT_COARSE_EDGES
        )
        v_os_c, w_os_c, _ = rebin_4d(
            vos, wos, eta_factor=eta_fac, pt_edges_out=PT_COARSE_EDGES
        )

        # Effective parameter counts on each projection
        n_shape_etapt = sum(n_eta_c if a == "eta" else 1 for a in ord_list)
        n_shape_utpt = sum(n_ut if a == "recoUT_quantile" else 1 for a in ord_list)

        # Simultaneous 2D (eta_c, pt_9) SS + OS
        v_2d = np.stack([vss.sum(axis=(2, 3)), v_os_c.sum(axis=(2, 3))], axis=0)
        w_2d = np.stack([wss.sum(axis=(2, 3)), w_os_c.sum(axis=(2, 3))], axis=0)
        m_2d = np.stack(
            [res["mu_ss"].sum(axis=(2, 3)), mu_os_c.sum(axis=(2, 3))], axis=0
        )
        gof_2d_etapt = projected_chisq(
            v_2d, w_2d, m_2d, sum_axes=(), n_eff_params=n_eta_c + n_shape_etapt + 1
        )

        # Simultaneous 2D (uT, pt_9) SS + OS
        v_utpt = np.stack([vss.sum(axis=(0, 3)), v_os_c.sum(axis=(0, 3))], axis=0)
        w_utpt = np.stack([wss.sum(axis=(0, 3)), w_os_c.sum(axis=(0, 3))], axis=0)
        m_utpt = np.stack(
            [res["mu_ss"].sum(axis=(0, 3)), mu_os_c.sum(axis=(0, 3))], axis=0
        )
        gof_2d_utpt = projected_chisq(
            v_utpt, w_utpt, m_utpt, sum_axes=(), n_eff_params=n_ut + n_shape_utpt + 1
        )

        # 1D projections in OS and SS
        gof_os_pt = projected_chisq(
            vos, wos, res["mu_os"], sum_axes=(0, 2, 3), n_eff_params=1 + order
        )
        gof_ss_pt = projected_chisq(
            vss, wss, res["mu_ss"], sum_axes=(0, 2, 3), n_eff_params=1 + order
        )
        gof_os_eta48 = projected_chisq(
            vos, wos, res["mu_os"], sum_axes=(1, 2, 3), n_eff_params=n_eta_c
        )
        gof_os_q = projected_chisq(
            vos, wos, res["mu_os"], sum_axes=(0, 1, 2), n_eff_params=1
        )
        gof_ss_q = projected_chisq(
            vss, wss, res["mu_ss"], sum_axes=(0, 1, 2), n_eff_params=1
        )

        res["gof"] = {
            "2d_etapt_both": gof_2d_etapt,
            "2d_utpt_both": gof_2d_utpt,
            "os_pt17": gof_os_pt,
            "ss_pt9": gof_ss_pt,
            "os_eta48": gof_os_eta48,
            "os_q": gof_os_q,
            "ss_q": gof_ss_q,
        }
        rabbit_results[label] = res

        r_pull = [
            f"{n.replace('FakeQCD_', '')}={v:+.3f}±{e:.3f}"
            for n, v, e in zip(res["param_names"], res["x_val"], res["x_err"])
            if n.startswith("CMS_FakeQCD")
        ]
        print(f"\n  [{label}]")
        print(
            f"    edmval = {res['edmval']:.2e}, n_params = {res['n_params']}, dev_4d = {res['dev_tot']:.1f} (toy p_df_adj = {toy['p_toy_df_adj']:.3f}), {', '.join(r_pull)}"
        )
        print(
            f"    2D (eta{n_eta_c} x pt9, SS+OS): chi2/ndf={gof_2d_etapt['chi2']:5.1f}/{gof_2d_etapt['ndof']:3d} (p={gof_2d_etapt['p_chi2']:.3f}), dev/ndf={gof_2d_etapt['dev']:5.1f}/{gof_2d_etapt['ndof']:3d} (p={gof_2d_etapt['p_dev']:.3f})"
        )
        print(
            f"    2D (uT{n_ut:<2d} x pt9, SS+OS):  chi2/ndf={gof_2d_utpt['chi2']:5.1f}/{gof_2d_utpt['ndof']:3d} (p={gof_2d_utpt['p_chi2']:.3f}), dev/ndf={gof_2d_utpt['dev']:5.1f}/{gof_2d_utpt['ndof']:3d} (p={gof_2d_utpt['p_dev']:.3f})"
        )
        print(
            f"    1D OS pt17:  chi2/ndf={gof_os_pt['chi2']:4.1f}/{gof_os_pt['ndof']:2d} (p={gof_os_pt['p_chi2']:.3f}) | SS pt9: chi2/ndf={gof_ss_pt['chi2']:4.1f}/{gof_ss_pt['ndof']:2d} (p={gof_ss_pt['p_chi2']:.3f}) | OS eta48: chi2/ndf={gof_os_eta48['chi2']:4.1f}/{gof_os_eta48['ndof']:2d} (p={gof_os_eta48['p_chi2']:.3f})"
        )

    out_pkl = (
        "/home/submit/david_w/.gemini/antigravity-cli/brain/"
        "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/qcd_mc_closure_results.pkl"
    )
    with open(out_pkl, "wb") as f:
        pickle.dump(
            {
                "dense": dense_results,
                "rabbit": rabbit_results,
                "r_true": r_true,
                "r_err": r_err,
            },
            f,
        )
    print(f"\nSaved full results to {out_pkl}")


if __name__ == "__main__":
    main()
