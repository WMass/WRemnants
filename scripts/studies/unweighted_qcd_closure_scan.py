#!/usr/bin/env python3
"""High-statistics, strictly UNWEIGHTED (weight = 1.0) simultaneous OS + SS
QCD MC closure & goodness-of-fit scan for AxisExpPolyModel.

Uses unweighted histograms from make_unweighted_qcd_hists.py (primarily
bothID_noTrig_noIso, ~20k unweighted events -> Data-like statistical power
with exact Poisson variance Var = N, plus checks on bothID_failHLT_noIso and
failHLT_exact).

Scans:
  - eta granularity in SS: 6, 8, 12, 16, 24, 48 bins (mapped onto 48-eta OS)
  - uT granularity in SS: 6 vs 10 bins (mapped onto 10-uT OS)
  - Polynomial order & grouping: o1 global, o1 per-eta, o1 per-uT, o2 per-uT,
    o2 (poly1=eta,uT; poly2=uT), o2 (poly1=eta,uT; poly2=eta,uT), o3 per-uT
  - Also checks OS vs SS shape & R_OS/SS constancy across eta, pt, uT, charge.
"""

import os
import pickle
import sys
import tempfile

import hist
import numpy as np
from scipy import stats

sys.path.insert(0, "/work/submit/david_w/WRemnants/scripts/studies")
from qcd_mc_failhlt_exppoly_closure import (
    PT_COARSE_EDGES,
    PT_FINE_EDGES,
    UT_6_GROUPS,
    make_fitter_options,
    phase_space_volume,
    rebin_4d,
)

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model

HIST_PKL = (
    "/ceph/submit/data/user/d/david_w/WMassAnalysis/histmaker_results/"
    "261211_unweighted_qcd_closure/unweighted_qcd_hists.pkl"
)


def check_os_ss_constancy(v_ss, v_os, name):
    """Exact Poisson contingency-table chi2 testing whether R_OS/SS is constant
    across eta (8 bins), pt (9 bins), recoUT_quantile (10 bins), and charge (2 bins)."""
    r_tot = v_os.sum() / v_ss.sum()
    r_err = r_tot * np.hypot(1.0 / np.sqrt(v_os.sum()), 1.0 / np.sqrt(v_ss.sum()))
    print(
        f"\n=== Unweighted {name}: N_SS = {v_ss.sum():.0f}, N_OS = {v_os.sum():.0f}, R_OS/SS = {r_tot:.3f} +/- {r_err:.3f} ==="
    )

    # Rebin to (8 eta, 9 pt, 10 uT, 2 q) for clean marginal checks
    vs89, _, _ = rebin_4d(v_ss, v_ss, eta_factor=6, pt_edges_out=PT_COARSE_EDGES)
    vo89, _, _ = rebin_4d(v_os, v_os, eta_factor=6, pt_edges_out=PT_COARSE_EDGES)

    out = {
        "N_ss": float(v_ss.sum()),
        "N_os": float(v_os.sum()),
        "R": float(r_tot),
        "R_err": float(r_err),
    }
    for ax_name, sum_axes in [
        ("eta (8 bins)", (1, 2, 3)),
        ("pt (9 bins)", (0, 2, 3)),
        ("uT (10 bins)", (0, 1, 3)),
        ("charge (2 bins)", (0, 1, 2)),
    ]:
        s = vs89.sum(axis=sum_axes)
        o = vo89.sum(axis=sum_axes)
        # 2xK contingency table chi2 (exact test of shape identity OS vs SS)
        tot = s + o
        es = tot * (s.sum() / tot.sum())
        eo = tot * (o.sum() / tot.sum())
        chi2 = float(
            np.sum(
                (s - es) ** 2 / np.maximum(es, 1e-12)
                + (o - eo) ** 2 / np.maximum(eo, 1e-12)
            )
        )
        ndof = len(s) - 1
        p = float(stats.chi2.sf(chi2, ndof))
        ratios = np.divide(o, s, out=np.full_like(o, np.nan), where=s > 0)
        print(
            f"  OS/SS constancy vs {ax_name:16s}: chi2/ndf = {chi2:5.1f}/{ndof:2d} (p={p:.4f}) | R = {np.round(ratios, 2)}"
        )
        out[ax_name] = {"chi2": chi2, "ndof": ndof, "p": p, "R": ratios}
    return out


def fit_unweighted_rabbit(
    v_ss_4d,
    v_os_4d,
    label,
    ss_eta_factor=6,
    ss_ut_groups=None,
    ss_pt_edges=PT_COARSE_EDGES,
    order=2,
    order_axes_list=None,
    r_prior=1.25,
    n_toys=300,
):
    v_ss, _, ax_ss = rebin_4d(
        v_ss_4d,
        v_ss_4d,
        eta_factor=ss_eta_factor,
        pt_edges_out=ss_pt_edges,
        ut_groups=ss_ut_groups,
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
            "CMS_FakeQCD_OSSS", "FakeQCD", "os_qcd", r_prior, constrained=True
        )
        writer.write(outfolder=outdir, outfilename="unw_qcd")
        indata = inputdata.FitInputData(os.path.join(outdir, "unw_qcd.hdf5"))

        order_args = order_axes_list or ["none"]
        model = load_model(
            "wremnants.postprocessing.insitu_axes.InsituProbeModel",
            indata,
            "ss_qcd,os_qcd",
            "FakeQCD",
            "pt",
            "eta,recoUT_quantile",
            str(order),
            *order_args,
        )
        f = fitter.Fitter(indata, model, make_fitter_options(noBinByBinStat=True))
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

        dev_ss = _dev(v_ss, mu_ss)
        dev_os = _dev(v_os, mu_os)
        dev_tot = dev_ss + dev_os

        # Exact Poisson toy-calibrated p-value on the full 4D grid (df-adjusted)
        rng = np.random.default_rng(42)
        n_free = model.npou + 1
        toy_tot = np.empty(n_toys)
        for it in range(n_toys):
            toy_tot[it] = (
                _dev(rng.poisson(mu_ss), mu_ss)
                + _dev(rng.poisson(mu_os), mu_os)
                - n_free
            )
        p_4d_toy = float(np.mean(toy_tot >= dev_tot))

        # Well-populated projected chi2 / deviance p-values (exact Poisson, weight = 1!)
        n_eta_c = 48 // ss_eta_factor
        n_ut_ss = v_ss.shape[2]
        mu_os_c, _, _ = rebin_4d(
            mu_os,
            mu_os,
            eta_factor=ss_eta_factor,
            pt_edges_out=PT_COARSE_EDGES,
            ut_groups=ss_ut_groups,
        )
        v_os_c, _, _ = rebin_4d(
            v_os,
            v_os,
            eta_factor=ss_eta_factor,
            pt_edges_out=PT_COARSE_EDGES,
            ut_groups=ss_ut_groups,
        )
        mu_os_89, _, _ = rebin_4d(
            mu_os, mu_os, eta_factor=6, pt_edges_out=PT_COARSE_EDGES
        )
        v_os_89, _, _ = rebin_4d(v_os, v_os, eta_factor=6, pt_edges_out=PT_COARSE_EDGES)

        def _gof(y, m, n_eff_par):
            chi2 = float(np.sum((y - m) ** 2 / np.maximum(m, 1e-12)))
            dev = _dev(y, m)
            ndof = max(1, y.size - n_eff_par)
            return {
                "chi2": chi2,
                "dev": dev,
                "ndof": ndof,
                "p_chi2": float(stats.chi2.sf(chi2, ndof)),
                "p_dev": float(stats.chi2.sf(dev, ndof)),
            }

        # Effective parameter counts on projections
        n_sh_eta = sum(n_eta_c if "eta" in a else 1 for a in order_args)
        n_sh_ut = sum(n_ut_ss if "recoUT_quantile" in a else 1 for a in order_args)

        # 2D (eta_c x pt_9) SS+OS
        gof_etapt = _gof(
            np.stack([v_ss.sum(axis=(2, 3)), v_os_c.sum(axis=(2, 3))]),
            np.stack([mu_ss.sum(axis=(2, 3)), mu_os_c.sum(axis=(2, 3))]),
            n_eta_c + n_sh_eta + 1,
        )
        # 2D (uT_10 x pt_9) OS (tests OS 10-uT closure even when SS uses 6 uT!)
        gof_os_utpt = _gof(
            v_os_89.sum(axis=(0, 3)),
            mu_os_89.sum(axis=(0, 3)),
            min(10, n_ut_ss) + n_sh_ut,
        )
        # 2D (uT_ss x pt_9) SS+OS
        gof_utpt_both = _gof(
            np.stack([v_ss.sum(axis=(0, 3)), v_os_c.sum(axis=(0, 3))]),
            np.stack([mu_ss.sum(axis=(0, 3)), mu_os_c.sum(axis=(0, 3))]),
            n_ut_ss + n_sh_ut + 1,
        )
        # 1D OS pt17, SS pt9, OS eta48, OS uT10
        gof_os_pt = _gof(v_os.sum(axis=(0, 2, 3)), mu_os.sum(axis=(0, 2, 3)), 1 + order)
        gof_ss_pt = _gof(v_ss.sum(axis=(0, 2, 3)), mu_ss.sum(axis=(0, 2, 3)), 1 + order)
        gof_os_eta48 = _gof(
            v_os.sum(axis=(1, 2, 3)), mu_os.sum(axis=(1, 2, 3)), n_eta_c
        )
        gof_os_ut10 = _gof(v_os.sum(axis=(0, 1, 3)), mu_os.sum(axis=(0, 1, 3)), n_ut_ss)
        # 2D (eta_8 x uT_10) OS (tests fine eta x uT non-factorization!)
        gof_os_etaut = _gof(
            v_os_89.sum(axis=(1, 3)),
            mu_os_89.sum(axis=(1, 3)),
            min(8, n_eta_c) * min(10, n_ut_ss),
        )

        x_val = f.x.numpy()
        x_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
        p_names = [p.decode() if isinstance(p, bytes) else str(p) for p in model.params]
        s_names = [s.decode() if isinstance(s, bytes) else str(s) for s in indata.systs]
        r_pull = float(x_val[-1])
        r_pull_e = float(x_err[-1])

        print(
            f"  [{label:36s}] npar={model.npou+1:3d}, edm={float(edmval):.1e} | "
            f"4D_toy_p={p_4d_toy:.3f} | "
            f"eta*pt:{gof_etapt['chi2']:5.1f}/{gof_etapt['ndof']:3d}(p={gof_etapt['p_chi2']:.3f}) | "
            f"uT*pt:{gof_utpt_both['chi2']:5.1f}/{gof_utpt_both['ndof']:3d}(p={gof_utpt_both['p_chi2']:.3f}) | "
            f"OS_pt17:p={gof_os_pt['p_chi2']:.3f} | "
            f"OS_eta48:{gof_os_eta48['chi2']:5.1f}/{gof_os_eta48['ndof']:2d}(p={gof_os_eta48['p_chi2']:.3f}) | "
            f"OS_uT10:{gof_os_ut10['chi2']:4.1f}/{gof_os_ut10['ndof']:2d}(p={gof_os_ut10['p_chi2']:.3f})",
            flush=True,
        )

        return {
            "label": label,
            "n_params": model.npou + 1,
            "edmval": float(edmval),
            "dev_ss": dev_ss,
            "dev_os": dev_os,
            "dev_tot": dev_tot,
            "p_4d_toy": p_4d_toy,
            "r_pull": (r_pull, r_pull_e),
            "gof": {
                "etapt_both": gof_etapt,
                "utpt_both": gof_utpt_both,
                "os_utpt10": gof_os_utpt,
                "os_pt17": gof_os_pt,
                "ss_pt9": gof_ss_pt,
                "os_eta48": gof_os_eta48,
                "os_ut10": gof_os_ut10,
                "os_etaut": gof_os_etaut,
            },
            "v_ss": v_ss,
            "v_os": v_os,
            "mu_ss": mu_ss,
            "mu_os": mu_os,
            "param_names": p_names + s_names,
            "x_val": x_val,
            "x_err": x_err,
        }


def main():
    with open(HIST_PKL, "rb") as f:
        hists = pickle.load(f)

    print("=" * 105)
    print("HIGH-STATISTICS STRICTLY UNWEIGHTED (weight = 1.0) QCD MC CLOSURE TEST")
    print("=" * 105)
    constancy = {}
    for sel in [
        "bothID_noTrig_noIso",
        "bothID_oneIso_noTrig",
        "bothID_failHLT_noIso",
        "failHLT_exact",
    ]:
        vs = hists[f"{sel}_SS"].values()
        vo = hists[f"{sel}_OS"].values()
        if vs.sum() > 0 and vo.sum() > 0:
            constancy[sel] = check_os_ss_constancy(vs, vo, sel)

    # Primary high-stat benchmark: bothID_noTrig_noIso (strictly unweighted, ~Data-level stats!)
    v_ss = hists["bothID_noTrig_noIso_SS"].values()
    v_os = hists["bothID_noTrig_noIso_OS"].values()

    print(
        "\n--- Simultaneous OS + SS AxisExpPolyModel Scan on unweighted bothID_noTrig_noIso ---"
    )
    configs = [
        # 1. Order & shape grouping scan at 8eta, 10uT
        ("8eta,  10uT | o1 global", 6, None, 1, ["none"]),
        ("8eta,  10uT | o1 per-eta", 6, None, 1, ["eta"]),
        ("8eta,  10uT | o1 per-uT", 6, None, 1, ["recoUT_quantile"]),
        ("8eta,  10uT | o2 per-uT", 6, None, 2, ["recoUT_quantile", "recoUT_quantile"]),
        (
            "8eta,  10uT | o2 (p1:eta,uT; p2:uT)",
            6,
            None,
            2,
            ["eta,recoUT_quantile", "recoUT_quantile"],
        ),
        (
            "8eta,  10uT | o2 per-(eta,uT)",
            6,
            None,
            2,
            ["eta,recoUT_quantile", "eta,recoUT_quantile"],
        ),
        (
            "8eta,  10uT | o3 per-uT",
            6,
            None,
            3,
            ["recoUT_quantile", "recoUT_quantile", "recoUT_quantile"],
        ),
        # 2. Eta granularity scan with o2 per-uT (10 uT and 6 uT)
        ("6eta,  10uT | o2 per-uT", 8, None, 2, ["recoUT_quantile", "recoUT_quantile"]),
        ("12eta, 10uT | o2 per-uT", 4, None, 2, ["recoUT_quantile", "recoUT_quantile"]),
        ("16eta, 10uT | o2 per-uT", 3, None, 2, ["recoUT_quantile", "recoUT_quantile"]),
        ("24eta, 10uT | o2 per-uT", 2, None, 2, ["recoUT_quantile", "recoUT_quantile"]),
        ("48eta, 10uT | o2 per-uT", 1, None, 2, ["recoUT_quantile", "recoUT_quantile"]),
        # 3. 6 uT in SS -> 10 uT in OS scan across eta
        (
            "8eta,  6uT  | o2 per-uT",
            6,
            UT_6_GROUPS,
            2,
            ["recoUT_quantile", "recoUT_quantile"],
        ),
        (
            "12eta, 6uT  | o2 per-uT",
            4,
            UT_6_GROUPS,
            2,
            ["recoUT_quantile", "recoUT_quantile"],
        ),
        (
            "16eta, 6uT  | o2 per-uT",
            3,
            UT_6_GROUPS,
            2,
            ["recoUT_quantile", "recoUT_quantile"],
        ),
        (
            "24eta, 6uT  | o2 per-uT",
            2,
            UT_6_GROUPS,
            2,
            ["recoUT_quantile", "recoUT_quantile"],
        ),
    ]

    results_bothID = {}
    for lbl, ef, utg, order, olist in configs:
        results_bothID[lbl] = fit_unweighted_rabbit(
            v_ss,
            v_os,
            lbl,
            ss_eta_factor=ef,
            ss_ut_groups=utg,
            order=order,
            order_axes_list=olist,
        )

    # Also check bothID_failHLT_noIso (keeps trigger-gap eta structure!)
    v_ss_hlt = hists["bothID_failHLT_noIso_SS"].values()
    v_os_hlt = hists["bothID_failHLT_noIso_OS"].values()
    results_hlt_noiso = {}
    if v_ss_hlt.sum() >= 200:
        print(
            "\n--- Simultaneous OS + SS Scan on unweighted bothID_failHLT_noIso (keeps HLT gap structure!) ---"
        )
        for lbl, ef, utg, order, olist in [
            ("6eta,  6uT  | o1 global", 8, UT_6_GROUPS, 1, ["none"]),
            (
                "8eta,  6uT  | o2 per-uT",
                6,
                UT_6_GROUPS,
                2,
                ["recoUT_quantile", "recoUT_quantile"],
            ),
            (
                "12eta, 6uT  | o2 per-uT",
                4,
                UT_6_GROUPS,
                2,
                ["recoUT_quantile", "recoUT_quantile"],
            ),
            (
                "16eta, 6uT  | o2 per-uT",
                3,
                UT_6_GROUPS,
                2,
                ["recoUT_quantile", "recoUT_quantile"],
            ),
            (
                "24eta, 6uT  | o2 per-uT",
                2,
                UT_6_GROUPS,
                2,
                ["recoUT_quantile", "recoUT_quantile"],
            ),
        ]:
            results_hlt_noiso[lbl] = fit_unweighted_rabbit(
                v_ss_hlt,
                v_os_hlt,
                lbl,
                ss_eta_factor=ef,
                ss_ut_groups=utg,
                order=order,
                order_axes_list=olist,
            )

    out_pkl = (
        "/home/submit/david_w/.gemini/antigravity-cli/brain/"
        "4df9df7c-7230-4b02-99ac-d01251da7113/scratch/unweighted_qcd_closure_results.pkl"
    )
    with open(out_pkl, "wb") as f:
        pickle.dump(
            {
                "constancy": constancy,
                "bothID_noTrig_noIso": results_bothID,
                "bothID_failHLT_noIso": results_hlt_noiso,
            },
            f,
        )
    print(f"\nSaved unweighted QCD closure results to {out_pkl}")


if __name__ == "__main__":
    main()
