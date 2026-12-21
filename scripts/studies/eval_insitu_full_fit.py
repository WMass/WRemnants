#!/usr/bin/env python3
"""Evaluate full 8-channel W+Z+SS in-situ efficiency fit (exact Newton converged):
- Global and per-channel saturated 2*deltaNLL, ndof, asymptotic & exact MC p-values
- Per-channel 1D / 2D projected Data/Pred chi2 and p-values
- Complete pulls & constraints audit (Fake OSSS, Top, backgrounds, largest pulls, W mass)
- Comparison of massShiftW100MeV and effInsitu* against previous baseline fit
- Saves compact postfit projections & diagnostics to scratch for CMS plotting
"""

import os
import pickle
from types import SimpleNamespace

import h5py
import numpy as np
from scipy import stats

from rabbit import fitter, inputdata
from rabbit.param_models import helpers as ph
from rabbit.regularization import helpers as rh
from wums import ioutils

CARD = "/ceph/submit/data/user/d/david_w/WMassAnalysis/rabbit_results/261212_inSitu_analyticFakes_WZ/Combination_ZMassDileptonWMass/Combination.hdf5"
FITRES = "/ceph/submit/data/user/d/david_w/WMassAnalysis/rabbit_results/261212_inSitu_analyticFakes_WZ/Combination_ZMassDileptonWMass/fitresults_full_analyticFakes_exact.hdf5"
OLD_FITRES = "/ceph/submit/data/user/d/david_w/AlphaS/rabbit_results/260909_inSituBound_iter2_WZ/Combination_ZMassDileptonWMass/fitresults_hess_iter2.hdf5"
SCRATCH = "/home/submit/david_w/.gemini/antigravity-cli/brain/4df9df7c-7230-4b02-99ac-d01251da7113/scratch"
OUT_PKL = os.path.join(SCRATCH, "insitu_full_fit_eval.pkl")

PT_MAP_17_TO_9 = [0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 7, 8]


def poisson_deviance(y, mu):
    y = np.asarray(y, dtype=np.float64)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 1e-30)
    return 2.0 * np.sum(np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu))


def mc_deviance_bb_pvalue(F, M, kstat, betamask, obs_dev, n_toys=1000, seed=42):
    """Exact frequentist Monte Carlo p-value for Poisson + BB-lite gamma deviance."""
    rng = np.random.default_rng(seed)
    F = np.asarray(F, dtype=np.float64).ravel()
    M = np.asarray(M, dtype=np.float64).ravel()
    k = np.asarray(kstat, dtype=np.float64).ravel()
    active = (
        (~np.asarray(betamask, dtype=bool).ravel()) & (M > 0) & (k > 0) & np.isfinite(k)
    )
    mu0 = np.maximum(F + M, 1e-30)
    devs = np.empty(n_toys, dtype=np.float64)
    for it in range(n_toys):
        yt = rng.poisson(mu0)
        b0 = np.ones_like(F)
        b0[active] = rng.gamma(k[active], 1.0 / k[active])
        beta = np.ones_like(F)
        # Solve quadratic for active bins: (M+k) M b^2 + [(M+k)F - (y + k*b0)M] b - k*b0*F = 0
        if np.any(active):
            Fa, Ma, ka, ya, b0a = (
                F[active],
                M[active],
                k[active],
                yt[active],
                b0[active],
            )
            a = (Ma + ka) * Ma
            b = (Ma + ka) * Fa - (ya + ka * b0a) * Ma
            c = -ka * b0a * Fa
            disc = np.maximum(b * b - 4.0 * a * c, 0.0)
            beta[active] = np.maximum((-b + np.sqrt(disc)) / (2.0 * a), 1e-30)
        mu_prof = np.maximum(F + beta * M, 1e-30)
        d_p = 2.0 * np.sum(
            np.where(yt > 0, yt * np.log(yt / mu_prof), 0.0) - (yt - mu_prof)
        )
        if np.any(active):
            ba, b0a, ka = beta[active], b0[active], k[active]
            l_b0 = np.where(b0a > 0, np.log(np.maximum(b0a, 1e-30)), 0.0)
            d_b = 2.0 * np.sum(ka * (ba - b0a - b0a * (np.log(ba) - l_b0)))
        else:
            d_b = 0.0
        devs[it] = d_p + d_b
    p = float(np.mean(devs >= obs_dev))
    return p, float(np.mean(devs)), float(np.std(devs))


def main():
    indata = inputdata.FitInputData(CARD)
    model_specs = [
        ["SmoothExtendedABCDIsoMT", "Fake", "ch4"],
        [
            "wremnants.postprocessing.insitu_axes.InsituProbeModel",
            "ss_failIso,ch1",
            "Fake@failIso",
            "pt,recoUT_quantile",
            "eta",
            "1,2:2",
            "none",
        ],
        [
            "wremnants.postprocessing.insitu_axes.InsituProbeModel",
            "ss_failHLT,ch2",
            "Fake@failHLT",
            "pt,recoUT_quantile",
            "eta",
            "3,4",
            "none",
        ],
        [
            "wremnants.postprocessing.insitu_axes.InsituProbeModel",
            "ss_failID,ch3",
            "Fake@failID",
            "pt",
            "eta",
            "1",
            "none",
        ],
    ]
    param_model = ph.load_models(model_specs, indata)

    opts = SimpleNamespace(
        earlyStopping=-1,
        noBinByBinStat=False,
        binByBinStatMode="lite",
        binByBinStatType="automatic",
        covarianceFit=False,
        chisqFit=False,
        diagnostics=False,
        minimizerMethod="trust-krylov",
        prefitUnconstrainedNuisanceUncertainty=0.0,
        freezeParameters=[],
        setConstraintMinimum=[],
        unblind=["massShiftW100MeV"],
        blindingGroup=[],
        maxRestarts=-1,
        nDevices=2,
        jitCompile="auto",
        hvpBatch=256,
        mcStatDebias="none",
        covMode="observed",
    )
    f = fitter.make_fitter(indata, param_model, opts)
    f.regularizers = [
        rh.load_regularizer(
            "InSituEfficiencyBound",
            None,
            dtype=indata.dtype,
            indata=indata,
            failFloor="0.05",
            failWidth="0.02",
            passFloor="0.5",
            passWidth="0.1",
            smooth="1.0",
        )
    ]
    f.arm_regularizers()
    f.set_nobs(indata.data_obs)
    f.load_fitresult(FITRES, None, profile=True)

    # Extract exact NLL components and profiled beta directly from rabbit's fitter
    ln_c, lc_c, lbeta_c, lpen_c, lext_c, lmcstat_c, beta_full = (
        f._compute_nll_components(profile=True, full_nll=False)
    )
    nbins = int(indata.nbins)
    exp_tot = f.expected_yield(profile=True, full=False).numpy()
    exp_by_proc = f._compute_yields(inclusive=False, profile=True, full=False).numpy()
    exp_by_proc_unprof = f._compute_yields(
        inclusive=False, profile=False, full=False
    ).numpy()
    zero_var_mask = f.bbstat.proc_zero_var_mask.numpy()[:nbins]
    exp_zero_var = np.sum(np.where(zero_var_mask, exp_by_proc_unprof, 0.0), axis=-1)
    exp_fin_var = np.sum(np.where(~zero_var_mask, exp_by_proc_unprof, 0.0), axis=-1)
    data_obs = indata.data_obs.numpy()
    procs = [p.decode() if isinstance(p, bytes) else str(p) for p in indata.procs]

    # Exact Barlow-Beeston lite gamma terms from rabbit's own bbstat
    beta = beta_full.numpy()[:nbins, 0]
    kstat = f.bbstat.kstat.numpy()[:nbins]
    betamask = f.bbstat.betamask.numpy()[:nbins]
    with h5py.File(FITRES, "r") as hf:
        res = ioutils.pickle_load_h5py(hf["results"])
        parms = res["parms"].get()
        edmval = float(res["edmval"])
        ndfsat = int(res["ndfsat"])
        two_dnll_global = 2.0 * float(res["nllvalreduced"])
    p_names = list(parms.axes[0])
    p_vals = parms.values()
    p_errs = np.sqrt(np.maximum(parms.variances(), 0.0))
    p_map = {n: (float(v), float(e)) for n, v, e in zip(p_names, p_vals, p_errs)}

    pois_bin = 2.0 * (
        np.where(
            data_obs > 0, data_obs * np.log(data_obs / np.maximum(exp_tot, 1e-30)), 0.0
        )
        - (data_obs - exp_tot)
    )
    bb_bin = np.where(
        betamask | (beta <= 0),
        0.0,
        2.0 * kstat * (beta - 1.0 - np.log(np.maximum(beta, 1e-30))),
    )

    systs_all = [s.decode() if isinstance(s, bytes) else str(s) for s in indata.systs]
    nc_raw = getattr(indata, "systsnoconstraint", None)
    if nc_raw is None:
        nc_set = set()
    else:
        nc_arr = np.asarray(nc_raw)
        if nc_arr.dtype == bool or (
            nc_arr.ndim == 1
            and len(nc_arr) == len(systs_all)
            and np.issubdtype(nc_arr.dtype, np.number)
        ):
            nc_set = {s for s, flag in zip(systs_all, nc_arr) if bool(flag)}
        else:
            nc_set = {x.decode() if isinstance(x, bytes) else str(x) for x in nc_arr}
    constr_systs = [s for s in systs_all if s not in nc_set]
    free_systs = [s for s in systs_all if s in nc_set]
    constr_chi2 = sum(p_map[s][0] ** 2 for s in constr_systs)
    reg_val = float(2.0 * lpen_c.numpy()[0]) if lpen_c is not None else 0.0
    two_ln_exact = float(2.0 * ln_c.numpy()[0])
    two_lc_exact = float(2.0 * lc_c.numpy()[0])
    two_lbeta_exact = float(2.0 * lbeta_c.numpy()[0]) if lbeta_c is not None else 0.0

    print("=" * 115)
    print(f"GLOBAL CONVERGENCE & SATURATED GOF AUDIT")
    print(f"  edmval                  = {edmval:.3e}")
    print(
        f"  Global 2*deltaNLL       = {two_dnll_global:.2f} / {ndfsat} (p = {stats.chi2.sf(two_dnll_global, ndfsat)*100:.2f}%)"
    )
    print(
        f"  Sum(pois_bin)           = {pois_bin.sum():.2f} (rabbit 2*ln = {two_ln_exact:.2f})"
    )
    print(
        f"  Sum(bb_bin)             = {bb_bin.sum():.2f} (rabbit 2*lbeta = {two_lbeta_exact:.2f})"
    )
    print(
        f"  Sum(theta_constr^2)     = {constr_chi2:.2f} (rabbit 2*lc = {two_lc_exact:.2f}, N={len(constr_systs)})"
    )
    print(f"  2*InSituEffBound pen    = {reg_val:.4f}")
    recon = pois_bin.sum() + bb_bin.sum() + constr_chi2 + reg_val
    print(
        f"  Reconstructed sum       = {recon:.2f} (diff = {recon - two_dnll_global:+.6f})"
    )
    print("=" * 115)

    # Per-channel parameter counts (effective free parameters primarily living in each channel):
    # - ch0 (Z nominal): 51,200 bins (constrained by theory + shared effs)
    # - ch1 (OS failIso): 5,712 bins, 576 effInsituIso
    # - ch2 (OS failHLT): 16,320 bins, 1,152 effInsituHLT
    # - ch3 (OS failID): 1,632 bins, 384 effInsituID
    # - ch4 (W nominal): 17,280 bins, 1,920 SmoothExtendedABCDIsoMT + 1 massShiftW100MeV
    # - ss_failIso: 504 bins, 12 AxisExpPolyModel (shared with ch1)
    # - ss_failHLT: 4,320 bins, 67 AxisExpPolyModel (shared with ch2)
    # - ss_failID: 816 bins, 49 AxisExpPolyModel (shared with ch3)
    ch_nfree_approx = {
        "ch0": 0,
        "ch1": 576,
        "ch2": 1152,
        "ch3": 384,
        "ch4": 1921,
        "ss_failIso": 12,
        "ss_failHLT": 67,
        "ss_failID": 49,
    }
    ch_desc = {
        "ch0": "Z nominal (4D ptll-yll-cos-phi)",
        "ch1": "OS failIso (eta-pt-uT)",
        "ch2": "OS failHLT (eta-pt-uT-q)",
        "ch3": "OS failID (eta-pt-q)",
        "ch4": "W nominal (eta-pt-q-iso-mT)",
        "ss_failIso": "SS failIso (8eta-9pt-7uT)",
        "ss_failHLT": "SS failHLT (48eta-9pt-10uT-1q)",
        "ss_failID": "SS failID (48eta-17pt-1q)",
    }

    per_ch = {}
    print(
        f"\n{'Channel':<12s} {'Description':<32s} {'Bins':>6s} {'Data':>10s} {'2dNLL':>9s} {'Pois':>9s} {'BB':>7s} {'ndof*':>6s} {'p_asym':>7s} {'p_MC':>7s}"
    )
    for ch, ci in indata.channel_info.items():
        s0, s1 = ci["start"], ci["stop"]
        nb = s1 - s0
        shape = tuple(a.size for a in ci["axes"])
        y = data_obs[s0:s1].reshape(shape)
        mu = exp_tot[s0:s1].reshape(shape)
        by_p = {
            pn: exp_by_proc[s0:s1, ip].reshape(shape) for ip, pn in enumerate(procs)
        }
        d_pois = float(pois_bin[s0:s1].sum())
        d_bb = float(bb_bin[s0:s1].sum())
        d_tot = d_pois + d_bb
        nd_raw = nb
        nd_adj = nb - ch_nfree_approx.get(ch, 0)
        p_asym_adj = float(stats.chi2.sf(d_tot, max(1, nd_adj)))
        p_asym_raw = float(stats.chi2.sf(d_tot, nb))

        # Exact MC Poisson+BB deviance p-value for low-count SS channels
        if ch.startswith("ss_"):
            p_mc, mc_mean, mc_std = mc_deviance_bb_pvalue(
                exp_zero_var[s0:s1],
                exp_fin_var[s0:s1],
                kstat[s0:s1],
                betamask[s0:s1],
                d_tot,
                n_toys=1000,
                seed=100 + nb,
            )
            # Adjust mean by n_free for effective MC p-value
            z_mc = (d_tot - (mc_mean - ch_nfree_approx[ch])) / max(mc_std, 1e-6)
            p_mc_adj = float(stats.norm.sf(z_mc))
            p_mc_str = f"{p_mc_adj*100:5.1f}%"
        else:
            p_mc = p_mc_adj = mc_mean = mc_std = np.nan
            p_mc_str = "   -  "

        print(
            f"{ch:<12s} {ch_desc.get(ch,''):<32s} {nb:6d} {y.sum():10.0f} {d_tot:9.1f} {d_pois:9.1f} {d_bb:7.1f} {nd_adj:6d} {p_asym_adj*100:6.2f}% {p_mc_str:>7s}"
        )

        # Store 1D & 2D projections for plotting & detailed GoF
        proj = {}
        ax_names = [a.name for a in ci["axes"]]
        ax_edges = [a.edges for a in ci["axes"]]
        for ia, an in enumerate(ax_names):
            sum_ax = tuple(j for j in range(len(ax_names)) if j != ia)
            yp = y.sum(axis=sum_ax)
            mp = mu.sum(axis=sum_ax)
            bp = {pn: arr.sum(axis=sum_ax) for pn, arr in by_p.items() if arr.sum() > 0}
            c2 = float(np.sum((yp - mp) ** 2 / np.maximum(mp, 1e-12)))
            dev = float(poisson_deviance(yp, mp))
            proj[an] = {
                "edges": ax_edges[ia],
                "data": yp,
                "pred": mp,
                "by_proc": bp,
                "chi2": c2,
                "dev": dev,
                "nbins": len(yp),
            }

        extra_2d = {}
        if ch == "ss_failHLT":
            y2 = y.sum(axis=(0, 3))
            m2 = mu.sum(axis=(0, 3))
            c2_2d = float(np.sum((y2 - m2) ** 2 / np.maximum(m2, 1e-12)))
            nd_2d = 90 - 20  # 1 + 19 shape terms for 2D (3,4)
            extra_2d["pt_uT"] = {
                "chi2": c2_2d,
                "ndof": nd_2d,
                "p": float(stats.chi2.sf(c2_2d, nd_2d)),
            }
            y_eu = y.sum(axis=(1, 3)).reshape(8, 6, 10).sum(axis=1)
            m_eu = mu.sum(axis=(1, 3)).reshape(8, 6, 10).sum(axis=1)
            c2_eu = float(np.sum((y_eu - m_eu) ** 2 / np.maximum(m_eu, 1e-12)))
            extra_2d["eta8_uT10"] = {
                "chi2": c2_eu,
                "ndof": 63,
                "p": float(stats.chi2.sf(c2_eu, 63)),
            }
        elif ch == "ss_failIso":
            y2 = y.sum(axis=0)
            m2 = mu.sum(axis=0)
            dev_2d = float(poisson_deviance(y2, m2))
            nd_2d = 63 - 5  # 1 + 4 shape terms for 2D (1,2:2)
            extra_2d["pt_uT"] = {
                "dev": dev_2d,
                "ndof": nd_2d,
                "p": float(stats.chi2.sf(dev_2d, nd_2d)),
            }
        elif ch == "ss_failID":
            y2 = np.zeros((6, 9))
            m2 = np.zeros((6, 9))
            for ie in range(6):
                for i_in, i_out in enumerate(PT_MAP_17_TO_9):
                    y2[ie, i_out] += y[ie * 8 : (ie + 1) * 8, i_in, 0].sum()
                    m2[ie, i_out] += mu[ie * 8 : (ie + 1) * 8, i_in, 0].sum()
            c2_2d = float(np.sum((y2 - m2) ** 2 / np.maximum(m2, 1e-12)))
            nd_2d = 54 - 7  # 6 eta + 1 slope
            extra_2d["eta6_pt9"] = {
                "chi2": c2_2d,
                "ndof": nd_2d,
                "p": float(stats.chi2.sf(c2_2d, nd_2d)),
            }
            c2_pt = proj["pt"]["chi2"]
            extra_2d["pt17"] = {
                "chi2": c2_pt,
                "ndof": 15,
                "p": float(stats.chi2.sf(c2_pt, 15)),
            }

        per_ch[ch] = {
            "desc": ch_desc.get(ch, ""),
            "nbins": nb,
            "data_sum": float(y.sum()),
            "pred_sum": float(mu.sum()),
            "proc_sums": {
                pn: float(arr.sum()) for pn, arr in by_p.items() if arr.sum() > 0
            },
            "d_tot": d_tot,
            "d_pois": d_pois,
            "d_bb": d_bb,
            "nd_raw": nd_raw,
            "nd_adj": nd_adj,
            "p_asym_adj": p_asym_adj,
            "p_asym_raw": p_asym_raw,
            "p_mc_adj": p_mc_adj,
            "mc_mean": mc_mean,
            "mc_std": mc_std,
            "proj": proj,
            "extra_2d": extra_2d,
        }

    print("\n=== SS PROJECTED 1D & 2D GOODNESS OF FIT ===")
    for ch in ("ss_failIso", "ss_failHLT", "ss_failID"):
        c = per_ch[ch]
        print(
            f"  {ch}: yields={ {k: round(v, 1) for k, v in c['proc_sums'].items()} } (Data={c['data_sum']:.0f})"
        )
        for an, pd in c["proj"].items():
            if an == "charge":
                continue
            print(
                f"    1D {an:<16s}: Pearson={pd['chi2']:5.1f}/{pd['nbins']:2d}, Dev={pd['dev']:5.1f}/{pd['nbins']:2d}"
            )
        for k2, d2 in c["extra_2d"].items():
            print(f"    2D/key {k2:<12s}: {d2}")

    print("\n=== OS FAIL CHANNELS POSTFIT YIELDS & R_OS/SS ===")
    for cat, ch_os, ch_ss in [
        ("failIso", "ch1", "ss_failIso"),
        ("failHLT", "ch2", "ss_failHLT"),
        ("failID", "ch3", "ss_failID"),
    ]:
        fos = per_ch[ch_os]["proc_sums"].get("Fake", 0.0)
        fss = per_ch[ch_ss]["proc_sums"].get("Fake", 0.0)
        rp = p_map[f"CMS_Fake_OSSS_{cat}"]
        print(
            f"  {cat:8s}: OS Data={per_ch[ch_os]['data_sum']:8.0f}, OS Fake={fos:7.1f} ({100*fos/per_ch[ch_os]['data_sum']:.2f}%), SS Fake={fss:6.1f}, R_postfit={fos/max(fss,1e-9):.3f}, pull={rp[0]:+.3f} +/- {rp[1]:.3f}"
        )

    # Constrained pulls summary
    c_vals = np.array([p_map[s][0] for s in constr_systs])
    c_errs = np.array([p_map[s][1] for s in constr_systs])
    order_pull = np.argsort(np.abs(c_vals))[::-1]
    print(f"\n=== CONSTRAINED SYSTEMATICS AUDIT (N={len(constr_systs)}) ===")
    print(
        f"  Pull RMS = {np.sqrt(np.mean(c_vals**2)):.3f}, |pull|>2: {int(np.sum(np.abs(c_vals)>2))}, |pull|>3: {int(np.sum(np.abs(c_vals)>3))}"
    )
    print("  Top 20 largest constrained pulls:")
    for idx in order_pull[:20]:
        s = constr_systs[idx]
        print(f"    {s:<55s} = {c_vals[idx]:+7.3f} +/- {c_errs[idx]:.3f}")

    print("\n=== KEY PHYSICS & BACKGROUND NUISANCES ===")
    key_list = [
        "massShiftW100MeV",
        "massShiftZ2p1MeV",
        "lumi",
        "CMS_Top",
        "CMS_Top_failHLT",
        "CMS_Top_failIso",
        "topPtNNLO",
        "CMS_VV",
        "CMS_PhotonInducedQG",
        "CMS_PhotonInducedGG",
        "CMS_Fake_OSSS_failIso",
        "CMS_Fake_OSSS_failHLT",
        "CMS_Fake_OSSS_failID",
        "pdfAlphaSSymAvg",
        "pdfAlphaSSymDiff",
    ]
    for s in key_list:
        if s in p_map:
            print(f"  {s:<32s} = {p_map[s][0]:+8.4f} +/- {p_map[s][1]:.4f}")

    # Compare against old baseline fit (260909_inSituBound_iter2_WZ)
    comp_old = {}
    if os.path.exists(OLD_FITRES):
        with h5py.File(OLD_FITRES, "r") as hf:
            rold = ioutils.pickle_load_h5py(hf["results"])
            po = rold["parms"].get()
            old_two = 2.0 * float(rold["nllvalreduced"])
            old_ndf = int(rold["ndfsat"])
            old_edm = float(rold["edmval"])
        old_map = {
            n: (float(v), float(np.sqrt(max(w, 0.0))))
            for n, v, w in zip(list(po.axes[0]), po.values(), po.variances())
        }
        print(
            "\n=== COMPARISON VS PREVIOUS BASELINE FIT (260909_inSituBound_iter2_WZ) ==="
        )
        print(
            f"  Old baseline: 2*dNLL = {old_two:.2f} / {old_ndf} (p = {stats.chi2.sf(old_two, old_ndf)*100:.2f}%), edm = {old_edm:.2e}"
        )
        print(
            f"  New analytic: 2*dNLL = {two_dnll_global:.2f} / {ndfsat} (p = {stats.chi2.sf(two_dnll_global, ndfsat)*100:.2f}%), edm = {edmval:.2e}"
        )
        for s in [
            "massShiftW100MeV",
            "massShiftZ2p1MeV",
            "CMS_Top",
            "CMS_VV",
            "lumi",
            "topPtNNLO",
        ]:
            if s in old_map and s in p_map:
                ov, oe = old_map[s]
                nv, ne = p_map[s]
                print(
                    f"  {s:<24s}: old = {ov:+.4f} +/- {oe:.4f} | new = {nv:+.4f} +/- {ne:.4f} | shift = {nv-ov:+.4f} ({(nv-ov)/ne:+.2f} sig)"
                )
        for pfx in ["effInsituID_", "effInsituHLT_", "effInsituIso_"]:
            shared = [n for n in p_names if n.startswith(pfx) and n in old_map]
            if shared:
                dv = np.array(
                    [(p_map[n][0] - old_map[n][0]) / p_map[n][1] for n in shared]
                )
                er = np.array([p_map[n][1] / old_map[n][1] for n in shared])
                c0 = [
                    i
                    for i, n in enumerate(shared)
                    if ("_cPt0_cUt0" in n or n.endswith("_cPt0"))
                ]
                print(
                    f"  {pfx:<16s} (n={len(shared):4d}): all RMS={np.sqrt(np.mean(dv**2)):.3f}sig (max={np.max(np.abs(dv)):.2f}sig) | c0 RMS={np.sqrt(np.mean(dv[c0]**2)):.3f}sig (max={np.max(np.abs(dv[c0])):.2f}sig) | err ratio={er.mean():.4f}"
                )
                comp_old[pfx] = {
                    "names": shared,
                    "dv": dv,
                    "er": er,
                    "c0": c0,
                    "old": [old_map[n] for n in shared],
                    "new": [p_map[n] for n in shared],
                }
        comp_old["old_global"] = (old_two, old_ndf, old_edm)
        comp_old["old_map_keys"] = {
            s: old_map[s]
            for s in [
                "massShiftW100MeV",
                "massShiftZ2p1MeV",
                "CMS_Top",
                "CMS_VV",
                "lumi",
                "topPtNNLO",
            ]
            if s in old_map
        }

    # Save compact results for plotting
    payload = {
        "edmval": edmval,
        "two_dnll_global": two_dnll_global,
        "ndfsat": ndfsat,
        "p_global": float(stats.chi2.sf(two_dnll_global, ndfsat)),
        "constr_chi2": float(constr_chi2),
        "n_constr": len(constr_systs),
        "reg_val": float(reg_val),
        "per_ch": per_ch,
        "p_map": p_map,
        "constr_systs": constr_systs,
        "comp_old": comp_old,
    }
    with open(OUT_PKL, "wb") as fp:
        pickle.dump(payload, fp)
    print(f"\nSaved full evaluation payload to {OUT_PKL}")


if __name__ == "__main__":
    main()
