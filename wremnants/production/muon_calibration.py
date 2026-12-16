import functools
import pickle
import time
from functools import reduce

import hist
import lz4.frame
import numpy as np
import ROOT
import uproot

import narf
import narf.tfliteutils
import wums.ioutils
from wremnants.utilities import binning, common, samples
from wums import boostHistHelpers as hh
from wums import logging

logger = logging.child_logger(__name__)

narf.clingutils.Declare('#include "muon_calibration.hpp"')
narf.clingutils.Declare('#include "muon_response_quantile_splines.hpp"')
narf.clingutils.Declare('#include "muon_response_folding.hpp"')
narf.clingutils.Declare('#include "lowpu_utils.hpp"')
narf.clingutils.Declare('#include "shift_smear_reweight_helpers.hpp"')

data_dir = common.data_dir


# Default ONNX model for the shift+smear-reweight uncertainty helpers
# (mlp-factored architecture, muon_source-conditioned, single-file
# inline-weights export). Produced by
# scripts/corrections/muon_calibration/shift_smear_reweight_export.py.
#
# Two variants are bundled in wremnants-data: one trained on snapshots
# built with the data/MC resolution-matching smearing helper applied to
# the reco muon pt (the histmaker default), and one trained on the
# un-smeared corrected pt. The network's reweight is conditioned on
# whichever sample it learned on, so the right variant has to be
# selected to match the kinematics the histmaker feeds in.
def default_shift_smear_reweight_onnx(smearing=True):
    """Return the path to the bundled shift+smear-reweight ONNX model
    matching the chosen resolution-smearing setting. ``smearing=True``
    (the histmaker default) returns the model trained on smeared reco
    pt; pass ``smearing=False`` for the un-smeared variant.
    """
    suffix = "smearing" if smearing else "nosmearing"
    return (
        f"{data_dir}/calibration/"
        f"shift_smear_reweight_mlp_factored_combined_{suffix}.onnx"
    )


@functools.lru_cache
def make_quantile_spline_response(
    filename=common.calib_filepaths["quantile_splines_file"], pix_only=False
):
    """Quantile-spline model of the muon response (wrem::QuantileSplineResponse), built
    once per (filename, pix_only) and shared read-only between the helpers that use it.

    The model file holds, per pixel class (muons with / without pixel hits),
    generated eta bin and charge, the spline coefficients of the quantile
    function Q(t, pt) = m(pt) + sum_r u_r(pt) v_r(t), and the pixel-less
    fraction as a function of pt. By default the response of all muons (the
    mixture of the two classes) is used; pix_only selects the response of
    muons with pixel hits, for selections that require them.
    """
    z = np.load(filename, allow_pickle=False)
    variant = str(z["variants"][0])

    def vec(arr, ctype="double"):
        dtype = np.float64 if ctype == "double" else np.int32
        return ROOT.std.vector[ctype](
            np.ascontiguousarray(arr, dtype=dtype).ravel().tolist()
        )

    def class_input(name):
        ranks = [int(r) for r in z[f"ranks_{name}_{variant}"]]
        if len(ranks) != 1:
            raise ValueError(
                f"{filename}: expected one rank for class {name}, found {ranks}"
            )
        prefix = f"{name}_{variant}_r{ranks[0]}_"
        key = f"{name}_junction_margin"
        inp = ROOT.wrem.QuantileSplineClassInput()
        inp.rank = ranks[0]
        inp.margin = float(z[key] if key in z.files else z["junction_margin"])
        inp.pknots = vec(z[f"{name}_pknots"])
        inp.ok = vec(z[prefix + "ok"], "int")
        inp.nt = vec(z[prefix + "nt"], "int")
        for field in ("tknots", "V", "U", "M", "T", "prange", "Tcoef"):
            setattr(inp, field, vec(np.nan_to_num(z[prefix + field])))
        return inp

    response = ROOT.wrem.QuantileSplineResponse(
        vec(z["eta_edges"]),
        class_input("pix"),
        class_input("nopix"),
        vec(z["frac_pknots"]),
        vec(z["frac_coef"]),
        float(z["kappa_max"]),
        pix_only,
    )
    logger.info(
        f"Muon response from quantile splines: {filename}"
        + (" (muons with pixel hits)" if pix_only else "")
    )
    return ROOT.wrem.make_shared_quantile_spline_response(ROOT.std.move(response))


def make_quantile_spline_response_helper(
    filename=common.calib_filepaths["quantile_splines_file"], pix_only=False
):
    """Per-muon response weights (dweightdscale, dweightdsigmasq) from the
    quantile-spline model of the muon response (make_quantile_spline_response), a
    drop-in for wrem::SplinesDifferentialWeightsHelper."""
    return ROOT.wrem.QuantileSplineDifferentialWeightsHelper(
        make_quantile_spline_response(filename, pix_only)
    )


def make_response_weight_helper(args):
    """Helper of the per-muon response weights behind
    --muonScaleVariation smearingWeightsSplines."""
    if getattr(args, "muonResponseSplines", "legacy") == "quantile":
        return make_quantile_spline_response_helper(
            pix_only=getattr(args, "requirePixelHits", False)
        )
    return ROOT.wrem.SplinesDifferentialWeightsHelper(
        common.calib_filepaths["tflite_file"]
    )


def make_muon_calibration_helpers(
    args,
    mc_filename=data_dir + "/calibration/correctionResults_v718_idealgeom_gensim.root",
    data_filename=data_dir + "/calibration/correctionResults_v721_recjpsidata.root",
    era=None,
):

    if era == "2017":
        data_filename = (
            data_dir + "/calibration/correctionResults_lbl2017_recjpsidata.root"
        )
        mc_filename = data_filename  # dummy declaration, corrections for MC are not used for 2017-18
    elif era == "2018":
        data_filename = (
            data_dir + "/calibration/correctionResults_lbl2018_recjpsidata.root"
        )
        mc_filename = data_filename  # dummy declaration, corrections for MC are not used for 2017-18

    if args.muonCorrMC in ["trackfit_only", "lbl", "lbl_massfit"]:
        raise NotImplementedError(
            f"Muon calibrations for non-ideal geometry are currently not available! (needed for --muonCorrMC {args.muonCorrMC})"
        )

    mc_helper = ROOT.wrem.CVHCorrector(mc_filename)
    data_helper = ROOT.wrem.CVHCorrector(data_filename)

    uncertainty_hist = get_dummy_uncertainties()
    uncertainty_hist_cpp = narf.hist_to_pyroot_boost(uncertainty_hist, tensor_rank=2)
    # min gen pt = 9 GeV to avoid threshold effects
    # max weight = 10 to protect against outliers
    uncertainty_helper = ROOT.wrem.calibration_uncertainty_helper[
        type(uncertainty_hist_cpp)
    ](ROOT.std.move(uncertainty_hist_cpp), 9.0, 10.0)

    uncertainty_helper.tensor_axes = (
        uncertainty_hist.axes["calvar"],
        binning.down_up_axis,
    )

    return mc_helper, data_helper, uncertainty_helper


def make_jpsi_crctn_helpers(
    calib_filepaths,
    muon_corr_mc,
    muon_corr_data,
    scale_var_method,
    scale_A=1.0,
    scale_e=1.0,
    scale_M=1.0,
    make_uncertainty_helper=False,
    include_covariance=True,
    central=False,
    central_eta_min=-1.4,
    central_eta_max=1.4,
    smearing=True,
):
    if muon_corr_mc in ["idealMC_massfit", "idealMC_lbltruth_massfit"]:
        mc_corrfile = calib_filepaths["mc_corrfile"][muon_corr_mc]
        logger.warning(
            "You apply J/Psi massfit corrections on MC, this is currenlty not recommended!"
        )
    else:
        mc_corrfile = None
    if muon_corr_data in ["massfit", "lbl_massfit"]:
        data_corrfile = calib_filepaths["data_corrfile"][muon_corr_data]
    else:
        data_corrfile = None
    mc_helper = make_jpsi_crctn_helper(filepath=mc_corrfile) if mc_corrfile else None
    data_helper = (
        make_jpsi_crctn_helper(filepath=data_corrfile) if data_corrfile else None
    )

    if make_uncertainty_helper:
        mc_unc_helper = (
            make_jpsi_crctn_unc_helper(
                filepath_correction=mc_corrfile,
                scale_var_method=scale_var_method,
                include_covariance=include_covariance,
                central=central,
                central_eta_min=central_eta_min,
                central_eta_max=central_eta_max,
                smearing=smearing,
            )
            if mc_corrfile
            else None
        )
        data_unc_helper = (
            make_jpsi_crctn_unc_helper(
                filepath_correction=data_corrfile,
                scale_var_method=scale_var_method,
                scale_A=scale_A,
                scale_e=scale_e,
                scale_M=scale_M,
                include_covariance=include_covariance,
                central=central,
                central_eta_min=central_eta_min,
                central_eta_max=central_eta_max,
                smearing=smearing,
            )
            if data_corrfile
            else None
        )

        return mc_helper, data_helper, mc_unc_helper, data_unc_helper
    else:
        return mc_helper, data_helper


def make_Z_non_closure_helpers(args, calib_filepaths, closure_filepaths):
    smearing = not getattr(args, "noSmearing", False)
    parametrized_helper = (
        make_Z_non_closure_parametrized_helper(
            closure_filepaths["parametrized"],
            calib_filepaths["tflite_file"],
            correlated=args.correlatedNonClosureNP,
            scale_var_method=args.muonScaleVariation,
            smearing=smearing,
            dummy_A=args.dummyNonClosureA,
            dummy_M=args.dummyNonClosureM,
            dummy_A_mag=args.dummyNonClosureAMag,
            dummy_M_mag=args.dummyNonClosureMMag,
        )
        if (
            args.nonClosureScheme
            in ["A-M-separated", "A-M-combined", "A-only", "M-only", "binned-plus-M"]
        )
        else None
    )
    binned_helper = (
        make_Z_non_closure_binned_helper(
            closure_filepaths["binned"],
            calib_filepaths["tflite_file"],
            correlated=args.correlatedNonClosureNP,
            scale_var_method=args.muonScaleVariation,
            smearing=smearing,
        )
        if (args.nonClosureScheme in ["binned", "binned-plus-M"])
        else None
    )
    return parametrized_helper, binned_helper


def make_muon_bias_helpers(args):
    # apply a bias to MC to correct for the nonclosure with data in the muon momentum scale calibration
    if args.biasCalibration is None:
        return None

    if args.biasCalibration in ["parameterized", "A", "M"]:
        if args.muonCorrMC == "idealMC_lbltruth":
            filename = "calibrationAlignmentZ_after_LBL_v721"
        else:
            raise NotImplementedError(
                f"Did not find any parameterized closure file for --muonCorrMC {args.muonCorrMC}!"
            )

        f = uproot.open(f"{data_dir}/closure/{filename}.root")

        A, M = [x.to_hist() for x in [f["AZ"], f["MZ"]]]

        factor_A = 1
        factor_M = 1
        if args.biasCalibration == "A":
            factor_M = 0
        elif args.biasCalibration == "M":
            factor_A = 0

        # The bias correction follows the same parameterization as the J/Psi correction, but with e=0
        # We use the J/Psi correction helper and set e=0
        if A.axes != M.axes:
            raise RuntimeError("A, M histograms have different axes!")
        else:
            axis_param = hist.axis.Regular(
                3, 0, 3, underflow=False, overflow=False, name="param"
            )
            axis_cenval = hist.axis.Regular(1, 0, 1, name="cenval")
            hist_comb = hist.Hist(
                *A.axes, axis_param, axis_cenval, storage=hist.storage.Double()
            )
            hist_comb.view()[..., 0] = np.stack(
                [x.values() for x in [A * factor_A, A * 0, M / 45.0 * factor_M]],
                axis=-1,
            )

        hist_comb_cpp = narf.hist_to_pyroot_boost(hist_comb, tensor_rank=2)
        helper = ROOT.wrem.JpsiCorrectionsRVecHelper[type(hist_comb_cpp).__cpp_name__](
            ROOT.std.move(hist_comb_cpp)
        )

    elif args.biasCalibration == "binned":
        # identify bias correction file name
        if args.smearing and args.muonCorrMC == "trackfit_only_idealMC":
            filename = "closureZ_smeared_v721"
            offset = -1
            logger.warning("You are using an outdated closure file!")
        elif args.smearing and args.muonCorrMC == "idealMC_lbltruth":
            filename = "closureZ_LBL_smeared_v721"
            offset = -1
        elif not args.smearing and args.muonCorrMC == "idealMC_massfit":
            filename = "closureZ_v718"
            offset = 0
            logger.warning("You are using an outdated closure file!")
        elif not args.smearing and args.muonCorrMC == "idealMC_lbltruth_massfit":
            filename = "closureZ_LBL_v718"
            offset = 0
            logger.warning("You are using an outdated closure file!")
        else:
            raise NotImplementedError(
                f"Did not find any closure file for muon momentum scale correction {args.muonCorrMC}"
                + str(" smeared!" if args.smearing else "!")
            )

        h2d = uproot.open(f"{data_dir}/closure/{filename}.root:closure").to_hist()
        # Drop the uncertainty because the Weight storage type doesn't play nice with ROOT

        h2d_nounc = hist.Hist(*h2d.axes, data=h2d.values(flow=True) + offset)
        h2d_std = hist.Hist(*h2d.axes, data=h2d.variances(flow=True) ** 0.5)
        # Set overflow to closest values
        h2d_nounc[hist.underflow, :][...] = h2d_nounc[0, :].view(flow=True)
        h2d_nounc[:, hist.underflow][...] = h2d_nounc[:, 0].view(flow=True)
        h2d_nounc[hist.overflow, :][...] = h2d_nounc[-1, :].view(flow=True)
        h2d_nounc[:, hist.overflow][...] = h2d_nounc[:, -1].view(flow=True)

        h2d_std[hist.underflow, :][...] = h2d_std[0, :].view(flow=True)
        h2d_std[:, hist.underflow][...] = h2d_std[:, 0].view(flow=True)
        h2d_std[hist.overflow, :][...] = h2d_std[-1, :].view(flow=True)
        h2d_std[:, hist.overflow][...] = h2d_std[:, -1].view(flow=True)

        h2d_cpp = narf.hist_to_pyroot_boost(h2d_nounc, tensor_rank=0)
        h2d_std_cpp = narf.hist_to_pyroot_boost(h2d_std, tensor_rank=0)

        helper = ROOT.wrem.BiasCalibrationHelper[type(h2d_cpp).__cpp_name__](
            ROOT.GetThreadPoolSize(), ROOT.std.move(h2d_cpp), ROOT.std.move(h2d_std_cpp)
        )
    else:
        raise NotImplementedError(
            f"Correction for --bias-calibration {args.biasCalibration} not available"
        )

    return helper


def make_muon_smearing_helpers_binned(
    filename=f"{data_dir}/calibration/smearingrel_smooth.pkl.lz4",
    filenamevar=f"{data_dir}/calibration/smearing_variations_smooth.pkl.lz4",
):
    # this helper smears muon pT to match the resolution in data

    with lz4.frame.open(filename, "rb") as fin:
        smearingrel_smooth = pickle.load(fin)

    smearingrel_smooth_boost = narf.hist_to_pyroot_boost(smearingrel_smooth)

    helper = ROOT.wrem.SmearingHelper[type(smearingrel_smooth_boost)](
        ROOT.std.move(smearingrel_smooth_boost)
    )

    with lz4.frame.open(filenamevar, "rb") as fin:
        smearing_variations = pickle.load(fin)

    var_axis = smearing_variations.axes[-1]

    neig = var_axis.size
    smearing_variations_boost = narf.hist_to_pyroot_boost(
        smearing_variations, tensor_rank=1
    )

    helper_var = ROOT.wrem.SmearingUncertaintyHelper[
        type(smearing_variations_boost), neig
    ](ROOT.std.move(smearing_variations_boost))

    helper_var.tensor_axes = [var_axis]

    return helper, helper_var


def make_muon_smearing_helpers(
    filenamedata=f"{data_dir}/calibration/resolutionDATA_LBL_JZ_deltaphim_Apr3.root",
    filenamemc=f"{data_dir}/calibration/resolutionMC_LBL_JZ_deltaphim_Apr3.root",
    override_d=None,
    dummy_vars=False,
    smearing=True,
    scale_var_method="onnxReweight",
    onnx_path=None,
    onnx_nslots=None,
):
    is_onnx = scale_var_method == "onnxReweight"
    if is_onnx and onnx_path is None:
        onnx_path = default_shift_smear_reweight_onnx(smearing=smearing)
    # this helper smears muon pT to match the resolution in data

    def load_res(filename):
        f = ROOT.TFile.Open(filename)
        a = f.Get("a")
        c = f.Get("c")
        b = f.Get("b")
        d = f.Get("d")
        cov = f.Get("covariance_matrix")

        a = narf.root_to_hist(a, axis_names=["res_eta"])
        c = narf.root_to_hist(c, axis_names=["res_eta"])
        b = narf.root_to_hist(b, axis_names=["res_eta"])
        d = narf.root_to_hist(d, axis_names=["res_eta"])
        cov = narf.root_to_hist(cov)

        f.Close()

        return a, c, b, d, cov

    adata, cdata, bdata, ddata, covdata = load_res(filenamedata)
    amc, cmc, bmc, dmc, covmc = load_res(filenamemc)

    if override_d is not None:
        ddata.values()[...] = override_d
        ddata.variances()[...] = 0.0

        dmc.values()[...] = override_d
        dmc.variances()[...] = 0.0

    if np.any(np.isclose(ddata.values(), 0.0)) or np.any(np.isclose(dmc.values(), 0.0)):
        raise ValueError(
            "d^2 values of 0 are invalid for the resolution parameterization"
        )

    axis_res_eta = adata.axes["res_eta"]
    axis_res_parm = hist.axis.StrCategory(["a", "c", "b", "d"], name="res_parm")
    # ordering is different here because the covariance matrix is ordered a, b, c
    axis_res_parm_reduced = hist.axis.StrCategory(
        ["a", "b", "c"], name="res_parm_reduced"
    )
    axis_data_mc = hist.axis.StrCategory(["data", "mc"], name="data_mc")

    neta = axis_res_eta.size
    nparmsreduced = axis_res_parm_reduced.size

    hnomw = hist.Hist(
        axis_res_eta, axis_res_parm, axis_data_mc, storage=hist.storage.Weight()
    )

    hnomw[{"data_mc": "data", "res_parm": "a"}] = adata.view()
    hnomw[{"data_mc": "data", "res_parm": "c"}] = cdata.view()
    hnomw[{"data_mc": "data", "res_parm": "b"}] = bdata.view()
    hnomw[{"data_mc": "data", "res_parm": "d"}] = ddata.view()

    hnomw[{"data_mc": "mc", "res_parm": "a"}] = amc.view()
    hnomw[{"data_mc": "mc", "res_parm": "c"}] = cmc.view()
    hnomw[{"data_mc": "mc", "res_parm": "b"}] = bmc.view()
    hnomw[{"data_mc": "mc", "res_parm": "d"}] = dmc.view()

    hnom = hist.Hist(*hnomw.axes)
    hnom[...] = hnomw.values()

    def check_variances(h, cov):
        variances = np.diag(cov.values())
        variances = np.reshape(variances, (neta, -1))
        for iparm, parm in enumerate(axis_res_parm_reduced):
            if not np.all(
                np.isclose(
                    variances[..., iparm], h[{"res_parm": parm}].variances(), atol=0.0
                )
            ):
                raise ValueError(
                    "Covariance matrix is not consistent with parameter uncertainties or parameters are not in the expected order."
                )

    hnomwdata = hnomw[{"data_mc": "data"}]
    hnomwmc = hnomw[{"data_mc": "mc"}]

    check_variances(hnomwdata, covdata)
    check_variances(hnomwmc, covmc)

    dcov = covdata.values() + covmc.values()
    nvar = dcov.shape[0]

    e, v = np.linalg.eigh(dcov)

    dparms = np.sqrt(e[None, :]) * v
    dparms = np.reshape(dparms, (neta, -1, nvar))

    if dummy_vars:
        # replace eigenvector variations with dummy variations (intended to be used to e.g. determine the resolution corrections in-situ)
        varsizes = [1e-5, 1e-5, 1e-9]

        dparms = np.zeros((neta, nparmsreduced, nvar), dtype=np.float64)
        ivar = 0
        for ieta in range(neta):
            for iparm in range(nparmsreduced):
                varsize = varsizes[iparm]
                dparms[ieta, iparm, ivar] = varsize
                ivar += 1

    axis_res_var = hist.axis.Integer(0, nvar, name="smearing_variation")

    hvar = hist.Hist(axis_res_eta, axis_res_parm, axis_res_var)
    hvar[...] = hnomwdata.values()[..., None]

    for iparm, parm in enumerate(axis_res_parm_reduced):
        hvar[{"res_parm": parm}] = (
            hvar[{"res_parm": parm}].values() + dparms[:, iparm, :]
        )

    hnom = narf.hist_to_pyroot_boost(hnom, tensor_rank=2)
    hvar = narf.hist_to_pyroot_boost(hvar, tensor_rank=2)

    helper = ROOT.wrem.SmearingHelperParametrized[type(hnom)](ROOT.std.move(hnom))
    if is_onnx:
        # ONNX-backed drop-in: same nominal smearer + ONNX-backed
        # uncertainty helper.  The new uncertainty helper consumes gen
        # kinematics in addition to reco -- see add_resolution_uncertainty
        # for the matching column list.  All preprocessing (mean/std on
        # y/c, std on u/σ) is baked into the ONNX, so the C++ helper
        # passes everything in physical units and no preproc.json is
        # needed at runtime.
        n = (
            int(onnx_nslots)
            if onnx_nslots is not None
            else (ROOT.GetThreadPoolSize() if ROOT.IsImplicitMTEnabled() else 1)
        )
        helper_var = ROOT.wrem.SmearingUncertaintyReweightHelper[
            type(hnom), type(hvar), nvar
        ](
            helper,
            ROOT.std.move(hvar),
            str(onnx_path),
            max(int(n), 1),
        )
    else:
        helper_var = ROOT.wrem.SmearingUncertaintyHelperParametrized[
            type(hnom), type(hvar), nvar
        ](helper, ROOT.std.move(hvar))

    helper_var.tensor_axes = [axis_res_var]

    return helper, helper_var


def add_resolution_uncertainty(
    df,
    axes,
    results,
    nominal_cols,
    smearing_uncertainty_helper,
    reco_sel_GF,
    storage_type=hist.storage.Double(),
):

    if smearing_uncertainty_helper is None:
        return df

    # The ONNX-backed helper needs the full gen-matched (reco/gen
    # pt/η/φ/charge) tuple plus muon_source for the network's y/c.
    # The parametrized spline helper needs the reco charge and the gen
    # pt/η/charge in addition to the response weights (exact first-order
    # weights); the binned helper keeps the compact (recoPt, recoEta,
    # response_weight) signature. Routing is by C++ class so it stays
    # in sync with the helper type itself rather than a separate marker.
    if _is_onnx_reweight_helper(smearing_uncertainty_helper):
        df = _define_muon_source_for_onnx_helper(df, reco_sel_GF)
        cols = [
            f"{reco_sel_GF}_recoPt",
            f"{reco_sel_GF}_recoEta",
            f"{reco_sel_GF}_recoPhi",
            f"{reco_sel_GF}_recoCharge",
            f"{reco_sel_GF}_genPt",
            f"{reco_sel_GF}_genEta",
            f"{reco_sel_GF}_genPhi",
            f"{reco_sel_GF}_genCharge",
            f"{reco_sel_GF}_muon_source",
            "nominal_weight",
        ]
    elif type(smearing_uncertainty_helper).__cpp_name__.startswith(
        "wrem::SmearingUncertaintyHelperParametrized"
    ):
        # exact first-order weights: they need the generated curvature in
        # addition to the response weights
        cols = [
            f"{reco_sel_GF}_recoPt",
            f"{reco_sel_GF}_recoEta",
            f"{reco_sel_GF}_recoCharge",
            f"{reco_sel_GF}_genPt",
            f"{reco_sel_GF}_genEta",
            f"{reco_sel_GF}_genCharge",
            f"{reco_sel_GF}_response_weight",
            "nominal_weight",
        ]
    else:
        cols = [
            f"{reco_sel_GF}_recoPt",
            f"{reco_sel_GF}_recoEta",
            f"{reco_sel_GF}_response_weight",
            "nominal_weight",
        ]

    df = df.Define(
        "muonResolutionSyst_weights",
        smearing_uncertainty_helper,
        cols,
    )

    var_axes = smearing_uncertainty_helper.tensor_axes

    muonResolutionSyst_responseWeights = df.HistoBoost(
        "nominal_muonResolutionSyst_responseWeights",
        axes,
        [*nominal_cols, "muonResolutionSyst_weights"],
        tensor_axes=var_axes,
        storage=storage_type,
    )
    results.append(muonResolutionSyst_responseWeights)

    return df


FOLDED_NOMINAL_SUFFIX = "muonResponseFolded_nominal"
FOLDED_MATCHED_SUFFIX = "muonResponseFolded_matched"
FOLDED_NOMINAL = f"nominal_{FOLDED_NOMINAL_SUFFIX}"
FOLDED_MATCHED = f"nominal_{FOLDED_MATCHED_SUFFIX}"

_W_FOLDED_AXIS_KINDS = {
    "pt": 0,  # FoldedWAxisKind::PT
    "mt": 1,  # FoldedWAxisKind::MT
    "relIso": 2,  # FoldedWAxisKind::RELISO
    "passMT": 3,  # FoldedWAxisKind::PASSMT
    "passIso": 4,  # FoldedWAxisKind::PASSISO
}

_W_FOLDED_CONST_AXES = frozenset(
    {
        "eta",
        "charge",
        "phi",
        "dxybs",
        "nRecoVtx",
        "run",
        "toys",
        "ut",
        "utAngleSign",
        "passTrigger",
        "acceptance",
        common.mc_stat_fold_axis_name,
    }
)

_Z_FOLDED_AXIS_KINDS = {
    "mll": 0,  # FoldedZAxisKind::MLL
    "ptll": 1,  # FoldedZAxisKind::PTLL
    "yll": 2,  # FoldedZAxisKind::YLL
    "absYll": 3,  # FoldedZAxisKind::ABSYLL
    "firstMuons_pt0": 4,  # FoldedZAxisKind::PT_FIRST
    "secondMuons_pt0": 5,  # FoldedZAxisKind::PT_SECOND
    "trigMuons_pt0": 4,  # FoldedZAxisKind::PT_FIRST
    "nonTrigMuons_pt0": 5,  # FoldedZAxisKind::PT_SECOND
    "ptMinus": 6,  # FoldedZAxisKind::PT_MINUS
    "ptPlus": 7,  # FoldedZAxisKind::PT_PLUS
}

_Z_FOLDED_CONST_AXES = frozenset(
    {
        "etaPlus",
        "etaMinus",
        "absEtaPlus",
        "absEtaMinus",
        "etaAbsEta",
        "etaRegionSign",
        "etaRegionRange",
        "etaSum",
        "etaDiff",
        "trigMuons_eta0",
        "trigMuons_abseta0",
        "trigMuons_charge0",
        "nonTrigMuons_eta0",
        "nonTrigMuons_abseta0",
        "nonTrigMuons_charge0",
        "firstMuons_eta0",
        "firstMuons_abseta0",
        "firstMuons_charge0",
        "secondMuons_eta0",
        "secondMuons_abseta0",
        "secondMuons_charge0",
        "massVgen",
        "ewMll",
        "ewMlly",
        "ewLogDeltaM",
        "run",
        "nRecoVtx",
        "toys",
        "sample_split",
        "jackknife_sample",
        "acceptance",
        common.mc_stat_fold_axis_name,
    }
)


def _is_folded_const_axis(name, const_axes):
    return name in const_axes or name.endswith(("Gen", "gen"))


class FoldedResponseHelpers:
    """Helpers of the generalized folded muon response templates (muon_response_folding.hpp):
    shared quantile-spline response model, FoldedNominalHelper, and one folded helper per
    variation family. Family names are stored without a channel prefix (e.g.
    'muonResolutionSyst_responseWeights' -> 'muonResolutionSyst_folded'); mirrored families
    (scale) have a trailing downUpVar axis whose down entry is the mirror image of the folded
    up change."""

    def __init__(self, response_helper, nominal, ipw, pwindow_floor, n_legs=1):
        self.response_helper = response_helper
        self.nominal = nominal
        self.ipw = bool(ipw)
        self.pwindow_floor = float(pwindow_floor)
        self.n_legs = int(n_legs)
        self.families = []

    def add_family(self, point_name, helper, tensor_axes, mirrored):
        if point_name.startswith("nominal_"):
            point_name = point_name[len("nominal_") :]
        if not point_name.endswith("_responseWeights"):
            raise ValueError(f"unexpected point-weight histogram name {point_name}")
        folded_name = point_name[: -len("_responseWeights")] + "_folded"
        self.families.append((point_name, folded_name, helper, tensor_axes, mirrored))


def make_folded_response_helpers(
    response_helper,
    resolution_helper=None,
    scale_helpers={},
    ipw=True,
    pwindow_floor=0.05,
    n_legs=1,
):
    """FoldedResponseHelpers for the quantile-spline response model of `response_helper`
    (wrem::QuantileSplineDifferentialWeightsHelper, shared read-only), with the resolution
    variations of `resolution_helper` (wrem::SmearingUncertaintyHelperParametrized) and the
    scale variations of `scale_helpers` ({point-weight histogram name:
    wrem::JpsiCorrectionsUncHelperSplines}). With ipw, each contributing muon leg is divided
    by its probability to fall inside the acceptance window, floored at pwindow_floor.
    """
    if (
        type(response_helper).__cpp_name__
        != "wrem::QuantileSplineDifferentialWeightsHelper"
    ):
        raise ValueError(
            "The folded templates need the quantile-spline response model "
            "(--muonResponseSplines quantile)"
        )
    res = FoldedResponseHelpers(
        response_helper,
        ROOT.wrem.FoldedNominalHelper(),
        ipw=ipw,
        pwindow_floor=pwindow_floor,
        n_legs=n_legs,
    )
    if resolution_helper is not None:
        if not type(resolution_helper).__cpp_name__.startswith(
            "wrem::SmearingUncertaintyHelperParametrized"
        ):
            raise ValueError(
                "The folded resolution templates need the parametrized resolution "
                "variations (--muonScaleVariation smearingWeightsSplines)"
            )
        (axis_var,) = resolution_helper.tensor_axes
        helper = ROOT.wrem.FoldedResolutionHelper[
            axis_var.size, type(resolution_helper)
        ](resolution_helper)
        res.add_family(
            "muonResolutionSyst_responseWeights",
            helper,
            resolution_helper.tensor_axes,
            False,
        )
    for name, scale_helper in scale_helpers.items():
        if not type(scale_helper).__cpp_name__.startswith(
            "wrem::JpsiCorrectionsUncHelperSplines"
        ):
            raise ValueError(
                f"The folded scale templates need the spline scale helpers, got "
                f"{type(scale_helper).__cpp_name__} for {name}"
            )
        axes = list(scale_helper.tensor_axes)
        if axes[-1].name != "downUpVar":
            raise ValueError(f"{name}: expected a trailing downUpVar axis")
        helper = ROOT.wrem.FoldedScaleHelper[type(scale_helper)](scale_helper)
        res.add_family(name, helper, axes, True)
    logger.info(
        "Folded muon response templates: "
        + ", ".join(f[1] for f in res.families)
        + (f" (inverse-probability weight, floor {pwindow_floor})" if ipw else "")
    )
    return res


def _cpp_axis_edges(axes_dep):
    vec_vec = ROOT.std.vector["std::vector<double>"]()
    for ax in axes_dep:
        edges = ROOT.std.vector["double"]()
        if hasattr(ax, "edges"):
            for e in np.asarray(ax.edges, dtype=np.float64):
                edges.push_back(float(e))
        vec_vec.push_back(edges)
    return vec_vec


def _book_folded_hists_from_traj(
    df,
    axes,
    cols,
    dep_indices,
    results,
    folded,
    traj_col,
    base_name="nominal",
    storage_type=hist.storage.Double(),
):
    prefix = f"{base_name}_foldedResponse"
    matched_col = f"{prefix}_matchedWeight"
    df = df.Define(
        matched_col,
        f"wrem::folded_matched_weight({traj_col}, nominal_weight)",
    )
    results.append(
        df.HistoBoost(
            f"{base_name}_{FOLDED_MATCHED_SUFFIX}",
            axes,
            [*cols, matched_col],
            storage=hist.storage.Double(),
        )
    )
    folded_cols = list(cols)
    for a_idx, ax_pos in enumerate(dep_indices):
        obs_col = f"{prefix}_obs{a_idx}"
        df = df.Define(obs_col, f"wrem::folded_obs({traj_col}, {a_idx})")
        folded_cols[ax_pos] = obs_col

    nom_col = f"{prefix}_nominal"
    df = df.Define(nom_col, folded.nominal, [traj_col])
    results.append(
        df.HistoBoost(
            f"{base_name}_{FOLDED_NOMINAL_SUFFIX}",
            axes,
            [*folded_cols, nom_col],
            storage=hist.storage.Double(),
        )
    )
    for point_name, folded_name, helper, tensor_axes, mirrored in folded.families:
        col = f"{prefix}_{folded_name}_delta"
        df = df.Define(col, helper, [traj_col])
        var_axes = list(tensor_axes[:-1]) if mirrored else list(tensor_axes)
        results.append(
            df.HistoBoost(
                f"{base_name}_{folded_name}_delta",
                axes,
                [*folded_cols, col],
                tensor_axes=var_axes,
                storage=storage_type,
            )
        )
    return df


def add_folded_response_hists(
    df,
    axes,
    cols,
    results,
    folded,
    reco_sel_GF,
    pt_range,
    single_muon="goodMuons",
    mtw_min=40.0,
    iso_thresh=0.15,
    mt_fixed_recoil=True,
    base_name="nominal",
    storage_type=hist.storage.Double(),
):
    """Book the generalized folded templates of the single selected W muon `single_muon`,
    mapping every muon-pT-dependent axis in `axes` (pt, mt at fixed hadronic recoil u_T,
    relIso = I_abs / pT, passMT, passIso) simultaneously along the 1D momentum trajectory.
    `convert_folded_response_hists` turns them into the final templates after the event loop.
    """
    if folded is None:
        return df
    unknown_axes = [
        ax.name
        for ax in axes
        if ax.name not in _W_FOLDED_AXIS_KINDS
        and not _is_folded_const_axis(ax.name, _W_FOLDED_CONST_AXES)
    ]
    if unknown_axes:
        raise ValueError(
            "add_folded_response_hists: unsupported axis(es) "
            f"{unknown_axes} (not mapped along the muon pT trajectory and not "
            "known muon-pT-independent); supported dependent axes are "
            f"{sorted(_W_FOLDED_AXIS_KINDS)}"
        )
    dep_indices = []
    dep_kinds = ROOT.std.vector["int"]()
    dep_axes = []
    for i, ax in enumerate(axes):
        if ax.name in _W_FOLDED_AXIS_KINDS:
            dep_indices.append(i)
            dep_kinds.push_back(_W_FOLDED_AXIS_KINDS[ax.name])
            dep_axes.append(ax)
    if not dep_indices:
        raise ValueError(
            f"add_folded_response_hists: no muon-pT-dependent axis in {[a.name for a in axes]}"
        )
    traj_helper = ROOT.wrem.FoldedWTrajectoryHelper(
        folded.response_helper,
        float(pt_range[0]),
        float(pt_range[1]),
        dep_kinds,
        _cpp_axis_edges(dep_axes),
        float(mtw_min),
        float(iso_thresh),
        folded.ipw,
        folded.pwindow_floor,
        bool(mt_fixed_recoil),
    )
    prefix = f"{base_name}_foldedResponse"
    df = df.Define(
        f"{prefix}_idx",
        f"wrem::position_in_selection({single_muon}, {reco_sel_GF})",
    )
    df = df.Define(f"{prefix}_matched", f"{prefix}_idx >= 0")
    for var, ctype in (
        ("genPt", "float"),
        ("genEta", "float"),
        ("genCharge", "int"),
    ):
        df = df.Define(
            f"{prefix}_{var}",
            f"{prefix}_matched ? {ctype}({reco_sel_GF}_{var}[{prefix}_idx]) : {ctype}(0)",
        )
    df = df.Define(f"{prefix}_metPt", "static_cast<double>(MET_corr_rec_pt)")
    df = df.Define(f"{prefix}_metPhi", "static_cast<double>(MET_corr_rec_phi)")
    df = df.Define(f"{prefix}_relIso", f"static_cast<float>({single_muon}_relIso0)")
    traj_col = f"{prefix}_traj"
    df = df.Define(
        traj_col,
        traj_helper,
        [
            f"{single_muon}_pt0",
            f"{single_muon}_eta0",
            f"{single_muon}_phi0",
            f"{single_muon}_charge0",
            f"{prefix}_matched",
            f"{prefix}_genPt",
            f"{prefix}_genEta",
            f"{prefix}_genCharge",
            f"{prefix}_metPt",
            f"{prefix}_metPhi",
            f"{prefix}_relIso",
            "nominal_weight",
        ],
    )
    return _book_folded_hists_from_traj(
        df,
        axes,
        cols,
        dep_indices,
        results,
        folded,
        traj_col,
        base_name=base_name,
        storage_type=storage_type,
    )


def add_folded_response_hists_dilepton(
    df,
    axes,
    cols,
    results,
    folded,
    reco_sel_GF,
    pt_range,
    mass_range,
    first_muon="trigMuons",
    second_muon="nonTrigMuons",
    iso_branch="Muon_vtxAgnPfRelIso04_all",
    iso_modes=(1, 1),
    iso_thresh=0.15,
    base_name="nominal",
    storage_type=hist.storage.Double(),
):
    """Book the generalized folded templates for dilepton Z events, folding both matched
    legs in 1D (holding the partner leg fixed, exact to first order) across all dependent
    axes present in `axes` (mll, ptll, yll, absYll, ptPlus, ptMinus, firstMuons_pt0,
    secondMuons_pt0), clipped to the muon pT, dilepton mass, and per-leg isolation cuts.
    """
    if folded is None:
        return df
    unknown_axes = [
        ax.name
        for ax in axes
        if ax.name not in _Z_FOLDED_AXIS_KINDS
        and not _is_folded_const_axis(ax.name, _Z_FOLDED_CONST_AXES)
    ]
    if unknown_axes:
        raise ValueError(
            "add_folded_response_hists_dilepton: unsupported axis(es) "
            f"{unknown_axes} (not mapped along the muon pT trajectory and not "
            "known muon-pT-independent); supported dependent axes are "
            f"{sorted(_Z_FOLDED_AXIS_KINDS)}"
        )
    dep_indices = []
    dep_kinds = ROOT.std.vector["int"]()
    dep_axes = []
    for i, ax in enumerate(axes):
        if ax.name in _Z_FOLDED_AXIS_KINDS:
            dep_indices.append(i)
            dep_kinds.push_back(_Z_FOLDED_AXIS_KINDS[ax.name])
            dep_axes.append(ax)
    if not dep_indices:
        raise ValueError(
            "add_folded_response_hists_dilepton: no muon-pT-dependent axis in "
            f"{[a.name for a in axes]}"
        )
    traj_helper = ROOT.wrem.FoldedZTrajectoryHelper(
        folded.response_helper,
        float(pt_range[0]),
        float(pt_range[1]),
        float(mass_range[0]),
        float(mass_range[1]),
        dep_kinds,
        _cpp_axis_edges(dep_axes),
        int(iso_modes[0]),
        int(iso_modes[1]),
        float(iso_thresh),
        folded.ipw,
        folded.pwindow_floor,
    )
    prefix = f"{base_name}_foldedResponse"
    for leg_i, leg_coll in ((1, first_muon), (2, second_muon)):
        df = df.Define(
            f"{prefix}_idx{leg_i}",
            f"wrem::position_in_selection({leg_coll}, {reco_sel_GF})",
        )
        df = df.Define(f"{prefix}_matched{leg_i}", f"{prefix}_idx{leg_i} >= 0")
        df = df.Define(
            f"{prefix}_relIso{leg_i}",
            f"float({iso_branch}[{leg_coll}][0])",
        )
        for var, ctype in (
            ("genPt", "float"),
            ("genEta", "float"),
            ("genCharge", "int"),
        ):
            df = df.Define(
                f"{prefix}_{var}{leg_i}",
                f"{prefix}_matched{leg_i} ? {ctype}({reco_sel_GF}_{var}[{prefix}_idx{leg_i}]) : {ctype}(0)",
            )
    traj_col = f"{prefix}_traj"
    df = df.Define(
        traj_col,
        traj_helper,
        [
            f"{first_muon}_pt0",
            f"{first_muon}_eta0",
            f"{first_muon}_phi0",
            f"{first_muon}_charge0",
            f"{prefix}_relIso1",
            f"{prefix}_matched1",
            f"{prefix}_genPt1",
            f"{prefix}_genEta1",
            f"{prefix}_genCharge1",
            f"{second_muon}_pt0",
            f"{second_muon}_eta0",
            f"{second_muon}_phi0",
            f"{second_muon}_charge0",
            f"{prefix}_relIso2",
            f"{prefix}_matched2",
            f"{prefix}_genPt2",
            f"{prefix}_genEta2",
            f"{prefix}_genCharge2",
            "nominal_weight",
        ],
    )
    return _book_folded_hists_from_traj(
        df,
        axes,
        cols,
        dep_indices,
        results,
        folded,
        traj_col,
        base_name=base_name,
        storage_type=storage_type,
    )


def folded_response_template(N, F, d, M, clip=(0.1, 10.0), n_legs=1):
    """Folded templates from the nominal N, the folded nominal F, the folded changes d (trailing
    variation axes) and the realised leg-weighted yield M of the contributing muons: the expected
    per-leg shift dw_leg = clip(d / F, (clip[0] - 1) / n_legs, (clip[1] - 1) / n_legs) where
    F > 0 (0 elsewhere), applied to M: N + dw_leg * M. For n_legs = 1 this is identical to
    N + (clip(1 + d / F, *clip) - 1) * M; for n_legs = 2 (dilepton) it guarantees the full
    two-leg template stays inside [clip[0], clip[1]] * N. Returns the templates, the number of
    clipped (bin, variation) entries and the number of bins with M > 0 and F <= 0."""
    nextra = np.ndim(d) - np.ndim(N)
    N, F, M = (np.reshape(x, np.shape(x) + (1,) * nextra) for x in (N, F, M))
    pos = F > 0
    raw = np.divide(
        d, F, out=np.zeros(np.broadcast_shapes(np.shape(d), F.shape)), where=pos
    )
    lo = (clip[0] - 1.0) / float(n_legs)
    hi = (clip[1] - 1.0) / float(n_legs)
    dw = np.where(pos, np.clip(raw, lo, hi), 0.0)
    nclip = int(np.count_nonzero(pos & ((raw < lo) | (raw > hi))))
    nbad = int(np.count_nonzero((M > 0) & ~pos))
    return N + dw * M, nclip, nbad


def _inner_var_values(hdelta, nnom_axes):
    """Values of a folded delta histogram with flow bins kept on the nominal axes and inner
    bins selected on the trailing variation axes."""
    vals = hdelta.values(flow=True)
    sl = [slice(None)] * nnom_axes
    for ax in hdelta.axes[nnom_axes:]:
        lo = 1 if ax.traits.underflow else 0
        sl.append(slice(lo, lo + ax.size))
    return vals[tuple(sl)]


def convert_folded_response_hists(resultdict, folded, base_names=("nominal",)):
    """Build the folded templates of every family of `folded` (FoldedResponseHelpers), with the
    axes and meaning of the point-weight histograms, from the delta histograms of
    add_folded_response_hists[_dilepton] (see folded_response_template; mirrored families: up
    from +d, down from -d). The folded nominal is kept as <base_name>_muonResponseFolded_nominal
    and the intermediate *_delta histograms are dropped."""
    for proc, res in resultdict.items():
        if not isinstance(res, dict):
            continue
        out = res.get("output", {})
        for base_name in base_names:
            nom_key = f"{base_name}_{FOLDED_NOMINAL_SUFFIX}"
            mat_key = f"{base_name}_{FOLDED_MATCHED_SUFFIX}"
            if nom_key not in out:
                continue
            hnom = out[base_name].get()
            N = hnom.values(flow=True)
            M = out[mat_key].get().values(flow=True)
            F = out[nom_key].get().values(flow=True)
            msgs = []
            for (
                point_name,
                folded_name,
                helper,
                tensor_axes,
                mirrored,
            ) in folded.families:
                key = f"{base_name}_{folded_name}_delta"
                if key not in out:
                    continue
                d = _inner_var_values(out[key].get(), hnom.ndim)
                if mirrored:
                    if tensor_axes[-1].name != "downUpVar" or tensor_axes[-1].size != 2:
                        raise ValueError(f"{point_name}: unexpected downUpVar axis")
                    up, nclip_up, nbad = folded_response_template(
                        N, F, d, M, n_legs=folded.n_legs
                    )
                    down, nclip_down, _ = folded_response_template(
                        N, F, -d, M, n_legs=folded.n_legs
                    )
                    tmpl = np.stack([down, up], axis=-1)
                    nclip = nclip_up + nclip_down
                else:
                    tmpl, nclip, nbad = folded_response_template(
                        N, F, d, M, n_legs=folded.n_legs
                    )
                hout = hist.Hist(
                    *hnom.axes, *tensor_axes, storage=hist.storage.Double()
                )
                view = hout.view(flow=True)
                sl = [slice(None)] * hnom.ndim
                for ax in tensor_axes:
                    lo = 1 if ax.traits.underflow else 0
                    sl.append(slice(lo, lo + ax.size))
                view[tuple(sl)] = tmpl
                out[f"{base_name}_{folded_name}"] = wums.ioutils.H5PickleProxy(hout)
                del out[key]
                msgs.append(f"{base_name}_{folded_name} {nclip} of {tmpl.size} clipped")
            logger.info(
                f"{proc} ({base_name}): folded templates, "
                f"{int(np.count_nonzero((M > 0) & ~(F > 0)))} bins with realised muons but no "
                "folded nominal; " + ", ".join(msgs)
            )


def make_muon_calibration_helper_single(
    filename=data_dir + "/calibration/correctionResults_v718_idealgeom_gensim.root",
):

    helper = getattr(ROOT.wrem, "CVHCorrectorSingle<>")(filename)
    return helper


def get_dummy_uncertainties():
    axis_eta = hist.axis.Regular(48, -2.4, 2.4, name="eta")
    axis_calvar = hist.axis.Integer(
        0, 1, underflow=False, overflow=False, name="calvar"
    )
    axis_calparm = hist.axis.Integer(
        0, 4, underflow=False, overflow=False, name="calparm"
    )

    h = hist.Hist(axis_eta, axis_calvar, axis_calparm)

    # forward b-field-like
    h.values()[..., 0, 0] = 1e-4

    # set underflow and overflow to match boundaries
    h.values(flow=True)[0, ...] = h.values(flow=True)[1, ...]
    h.values(flow=True)[-1, ...] = h.values(flow=True)[-2, ...]

    return h


def make_smearing_grad_helper(
    filename=f"{data_dir}/calibration/resparms_dummy_eta48.root",
):

    f = ROOT.TFile.Open(filename)

    d = f.Get("d")
    d = narf.root_to_hist(d)

    f.Close()

    d = narf.hist_to_pyroot_boost(d)

    smearinggradhelper = ROOT.wrem.SmearingGradHelper[type(d)](ROOT.std.move(d))

    return smearinggradhelper


def make_jpsi_crctn_helper(filepath):
    f = uproot.open(filepath)

    # TODO: convert variable axis to regular if the bin width is uniform
    A, e, M = [x.to_hist() for x in [f["A"], f["e"], f["M"]]]

    # TODO: make this into a function in utilities/boostHistHelpers
    if (A.axes != e.axes) or (e.axes != M.axes):
        raise RuntimeError("A, e, M histograms have different axes!")
    else:
        axis_param = hist.axis.Regular(
            3, 0, 3, underflow=False, overflow=False, name="param"
        )
        hist_comb = hist.Hist(*A.axes, axis_param, storage=hist.storage.Double())
        hist_comb.view()[...] = np.stack([x.values() for x in [A, e, M]], axis=-1)

    hist_comb_cpp = narf.hist_to_pyroot_boost(hist_comb, tensor_rank=1)
    jpsi_crctn_helper = ROOT.wrem.JpsiCorrectionsRVecHelper[
        type(hist_comb_cpp).__cpp_name__
    ](ROOT.std.move(hist_comb_cpp))
    return jpsi_crctn_helper


def _define_muon_source_for_onnx_helper(df, reco_sel_GF):
    """Define ``{reco_sel_GF}_muon_source`` — an ``RVec<int>`` of
    ``Muon_genPartFlav`` values for the gen-matched reco muons,
    needed by the ONNX-reweight helpers (Jpsi scale and resolution
    uncertainty) as the per-muon class tag. The C++ helper applies
    the post-mapping rule (``genPartFlav == 15 -> 15, else 1``) and
    the ORT graph remaps the {1, 15, 443} integer codes to the
    compact {-1, 0, +1} representation the network was trained on.

    Guarded against multiple definition since both
    ``add_resolution_uncertainty`` and ``add_jpsi_crctn_stats_unc_hists``
    may want the column on the same dataframe.
    """
    col = f"{reco_sel_GF}_muon_source"
    if col in df.GetColumnNames():
        return df
    return df.Define(
        col,
        f"ROOT::VecOps::RVec<int>(Muon_genPartFlav[{reco_sel_GF}])",
    )


_ONNX_REWEIGHT_HELPER_PREFIXES = (
    "wrem::JpsiCorrectionsUncReweightHelper",
    "wrem::SmearingUncertaintyReweightHelper",
    "wrem::ZNonClosureParametrizedReweightHelper",
    "wrem::ZNonClosureParametrizedReweightHelperCorl",
    "wrem::ZNonClosureBinnedReweightHelper",
    "wrem::ZNonClosureBinnedReweightHelperCorl",
)


def _is_onnx_reweight_helper(helper):
    """True iff ``helper`` is one of the ONNX-backed reweight helpers
    declared in ``shift_smear_reweight_helpers.hpp`` (which carry the
    full reco+gen+φ kinematics through the trained network).  Used by
    the Define call sites to switch column lists; ``False`` on the
    analytic helpers and on anything else."""
    name = type(helper).__cpp_name__ if helper is not None else ""
    return any(name.startswith(p) for p in _ONNX_REWEIGHT_HELPER_PREFIXES)


def jpsi_style_cols(df, helper, reco_sel_GF, response_weight_col):
    """Return ``(df, cols)`` for calling a J/psi-style scale-uncertainty
    helper (any of ``JpsiCorrectionsUncHelperSplines``, the new
    ``JpsiCorrectionsUncReweightHelper``, the Z non-closure
    parametrized / binned helpers (Splines / analytic / Reweight
    variants) -- anything that takes a per-muon kinematic batch).

    For ONNX-backed helpers returns the 9-element list (kinematics +
    ``muon_source``) and defines the muon_source column on demand.
    The network gives the full multiplicative reweight directly, so
    the ``response_weight`` column is *not* consumed -- the spline
    response-weight evaluation can be skipped entirely when every
    consumer is ONNX-backed.

    For the analytic Splines helper returns the 7-element list
    including ``response_weight_col``.

    In both cases the caller appends ``nominal_weight`` (and any flag
    column such as ``AMFlag``) itself.
    """
    if _is_onnx_reweight_helper(helper):
        df = _define_muon_source_for_onnx_helper(df, reco_sel_GF)
        cols = [
            f"{reco_sel_GF}_recoPt",
            f"{reco_sel_GF}_recoEta",
            f"{reco_sel_GF}_recoPhi",
            f"{reco_sel_GF}_recoCharge",
            f"{reco_sel_GF}_genPt",
            f"{reco_sel_GF}_genEta",
            f"{reco_sel_GF}_genPhi",
            f"{reco_sel_GF}_genCharge",
            f"{reco_sel_GF}_muon_source",
        ]
    else:
        cols = [
            f"{reco_sel_GF}_recoPt",
            f"{reco_sel_GF}_recoEta",
            f"{reco_sel_GF}_recoCharge",
            f"{reco_sel_GF}_genPt",
            f"{reco_sel_GF}_genEta",
            f"{reco_sel_GF}_genCharge",
            response_weight_col,
        ]
    return df, cols


def make_jpsi_crctn_unc_helper(
    filepath_correction,
    scale_A=1.0,
    scale_e=1.0,
    scale_M=1.0,
    isW=True,
    scale_var_method="onnxReweight",
    include_covariance=True,
    central=False,
    central_eta_min=-1.4,
    central_eta_max=1.4,
    smearing=True,
    onnx_path=None,
    onnx_nslots=None,
):
    if onnx_path is None:
        onnx_path = default_shift_smear_reweight_onnx(smearing=smearing)

    f = ROOT.TFile.Open(filepath_correction)
    A = f.Get("A")
    e = f.Get("e")
    M = f.Get("M")

    A = narf.root_to_hist(A, axis_names=["scale_eta"])
    e = narf.root_to_hist(e, axis_names=["scale_eta"])
    M = narf.root_to_hist(M, axis_names=["scale_eta"])

    eta_axis_orig = A.axes["scale_eta"]
    neta_orig = eta_axis_orig.size

    if include_covariance:
        cov = f.Get("covariance_matrix")
        cov = narf.root_to_hist(cov)

    if central:
        eta_centers = eta_axis_orig.centers
        eta_idx = np.nonzero(
            (eta_centers >= central_eta_min) & (eta_centers <= central_eta_max)
        )[0]

        if eta_idx.size == 0:
            raise ValueError(
                "No eta bins selected for central J/Psi correction uncertainties."
            )

        start_idx = int(eta_idx[0])
        end_idx = int(eta_idx[-1]) + 1

        A = A[start_idx:end_idx]
        e = e[start_idx:end_idx]
        M = M[start_idx:end_idx]

    f.Close()

    axis_eta = A.axes["scale_eta"]
    neta = axis_eta.size
    n_scale_params = 3

    if include_covariance:
        cov = cov.values()
        nparmscov = cov.shape[0] // neta_orig
        nvars = neta * n_scale_params

        variances_ref = np.stack([A.variances(), e.variances(), M.variances()], axis=-1)
        variances = np.reshape(np.diag(cov), (neta_orig, nparmscov))[:, :n_scale_params]
        if central:
            variances = variances[start_idx:end_idx, :]

        if not np.all(np.isclose(variances, variances_ref, atol=0.0)):
            raise ValueError(
                "Covariance matrix is not consistent with parameter uncertainties or parameters are not in the expected order."
            )

        cov = np.reshape(cov, (neta_orig, nparmscov, neta_orig, nparmscov))
        cov = cov[:, :n_scale_params, :, :n_scale_params]

        if central:
            cov = cov[start_idx:end_idx, :, start_idx:end_idx, :]

        scales = [scale_A, scale_e, scale_M]
        for iparm, scale in enumerate(scales):
            cov[:, iparm, :, :] *= scale
            cov[:, :, :, iparm] *= scale

        cov = np.reshape(cov, (nvars, nvars))

        e, v = np.linalg.eigh(cov)
        var_mat = np.sqrt(e[None, :]) * v
        var_mat = np.reshape(var_mat, (neta, n_scale_params, nvars))
    else:
        logger.debug(
            f"Ignoring correlations and assigning a variation to each (A, e, M) for each eta bin (no eigen decomposition)"
        )
        nvars = neta * n_scale_params

        A_unc = np.sqrt(A.variances()) * scale_A
        e_unc = np.sqrt(e.variances()) * scale_e
        M_unc = np.sqrt(M.variances()) * scale_M

        uncs = np.stack([A_unc, e_unc, M_unc], axis=-1)

        var_mat = np.zeros((neta, n_scale_params, nvars))

        ivar = 0
        for ieta in range(neta):
            for iparm in range(n_scale_params):
                var_mat[ieta, iparm, ivar] = uncs[ieta, iparm]
                ivar += 1

    axis_scale_params = hist.axis.Integer(
        0, n_scale_params, underflow=False, overflow=False, name="scale_params"
    )
    axis_scale_params_unc = hist.axis.Integer(
        0, nvars, underflow=False, overflow=False, name="unc"
    )

    hist_scale_params_unc = hist.Hist(
        axis_eta, axis_scale_params, axis_scale_params_unc
    )
    hist_scale_params_unc[...] = var_mat

    hist_scale_params_unc_cpp = narf.hist_to_pyroot_boost(
        hist_scale_params_unc, tensor_rank=2
    )

    if scale_var_method == "smearingWeightsGaus":
        helper = ROOT.wrem.JpsiCorrectionsUncHelper[
            type(hist_scale_params_unc_cpp).__cpp_name__
        ](ROOT.std.move(hist_scale_params_unc_cpp))
    elif scale_var_method in ("smearingWeightsSplines", "onnxReweight"):
        # Both routes share the same boost-histogram input and the same
        # ``out_tensor_t`` shape; only the per-muon evaluation differs.
        # See ``_make_jpsi_style_unc_helper``.
        helper = _make_jpsi_style_unc_helper(
            hist_scale_params_unc_cpp,
            scale_var_method,
            onnx_path,
            onnx_nslots,
        )
    elif scale_var_method == "massWeights":
        nweights = 21 if isW else 23
        helper = ROOT.wrem.JpsiCorrectionsUncHelper_massWeights[
            type(hist_scale_params_unc_cpp).__cpp_name__, nweights
        ](ROOT.std.move(hist_scale_params_unc_cpp))
    helper.tensor_axes = (hist_scale_params_unc.axes["unc"], binning.down_up_axis)
    return helper


def make_dummy_closure_uncertainty_helper(neta=24, etalow=-2.4, etahigh=2.4):

    n_scale_params = 3
    n_var_params = 2

    nvars = n_var_params * neta

    axis_eta = hist.axis.Regular(neta, etalow, etahigh, name="scale_eta")
    axis_scale_params = hist.axis.Integer(
        0, n_scale_params, underflow=False, overflow=False, name="scale_params"
    )
    axis_scale_params_unc = hist.axis.Integer(
        0, nvars, underflow=False, overflow=False, name="unc"
    )

    hist_scale_params_unc = hist.Hist(
        axis_eta, axis_scale_params, axis_scale_params_unc
    )

    ivar = 0
    for ieta in range(neta):
        for iparm in [0, 2]:
            if iparm == 0:
                var_size = 1e-4
            elif iparm == 2:
                var_size = 1e-4 / 50.0

            hist_scale_params_unc.values()[ieta, iparm, ivar] = var_size

            ivar += 1

    print(hist_scale_params_unc.values())

    hist_scale_params_unc_cpp = narf.hist_to_pyroot_boost(
        hist_scale_params_unc, tensor_rank=2
    )

    helper = ROOT.wrem.JpsiCorrectionsUncHelperSplines[
        type(hist_scale_params_unc_cpp).__cpp_name__
    ](ROOT.std.move(hist_scale_params_unc_cpp))

    helper.tensor_axes = (hist_scale_params_unc.axes["unc"], binning.down_up_axis)
    return helper


def _make_jpsi_style_unc_helper(
    hist_scale_params_unc_cpp,
    scale_var_method,
    onnx_path,
    onnx_nslots,
):
    """Instantiate a J/psi-style scale-uncertainty helper from a packed
    ``[eta × scale_params × unc]`` boost histogram.

    Closure-uncertainty and J/psi-stats-uncertainty share this final
    instantiation step -- only the histogram contents differ. Routing to
    the ONNX-backed ``JpsiCorrectionsUncReweightHelper`` vs. the analytic
    ``JpsiCorrectionsUncHelperSplines`` is identical in both cases.
    """
    type_str = type(hist_scale_params_unc_cpp).__cpp_name__
    if scale_var_method == "onnxReweight":
        n = (
            int(onnx_nslots)
            if onnx_nslots is not None
            else (ROOT.GetThreadPoolSize() if ROOT.IsImplicitMTEnabled() else 1)
        )
        return ROOT.wrem.JpsiCorrectionsUncReweightHelper[type_str](
            ROOT.std.move(hist_scale_params_unc_cpp),
            str(onnx_path),
            max(int(n), 1),
        )
    return ROOT.wrem.JpsiCorrectionsUncHelperSplines[type_str](
        ROOT.std.move(hist_scale_params_unc_cpp),
    )


def make_closure_uncertainty_helper(
    filepath_correction,
    scale_var_method="onnxReweight",
    smearing=True,
    onnx_path=None,
    onnx_nslots=None,
):
    if onnx_path is None:
        onnx_path = default_shift_smear_reweight_onnx(smearing=smearing)

    f = ROOT.TFile.Open(filepath_correction)
    A = f.Get("AZ")
    M = f.Get("MZ")
    cov = f.Get("covariance_matrix")

    A = narf.root_to_hist(A, axis_names=["scale_eta"])
    M = narf.root_to_hist(M, axis_names=["scale_eta"])
    cov = narf.root_to_hist(cov)

    f.Close()

    axis_eta = A.axes["scale_eta"]
    neta = axis_eta.size

    cov = cov.values()
    nparmscov = cov.shape[0] // neta
    n_scale_params = 3
    nvars = neta * n_scale_params

    variances_ref = np.stack([A.variances(), M.variances()], axis=-1)
    variances = np.reshape(np.diag(cov), (neta, nparmscov))[:, :n_scale_params]

    if not np.all(np.isclose(variances, variances_ref, atol=0.0)):
        raise ValueError(
            "Covariance matrix is not consistent with parameter uncertainties or parameters are not in the expected order."
        )

    cov = np.reshape(cov, (neta, nparmscov, neta, nparmscov))
    covin = cov
    cov = np.zeros((neta, n_scale_params, neta, n_scale_params), dtype=np.float64)

    cov[:, 0, :, 0] = covin[:, 0, :, 0]
    cov[:, 2, :, 2] = covin[:, 1, :, 1]
    cov[:, 0, :, 2] = covin[:, 0, :, 1]
    cov[:, 2, :, 0] = covin[:, 1, :, 0]

    cov = np.reshape(cov, (nvars, nvars))

    # mz = 91.1876
    # mzerr = 2.1e-3
    # zvarsize = np.sqrt((mzerr/mz)**2 + 2e-5**2)
    # zvar = np.zeros((neta, n_scale_params), dtype=np.float64)
    # zvar[:, 0] = zvarsize
    # zvar = np.reshape(zvar, (nvars, 1))
    # cov += zvar @ zvar.T
    #
    # alignment_var = np.zeros((neta, n_scale_params), dtype=np.float64)
    # alignment_var[:, 2] = 3.5e-6
    # alignment_var = np.reshape(alignment_var, (nvars, 1))
    # cov += alignment_var @ alignment_var.T

    e, v = np.linalg.eigh(cov)
    e = np.maximum(e, 0.0)
    var_mat = np.sqrt(e[None, :]) * v
    var_mat = np.reshape(var_mat, (neta, n_scale_params, nvars))

    if not np.all(np.isfinite(var_mat)):
        raise ValueError("Variations not finite")

    axis_scale_params = hist.axis.Integer(
        0, n_scale_params, underflow=False, overflow=False, name="scale_params"
    )
    axis_scale_params_unc = hist.axis.Integer(
        0, nvars, underflow=False, overflow=False, name="unc"
    )

    hist_scale_params_unc = hist.Hist(
        axis_eta, axis_scale_params, axis_scale_params_unc
    )
    hist_scale_params_unc[...] = var_mat

    hist_scale_params_unc_cpp = narf.hist_to_pyroot_boost(
        hist_scale_params_unc, tensor_rank=2
    )

    helper = _make_jpsi_style_unc_helper(
        hist_scale_params_unc_cpp,
        scale_var_method,
        onnx_path,
        onnx_nslots,
    )

    helper.tensor_axes = (hist_scale_params_unc.axes["unc"], binning.down_up_axis)
    return helper


def make_uniform_closure_uncertainty_helper(
    iparm=0,
    val=1e-5,
    scale_var_method="onnxReweight",
    smearing=True,
    onnx_path=None,
    onnx_nslots=None,
):
    if onnx_path is None:
        onnx_path = default_shift_smear_reweight_onnx(smearing=smearing)
    nvars = 1
    n_scale_params = 3

    axis_eta = hist.axis.Regular(1, -2.4, 2.4, name="scale_eta")
    axis_scale_params = hist.axis.Integer(
        0, n_scale_params, underflow=False, overflow=False, name="scale_params"
    )
    axis_scale_params_unc = hist.axis.Integer(
        0, nvars, underflow=False, overflow=False, name="unc"
    )

    hist_scale_params_unc = hist.Hist(
        axis_eta, axis_scale_params, axis_scale_params_unc
    )
    hist_scale_params_unc.values()[:, iparm, 0] = val

    hist_scale_params_unc_cpp = narf.hist_to_pyroot_boost(
        hist_scale_params_unc, tensor_rank=2
    )

    helper = _make_jpsi_style_unc_helper(
        hist_scale_params_unc_cpp,
        scale_var_method,
        onnx_path,
        onnx_nslots,
    )

    helper.tensor_axes = (hist_scale_params_unc.axes["unc"], binning.down_up_axis)
    return helper


def make_Z_non_closure_parametrized_helper(
    filepath_correction,
    filepath_tflite,
    n_eta_bins=24,
    n_scale_params=3,
    correlated=False,
    scale_var_method="onnxReweight",
    smearing=True,
    onnx_path=None,
    onnx_nslots=None,
    dummy_A=True,
    dummy_M=False,
    dummy_A_mag=7.5e-5,
    dummy_M_mag=0,
):
    if onnx_path is None:
        onnx_path = default_shift_smear_reweight_onnx(smearing=smearing)
    f = uproot.open(filepath_correction)
    M = f["MZ"].to_hist()
    A = f["AZ"].to_hist()

    axis_eta = hist.axis.Regular(n_eta_bins, -2.4, 2.4, name="eta")
    axis_scale_params = hist.axis.Regular(n_scale_params, 0, 1, name="scale_params")
    hist_non_closure = hist.Hist(axis_eta, axis_scale_params)
    if dummy_A:
        hist_non_closure.view()[..., 0] = np.full(n_eta_bins, dummy_A_mag)
    else:
        hist_non_closure.view()[..., 0] = A.values()
    hist_non_closure.view()[..., 1] = np.zeros(n_eta_bins)
    if dummy_M:
        hist_non_closure.view()[..., 2] = np.full(n_eta_bins, dummy_M_mag)
    else:
        hist_non_closure.view()[..., 2] = M.values()

    hist_non_closure_cpp = narf.hist_to_pyroot_boost(hist_non_closure, tensor_rank=1)
    type_str = type(hist_non_closure_cpp).__cpp_name__
    is_onnx = scale_var_method == "onnxReweight"
    is_splines = scale_var_method == "smearingWeightsSplines"
    if correlated:
        if is_onnx:
            n = (
                int(onnx_nslots)
                if onnx_nslots is not None
                else (ROOT.GetThreadPoolSize() if ROOT.IsImplicitMTEnabled() else 1)
            )
            z_non_closure_helper = ROOT.wrem.ZNonClosureParametrizedReweightHelperCorl[
                type_str, n_eta_bins
            ](
                ROOT.std.move(hist_non_closure_cpp),
                str(onnx_path),
                max(int(n), 1),
            )
        elif is_splines:
            z_non_closure_helper = ROOT.wrem.ZNonClosureParametrizedHelperSplinesCorl[
                type_str, n_eta_bins
            ](ROOT.std.move(hist_non_closure_cpp))
        else:
            z_non_closure_helper = ROOT.wrem.ZNonClosureParametrizedHelperCorl[
                type_str, n_eta_bins
            ](ROOT.std.move(hist_non_closure_cpp))
        z_non_closure_helper.tensor_axes = tuple([binning.down_up_axis])
        return z_non_closure_helper
    else:
        if is_onnx:
            n = (
                int(onnx_nslots)
                if onnx_nslots is not None
                else (ROOT.GetThreadPoolSize() if ROOT.IsImplicitMTEnabled() else 1)
            )
            z_non_closure_helper = ROOT.wrem.ZNonClosureParametrizedReweightHelper[
                type_str, n_eta_bins
            ](
                ROOT.std.move(hist_non_closure_cpp),
                str(onnx_path),
                max(int(n), 1),
            )
        elif is_splines:
            z_non_closure_helper = ROOT.wrem.ZNonClosureParametrizedHelperSplines[
                type_str, n_eta_bins
            ](filepath_tflite, ROOT.std.move(hist_non_closure_cpp))
        else:
            z_non_closure_helper = ROOT.wrem.ZNonClosureParametrizedHelper[
                type_str, n_eta_bins
            ](ROOT.std.move(hist_non_closure_cpp))
        z_non_closure_helper.tensor_axes = (
            hist.axis.Regular(n_eta_bins, 0, n_eta_bins, name="unc"),
            binning.down_up_axis,
        )
        return z_non_closure_helper


def make_Z_non_closure_binned_helper(
    filepath_correction,
    filepath_tflite,
    n_eta_bins=24,
    n_pt_bins=5,
    correlated=False,
    scale_var_method="onnxReweight",
    smearing=True,
    onnx_path=None,
    onnx_nslots=None,
):
    if onnx_path is None:
        onnx_path = default_shift_smear_reweight_onnx(smearing=smearing)
    f = uproot.open(filepath_correction)

    # TODO: convert variable axis to regular if the bin width is uniform
    hist_non_closure = f["closure"].to_hist()
    hist_non_closure_cpp = narf.hist_to_pyroot_boost(hist_non_closure)
    type_str = type(hist_non_closure_cpp).__cpp_name__
    is_onnx = scale_var_method == "onnxReweight"
    is_splines = scale_var_method == "smearingWeightsSplines"
    if correlated:
        if is_onnx:
            n = (
                int(onnx_nslots)
                if onnx_nslots is not None
                else (ROOT.GetThreadPoolSize() if ROOT.IsImplicitMTEnabled() else 1)
            )
            z_non_closure_helper = ROOT.wrem.ZNonClosureBinnedReweightHelperCorl[
                type_str, n_eta_bins, n_pt_bins
            ](
                ROOT.std.move(hist_non_closure_cpp),
                str(onnx_path),
                max(int(n), 1),
            )
        else:
            z_non_closure_helper = ROOT.wrem.ZNonClosureBinnedHelperCorl[
                type_str, n_eta_bins, n_pt_bins
            ](ROOT.std.move(hist_non_closure_cpp))
        z_non_closure_helper.tensor_axes = tuple([binning.down_up_axis])
        return z_non_closure_helper
    else:
        if is_onnx:
            n = (
                int(onnx_nslots)
                if onnx_nslots is not None
                else (ROOT.GetThreadPoolSize() if ROOT.IsImplicitMTEnabled() else 1)
            )
            z_non_closure_helper = ROOT.wrem.ZNonClosureBinnedReweightHelper[
                type_str, n_eta_bins, n_pt_bins
            ](
                ROOT.std.move(hist_non_closure_cpp),
                str(onnx_path),
                max(int(n), 1),
            )
        elif is_splines:
            z_non_closure_helper = ROOT.wrem.ZNonClosureBinnedHelperSplines[
                type_str, n_eta_bins, n_pt_bins
            ](filepath_tflite, ROOT.std.move(hist_non_closure_cpp))
        else:
            z_non_closure_helper = ROOT.wrem.ZNonClosureBinnedHelper[
                type_str, n_eta_bins, n_pt_bins
            ](ROOT.std.move(hist_non_closure_cpp))
        z_non_closure_helper.tensor_axes = (
            hist.axis.Regular(n_eta_bins, 0, n_eta_bins, name="unc_ieta"),
            hist.axis.Regular(n_pt_bins, 0, n_pt_bins, name="unc_ipt"),
            binning.down_up_axis,
        )
        return z_non_closure_helper


# returns the cov mat of only scale parameters in eta bins, in the form of a 2D numpy array
# there are 3 scale params (A, e, M) + 3 resolution params for each eta bin in the jpsi calib file
def get_jpsi_scale_param_cov_mat(
    cov, n_scale_params=3, n_tot_params=4, n_eta_bins=24, scale=1.0
):
    cov_dim = len(cov.axes[0].edges) - 1
    if cov_dim != n_tot_params * n_eta_bins:
        raise ValueError(
            f"dimension of the covariance matrix {cov_dim} doesn't match the input number of "
            f"total parameters {n_tot_params} times the number of eta bins {n_eta_bins}"
        )
    idx_first_param = np.arange(0, cov_dim, n_tot_params)
    idx_scale_params = np.sort(
        reduce(np.append, [(idx_first_param + i) for i in range(n_scale_params)])
    )
    cov_scale_params = np.empty(
        [n_scale_params * n_eta_bins, n_scale_params * n_eta_bins]
    )
    for irow_scale_params, irow_all_params in enumerate(idx_scale_params):
        cov_scale_params[irow_scale_params, :] = scale * np.take(
            cov.values()[irow_all_params], idx_scale_params
        )
    return cov_scale_params


def crop_cov_mat(filepath, n_tot_params=4, n_cropped_eta_bins=2):
    f = uproot.open(filepath)
    filename = filepath.split("/")[-1]
    cov_mat = np.array(f["covariance_matrix"].to_hist().values())
    start_idx = n_tot_params * n_cropped_eta_bins
    cov_mat_cropped = cov_mat[start_idx:-start_idx, start_idx:-start_idx]
    fout = uproot.recreate(filename.split(".")[0] + "_cropped_eta" + ".root")
    fout["covariance_matrix"] = cov_mat_cropped


def define_lblcorr_muons(df, cvh_helper, corr_branch="cvh"):

    # split the nested vectors
    df = df.Define(
        "Muon_cvhmergedGlobalIdxs",
        "wrem::splitNestedRVec(Muon_cvhmergedGlobalIdxs_Vals, Muon_cvhmergedGlobalIdxs_Counts)",
    )
    df = df.Define(
        f"Muon_{corr_branch}JacRef",
        f"wrem::splitNestedRVec(Muon_{corr_branch}JacRef_Vals, Muon_{corr_branch}JacRef_Counts)",
    )

    df = df.Define(
        "Muon_lblMom4Charge",
        cvh_helper,
        [
            f"Muon_{corr_branch}Pt",
            f"Muon_{corr_branch}Eta",
            f"Muon_{corr_branch}Phi",
            f"Muon_{corr_branch}Charge",
            "Muon_cvhmergedGlobalIdxs",
            f"Muon_{corr_branch}JacRef",
        ],
    )

    # split into individual vectors
    df = df.Define(
        "Muon_lblPt",
        "ROOT::VecOps::RVec<float> res(Muon_lblMom4Charge.size()); std::transform(Muon_lblMom4Charge.begin(), Muon_lblMom4Charge.end(), res.begin(), [](const auto &x) { return x.first.Pt(); } ); return res;",
    )
    df = df.Define(
        "Muon_lblEta",
        "ROOT::VecOps::RVec<float> res(Muon_lblMom4Charge.size()); std::transform(Muon_lblMom4Charge.begin(), Muon_lblMom4Charge.end(), res.begin(), [](const auto &x) { return x.first.Eta(); } ); return res;",
    )
    df = df.Define(
        "Muon_lblPhi",
        "ROOT::VecOps::RVec<float> res(Muon_lblMom4Charge.size()); std::transform(Muon_lblMom4Charge.begin(), Muon_lblMom4Charge.end(), res.begin(), [](const auto &x) { return x.first.Phi(); } ); return res;",
    )
    df = df.Define(
        "Muon_lblCharge",
        "ROOT::VecOps::RVec<int> res(Muon_lblMom4Charge.size()); std::transform(Muon_lblMom4Charge.begin(), Muon_lblMom4Charge.end(), res.begin(), [](const auto &x) { return x.second; }); return res;",
    )
    return df


def define_corrected_muons(
    df, cvh_helper, jpsi_helper, args, dataset, smearing_helper=None, bias_helper=None
):
    if not (dataset.is_data or dataset.name in samples.vprocs):
        corr_type = "none"
    else:
        corr_type = args.muonCorrData if dataset.is_data else args.muonCorrMC

    # use continuous variable helix fits (cvh) with ideal or non ideal geometry
    corr_branch = "cvhideal" if "idealMC" in corr_type else "cvh"

    # layer-by-layer corrections (lbl)
    if "lbl" in corr_type:
        df = define_lblcorr_muons(df, cvh_helper, corr_branch)
        muon = "Muon_lbl"
    elif corr_type != "none":
        muon = f"Muon_{corr_branch}"
    else:
        muon = "Muon"

    # calibrations from J/Psi massfits
    if "massfit" in corr_type:
        df = df.Define(
            "Muon_jpsiCorrectedPt",
            jpsi_helper,
            [muon_var_name(muon, var) for var in ["pt", "eta", "charge"]],
        )
        muon_pt = "Muon_jpsiCorrected"
    else:
        muon_pt = muon

    # Muon momentum scale resolution
    if not dataset.is_data and smearing_helper:
        df = df.Define(
            "Muon_smearedPt",
            smearing_helper,
            [
                "run",
                "luminosityBlock",
                "event",
                muon_var_name(muon_pt, "pt"),
                muon_var_name(muon, "eta"),
            ],
        )
        muon_pt = "Muon_smeared"

    # Bias corrections from nonclosure
    if not dataset.is_data and bias_helper:
        if args.biasCalibration in ["parameterized", "A", "M"]:
            df = df.Define(
                "Muon_biasedPtData",
                bias_helper,
                [
                    muon_var_name(muon_pt, "pt"),
                    muon_var_name(muon, "eta"),
                    muon_var_name(muon, "charge"),
                ],
            )
        else:
            df = df.Define(
                "Muon_biasedPtData",
                bias_helper,
                ["rdfslot_", muon_var_name(muon_pt, "pt"), muon_var_name(muon, "eta")],
            )

        # bias derived from data -> invert to apply on MC
        df = df.Define(
            "Muon_biasedPt",
            "{0}/Muon_biasedPtData * {0}".format(muon_var_name(muon_pt, "pt")),
        )

        muon_pt = "Muon_biased"

    for var in ["pt", "eta", "phi", "charge"]:
        mu_name = muon_pt if var == "pt" else muon
        df = df.Alias(muon_var_name("Muon_corrected", var), muon_var_name(mu_name, var))

    return df


def getColName_genFiltered_recoMuonSel(reco_sel="goodMuons", require_prompt=True):
    genMatch_condition = "Prompt" if require_prompt else "FSonly"
    return f"{reco_sel}_genTruth_{genMatch_condition}"


def define_genFiltered_recoMuonSel(df, reco_sel="goodMuons", require_prompt=True):
    col_name = getColName_genFiltered_recoMuonSel(reco_sel, require_prompt)
    require_prompt = "true" if require_prompt else "false"
    df = df.Define(
        col_name,
        (
            f"wrem::filterRecoMuonsByGenTruth("
            f"    {reco_sel},"
            "    Muon_genPartIdx,"
            "    GenPart_pdgId,"
            "    GenPart_statusFlags,"
            "    GenPart_status,"
            f"    {require_prompt}"
            ")"
        ),
    )
    return df


def define_covMatFiltered_recoMuonSel(df, reco_sel="goodMuons"):
    df = df.Redefine(
        f"{reco_sel}",
        (
            f"wrem::filterRecoMuonsByCovMat("
            f"    {reco_sel},"
            "    Muon_cvhMomCov_Vals,"
            "    Muon_cvhMomCov_Counts"
            ")"
        ),
    )
    return df


def muon_var_name(mu_type, var):
    return mu_type + (f"_{var}" if mu_type == "Muon" else var.capitalize())


def define_matched_gen_muons_covMat(df, reco_sel="goodMuons"):
    df = df.Define(
        f"{reco_sel}_covMat",
        (
            "wrem::getCovMatForSelectedRecoMuons<float>("
            f"    Muon_cvhMomCov_Vals, Muon_cvhMomCov_Counts, {reco_sel}"
            ");"
        ),
    )
    return df


# this returns the kinematic variables of a collection of GEN muons matching a subset of RECO muons
# (0 for the RECO muons without a matched GEN particle)
def define_matched_gen_muons_kinematics(
    df, reco_sel="goodMuons", kinematic_vars=["pt", "eta", "phi", "charge"]
):
    for var in kinematic_vars:
        if var == "charge":
            var = "pdgId"
        df = df.Define(
            f"{reco_sel}_gen{var.capitalize()}",
            f"wrem::takeGenPartOrDefault(GenPart_{var}, ROOT::VecOps::RVec<int>(Muon_genPartIdx[{reco_sel}]));",
        )
        if var == "pdgId":
            df = df.Define(
                f"{reco_sel}_genCharge",
                (
                    f"ROOT::VecOps::RVec<int> res({reco_sel}_gen{var.capitalize()}.size());"
                    "for (int i = 0; i < res.size(); i++) {"
                    f"    res[i] = ({reco_sel}_gen{var.capitalize()}[i] > 0 ? -1 : 1);"
                    "}"
                    "return res;"
                ),
            )
    return df


def calculate_matched_gen_muon_kinematics(df, reco_sel="goodMuons"):
    df = df.Define(
        f"{reco_sel}_genTheta",
        (
            f"ROOT::VecOps::RVec<double> res({reco_sel}_genEta.size());"
            "for (int i = 0; i < res.size(); i++) {"
            f"    res[i] = wrem::calculateTheta({reco_sel}_genEta[i]);"
            "}"
            "return res;"
        ),
    )
    df = df.Define(
        f"{reco_sel}_genP",
        (
            f"ROOT::VecOps::RVec<double> res({reco_sel}_genPt.size());"
            "for (int i = 0; i < res.size(); i++) {"
            f"    res[i] = {reco_sel}_genPt[i] / std::sin({reco_sel}_genTheta[i]);"
            "}"
            "return res;"
        ),
    )
    df = df.Define(
        f"{reco_sel}_genQop",
        (
            f"ROOT::VecOps::RVec<double> res({reco_sel}_genCharge.size());"
            "for (int i = 0; i < res.size(); i++) {"
            f"    res[i] = {reco_sel}_genCharge[i] / {reco_sel}_genP[i];"
            "}"
            "return res;"
        ),
    )
    return df


def define_matched_genSmeared_muon_kinematics(df, reco_sel="goodMuons"):
    df = df.Define(
        f"{reco_sel}_genSmearedQop",
        f"wrem::smearGenQop(run, luminosityBlock, event, {reco_sel}, "
        f"{reco_sel}_covMat, {reco_sel}_genQop)",
    )
    df = df.Define(
        f"{reco_sel}_genSmearedPt",
        (
            f"ROOT::VecOps::RVec<double> res({reco_sel}_genPt.size());"
            "for (int i = 0; i < res.size(); i++) {"
            f"    res[i] = {reco_sel}_genCharge[i] * std::sin({reco_sel}_genTheta[i]) / {reco_sel}_genSmearedQop[i];"
            "}"
            "return res;"
        ),
    )
    df = df.Define(f"{reco_sel}_genSmearedEta", f"{reco_sel}_genEta")
    df = df.Define(f"{reco_sel}_genSmearedPhi", f"{reco_sel}_genPhi")
    df = df.Define(f"{reco_sel}_genSmearedCharge", f"{reco_sel}_genCharge")
    return df


def define_matched_reco_muon_kinematics(
    df, reco_sel="goodMuons", kinematic_vars=["pt", "eta", "phi", "charge"]
):
    for var in kinematic_vars:
        reco_muon_col = muon_var_name("Muon_corrected", var)
        df = df.Define(
            f"{reco_sel}_reco{var.capitalize()}", f"{reco_muon_col}[{reco_sel}];"
        )
    return df


def define_corrected_reco_muon_kinematics(
    df, muons="goodMuons", kinematic_vars=["pt", "eta", "phi", "charge"], index=0
):
    for var in kinematic_vars:
        df = df.Define(
            f"{muons}_{var.lower()}{index}",
            f"Muon_corrected{var.capitalize()}[{muons}][{index}]",
        )
    return df


def add_jpsi_crctn_stats_unc_hists(
    args,
    df,
    axes,
    results,
    nominal_cols,
    nominal_cols_gen_smeared,
    calib_filepaths,
    jpsi_crctn_data_unc_helper,
    smearing_weights_procs,
    reco_sel_GF,
    dataset_name,
    isW,
    storage_type=hist.storage.Double(),
):
    df = df.DefinePerSample("bool_true", "true")
    df = df.DefinePerSample("bool_false", "false")

    if args.muonScaleVariation == "smearingWeightsGaus" or args.validationHists:
        smearing_weights_procs.append(dataset_name)
        if args.muonScaleVariation == "smearingWeightsGaus":
            jpsi_unc_helper = jpsi_crctn_data_unc_helper
        else:
            jpsi_unc_helper = make_jpsi_crctn_unc_helper(
                calib_filepaths["data_corrfile"][args.muonCorrData],
                scale_var_method="smearingWeightsGaus",
            )
        df = df.Define(
            "muonScaleSyst_responseWeights_tensor_gaus",
            jpsi_unc_helper,
            [
                f"{reco_sel_GF}_genQop",
                f"{reco_sel_GF}_genPhi",
                f"{reco_sel_GF}_genEta",
                f"{reco_sel_GF}_genSmearedQop",
                f"{reco_sel_GF}_genSmearedPhi",
                f"{reco_sel_GF}_genSmearedEta",
                f"{reco_sel_GF}_genSmearedCharge",
                f"{reco_sel_GF}_genSmearedPt",
                f"{reco_sel_GF}_covMat",
                "nominal_weight",
                "bool_false",
            ],
        )
        if args.validationHists:
            muonScaleSyst_responseWeights_gaus = df.HistoBoost(
                "muonScaleSyst_responseWeights_gaus",
                axes,
                [
                    *nominal_cols_gen_smeared,
                    "muonScaleSyst_responseWeights_tensor_gaus",
                ],
                tensor_axes=jpsi_unc_helper.tensor_axes,
                storage=hist.storage.Double(),
            )
            results.append(muonScaleSyst_responseWeights_gaus)

    if args.muonScaleVariation == "smearingWeightsSplines" or args.validationHists:
        if args.muonScaleVariation == "smearingWeightsSplines":
            jpsi_unc_helper = jpsi_crctn_data_unc_helper
        else:
            jpsi_unc_helper = make_jpsi_crctn_unc_helper(
                calib_filepaths["data_corrfile"][args.muonCorrData],
                scale_var_method="smearingWeightsSplines",
            )
        df, splines_cols = jpsi_style_cols(
            df,
            jpsi_unc_helper,
            reco_sel_GF,
            f"{reco_sel_GF}_response_weight",
        )
        df = df.Define(
            "muonScaleSyst_responseWeights_tensor_splines",
            jpsi_unc_helper,
            [*splines_cols, "nominal_weight"],
        )
        if args.validationHists:
            muonScaleSyst_responseWeights_splines = df.HistoBoost(
                "muonScaleSyst_responseWeights_splines",
                axes,
                [*nominal_cols, "muonScaleSyst_responseWeights_tensor_splines"],
                tensor_axes=jpsi_unc_helper.tensor_axes,
                storage=hist.storage.Double(),
            )
            results.append(muonScaleSyst_responseWeights_splines)

    if args.muonScaleVariation == "onnxReweight" or args.validationHists:
        if args.muonScaleVariation == "onnxReweight":
            jpsi_unc_helper = jpsi_crctn_data_unc_helper
        else:
            jpsi_unc_helper = make_jpsi_crctn_unc_helper(
                calib_filepaths["data_corrfile"][args.muonCorrData],
                scale_var_method="onnxReweight",
                smearing=not getattr(args, "noSmearing", False),
            )
        df, onnx_cols = jpsi_style_cols(
            df,
            jpsi_unc_helper,
            reco_sel_GF,
            f"{reco_sel_GF}_response_weight",
        )
        df = df.Define(
            "muonScaleSyst_responseWeights_tensor_onnx",
            jpsi_unc_helper,
            [*onnx_cols, "nominal_weight"],
        )
        if args.validationHists:
            muonScaleSyst_responseWeights_onnx = df.HistoBoost(
                "muonScaleSyst_responseWeights_onnx",
                axes,
                [*nominal_cols, "muonScaleSyst_responseWeights_tensor_onnx"],
                tensor_axes=jpsi_unc_helper.tensor_axes,
                storage=hist.storage.Double(),
            )
            results.append(muonScaleSyst_responseWeights_onnx)

    if args.muonScaleVariation == "massWeights" or args.validationHists:
        if args.muonScaleVariation == "massWeights" and isW:
            jpsi_unc_helper = jpsi_crctn_data_unc_helper
        else:
            jpsi_unc_helper = make_jpsi_crctn_unc_helper(
                calib_filepaths["data_corrfile"][args.muonCorrData],
                isW=isW,
                scale_var_method="massWeights",
            )  # need to make a new massweights helper due to different nweights for Z and W
        df = df.Define(
            "muonScaleSyst_responseWeights_tensor_massWeights",
            jpsi_unc_helper,
            [
                f"{reco_sel_GF}_eta0_reco",
                f"{reco_sel_GF}_charge0_reco",
                f"{reco_sel_GF}_pt0_reco",
                "massWeight_tensor",
                "nominal_weight",
                f"bool_{str(isW).lower()}",
            ],
        )
        if args.validationHists:
            muonScaleSyst_responseWeights_massWeights = df.HistoBoost(
                "muonScaleSyst_responseWeights_massWeights",
                axes,
                [*nominal_cols, "muonScaleSyst_responseWeights_tensor_massWeights"],
                tensor_axes=jpsi_unc_helper.tensor_axes,
                storage=hist.storage.Double(),
            )
            results.append(muonScaleSyst_responseWeights_massWeights)

    # Set the nominal muon scale variation.
    # If the scale var is derived from smearingWeightsGaus on the smeared-GEN,
    # the nominal will be the transported variation on RECO
    if not args.muonScaleVariation == "smearingWeightsGaus":
        if args.muonScaleVariation == "smearingWeightsSplines":
            df = df.Define(
                "nominal_muonScaleSyst_responseWeights_tensor",
                "muonScaleSyst_responseWeights_tensor_splines",
            )
        elif args.muonScaleVariation == "massWeights":
            df = df.Define(
                "nominal_muonScaleSyst_responseWeights_tensor",
                "muonScaleSyst_responseWeights_tensor_massWeights",
            )
        elif args.muonScaleVariation == "onnxReweight":
            df = df.Define(
                "nominal_muonScaleSyst_responseWeights_tensor",
                "muonScaleSyst_responseWeights_tensor_onnx",
            )
        nominal_muonScaleSyst_responseWeights = df.HistoBoost(
            "nominal_muonScaleSyst_responseWeights",
            axes,
            [*nominal_cols, "nominal_muonScaleSyst_responseWeights_tensor"],
            tensor_axes=jpsi_crctn_data_unc_helper.tensor_axes,
            storage=storage_type,
        )
        results.append(nominal_muonScaleSyst_responseWeights)
    return df


def add_jpsi_crctn_Z_non_closure_hists(
    args,
    df,
    nominal_axes,
    results,
    nominal_cols,
    nominal_cols_gen_smeared,
    z_non_closure_parametrized_helper,
    z_non_closure_binned_helper,
    reco_sel_GF,
    storage_type=hist.storage.Double(),
):
    if _is_onnx_reweight_helper(
        z_non_closure_parametrized_helper
    ) or _is_onnx_reweight_helper(z_non_closure_binned_helper):
        df, input_kinematics = jpsi_style_cols(
            df,
            z_non_closure_parametrized_helper or z_non_closure_binned_helper,
            reco_sel_GF,
            f"{reco_sel_GF}_response_weight",
        )
        nominal_cols_non_closure = nominal_cols
    elif args.muonScaleVariation == "smearingWeightsSplines":
        input_kinematics = [
            f"{reco_sel_GF}_recoPt",
            f"{reco_sel_GF}_recoEta",
            f"{reco_sel_GF}_recoCharge",
            f"{reco_sel_GF}_genPt",
            f"{reco_sel_GF}_genEta",
            f"{reco_sel_GF}_genCharge",
            f"{reco_sel_GF}_response_weight",
        ]
        nominal_cols_non_closure = nominal_cols
    else:
        input_kinematics = [
            f"{reco_sel_GF}_genQop",
            f"{reco_sel_GF}_genSmearedQop",
            f"{reco_sel_GF}_genSmearedEta",
            f"{reco_sel_GF}_genSmearedPt",
            f"{reco_sel_GF}_genSmearedCharge",
            f"{reco_sel_GF}_covMat",
        ]
        nominal_cols_non_closure = nominal_cols_gen_smeared
    if args.nonClosureScheme in ["A-M-separated", "A-only"]:
        df = df.DefinePerSample("AFlag", "0x01")
        df = df.Define(
            "Z_non_closure_parametrized_A",
            z_non_closure_parametrized_helper,
            [*input_kinematics, "nominal_weight", "AFlag"],
        )
        hist_Z_non_closure_parametrized_A = df.HistoBoost(
            (
                "Z_non_closure_parametrized_A_gaus"
                if args.muonScaleVariation == "smearingWeightsGaus"
                else "nominal_Z_non_closure_parametrized_A"
            ),
            nominal_axes,
            [*nominal_cols_non_closure, "Z_non_closure_parametrized_A"],
            tensor_axes=z_non_closure_parametrized_helper.tensor_axes,
            storage=storage_type,
        )
        results.append(hist_Z_non_closure_parametrized_A)
    if args.nonClosureScheme in ["A-M-separated", "binned-plus-M", "M-only"]:
        df = df.DefinePerSample("MFlag", "0x04")
        df = df.Define(
            "Z_non_closure_parametrized_M",
            z_non_closure_parametrized_helper,
            [*input_kinematics, "nominal_weight", "MFlag"],
        )
        hist_Z_non_closure_parametrized_M = df.HistoBoost(
            (
                "Z_non_closure_parametrized_M_gaus"
                if args.muonScaleVariation == "smearingWeightsGaus"
                else "nominal_Z_non_closure_parametrized_M"
            ),
            nominal_axes,
            [*nominal_cols_non_closure, "Z_non_closure_parametrized_M"],
            tensor_axes=z_non_closure_parametrized_helper.tensor_axes,
            storage=storage_type,
        )
        results.append(hist_Z_non_closure_parametrized_M)
    if args.nonClosureScheme == "A-M-combined":
        df = df.DefinePerSample("AMFlag", "0x01 | 0x04")
        df = df.Define(
            "Z_non_closure_parametrized",
            z_non_closure_parametrized_helper,
            [*input_kinematics, "nominal_weight", "AMFlag"],
        )
        hist_Z_non_closure_parametrized = df.HistoBoost(
            (
                "Z_non_closure_parametrized_gaus"
                if args.muonScaleVariation == "smearingWeightsGaus"
                else "nominal_Z_non_closure_parametrized"
            ),
            nominal_axes,
            [*nominal_cols_non_closure, "Z_non_closure_parametrized"],
            tensor_axes=z_non_closure_parametrized_helper.tensor_axes,
            storage=storage_type,
        )
        results.append(hist_Z_non_closure_parametrized)
    if args.nonClosureScheme in ["binned", "binned-plus-M"]:
        df = df.Define(
            "Z_non_closure_binned",
            z_non_closure_binned_helper,
            [*input_kinematics, "nominal_weight"],
        )
        hist_Z_non_closure_binned = df.HistoBoost(
            (
                "Z_non_closure_binned_gaus"
                if args.muonScaleVariation == "smearingWeightsGaus"
                else "nominal_Z_non_closure_binned"
            ),
            nominal_axes,
            [*nominal_cols_non_closure, "Z_non_closure_binned"],
            tensor_axes=z_non_closure_binned_helper.tensor_axes,
            storage=storage_type,
        )
        results.append(hist_Z_non_closure_binned)
    return df


def transport_smearing_weights_to_reco(
    resultdict, procs, nonClosureScheme="A-M-separated"
):
    time0 = time.time()

    hists_to_transport = ["muonScaleSyst_responseWeights_gaus"]
    if nonClosureScheme == "A-M-separated":
        hists_to_transport.append("Z_non_closure_parametrized_A_gaus")
        hists_to_transport.append("Z_non_closure_parametrized_M_gaus")
    if nonClosureScheme == "A-M-combined":
        hists_to_transport.append("Z_non_closure_parametrized_gaus")
    if nonClosureScheme == "binned":
        hists_to_transport.append("Z_non_closure_binned_gaus")
    if nonClosureScheme == "binned-plus-M":
        hists_to_transport.append("Z_non_closure_parametrized_M_gaus")
        hists_to_transport.append("Z_non_closure_binned_gaus")

    for proc in procs:

        if proc not in resultdict:
            logger.warning(
                f"Proc {proc} not found in output. Skipping smearing weights transportation"
            )
            continue
        proc_hists = resultdict[proc]["output"]

        nominal_reco = proc_hists["nominal"].get()
        if "nominal_gen_smeared" in proc_hists.keys():
            nominal_gensmear = proc_hists["nominal_gen_smeared"].get()
        else:
            logger.warning(f"Histogram nominal_gen_smeared not found in {proc}")
            logger.warning(
                "nuisances generated by smearing weights not transported to RECO kinematics!"
            )
            return

        logger.debug(f"Process {proc}")

        for histname in hists_to_transport:
            if histname in proc_hists.keys():
                hist_gensmear = proc_hists[histname].get()
                reco_histname = "nominal_" + histname[: -len("_gaus")]
                hist_reco = hist.Hist(
                    *hist_gensmear.axes, storage=hist_gensmear.storage_type()
                )

                # with MC-stat folds the ratio of the full sample, so that the
                # folds of the transported variation sum to the one without folds
                bin_ratio = hh.divideHists(
                    common.sum_mc_stat_folds(hist_gensmear),
                    common.sum_mc_stat_folds(nominal_gensmear),
                )
                bin_ratio = hh.broadcastSystHist(bin_ratio, hist_gensmear)
                hist_reco = hh.multiplyHists(nominal_reco, bin_ratio)
                proc_hists[reco_histname] = wums.ioutils.H5PickleProxy(hist_reco)
            else:
                logger.warning(f"Histogram {histname} not found in {proc}")
                logger.warning(
                    "nuisances generated by smearing weights not transported to RECO kinematics!"
                )
                return

    logger.info(f"Transport smearing weights: {time.time() - time0}")


def make_alt_reco_and_gen_hists(
    df, results, nominal_axes, nominal_columns, matched_reco_sel="goodMuons"
):

    nominal_cols_gen = nominal_columns[:]
    nominal_cols_gen_smeared = nominal_columns[:]

    for col in ("pt", "eta", "charge"):
        idx = [i for i, x in enumerate(nominal_columns) if f"_{col}0" in x]
        if len(idx) != 1:
            logger.warning(
                f"None or more than one columns to match '_{col}0'! Do nothing here!"
            )
            continue
        else:
            nominal_cols_gen[idx[0]] = f"{matched_reco_sel}_{col}0_gen"
            nominal_cols_gen_smeared[idx[0]] = f"{matched_reco_sel}_{col}0_gen_smeared"

    results.append(
        df.HistoBoost(
            "nominal_gen",
            nominal_axes,
            [*nominal_cols_gen, "nominal_weight"],
            storage=hist.storage.Double(),
        )
    )
    results.append(
        df.HistoBoost(
            "nominal_gen_smeared",
            nominal_axes,
            [*nominal_cols_gen_smeared, "nominal_weight"],
            storage=hist.storage.Double(),
        )
    )

    return [nominal_cols_gen, nominal_cols_gen_smeared]


def define_lbl_corrections_jpsi_calibration_ntuples(df, helper):
    df = df.DefinePerSample("Muplus_charge", "1")
    df = df.DefinePerSample("Muminus_charge", "-1")

    df = df.Define("globalidxvint", "ROOT::VecOps::RVec<int>(globalidxv)")

    df = df.Define(
        "Mupluscor_Mom4Charge",
        helper,
        [
            "Muplus_pt",
            "Muplus_eta",
            "Muplus_phi",
            "Muplus_charge",
            "globalidxvint",
            "Muplus_jacRef",
        ],
    )
    df = df.Define("Mupluscor_mom4", "Mupluscor_Mom4Charge.first")
    df = df.Define("Mupluscor_pt", "Mupluscor_Mom4Charge.first.Pt()")
    df = df.Define("Mupluscor_eta", "Mupluscor_Mom4Charge.first.Eta()")
    df = df.Define("Mupluscor_phi", "Mupluscor_Mom4Charge.first.Phi()")

    df = df.Define(
        "Muminuscor_Mom4Charge",
        helper,
        [
            "Muminus_pt",
            "Muminus_eta",
            "Muminus_phi",
            "Muminus_charge",
            "globalidxvint",
            "Muminus_jacRef",
        ],
    )
    df = df.Define("Muminuscor_mom4", "Muminuscor_Mom4Charge.first")
    df = df.Define("Muminuscor_pt", "Muminuscor_Mom4Charge.first.Pt()")
    df = df.Define("Muminuscor_eta", "Muminuscor_Mom4Charge.first.Eta()")
    df = df.Define("Muminuscor_phi", "Muminuscor_Mom4Charge.first.Phi()")

    df = df.Define(
        "Jpsicor_mom4",
        "ROOT::Math::PxPyPzEVector(Mupluscor_Mom4Charge.first) + ROOT::Math::PxPyPzEVector(Muminuscor_Mom4Charge.first)",
    )

    df = df.Define("Jpsicor_pt", "Jpsicor_mom4.Pt()")
    df = df.Define("Jpsicor_eta", "Jpsicor_mom4.Eta()")
    df = df.Define("Jpsicor_phi", "Jpsicor_mom4.Phi()")
    df = df.Define("Jpsicor_mass", "Jpsicor_mom4.M()")

    return df


def define_passthrough_corrections_jpsi_calibration_ntuples(df):
    df = df.DefinePerSample("Muplus_charge", "1")
    df = df.DefinePerSample("Muminus_charge", "-1")

    df = df.Alias("Mupluscor_pt", "Muplus_pt")
    df = df.Alias("Mupluscor_eta", "Muplus_eta")
    df = df.Alias("Mupluscor_phi", "Muplus_phi")

    df = df.Alias("Muminuscor_pt", "Muminus_pt")
    df = df.Alias("Muminuscor_eta", "Muminus_eta")
    df = df.Alias("Muminuscor_phi", "Muminus_phi")

    df = df.Alias("Jpsicor_pt", "Jpsi_pt")
    df = df.Alias("Jpsicor_eta", "Jpsi_eta")
    df = df.Alias("Jpsicor_phi", "Jpsi_phi")
    df = df.Alias("Jpsicor_mass", "Jpsi_mass")

    df = df.Define(
        "Mupluscor_mom4",
        "ROOT::Math::PtEtaPhiMVector(Mupluscor_pt, Mupluscor_eta, Mupluscor_phi, wrem::muon_mass)",
    )
    df = df.Define(
        "Muminuscor_mom4",
        "ROOT::Math::PtEtaPhiMVector(Muminuscor_pt, Muminuscor_eta, Muminuscor_phi, wrem::muon_mass)",
    )
    df = df.Define(
        "Jpsicor_mom4",
        "ROOT::Math::PtEtaPhiMVector(Jpsicor_pt, Jpsicor_eta, Jpsicor_phi, Jpsicor_mass)",
    )

    return df


PIXEL_MULTIPLICITY_WEIGHTS = ["response", "flag", "both"]


def make_pixel_multiplicity_helpers(
    filename=f"{common.data_dir}/calibration/pixelcorr.pkl.lz4",
    reverse_variations=False,
    weights="flag",
    response_filename=common.calib_filepaths["quantile_splines_file"],
    require_pixel_hits=False,
):
    """Helpers of the pixel multiplicity correction (nominal weight, systematic and
    statistical variations). Per trigger category, eta and charge, p0 is the fraction of
    muons without a valid pixel hit in data and simulation, and the weights are
    w0 = p0_data / p0_MC without a valid pixel hit and w1 = (1 - p0_data) / (1 - p0_MC)
    with one. The systematic variations apply the weights per eta bin and in all bins
    (their inverse with reverse_variations, to undo the nominal weight when it is
    applied); the statistical ones vary p0 by its uncertainty, relative to the nominal
    weight.

    weights: how a muon gets its weight.
      - "flag": w0 or w1 by its own pixel-hit flag. The few percent of muons without a
        valid pixel hit carry a weight far from one, and the binomial fluctuation of
        their number dominates the variation templates.
      - "response": the expectation of that weight given the generated kinematics and
        the response q = (q/p)_reco / (q/p)_gen of the muon, w = (1 - f0) w1 + f0 w0,
        with the probability f0 of no valid pixel hit from the quantile-spline response
        model (response_filename, see QuantileSplineResponse::prob_nopix). Muons without
        a generated match, with a charge flip or without a probability keep their flag
        weight. The reversed systematic variations are the inverse of the varied
        response-based weight, the statistical ones its ratio to the nominal one, so that
        they undo / replace the response-based nominal weight as the flag ones do theirs.
      - "both": "response", and the variations with the "flag" weights in addition, as
        the attribute `flag_helper` of the variation helpers (booked as
        nominal_pixelMultiplicity{Syst,Stat}Flag by add_pixel_multiplicity_uncertainty).
    With require_pixel_hits all selected muons have pixel hits: the flag weights are used
    in place of the response-based ones.

    The helpers carry `response` (bool) and the response-based ones `prob_helper`, the
    helper of the probabilities f0 they take as input (define_pixel_multiplicity_cols,
    define_pixel_multiplicity_cols_dimuon).
    """
    if weights not in PIXEL_MULTIPLICITY_WEIGHTS:
        raise ValueError(f"Unknown pixel multiplicity weights '{weights}'")
    response = weights in ["response", "both"]
    if response and require_pixel_hits:
        logger.info(
            "All selected muons have pixel hits: pixel multiplicity weights by the pixel-hit flag"
        )
        response = False

    with lz4.frame.open(filename, "rb") as fin:
        res = pickle.load(fin)

    hNValidPixelHitsTrig_data = res["hNValidPixelHitsTrig_data"]
    hNValidPixelHitsNonTrig_data = res["hNValidPixelHitsNonTrig_data"]
    hNValidPixelHitsTrig_mc = res["hNValidPixelHitsTrig_mc"]
    hNValidPixelHitsNonTrig_mc = res["hNValidPixelHitsNonTrig_mc"]

    axis_data_mc = hist.axis.StrCategory(["data", "mc"], name="data_mc")

    # make this an integer axis for more performant lookup
    # the indexing must match the enum class TriggerCat defined in utils.h
    # axis_nontrig_trig = hist.axis.StrCategory(["nontrig", "nontrig"], name="nontrig_trig")
    axis_nontrig_trig = hist.axis.Integer(
        0, 2, name="nontrig_trig", underflow=False, overflow=False
    )

    hdists = hist.Hist(
        axis_data_mc,
        axis_nontrig_trig,
        *hNValidPixelHitsTrig_data.axes,
        storage=hNValidPixelHitsTrig_data.storage_type(),
    )

    hdists[
        {"data_mc": "data", "nontrig_trig": ROOT.wrem.TriggerCat.nonTriggering * 1j}
    ] = hNValidPixelHitsNonTrig_data.view(flow=True)
    hdists[
        {"data_mc": "data", "nontrig_trig": ROOT.wrem.TriggerCat.triggering * 1j}
    ] = hNValidPixelHitsTrig_data.view(flow=True)
    hdists[
        {"data_mc": "mc", "nontrig_trig": ROOT.wrem.TriggerCat.nonTriggering * 1j}
    ] = hNValidPixelHitsNonTrig_mc.view(flow=True)
    hdists[{"data_mc": "mc", "nontrig_trig": ROOT.wrem.TriggerCat.triggering * 1j}] = (
        hNValidPixelHitsTrig_mc.view(flow=True)
    )

    # integrate out pt since we can't reliably derive corrections differential in it
    hdists = hdists[{"pt": hist.sum}]

    # compute reweighting in terms of nvalidpixel==0 or nvalidpixel>0 rather than full distribution
    s = hist.tag.Slicer()

    h0 = hdists[{"nvalidpixel": 0j}]
    h1 = hdists[{"nvalidpixel": s[1j :: hist.sum]}]
    h0val = h0.values(flow=True)
    h0var = h0.variances(flow=True)
    h1val = h1.values(flow=True)
    h1var = h1.variances(flow=True)
    num = h0val
    den = h0val + h1val

    p0 = np.divide(num, den, out=np.zeros_like(num), where=den != 0)
    p0var = np.divide(1.0, den**4, out=np.zeros_like(den), where=den != 0) * (
        h1val**2 * h0var + h0val**2 * h1var
    )

    hp0 = hist.Hist(*h0.axes, storage=hist.storage.Weight())
    hp0.values(flow=True)[...] = p0
    hp0.variances(flow=True)[...] = p0var

    axis_nvalidpixel = hist.axis.Variable([-0.5, 0.5, np.inf], name="nvalidpixel")

    hnom_axes = hp0[{"data_mc": "data"}].axes
    hnom_axes = [*hnom_axes, axis_nvalidpixel]

    hnom = hist.Hist(*hnom_axes, name="hnom")

    # default weight is 1
    hnom.values(flow=True)[...] = 1.0

    p0d = hp0[{"data_mc": "data"}].values()
    p0m = hp0[{"data_mc": "mc"}].values()

    hnom[{"nvalidpixel": 0j}] = np.where(p0m == 0.0, 1.0, p0d / p0m)
    hnom[{"nvalidpixel": 1j}] = np.where(
        (1.0 - p0m) == 0.0, 1.0, (1.0 - p0d) / (1.0 - p0m)
    )

    # build variations for statistical uncertainties
    axis_eta = hnom.axes["eta"]
    axis_charge = hnom.axes["charge"]

    nvarstat = hp0.values().size
    axis_varstat = hist.axis.Integer(
        0, nvarstat, name="var", underflow=False, overflow=False
    )

    hp0var = hist.Hist(*hp0.axes, axis_varstat)
    hp0var.values(flow=True)[...] = hp0.values(flow=True)[..., None]

    ivar = 0
    for idatamc in range(axis_data_mc.size):
        for itrig in range(axis_nontrig_trig.size):
            for ieta in range(axis_eta.size):
                for icharge in range(axis_charge.size):
                    val = hp0[
                        {
                            "data_mc": idatamc,
                            "nontrig_trig": itrig,
                            "eta": ieta,
                            "charge": icharge,
                        }
                    ].value
                    var = hp0[
                        {
                            "data_mc": idatamc,
                            "nontrig_trig": itrig,
                            "eta": ieta,
                            "charge": icharge,
                        }
                    ].variance
                    hp0var[
                        {
                            "data_mc": idatamc,
                            "nontrig_trig": itrig,
                            "eta": ieta,
                            "charge": icharge,
                            "var": ivar,
                        }
                    ] = np.clip(val + np.sqrt(np.abs(var)), 0.0, 1.0)
                    ivar += 1

    if ivar != nvarstat:
        raise ValueError("Incorrect number of variations")

    hvarstat = hist.Hist(*hnom.axes, axis_varstat, name="hvarstat")
    hvarstat.values(flow=True)[...] = 1.0

    p0dvar = hp0var[{"data_mc": "data"}].values()
    p0mvar = hp0var[{"data_mc": "mc"}].values()

    hvarstat[{"nvalidpixel": 0j}] = np.where(p0mvar == 0.0, 1.0, p0dvar / p0mvar)
    hvarstat[{"nvalidpixel": 1j}] = np.where(
        (1 - p0mvar) == 0.0, 1.0, (1.0 - p0dvar) / (1.0 - p0mvar)
    )

    # absolute weights of the statistical variations, for the response-based helper
    hvarstat_abs = hvarstat.copy()

    hvarstat.values(flow=True)[...] *= 1.0 / hnom.values(flow=True)[..., None]

    neta = axis_eta.size

    # one variation per eta bin plus one fully correlated variation
    nvar = neta + 1

    axis_var = hist.axis.Integer(0, nvar, name="var", underflow=False, overflow=False)
    hvar = hist.Hist(*hnom.axes, axis_var, name="hvar")

    # default weight is 1
    hvar.values(flow=True)[...] = 1.0

    ivar = 0
    for ieta in range(neta):
        hvar[{"eta": ieta, "var": ivar}] = hnom[{"eta": ieta}].view(flow=True)
        ivar += 1

    # fully correlated variation
    hvar[{"var": ivar}] = hnom.view(flow=True)
    ivar += 1

    if ivar != nvar:
        raise ValueError("Incorrect number of variations")

    # weights of the systematic variations, for the response-based helper
    hvar_abs = hvar.copy()

    if reverse_variations:
        hvar.values(flow=True)[...] = 1.0 / hvar.values(flow=True)

    def flag_helpers():
        hnom_cpp = narf.hist_to_pyroot_boost(hnom)
        hvar_cpp = narf.hist_to_pyroot_boost(hvar, tensor_rank=1)
        hvarstat_cpp = narf.hist_to_pyroot_boost(hvarstat, tensor_rank=1)
        helper = ROOT.wrem.PixelMultiplicityHelper[type(hnom_cpp)](
            ROOT.std.move(hnom_cpp)
        )
        helper_var = ROOT.wrem.PixelMultiplicityUncertaintyHelper[nvar, type(hvar_cpp)](
            ROOT.std.move(hvar_cpp)
        )
        helper_varstat = ROOT.wrem.PixelMultiplicityUncertaintyHelper[
            nvarstat, type(hvarstat_cpp)
        ](ROOT.std.move(hvarstat_cpp))
        return helper, helper_var, helper_varstat

    def response_helpers():
        hnom_cpp = narf.hist_to_pyroot_boost(hnom)
        helper = ROOT.wrem.PixelMultiplicityResponseHelper[type(hnom_cpp)](
            ROOT.std.move(hnom_cpp)
        )

        def uncertainty_helper(n, hflag, hvalues, relative):
            hflag_cpp = narf.hist_to_pyroot_boost(hflag, tensor_rank=1)
            hvalues_cpp = narf.hist_to_pyroot_boost(hvalues, tensor_rank=1)
            hnom_cpp = narf.hist_to_pyroot_boost(hnom)
            return ROOT.wrem.PixelMultiplicityResponseUncertaintyHelper[
                n, type(hflag_cpp), type(hvalues_cpp), type(hnom_cpp)
            ](
                ROOT.std.move(hflag_cpp),
                ROOT.std.move(hvalues_cpp),
                ROOT.std.move(hnom_cpp),
                relative,
                reverse_variations and not relative,
            )

        helper_var = uncertainty_helper(nvar, hvar, hvar_abs, False)
        helper_varstat = uncertainty_helper(nvarstat, hvarstat, hvarstat_abs, True)
        prob_helper = ROOT.wrem.QuantileSplineNoPixelProbabilityHelper(
            make_quantile_spline_response(response_filename, False)
        )
        logger.info(
            f"Response-based pixel multiplicity weights, probabilities from {response_filename}"
        )
        for h in (helper, helper_var, helper_varstat):
            h.prob_helper = prob_helper
        return helper, helper_var, helper_varstat

    helpers = response_helpers() if response else flag_helpers()
    helper, helper_var, helper_varstat = helpers
    for h in helpers:
        h.response = response
        if not response:
            h.prob_helper = None
    helper_var.tensor_axes = [axis_var]
    helper_varstat.tensor_axes = [axis_varstat]

    # the variations with the flag weights in addition, to book both
    helper_var.flag_helper = None
    helper_varstat.flag_helper = None
    if weights == "both":
        _, helper_var.flag_helper, helper_varstat.flag_helper = flag_helpers()
        helper_var.flag_helper.tensor_axes = [axis_var]
        helper_varstat.flag_helper.tensor_axes = [axis_varstat]
        helper_var.flag_helper.response = False
        helper_varstat.flag_helper.response = False

    return helper, helper_var, helper_varstat


class PixelMultiplicityColumns:
    """Input columns of the pixel multiplicity helpers: `flag` for the flag-based ones,
    and with the probabilities f0 of no valid pixel hit (`prob`, None if not defined)
    for the response-based ones."""

    def __init__(self, flag, prob=None):
        self.flag = flag
        self.prob = prob

    def of(self, helper):
        """Columns that a helper of make_pixel_multiplicity_helpers takes"""
        if not helper.response:
            return self.flag
        if self.prob is None:
            raise ValueError(
                "The response-based pixel multiplicity helpers need the probabilities of no valid pixel hit of the muons"
            )
        return [*self.flag, self.prob]


def _gen_truth_muon_idx(reco_sel, require_prompt):
    """Expression of the indices of the generator muons matched to the reco muons of the
    mask reco_sel, as in filterRecoMuonsByGenTruth (-1 where none)"""
    return (
        f"wrem::genTruthMuonIdx({reco_sel}, Muon_genPartIdx, GenPart_pdgId, "
        f"GenPart_statusFlags, GenPart_status, {'true' if require_prompt else 'false'})"
    )


def _define_pixel_multiplicity_prob(df, prefix, prob_helper):
    """Probabilities of no valid pixel hit of the muons with the reco kinematics
    {prefix}_{pt,eta,charge} and the indices of their generator match
    {prefix}_pixelGenIdx; -1 where there is none"""
    df = df.Define(
        f"{prefix}_pixelGenPt",
        f"wrem::matchedGenMuonVar({prefix}_pixelGenIdx, GenPart_pt)",
    )
    df = df.Define(
        f"{prefix}_pixelGenEta",
        f"wrem::matchedGenMuonVar({prefix}_pixelGenIdx, GenPart_eta)",
    )
    df = df.Define(
        f"{prefix}_pixelGenCharge",
        f"wrem::matchedGenMuonCharge({prefix}_pixelGenIdx, GenPart_pdgId)",
    )
    df = df.Define(
        f"{prefix}_probNoValidPixelHit",
        prob_helper,
        [
            f"{prefix}_pt",
            f"{prefix}_eta",
            f"{prefix}_charge",
            f"{prefix}_pixelGenPt",
            f"{prefix}_pixelGenEta",
            f"{prefix}_pixelGenCharge",
        ],
    )
    return df, f"{prefix}_probNoValidPixelHit"


def define_pixel_multiplicity_cols(
    df, reco_sel="goodMuons", cvh_name="cvhideal", prob_helper=None, require_prompt=True
):
    """Inputs of the pixel multiplicity helpers (PixelMultiplicityColumns) for the muons
    of the mask reco_sel, all taken as triggering muons (W histmaker), from
    {reco_sel}_{eta,pt,charge} and Muon_<cvh_name>NValidPixelHits. With prob_helper (that
    of the response-based helpers), also their probabilities of no valid pixel hit, from
    their generator match as in filterRecoMuonsByGenTruth (prompt if require_prompt)."""
    df = df.Define(
        f"{reco_sel}_{cvh_name}NValidPixelHits",
        f"Muon_{cvh_name}NValidPixelHits[{reco_sel}]",
    )
    df = df.Define(
        f"{reco_sel}_triggerCat",
        f"ROOT::VecOps::RVec<wrem::TriggerCat>({reco_sel}_eta.size(), wrem::TriggerCat::triggering)",
    )
    cols = PixelMultiplicityColumns(
        flag=[
            f"{reco_sel}_triggerCat",
            f"{reco_sel}_eta",
            f"{reco_sel}_pt",
            f"{reco_sel}_charge",
            f"{reco_sel}_{cvh_name}NValidPixelHits",
        ]
    )
    if prob_helper is not None:
        df = df.Define(
            f"{reco_sel}_pixelGenIdx", _gen_truth_muon_idx(reco_sel, require_prompt)
        )
        df, cols.prob = _define_pixel_multiplicity_prob(df, reco_sel, prob_helper)
    return df, cols


def define_pixel_multiplicity_cols_dimuon(
    df, cvh_name="cvhideal", prob_helper=None, require_prompt=True
):
    """Inputs of the pixel multiplicity helpers (PixelMultiplicityColumns) for the
    non-triggering and the triggering muon of the Z histmakers, from
    {nonTrig,trig}Muons_{eta,pt,charge}0 and {nonTrig,trig}Muons_<cvh_name>NValidPixelHits0.
    With prob_helper (that of the response-based helpers), also their probabilities of no
    valid pixel hit, from their generator match as in filterRecoMuonsByGenTruth (prompt
    if require_prompt)."""
    df = df.DefinePerSample(
        "MuonNonTrigTrig_triggerCat",
        "ROOT::VecOps::RVec<wrem::TriggerCat>{wrem::TriggerCat::nonTriggering, wrem::TriggerCat::triggering}",
    )
    flag_cols = ["MuonNonTrigTrig_triggerCat"]
    for var, cpp_type in [
        ("eta", "float"),
        ("pt", "float"),
        ("charge", "int"),
        (f"{cvh_name}NValidPixelHits", "int"),
    ]:
        df = df.Define(
            f"MuonNonTrigTrig_{var}",
            f"ROOT::VecOps::RVec<{cpp_type}>{{nonTrigMuons_{var}0, trigMuons_{var}0}}",
        )
        flag_cols.append(f"MuonNonTrigTrig_{var}")
    cols = PixelMultiplicityColumns(flag=flag_cols)
    if prob_helper is not None:
        df = df.Define(
            "MuonNonTrigTrig_pixelGenIdx",
            "ROOT::VecOps::RVec<int>{"
            f"{_gen_truth_muon_idx('nonTrigMuons', require_prompt)}[0], "
            f"{_gen_truth_muon_idx('trigMuons', require_prompt)}[0]}}",
        )
        df, cols.prob = _define_pixel_multiplicity_prob(
            df, "MuonNonTrigTrig", prob_helper
        )
    return df, cols


def add_pixel_multiplicity_uncertainty(
    df,
    axes,
    results,
    nominal_cols,
    pixel_multiplicity_cols,
    helper_syst,
    helper_stat=None,
    storage_type=hist.storage.Double(),
):
    """Variations of the pixel multiplicity correction, with the helpers of
    make_pixel_multiplicity_helpers and the columns (PixelMultiplicityColumns) of
    define_pixel_multiplicity_cols[_dimuon]: systematic, and statistical if helper_stat is
    given. Helpers that carry a `flag_helper` (weights "both") book the variations with the
    flag weights in addition, as nominal_pixelMultiplicity{Syst,Stat}Flag.
    """
    for name, helper in [("Syst", helper_syst), ("Stat", helper_stat)]:
        if helper is None:
            continue
        for suffix, h in [("", helper), ("Flag", getattr(helper, "flag_helper", None))]:
            if h is None:
                continue
            df = df.Define(
                f"nominal_pixelMultiplicity{name}{suffix}_tensor",
                h,
                [*pixel_multiplicity_cols.of(h), "nominal_weight"],
            )
            results.append(
                df.HistoBoost(
                    f"nominal_pixelMultiplicity{name}{suffix}",
                    axes,
                    [*nominal_cols, f"nominal_pixelMultiplicity{name}{suffix}_tensor"],
                    tensor_axes=h.tensor_axes,
                    storage=storage_type,
                )
            )
    return df
