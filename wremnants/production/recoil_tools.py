import logging
import os

import hist
import numpy as np
import ROOT

from wremnants.production import generator_level_definitions
from wremnants.utilities import binning, common, samples
from wremnants.utilities.io_tools import input_tools

# prefer newer package if available
# (This avoids the requirement to rebuild the tensorflow python library to fix the symbol collisions)
try:
    from ai_edge_litert.interpreter import Interpreter
except:
    import tensorflow as tf

    Interpreter = tf.lite.Interpreter

# prefer newer package if available
# (This avoids the requirement to rebuild the tensorflow python library to fix the symbol collisions)
try:
    from ai_edge_litert.interpreter import Interpreter
except:
    import tensorflow as tf

    Interpreter = tf.lite.Interpreter

ROOT.gInterpreter.Declare('#include "recoil_tools.hpp"')
ROOT.gInterpreter.Declare('#include "recoil_helper.hpp"')
logger = logging.getLogger("wremnants").getChild(__name__.split(".")[-1])

# A charged particle inside the tracker acceptance leaves a track and is therefore part
# of the PF MET, whether or not it is reconstructed as a muon: failing the global muon
# reconstruction, the CVH refit or the veto selection does not remove it from the MET,
# and neither does 2.4 < |eta| < 2.5, where there is a track but no muon.
TRACK_MAX_ABSETA = 2.5
TRACK_MIN_PT = 1.0


def RecoilCalibrationHelper(fIn, args):
    if not os.path.exists(fIn):
        logger.warning(f"Cannot find recoil tflite model {fIn}")
        logger.warning(f"Recoil corrections disabled")
        return None, None
    with open(fIn, "rb") as f:
        model = f.read()
        interpreter = Interpreter(model_content=model)
        meta = interpreter.get_signature_runner("meta")()["output_00000_00000"]
        nstat = int(meta[0])

    helper = ROOT.wrem.RecoilCalibrationHelper[nstat](
        fIn, "base_transform", args.recoilUnc
    )
    return helper, nstat


def RecoilCalibrationSystematicHelpers(fIn):
    """
    The systematic variations of the calibration in the model, {name: (helper, inputs)}. The model functions
    syst_<name> take the boson pt and the recoil component before (u) and after (u') the calibration. In older
    models they take (pt, u) and are ratios of the data pdfs, which have to be evaluated at u'.
    """
    if not os.path.exists(fIn):
        return {}
    with open(fIn, "rb") as f:
        interpreter = Interpreter(model_content=f.read())

    helpers = {}
    for name, signature in sorted(interpreter.get_signature_list().items()):
        if not name.startswith("syst_"):
            continue
        comp = "para" if "_para" in name else "perp"
        if len(signature["inputs"]) == 3:
            helper = ROOT.wrem.RecoilCalibrationSystematicHelper(fIn, name)
            inputs = ["pt", f"ut_{comp}", f"ut_{comp}_corr"]
        else:
            helper = ROOT.wrem.RecoilCalibrationUncertaintyHelper(fIn, name)
            inputs = ["pt", f"ut_{comp}_corr"]
        helpers[name.removeprefix("syst_")] = (helper, inputs)
    logger.info(f"Recoil calibration systematics: {list(helpers.keys())}")
    return helpers


def VPTReweightHelper(fIn):
    if not os.path.exists(fIn):
        return None
    js = input_tools.read_json(fIn)
    helper = ROOT.wrem.VPTReweightHelper(
        js["vpt_bins"], js["weights"], min(js["vpt_bins"]), max(js["vpt_bins"])
    )
    return helper


def METXYCorrectionHelper(fIn):
    if not os.path.exists(fIn):
        logger.warning(f"Cannot find MET XY corrector file {fIn}")
        logger.warning(f"MET XY corrections disabled")
        return None, None
    js = input_tools.read_json(fIn)
    helper_data = ROOT.wrem.METXYCorrectionHelper(
        js["x"]["data"]["nom"],
        js["y"]["data"]["nom"],
        js["y"]["data"]["xMin"] if "xMin" in js["y"]["data"] else 0,
        js["y"]["data"]["xMax"] if "xMax" in js["y"]["data"] else 1000,
    )
    helper_mc = ROOT.wrem.METXYCorrectionHelper(
        js["x"]["mc"]["nom"],
        js["y"]["mc"]["nom"],
        js["y"]["mc"]["xMin"] if "xMin" in js["y"]["mc"] else 0,
        js["y"]["mc"]["xMax"] if "xMax" in js["y"]["mc"] else 1000,
    )
    return helper_data, helper_mc


class Recoil:

    def __init__(self, pu_type, args, flavor="mu", qt_max=None):

        self.met = args.met
        self.flavor = flavor
        self.args = args
        self.storeHists = args.recoilHists
        # evaluate the calibration at min(ptV, qt_max), W only, see apply_recoil_W
        self.qt_max = qt_max
        self.pu_type = pu_type
        self.isW = False
        self.recoil_unc_stat_weights_with_nom = ""
        self.recoil_var_ax_stat = None
        self.recoil_var_ax_syst = None

        self.met_xy_helper_data, self.met_xy_helper_mc = METXYCorrectionHelper(
            f"{common.data_dir}/recoil/{pu_type}_{self.met}/met_xy_{self.flavor}.json"
        )
        if self.flavor == "mumu" or self.flavor == "mu":
            self.vpt_reweight_helper_mc_data = VPTReweightHelper(
                f"{common.data_dir}/recoil/{pu_type}_{self.met}/vptrw_mc_data_mumu.json"
            )
            recoil_tflite = (
                f"{common.data_dir}/recoil/{pu_type}_{self.met}/model_mc_data.tflite"
            )
        else:
            self.vpt_reweight_helper_mc_data = VPTReweightHelper(
                f"{common.data_dir}/recoil/{pu_type}_{self.met}/vptrw_mc_data_ee.json"
            )
            recoil_tflite = (
                f"{common.data_dir}/recoil/{pu_type}_{self.met}/model_mc_data_ee.tflite"
            )
        if getattr(args, "recoilModel", None):
            recoil_tflite = args.recoilModel
        logger.info(f"Recoil calibration model: {recoil_tflite}")

        self.recoilHelper, self.nstat = RecoilCalibrationHelper(recoil_tflite, args)
        self.recoil_systs = RecoilCalibrationSystematicHelpers(recoil_tflite)
        # columns of the boson pt and the recoil components before and after the
        # calibration, set where it is applied
        self.recoil_calib_cols = {}

        # self.recoil_pdf_data_para = RecoilCalibrationUncertaintyHelper(recoil_tflite, "pdf_data_para", args)
        # self.recoil_pdf_data_perp = RecoilCalibrationUncertaintyHelper(recoil_tflite, "pdf_data_perp", args)
        # self.recoil_pdf_mc_para = RecoilCalibrationUncertaintyHelper(recoil_tflite, "pdf_mc_para", args)
        # self.recoil_pdf_mc_perp = RecoilCalibrationUncertaintyHelper(recoil_tflite, "pdf_mc_perp", args)

        self.axis_MET_pt = hist.axis.Regular(
            200, 0, 200, name="recoil_MET_pt", underflow=False
        )
        self.axis_MET_phi = hist.axis.Regular(50, -4, 4, name="recoil_MET_phi")
        self.axis_MET_dphi = hist.axis.Regular(41, -4.1, 4.1, name="recoil_MET_phi")
        self.axis_lep_pt = hist.axis.Regular(
            100, 0.0, 100.0, name="pt", underflow=False
        )

        self.axis_run_no = hist.axis.Variable(
            list(range(277770, 284045, 1)) + [284045], name="run_no"
        )

        self.axis_recoil_magn = hist.axis.Regular(
            300, 0, 300, name="recoil_magn", underflow=False
        )
        self.axis_recoil_para_qt = hist.axis.Regular(
            400, -200, 200, name="recoil_para_qt"
        )
        self.axis_recoil_para = hist.axis.Regular(400, -300, 100, name="recoil_para")
        self.axis_recoil_perp = hist.axis.Regular(400, -200, 200, name="recoil_perp")
        self.axis_MET_xy = hist.axis.Regular(200, -100, 100, name="MET_xy")

        self.axis_mt = hist.axis.Regular(200, 0.0, 200.0, name="mt", underflow=False)
        self.axis_njets = hist.axis.Regular(30, 0.5, 30.5, name="recoil_njets")
        self.axis_npv = hist.axis.Regular(100, 0.5, 100.5, name="recoil_npv")
        self.axis_sumEt = hist.axis.Regular(500, 0, 5000, name="recoil_sumEt")
        self.axis_sumEt_sqrt = hist.axis.Regular(100, 0, 100, name="recoil_sumEt_sqrt")
        self.axis_rapidity = hist.axis.Regular(24, -2.4, 2.4, name="recoil_rapidity")

        self.axis_qt = hist.axis.Regular(200, 0, 200, name="qt", underflow=False)
        self.axis_qt_gen = hist.axis.Regular(
            200, 0, 200, name="qt_gen", underflow=False
        )
        self.axis_dphi = hist.axis.Regular(
            30, 0.0, np.pi, name="dphi", underflow=False, overflow=False
        )
        self.axis_res_ratio = hist.axis.Regular(
            20000, 0, 2, name="res", underflow=False, overflow=False
        )
        self.axis_res_diff = hist.axis.Regular(
            200000, -1, 1, name="res", underflow=False, overflow=False
        )

        self.axis_charge = binning.axis_charge
        self.axis_passIso = binning.axis_passIso
        self.axis_passMT = binning.axis_passMT

        self.axis_lep_pt_test = hist.axis.Regular(
            100, 0.0, 100.0, name="pt_test", underflow=False
        )

        self.axis_recoil_2d_para = hist.axis.Regular(
            40, -10, 10, name="axis_recoil_2d_para", underflow=False, overflow=False
        )
        self.axis_recoil_2d_perp = hist.axis.Regular(
            40, -10, 10, name="axis_recoil_2d_perp", underflow=False, overflow=False
        )

    def add_histo(
        self,
        name,
        cols,
        axes,
        nominal_weight="nominal_weight",
        with_fakes=False,
        col_mt="mt_corr_rec",
    ):
        if self.isW and with_fakes and self.axes_fakerate:
            if "mt" in [
                ax.name for ax in axes
            ]:  # remove "mt" from axes_fakerate in case mT is in cols/axes
                idx = [ax.name for ax in self.axes_fakerate].index("mt")
                cols_fakerate = self.cols_fakerate[:idx] + self.cols_fakerate[idx + 1 :]
                axes_fakerate = self.axes_fakerate[:idx] + self.axes_fakerate[idx + 1 :]
            else:
                cols_fakerate = [
                    col_mt if x == "transverseMass" else x for x in self.cols_fakerate
                ]  # replace transverseMass with correct one
                axes_fakerate = self.axes_fakerate
            self.results.append(
                self.df.HistoBoost(
                    name, axes + axes_fakerate, cols + cols_fakerate + [nominal_weight]
                )
            )
        else:
            self.results.append(self.df.HistoBoost(name, axes, cols + [nominal_weight]))

    def recoil_Z(
        self,
        df,
        results,
        dataset,
        datasets_to_apply,
        leps_uncorr,
        leps_corr,
        met_columns=None,
    ):

        self.isW = False
        self.df = df
        self.results = results
        self.dataset = dataset
        self.datasets_to_apply = datasets_to_apply

        self.df = self.df.Define(
            "lep_uncorr_pt", f"wrem::Vec_d{{ {leps_uncorr[0]}, {leps_uncorr[4]} }}"
        )
        self.df = self.df.Define(
            "lep_uncorr_eta", f"wrem::Vec_d{{ {leps_uncorr[1]}, {leps_uncorr[5]} }}"
        )
        self.df = self.df.Define(
            "lep_uncorr_phi", f"wrem::Vec_d{{ {leps_uncorr[2]}, {leps_uncorr[6]} }}"
        )
        self.df = self.df.Define(
            "lep_uncorr_charge", f"wrem::Vec_i{{ {leps_uncorr[3]}, {leps_uncorr[7]} }}"
        )

        # for consistency, do not propagate the muon calibration to the MET
        self.df = self.df.Alias("lep_corr_pt", "lep_uncorr_pt")
        self.df = self.df.Alias("lep_corr_eta", "lep_uncorr_eta")
        self.df = self.df.Alias("lep_corr_phi", "lep_uncorr_phi")
        self.df = self.df.Alias("lep_corr_charge", "lep_uncorr_charge")
        # both leptons are measured and subtracted from the MET to build the recoil
        self.df = self.df.Alias("met_lep_pt", "lep_corr_pt")
        self.df = self.df.Alias("met_lep_phi", "lep_corr_phi")
        # self.df = self.df.Define("lep_corr_pt", f"wrem::Vec_d{{ {leps_corr[0]}, {leps_corr[4]} }}")
        # self.df = self.df.Define("lep_corr_eta", f"wrem::Vec_d{{ {leps_corr[1]}, {leps_corr[5]} }}")
        # self.df = self.df.Define("lep_corr_phi", f"wrem::Vec_d{{ {leps_corr[2]}, {leps_corr[6]} }}")
        # self.df = self.df.Define("lep_corr_charge", f"wrem::Vec_i{{ {leps_corr[3]}, {leps_corr[7]} }}")

        # for mT
        self.df = self.df.Define("lep_trg_pt", leps_corr[0])
        self.df = self.df.Define("lep_trg_eta", leps_corr[1])
        self.df = self.df.Define("lep_trg_phi", leps_corr[2])
        self.df = self.df.Define("lep_trg_charge", leps_corr[3])
        self.df = self.df.Define("lep_nontrg_pt", leps_corr[4])
        self.df = self.df.Define("lep_nontrg_eta", leps_corr[5])
        self.df = self.df.Define("lep_nontrg_phi", leps_corr[6])
        self.df = self.df.Define("lep_nontrg_charge", leps_corr[7])

        self.setup_gen_reco_vars_Z()
        self.setup_MET(met_columns)
        self.setup_recoil_Z()
        self.setup_recoil_gen()
        self.apply_recoil_Z()
        if self.args.recoilUnc:
            self.setup_recoil_Z_unc()
        if self.storeHists:
            self.auxHists()

        return self.df

    def recoil_Z_muons(
        self,
        df,
        results,
        dataset,
        muons="goodMuons",
        first="trigMuons",
        second="nonTrigMuons",
    ):
        """
        Recoil of Z->mumu events from the two selected muons, calibrated for the datasets of
        samples.zprocs_recoil. The MET is corrected with the uncorrected kinematics of the muon
        collection, the corrected kinematics of the collections first and second (in the W-like
        the triggering and the non-triggering muon) define the W-like variables. Defines the
        calibrated MET as MET_corr_rec_pt/phi.
        """
        leps_uncorr = [
            f"Muon_{var}[{muons}][{i}]"
            for i in (0, 1)
            for var in ("pt", "eta", "phi", "charge")
        ]
        leps_corr = [
            f"{coll}_{var}0"
            for coll in (first, second)
            for var in ("pt", "eta", "phi", "charge")
        ]
        return self.recoil_Z(
            df, results, dataset, samples.zprocs_recoil, leps_uncorr, leps_corr
        )

    def recoil_W(
        self,
        df,
        results,
        dataset,
        datasets_to_apply,
        leps_uncorr,
        leps_corr,
        cols_fakerate=[],
        axes_fakerate=[],
        mtw_min=40,
        met_columns=None,
    ):

        self.isW = True
        self.df = df
        self.results = results
        self.dataset = dataset
        self.datasets_to_apply = datasets_to_apply
        self.mtw_min = mtw_min

        self.df = self.df.Define("lep_uncorr_pt", leps_uncorr[0])
        self.df = self.df.Define("lep_uncorr_eta", leps_uncorr[1])
        self.df = self.df.Define("lep_uncorr_phi", leps_uncorr[2])
        self.df = self.df.Define("lep_uncorr_charge", leps_uncorr[3])

        # for consistency, do not propagate the muon calibration to the MET
        self.df = self.df.Alias("lep_corr_pt", "lep_uncorr_pt")
        self.df = self.df.Alias("lep_corr_eta", "lep_uncorr_eta")
        self.df = self.df.Alias("lep_corr_phi", "lep_uncorr_phi")
        self.df = self.df.Alias("lep_corr_charge", "lep_uncorr_charge")
        # self.df = self.df.Define("lep_corr_pt", leps_corr[0])
        # self.df = self.df.Define("lep_corr_eta", leps_corr[1])
        # self.df = self.df.Define("lep_corr_phi", leps_corr[2])
        # self.df = self.df.Define("lep_corr_charge", leps_corr[3])
        # self.df = self.df.Define("lep_corr_pt", "lep_corr_pt_ + 0.5")

        # for mT
        self.df = self.df.Define("lep_trg_pt", leps_corr[0])
        self.df = self.df.Define("lep_trg_eta", leps_corr[1])
        self.df = self.df.Define("lep_trg_phi", leps_corr[2])
        self.df = self.df.Define("lep_trg_charge", leps_corr[3])

        self.cols_fakerate = cols_fakerate
        self.axes_fakerate = axes_fakerate

        self.setup_gen_reco_vars_W()
        self.setup_MET(met_columns)
        self.setup_recoil_gen()
        self.apply_recoil_W()
        if self.args.recoilUnc:
            self.setup_recoil_W_unc()
        return self.df

    def setup_MET(self, met_columns=None):

        # for the Z, leptons_pt, leptons_phi, leptons_uncorr_pt should be Vec_f with size 2
        # for the W, it should contain only a double

        if met_columns is not None:
            met_pt, met_phi = met_columns
        elif self.met == "PFMET":
            met_pt, met_phi = "MET_pt", "MET_phi"
        elif self.met == "RawPFMET":
            met_pt, met_phi = "RawMET_pt", "RawMET_phi"
        elif self.met == "DeepMETReso":
            met_pt, met_phi = "DeepMETResolutionTune_pt", "DeepMETResolutionTune_phi"
        elif self.met == "DeepMETPVRobust" and self.pu_type == "highPU":
            met_pt, met_phi = "DeepMETPVRobust_pt", "DeepMETPVRobust_phi"
        elif self.met == "DeepMETPVRobustNoPUPPI" and self.pu_type == "highPU":
            met_pt, met_phi = "DeepMETPVRobustNoPUPPI_pt", "DeepMETPVRobustNoPUPPI_phi"
        elif self.met == "DeepMETResp":
            met_pt, met_phi = "DeepMETResponseTune_pt", "DeepMETResponseTune_phi"
        else:
            logger.warning(
                f"MET definition {self.met} not found, fall back to RawPFMET"
            )
            met_pt, met_phi = "RawMET_pt", "RawMET_phi"

        # uncorrected MET
        self.df = self.df.Define(
            "met_uncorr_pt", f"return (std::isfinite({met_pt})) ? {met_pt} : 10000"
        )
        self.df = self.df.Define(
            "met_uncorr_phi", f"return (std::isfinite({met_phi})) ? {met_phi} : 0"
        )
        self.df = self.df.Define("met_uncorr_x", "met_uncorr_pt*cos(met_uncorr_phi)")
        self.df = self.df.Define("met_uncorr_y", "met_uncorr_pt*sin(met_uncorr_phi)")

        # lepton corrected MET
        self.df = self.df.Define(
            "met_corr_lep",
            f"wrem::met_lepton_correction(met_uncorr_pt, met_uncorr_phi, lep_uncorr_pt, lep_uncorr_phi, lep_corr_pt, lep_corr_phi)",
        )
        self.df = self.df.Define("met_corr_lep_pt", "met_corr_lep[0]")
        self.df = self.df.Define("met_corr_lep_phi", "met_corr_lep[1]")
        self.df = self.df.Define(
            "met_corr_lep_x", "met_corr_lep_pt*cos(met_corr_lep_phi)"
        )
        self.df = self.df.Define(
            "met_corr_lep_y", "met_corr_lep_pt*sin(met_corr_lep_phi)"
        )

        # phi corrected MET (XY corrections)
        self.df = self.df.Define("npvs", "(int)PV_npvsGood")
        if self.met_xy_helper_data != None and self.met_xy_helper_mc != None:
            self.df = self.df.Define(
                "met_corr_xy",
                (
                    self.met_xy_helper_data
                    if self.dataset.is_data
                    else self.met_xy_helper_mc
                ),
                ["met_corr_lep_pt", "met_corr_lep_phi", "npvs"],
            )
            self.df = self.df.Define("met_corr_xy_pt", "met_corr_xy[0]")
            self.df = self.df.Define("met_corr_xy_phi", "met_corr_xy[1]")
        else:
            self.df = self.df.Alias("met_corr_xy_pt", "met_corr_lep_pt")
            self.df = self.df.Alias("met_corr_xy_phi", "met_corr_lep_phi")
        self.df = self.df.Define("met_corr_xy_x", "met_corr_xy_pt*cos(met_corr_xy_phi)")
        self.df = self.df.Define("met_corr_xy_y", "met_corr_xy_pt*sin(met_corr_xy_phi)")

        if not self.storeHists:
            return

        # histograms as function of npv, to derive/closure the XY correction
        self.add_histo(
            "met_corr_lep_x_npv",
            ["npvs", "met_corr_lep_x"],
            [self.axis_npv, self.axis_MET_xy],
        )
        self.add_histo(
            "met_corr_lep_y_npv",
            ["npvs", "met_corr_lep_y"],
            [self.axis_npv, self.axis_MET_xy],
        )

        self.add_histo(
            "met_corr_xy_x_npv",
            ["npvs", "met_corr_xy_x"],
            [self.axis_npv, self.axis_MET_xy],
        )
        self.add_histo(
            "met_corr_xy_y_npv",
            ["npvs", "met_corr_xy_y"],
            [self.axis_npv, self.axis_MET_xy],
        )

        self.df = self.df.Define("lep_pt_uncorr_over_corr", "lep_uncorr_pt/lep_corr_pt")
        self.df = self.df.Define(
            "lep_pt_uncorr_minus_corr", "lep_uncorr_pt-lep_corr_pt"
        )
        self.df = self.df.Define(
            "lep_phi_uncorr_minus_corr", "lep_uncorr_phi-lep_corr_phi"
        )
        self.df = self.df.Define(
            "met_pt_uncorr_over_corr_lep", "met_uncorr_pt/met_corr_lep_pt"
        )
        self.df = self.df.Define(
            "met_pt_uncorr_minus_corr_lep", "met_uncorr_pt-met_corr_lep_pt"
        )
        self.df = self.df.Define(
            "met_phi_uncorr_minus_corr_lep", "met_uncorr_phi-met_corr_lep_phi"
        )

        self.add_histo(
            "lep_pt_uncorr_over_corr",
            ["lep_pt_uncorr_over_corr"],
            [self.axis_res_ratio],
        )
        self.add_histo(
            "lep_pt_uncorr_minus_corr",
            ["lep_pt_uncorr_minus_corr"],
            [self.axis_res_diff],
        )
        self.add_histo(
            "lep_phi_uncorr_minus_corr",
            ["lep_phi_uncorr_minus_corr"],
            [self.axis_res_diff],
        )

        self.add_histo(
            "met_pt_uncorr_over_corr_lep",
            ["met_pt_uncorr_over_corr_lep"],
            [self.axis_res_ratio],
        )
        self.add_histo(
            "met_pt_uncorr_minus_corr_lep",
            ["met_pt_uncorr_minus_corr_lep"],
            [self.axis_res_diff],
        )
        self.add_histo(
            "met_phi_uncorr_minus_corr_lep",
            ["met_phi_uncorr_minus_corr_lep"],
            [self.axis_res_diff],
        )

    def recoil_vars_plots_Z(self, rec_corr, nominal_weight="nominal_weight", suffix=""):

        if not self.df.HasColumn(f"recoil_{rec_corr}_magn"):
            self.df = self.df.Define(
                f"recoil_{rec_corr}_magn",
                f"std::hypot(recoil_{rec_corr}_para, recoil_{rec_corr}_perp)",
            )
            self.df = self.df.Define(
                f"met_{rec_corr}_wlike",
                f"wrem::get_met_wlike(lep_nontrg_pt, lep_nontrg_phi, met_{rec_corr}_pt, met_{rec_corr}_phi)",
            )
            self.df = self.df.Define(
                f"met_{rec_corr}_pt_wlike", f"met_{rec_corr}_wlike.Mod()"
            )
            self.df = self.df.Define(
                f"met_{rec_corr}_phi_wlike", f"met_{rec_corr}_wlike.Phi()"
            )
            self.df = self.df.Define(
                f"mt_{rec_corr}",
                f"wrem::get_mt_wlike(lep_trg_pt, lep_trg_phi, met_{rec_corr}_wlike)",
            )
            self.df = self.df.Define(
                f"dphi_{rec_corr}",
                f"std::abs(wrem::deltaPhi(v_phi, met_{rec_corr}_phi))",
            )
            self.df = self.df.Define(
                f"dphi_{rec_corr}_wlike",
                f"std::abs(wrem::deltaPhi(lep_trg_phi, met_{rec_corr}_phi_wlike))",
            )

        if not self.storeHists:
            return

        suffix = f"_{suffix}" if suffix != "" else suffix
        self.add_histo(
            f"recoil_{rec_corr}_magn{suffix}",
            [f"recoil_{rec_corr}_magn"],
            [self.axis_recoil_magn],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"recoil_{rec_corr}_para_qt{suffix}",
            [f"recoil_{rec_corr}_para_qt"],
            [self.axis_recoil_para_qt],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"recoil_{rec_corr}_para{suffix}",
            [f"recoil_{rec_corr}_para"],
            [self.axis_recoil_para],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"recoil_{rec_corr}_perp{suffix}",
            [f"recoil_{rec_corr}_perp"],
            [self.axis_recoil_perp],
            nominal_weight=nominal_weight,
        )

        self.add_histo(
            f"mt_{rec_corr}{suffix}",
            [f"mt_{rec_corr}"],
            [self.axis_mt],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"met_{rec_corr}_pt{suffix}",
            [f"met_{rec_corr}_pt"],
            [self.axis_MET_pt],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"met_{rec_corr}_phi{suffix}",
            [f"met_{rec_corr}_phi"],
            [self.axis_MET_phi],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"met_{rec_corr}_pt_wlike{suffix}",
            [f"met_{rec_corr}_pt_wlike"],
            [self.axis_MET_pt],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"met_{rec_corr}_phi_wlike{suffix}",
            [f"met_{rec_corr}_phi_wlike"],
            [self.axis_MET_phi],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"dphi_{rec_corr}{suffix}",
            [f"dphi_{rec_corr}"],
            [self.axis_dphi],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"dphi_{rec_corr}_wlike{suffix}",
            [f"dphi_{rec_corr}_wlike"],
            [self.axis_dphi],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"met_{rec_corr}_x{suffix}",
            [f"met_{rec_corr}_x"],
            [self.axis_MET_xy],
            nominal_weight=nominal_weight,
        )
        self.add_histo(
            f"met_{rec_corr}_y{suffix}",
            [f"met_{rec_corr}_y"],
            [self.axis_MET_xy],
            nominal_weight=nominal_weight,
        )

    def recoil_vars_plots_W(self, rec_corr, nominal_weight="nominal_weight", suffix=""):

        if not self.df.HasColumn(f"recoil_{rec_corr}_magn"):
            self.df = self.df.Define(
                f"recoil_{rec_corr}_magn",
                f"wrem::compute_recoil_from_met_and_lepton(met_{rec_corr}_pt, met_{rec_corr}_phi, lep_trg_pt, lep_trg_phi)",
            )
            self.df = self.df.Define(
                f"mt_{rec_corr}",
                f"wrem::mt_2(lep_trg_pt, lep_trg_phi, met_{rec_corr}_pt, met_{rec_corr}_phi)",
            )
            self.df = self.df.Define(
                f"dphi_{rec_corr}",
                f"std::abs(wrem::deltaPhi(lep_trg_phi, met_{rec_corr}_phi))",
            )
            # self.df = self.df.Define(f"passMT_{rec_corr}", f"mt_{rec_corr} > {self.mtw_min}")

        if not self.storeHists:
            return

        suffix = f"_{suffix}" if suffix != "" else suffix
        self.add_histo(
            f"recoil_{rec_corr}_magn{suffix}",
            [f"recoil_{rec_corr}_magn"],
            [self.axis_recoil_magn],
            nominal_weight=nominal_weight,
            with_fakes=True,
            col_mt=f"mt_{rec_corr}",
        )

        self.add_histo(
            f"mt_{rec_corr}{suffix}",
            [f"mt_{rec_corr}"],
            [self.axis_mt],
            nominal_weight=nominal_weight,
            with_fakes=True,
            col_mt=f"mt_{rec_corr}",
        )
        self.add_histo(
            f"met_{rec_corr}_pt{suffix}",
            [f"met_{rec_corr}_pt"],
            [self.axis_MET_pt],
            nominal_weight=nominal_weight,
            with_fakes=True,
            col_mt=f"mt_{rec_corr}",
        )
        self.add_histo(
            f"met_{rec_corr}_phi{suffix}",
            [f"met_{rec_corr}_phi"],
            [self.axis_MET_phi],
            nominal_weight=nominal_weight,
            with_fakes=True,
            col_mt=f"mt_{rec_corr}",
        )
        self.add_histo(
            f"dphi_{rec_corr}{suffix}",
            [f"dphi_{rec_corr}"],
            [self.axis_dphi],
            nominal_weight=nominal_weight,
            with_fakes=True,
            col_mt=f"mt_{rec_corr}",
        )
        self.add_histo(
            f"lep_{rec_corr}_pt{suffix}",
            ["lep_trg_pt"],
            [self.axis_lep_pt_test],
            with_fakes=True,
            col_mt=f"mt_{rec_corr}",
        )

    def setup_recoil_Z(self):

        # uncorrected recoil
        self.df = self.df.Define(
            "recoil_uncorr",
            "wrem::compute_recoil_from_met(met_uncorr_pt, met_uncorr_phi, lep_corr_pt, lep_corr_phi, v_pt, v_phi)",
        )
        self.df = self.df.Define("recoil_uncorr_para", "recoil_uncorr[0]")
        self.df = self.df.Define("recoil_uncorr_perp", "recoil_uncorr[1]")
        self.df = self.df.Define("recoil_uncorr_para_qt", "recoil_uncorr_para + v_pt")

        # lep corrected recoil
        self.df = self.df.Define(
            "recoil_corr_lep",
            "wrem::compute_recoil_from_met(met_corr_lep_pt, met_corr_lep_phi, lep_corr_pt, lep_corr_phi, v_pt, v_phi)",
        )
        self.df = self.df.Define("recoil_corr_lep_para", "recoil_corr_lep[0]")
        self.df = self.df.Define("recoil_corr_lep_perp", "recoil_corr_lep[1]")
        self.df = self.df.Define(
            "recoil_corr_lep_para_qt", "recoil_corr_lep_para + v_pt"
        )

        # MET XY corrected recoil
        self.df = self.df.Define(
            "recoil_corr_xy",
            "wrem::compute_recoil_from_met(met_corr_xy_pt, met_corr_xy_phi, lep_corr_pt, lep_corr_phi, v_pt, v_phi)",
        )
        self.df = self.df.Define("recoil_corr_xy_para", "recoil_corr_xy[0]")
        self.df = self.df.Define("recoil_corr_xy_perp", "recoil_corr_xy[1]")
        self.df = self.df.Define("recoil_corr_xy_para_qt", "recoil_corr_xy_para + v_pt")

        self.recoil_vars_plots_Z("uncorr")
        self.recoil_vars_plots_Z("corr_lep")
        self.recoil_vars_plots_Z("corr_xy")
        self.recoil_vars_plots_Z(
            "corr_xy", suffix="qtrw", nominal_weight="nominal_weight_vptrw_mc_data"
        )

        if not self.storeHists:
            return

        # recoil components binned in various parameters
        self.add_histo(
            "recoil_corr_xy_para_v_pt",
            ["v_pt", "recoil_corr_xy_para"],
            [self.axis_qt, self.axis_recoil_para],
        )
        self.add_histo(
            "recoil_corr_xy_para_qt_v_pt",
            ["v_pt", "recoil_corr_xy_para_qt"],
            [self.axis_qt, self.axis_recoil_para_qt],
        )
        self.add_histo(
            "recoil_corr_xy_perp_v_pt",
            ["v_pt", "recoil_corr_xy_perp"],
            [self.axis_qt, self.axis_recoil_perp],
        )

        self.add_histo(
            "recoil_corr_xy_para_npv",
            ["npvs", "recoil_corr_xy_para"],
            [self.axis_npv, self.axis_recoil_para],
        )
        self.add_histo(
            "recoil_corr_xy_para_qt_npv",
            ["npvs", "recoil_corr_xy_para_qt"],
            [self.axis_npv, self.axis_recoil_para_qt],
        )
        self.add_histo(
            "recoil_corr_xy_perp_npv",
            ["npvs", "recoil_corr_xy_perp"],
            [self.axis_npv, self.axis_recoil_perp],
        )

        # response vs npv
        self.add_histo(
            "recoil_corr_xy_para_qt_v_pt_npv",
            ["v_pt", "npvs", "recoil_corr_xy_para_qt"],
            [self.axis_qt, self.axis_npv, self.axis_recoil_para_qt],
        )
        self.add_histo(
            "recoil_corr_xy_para_v_pt_npv",
            ["v_pt", "npvs", "recoil_corr_xy_para"],
            [self.axis_qt, self.axis_npv, self.axis_recoil_para],
        )
        self.add_histo("v_gen_pt_npv", ["v_pt", "npvs"], [self.axis_qt, self.axis_npv])

        # recoil vs rapidity
        self.add_histo(
            "recoil_corr_xy_para_y",
            ["v_y", "recoil_corr_xy_para"],
            [self.axis_rapidity, self.axis_recoil_para],
        )
        self.add_histo(
            "recoil_corr_xy_perp_y",
            ["v_y", "recoil_corr_xy_perp"],
            [self.axis_rapidity, self.axis_recoil_perp],
        )

        self.add_histo(
            "recoil_corr_xy_para_sumEt",
            ["RawMET_sumEt", "recoil_corr_xy_para"],
            [self.axis_sumEt, self.axis_recoil_para],
        )
        self.add_histo(
            "recoil_corr_xy_perp_sumEt",
            ["RawMET_sumEt", "recoil_corr_xy_perp"],
            [self.axis_sumEt, self.axis_recoil_perp],
        )

        self.add_histo(
            "recoil_corr_xy_para_perp",
            ["recoil_corr_xy_para", "recoil_corr_xy_perp"],
            [self.axis_recoil_para, self.axis_recoil_perp],
        )
        self.add_histo("v_pt", ["v_pt"], [self.axis_qt])
        self.add_histo(
            "v_pt_qtrw",
            ["v_pt"],
            [self.axis_qt],
            nominal_weight="nominal_weight_vptrw_mc_data",
        )

    def auxHists(self):

        self.df = self.df.Define("RawMET_sumEt_sqrt", "sqrt(RawMET_sumEt)")
        self.df = self.df.Define("njets", "Jet_pt.size()")
        self.add_histo("njets", ["njets"], [self.axis_njets])
        self.add_histo("RawMET_sumEt", ["RawMET_sumEt"], [self.axis_sumEt])

        self.add_histo("npv", ["npvs"], [self.axis_npv])
        self.add_histo(
            "npv_RawMET_sumEt",
            ["npvs", "RawMET_sumEt"],
            [self.axis_npv, self.axis_sumEt],
        )
        self.add_histo(
            "qT_sumEt", ["v_pt", "RawMET_sumEt"], [self.axis_qt, self.axis_sumEt]
        )

        self.add_histo(
            "recoil_corr_xy_para_qT_njets",
            ["njets", "recoil_corr_xy_para_qt"],
            [self.axis_njets, self.axis_recoil_para],
        )
        self.add_histo(
            "recoil_corr_xy_perp_njets",
            ["njets", "recoil_corr_xy_perp"],
            [self.axis_njets, self.axis_recoil_perp],
        )

        # self.add_histo(f"lep_pt", [self.trgLep_pt], [self.axis_lep_pt])
        # self.add_histo(f"lep_pt_qtrw", [self.trgLep_pt], [self.axis_lep_pt], nominal_weight="nominal_weight_vptrw_mc_data")

        if self.dataset.name in self.datasets_to_apply:
            self.add_histo(
                "mt_corr_xy_qt",
                ["mt_corr_xy", "v_gen_pt"],
                [self.axis_mt, self.axis_qt],
            )

        # run-dependent stuff for data
        if self.dataset.is_data and False:
            self.add_histo(
                "njets_runNo", ["njets", "run"], [self.axis_njets, self.axis_run_no]
            )
            self.add_histo(
                "RawMET_sumEt_runNo",
                ["RawMET_sumEt", "run"],
                [self.axis_sumEt, self.axis_run_no],
            )

            self.add_histo(
                "recoil_uncorr_para_runNo",
                ["recoil_uncorr_para", "run"],
                [self.axis_recoil_para, self.axis_run_no],
            )
            self.add_histo(
                "recoil_uncorr_perp_runNo",
                ["recoil_uncorr_perp", "run"],
                [self.axis_recoil_perp, self.axis_run_no],
            )
            self.add_histo(
                "recoil_corr_lep_para_runNo",
                ["recoil_corr_lep_para", "run"],
                [self.axis_recoil_para, self.axis_run_no],
            )
            self.add_histo(
                "recoil_corr_lep_perp_runNo",
                ["recoil_corr_lep_perp", "run"],
                [self.axis_recoil_perp, self.axis_run_no],
            )
            self.add_histo(
                "recoil_corr_xy_para_runNo",
                ["recoil_corr_xy_para", "run"],
                [self.axis_recoil_para, self.axis_run_no],
            )
            self.add_histo(
                "recoil_corr_xy_perp_runNo",
                ["recoil_corr_xy_perp", "run"],
                [self.axis_recoil_perp, self.axis_run_no],
            )

            self.add_histo(
                "METx_corr_lep_runNo",
                ["METx_corr_lep", "run"],
                [self.axis_MET_xy, self.axis_run_no],
            )
            self.add_histo(
                "METy_corr_lep_runNo",
                ["METy_corr_lep", "run"],
                [self.axis_MET_xy, self.axis_run_no],
            )
            self.add_histo(
                "npv_runNo", ["npvs", "run"], [self.axis_npv, self.axis_run_no]
            )

    def setup_gen_reco_vars_Z(self):

        mass = "wrem::muon_mass" if "mu" in self.flavor else "wrem::electron_mass"
        self.df = self.df.Define(
            "lep0_mom4",
            f"ROOT::Math::PtEtaPhiMVector(lep_corr_pt[0], lep_corr_eta[0], lep_corr_phi[0], {mass})",
        )
        self.df = self.df.Define(
            "lep1_mom4",
            f"ROOT::Math::PtEtaPhiMVector(lep_corr_pt[1], lep_corr_eta[1], lep_corr_phi[1], {mass})",
        )
        self.df = self.df.Define(
            "vmom4",
            "ROOT::Math::PxPyPzEVector(lep0_mom4)+ROOT::Math::PxPyPzEVector(lep1_mom4)",
        )
        self.df = self.df.Define("v_pt", "vmom4.Pt()")
        self.df = self.df.Define("v_phi", "vmom4.Phi()")
        self.df = self.df.Define("v_y", "vmom4.Rapidity()")

        if self.dataset.name in self.datasets_to_apply:

            def gen_res_vars(suffix, gen_pt, gen_phi):
                self.df = self.df.Define(
                    f"reco_over_gen_v_pt{suffix}", f"v_pt/{gen_pt}"
                )
                self.df = self.df.Define(
                    f"reco_minus_gen_v_pt{suffix}", f"v_pt-{gen_pt}"
                )
                self.df = self.df.Define(
                    f"reco_minus_gen_v_phi{suffix}", f"v_phi-{gen_phi}"
                )
                if self.storeHists:
                    self.add_histo(f"v_gen_pt{suffix}", [gen_pt], [self.axis_qt])
                    self.add_histo(
                        f"reco_over_gen_v_pt{suffix}",
                        [f"reco_over_gen_v_pt{suffix}"],
                        [self.axis_res_ratio],
                    )
                    self.add_histo(
                        f"reco_minus_gen_v_pt{suffix}",
                        [f"reco_minus_gen_v_pt{suffix}"],
                        [self.axis_res_diff],
                    )
                    self.add_histo(
                        f"reco_minus_gen_v_phi{suffix}",
                        [f"reco_minus_gen_v_phi{suffix}"],
                        [self.axis_res_diff],
                    )
                    self.add_histo(
                        f"v_gen_reco_pt{suffix}",
                        [gen_pt, "v_pt"],
                        [self.axis_qt_gen, self.axis_qt],
                    )

            # pre-FSR
            self.df = self.df.Alias("v_gen_pt_prefsr", "ptVgen")
            self.df = self.df.Alias("v_gen_phi_prefsr", "phiVgen")
            gen_res_vars("_prefsr", "v_gen_pt_prefsr", "v_gen_phi_prefsr")

            # post-FSR
            if "postFSRleps" not in self.df.GetColumnNames():
                self.df = self.df.Define(
                    "postFSRleps",
                    "GenPart_status == 1 && (GenPart_statusFlags&1 || GenPart_statusFlags&(1<<5)) && (GenPart_pdgId >= 11 && GenPart_pdgId <= 14)",
                )
                self.df = self.df.Define(
                    "postFSRantileps",
                    "GenPart_status == 1 && (GenPart_statusFlags&1 || GenPart_statusFlags&(1<<5)) && (GenPart_pdgId <= -11 && GenPart_pdgId >= -14)",
                )
                self.df = self.df.Define(
                    "postFSRlepIdx", "ROOT::VecOps::ArgMax(GenPart_pt[postFSRleps])"
                )
                self.df = self.df.Define(
                    "postFSRantilepIdx",
                    "ROOT::VecOps::ArgMax(GenPart_pt[postFSRantileps])",
                )
                self.df = self.df.Define(
                    "lepGen",
                    "ROOT::Math::PtEtaPhiMVector(GenPart_pt[postFSRleps][postFSRlepIdx], GenPart_eta[postFSRleps][postFSRlepIdx], GenPart_phi[postFSRleps][postFSRlepIdx], wrem::get_pdgid_mass(GenPart_pdgId[postFSRleps][postFSRlepIdx]))",
                )
                self.df = self.df.Define(
                    "antilepGen",
                    "ROOT::Math::PtEtaPhiMVector(GenPart_pt[postFSRantileps][postFSRantilepIdx], GenPart_eta[postFSRantileps][postFSRantilepIdx], GenPart_phi[postFSRantileps][postFSRantilepIdx], wrem::get_pdgid_mass(GenPart_pdgId[postFSRantileps][postFSRantilepIdx]))",
                )
                self.df = self.df.Define(
                    "VGen",
                    "ROOT::Math::PxPyPzEVector(lepGen)+ROOT::Math::PxPyPzEVector(antilepGen)",
                )
            self.df = self.df.Define("v_gen_pt_postfsr", "VGen.pt()")
            self.df = self.df.Define("v_gen_phi_postfsr", "VGen.Phi()")
            gen_res_vars("_postfsr", "v_gen_pt_postfsr", "v_gen_phi_postfsr")

            # proxy pre-FSR
            self.df = self.df.Define(
                "trg_lep_mom4",
                f"ROOT::Math::PtEtaPhiMVector(lep_trg_pt, lep_trg_eta, lep_trg_phi, wrem::muon_mass)",
            )
            self.df = self.df.Define(
                "proxy_gen_prefsr",
                f"wrem::proxy_gen_v(genl, genlanti, trg_lep_mom4, lep_trg_charge)",
            )
            self.df = self.df.Define("v_gen_pt_proxy_prefsr", "proxy_gen_prefsr.pt()")
            self.df = self.df.Define("v_gen_phi_proxy_prefsr", "proxy_gen_prefsr.Phi()")
            gen_res_vars(
                "_proxy_prefsr", "v_gen_pt_proxy_prefsr", "v_gen_phi_proxy_prefsr"
            )

            # proxy post-FSR
            self.df = self.df.Define(
                "proxy_gen_postfsr",
                f"wrem::proxy_gen_v(lepGen, antilepGen, trg_lep_mom4, lep_trg_charge)",
            )
            self.df = self.df.Define("v_gen_pt_proxy_postfsr", "proxy_gen_postfsr.pt()")
            self.df = self.df.Define(
                "v_gen_phi_proxy_postfsr", "proxy_gen_postfsr.Phi()"
            )
            gen_res_vars(
                "_proxy_postfsr", "v_gen_pt_proxy_postfsr", "v_gen_phi_proxy_postfsr"
            )

            # select the gen variable
            self.df = self.df.Alias("v_gen_pt", "v_gen_pt_proxy_postfsr")
            self.df = self.df.Alias("v_gen_phi", "v_gen_phi_proxy_postfsr")

            # reweighthings
            if self.vpt_reweight_helper_mc_data != None:
                self.df = self.df.Define(
                    "vpt_weight_mc_data", self.vpt_reweight_helper_mc_data, ["v_pt"]
                )
            else:
                self.df = self.df.Define("vpt_weight_mc_data", "1.0")
            self.df = self.df.Define(
                "nominal_weight_vptrw_mc_data", "nominal_weight*vpt_weight_mc_data"
            )

        else:
            self.df = self.df.Alias("nominal_weight_vptrw_mc_data", "nominal_weight")

    def setup_gen_reco_vars_W(self):
        if self.dataset.name in self.datasets_to_apply:

            def gen_res_vars(suffix, gen_pt, gen_phi):
                if self.storeHists:
                    self.add_histo(f"v_gen_pt{suffix}", [gen_pt], [self.axis_qt])

            # for tau processes the reco muon comes from a tau decay, so the invisible
            # momentum is the sum of all post-FSR neutrinos: for W->taunu the nu_tau from
            # the W plus the nu_mu and nu_tau from the tau decay, for Z->tautau also the
            # neutrinos of the second tau, whatever its decay mode. The charge partner
            # used below would pick up the nu_mu only
            isTau = "taunu" in self.dataset.name or "tautau" in self.dataset.name

            # pre-FSR
            self.df = self.df.Alias("v_gen_pt_prefsr", "ptVgen")
            self.df = self.df.Alias("v_gen_phi_prefsr", "phiVgen")
            gen_res_vars("_prefsr", "v_gen_pt_prefsr", "v_gen_phi_prefsr")

            # the reco muon that enters the recoil definition, see apply_recoil_W
            self.df = self.df.Define(
                "trg_lep_mom4",
                f"ROOT::Math::PtEtaPhiMVector(lep_corr_pt, lep_corr_eta, lep_corr_phi, wrem::muon_mass)",
            )

            if isTau:
                # postfsrNeutrinos covers |pdgId| = 12, 14 and 16, i.e. also the tau
                # neutrinos that the postFSR(anti)leps selection below would miss
                self.df = generator_level_definitions.define_postfsr_vars(self.df)
                self.df = self.df.Define(
                    "proxy_gen_postfsr",
                    "postfsrNeutrinos_mom4 + ROOT::Math::PxPyPzEVector(trg_lep_mom4)",
                )
                # the visible tau decay products are measured and are part of the recoil
                self.df = self.df.Define("met_lep2_pt", "0.")
                self.df = self.df.Define("met_lep2_phi", "0.")
            else:
                # post-FSR
                if "postFSRleps" not in self.df.GetColumnNames():
                    self.df = self.df.Define(
                        "postFSRleps",
                        "GenPart_status == 1 && (GenPart_statusFlags&1 || GenPart_statusFlags&(1<<5)) && (GenPart_pdgId >= 11 && GenPart_pdgId <= 14)",
                    )
                    self.df = self.df.Define(
                        "postFSRantileps",
                        "GenPart_status == 1 && (GenPart_statusFlags&1 || GenPart_statusFlags&(1<<5)) && (GenPart_pdgId <= -11 && GenPart_pdgId >= -14)",
                    )
                    self.df = self.df.Define(
                        "postFSRlepIdx", "ROOT::VecOps::ArgMax(GenPart_pt[postFSRleps])"
                    )
                    self.df = self.df.Define(
                        "postFSRantilepIdx",
                        "ROOT::VecOps::ArgMax(GenPart_pt[postFSRantileps])",
                    )
                    self.df = self.df.Define(
                        "lepGen",
                        "ROOT::Math::PtEtaPhiMVector(GenPart_pt[postFSRleps][postFSRlepIdx], GenPart_eta[postFSRleps][postFSRlepIdx], GenPart_phi[postFSRleps][postFSRlepIdx], wrem::get_pdgid_mass(GenPart_pdgId[postFSRleps][postFSRlepIdx]))",
                    )
                    self.df = self.df.Define(
                        "antilepGen",
                        "ROOT::Math::PtEtaPhiMVector(GenPart_pt[postFSRantileps][postFSRantilepIdx], GenPart_eta[postFSRantileps][postFSRantilepIdx], GenPart_phi[postFSRantileps][postFSRantilepIdx], wrem::get_pdgid_mass(GenPart_pdgId[postFSRantileps][postFSRantilepIdx]))",
                    )
                    self.df = self.df.Define(
                        "VGen",
                        "ROOT::Math::PxPyPzEVector(lepGen)+ROOT::Math::PxPyPzEVector(antilepGen)",
                    )
                self.df = self.df.Define("v_gen_pt_postfsr", "VGen.pt()")
                self.df = self.df.Define("v_gen_phi_postfsr", "VGen.Phi()")
                gen_res_vars("_postfsr", "v_gen_pt_postfsr", "v_gen_phi_postfsr")

                # proxy pre-FSR
                self.df = self.df.Define(
                    "proxy_gen_prefsr",
                    f"wrem::proxy_gen_v(genl, genlanti, trg_lep_mom4, lep_corr_charge)",
                )
                self.df = self.df.Define(
                    "v_gen_pt_proxy_prefsr", "proxy_gen_prefsr.pt()"
                )
                self.df = self.df.Define(
                    "v_gen_phi_proxy_prefsr", "proxy_gen_prefsr.Phi()"
                )
                gen_res_vars(
                    "_proxy_prefsr", "v_gen_pt_proxy_prefsr", "v_gen_phi_proxy_prefsr"
                )

                # proxy post-FSR: the post-FSR partner of the selected muon (the
                # neutrino for W->munu, the second muon for Z->mumu, which is
                # invisible to the MET when it is outside the muon acceptance)
                # combined with the reco muon
                self.df = self.df.Define(
                    "proxy_gen_postfsr",
                    f"wrem::proxy_gen_v(lepGen, antilepGen, trg_lep_mom4, lep_corr_charge)",
                )

                # The partner of the selected muon is a neutrino for W->munu, but the
                # second muon for Z->mumu. A charged partner inside the tracker
                # acceptance is in the MET and has to be subtracted from it like the
                # selected muon, otherwise it is invisible and enters the proxy only.
                self.df = self.df.Define(
                    "gen_partner", "lep_corr_charge > 0 ? lepGen : antilepGen"
                )
                self.df = self.df.Define(
                    "gen_partner_pdgId",
                    "lep_corr_charge > 0 ? GenPart_pdgId[postFSRleps][postFSRlepIdx] : GenPart_pdgId[postFSRantileps][postFSRantilepIdx]",
                )
                self.df = self.df.Define(
                    "gen_partner_in_met",
                    f"(std::abs(gen_partner_pdgId) == 11 || std::abs(gen_partner_pdgId) == 13) && std::abs(gen_partner.eta()) < {TRACK_MAX_ABSETA} && gen_partner.pt() > {TRACK_MIN_PT}",
                )
                self.df = self.df.Define(
                    "met_lep2_pt", "gen_partner_in_met ? gen_partner.pt() : 0."
                )
                self.df = self.df.Define(
                    "met_lep2_phi", "gen_partner_in_met ? gen_partner.phi() : 0."
                )
            self.df = self.df.Define("v_gen_pt_proxy_postfsr", "proxy_gen_postfsr.pt()")
            self.df = self.df.Define(
                "v_gen_phi_proxy_postfsr", "proxy_gen_postfsr.Phi()"
            )
            gen_res_vars(
                "_proxy_postfsr",
                "v_gen_pt_proxy_postfsr",
                "v_gen_phi_proxy_postfsr",
            )

            # leptons subtracted from the MET to build the hadronic recoil
            self.df = self.df.Define(
                "met_lep_pt", "wrem::Vec_d{lep_corr_pt, met_lep2_pt}"
            )
            self.df = self.df.Define(
                "met_lep_phi", "wrem::Vec_d{lep_corr_phi, met_lep2_phi}"
            )

            # select the gen variable
            self.df = self.df.Alias("v_gen_pt", "v_gen_pt_proxy_postfsr")
            self.df = self.df.Alias("v_gen_phi", "v_gen_phi_proxy_postfsr")

            # reweighthings
            if self.vpt_reweight_helper_mc_data != None:
                self.df = self.df.Define(
                    "vpt_weight_mc_data", self.vpt_reweight_helper_mc_data, ["v_gen_pt"]
                )
            else:
                self.df = self.df.Define("vpt_weight_mc_data", "1.0")
            self.df = self.df.Define(
                "nominal_weight_vptrw_mc_data", "nominal_weight*vpt_weight_mc_data"
            )

        else:
            self.df = self.df.Alias("nominal_weight_vptrw_mc_data", "nominal_weight")

    def setup_recoil_gen(self):
        if not self.dataset.name in self.datasets_to_apply:
            return

        # decompose MET and dilepton (for Z) or lepton (for W) along the generator boson direction
        self.df = self.df.Define(
            "recoil_corr_xy_gen",
            "wrem::compute_recoil_from_met(met_corr_xy_pt, met_corr_xy_phi, met_lep_pt, met_lep_phi, v_gen_pt, v_gen_phi)",
        )  # both gen pt and phi

        self.df = self.df.Define("recoil_corr_xy_para_gen", "recoil_corr_xy_gen[0]")
        self.df = self.df.Define("recoil_corr_xy_perp_gen", "recoil_corr_xy_gen[1]")
        self.df = self.df.Define(
            "recoil_corr_xy_para_qt_gen", "recoil_corr_xy_para_gen + v_gen_pt"
        )

        if not self.storeHists:
            return

        self.add_histo(
            "recoil_corr_xy_para_gen_v_gen_pt",
            ["v_gen_pt", "recoil_corr_xy_para_gen"],
            [self.axis_qt, self.axis_recoil_para],
        )
        self.add_histo(
            "recoil_corr_xy_para_qt_gen_v_gen_pt",
            ["v_gen_pt", "recoil_corr_xy_para_qt_gen"],
            [self.axis_qt, self.axis_recoil_para_qt],
        )
        self.add_histo(
            "recoil_corr_xy_perp_gen_v_gen_pt",
            ["v_gen_pt", "recoil_corr_xy_perp_gen"],
            [self.axis_qt, self.axis_recoil_perp],
        )

        self.add_histo(
            "recoil_corr_xy_para_gen_npv",
            ["npvs", "recoil_corr_xy_para_gen"],
            [self.axis_npv, self.axis_recoil_para],
        )
        self.add_histo(
            "recoil_corr_xy_para_qt_gen_npv",
            ["npvs", "recoil_corr_xy_para_qt_gen"],
            [self.axis_npv, self.axis_recoil_para_qt],
        )
        self.add_histo(
            "recoil_corr_xy_perp_gen_npv",
            ["npvs", "recoil_corr_xy_perp_gen"],
            [self.axis_npv, self.axis_recoil_perp],
        )

        # response vs npv
        self.add_histo(
            "recoil_corr_xy_para_gen_v_gen_pt_npv",
            ["v_gen_pt", "npvs", "recoil_corr_xy_para_gen"],
            [self.axis_qt, self.axis_npv, self.axis_recoil_para],
        )
        self.add_histo(
            "recoil_corr_xy_para_qt_gen_v_gen_pt_npv",
            ["v_gen_pt", "npvs", "recoil_corr_xy_para_qt_gen"],
            [self.axis_qt, self.axis_npv, self.axis_recoil_para_qt],
        )
        self.add_histo(
            "recoil_corr_xy_perp_gen_v_gen_pt_npv",
            ["v_gen_pt", "npvs", "recoil_corr_xy_perp_gen"],
            [self.axis_qt, self.axis_npv, self.axis_recoil_perp],
        )
        self.add_histo(
            "v_gen_pt_npv", ["v_gen_pt", "npvs"], [self.axis_qt, self.axis_npv]
        )

    def apply_recoil_Z(self):

        # by default the calibration is applied along the gen boson proxy, as done for the W
        # (the non-triggering lepton plays the role of the neutrino), with --recoilRecoProxy
        # along the reconstructed dilepton
        doGEN = not self.args.recoilRecoProxy
        if self.dataset.name in self.datasets_to_apply:

            if doGEN:
                if self.recoilHelper != None:
                    self.recoil_calib_cols = {
                        "pt": "v_gen_pt",
                        "ut_para": "recoil_corr_xy_para_qt_gen",
                        "ut_perp": "recoil_corr_xy_perp_gen",
                        "ut_para_corr": "recoil_corr_rec_para_qt",
                        "ut_perp_corr": "recoil_corr_rec_perp",
                    }
                    self.df = self.df.Define(
                        "recoil_corr",
                        self.recoilHelper,
                        [
                            "v_gen_pt",
                            "recoil_corr_xy_para_qt_gen",
                            "recoil_corr_xy_perp_gen",
                        ],
                    )
                    self.df = self.df.Define(
                        "recoil_corr_rec_para_qt", "recoil_corr.ut_para_corr(0)"
                    )
                    self.df = self.df.Define(
                        "recoil_corr_rec_perp", "recoil_corr.ut_perp_corr(0)"
                    )
                else:
                    self.df = self.df.Alias(
                        "recoil_corr_rec_para_qt", "recoil_corr_xy_para_qt_gen"
                    )
                    self.df = self.df.Alias(
                        "recoil_corr_rec_perp", "recoil_corr_xy_perp_gen"
                    )
                self.df = self.df.Define(
                    "recoil_corr_rec_para", "recoil_corr_rec_para_qt - v_gen_pt"
                )

                self.df = self.df.Define(
                    "met_corr_rec",
                    "wrem::compute_met_from_recoil(recoil_corr_rec_para, recoil_corr_rec_perp, met_lep_pt, met_lep_phi, v_gen_pt, v_gen_phi)",
                )
                self.df = self.df.Define("met_corr_rec_pt", "met_corr_rec[0]")
                self.df = self.df.Define("met_corr_rec_phi", "met_corr_rec[1]")
                self.df = self.df.Define(
                    "met_corr_rec_x", "met_corr_rec_pt*cos(met_corr_rec_phi)"
                )
                self.df = self.df.Define(
                    "met_corr_rec_y", "met_corr_rec_pt*sin(met_corr_rec_phi)"
                )

                # self.df = self.df.Define("recoil_corr", self.recoilHelper, ["v_gen_pt", "recoil_corr_xy_para_gen", "recoil_corr_xy_perp_gen"])
                # self.df = self.df.Define("recoil_corr_rec_para", "recoil_corr.ut_para_corr(0)")
                # self.df = self.df.Define("recoil_corr_rec_perp", "recoil_corr.ut_perp_corr(0)")
                # self.df = self.df.Define("recoil_corr_rec_para_qt", "recoil_corr_rec_para - v_gen_pt")

                # self.df = self.df.Define("met_corr_rec", "wrem::compute_met_from_recoil(recoil_corr_rec_para, recoil_corr_rec_perp, lep_corr_pt, lep_corr_phi, v_gen_pt, v_gen_phi)")
                # self.df = self.df.Define("met_corr_rec_pt", "met_corr_rec[0]")
                # self.df = self.df.Define("met_corr_rec_phi", "met_corr_rec[1]")

            else:
                if self.recoilHelper != None:
                    self.recoil_calib_cols = {
                        "pt": "v_pt",
                        "ut_para": "recoil_corr_xy_para_qt",
                        "ut_perp": "recoil_corr_xy_perp",
                        "ut_para_corr": "recoil_corr_rec_para_qt",
                        "ut_perp_corr": "recoil_corr_rec_perp",
                    }
                    self.df = self.df.Define(
                        "recoil_corr",
                        self.recoilHelper,
                        ["v_pt", "recoil_corr_xy_para_qt", "recoil_corr_xy_perp"],
                    )
                    self.df = self.df.Define(
                        "recoil_corr_rec_para_qt", "recoil_corr.ut_para_corr(0)"
                    )
                    self.df = self.df.Define(
                        "recoil_corr_rec_perp", "recoil_corr.ut_perp_corr(0)"
                    )
                else:
                    self.df = self.df.Alias(
                        "recoil_corr_rec_para_qt", "recoil_corr_xy_para_qt"
                    )
                    self.df = self.df.Alias(
                        "recoil_corr_rec_perp", "recoil_corr_xy_perp"
                    )
                self.df = self.df.Define(
                    "recoil_corr_rec_para", "recoil_corr_rec_para_qt - v_pt"
                )

                self.df = self.df.Define(
                    "met_corr_rec",
                    "wrem::compute_met_from_recoil(recoil_corr_rec_para, recoil_corr_rec_perp, lep_corr_pt, lep_corr_phi, v_pt, v_phi)",
                )
                self.df = self.df.Define("met_corr_rec_pt", "met_corr_rec[0]")
                self.df = self.df.Define("met_corr_rec_phi", "met_corr_rec[1]")
                self.df = self.df.Define(
                    "met_corr_rec_x", "met_corr_rec_pt*cos(met_corr_rec_phi)"
                )
                self.df = self.df.Define(
                    "met_corr_rec_y", "met_corr_rec_pt*sin(met_corr_rec_phi)"
                )

        else:
            self.df = self.df.Alias("recoil_corr_rec_para", "recoil_corr_xy_para")
            self.df = self.df.Alias("recoil_corr_rec_perp", "recoil_corr_xy_perp")
            self.df = self.df.Alias("recoil_corr_rec_para_qt", "recoil_corr_xy_para_qt")
            self.df = self.df.Alias("met_corr_rec_pt", "met_corr_xy_pt")
            self.df = self.df.Alias("met_corr_rec_phi", "met_corr_xy_phi")
            self.df = self.df.Alias("met_corr_rec_x", "met_corr_xy_x")
            self.df = self.df.Alias("met_corr_rec_y", "met_corr_xy_y")

        self.df = self.df.Alias("MET_corr_rec_pt", "met_corr_rec_pt")
        self.df = self.df.Alias("MET_corr_rec_phi", "met_corr_rec_phi")

        self.recoil_vars_plots_Z("corr_rec")
        self.recoil_vars_plots_Z(
            "corr_rec", suffix="qtrw", nominal_weight="nominal_weight_vptrw_mc_data"
        )

        if not self.storeHists:
            return

    def apply_recoil_W(self):

        if self.dataset.name in self.datasets_to_apply:

            # old stuff
            """
            self.df = self.df.Define("recoil_corr_xy_gen_old", f"wrem::recoilComponentsGen(met_corr_xy_pt, met_corr_xy_phi, lep_corr_pt, lep_corr_phi, v_gen_phi)")
            self.df = self.df.Define("qT_gen", "ptVgen") # pre-fsr defines should be loaded
            self.df = self.df.Define("recoil_corr_xy_para_gen_old", "recoil_corr_xy_gen_old[1] + v_gen_pt")
            self.df = self.df.Define("recoil_corr_xy_para_qT_gen_old", "recoil_corr_xy_gen_old[1]")
            self.df = self.df.Define("recoil_corr_xy_perp_gen_old", "recoil_corr_xy_gen_old[2]")

            self.df = self.df.Define("recoil_corr_old", self.recoilHelper, ["v_gen_pt", "recoil_corr_xy_para_gen_old", "recoil_corr_xy_perp_gen_old"])
            self.df = self.df.Define("recoil_corr_rec_para_gen_old", "recoil_corr_old.ut_para_corr(0)")
            self.df = self.df.Define("recoil_corr_rec_perp_gen_old", "recoil_corr_old.ut_perp_corr(0)")
            self.df = self.df.Define("recoil_corr_rec_para_qt_gen_old", "recoil_corr_rec_para_gen_old - v_gen_pt")

            self.df = self.df.Define("MET_corr_rec_old", f"wrem::METCorrectionGen(recoil_corr_rec_para_qt_gen_old, recoil_corr_rec_perp_gen_old, lep_corr_pt, lep_corr_phi, v_gen_phi) ")
            self.df = self.df.Define("MET_corr_rec_pt_old", "MET_corr_rec_old[0]")
            self.df = self.df.Define("MET_corr_rec_phi_old", "MET_corr_rec_old[1]")
            """

            if self.recoilHelper != None:
                # The calibration is derived from Z events and has no statistics above
                # ~150 GeV, where the model extrapolates (the response correction runs
                # away and the resolution collapses). Optionally evaluate it at a capped
                # boson pt, keeping the true one for the decomposition and for the MET.
                if self.qt_max is not None:
                    self.df = self.df.Define(
                        "v_gen_pt_recoil",
                        f"std::min<double>(v_gen_pt, {self.qt_max})",
                    )
                else:
                    self.df = self.df.Alias("v_gen_pt_recoil", "v_gen_pt")
                self.recoil_calib_cols = {
                    "pt": "v_gen_pt_recoil",
                    "ut_para": "recoil_corr_xy_para_qt_gen",
                    "ut_perp": "recoil_corr_xy_perp_gen",
                    "ut_para_corr": "recoil_corr_rec_para_qt_gen",
                    "ut_perp_corr": "recoil_corr_rec_perp_gen",
                }
                self.df = self.df.Define(
                    "recoil_corr",
                    self.recoilHelper,
                    [
                        "v_gen_pt_recoil",
                        "recoil_corr_xy_para_qt_gen",
                        "recoil_corr_xy_perp_gen",
                    ],
                )
                self.df = self.df.Define(
                    "recoil_corr_rec_para_qt_gen", "recoil_corr.ut_para_corr(0)"
                )
                self.df = self.df.Define(
                    "recoil_corr_rec_perp_gen", "recoil_corr.ut_perp_corr(0)"
                )
            else:
                self.df = self.df.Alias(
                    "recoil_corr_rec_para_qt_gen", "recoil_corr_xy_para_qt_gen"
                )
                self.df = self.df.Alias(
                    "recoil_corr_rec_perp_gen", "recoil_corr_xy_perp_gen"
                )
            self.df = self.df.Define(
                "recoil_corr_rec_para_gen", "recoil_corr_rec_para_qt_gen - v_gen_pt"
            )

            self.df = self.df.Define(
                "met_corr_rec",
                "wrem::compute_met_from_recoil(recoil_corr_rec_para_gen, recoil_corr_rec_perp_gen, met_lep_pt, met_lep_phi, v_gen_pt, v_gen_phi)",
            )
            self.df = self.df.Define("met_corr_rec_pt", "met_corr_rec[0]")
            self.df = self.df.Define("met_corr_rec_phi", "met_corr_rec[1]")

            # self.df = self.df.Define("met_corr_rec_phi", "cout << v_gen_pt << ' ' << recoil_corr_xy_para_qt_gen << ' ' << recoil_corr_rec_para_qt_gen  << ' ' << recoil_corr_xy_perp_gen << ' ' << recoil_corr_rec_perp_gen << ' ' << met_corr_xy_pt << ' ' << met_corr_rec_pt << ' ' << met_corr_xy_phi << ' ' << met_corr_rec_phi_ << endl; return met_corr_rec_phi_;")

            self.df = self.df.Define(
                "met_corr_rec_x", "met_corr_rec_pt*cos(met_corr_rec_phi)"
            )
            self.df = self.df.Define(
                "met_corr_rec_y", "met_corr_rec_pt*sin(met_corr_rec_phi)"
            )

            if self.qt_max is not None and self.recoilHelper != None:
                # the same calibration evaluated at the uncapped boson pt, stored as the
                # systematic variation that covers the extrapolation. It differs from the
                # capped evaluation only above qt_max, so the helper reuses that one
                # below, and it needs no uncertainty weights.
                self.recoilHelperQtExtrap = ROOT.wrem.RecoilCalibrationQtExtrapHelper[
                    self.nstat
                ](self.recoilHelper, self.qt_max)
                self.df = self.df.Define(
                    "recoil_corr_qt_extrap",
                    self.recoilHelperQtExtrap,
                    [
                        "v_gen_pt",
                        "recoil_corr_xy_para_qt_gen",
                        "recoil_corr_xy_perp_gen",
                        "recoil_corr",
                    ],
                )
                self.df = self.df.Define(
                    "recoil_corr_rec_para_gen_qt_extrap",
                    "recoil_corr_qt_extrap.ut_para_corr(0) - v_gen_pt",
                )
                self.df = self.df.Define(
                    "recoil_corr_rec_perp_gen_qt_extrap",
                    "recoil_corr_qt_extrap.ut_perp_corr(0)",
                )
                self.df = self.df.Define(
                    "met_corr_rec_qt_extrap",
                    "wrem::compute_met_from_recoil(recoil_corr_rec_para_gen_qt_extrap, recoil_corr_rec_perp_gen_qt_extrap, met_lep_pt, met_lep_phi, v_gen_pt, v_gen_phi)",
                )
                self.df = self.df.Define(
                    "met_corr_rec_qt_extrap_pt", "met_corr_rec_qt_extrap[0]"
                )
                self.df = self.df.Define(
                    "met_corr_rec_qt_extrap_phi", "met_corr_rec_qt_extrap[1]"
                )

        else:
            self.df = self.df.Alias("met_corr_rec_pt", "met_corr_xy_pt")
            self.df = self.df.Alias("met_corr_rec_phi", "met_corr_xy_phi")
            self.df = self.df.Alias("met_corr_rec_x", "met_corr_xy_x")
            self.df = self.df.Alias("met_corr_rec_y", "met_corr_xy_y")

        self.df = self.df.Alias("MET_corr_rec_pt", "met_corr_rec_pt")
        self.df = self.df.Alias("MET_corr_rec_phi", "met_corr_rec_phi")

        if self.qt_max is not None:
            # no variation for the processes without a recoil calibration
            if not self.df.HasColumn("met_corr_rec_qt_extrap_pt"):
                self.df = self.df.Alias("met_corr_rec_qt_extrap_pt", "met_corr_rec_pt")
                self.df = self.df.Alias(
                    "met_corr_rec_qt_extrap_phi", "met_corr_rec_phi"
                )
            self.df = self.df.Alias(
                "MET_corr_rec_qtExtrap_pt", "met_corr_rec_qt_extrap_pt"
            )
            self.df = self.df.Alias(
                "MET_corr_rec_qtExtrap_phi", "met_corr_rec_qt_extrap_phi"
            )

        self.recoil_vars_plots_W("uncorr")
        self.recoil_vars_plots_W("corr_lep")
        self.recoil_vars_plots_W("corr_xy")
        self.recoil_vars_plots_W(
            "corr_xy", suffix="qtrw", nominal_weight="nominal_weight_vptrw_mc_data"
        )
        self.recoil_vars_plots_W("corr_rec")
        self.recoil_vars_plots_W(
            "corr_rec", suffix="qtrw", nominal_weight="nominal_weight_vptrw_mc_data"
        )

    def add_recoil_unc_Z(
        self,
        df,
        results,
        dataset,
        cols,
        axes,
        hName,
        storage_type=hist.storage.Double(),
    ):
        if not dataset.name in self.datasets_to_apply:
            return df

        axes = axes if isinstance(axes, list) else [axes]
        cols = cols if isinstance(cols, list) else [cols]

        results.append(
            df.HistoBoost(
                f"{hName}_recoil_stat",
                axes,
                cols + [self.recoil_unc_stat_weights_with_nom],
                tensor_axes=[self.recoil_var_ax_stat],
                storage=storage_type,
            )
        )
        if self.nsyst > 0:
            results.append(
                df.HistoBoost(
                    f"{hName}_recoil_syst",
                    axes,
                    cols + [self.recoil_unc_syst_weights_with_nom],
                    tensor_axes=[self.recoil_var_ax_syst],
                    storage=storage_type,
                )
            )
        return df

    def add_recoil_unc_W(
        self,
        df,
        results,
        dataset,
        cols,
        axes,
        hName,
        add_fakerate_cols=False,
        col_mt_orig="transverseMass",
        col_mt_target="transverseMass",
        storage_type=hist.storage.Double(),
    ):
        if not dataset.name in self.datasets_to_apply:
            return df

        axes = axes if isinstance(axes, list) else [axes]
        cols = cols if isinstance(cols, list) else [cols]

        if add_fakerate_cols and self.axes_fakerate:
            if "mt" in [
                ax.name for ax in axes
            ]:  # remove "mt" from axes_fakerate in case mT is in cols/axes
                idx = [ax.name for ax in self.axes_fakerate].index("mt")
                cols_fakerate = self.cols_fakerate[:idx] + self.cols_fakerate[idx + 1 :]
                axes_fakerate = self.axes_fakerate[:idx] + self.axes_fakerate[idx + 1 :]
            else:
                cols_fakerate = [
                    col_mt_target if x == col_mt_orig else x for x in self.cols_fakerate
                ]  # replace transverseMass with correct one
                axes_fakerate = self.axes_fakerate
            axes_ = axes + axes_fakerate
            cols_ = cols + cols_fakerate
        else:
            axes_ = axes
            cols_ = cols

        self.results.append(
            df.HistoBoost(
                f"{hName}_recoil_stat",
                axes_,
                cols_ + [self.recoil_unc_stat_weights_with_nom],
                tensor_axes=[self.recoil_var_ax_stat],
                storage=storage_type,
            )
        )
        if self.nsyst > 0:
            self.results.append(
                df.HistoBoost(
                    f"{hName}_recoil_syst",
                    axes_,
                    cols_ + [self.recoil_unc_syst_weights_with_nom],
                    tensor_axes=[self.recoil_var_ax_syst],
                    storage=storage_type,
                )
            )
        return df

    def setup_recoil_syst(self):
        """
        Weights of the systematic variations of the calibration, evaluated at the boson pt and the
        recoil components the calibration is applied to. They are stored along a category axis with
        the names of the nuisance parameters, variations ending in Up and Down are paired.
        """
        recoil_systs = []
        for name, (helper, inputs) in self.recoil_systs.items():
            col = f"recoil_syst_{name}"
            self.df = self.df.Define(
                col, helper, [self.recoil_calib_cols[i] for i in inputs]
            )
            recoil_systs.append(col)
        self.nsyst = len(recoil_systs)

        if self.nsyst > 0:
            self.recoil_unc_syst_weights_with_nom = "recoil_unc_syst_weights_with_nom"
            self.df = self.df.Define(
                self.recoil_unc_syst_weights_with_nom,
                f"wrem::concatWeights<{self.nsyst}>(nominal_weight, {', '.join(recoil_systs)})",
            )
            self.recoil_var_ax_syst = hist.axis.StrCategory(
                [f"recoil_calibration_{name}" for name in self.recoil_systs.keys()],
                name="recoil_unc",
            )

    def setup_recoil_Z_unc(self):
        if not self.dataset.name in self.datasets_to_apply:
            return

        hNames, cols, axes = [], [], []
        if self.storeHists:
            hNames = [
                "recoil_corr_rec_para_qt",
                "recoil_corr_rec_para",
                "recoil_corr_rec_perp",
                "recoil_corr_rec_magn",
                "met_corr_rec_pt",
                "mt_corr_rec",
            ]
            cols = hNames
            axes = [
                self.axis_recoil_para_qt,
                self.axis_recoil_para,
                self.axis_recoil_perp,
                self.axis_recoil_magn,
                self.axis_MET_pt,
                self.axis_mt,
            ]

        # statistical uncertainties
        self.df = self.df.Define("recoil_unc_stat_weights", "recoil_corr.unc_weights")
        self.recoil_unc_stat_weights_with_nom = "recoil_unc_stat_weights_with_nom"
        self.df = self.df.Define(
            self.recoil_unc_stat_weights_with_nom,
            "auto res = recoil_unc_stat_weights; res = nominal_weight*res; return res;",
        )
        self.recoil_var_ax_stat = hist.axis.Integer(
            0, self.nstat, name="recoil_unc", underflow=False, overflow=False
        )

        # systematic uncertainties
        self.setup_recoil_syst()

        # reco-gen differences
        """
        self.df = self.df.Define("recoil_pdf_data_para_w_pert", self.recoil_pdf_data_para, ["v_gen_pt", "recoil_corr_xy_para"])
        self.df = self.df.Define("recoil_pdf_data_para_w_nom", self.recoil_pdf_data_para, ["v_pt", "recoil_corr_xy_para"])
        self.df = self.df.Define("recoil_pdf_data_para_w", "recoil_pdf_data_para_w_pert/recoil_pdf_data_para_w_nom")

        self.df = self.df.Define("recoil_pdf_data_perp_w_pert", self.recoil_pdf_data_perp, ["v_gen_pt", "recoil_corr_xy_perp"])
        self.df = self.df.Define("recoil_pdf_data_perp_w_nom", self.recoil_pdf_data_perp, ["v_pt", "recoil_corr_xy_perp"])
        self.df = self.df.Define("recoil_pdf_data_perp_w", "recoil_pdf_data_perp_w_pert/recoil_pdf_data_perp_w_nom")

        self.df = self.df.Define("recoil_pdf_mc_para_w_pert", self.recoil_pdf_mc_para, ["v_gen_pt", "recoil_corr_xy_para"])
        self.df = self.df.Define("recoil_pdf_mc_para_w_nom", self.recoil_pdf_mc_para, ["v_pt", "recoil_corr_xy_para"])
        self.df = self.df.Define("recoil_pdf_mc_para_w", "recoil_pdf_mc_para_w_pert/recoil_pdf_mc_para_w_nom")

        self.df = self.df.Define("recoil_pdf_mc_perp_w_pert", self.recoil_pdf_mc_perp, ["v_gen_pt", "recoil_corr_xy_perp"])
        self.df = self.df.Define("recoil_pdf_mc_perp_w_nom", self.recoil_pdf_mc_perp, ["v_pt", "recoil_corr_xy_perp"])
        self.df = self.df.Define("recoil_pdf_mc_perp_w", "recoil_pdf_mc_perp_w_pert/recoil_pdf_mc_perp_w_nom")

        self.df = self.df.Define("recoil_pdf_tot", "recoil_pdf_mc_perp_w*recoil_pdf_mc_para_w*recoil_pdf_data_perp_w*recoil_pdf_data_para_w")
        recoil_systs.append("recoil_pdf_tot")
        """

        if self.nsyst > 0:
            for hName, col, ax in zip(hNames, cols, axes):
                self.df = self.add_recoil_unc_Z(
                    self.df, self.results, self.dataset, col, ax, hName
                )

    def setup_recoil_W_unc(self):
        if not self.dataset.name in self.datasets_to_apply:
            return

        hNames, cols, axes = [], [], []
        if self.storeHists:
            hNames = ["met_corr_rec_pt", "mt_corr_rec", "recoil_corr_rec_magn"]
            cols = hNames
            axes = [self.axis_MET_pt, self.axis_mt, self.axis_recoil_magn]

        # statistical uncertainties
        self.df = self.df.Define("recoil_unc_stat_weights", "recoil_corr.unc_weights")
        self.recoil_unc_stat_weights_with_nom = "recoil_unc_stat_weights_with_nom"
        self.df = self.df.Define(
            self.recoil_unc_stat_weights_with_nom,
            "auto res = recoil_unc_stat_weights; res = nominal_weight*res; return res;",
        )
        self.recoil_var_ax_stat = hist.axis.Integer(
            0, self.nstat, name="recoil_unc", underflow=False, overflow=False
        )

        # systematic uncertainties
        self.setup_recoil_syst()

        for hName, col, ax in zip(hNames, cols, axes):
            self.df = self.add_recoil_unc_W(
                self.df,
                self.results,
                self.dataset,
                col,
                ax,
                hName,
                col_mt_orig="transverseMass",
                col_mt_target="mt_corr_rec",
                add_fakerate_cols=True,
            )
