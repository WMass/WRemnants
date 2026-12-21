#include <ROOT/RVec.hxx>
#include <chrono>
#include <cmath>
#include <eigen3/unsupported/Eigen/CXX11/Tensor>
#include <iostream>
#include <thread>
#include <vector>

#include "defines.hpp"
#include "recoil_native.hpp"
#include "utils.hpp"

// from narf
#include "tfliteutils.hpp"

namespace wrem {

using ROOT::VecOps::RVec;

class METXYCorrectionHelper {

public:
  using c_t = std::vector<double>;

  METXYCorrectionHelper(const c_t &coeff_x_, const c_t &coeff_y_,
                        const int &npv_min_, const int &npv_max_) {
    coeff_x = coeff_x_;
    coeff_y = coeff_y_;
    npv_min = npv_min_;
    npv_max = npv_max_;
  }

  Vec_d operator()(const double &met_pt, const double &met_phi,
                   const int &npv) {

    double delta;
    double pUx = met_pt * cos(met_phi);
    double pUy = met_pt * sin(met_phi);

    Vec_d res(2, 0);
    res[0] = hypot(pUx, pUy);
    res[1] = atan2(pUy, pUx);

    if (npv >= npv_max or npv <= npv_min) {
      return res;
    }

    // x
    delta = 0;
    for (int k = 0; k < coeff_x.size(); k++)
      delta += coeff_x.at(k) * std::pow(npv, k);
    if (std::abs(delta) > deltaMax)
      delta = 0;
    pUx -= delta;

    // y
    delta = 0;
    for (int k = 0; k < coeff_y.size(); k++)
      delta += coeff_y.at(k) * std::pow(npv, k);
    if (std::abs(delta) > deltaMax)
      delta = 0;
    pUy -= delta;

    res[0] = hypot(pUx, pUy); // preserves the MET magnitude??
    res[1] = atan2(pUy, pUx);
    return res;
  }

private:
  c_t coeff_x;
  c_t coeff_y;
  int npv_min;
  int npv_max;
  double deltaMax = 10; // protection for high/nonphysical corrections
};

class VPTReweightHelper {

public:
  VPTReweightHelper(const std::vector<double> &bins_,
                    const std::vector<double> &weights_, const double pt_min_,
                    const double pt_max_) {
    bins = bins_;
    weights = weights_;
    pt_min = pt_min_;
    pt_max = pt_max_;
  }

  double operator()(const double &pt) {
    if (pt > pt_max or pt < pt_min) {
      return 1.;
    }
    int idx = bins.size() - 2;
    for (unsigned int i = 0; i < bins.size() - 1; i++) {
      if (pt >= bins.at(i) and pt < bins.at(i + 1)) {
        idx = i;
        break;
      }
    }
    return weights.at(idx);
  }

private:
  std::vector<double> bins;
  std::vector<double> weights;
  double pt_min;
  double pt_max;
};

class ResponseCorrector {

public:
  ResponseCorrector(const std::string &filename, const std::string &func_name)
      : helper_(std::make_shared<narf::tflite_helper>(
            filename, func_name, ROOT::GetThreadPoolSize())) {}

  double operator()(const double &pt) {

    Eigen::TensorFixedSize<double, Eigen::Sizes<>> pt_tensor;
    Eigen::TensorFixedSize<double, Eigen::Sizes<>> pt_corr_tensor;
    pt_tensor(0) = pt;

    auto const inputs = std::tie(pt_tensor);
    auto outputs = std::tie(pt_corr_tensor);
    (*helper_)(inputs, outputs);
    return pt_corr_tensor(0);
  }

private:
  std::shared_ptr<narf::tflite_helper> helper_;
  double ut_max;
  double ut_min;
};

template <size_t N_UNC> class RecoilCalibrationHelper {

public:
  struct scalar_tensor {
    using out_tensor_t = Eigen::TensorFixedSize<double, Eigen::Sizes<N_UNC>>;
    using out_scalar_t = Eigen::TensorFixedSize<double, Eigen::Sizes<>>;

    out_scalar_t ut_para_corr;
    out_scalar_t ut_perp_corr;
    out_tensor_t unc_weights;
  };

  using out_t = scalar_tensor;

  RecoilCalibrationHelper(const std::string &filename,
                          const std::string &func_name, bool do_unc_)
      : do_unc(do_unc_) {
    auto native = std::make_shared<NativeRecoilTransform>();
    if (native->load(filename, func_name) && native->nstat() == N_UNC) {
      native_ = std::move(native);
    } else {
      helper_ = std::make_shared<narf::tflite_helper>(
          filename, func_name, ROOT::GetThreadPoolSize());
      helper_no_unc_ = std::make_shared<narf::tflite_helper>(
          filename, func_name + "_no_unc", ROOT::GetThreadPoolSize());
    }
  }

  out_t operator()(const double &pt, const double &ut_para,
                   const double &ut_perp) {

    out_t ret;
    if (native_) {
      if (do_unc) {
        native_->evaluate_with_unc(pt, ut_para, ut_perp, ret.ut_para_corr(0),
                                   ret.ut_perp_corr(0),
                                   ret.unc_weights.data());
      } else {
        native_->evaluate_no_unc(pt, ut_para, ut_perp, ret.ut_para_corr(0),
                                 ret.ut_perp_corr(0));
        ret.unc_weights.setConstant(1.);
      }
    } else {
      Eigen::TensorFixedSize<double, Eigen::Sizes<>> pt_tensor;
      Eigen::TensorFixedSize<double, Eigen::Sizes<>> ut_para_tensor;
      Eigen::TensorFixedSize<double, Eigen::Sizes<>> ut_perp_tensor;
      pt_tensor(0) = pt;
      ut_para_tensor(0) = ut_para;
      ut_perp_tensor(0) = ut_perp;

      auto const inputs = std::tie(pt_tensor, ut_para_tensor, ut_perp_tensor);
      if (do_unc) {
        auto outputs =
            std::tie(ret.ut_para_corr, ret.ut_perp_corr, ret.unc_weights);
        (*helper_)(inputs, outputs);
      } else {
        auto outputs = std::tie(ret.ut_para_corr, ret.ut_perp_corr);
        (*helper_no_unc_)(inputs, outputs);
        ret.unc_weights.setConstant(1.);
      }
    }

    ret.unc_weights = wrem::clip_tensor(ret.unc_weights, 10.);

    for (int k = 0; k < N_UNC; k++) {
      // if(ret.unc_weights[k] < 0.99999 or ret.unc_weights[k] > 1.00001)
      if (std::isnan(ret.unc_weights[k]) or std::isinf(ret.unc_weights[k])) {
        std::cout << k << " INF/NAN " << std::isnan(ret.unc_weights[k]) << " "
                  << std::isinf(ret.unc_weights[k]) << "  " << pt << " "
                  << ut_para << " " << ut_perp << std::endl;
      }
    }
    return ret;
  }

  // The calibrated recoil only, from the model function without the
  // uncertainty weights (which are set to 1).
  out_t corrected(const double &pt, const double &ut_para,
                  const double &ut_perp) {

    out_t ret;
    if (native_) {
      native_->evaluate_no_unc(pt, ut_para, ut_perp, ret.ut_para_corr(0),
                               ret.ut_perp_corr(0));
      ret.unc_weights.setConstant(1.);
      return ret;
    }
    Eigen::TensorFixedSize<double, Eigen::Sizes<>> pt_tensor;
    Eigen::TensorFixedSize<double, Eigen::Sizes<>> ut_para_tensor;
    Eigen::TensorFixedSize<double, Eigen::Sizes<>> ut_perp_tensor;
    pt_tensor(0) = pt;
    ut_para_tensor(0) = ut_para;
    ut_perp_tensor(0) = ut_perp;

    auto const inputs = std::tie(pt_tensor, ut_para_tensor, ut_perp_tensor);
    auto outputs = std::tie(ret.ut_para_corr, ret.ut_perp_corr);
    (*helper_no_unc_)(inputs, outputs);
    ret.unc_weights.setConstant(1.);
    return ret;
  }

private:
  std::shared_ptr<NativeRecoilTransform> native_;
  std::shared_ptr<narf::tflite_helper> helper_;
  std::shared_ptr<narf::tflite_helper> helper_no_unc_;
  bool do_unc;
};

// The calibration at the uncapped boson pt, for the variation that covers the
// extrapolation beyond --recoilQtMax. Up to qt_max the capped evaluation has
// the same inputs, so it is reused; above it the model is evaluated without the
// uncertainty weights, which the variation does not use (about ten times
// cheaper). Copies of the calibration helper share its models.
template <size_t N_UNC> class RecoilCalibrationQtExtrapHelper {

public:
  using out_t = typename RecoilCalibrationHelper<N_UNC>::out_t;

  RecoilCalibrationQtExtrapHelper(const RecoilCalibrationHelper<N_UNC> &helper,
                                  const double qt_max)
      : helper_(helper), qt_max_(qt_max) {}

  out_t operator()(const double &pt, const double &ut_para,
                   const double &ut_perp, const out_t &capped) {
    if (pt <= qt_max_) {
      return capped;
    }
    return helper_.corrected(pt, ut_para, ut_perp);
  }

private:
  RecoilCalibrationHelper<N_UNC> helper_;
  double qt_max_;
};

class RecoilCalibrationUncertaintyHelper {

public:
  RecoilCalibrationUncertaintyHelper(const std::string &filename,
                                     const std::string &func_name) {
    auto native = std::make_shared<NativeRecoilPdf>();
    if (native->load(filename, func_name)) {
      native_ = std::move(native);
    } else {
      helper_ = std::make_shared<narf::tflite_helper>(
          filename, func_name, ROOT::GetThreadPoolSize());
    }
  }

  double operator()(const double &pt, const double &ut) {
    if (native_) {
      double val = native_->evaluate(pt, ut);
      return std::clamp(val, -10., 10.);
    }
    Eigen::TensorFixedSize<double, Eigen::Sizes<>> pt_tensor;
    Eigen::TensorFixedSize<double, Eigen::Sizes<>> ut_tensor;
    pt_tensor(0) = pt;
    ut_tensor(0) = ut;

    Eigen::TensorFixedSize<double, Eigen::Sizes<>> ret;
    auto const inputs = std::tie(pt_tensor, ut_tensor);
    auto outputs = std::tie(ret);
    (*helper_)(inputs, outputs);
    ret = wrem::clip_tensor(ret, 10.);
    return ret(0);
  }

private:
  std::shared_ptr<NativeRecoilPdf> native_;
  std::shared_ptr<narf::tflite_helper> helper_;
};

// weight of a systematic variation of the calibration, evaluated from the
// boson pt and the recoil component before (ut) and after (ut_corr) it
class RecoilCalibrationSystematicHelper {

public:
  RecoilCalibrationSystematicHelper(const std::string &filename,
                                    const std::string &func_name) {
    auto native = std::make_shared<NativeRecoilSystematic>();
    if (native->load(filename, func_name)) {
      native_ = std::move(native);
    } else {
      helper_ = std::make_shared<narf::tflite_helper>(
          filename, func_name, ROOT::GetThreadPoolSize());
    }
  }

  double operator()(const double &pt, const double &ut, const double &ut_corr) {
    if (native_) {
      double val = native_->evaluate(pt, ut, ut_corr);
      return std::clamp(val, -10., 10.);
    }
    Eigen::TensorFixedSize<double, Eigen::Sizes<>> pt_tensor;
    Eigen::TensorFixedSize<double, Eigen::Sizes<>> ut_tensor;
    Eigen::TensorFixedSize<double, Eigen::Sizes<>> ut_corr_tensor;
    pt_tensor(0) = pt;
    ut_tensor(0) = ut;
    ut_corr_tensor(0) = ut_corr;

    Eigen::TensorFixedSize<double, Eigen::Sizes<>> ret;
    auto const inputs = std::tie(pt_tensor, ut_tensor, ut_corr_tensor);
    auto outputs = std::tie(ret);
    (*helper_)(inputs, outputs);
    ret = wrem::clip_tensor(ret, 10.);
    return ret(0);
  }

private:
  std::shared_ptr<NativeRecoilSystematic> native_;
  std::shared_ptr<narf::tflite_helper> helper_;
};

} // namespace wrem
