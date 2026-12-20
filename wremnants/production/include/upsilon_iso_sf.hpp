#ifndef WREMNANTS_UPSILON_ISO_SF_H
#define WREMNANTS_UPSILON_ISO_SF_H

#include "defines.hpp"
#include <algorithm>
#include <boost/histogram/axis.hpp>
#include <cmath>
#include <eigen3/unsupported/Eigen/CXX11/Tensor>
#include <memory>

namespace wrem {

template <typename HIST_SF> class upsilon_iso_sf_helper {
public:
  // HIST_SF axes: (eta or abseta, pt, passIso[0=fail,1=pass], var[0=nom,
  // 1+2k=down, 2+2k=up])
  upsilon_iso_sf_helper(HIST_SF &&sf_hist)
      : sf_hist_(std::make_shared<const HIST_SF>(std::move(sf_hist))),
        use_abs_eta_(sf_hist_->template axis<0>().bin(0).lower() >= 0.0) {}

  double operator()(float pt, float eta, bool pass_iso) const {
    const double eta_lookup = use_abs_eta_ ? std::abs(static_cast<double>(eta))
                                           : static_cast<double>(eta);
    const int eta_idx = clamped_index<0>(eta_lookup);
    const int pt_idx = clamped_index<1>(pt);
    const int iso_idx = pass_iso ? 1 : 0;
    return sf_hist_->at(eta_idx, pt_idx, iso_idx, 0);
  }

  template <int Axis> int clamped_index(double x) const {
    const auto &ax = sf_hist_->template axis<Axis>();
    const int idx = ax.index(x);
    return std::clamp(idx, 0, static_cast<int>(ax.size()) - 1);
  }

  const std::shared_ptr<const HIST_SF> &hist_ptr() const { return sf_hist_; }
  bool use_abs_eta() const { return use_abs_eta_; }

private:
  std::shared_ptr<const HIST_SF> sf_hist_;
  bool use_abs_eta_;
};

template <int NEigen, typename HIST_SF> class upsilon_iso_sf_syst_helper {
public:
  using tensor_t = Eigen::TensorFixedSize<double, Eigen::Sizes<NEigen, 2>>;

  upsilon_iso_sf_syst_helper(const upsilon_iso_sf_helper<HIST_SF> &nom_helper)
      : sf_hist_(nom_helper.hist_ptr()),
        use_abs_eta_(nom_helper.use_abs_eta()) {}

  upsilon_iso_sf_syst_helper(HIST_SF &&sf_hist)
      : sf_hist_(std::make_shared<const HIST_SF>(std::move(sf_hist))),
        use_abs_eta_(sf_hist_->template axis<0>().bin(0).lower() >= 0.0) {}

  tensor_t operator()(float pt, float eta, bool pass_iso,
                      double nominal_weight = 1.0) const {
    const double eta_lookup = use_abs_eta_ ? std::abs(static_cast<double>(eta))
                                           : static_cast<double>(eta);
    const int eta_idx = clamped_index<0>(eta_lookup);
    const int pt_idx = clamped_index<1>(pt);
    const int iso_idx = pass_iso ? 1 : 0;
    const double nom = sf_hist_->at(eta_idx, pt_idx, iso_idx, 0);
    const double inv_nom = (nom > 0.0) ? (nominal_weight / nom) : 0.0;

    tensor_t res;
    for (int k = 0; k < NEigen; ++k) {
      const double sf_down = sf_hist_->at(eta_idx, pt_idx, iso_idx, 1 + 2 * k);
      const double sf_up = sf_hist_->at(eta_idx, pt_idx, iso_idx, 2 + 2 * k);
      res(k, 0) = sf_down * inv_nom;
      res(k, 1) = sf_up * inv_nom;
    }
    return res;
  }

private:
  template <int Axis> int clamped_index(double x) const {
    const auto &ax = sf_hist_->template axis<Axis>();
    const int idx = ax.index(x);
    return std::clamp(idx, 0, static_cast<int>(ax.size()) - 1);
  }

  std::shared_ptr<const HIST_SF> sf_hist_;
  bool use_abs_eta_;
};

// Zero out Z-pole isolation systematic variations on Upsilon when the
// Upsilon-specific isolation SF and its eigenvector variations are applied.
template <typename TensorT>
TensorT fill_constant_weight_tensor(const TensorT &t, double nominal_weight) {
  TensorT out = t;
  out.setConstant(nominal_weight);
  return out;
}

template <typename TensorT>
TensorT zero_iso_slice_eff_syst(const TensorT &t, double nominal_weight) {
  TensorT out = t;
  if constexpr (TensorT::Dimensions::count == 2) {
    if (out.dimension(0) == 5) {
      for (Eigen::Index j = 0; j < out.dimension(1); ++j) {
        out(4, j) = nominal_weight;
      }
    }
  }
  return out;
}

} // namespace wrem

#endif
