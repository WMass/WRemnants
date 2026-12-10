#ifndef WREMNANTS_MUON_RESPONSE_FOLDING_H
#define WREMNANTS_MUON_RESPONSE_FOLDING_H

#include <ROOT/RVec.hxx>
#include <algorithm>
#include <array>
#include <cmath>
#include <eigen3/unsupported/Eigen/CXX11/Tensor>
#include <memory>
#include <stdexcept>
#include <vector>

#include "muon_response_quantile_splines.hpp"

// Templates of muon momentum variations folded with the response model:
// instead of a weight for the reconstructed-pT bin the muon landed in, every
// selected muon contributes to every reconstructed-pT bin its expected change,
// computed from the response density of its generated kinematics.

namespace wrem {

// position of the (first) entry selected by `single` among the entries
// selected by `sel`, -1 if it is not selected by `sel`
template <typename S, typename T>
int position_in_selection(const S &single, const T &sel) {
  int pos = 0;
  for (std::size_t i = 0; i < single.size() && i < sel.size(); ++i) {
    if (single[i])
      return sel[i] ? pos : -1;
    if (sel[i])
      ++pos;
  }
  return -1;
}

// whether a selected muon contributes to the folded templates: matched to a
// generated muon of the same charge, finite kinematics, modelled cell
inline bool folding_contributes(const QuantileSplineResponse &response,
                                const float recEta, const int recCharge,
                                const bool matched, const float genPt,
                                const float genEta, const int genCharge) {
  return matched && recCharge == genCharge && genPt > 0. &&
         std::isfinite(genPt) && std::isfinite(genEta) &&
         std::isfinite(recEta) &&
         response.modelled(response.eta_bin(genEta), genCharge > 0 ? 1 : 0);
}

// folding_contributes as a column functor, sharing the model
class FoldedQuantileSplineSelection {
public:
  explicit FoldedQuantileSplineSelection(
      std::shared_ptr<const QuantileSplineResponse> response)
      : response_(std::move(response)) {}

  bool operator()(const float recEta, const int recCharge, const bool matched,
                  const float genPt, const float genEta,
                  const int genCharge) const {
    return folding_contributes(*response_, recEta, recCharge, matched, genPt,
                               genEta, genCharge);
  }

private:
  std::shared_ptr<const QuantileSplineResponse> response_;
};

// Folded resolution variation templates from the quantile-spline response.
//
// For a muon of generated momentum p_gen, the response at reconstructed
// transverse momentum x is q(x) = p_gen / (x cosh eta_reco); the bin edges
// e_0 < ... < e_N of the reconstructed-pT axis map to q_j = q(e_j). Smearing
// q with the variance D(q) = delta_k(pT(q)) q^2 (delta_k = sigma^2_var,k -
// sigma^2_nom of the relative curvature, from sigmasq_variation of the
// resolution helper) changes the density by 1/2 (D f)'', so the probability
// of bin b changes by
//   dP(b, k) = E(b, k) - E(b + 1, k),   E(j, k) = 1/2 [D' f + D f'](q_j),
// with D' = q (2 delta - pT delta') at pT = e_j. This is the integral of
// f (w - 1) over the bin, w the exact first-order point weight of
// SmearingUncertaintyHelperParametrized. The model (generated pt, eta bin of
// the generated eta, charge, class mixture) is that of
// QuantileSplineDifferentialWeightsHelper.
//
// With ipw = true the contribution is divided by the probability of the
// reconstructed pT to fall inside the axis range, P_window = F(q_0) - F(q_N),
// floored at pwindow_floor: muons are only selected inside the range, so each
// selected muon stands for 1 / P_window muons of the same generated
// kinematics. All other reconstructed quantities are taken at their realised
// values.
//
// The output is (pT bin, component): components k < NVar are
// weight * dP(b, k) [/ P_window], component NVar is the folded nominal
// weight * P_b [/ P_window], P_b = F(q_b) - F(q_{b+1}). Muons for which
// folding_contributes is false get zeros.
template <std::size_t NPt, std::size_t NVar, typename RESOLUTION>
class FoldedQuantileSplineResolutionHelper {
public:
  using out_tensor_t =
      Eigen::TensorFixedSize<double, Eigen::Sizes<NPt, NVar + 1>>;

  FoldedQuantileSplineResolutionHelper(
      const QuantileSplineDifferentialWeightsHelper &response,
      const RESOLUTION &resolution, const std::vector<double> &pt_edges,
      const bool ipw, const double pwindow_floor)
      : response_(response.response_ptr()),
        resolution_(std::make_shared<const RESOLUTION>(resolution)),
        pt_edges_(pt_edges), ipw_(ipw), pwindow_floor_(pwindow_floor) {
    if (pt_edges_.size() != NPt + 1 ||
        !std::is_sorted(pt_edges_.begin(), pt_edges_.end()) ||
        !(pt_edges_.front() > 0.)) {
      throw std::runtime_error(
          "FoldedQuantileSplineResolutionHelper: inconsistent pt edges");
    }
  }

  out_tensor_t operator()(const float recEta, const int recCharge,
                          const bool matched, const float genPt,
                          const float genEta, const int genCharge,
                          const double weight) const {
    out_tensor_t res;
    res.setZero();
    if (!folding_contributes(*response_, recEta, recCharge, matched, genPt,
                             genEta, genCharge)) {
      return res;
    }
    auto model = response_->muon(genPt, response_->eta_bin(genEta),
                                 genCharge > 0 ? 1 : 0);
    const double pgen = double(genPt) * std::cosh(double(genEta));
    const double coshreco = std::cosh(double(recEta));

    // E(j, k); q decreases along the edges
    std::array<std::array<double, NVar>, NPt + 1> edge;
    std::array<double, NPt + 1> cdf;
    for (std::size_t j = 0; j <= NPt; ++j) {
      const double pt = pt_edges_[j];
      const double q = pgen / (pt * coshreco);
      const auto v = model(q);
      cdf[j] = v.F;
      if (v.f == 0. && v.fp == 0.) {
        edge[j].fill(0.);
        continue;
      }
      const auto delta = resolution_->sigmasq_variation(pt, recEta);
      for (std::size_t k = 0; k < NVar; ++k) {
        const double d = delta[0](k);
        const double D = d * q * q;
        const double Dp = q * (2. * d - pt * delta[1](k));
        edge[j][k] = 0.5 * (Dp * v.f + D * v.fp);
      }
    }

    double scale = weight;
    if (ipw_) {
      scale /= std::max(cdf[0] - cdf[NPt], pwindow_floor_);
    }
    for (std::size_t b = 0; b < NPt; ++b) {
      for (std::size_t k = 0; k < NVar; ++k) {
        res(b, k) = scale * (edge[b][k] - edge[b + 1][k]);
      }
      res(b, NVar) = scale * (cdf[b] - cdf[b + 1]);
    }
    return res;
  }

  // the muons that contribute, as a column functor
  FoldedQuantileSplineSelection selection() const {
    return FoldedQuantileSplineSelection(response_);
  }

private:
  std::shared_ptr<const QuantileSplineResponse> response_;
  std::shared_ptr<const RESOLUTION> resolution_;
  std::vector<double> pt_edges_;
  bool ipw_;
  double pwindow_floor_;
};

} // namespace wrem

#endif
