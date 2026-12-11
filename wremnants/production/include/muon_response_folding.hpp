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
//
// For a muon of generated momentum p_gen, the response at reconstructed
// transverse momentum x is q(x) = p_gen / (x cosh eta_reco); the bin edges
// e_0 < ... < e_N of the reconstructed-pT axis map to q_j = q(e_j), which
// decrease with j. FoldedResponseEdgesHelper evaluates the response model of
// the muon (generated pt, eta bin of the generated eta, charge, class mixture,
// as QuantileSplineDifferentialWeightsHelper) once at all edges; the helpers
// of the folded nominal and of the variation families use these values.
//
// Each muon enters with scale = weight / max(P_window, pwindow_floor), with
// P_window = F(q_0) - F(q_N) the probability of its reconstructed pT to fall
// inside the axis range (inverse-probability weight: muons are only selected
// inside the range; scale = weight with ipw = false). All other
// reconstructed quantities are taken at their realised values.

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

// the response of one muon at the edges of the reconstructed-pT axis
template <std::size_t NPt> struct FoldedResponseEdges {
  bool contributes = false;
  double scale = 0.;  // weight / max(P_window, floor)
  float recEta = 0.f; // reconstructed eta and charge
  int recCharge = 0;
  double qopgen = 0.; // generated charge / p
  std::array<double, NPt + 1> q{};
  std::array<double, NPt + 1> F{};
  std::array<double, NPt + 1> f{};
  std::array<double, NPt + 1> fp{};
};

template <std::size_t NPt> class FoldedResponseEdgesHelper {
public:
  using out_t = FoldedResponseEdges<NPt>;

  FoldedResponseEdgesHelper(
      const QuantileSplineDifferentialWeightsHelper &response,
      const std::vector<double> &pt_edges, const bool ipw,
      const double pwindow_floor)
      : response_(response.response_ptr()), pt_edges_(pt_edges), ipw_(ipw),
        pwindow_floor_(pwindow_floor) {
    if (pt_edges_.size() != NPt + 1 ||
        !std::is_sorted(pt_edges_.begin(), pt_edges_.end()) ||
        !(pt_edges_.front() > 0.)) {
      throw std::runtime_error(
          "FoldedResponseEdgesHelper: inconsistent pt edges");
    }
  }

  out_t operator()(const float recEta, const int recCharge, const bool matched,
                   const float genPt, const float genEta, const int genCharge,
                   const double weight) const {
    out_t res;
    if (!folding_contributes(*response_, recEta, recCharge, matched, genPt,
                             genEta, genCharge)) {
      return res;
    }
    res.contributes = true;
    res.recEta = recEta;
    res.recCharge = recCharge;
    auto model = response_->muon(genPt, response_->eta_bin(genEta),
                                 genCharge > 0 ? 1 : 0);
    const double pgen = double(genPt) * std::cosh(double(genEta));
    res.qopgen = genCharge / pgen;
    const double coshreco = std::cosh(double(recEta));
    for (std::size_t j = 0; j <= NPt; ++j) {
      const double q = pgen / (pt_edges_[j] * coshreco);
      const auto v = model(q);
      res.q[j] = q;
      res.F[j] = v.F;
      res.f[j] = v.f;
      res.fp[j] = v.fp;
    }
    res.scale = weight;
    if (ipw_) {
      res.scale /= std::max(res.F[0] - res.F[NPt], pwindow_floor_);
    }
    return res;
  }

  const std::vector<double> &pt_edges() const { return pt_edges_; }

private:
  std::shared_ptr<const QuantileSplineResponse> response_;
  std::vector<double> pt_edges_;
  bool ipw_;
  double pwindow_floor_;
};

// the contribution flag of a muon, for its realised yield
template <std::size_t NPt>
bool folded_contributes(const FoldedResponseEdges<NPt> &edges) {
  return edges.contributes;
}

// folded nominal: scale * P_b, P_b = F(q_b) - F(q_{b+1})
template <std::size_t NPt> class FoldedNominalHelper {
public:
  using out_tensor_t = Eigen::TensorFixedSize<double, Eigen::Sizes<NPt>>;

  out_tensor_t operator()(const FoldedResponseEdges<NPt> &edges) const {
    out_tensor_t res;
    for (std::size_t b = 0; b < NPt; ++b) {
      res(b) = edges.scale * (edges.F[b] - edges.F[b + 1]);
    }
    return res;
  }
};

// Folded resolution variations. Smearing q with the variance
// D(q) = delta_k(pT(q)) q^2 (delta_k = sigma^2_var,k - sigma^2_nom of the
// relative curvature, from sigmasq_variation of the resolution helper) changes
// the density by 1/2 (D f)'', so the probability of bin b changes by
//   dP(b, k) = E(b, k) - E(b + 1, k),   E(j, k) = 1/2 [D' f + D f'](q_j),
// with D' = q (2 delta - pT delta') at pT = e_j: the integral of f (w - 1)
// over the bin, w the exact first-order point weight of
// SmearingUncertaintyHelperParametrized. Output (pT bin, variation):
// scale * dP(b, k).
template <std::size_t NPt, std::size_t NVar, typename RESOLUTION>
class FoldedResolutionHelper {
public:
  using out_tensor_t = Eigen::TensorFixedSize<double, Eigen::Sizes<NPt, NVar>>;

  FoldedResolutionHelper(const RESOLUTION &resolution,
                         const std::vector<double> &pt_edges)
      : resolution_(std::make_shared<const RESOLUTION>(resolution)),
        pt_edges_(pt_edges) {
    if (pt_edges_.size() != NPt + 1) {
      throw std::runtime_error("FoldedResolutionHelper: inconsistent pt edges");
    }
  }

  out_tensor_t operator()(const FoldedResponseEdges<NPt> &edges) const {
    out_tensor_t res;
    res.setZero();
    if (!edges.contributes) {
      return res;
    }
    std::array<std::array<double, NVar>, NPt + 1> E;
    for (std::size_t j = 0; j <= NPt; ++j) {
      const double f = edges.f[j];
      const double fp = edges.fp[j];
      if (f == 0. && fp == 0.) {
        E[j].fill(0.);
        continue;
      }
      const double pt = pt_edges_[j];
      const double q = edges.q[j];
      const auto delta = resolution_->sigmasq_variation(pt, edges.recEta);
      for (std::size_t k = 0; k < NVar; ++k) {
        const double d = delta[0](k);
        const double D = d * q * q;
        const double Dp = q * (2. * d - pt * delta[1](k));
        E[j][k] = 0.5 * (Dp * f + D * fp);
      }
    }
    for (std::size_t b = 0; b < NPt; ++b) {
      for (std::size_t k = 0; k < NVar; ++k) {
        res(b, k) = edges.scale * (E[b][k] - E[b + 1][k]);
      }
    }
    return res;
  }

private:
  std::shared_ptr<const RESOLUTION> resolution_;
  std::vector<double> pt_edges_;
};

// Folded scale variations of a J/psi-style scale helper
// (JpsiCorrectionsUncHelperSplines). Shifting the reconstructed curvature by
// delta_qop, i.e. q by dq = delta_qop / qop_gen, changes the density by
// -(dq f)', so the probability of bin b changes by
//   dP(b, k) = (dq_k f)(q_{b+1}) - (dq_k f)(q_b),
// with dq_k at edge j from qop_shifts of the scale helper for a muon
// reconstructed at pT = e_j: the integral of f (w - 1) over the bin, w the
// first-order point weight of the scale helper including its Jacobian term.
// Output (pT bin, variation) of the up direction, scale * dP(b, k); the down
// direction is its mirror image.
template <std::size_t NPt, typename SCALE> class FoldedScaleHelper {
public:
  static constexpr std::size_t nUnc = SCALE::nUnc;
  using out_tensor_t = Eigen::TensorFixedSize<double, Eigen::Sizes<NPt, nUnc>>;

  FoldedScaleHelper(const SCALE &scale, const std::vector<double> &pt_edges)
      : scale_(std::make_shared<const SCALE>(scale)),
        pt_edges_(pt_edges.begin(), pt_edges.end()) {
    if (pt_edges_.size() != NPt + 1) {
      throw std::runtime_error("FoldedScaleHelper: inconsistent pt edges");
    }
  }

  out_tensor_t operator()(const FoldedResponseEdges<NPt> &edges) const {
    out_tensor_t res;
    res.setZero();
    if (!edges.contributes) {
      return res;
    }
    // delta_qop at the edges, then (dq f)
    std::array<double, (NPt + 1) * nUnc> G;
    scale_->qop_shifts(pt_edges_.data(), NPt + 1, edges.recEta, edges.recCharge,
                       G.data(), nullptr);
    for (std::size_t j = 0; j <= NPt; ++j) {
      const double c = edges.f[j] / edges.qopgen;
      for (std::size_t k = 0; k < nUnc; ++k) {
        G[j * nUnc + k] *= c;
      }
    }
    for (std::size_t b = 0; b < NPt; ++b) {
      for (std::size_t k = 0; k < nUnc; ++k) {
        res(b, k) = edges.scale * (G[(b + 1) * nUnc + k] - G[b * nUnc + k]);
      }
    }
    return res;
  }

private:
  std::shared_ptr<const SCALE> scale_;
  std::vector<float> pt_edges_;
};

} // namespace wrem

#endif
