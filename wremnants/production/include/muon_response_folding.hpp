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

// Generalized on-the-fly folding of muon momentum variations with the
// quantile-spline response model.
//
// Instead of weighting only the single bin a muon landed in, every matched
// muon is varied along its 1D transverse-momentum trajectory x = pT_reco
// (q(x) = p_gen / (x cosh eta_reco)) inside its selection acceptance window
// [x_lo, x_hi], keeping all independent event quantities fixed.
//
// Any reconstructed observable that depends on x (in W: pt, mt at fixed
// hadronic recoil u_T, relIso = I_abs / x, passMT, passIso; in Z: mll, ptll,
// yll, absYll, and single-muon pt) induces a finite sorted list of crossing
// points where the trajectory enters or leaves a histogram bin. On each
// elementary sub-interval [x_j, x_{j+1}] the event belongs to a single bin
// (determined at x_mid = (x_j + x_{j+1})/2), and its exact probability and
// first-order scale/resolution variations are total derivatives evaluated
// solely at the interval endpoints:
//   nominal:    P_j      = F(q_j) - F(q_{j+1})
//   scale:      dP_{j,k} = (dq_k f)(q_{j+1}) - (dq_k f)(q_j)
//   resolution: dP_{j,k} = E_{j,k} - E_{j+1,k},  E = 1/2 [D' f + D f']
//
// Only active sub-intervals (where the muon response has non-zero support)
// are emitted as RVec columns, which HistoBoost fills directly into the
// nominal histogram layout without zero-padding. In dilepton events, both
// matched legs are folded in 1D (holding the partner leg at its realised
// 4-momentum) and concatenated, which is exact to first order.

namespace wrem {

constexpr double kMuonMass = 0.1056583745;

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

// Active contiguous intervals along one matched muon leg's 1D x = pT_reco
// trajectory. There are n = x.size() - 1 intervals [x[j], x[j+1]].
struct FoldedLegIntervals {
  double scale = 0.;  // weight / max(P_window, floor)
  float recEta = 0.f; // reconstructed eta and charge of the varied leg
  int recCharge = 0;
  double qopgen = 0.; // generated charge / p of the varied leg
  std::vector<double> x;
  std::vector<double> q;
  std::vector<double> F;
  std::vector<double> f;
  std::vector<double> fp;
};

// Complete folded trajectory of one event (1 leg in W, up to 2 legs in Z).
// `obs[a]` holds the concatenated midpoint observable values for dependent
// axis `a`, aligned with the intervals of `legs`.
struct FoldedTrajectory {
  int n_contributing = 0;
  std::vector<FoldedLegIntervals> legs;
  std::vector<ROOT::VecOps::RVec<double>> obs;
};

// Realised weight of the contributing leg(s) of an event:
// 1 * nominal_weight for a matched W muon; 2 * nominal_weight when both Z legs
// contribute (1 * nominal_weight when only one does). Matches the sum of
// FoldedNominalHelper over the trajectory so E[M] = F per bin.
inline double folded_matched_weight(const FoldedTrajectory &traj,
                                    const double nominal_weight) {
  return traj.n_contributing > 0 ? traj.n_contributing * nominal_weight : 0.;
}

// Midpoint observable column for dependent axis `idx`.
inline const ROOT::VecOps::RVec<double> &
folded_obs(const FoldedTrajectory &traj, const std::size_t idx) {
  return traj.obs[idx];
}

namespace folding_detail {

inline void sort_and_dedup(std::vector<double> &knots,
                           const double eps = 1e-9) {
  std::sort(knots.begin(), knots.end());
  std::size_t out = 0;
  for (std::size_t i = 0; i < knots.size(); ++i) {
    if (out == 0 || knots[i] - knots[out - 1] > eps) {
      knots[out++] = knots[i];
    }
  }
  knots.resize(out);
}

// Evaluate one leg on sorted `knots` (knots[0] = x_lo, knots.back() = x_hi),
// compute P_window on the full window, and trim leading/trailing inactive
// intervals where the response has zero support. Returns true if at least one
// active interval remains.
inline bool eval_leg_on_knots(const QuantileSplineResponse &response,
                              const std::vector<double> &knots,
                              const float recEta, const int recCharge,
                              const float genPt, const float genEta,
                              const int genCharge, const double weight,
                              const bool ipw, const double pwindow_floor,
                              FoldedLegIntervals &leg) {
  if (knots.size() < 2) {
    return false;
  }
  const int ieta = response.eta_bin(genEta);
  const int icharge = genCharge > 0 ? 1 : 0;
  auto model = response.muon(genPt, ieta, icharge);
  const double pgen = double(genPt) * std::cosh(double(genEta));
  const double coshreco = std::cosh(double(recEta));
  const std::size_t n = knots.size();

  std::vector<double> q(n), F(n), f(n), fp(n);
  for (std::size_t j = 0; j < n; ++j) {
    const double qj = pgen / (knots[j] * coshreco);
    const auto v = model(qj);
    q[j] = qj;
    F[j] = v.F;
    f[j] = v.f;
    fp[j] = v.fp;
  }

  const double pwin = F.front() - F.back();
  std::size_t first_active = n;
  std::size_t last_active = 0;
  for (std::size_t j = 0; j + 1 < n; ++j) {
    if ((F[j] - F[j + 1]) > 0. || f[j] > 0. || f[j + 1] > 0. || fp[j] != 0. ||
        fp[j + 1] != 0.) {
      if (first_active == n) {
        first_active = j;
      }
      last_active = j;
    }
  }
  if (first_active == n) {
    return false;
  }

  const std::size_t m = last_active - first_active + 2;
  leg.scale = ipw ? (weight / std::max(pwin, pwindow_floor)) : weight;
  leg.recEta = recEta;
  leg.recCharge = recCharge;
  leg.qopgen = genCharge / pgen;
  leg.x.assign(knots.begin() + first_active, knots.begin() + first_active + m);
  leg.q.assign(q.begin() + first_active, q.begin() + first_active + m);
  leg.F.assign(F.begin() + first_active, F.begin() + first_active + m);
  leg.f.assign(f.begin() + first_active, f.begin() + first_active + m);
  leg.fp.assign(fp.begin() + first_active, fp.begin() + first_active + m);
  return true;
}

// Transverse mass mT(x) at muon pT = x with fixed hadronic recoil (u_para,
// u_perp2) where u_T = -(MET + pT_mu) decomposed along the muon direction.
// Cancellation-free for all signs of (x + u_para).
inline double mt_fixed_recoil(const double x, const double u_para,
                              const double u_perp2) {
  const double d = x + u_para;
  const double met = std::sqrt(d * d + u_perp2);
  const double sum =
      (d >= 0.) ? (met + d) : (u_perp2 / std::max(met - d, 1e-30));
  return std::sqrt(std::max(0., 2. * x * sum));
}

// Exact inverse of mt_fixed_recoil(x, u_para, u_perp2) = c for c > 0.
// Strictly increasing in c with a unique positive root for every recoil vector.
inline double x_of_mt_fixed_recoil(const double c, const double u_para,
                                   const double u_perp2) {
  const double c2 = c * c;
  const double s = std::sqrt(u_para * u_para + u_perp2 + c2);
  if (u_para >= 0.) {
    return 0.5 * c2 / (s + u_para);
  }
  return 0.5 * c2 * (s - u_para) / (u_perp2 + c2);
}

// Dilepton kinematics for leg l (varying pT = x, fixed eta_l, phi_l) paired
// with fixed partner p (pt_p, eta_p, phi_p), exact with the muon mass m_mu.
struct DileptonLegKin {
  double pt_p = 0.;
  double eta_l = 0.;
  double eta_p = 0.;
  double cosdphi = 0.;
  double sindphi = 0.;
  double cosh_l = 0.;
  double sinh_l = 0.;
  double E_p = 0.;
  double pz_p = 0.;
  double b = 0.; // pt_p * (sinh_l * sinh_p + cosdphi)
  double A = 0.; // E_p^2 cosh_l^2 - b^2 > 0

  DileptonLegKin(const double eta_l_, const double phi_l_, const double pt_p_,
                 const double eta_p_, const double phi_p_)
      : pt_p(pt_p_), eta_l(eta_l_), eta_p(eta_p_) {
    const double dphi = phi_l_ - phi_p_;
    cosdphi = std::cos(dphi);
    sindphi = std::sin(dphi);
    cosh_l = std::cosh(eta_l);
    sinh_l = std::sinh(eta_l);
    const double cosh_p = std::cosh(eta_p);
    const double sinh_p = std::sinh(eta_p);
    const double p_p = pt_p * cosh_p;
    const double m2 = kMuonMass * kMuonMass;
    E_p = std::hypot(p_p, kMuonMass);
    pz_p = pt_p * sinh_p;
    b = pt_p * (sinh_l * sinh_p + cosdphi);
    // Cancellation-free E_p * cosh_l +- b:
    const double dE = m2 / (E_p + p_p);
    const double minus =
        pt_p * (std::cosh(eta_l - eta_p) - cosdphi) + dE * cosh_l;
    const double plus =
        pt_p * (std::cosh(eta_l + eta_p) + cosdphi) + dE * cosh_l;
    A = minus * plus;
  }

  double mll_at(const double x) const {
    const double m2 = kMuonMass * kMuonMass;
    const double E_l = std::hypot(x * cosh_l, kMuonMass);
    const double val = 2. * m2 + 2. * (E_l * E_p - b * x);
    return std::sqrt(std::max(0., val));
  }

  // Exact positive roots of mll_at(x) = c for c > 2 * m_mu, sorted ascending.
  // Returns 0, 1, or 2: for c > mll(0) there is a single positive root on the
  // rising branch; for b > 0 and mll_min < c <= mll(0) mll(x) dips below
  // mll(0) near x = 0 and crosses c twice.
  int x_of_mll_roots(const double c, double roots[2]) const {
    const double m2 = kMuonMass * kMuonMass;
    const double S = 0.5 * (c * c - 2. * m2);
    if (!(S > 0.) || !(A > 0.)) {
      return 0;
    }
    const double disc_inner = cosh_l * cosh_l * S * S - A * m2;
    if (!(disc_inner >= 0.)) {
      return 0;
    }
    const double root = E_p * std::sqrt(disc_inner);
    if (S > E_p * kMuonMass) {
      if (b >= 0.) {
        roots[0] = (S * b + root) / A;
      } else {
        const double num = S * S - E_p * E_p * m2;
        roots[0] = num / (root - S * b);
      }
      return 1;
    }
    if (!(b > 0.) || !(disc_inner > 0.)) {
      return 0;
    }
    const double sb = S * b;
    const double x_hi = (sb + root) / A;
    const double x_lo = (E_p * E_p * m2 - S * S) / (sb + root);
    if (x_lo > 0. && x_lo < x_hi) {
      roots[0] = x_lo;
      roots[1] = x_hi;
      return 2;
    }
    if (x_hi > 0.) {
      roots[0] = x_hi;
      return 1;
    }
    return 0;
  }

  // Exact upper positive root of mll_at(x) = c for c > 2 * m_mu; -1 if none.
  double x_of_mll(const double c) const {
    double roots[2];
    const int n = x_of_mll_roots(c, roots);
    return n > 0 ? roots[n - 1] : -1.;
  }

  double ptll_at(const double x) const {
    return std::sqrt(
        std::max(0., x * x + 2. * x * pt_p * cosdphi + pt_p * pt_p));
  }

  double yll_at(const double x) const {
    const double E_l = std::hypot(x * cosh_l, kMuonMass);
    const double pz_l = x * sinh_l;
    const double E = E_l + E_p;
    const double pz = pz_l + pz_p;
    const double plus = E + pz;
    const double minus = E - pz;
    if (!(plus > 0.) || !(minus > 0.)) {
      return 0.;
    }
    return 0.5 * std::log(plus / minus);
  }

  // Exact root of yll_at(x) = y_target inside (x_lo, x_hi), or -1 if none.
  double x_of_yll(const double y_target, const double x_lo,
                  const double x_hi) const {
    const double y_lo = yll_at(x_lo);
    const double y_hi = yll_at(x_hi);
    if (!((y_target > y_lo && y_target < y_hi) ||
          (y_target < y_lo && y_target > y_hi))) {
      return -1.;
    }
    // Exact massless formula as initial seed, safeguarded by bisection.
    double lo = x_lo;
    double hi = x_hi;
    const bool inc = y_hi > y_lo;
    double x = 0.5 * (lo + hi);
    const double denom = std::sinh(y_target - eta_l);
    if (std::abs(denom) > 1e-12) {
      const double x0 = pt_p * std::sinh(eta_p - y_target) / denom;
      if (x0 > lo && x0 < hi) {
        x = x0;
      }
    }
    for (int it = 0; it < 6; ++it) {
      const double E_l = std::hypot(x * cosh_l, kMuonMass);
      const double pz_l = x * sinh_l;
      const double E = E_l + E_p;
      const double pz = pz_l + pz_p;
      const double f = 0.5 * std::log((E + pz) / (E - pz)) - y_target;
      if (std::abs(f) < 1e-12) {
        break;
      }
      if ((f < 0.) == inc) {
        lo = x;
      } else {
        hi = x;
      }
      // d(yll)/dx = (E * dpz/dx - pz * dE/dx) / (E^2 - pz^2)
      const double dE = x * cosh_l * cosh_l / E_l;
      const double df = (E * sinh_l - pz * dE) / (E * E - pz * pz);
      double xn = (std::abs(df) > 1e-15) ? (x - f / df) : 0.5 * (lo + hi);
      if (!(xn > lo && xn < hi)) {
        xn = 0.5 * (lo + hi);
      }
      x = xn;
    }
    return x;
  }
};

} // namespace folding_detail

// ---------------------------------------------------------------------------
// W single-muon generalized trajectory helper
// ---------------------------------------------------------------------------
enum class FoldedWAxisKind : int {
  PT = 0,
  MT = 1,
  RELISO = 2,
  PASSMT = 3,
  PASSISO = 4,
};

class FoldedWTrajectoryHelper {
public:
  using out_t = FoldedTrajectory;

  FoldedWTrajectoryHelper(
      const QuantileSplineDifferentialWeightsHelper &response,
      const double pt_min, const double pt_max,
      const std::vector<int> &axis_kinds,
      const std::vector<std::vector<double>> &axis_edges, const double mtw_min,
      const double iso_thresh, const bool ipw, const double pwindow_floor,
      const bool mt_fixed_recoil = true)
      : response_(response.response_ptr()), pt_min_(pt_min), pt_max_(pt_max),
        axis_edges_(axis_edges), mtw_min_(mtw_min), iso_thresh_(iso_thresh),
        ipw_(ipw), pwindow_floor_(pwindow_floor),
        mt_fixed_recoil_(mt_fixed_recoil) {
    if (!(pt_min_ > 0.) || !(pt_max_ > pt_min_)) {
      throw std::runtime_error("FoldedWTrajectoryHelper: invalid pt window");
    }
    if (axis_kinds.size() != axis_edges_.size()) {
      throw std::runtime_error(
          "FoldedWTrajectoryHelper: axis_kinds / axis_edges size mismatch");
    }
    axis_kinds_.reserve(axis_kinds.size());
    for (int k : axis_kinds) {
      axis_kinds_.push_back(static_cast<FoldedWAxisKind>(k));
    }
  }

  out_t operator()(const float recPt, const float recEta, const float recPhi,
                   const int recCharge, const bool matched, const float genPt,
                   const float genEta, const int genCharge, const double metPt,
                   const double metPhi, const float relIso,
                   const double weight) const {
    out_t traj;
    traj.obs.resize(axis_kinds_.size());
    if (!folding_contributes(*response_, recEta, recCharge, matched, genPt,
                             genEta, genCharge) ||
        !(recPt > 0.) || !std::isfinite(recPt)) {
      return traj;
    }

    // Hadronic recoil components along the muon direction
    const double dphi = double(metPhi) - double(recPhi);
    const double u_para = -double(metPt) * std::cos(dphi) - double(recPt);
    const double u_perp = double(metPt) * std::sin(dphi);
    const double u_perp2 = u_perp * u_perp;
    const double mt0 =
        folding_detail::mt_fixed_recoil(double(recPt), u_para, u_perp2);
    const double i_abs = (std::isfinite(relIso) && relIso > 0.)
                             ? double(relIso) * double(recPt)
                             : 0.;

    std::vector<double> knots;
    knots.reserve(64);
    knots.push_back(pt_min_);
    knots.push_back(pt_max_);

    auto add_mt_crossing = [&](const double c) {
      if (!(c > 0.) || !std::isfinite(c))
        return;
      double xc = -1.;
      if (mt_fixed_recoil_) {
        xc = folding_detail::x_of_mt_fixed_recoil(c, u_para, u_perp2);
      } else if (mt0 > 0.) {
        xc = double(recPt) * (c / mt0) * (c / mt0);
      }
      if (xc > pt_min_ && xc < pt_max_) {
        knots.push_back(xc);
      }
    };
    auto add_iso_crossing = [&](const double tau) {
      if (!(tau > 0.) || !std::isfinite(tau) || !(i_abs > 0.))
        return;
      const double xc = i_abs / tau;
      if (xc > pt_min_ && xc < pt_max_) {
        knots.push_back(xc);
      }
    };

    for (std::size_t a = 0; a < axis_kinds_.size(); ++a) {
      switch (axis_kinds_[a]) {
      case FoldedWAxisKind::PT:
        for (double e : axis_edges_[a]) {
          if (e > pt_min_ && e < pt_max_)
            knots.push_back(e);
        }
        break;
      case FoldedWAxisKind::MT:
        for (double c : axis_edges_[a])
          add_mt_crossing(c);
        break;
      case FoldedWAxisKind::PASSMT:
        add_mt_crossing(mtw_min_);
        break;
      case FoldedWAxisKind::RELISO:
        for (double tau : axis_edges_[a])
          add_iso_crossing(tau);
        break;
      case FoldedWAxisKind::PASSISO:
        add_iso_crossing(iso_thresh_);
        break;
      }
    }
    folding_detail::sort_and_dedup(knots);

    FoldedLegIntervals leg;
    if (!folding_detail::eval_leg_on_knots(*response_, knots, recEta, recCharge,
                                           genPt, genEta, genCharge, weight,
                                           ipw_, pwindow_floor_, leg)) {
      return traj;
    }

    const std::size_t nint = leg.x.size() - 1;
    for (std::size_t a = 0; a < axis_kinds_.size(); ++a) {
      traj.obs[a].resize(nint);
    }
    for (std::size_t j = 0; j < nint; ++j) {
      const double xm = 0.5 * (leg.x[j] + leg.x[j + 1]);
      for (std::size_t a = 0; a < axis_kinds_.size(); ++a) {
        switch (axis_kinds_[a]) {
        case FoldedWAxisKind::PT:
          traj.obs[a][j] = xm;
          break;
        case FoldedWAxisKind::MT:
          traj.obs[a][j] =
              mt_fixed_recoil_
                  ? folding_detail::mt_fixed_recoil(xm, u_para, u_perp2)
                  : mt0 * std::sqrt(xm / double(recPt));
          break;
        case FoldedWAxisKind::PASSMT: {
          const double mtm =
              mt_fixed_recoil_
                  ? folding_detail::mt_fixed_recoil(xm, u_para, u_perp2)
                  : mt0 * std::sqrt(xm / double(recPt));
          traj.obs[a][j] = mtm >= mtw_min_ ? 1. : 0.;
          break;
        }
        case FoldedWAxisKind::RELISO:
          traj.obs[a][j] = i_abs / xm;
          break;
        case FoldedWAxisKind::PASSISO:
          traj.obs[a][j] = (i_abs / xm) < iso_thresh_ ? 1. : 0.;
          break;
        }
      }
    }
    traj.n_contributing = 1;
    traj.legs.push_back(std::move(leg));
    return traj;
  }

private:
  std::shared_ptr<const QuantileSplineResponse> response_;
  double pt_min_;
  double pt_max_;
  std::vector<FoldedWAxisKind> axis_kinds_;
  std::vector<std::vector<double>> axis_edges_;
  double mtw_min_;
  double iso_thresh_;
  bool ipw_;
  double pwindow_floor_;
  bool mt_fixed_recoil_;
};

// ---------------------------------------------------------------------------
// Z dilepton generalized trajectory helper (folds both legs in 1D)
// ---------------------------------------------------------------------------
enum class FoldedZAxisKind : int {
  MLL = 0,
  PTLL = 1,
  YLL = 2,
  ABSYLL = 3,
  PT_FIRST = 4,
  PT_SECOND = 5,
  PT_MINUS = 6,
  PT_PLUS = 7,
};

class FoldedZTrajectoryHelper {
public:
  using out_t = FoldedTrajectory;

  FoldedZTrajectoryHelper(
      const QuantileSplineDifferentialWeightsHelper &response,
      const double pt_min, const double pt_max, const double mass_min,
      const double mass_max, const std::vector<int> &axis_kinds,
      const std::vector<std::vector<double>> &axis_edges, const int iso_mode_1,
      const int iso_mode_2, const double iso_thresh, const bool ipw,
      const double pwindow_floor)
      : response_(response.response_ptr()), pt_min_(pt_min), pt_max_(pt_max),
        mass_min_(mass_min), mass_max_(mass_max), axis_edges_(axis_edges),
        iso_mode_{iso_mode_1, iso_mode_2}, iso_thresh_(iso_thresh), ipw_(ipw),
        pwindow_floor_(pwindow_floor) {
    if (!(pt_min_ > 0.) || !(pt_max_ > pt_min_)) {
      throw std::runtime_error("FoldedZTrajectoryHelper: invalid pt window");
    }
    if (!(mass_min_ > 0.) || !(mass_max_ > mass_min_)) {
      throw std::runtime_error("FoldedZTrajectoryHelper: invalid mass window");
    }
    if (axis_kinds.size() != axis_edges_.size()) {
      throw std::runtime_error(
          "FoldedZTrajectoryHelper: axis_kinds / axis_edges size mismatch");
    }
    axis_kinds_.reserve(axis_kinds.size());
    for (int k : axis_kinds) {
      axis_kinds_.push_back(static_cast<FoldedZAxisKind>(k));
    }
  }

  out_t operator()(const float recPt1, const float recEta1, const float recPhi1,
                   const int recCharge1, const float relIso1,
                   const bool matched1, const float genPt1, const float genEta1,
                   const int genCharge1, const float recPt2,
                   const float recEta2, const float recPhi2,
                   const int recCharge2, const float relIso2,
                   const bool matched2, const float genPt2, const float genEta2,
                   const int genCharge2, const double weight) const {
    out_t traj;
    traj.obs.resize(axis_kinds_.size());

    const float recPt[2] = {recPt1, recPt2};
    const float recEta[2] = {recEta1, recEta2};
    const float recPhi[2] = {recPhi1, recPhi2};
    const int recCharge[2] = {recCharge1, recCharge2};
    const float relIso[2] = {relIso1, relIso2};
    const bool matched[2] = {matched1, matched2};
    const float genPt[2] = {genPt1, genPt2};
    const float genEta[2] = {genEta1, genEta2};
    const int genCharge[2] = {genCharge1, genCharge2};

    std::vector<double> knots;
    knots.reserve(64);

    for (int l = 0; l < 2; ++l) {
      const int p = 1 - l;
      if (!folding_contributes(*response_, recEta[l], recCharge[l], matched[l],
                               genPt[l], genEta[l], genCharge[l]) ||
          !(recPt[l] > 0.) || !(recPt[p] > 0.) || !std::isfinite(recPt[l]) ||
          !std::isfinite(recPt[p]) || !std::isfinite(recEta[p])) {
        continue;
      }

      const folding_detail::DileptonLegKin kin(recEta[l], recPhi[l], recPt[p],
                                               recEta[p], recPhi[p]);

      double x_lo = pt_min_;
      double x_hi = pt_max_;
      double r_mhi[2];
      const int n_mhi = kin.x_of_mll_roots(mass_max_, r_mhi);
      if (n_mhi == 0) {
        if (kin.mll_at(0.5 * (x_lo + x_hi)) >= mass_max_) {
          continue;
        }
      } else if (n_mhi == 1) {
        x_hi = std::min(x_hi, r_mhi[0]);
      } else {
        x_lo = std::max(x_lo, r_mhi[0]);
        x_hi = std::min(x_hi, r_mhi[1]);
      }
      double r_mlo[2];
      const int n_mlo = kin.x_of_mll_roots(mass_min_, r_mlo);
      if (n_mlo == 1) {
        x_lo = std::max(x_lo, r_mlo[0]);
      } else if (n_mlo == 2) {
        if (r_mlo[0] <= x_lo) {
          x_lo = std::max(x_lo, r_mlo[1]);
        } else if (r_mlo[1] >= x_hi) {
          x_hi = std::min(x_hi, r_mlo[0]);
        } else if (double(recPt[l]) <= r_mlo[0]) {
          // Straddling the low-mass dip: keep the connected component of
          // mll >= mass_min_ containing recPt[l] (upper branch if inside dip).
          x_hi = std::min(x_hi, r_mlo[0]);
        } else {
          x_lo = std::max(x_lo, r_mlo[1]);
        }
      }
      if (iso_mode_[l] != 0 && iso_thresh_ > 0. && std::isfinite(relIso[l]) &&
          relIso[l] > 0.) {
        const double x_iso =
            (double(relIso[l]) * double(recPt[l])) / iso_thresh_;
        if (iso_mode_[l] > 0) {
          x_lo = std::max(x_lo, x_iso);
        } else {
          x_hi = std::min(x_hi, x_iso);
        }
      }
      if (!(x_lo < x_hi)) {
        continue;
      }

      knots.clear();
      knots.push_back(x_lo);
      knots.push_back(x_hi);

      for (std::size_t a = 0; a < axis_kinds_.size(); ++a) {
        switch (axis_kinds_[a]) {
        case FoldedZAxisKind::MLL:
          for (double c : axis_edges_[a]) {
            if (!(c > 2. * kMuonMass) || !std::isfinite(c))
              continue;
            double rc[2];
            const int nr = kin.x_of_mll_roots(c, rc);
            for (int r = 0; r < nr; ++r) {
              if (rc[r] > x_lo && rc[r] < x_hi)
                knots.push_back(rc[r]);
            }
          }
          break;
        case FoldedZAxisKind::PTLL: {
          const double b2 = kin.pt_p * kin.pt_p * kin.sindphi * kin.sindphi;
          const double center = -kin.pt_p * kin.cosdphi;
          for (double c : axis_edges_[a]) {
            if (!(c > 0.) || !std::isfinite(c))
              continue;
            const double disc = c * c - b2;
            if (disc > 0.) {
              const double r = std::sqrt(disc);
              if (center - r > x_lo && center - r < x_hi)
                knots.push_back(center - r);
              if (center + r > x_lo && center + r < x_hi)
                knots.push_back(center + r);
            }
          }
          break;
        }
        case FoldedZAxisKind::YLL:
          for (double y : axis_edges_[a]) {
            if (!std::isfinite(y))
              continue;
            const double xc = kin.x_of_yll(y, x_lo, x_hi);
            if (xc > x_lo && xc < x_hi)
              knots.push_back(xc);
          }
          break;
        case FoldedZAxisKind::ABSYLL:
          for (double y : axis_edges_[a]) {
            if (!(y >= 0.) || !std::isfinite(y))
              continue;
            const double x1 = kin.x_of_yll(y, x_lo, x_hi);
            if (x1 > x_lo && x1 < x_hi)
              knots.push_back(x1);
            if (y > 0.) {
              const double x2 = kin.x_of_yll(-y, x_lo, x_hi);
              if (x2 > x_lo && x2 < x_hi)
                knots.push_back(x2);
            }
          }
          break;
        case FoldedZAxisKind::PT_FIRST:
          if (l == 0) {
            for (double e : axis_edges_[a]) {
              if (e > x_lo && e < x_hi)
                knots.push_back(e);
            }
          }
          break;
        case FoldedZAxisKind::PT_SECOND:
          if (l == 1) {
            for (double e : axis_edges_[a]) {
              if (e > x_lo && e < x_hi)
                knots.push_back(e);
            }
          }
          break;
        case FoldedZAxisKind::PT_MINUS:
          if (recCharge[l] < 0) {
            for (double e : axis_edges_[a]) {
              if (e > x_lo && e < x_hi)
                knots.push_back(e);
            }
          }
          break;
        case FoldedZAxisKind::PT_PLUS:
          if (recCharge[l] > 0) {
            for (double e : axis_edges_[a]) {
              if (e > x_lo && e < x_hi)
                knots.push_back(e);
            }
          }
          break;
        }
      }
      folding_detail::sort_and_dedup(knots);

      FoldedLegIntervals leg;
      if (!folding_detail::eval_leg_on_knots(
              *response_, knots, recEta[l], recCharge[l], genPt[l], genEta[l],
              genCharge[l], weight, ipw_, pwindow_floor_, leg)) {
        continue;
      }

      const std::size_t nint = leg.x.size() - 1;
      for (std::size_t j = 0; j < nint; ++j) {
        const double xm = 0.5 * (leg.x[j] + leg.x[j + 1]);
        for (std::size_t a = 0; a < axis_kinds_.size(); ++a) {
          switch (axis_kinds_[a]) {
          case FoldedZAxisKind::MLL:
            traj.obs[a].push_back(kin.mll_at(xm));
            break;
          case FoldedZAxisKind::PTLL:
            traj.obs[a].push_back(kin.ptll_at(xm));
            break;
          case FoldedZAxisKind::YLL:
            traj.obs[a].push_back(kin.yll_at(xm));
            break;
          case FoldedZAxisKind::ABSYLL:
            traj.obs[a].push_back(std::fabs(kin.yll_at(xm)));
            break;
          case FoldedZAxisKind::PT_FIRST:
            traj.obs[a].push_back(l == 0 ? xm : double(recPt[p]));
            break;
          case FoldedZAxisKind::PT_SECOND:
            traj.obs[a].push_back(l == 1 ? xm : double(recPt[p]));
            break;
          case FoldedZAxisKind::PT_MINUS:
            traj.obs[a].push_back(recCharge[l] < 0 ? xm : double(recPt[p]));
            break;
          case FoldedZAxisKind::PT_PLUS:
            traj.obs[a].push_back(recCharge[l] > 0 ? xm : double(recPt[p]));
            break;
          }
        }
      }
      traj.n_contributing += 1;
      traj.legs.push_back(std::move(leg));
    }
    return traj;
  }

private:
  std::shared_ptr<const QuantileSplineResponse> response_;
  double pt_min_;
  double pt_max_;
  double mass_min_;
  double mass_max_;
  std::vector<FoldedZAxisKind> axis_kinds_;
  std::vector<std::vector<double>> axis_edges_;
  int iso_mode_[2];
  double iso_thresh_;
  bool ipw_;
  double pwindow_floor_;
};

// ---------------------------------------------------------------------------
// Generic variation evaluators on FoldedTrajectory (shared by W and Z)
// ---------------------------------------------------------------------------

// Folded nominal: scale * (F(q_j) - F(q_{j+1})) per active interval.
class FoldedNominalHelper {
public:
  using out_t = ROOT::VecOps::RVec<double>;

  out_t operator()(const FoldedTrajectory &traj) const {
    out_t res;
    std::size_t total = 0;
    for (const auto &leg : traj.legs)
      total += leg.x.size() - 1;
    res.reserve(total);
    for (const auto &leg : traj.legs) {
      const std::size_t nint = leg.x.size() - 1;
      for (std::size_t j = 0; j < nint; ++j) {
        res.push_back(leg.scale * (leg.F[j] - leg.F[j + 1]));
      }
    }
    return res;
  }
};

// Folded resolution variations on FoldedTrajectory:
//   dP(j, k) = scale * (E(j, k) - E(j + 1, k)),
//   E(e, k)  = 1/2 [D' f + D f'](q_e),
//   D = delta * q^2,  D' = q * (2 * delta - pt * delta').
template <std::size_t NVar, typename RESOLUTION> class FoldedResolutionHelper {
public:
  using elem_t = Eigen::TensorFixedSize<double, Eigen::Sizes<NVar>>;
  using out_t = ROOT::VecOps::RVec<elem_t>;

  explicit FoldedResolutionHelper(const RESOLUTION &resolution)
      : resolution_(std::make_shared<const RESOLUTION>(resolution)) {}

  out_t operator()(const FoldedTrajectory &traj) const {
    out_t res;
    std::size_t total = 0;
    for (const auto &leg : traj.legs)
      total += leg.x.size() - 1;
    res.resize(total);
    std::size_t out_idx = 0;
    std::vector<std::array<double, NVar>> E;
    for (const auto &leg : traj.legs) {
      const std::size_t ne = leg.x.size();
      E.resize(ne);
      for (std::size_t e = 0; e < ne; ++e) {
        const double f = leg.f[e];
        const double fp = leg.fp[e];
        if (f == 0. && fp == 0.) {
          E[e].fill(0.);
          continue;
        }
        const double pt = leg.x[e];
        const double q = leg.q[e];
        const auto delta = resolution_->sigmasq_variation(pt, leg.recEta);
        for (std::size_t k = 0; k < NVar; ++k) {
          const double d = delta[0](k);
          const double D = d * q * q;
          const double Dp = q * (2. * d - pt * delta[1](k));
          E[e][k] = 0.5 * (Dp * f + D * fp);
        }
      }
      for (std::size_t j = 0; j + 1 < ne; ++j, ++out_idx) {
        for (std::size_t k = 0; k < NVar; ++k) {
          res[out_idx](k) = leg.scale * (E[j][k] - E[j + 1][k]);
        }
      }
    }
    return res;
  }

private:
  std::shared_ptr<const RESOLUTION> resolution_;
};

// Folded scale variations on FoldedTrajectory:
//   dP(j, k) = scale * ((dq_k f)(q_{j+1}) - (dq_k f)(q_j))
// for the up direction; the down direction is its mirror image.
template <typename SCALE> class FoldedScaleHelper {
public:
  static constexpr std::size_t nUnc = SCALE::nUnc;
  using elem_t = Eigen::TensorFixedSize<double, Eigen::Sizes<nUnc>>;
  using out_t = ROOT::VecOps::RVec<elem_t>;

  explicit FoldedScaleHelper(const SCALE &scale)
      : scale_(std::make_shared<const SCALE>(scale)) {}

  out_t operator()(const FoldedTrajectory &traj) const {
    out_t res;
    std::size_t total = 0;
    for (const auto &leg : traj.legs)
      total += leg.x.size() - 1;
    res.resize(total);
    std::size_t out_idx = 0;
    std::vector<float> pt_f;
    std::vector<double> G;
    for (const auto &leg : traj.legs) {
      const std::size_t ne = leg.x.size();
      pt_f.resize(ne);
      for (std::size_t e = 0; e < ne; ++e)
        pt_f[e] = static_cast<float>(leg.x[e]);
      G.resize(ne * nUnc);
      scale_->qop_shifts(pt_f.data(), ne, leg.recEta, leg.recCharge, G.data(),
                         nullptr);
      for (std::size_t e = 0; e < ne; ++e) {
        const double c = leg.f[e] / leg.qopgen;
        for (std::size_t k = 0; k < nUnc; ++k) {
          G[e * nUnc + k] *= c;
        }
      }
      for (std::size_t j = 0; j + 1 < ne; ++j, ++out_idx) {
        for (std::size_t k = 0; k < nUnc; ++k) {
          res[out_idx](k) =
              leg.scale * (G[(j + 1) * nUnc + k] - G[j * nUnc + k]);
        }
      }
    }
    return res;
  }

private:
  std::shared_ptr<const SCALE> scale_;
};

} // namespace wrem

#endif
