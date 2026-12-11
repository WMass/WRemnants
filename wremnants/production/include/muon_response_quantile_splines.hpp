#ifndef WREMNANTS_MUON_RESPONSE_QUANTILE_SPLINES_H
#define WREMNANTS_MUON_RESPONSE_QUANTILE_SPLINES_H

#include <ROOT/RVec.hxx>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

// Muon momentum response from quantile splines.
//
// The response q = (q/p)_reco / (q/p)_gen of a muon of generated (pt, eta,
// charge) is described by its quantile function in Gaussianised coordinates,
// F(Q(t)) = Phi(t), so that the density and its derivatives are
//   f = phi(t) / Q'(t),   a = 1 / Q',
//   f'/f  = a' - t a,
//   f''/f = (t^2 - 1) a^2 - 3 t a a' + a'^2 + a a''.
// Per (pixel class, eta bin, charge) the quantile function is a reduced-rank
// tensor-product spline, continuous in the generated pt,
//   Q(t, pt) = m(pt) + sum_r u_r(pt) v_r(t),   v_r(0) = 0,
// with v_r quintic B-splines in t and m, u_r cubic B-splines in pt (r = 1:
// width, r > 1: changes of the shape with pt). Beyond the junctions Tj(pt),
// which follow the reach of the simulated muons, Q' continues as
// exp(kappa |t - Tj|), with kappa(pt) the slope of ln Q' over the last unit of
// t. Muons with and without pixel hits have separate models; the response of
// all muons is their mixture with the pixel-less fraction phi(pt) per
// (eta, charge).
//
// QuantileSplineDifferentialWeightsHelper returns, per muon, the pair
//   dweightdscale   = -f'/f / qop_gen
//   dweightdsigmasq = (q^2 f)'' / (2 f) / qop_gen^2
// i.e. the same quantities as SplinesDifferentialWeightsHelper, so that the
// scale and resolution weight helpers work with either. Muons outside the
// range of the model get the pair (0, 0).
//
// QuantileSplineNoPixelProbabilityHelper returns, per muon, the probability
// that it has no valid pixel hit given its generated kinematics and response,
// for the response-based pixel multiplicity weights.

namespace wrem {

// input of one pixel class: arrays over (eta bin, charge) in row-major order,
// as stored in the model file
struct QuantileSplineClassInput {
  int rank = 0;
  double margin = 0.;
  std::vector<double> pknots; // knots of the cubic pt splines
  std::vector<int> ok;        // [neta * 2]
  std::vector<int> nt;        // [neta * 2] number of knots in t
  std::vector<double> tknots; // [neta * 2 * ntmax]
  std::vector<double> V;      // [neta * 2 * ntmax * rank]
  std::vector<double> U;      // [neta * 2 * npt * rank]
  std::vector<double> M;      // [neta * 2 * npt]
  std::vector<double> T;      // [neta * 2 * 2] level range (lower, upper)
  std::vector<double> prange; // [neta * 2 * 2] pt range of the pt functions
  std::vector<double> Tcoef;  // [neta * 2 * 2 * npt] level reach (lower, upper)
};

namespace quantile_spline_detail {

constexpr int kDegT = 5;
constexpr int kDegP = 3;
constexpr int kNTail = 17;   // points over the last unit of t for kappa
constexpr double kTMax = 9.; // |t| beyond which the density is zero
constexpr double kInvSqrt2Pi = 0.3989422804014327;

// index i with knots[i] <= x < knots[i + 1], p <= i <= ncoef - 1
inline int find_span(const double *knots, const int ncoef, const int p,
                     const double x) {
  const int n = ncoef - 1;
  if (x >= knots[n + 1])
    return n;
  if (x <= knots[p])
    return p;
  int low = p;
  int high = n + 1;
  int mid = (low + high) / 2;
  while (x < knots[mid] || x >= knots[mid + 1]) {
    if (x < knots[mid])
      high = mid;
    else
      low = mid;
    mid = (low + high) / 2;
  }
  return mid;
}

// the p + 1 non-vanishing B-splines of degree p at x (Cox-de Boor)
inline void basis_funs(const double *knots, const int span, const int p,
                       const double x, double *N) {
  double left[kDegT + 1];
  double right[kDegT + 1];
  N[0] = 1.;
  for (int j = 1; j <= p; ++j) {
    left[j] = x - knots[span + 1 - j];
    right[j] = knots[span + j] - x;
    double saved = 0.;
    for (int r = 0; r < j; ++r) {
      const double temp = N[r] / (right[r + 1] + left[j - r]);
      N[r] = saved + right[r + 1] * temp;
      saved = left[j - r] * temp;
    }
    N[j] = saved;
  }
}

// spline with several columns of coefficients, coef[i * ncol + c]
struct Spline {
  int p = 0;
  int ncol = 1;
  std::vector<double> knots;
  std::vector<double> coef;

  int ncoef() const { return static_cast<int>(knots.size()) - p - 1; }

  // out[c] = sum_i coef[i, c] B_i(x)
  void eval(const double x, double *out) const {
    const int span = find_span(knots.data(), ncoef(), p, x);
    double N[kDegT + 1];
    basis_funs(knots.data(), span, p, x, N);
    for (int c = 0; c < ncol; ++c)
      out[c] = 0.;
    for (int j = 0; j <= p; ++j) {
      const double *row = &coef[(span - p + j) * ncol];
      for (int c = 0; c < ncol; ++c)
        out[c] += N[j] * row[c];
    }
  }

  // the derivative: degree p - 1, the knots without the first and the last
  Spline derivative() const {
    Spline d;
    d.p = p - 1;
    d.ncol = ncol;
    d.knots.assign(knots.begin() + 1, knots.end() - 1);
    const int n = ncoef();
    d.coef.assign(static_cast<std::size_t>(std::max(n - 1, 0)) * ncol, 0.);
    for (int i = 0; i + 1 < n; ++i) {
      const double dt = knots[i + p + 1] - knots[i + 1];
      for (int c = 0; c < ncol; ++c)
        d.coef[i * ncol + c] =
            dt > 0. ? p * (coef[(i + 1) * ncol + c] - coef[i * ncol + c]) / dt
                    : 0.;
    }
    return d;
  }
};

struct Cell {
  bool ok = false;
  std::array<Spline, 4> v; // v_r(t) and its first three derivatives
  Spline ptfun;            // columns: m, u_1 .. u_R, reach lower, reach upper
  double Tlo = 0.;
  double Thi = 0.;
  double plo = 0.;
  double phi = 0.;
};

struct ClassModel {
  int rank = 0;
  double margin = 0.;
  std::vector<Cell> cells; // [neta * 2]
};

// the pt dependent part of one cell at one pt
struct PtState {
  double m = 0.;
  double u[8] = {0., 0., 0., 0., 0., 0., 0., 0.};
  // tail of the upper (index 0) and of the lower (index 1) side
  double Tj[2] = {0., 0.};
  double q0[2] = {0., 0.};
  double q1[2] = {0., 0.};
  double kappa[2] = {0., 0.};
};

inline ClassModel make_class(const QuantileSplineClassInput &in,
                             const std::size_t neta) {
  if (in.rank < 1 || in.rank > 8)
    throw std::runtime_error("QuantileSplineResponse: rank out of range");
  const std::size_t ncell = neta * 2;
  const int R = in.rank;
  const int npt = static_cast<int>(in.pknots.size()) - kDegP - 1;
  // a spline of degree p needs at least p + 1 coefficients
  if (in.nt.size() != ncell || in.ok.size() != ncell || npt < kDegP + 1)
    throw std::runtime_error("QuantileSplineResponse: inconsistent input");
  const std::size_t ntmax = in.tknots.size() / ncell;
  if (in.tknots.size() != ncell * ntmax || in.V.size() != ncell * ntmax * R ||
      in.U.size() != ncell * npt * R || in.M.size() != ncell * npt ||
      in.T.size() != ncell * 2 || in.prange.size() != ncell * 2 ||
      in.Tcoef.size() != ncell * 2 * npt)
    throw std::runtime_error("QuantileSplineResponse: inconsistent input");

  ClassModel res;
  res.rank = R;
  res.margin = in.margin;
  res.cells.resize(ncell);
  for (std::size_t ic = 0; ic < ncell; ++ic) {
    Cell &cell = res.cells[ic];
    cell.ok = in.ok[ic] != 0;
    if (!cell.ok)
      continue;
    const int nt = in.nt[ic];
    const int nA = nt - kDegT - 1;
    if (nt > static_cast<int>(ntmax) || nA < kDegT + 1)
      throw std::runtime_error("QuantileSplineResponse: bad number of knots");
    Spline &v = cell.v[0];
    v.p = kDegT;
    v.ncol = R;
    v.knots.assign(in.tknots.begin() + ic * ntmax,
                   in.tknots.begin() + ic * ntmax + nt);
    v.coef.assign(in.V.begin() + ic * ntmax * R,
                  in.V.begin() + (ic * ntmax + nA) * R);
    for (int k = 1; k < 4; ++k)
      cell.v[k] = cell.v[k - 1].derivative();

    Spline &pf = cell.ptfun;
    pf.p = kDegP;
    pf.ncol = R + 3;
    pf.knots = in.pknots;
    pf.coef.resize(static_cast<std::size_t>(npt) * pf.ncol);
    for (int b = 0; b < npt; ++b) {
      double *row = &pf.coef[b * pf.ncol];
      row[0] = in.M[ic * npt + b];
      for (int r = 0; r < R; ++r)
        row[1 + r] = in.U[(ic * npt + b) * R + r];
      row[R + 1] = in.Tcoef[(ic * 2 + 0) * npt + b];
      row[R + 2] = in.Tcoef[(ic * 2 + 1) * npt + b];
    }
    cell.Tlo = in.T[ic * 2];
    cell.Thi = in.T[ic * 2 + 1];
    cell.plo = in.prange[ic * 2];
    cell.phi = in.prange[ic * 2 + 1];
  }
  return res;
}

// sum_r u_r v_r^(k)(t)
inline double contract(const Cell &cell, const PtState &st, const int rank,
                       const int k, const double t) {
  double val[8];
  cell.v[k].eval(t, val);
  double res = 0.;
  for (int r = 0; r < rank; ++r)
    res += st.u[r] * val[r];
  return res;
}

inline PtState pt_state(const ClassModel &cm, const Cell &cell,
                        const double kappa_max, const double pt) {
  PtState st;
  const int R = cm.rank;
  double vals[11];
  cell.ptfun.eval(std::clamp(pt, cell.plo, cell.phi), vals);
  st.m = vals[0];
  for (int r = 0; r < R; ++r)
    st.u[r] = vals[1 + r];
  // junctions: reach of the muons, within [1.5, T], minus the margin
  st.Tj[0] = std::clamp(vals[R + 2], 1.5, cell.Thi) - cm.margin;
  st.Tj[1] = -(std::clamp(vals[R + 1], 1.5, cell.Tlo) - cm.margin);
  // least-squares slope of ln Q' over the last unit of t before the junction
  const double umean = -0.5;
  double norm = 0.;
  for (int j = 0; j < kNTail; ++j) {
    const double uj = -1. + j / double(kNTail - 1);
    norm += (uj - umean) * (uj - umean);
  }
  for (int is = 0; is < 2; ++is) {
    const double s = is == 0 ? 1. : -1.;
    bool pos = true;
    double slope = 0.;
    double q1 = 0.;
    for (int j = 0; j < kNTail; ++j) {
      const double uj = -1. + j / double(kNTail - 1);
      q1 = contract(cell, st, R, 1, st.Tj[is] + s * uj);
      if (q1 > 0.)
        slope += (uj - umean) / norm * std::log(q1);
      else
        pos = false;
    }
    st.kappa[is] = pos ? std::clamp(slope, 0., kappa_max) : 0.;
    st.q1[is] = q1;
    st.q0[is] = st.m + contract(cell, st, R, 0, st.Tj[is]);
  }
  return st;
}

// Q(t) and its first `order` derivatives
inline void quantile(const ClassModel &cm, const Cell &cell, const PtState &st,
                     const double t, const int order, double *out) {
  for (int is = 0; is < 2; ++is) {
    const double s = is == 0 ? 1. : -1.;
    const double d = s * (t - st.Tj[is]);
    if (d > 0.) {
      const double kap = st.kappa[is];
      const double kd = std::min(kap * d, 50.);
      const double e = std::exp(kd);
      const double g = kap > 1e-12 ? std::expm1(kd) / kap : d;
      out[0] = st.q0[is] + s * st.q1[is] * g;
      if (order > 0)
        out[1] = st.q1[is] * e;
      if (order > 1)
        out[2] = s * kap * st.q1[is] * e;
      if (order > 2)
        out[3] = kap * kap * st.q1[is] * e;
      return;
    }
  }
  const double tc = std::clamp(t, -cell.Tlo, cell.Thi);
  out[0] = st.m + contract(cell, st, cm.rank, 0, tc);
  for (int k = 1; k <= order; ++k)
    out[k] = contract(cell, st, cm.rank, k, tc);
}

// density and its first two derivatives at q; false if q is outside the model
inline bool density(const ClassModel &cm, const Cell &cell,
                    const double kappa_max, const double pt, const double q,
                    double &f, double &fp, double &fpp) {
  f = 0.;
  fp = 0.;
  fpp = 0.;
  if (!cell.ok)
    return false;
  const PtState st = pt_state(cm, cell, kappa_max, pt);
  double val[4];
  quantile(cm, cell, st, -kTMax, 0, val);
  const double qlo = val[0];
  quantile(cm, cell, st, kTMax, 0, val);
  const double qhi = val[0];
  if (!(q > qlo && q < qhi))
    return false;

  // Q(t) = q by Newton steps inside a bracket
  quantile(cm, cell, st, 0., 0, val);
  const double qmed = val[0];
  quantile(cm, cell, st, 1., 0, val);
  double sig = val[0];
  quantile(cm, cell, st, -1., 0, val);
  sig = 0.5 * (sig - val[0]);
  double t = std::clamp((q - qmed) / (sig > 0. ? sig : 1e-3), -kTMax + 1e-6,
                        kTMax - 1e-6);
  double lo = -kTMax;
  double hi = kTMax;
  for (int it = 0; it < 100; ++it) {
    quantile(cm, cell, st, t, 1, val);
    const double r = val[0] - q;
    if (r < 0.)
      lo = t;
    else
      hi = t;
    double tn = t - r / (val[1] > 0. ? val[1] : 1.);
    if (val[1] <= 0. || !(tn > lo) || !(tn < hi))
      tn = 0.5 * (lo + hi);
    const bool done = std::abs(tn - t) < 1e-12 || hi - lo < 1e-12;
    t = tn;
    if (done)
      break;
  }

  quantile(cm, cell, st, t, 3, val);
  if (!(val[1] > 0.))
    return false;
  const double a = 1. / val[1];
  const double a1 = -val[2] * a * a;
  const double a2 = -val[3] * a * a + 2. * val[2] * val[2] * a * a * a;
  f = std::exp(-0.5 * t * t) * kInvSqrt2Pi * a;
  fp = f * (a1 - t * a);
  fpp = f * ((t * t - 1.) * a * a - 3. * t * a * a1 + a1 * a1 + a * a2);
  return true;
}

} // namespace quantile_spline_detail

class QuantileSplineResponse {
public:
  // pix_only: the response of muons with pixel hits instead of the mixture
  QuantileSplineResponse(const std::vector<double> &eta_edges,
                         const QuantileSplineClassInput &pix,
                         const QuantileSplineClassInput &nopix,
                         const std::vector<double> &frac_pknots,
                         const std::vector<double> &frac_coef,
                         const double kappa_max, const bool pix_only)
      : eta_edges_(eta_edges), kappa_max_(kappa_max), pix_only_(pix_only) {
    using namespace quantile_spline_detail;
    if (eta_edges_.size() < 2)
      throw std::runtime_error("QuantileSplineResponse: no eta bins");
    const std::size_t neta = eta_edges_.size() - 1;
    pix_ = make_class(pix, neta);
    nopix_ = make_class(nopix, neta);
    const int nfrac = static_cast<int>(frac_pknots.size()) - kDegP - 1;
    if (nfrac < kDegP + 1 || frac_coef.size() != neta * 2 * nfrac)
      throw std::runtime_error("QuantileSplineResponse: inconsistent input");
    frac_.resize(neta * 2);
    for (std::size_t ic = 0; ic < neta * 2; ++ic) {
      frac_[ic].p = kDegP;
      frac_[ic].ncol = 1;
      frac_[ic].knots = frac_pknots;
      frac_[ic].coef.assign(frac_coef.begin() + ic * nfrac,
                            frac_coef.begin() + (ic + 1) * nfrac);
    }
  }

  std::size_t eta_bin(const double eta) const {
    const auto it = std::upper_bound(eta_edges_.begin(), eta_edges_.end(), eta);
    const std::ptrdiff_t i = (it - eta_edges_.begin()) - 1;
    return static_cast<std::size_t>(std::clamp<std::ptrdiff_t>(
        i, 0, static_cast<std::ptrdiff_t>(eta_edges_.size()) - 2));
  }

  // fraction of muons without pixel hits
  double frac_nopix(const std::size_t ieta, const int icharge,
                    const double pt) const {
    const auto &spl = frac_[ieta * 2 + icharge];
    double val;
    spl.eval(std::clamp(pt, spl.knots.front(), spl.knots.back()), &val);
    return 1. / (1. + std::exp(-val));
  }

  // density of q and its first two derivatives for a muon of generated
  // (pt, eta bin, charge index 0: negative, 1: positive); false if q is
  // outside the range of the model
  bool density(const double pt, const std::size_t ieta, const int icharge,
               const double q, double &f, double &fp, double &fpp) const {
    using quantile_spline_detail::density;
    const std::size_t ic = ieta * 2 + icharge;
    // The model of a class ends at |t| = 9: where q is beyond it, that class
    // contributes no density and the weights are those of the other class.
    // Only where the whole mixture vanishes the muon has no response weight.
    const bool okp =
        density(pix_, pix_.cells[ic], kappa_max_, pt, q, f, fp, fpp);
    if (pix_only_ || !pix_.cells[ic].ok || !nopix_.cells[ic].ok)
      return okp && f > 0.;
    double fn;
    double fpn;
    double fppn;
    density(nopix_, nopix_.cells[ic], kappa_max_, pt, q, fn, fpn, fppn);
    const double ph = frac_nopix(ieta, icharge, pt);
    f = (1. - ph) * f + ph * fn;
    fp = (1. - ph) * fp + ph * fpn;
    fpp = (1. - ph) * fpp + ph * fppn;
    return f > 0.;
  }

  // probability that a muon of generated (pt, eta bin, charge index) with
  // response q has no valid pixel hit,
  //   f0 = phi f_nopix(q) / ((1 - phi) f_pix(q) + phi f_nopix(q)),
  // with phi the pixel-less fraction at pt, independent of pix_only; false
  // where a class of the cell is not modelled or neither class has density
  // at q
  bool prob_nopix(const double pt, const std::size_t ieta, const int icharge,
                  const double q, double &f0) const {
    using quantile_spline_detail::density;
    const std::size_t ic = ieta * 2 + icharge;
    f0 = 0.;
    if (!pix_.cells[ic].ok || !nopix_.cells[ic].ok)
      return false;
    double fpix;
    double fnopix;
    double fp;
    double fpp;
    density(pix_, pix_.cells[ic], kappa_max_, pt, q, fpix, fp, fpp);
    density(nopix_, nopix_.cells[ic], kappa_max_, pt, q, fnopix, fp, fpp);
    const double ph = frac_nopix(ieta, icharge, pt);
    const double fall = (1. - ph) * fpix + ph * fnopix;
    if (!(fall > 0.) || !std::isfinite(fall))
      return false;
    f0 = ph * fnopix / fall;
    return true;
  }

private:
  std::vector<double> eta_edges_;
  double kappa_max_;
  bool pix_only_;
  quantile_spline_detail::ClassModel pix_;
  quantile_spline_detail::ClassModel nopix_;
  std::vector<quantile_spline_detail::Spline> frac_;
};

class QuantileSplineDifferentialWeightsHelper {
public:
  using out_t = ROOT::VecOps::RVec<std::pair<double, double>>;

  QuantileSplineDifferentialWeightsHelper(QuantileSplineResponse &&response)
      : response_(std::make_shared<const QuantileSplineResponse>(
            std::move(response))) {}

  // a model shared with other helpers
  QuantileSplineDifferentialWeightsHelper(
      std::shared_ptr<const QuantileSplineResponse> response)
      : response_(std::move(response)) {}

  out_t operator()(const ROOT::VecOps::RVec<float> &recPts,
                   const ROOT::VecOps::RVec<float> &recEtas,
                   const ROOT::VecOps::RVec<int> &recCharges,
                   const ROOT::VecOps::RVec<float> &genPts,
                   const ROOT::VecOps::RVec<float> &genEtas,
                   const ROOT::VecOps::RVec<int> &genCharges) const {
    const auto nmuons = recPts.size();
    out_t res;
    res.reserve(nmuons);
    for (std::size_t i = 0; i < nmuons; ++i) {
      const double qoprec =
          recCharges[i] * 1. / (double(recPts[i]) * std::cosh(recEtas[i]));
      const double qopgen =
          genCharges[i] * 1. / (double(genPts[i]) * std::cosh(genEtas[i]));
      const double q = qoprec / qopgen;
      double f = 0.;
      double fp = 0.;
      double fpp = 0.;
      const bool ok =
          std::isfinite(q) && genPts[i] > 0. &&
          response_->density(genPts[i], response_->eta_bin(genEtas[i]),
                             genCharges[i] > 0 ? 1 : 0, q, f, fp, fpp);
      if (!ok) {
        // outside the range of the model: no response weight
        res.emplace_back(0., 0.);
        continue;
      }
      // -f'/f and (q^2 f)'' / (2 f) with respect to q
      const double dweightdmu = -fp / f;
      const double tsig = 1. + 2. * q * fp / f + 0.5 * q * q * fpp / f;
      res.emplace_back(dweightdmu / qopgen, tsig / qopgen / qopgen);
    }
    return res;
  }

  const QuantileSplineResponse &response() const { return *response_; }

private:
  std::shared_ptr<const QuantileSplineResponse> response_;
};

// the model, to be shared read-only between helpers and threads
inline std::shared_ptr<const QuantileSplineResponse>
make_shared_quantile_spline_response(QuantileSplineResponse &&response) {
  return std::make_shared<const QuantileSplineResponse>(std::move(response));
}

// Per muon, the probability f0 that it has no valid pixel hit given its
// generated (pt, eta, charge) and its response q = (q/p)_reco / (q/p)_gen
// (QuantileSplineResponse::prob_nopix, with q, the generated pt, the eta bin
// and the charge index as in QuantileSplineDifferentialWeightsHelper), or -1
// where there is none: no generated match (generated charge 0), reconstructed
// charge different from the generated one, or no probability at q.
class QuantileSplineNoPixelProbabilityHelper {
public:
  QuantileSplineNoPixelProbabilityHelper(
      std::shared_ptr<const QuantileSplineResponse> response)
      : response_(std::move(response)) {}

  ROOT::VecOps::RVec<double>
  operator()(const ROOT::VecOps::RVec<float> &recPts,
             const ROOT::VecOps::RVec<float> &recEtas,
             const ROOT::VecOps::RVec<int> &recCharges,
             const ROOT::VecOps::RVec<float> &genPts,
             const ROOT::VecOps::RVec<float> &genEtas,
             const ROOT::VecOps::RVec<int> &genCharges) const {
    const auto nmuons = recPts.size();
    ROOT::VecOps::RVec<double> res(nmuons, -1.);
    for (std::size_t i = 0; i < nmuons; ++i) {
      if (genCharges[i] == 0 || recCharges[i] != genCharges[i] ||
          !(genPts[i] > 0.))
        continue;
      const double qoprec =
          recCharges[i] * 1. / (double(recPts[i]) * std::cosh(recEtas[i]));
      const double qopgen =
          genCharges[i] * 1. / (double(genPts[i]) * std::cosh(genEtas[i]));
      const double q = qoprec / qopgen;
      double f0 = 0.;
      if (std::isfinite(q) &&
          response_->prob_nopix(genPts[i], response_->eta_bin(genEtas[i]),
                                genCharges[i] > 0 ? 1 : 0, q, f0))
        res[i] = f0;
    }
    return res;
  }

  const QuantileSplineResponse &response() const { return *response_; }

private:
  std::shared_ptr<const QuantileSplineResponse> response_;
};

} // namespace wrem

#endif
