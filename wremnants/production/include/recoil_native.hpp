#ifndef WREM_RECOIL_NATIVE_H
#define WREM_RECOIL_NATIVE_H

#include "tensorflow/lite/model.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <eigen3/Eigen/Dense>
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#endif
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace wrem {

namespace recoil_simd_detail {

inline void gemv_scalar_4r(const double *__restrict__ g,
                           const double *__restrict__ V,
                           double *__restrict__ out, size_t M,
                           size_t N) noexcept {
  std::memset(out, 0, N * sizeof(double));
  size_t i = 0;
  for (; i + 4 <= M; i += 4) {
    const double g0 = g[i], g1 = g[i + 1], g2 = g[i + 2], g3 = g[i + 3];
    const double *__restrict__ r0 = V + i * N;
    const double *__restrict__ r1 = r0 + N;
    const double *__restrict__ r2 = r1 + N;
    const double *__restrict__ r3 = r2 + N;
    for (size_t j = 0; j < N; ++j) {
      out[j] += g0 * r0[j] + g1 * r1[j] + g2 * r2[j] + g3 * r3[j];
    }
  }
  for (; i < M; ++i) {
    const double gi = g[i];
    const double *__restrict__ r0 = V + i * N;
    for (size_t j = 0; j < N; ++j) {
      out[j] += gi * r0[j];
    }
  }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma"))) inline void
gemv_avx2_4r(const double *__restrict__ g, const double *__restrict__ V,
             double *__restrict__ out, size_t M, size_t N) noexcept {
  size_t j = 0;
  for (; j + 4 <= N; j += 4)
    _mm256_storeu_pd(out + j, _mm256_setzero_pd());
  for (; j < N; ++j)
    out[j] = 0.0;
  size_t i = 0;
  for (; i + 4 <= M; i += 4) {
    const __m256d g0 = _mm256_set1_pd(g[i]);
    const __m256d g1 = _mm256_set1_pd(g[i + 1]);
    const __m256d g2 = _mm256_set1_pd(g[i + 2]);
    const __m256d g3 = _mm256_set1_pd(g[i + 3]);
    const double *__restrict__ r0 = V + i * N;
    const double *__restrict__ r1 = r0 + N;
    const double *__restrict__ r2 = r1 + N;
    const double *__restrict__ r3 = r2 + N;
    j = 0;
    for (; j + 8 <= N; j += 8) {
      __m256d a0 = _mm256_loadu_pd(out + j);
      __m256d a1 = _mm256_loadu_pd(out + j + 4);
      a0 = _mm256_fmadd_pd(g0, _mm256_loadu_pd(r0 + j), a0);
      a1 = _mm256_fmadd_pd(g0, _mm256_loadu_pd(r0 + j + 4), a1);
      a0 = _mm256_fmadd_pd(g1, _mm256_loadu_pd(r1 + j), a0);
      a1 = _mm256_fmadd_pd(g1, _mm256_loadu_pd(r1 + j + 4), a1);
      a0 = _mm256_fmadd_pd(g2, _mm256_loadu_pd(r2 + j), a0);
      a1 = _mm256_fmadd_pd(g2, _mm256_loadu_pd(r2 + j + 4), a1);
      a0 = _mm256_fmadd_pd(g3, _mm256_loadu_pd(r3 + j), a0);
      a1 = _mm256_fmadd_pd(g3, _mm256_loadu_pd(r3 + j + 4), a1);
      _mm256_storeu_pd(out + j, a0);
      _mm256_storeu_pd(out + j + 4, a1);
    }
    for (; j + 4 <= N; j += 4) {
      __m256d a0 = _mm256_loadu_pd(out + j);
      a0 = _mm256_fmadd_pd(g0, _mm256_loadu_pd(r0 + j), a0);
      a0 = _mm256_fmadd_pd(g1, _mm256_loadu_pd(r1 + j), a0);
      a0 = _mm256_fmadd_pd(g2, _mm256_loadu_pd(r2 + j), a0);
      a0 = _mm256_fmadd_pd(g3, _mm256_loadu_pd(r3 + j), a0);
      _mm256_storeu_pd(out + j, a0);
    }
    for (; j < N; ++j) {
      out[j] += g[i] * r0[j] + g[i + 1] * r1[j] + g[i + 2] * r2[j] +
                g[i + 3] * r3[j];
    }
  }
  for (; i < M; ++i) {
    const double gi = g[i];
    const double *__restrict__ r0 = V + i * N;
    for (j = 0; j < N; ++j)
      out[j] += gi * r0[j];
  }
}

__attribute__((target("avx512f"))) inline void
gemv_avx512_4r(const double *__restrict__ g, const double *__restrict__ V,
               double *__restrict__ out, size_t M, size_t N) noexcept {
  size_t j = 0;
  for (; j + 8 <= N; j += 8)
    _mm512_storeu_pd(out + j, _mm512_setzero_pd());
  for (; j < N; ++j)
    out[j] = 0.0;
  size_t i = 0;
  for (; i + 4 <= M; i += 4) {
    const __m512d g0 = _mm512_set1_pd(g[i]);
    const __m512d g1 = _mm512_set1_pd(g[i + 1]);
    const __m512d g2 = _mm512_set1_pd(g[i + 2]);
    const __m512d g3 = _mm512_set1_pd(g[i + 3]);
    const double *__restrict__ r0 = V + i * N;
    const double *__restrict__ r1 = r0 + N;
    const double *__restrict__ r2 = r1 + N;
    const double *__restrict__ r3 = r2 + N;
    j = 0;
    for (; j + 16 <= N; j += 16) {
      __m512d a0 = _mm512_loadu_pd(out + j);
      __m512d a1 = _mm512_loadu_pd(out + j + 8);
      a0 = _mm512_fmadd_pd(g0, _mm512_loadu_pd(r0 + j), a0);
      a1 = _mm512_fmadd_pd(g0, _mm512_loadu_pd(r0 + j + 8), a1);
      a0 = _mm512_fmadd_pd(g1, _mm512_loadu_pd(r1 + j), a0);
      a1 = _mm512_fmadd_pd(g1, _mm512_loadu_pd(r1 + j + 8), a1);
      a0 = _mm512_fmadd_pd(g2, _mm512_loadu_pd(r2 + j), a0);
      a1 = _mm512_fmadd_pd(g2, _mm512_loadu_pd(r2 + j + 8), a1);
      a0 = _mm512_fmadd_pd(g3, _mm512_loadu_pd(r3 + j), a0);
      a1 = _mm512_fmadd_pd(g3, _mm512_loadu_pd(r3 + j + 8), a1);
      _mm512_storeu_pd(out + j, a0);
      _mm512_storeu_pd(out + j + 8, a1);
    }
    for (; j + 8 <= N; j += 8) {
      __m512d a0 = _mm512_loadu_pd(out + j);
      a0 = _mm512_fmadd_pd(g0, _mm512_loadu_pd(r0 + j), a0);
      a0 = _mm512_fmadd_pd(g1, _mm512_loadu_pd(r1 + j), a0);
      a0 = _mm512_fmadd_pd(g2, _mm512_loadu_pd(r2 + j), a0);
      a0 = _mm512_fmadd_pd(g3, _mm512_loadu_pd(r3 + j), a0);
      _mm512_storeu_pd(out + j, a0);
    }
    for (; j < N; ++j) {
      out[j] += g[i] * r0[j] + g[i + 1] * r1[j] + g[i + 2] * r2[j] +
                g[i + 3] * r3[j];
    }
  }
  for (; i < M; ++i) {
    const double gi = g[i];
    const double *__restrict__ r0 = V + i * N;
    for (j = 0; j < N; ++j)
      out[j] += gi * r0[j];
  }
}
#endif

inline int detect_simd_level() noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx))
    return 0;
  const bool osxsave = (ecx & (1u << 27)) != 0;
  const bool avx = (ecx & (1u << 28)) != 0;
  const bool fma = (ecx & (1u << 12)) != 0;
  if (!osxsave || !avx)
    return 0;
  unsigned int xcr0_lo = 0, xcr0_hi = 0;
  __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
  const bool ymm_ok = (xcr0_lo & 0x6u) == 0x6u;
  const bool zmm_ok = (xcr0_lo & 0xE6u) == 0xE6u;
  if (!ymm_ok)
    return 0;
  if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
    return 0;
  const bool avx2 = (ebx & (1u << 5)) != 0;
  const bool avx512f = (ebx & (1u << 16)) != 0;
  if (zmm_ok && avx512f)
    return 2;
  if (avx2 && fma)
    return 1;
#endif
  return 0;
}

inline void row_gemv_fast(const double *__restrict__ g,
                          const double *__restrict__ V,
                          double *__restrict__ out, size_t M,
                          size_t N) noexcept {
  static const int simd_level = detect_simd_level();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (simd_level == 2) {
    gemv_avx512_4r(g, V, out, M, N);
    return;
  }
  if (simd_level == 1) {
    gemv_avx2_4r(g, V, out, M, N);
    return;
  }
#endif
  gemv_scalar_4r(g, V, out, M, N);
}

} // namespace recoil_simd_detail

// ---------------------------------------------------------------------------
// 1D Recoil Quantile Fit (cubic spline in qT + softmax-cumsum + PCHIP in uT)
// Exact C++ equivalent of RecoilCalibration/python/exportModel.py + wums/fitutils.py
// ---------------------------------------------------------------------------
struct RecoilFit1D {
  size_t nq = 0; // number of quantile intervals (e.g. 50) -> nq+1 knots
  size_t nk = 0; // number of qT spline knots (e.g. 7 or 8)

  std::vector<double> knots_qt;      // [nk]
  std::vector<double> h_qt;          // [nk - 1]
  std::vector<double> quant_cdfvals; // [nq + 1], 0.0 .. 1.0
  std::vector<double> dy_cdf;        // [nq], diff(quant_cdfvals)

  // parms_2d stored row-major [nq x nk]
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
      parms_2d;

  // Precomputed natural cubic spline 2nd-derivative operator M_z [nk x nk]:
  //   z_row = y_row * M_z^T  (i.e. z[j] = sum_k M_z(j, k) * y[k])
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> M_z;

  // Right linear extrapolation at x_max (if has_x_max)
  bool has_x_max = false;
  double x_max = 0.0;
  std::vector<double> w_b;  // [nk] basis weights for spline value at x_max
  std::vector<double> w_yp; // [nk] basis weights for spline slope at x_max

  double ut_low = -80.0;
  double ut_high = 80.0;
  double span = 160.0;

  bool has_min_rel_width = false;
  double log_min_rel_width = -29.933606208922594; // log(1e-13)

  // Scaled eigenvectors for statistical variations (optional, only for base_transform):
  // Row-major [nq*nk x neig] for cache-friendly row-vector * matrix product.
  size_t neig = 0;
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
      vscaled;

  void finalize_precompute() {
    nk = knots_qt.size();
    nq = static_cast<size_t>(parms_2d.rows());
    span = ut_high - ut_low;

    h_qt.resize(nk - 1);
    for (size_t j = 0; j + 1 < nk; ++j) {
      h_qt[j] = knots_qt[j + 1] - knots_qt[j];
    }

    dy_cdf.resize(nq);
    for (size_t i = 0; i < nq; ++i) {
      dy_cdf[i] = quant_cdfvals[i + 1] - quant_cdfvals[i];
    }

    // Build M_z [nk x nk] such that for any y[0..nk-1], natural cubic spline
    // second derivatives z = M_z * y (z[0] = z[nk-1] = 0).
    M_z.setZero(static_cast<Eigen::Index>(nk), static_cast<Eigen::Index>(nk));
    if (nk > 2) {
      const size_t m = nk - 2;
      Eigen::MatrixXd A = Eigen::MatrixXd::Zero(m, m);
      Eigen::MatrixXd R = Eigen::MatrixXd::Zero(m, nk);
      for (size_t j = 0; j < m; ++j) {
        const double hL = h_qt[j];
        const double hR = h_qt[j + 1];
        A(j, j) = 2.0 * (hL + hR);
        if (j > 0)
          A(j, j - 1) = hL;
        if (j + 1 < m)
          A(j, j + 1) = hR;
        // rhs_j = 6 * ((y[j+2]-y[j+1])/hR - (y[j+1]-y[j])/hL)
        R(j, j) = 6.0 / hL;
        R(j, j + 1) = -6.0 / hL - 6.0 / hR;
        R(j, j + 2) = 6.0 / hR;
      }
      Eigen::MatrixXd Zint = A.ldlt().solve(R);
      M_z.block(1, 0, m, nk) = Zint;
    }

    if (has_x_max) {
      w_b.assign(nk, 0.0);
      w_yp.assign(nk, 0.0);
      compute_spline_basis_no_extrpl(x_max, w_b.data());
      compute_spline_deriv_basis(x_max, w_yp.data());
    }
  }

  // Basis weights w[0..nk-1] such that S(pt) = sum_k w[k] * y[k] (no extrpl).
  inline void compute_spline_basis_no_extrpl(double pt,
                                             double *w) const noexcept {
    size_t j = 0;
    if (pt < knots_qt[1]) {
      j = 0;
    } else if (pt >= knots_qt[nk - 2]) {
      j = nk - 2;
    } else {
      auto it = std::upper_bound(knots_qt.begin() + 1, knots_qt.end() - 1, pt);
      j = static_cast<size_t>((it - knots_qt.begin()) - 1);
    }
    const double h = h_qt[j];
    const double inv_h = 1.0 / h;
    const double dx0 = pt - knots_qt[j];
    const double dx1 = knots_qt[j + 1] - pt;

    const double c_z0 = (dx1 * dx1 * dx1 * inv_h - h * dx1) / 6.0;
    const double c_z1 = (dx0 * dx0 * dx0 * inv_h - h * dx0) / 6.0;
    const double c_y0 = dx1 * inv_h;
    const double c_y1 = dx0 * inv_h;

    const double *mz0 = M_z.row(j).data();
    const double *mz1 = M_z.row(j + 1).data();
    for (size_t k = 0; k < nk; ++k) {
      w[k] = c_z0 * mz0[k] + c_z1 * mz1[k];
    }
    w[j] += c_y0;
    w[j + 1] += c_y1;
  }

  // Basis weights w[0..nk-1] such that S'(pt) = sum_k w[k] * y[k].
  inline void compute_spline_deriv_basis(double pt, double *w) const noexcept {
    size_t j = 0;
    if (pt < knots_qt[1]) {
      j = 0;
    } else if (pt >= knots_qt[nk - 2]) {
      j = nk - 2;
    } else {
      auto it = std::upper_bound(knots_qt.begin() + 1, knots_qt.end() - 1, pt);
      j = static_cast<size_t>((it - knots_qt.begin()) - 1);
    }
    const double h = h_qt[j];
    const double inv_h = 1.0 / h;
    const double dx0 = pt - knots_qt[j];
    const double dx1 = knots_qt[j + 1] - pt;

    const double c_z0 = -0.5 * inv_h * dx1 * dx1 + h / 6.0;
    const double c_z1 = 0.5 * inv_h * dx0 * dx0 - h / 6.0;

    const double *mz0 = M_z.row(j).data();
    const double *mz1 = M_z.row(j + 1).data();
    for (size_t k = 0; k < nk; ++k) {
      w[k] = c_z0 * mz0[k] + c_z1 * mz1[k];
    }
    w[j] -= inv_h;
    w[j + 1] += inv_h;
  }

  // Full basis weights w_qt[0..nk-1] including right linear extrapolation.
  inline void compute_qt_basis(double pt, double *w_qt) const noexcept {
    if (has_x_max && pt >= x_max) {
      const double dpt = pt - x_max;
      for (size_t k = 0; k < nk; ++k) {
        w_qt[k] = w_b[k] + dpt * w_yp[k];
      }
    } else {
      compute_spline_basis_no_extrpl(pt, w_qt);
    }
  }

  // Compute quantiles[0..nq] (and optionally save intermediates for gradient).
  struct QuantileState {
    static constexpr size_t kMaxQ = 128;
    static constexpr size_t kMaxK = 32;
    double w_qt[kMaxK];
    double p_raw[kMaxQ];
    double p[kMaxQ];
    uint8_t floored[kMaxQ];
    double quants[kMaxQ + 1];
    bool any_floored = false;
  };

  inline void compute_quantiles(double pt, QuantileState &st) const noexcept {
    compute_qt_basis(pt, st.w_qt);

    // qparms_raw[q] = dot(parms_2d.row(q), w_qt)
    double qraw[QuantileState::kMaxQ];
    double max_qraw = -std::numeric_limits<double>::infinity();
    for (size_t q = 0; q < nq; ++q) {
      const double *row = parms_2d.row(q).data();
      double val = 0.0;
      for (size_t k = 0; k < nk; ++k) {
        val += row[k] * st.w_qt[k];
      }
      qraw[q] = val;
      if (val > max_qraw)
        max_qraw = val;
    }

    // Softmax of qraw -> log_norm
    double sum_exp_raw = 0.0;
    for (size_t q = 0; q < nq; ++q) {
      double e = std::exp(qraw[q] - max_qraw);
      st.p_raw[q] = e;
      sum_exp_raw += e;
    }
    const double inv_sum_raw = 1.0 / sum_exp_raw;
    for (size_t q = 0; q < nq; ++q) {
      st.p_raw[q] *= inv_sum_raw;
    }

    st.any_floored = false;
    if (has_min_rel_width) {
      const double log_norm = max_qraw + std::log(sum_exp_raw);
      const double floor_val = log_norm + log_min_rel_width;
      double max_qf = -std::numeric_limits<double>::infinity();
      double qf[QuantileState::kMaxQ];
      for (size_t q = 0; q < nq; ++q) {
        if (qraw[q] < floor_val) {
          qf[q] = floor_val;
          st.floored[q] = 1;
          st.any_floored = true;
        } else {
          qf[q] = qraw[q];
          st.floored[q] = 0;
        }
        if (qf[q] > max_qf)
          max_qf = qf[q];
      }
      if (!st.any_floored) {
        for (size_t q = 0; q < nq; ++q) {
          st.p[q] = st.p_raw[q];
        }
      } else {
        double sum_exp = 0.0;
        for (size_t q = 0; q < nq; ++q) {
          double e = std::exp(qf[q] - max_qf);
          st.p[q] = e;
          sum_exp += e;
        }
        const double inv_sum = 1.0 / sum_exp;
        for (size_t q = 0; q < nq; ++q) {
          st.p[q] *= inv_sum;
        }
      }
    } else {
      for (size_t q = 0; q < nq; ++q) {
        st.p[q] = st.p_raw[q];
        st.floored[q] = 0;
      }
    }

    // Cumsum: quants[0] = ut_low, quants[j] = quants[j-1] + span * p[j-1]
    st.quants[0] = ut_low;
    double acc = ut_low;
    for (size_t q = 0; q < nq; ++q) {
      acc += span * st.p[q];
      st.quants[q + 1] = acc;
    }
  }

  static inline size_t find_interval(const double *xi, size_t n,
                                     double x) noexcept {
    if (x < xi[1])
      return 0;
    if (x >= xi[n - 2])
      return n - 2;
    auto it = std::upper_bound(xi + 1, xi + n - 1, x);
    return static_cast<size_t>((it - xi) - 1);
  }

  // Evaluate PCHIP cdf(ut) using precomputed QuantileState.
  inline double eval_cdf(const QuantileState &st, double ut) const noexcept {
    const double x = std::clamp(ut, ut_low, ut_high);
    const size_t n = nq + 1;
    const double *xi = st.quants;
    const size_t idx = find_interval(xi, n, x);

    auto calc_slope = [&](size_t k) -> double {
      if (k == 0) {
        double d0 = dy_cdf[0] / (xi[1] - xi[0]);
        return (d0 == 0.0) ? 0.0 : d0;
      }
      if (k == nq) {
        double dm = dy_cdf[nq - 1] / (xi[nq] - xi[nq - 1]);
        return (dm == 0.0) ? 0.0 : dm;
      }
      const double hL = xi[k] - xi[k - 1];
      const double hR = xi[k + 1] - xi[k];
      const double dL = dy_cdf[k - 1] / hL;
      const double dR = dy_cdf[k] / hR;
      if (dL == 0.0 || dR == 0.0 || ((dL > 0.0) != (dR > 0.0)))
        return 0.0;
      return 3.0 * (hL + hR) / ((hL + 2.0 * hR) / dL + (2.0 * hL + hR) / dR);
    };

    const double h = xi[idx + 1] - xi[idx];
    const double t = (x - xi[idx]) / h;
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double d0 = calc_slope(idx);
    const double d1 = calc_slope(idx + 1);
    const double y0 = quant_cdfvals[idx];
    const double y1 = quant_cdfvals[idx + 1];

    return (2.0 * t3 - 3.0 * t2 + 1.0) * y0 + (-2.0 * t3 + 3.0 * t2) * y1 +
           (t3 - 2.0 * t2 + t) * h * d0 + (t3 - t2) * h * d1;
  }

  // Evaluate PCHIP invcdf(cdf_val) using precomputed QuantileState.
  inline double eval_invcdf(const QuantileState &st,
                            double cdf_val) const noexcept {
    const double x =
        std::clamp(cdf_val, quant_cdfvals.front(), quant_cdfvals.back());
    const size_t n = nq + 1;
    const double *xi = quant_cdfvals.data();
    const double *yi = st.quants;
    const size_t idx = find_interval(xi, n, x);

    auto calc_slope = [&](size_t k) -> double {
      if (k == 0) {
        double d0 = (yi[1] - yi[0]) / dy_cdf[0];
        return (d0 == 0.0) ? 0.0 : d0;
      }
      if (k == nq) {
        double dm = (yi[nq] - yi[nq - 1]) / dy_cdf[nq - 1];
        return (dm == 0.0) ? 0.0 : dm;
      }
      const double hL = dy_cdf[k - 1];
      const double hR = dy_cdf[k];
      const double dL = (yi[k] - yi[k - 1]) / hL;
      const double dR = (yi[k + 1] - yi[k]) / hR;
      if (dL == 0.0 || dR == 0.0 || ((dL > 0.0) != (dR > 0.0)))
        return 0.0;
      return 3.0 * (hL + hR) / ((hL + 2.0 * hR) / dL + (2.0 * hL + hR) / dR);
    };

    const double h = dy_cdf[idx];
    const double t = (x - xi[idx]) / h;
    const double t2 = t * t;
    const double t3 = t2 * t;
    const double d0 = calc_slope(idx);
    const double d1 = calc_slope(idx + 1);
    const double y0 = yi[idx];
    const double y1 = yi[idx + 1];

    return (2.0 * t3 - 3.0 * t2 + 1.0) * y0 + (-2.0 * t3 + 3.0 * t2) * y1 +
           (t3 - 2.0 * t2 + t) * h * d0 + (t3 - t2) * h * d1;
  }

  // Evaluate PCHIP pdf(ut) = d(cdf)/d(ut).
  // Note: TF clip_by_value(ut, ut_low, ut_high) has derivative 0 strictly
  // outside [ut_low, ut_high], and 1 inside [ut_low, ut_high] (inclusive).
  inline double eval_pdf(const QuantileState &st, double ut) const noexcept {
    if (ut < ut_low || ut > ut_high) {
      return 0.0;
    }
    const size_t n = nq + 1;
    const double *xi = st.quants;
    const size_t idx = find_interval(xi, n, ut);

    auto calc_slope = [&](size_t k) -> double {
      if (k == 0) {
        double d0 = dy_cdf[0] / (xi[1] - xi[0]);
        return (d0 == 0.0) ? 0.0 : d0;
      }
      if (k == nq) {
        double dm = dy_cdf[nq - 1] / (xi[nq] - xi[nq - 1]);
        return (dm == 0.0) ? 0.0 : dm;
      }
      const double hL = xi[k] - xi[k - 1];
      const double hR = xi[k + 1] - xi[k];
      const double dL = dy_cdf[k - 1] / hL;
      const double dR = dy_cdf[k] / hR;
      if (dL == 0.0 || dR == 0.0 || ((dL > 0.0) != (dR > 0.0)))
        return 0.0;
      return 3.0 * (hL + hR) / ((hL + 2.0 * hR) / dL + (2.0 * hL + hR) / dR);
    };

    const double h = xi[idx + 1] - xi[idx];
    const double inv_h = 1.0 / h;
    const double t = (ut - xi[idx]) * inv_h;
    const double d0 = calc_slope(idx);
    const double d1 = calc_slope(idx + 1);
    return 6.0 * t * (1.0 - t) * dy_cdf[idx] * inv_h +
           (3.0 * t * t - 4.0 * t + 1.0) * d0 + (3.0 * t * t - 2.0 * t) * d1;
  }

  // Evaluate pdf(ut) AND exact reverse-mode gradient:
  //   out_eig[0..neig-1] = sign * (d(log pdf)/d(parms))^T @ vscaled
  // Returns pdf.
  double eval_pdf_and_eig_grad(const QuantileState &st, double ut, double sign,
                               bool use_pdf_floor,
                               double *out_eig) const noexcept {
    if (ut < ut_low || ut > ut_high) {
      std::memset(out_eig, 0, neig * sizeof(double));
      return 0.0;
    }

    const size_t n = nq + 1;
    const double *xi = st.quants;
    const size_t idx = find_interval(xi, n, ut);

    auto calc_slope_and_deriv = [&](size_t k, double &d_out, double &dd_dhL,
                                    double &dd_dhR) noexcept {
      dd_dhL = 0.0;
      dd_dhR = 0.0;
      if (k == 0) {
        const double hR = xi[1] - xi[0];
        const double d0 = dy_cdf[0] / hR;
        if (d0 == 0.0) {
          d_out = 0.0;
          return;
        }
        d_out = d0;
        dd_dhR = -d0 / hR;
        return;
      }
      if (k == nq) {
        const double hL = xi[nq] - xi[nq - 1];
        const double dm = dy_cdf[nq - 1] / hL;
        if (dm == 0.0) {
          d_out = 0.0;
          return;
        }
        d_out = dm;
        dd_dhL = -dm / hL;
        return;
      }
      const double hL = xi[k] - xi[k - 1];
      const double hR = xi[k + 1] - xi[k];
      const double dyL = dy_cdf[k - 1];
      const double dyR = dy_cdf[k];
      const double dL = dyL / hL;
      const double dR = dyR / hR;
      if (dL == 0.0 || dR == 0.0 || ((dL > 0.0) != (dR > 0.0))) {
        d_out = 0.0;
        return;
      }
      const double inv_dyL = 1.0 / dyL;
      const double inv_dyR = 1.0 / dyR;
      const double den =
          (hL * hL + 2.0 * hL * hR) * inv_dyL + (2.0 * hL * hR + hR * hR) * inv_dyR;
      const double d = 3.0 * (hL + hR) / den;
      const double dden_dhL = (2.0 * hL + 2.0 * hR) * inv_dyL + 2.0 * hR * inv_dyR;
      const double dden_dhR = 2.0 * hL * inv_dyL + (2.0 * hL + 2.0 * hR) * inv_dyR;
      d_out = d;
      dd_dhL = (3.0 - d * dden_dhL) / den;
      dd_dhR = (3.0 - d * dden_dhR) / den;
    };

    double d0 = 0.0, dd0_dhL = 0.0, dd0_dhR = 0.0;
    double d1 = 0.0, dd1_dhL = 0.0, dd1_dhR = 0.0;
    calc_slope_and_deriv(idx, d0, dd0_dhL, dd0_dhR);
    calc_slope_and_deriv(idx + 1, d1, dd1_dhL, dd1_dhR);

    const double h = xi[idx + 1] - xi[idx];
    const double inv_h = 1.0 / h;
    const double t = (ut - xi[idx]) * inv_h;
    const double dy = dy_cdf[idx];

    const double pdf = 6.0 * t * (1.0 - t) * dy * inv_h +
                       (3.0 * t * t - 4.0 * t + 1.0) * d0 +
                       (3.0 * t * t - 2.0 * t) * d1;

    if (use_pdf_floor) {
      if (!(pdf > 1e-300)) {
        std::memset(out_eig, 0, neig * sizeof(double));
        return pdf;
      }
    } else {
      if (pdf == 0.0) {
        std::memset(out_eig, 0, neig * sizeof(double));
        return pdf;
      }
    }

    const double scale = sign / pdf;

    // Sparse gradient wrt quants[0..nq]: only indices in [idx-1 .. idx+2] are nonzero.
    double g_xi[QuantileState::kMaxQ + 1];
    std::memset(g_xi, 0, (nq + 1) * sizeof(double));

    const double dpdf_dd0 = 3.0 * t * t - 4.0 * t + 1.0;
    const double dpdf_dd1 = 3.0 * t * t - 2.0 * t;
    const double dpdf_dt =
        (6.0 - 12.0 * t) * dy * inv_h + (6.0 * t - 4.0) * d0 + (6.0 * t - 2.0) * d1;
    const double dpdf_dh_fixed_t = -6.0 * t * (1.0 - t) * dy * inv_h * inv_h;

    // Direct dependence on xi[idx], xi[idx+1] via t and h:
    g_xi[idx] += (dpdf_dt * (t - 1.0) * inv_h - dpdf_dh_fixed_t) * scale;
    g_xi[idx + 1] += (dpdf_dt * (-t) * inv_h + dpdf_dh_fixed_t) * scale;

    // Dependence through d0 (at knot idx):
    const double g_d0 = dpdf_dd0 * scale;
    if (idx > 0) {
      g_xi[idx - 1] -= g_d0 * dd0_dhL;
      g_xi[idx] += g_d0 * dd0_dhL;
    }
    g_xi[idx] -= g_d0 * dd0_dhR;
    g_xi[idx + 1] += g_d0 * dd0_dhR;

    // Dependence through d1 (at knot idx + 1):
    const double g_d1 = dpdf_dd1 * scale;
    g_xi[idx] -= g_d1 * dd1_dhL;
    g_xi[idx + 1] += g_d1 * dd1_dhL;
    if (idx + 1 < nq) {
      g_xi[idx + 1] -= g_d1 * dd1_dhR;
      g_xi[idx + 2] += g_d1 * dd1_dhR;
    }

    // Backprop through cumsum: quants[j] = ut_low + span * sum_{m=0}^{j-1} p[m]
    // => g_p[m] = span * sum_{j=m+1}^{nq} g_xi[j]
    double g_p[QuantileState::kMaxQ];
    double suffix = 0.0;
    for (size_t m = nq; m-- > 0;) {
      suffix += g_xi[m + 1];
      g_p[m] = span * suffix;
    }

    // Backprop through softmax: p = softmax(q_f)
    // => g_qf[m] = p[m] * (g_p[m] - dot(p, g_p))
    double dot_pg = 0.0;
    for (size_t m = 0; m < nq; ++m) {
      dot_pg += st.p[m] * g_p[m];
    }
    double g_qf[QuantileState::kMaxQ];
    for (size_t m = 0; m < nq; ++m) {
      g_qf[m] = st.p[m] * (g_p[m] - dot_pg);
    }

    // Backprop through optional floor q_f[m] = max(q_raw[m], logsumexp(q_raw) + log_min)
    double g_qraw[QuantileState::kMaxQ];
    if (!st.any_floored) {
      for (size_t m = 0; m < nq; ++m) {
        g_qraw[m] = g_qf[m];
      }
    } else {
      double g_lognorm = 0.0;
      for (size_t m = 0; m < nq; ++m) {
        if (st.floored[m]) {
          g_qraw[m] = 0.0;
          g_lognorm += g_qf[m];
        } else {
          g_qraw[m] = g_qf[m];
        }
      }
      for (size_t m = 0; m < nq; ++m) {
        g_qraw[m] += g_lognorm * st.p_raw[m];
      }
    }

    // Outer product g_parms[q * nk + k] = g_qraw[q] * w_qt[k], then
    // out_eig = g_parms^T * vscaled using SIMD 4-row-blocked GEMV.
    const size_t nparms = nq * nk;
    double g_parms[QuantileState::kMaxQ * QuantileState::kMaxK];
    for (size_t q = 0; q < nq; ++q) {
      const double gq = g_qraw[q];
      double *dst = g_parms + q * nk;
      for (size_t k = 0; k < nk; ++k) {
        dst[k] = gq * st.w_qt[k];
      }
    }
    recoil_simd_detail::row_gemv_fast(g_parms, vscaled.data(), out_eig, nparms,
                                      neig);
    return pdf;
  }
};

// ---------------------------------------------------------------------------
// FlatBuffer graph helper for extracting RecoilFit1D from any TFLite subgraph
// ---------------------------------------------------------------------------
namespace recoil_fb_detail {

struct SubgraphView {
  const tflite::Model *model = nullptr;
  const tflite::SubGraph *sg = nullptr;
  const tflite::SignatureDef *sig = nullptr;
  int n_tensors = 0;
  int n_ops = 0;
  std::vector<int> producer;
  std::vector<std::vector<int>> consumers;

  bool init(const tflite::Model *m, const std::string &sig_name) {
    model = m;
    if (!m || !m->signature_defs() || !m->subgraphs() || !m->buffers() ||
        !m->operator_codes()) {
      return false;
    }
    uint32_t sg_idx = std::numeric_limits<uint32_t>::max();
    for (const auto *sd : *m->signature_defs()) {
      if (sd && sd->signature_key() && sd->signature_key()->str() == sig_name) {
        sg_idx = sd->subgraph_index();
        sig = sd;
        break;
      }
    }
    if (sg_idx >= m->subgraphs()->size())
      return false;
    sg = m->subgraphs()->Get(sg_idx);
    if (!sg || !sg->tensors() || !sg->operators())
      return false;
    n_tensors = static_cast<int>(sg->tensors()->size());
    n_ops = static_cast<int>(sg->operators()->size());
    producer.assign(n_tensors, -1);
    consumers.assign(n_tensors, {});
    for (int oi = 0; oi < n_ops; ++oi) {
      const auto *op = sg->operators()->Get(oi);
      if (!op)
        continue;
      if (op->outputs()) {
        for (int oidx : *op->outputs()) {
          if (oidx >= 0 && oidx < n_tensors)
            producer[oidx] = oi;
        }
      }
      if (op->inputs()) {
        for (int iidx : *op->inputs()) {
          if (iidx >= 0 && iidx < n_tensors)
            consumers[iidx].push_back(oi);
        }
      }
    }
    return true;
  }

  std::string op_name(int oi) const {
    if (oi < 0 || oi >= n_ops)
      return {};
    const auto *op = sg->operators()->Get(oi);
    if (!op)
      return {};
    const auto *oc = model->operator_codes()->Get(op->opcode_index());
    if (!oc)
      return {};
    if (oc->custom_code())
      return oc->custom_code()->str();
    return tflite::EnumNameBuiltinOperator(oc->builtin_code());
  }

  std::vector<int32_t> tensor_shape(int ti) const {
    std::vector<int32_t> sh;
    if (ti < 0 || ti >= n_tensors)
      return sh;
    const auto *t = sg->tensors()->Get(ti);
    if (t && t->shape())
      sh.assign(t->shape()->begin(), t->shape()->end());
    return sh;
  }

  bool get_const_f64(int ti, std::vector<double> &out) const {
    if (ti < 0 || ti >= n_tensors)
      return false;
    const auto *t = sg->tensors()->Get(ti);
    if (!t || t->type() != tflite::TensorType_FLOAT64)
      return false;
    uint32_t bi = t->buffer();
    if (bi >= model->buffers()->size())
      return false;
    const auto *buf = model->buffers()->Get(bi);
    if (!buf || !buf->data() || buf->data()->size() == 0)
      return false;
    const size_t nbytes = buf->data()->size();
    if (nbytes % sizeof(double) != 0)
      return false;
    out.resize(nbytes / sizeof(double));
    std::memcpy(out.data(), buf->data()->data(), nbytes);
    return true;
  }

  bool get_const_scalar(int ti, double &val) const {
    std::vector<double> tmp;
    if (!get_const_f64(ti, tmp) || tmp.size() != 1)
      return false;
    val = tmp[0];
    return true;
  }

  std::unordered_set<int> ancestors(int root_tensor) const {
    std::unordered_set<int> vis;
    std::queue<int> q;
    if (root_tensor >= 0 && root_tensor < n_tensors) {
      vis.insert(root_tensor);
      q.push(root_tensor);
    }
    while (!q.empty()) {
      int cur = q.front();
      q.pop();
      int poi = producer[cur];
      if (poi < 0)
        continue;
      const auto *op = sg->operators()->Get(poi);
      if (!op || !op->inputs())
        continue;
      for (int ii : *op->inputs()) {
        if (ii >= 0 && vis.insert(ii).second)
          q.push(ii);
      }
    }
    return vis;
  }

  std::vector<int> sorted_sig_inputs() const {
    std::vector<std::pair<std::string, int>> v;
    if (sig && sig->inputs()) {
      for (const auto *tm : *sig->inputs()) {
        if (tm && tm->name())
          v.emplace_back(tm->name()->str(), tm->tensor_index());
      }
    }
    std::sort(v.begin(), v.end());
    std::vector<int> out;
    for (auto &p : v)
      out.push_back(p.second);
    return out;
  }

  std::vector<int> sorted_sig_outputs() const {
    std::vector<std::pair<std::string, int>> v;
    if (sig && sig->outputs()) {
      for (const auto *tm : *sig->outputs()) {
        if (tm && tm->name())
          v.emplace_back(tm->name()->str(), tm->tensor_index());
      }
    }
    std::sort(v.begin(), v.end());
    std::vector<int> out;
    for (auto &p : v)
      out.push_back(p.second);
    return out;
  }

  // Extract a RecoilFit1D given the tensor index of a FlexCumsum output (quants).
  bool extract_fit_from_cumsum(int cumsum_out_t, RecoilFit1D &fit) const {
    auto sh_q = tensor_shape(cumsum_out_t);
    if (sh_q.size() != 2 || sh_q[0] != 1 || sh_q[1] < 4)
      return false;
    const size_t nq = static_cast<size_t>(sh_q[1] - 1);
    if (nq < 3 || nq > RecoilFit1D::QuantileState::kMaxQ)
      return false;

    int cumsum_oi = producer[cumsum_out_t];
    if (cumsum_oi < 0)
      return false;
    const auto *cumsum_op = sg->operators()->Get(cumsum_oi);
    if (!cumsum_op || !cumsum_op->inputs() || cumsum_op->inputs()->size() < 1)
      return false;
    int concat_t = cumsum_op->inputs()->Get(0);
    int concat_oi = producer[concat_t];
    if (concat_oi < 0 || op_name(concat_oi) != "FlexConcatV2")
      return false;
    const auto *concat_op = sg->operators()->Get(concat_oi);
    if (!concat_op || !concat_op->inputs() || concat_op->inputs()->size() < 2)
      return false;

    // Input 0 of ConcatV2 is ut_low (either constant scalar/(1,1) or Fill(_, ut_low)).
    double ut_low = 0.0;
    int c0 = concat_op->inputs()->Get(0);
    if (!get_const_scalar(c0, ut_low)) {
      int f_oi = producer[c0];
      if (f_oi >= 0 && op_name(f_oi) == "FlexFill") {
        const auto *f_op = sg->operators()->Get(f_oi);
        if (!f_op || !f_op->inputs() || f_op->inputs()->size() < 2 ||
            !get_const_scalar(f_op->inputs()->Get(1), ut_low)) {
          return false;
        }
      } else {
        return false;
      }
    }

    // Input 1 of ConcatV2 is Mul(span, deltaxnorm) -> RealDiv(exp_q, sum) -> Exp(qparms)
    int mul_t = concat_op->inputs()->Get(1);
    int mul_oi = producer[mul_t];
    if (mul_oi < 0 || op_name(mul_oi) != "FlexMul")
      return false;
    const auto *mul_op = sg->operators()->Get(mul_oi);
    if (!mul_op || !mul_op->inputs() || mul_op->inputs()->size() != 2)
      return false;
    double span = 0.0;
    int norm_t = -1;
    if (get_const_scalar(mul_op->inputs()->Get(0), span)) {
      norm_t = mul_op->inputs()->Get(1);
    } else if (get_const_scalar(mul_op->inputs()->Get(1), span)) {
      norm_t = mul_op->inputs()->Get(0);
    } else {
      return false;
    }

    int div_oi = producer[norm_t];
    if (div_oi < 0 || op_name(div_oi) != "FlexRealDiv")
      return false;
    const auto *div_op = sg->operators()->Get(div_oi);
    if (!div_op || !div_op->inputs() || div_op->inputs()->size() != 2)
      return false;
    int exp_t = div_op->inputs()->Get(0);
    int exp_oi = producer[exp_t];
    if (exp_oi < 0 || op_name(exp_oi) != "FlexExp")
      return false;
    const auto *exp_op = sg->operators()->Get(exp_oi);
    int qparms_t = exp_op->inputs()->Get(0);

    // Check for optional floor: Maximum(qparms_raw, AddV2(log_norm, log_min_rel_width))
    fit.has_min_rel_width = false;
    fit.log_min_rel_width = -29.933606208922594;
    int qraw_t = qparms_t;
    int qp_oi = producer[qparms_t];
    if (qp_oi >= 0 && op_name(qp_oi) == "FlexMaximum") {
      const auto *max_op = sg->operators()->Get(qp_oi);
      int a = max_op->inputs()->Get(0);
      int b = max_op->inputs()->Get(1);
      auto try_floor = [&](int cand, int other) -> bool {
        int oi = producer[cand];
        if (oi < 0 || op_name(oi) != "FlexAddV2")
          return false;
        const auto *aop = sg->operators()->Get(oi);
        double v = 0.0;
        if (get_const_scalar(aop->inputs()->Get(0), v) ||
            get_const_scalar(aop->inputs()->Get(1), v)) {
          fit.has_min_rel_width = true;
          fit.log_min_rel_width = v;
          qraw_t = other;
          return true;
        }
        return false;
      };
      if (!try_floor(b, a))
        try_floor(a, b);
    }

    // Collect ancestors of qraw_t to extract knots_qt, parms_2d, and optional x_max.
    auto anc = ancestors(qraw_t);
    std::vector<double> knots_qt;
    std::vector<double> parms_flat;
    size_t nk = 0;

    // Inspect all 2D float64 constants of shape (nq, nk) in ancestors.
    for (int ti : anc) {
      auto sh = tensor_shape(ti);
      if (sh.size() != 2 || static_cast<size_t>(sh[0]) != nq || sh[1] < 3)
        continue;
      std::vector<double> vals;
      if (!get_const_f64(ti, vals))
        continue;
      const size_t cols = static_cast<size_t>(sh[1]);

      // Check if all rows are identical and strictly increasing -> knots_qt.
      bool same_rows = true;
      for (size_t r = 1; r < nq && same_rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
          if (vals[r * cols + c] != vals[c]) {
            same_rows = false;
            break;
          }
        }
      }
      if (same_rows) {
        bool inc = true;
        for (size_t c = 1; c < cols; ++c) {
          if (!(vals[c] > vals[c - 1])) {
            inc = false;
            break;
          }
        }
        if (inc && cols > nk) {
          knots_qt.assign(vals.begin(), vals.begin() + cols);
          nk = cols;
        }
        continue;
      }

      // Natural cubic spline 2nd derivative z has col 0 == 0 and col cols-1 == 0.
      bool zero_ends = true;
      for (size_t r = 0; r < nq; ++r) {
        if (vals[r * cols] != 0.0 || vals[r * cols + cols - 1] != 0.0) {
          zero_ends = false;
          break;
        }
      }
      if (zero_ends)
        continue;

      // h = diff(knots_qt) has cols == nk-1 and all rows identical -> skip if same_rows
      // parms_2d has non-identical rows and is negative (log widths).
      bool all_neg = true;
      for (double v : vals) {
        if (!(v < 0.0)) {
          all_neg = false;
          break;
        }
      }
      if (all_neg) {
        parms_flat = std::move(vals);
      }
    }

    if (knots_qt.empty() || nk < 3 || nk > RecoilFit1D::QuantileState::kMaxK ||
        parms_flat.size() != nq * nk) {
      return false;
    }

    // Check for right linear extrapolation x_max in ancestors:
    // FlexSelectV2(cond, extrpl_lin, spline_y) where cond comes from FlexGreaterEqual(x, x_max)
    fit.has_x_max = false;
    fit.x_max = 0.0;
    for (int ti : anc) {
      int poi = producer[ti];
      if (poi < 0 || op_name(poi) != "FlexGreaterEqual")
        continue;
      const auto *op = sg->operators()->Get(poi);
      if (!op || !op->inputs() || op->inputs()->size() != 2)
        continue;
      double val = 0.0;
      if (get_const_scalar(op->inputs()->Get(1), val) && val > 0.0) {
        fit.has_x_max = true;
        fit.x_max = val;
        break;
      }
    }

    // Find quant_cdfvals paired with this cumsum_out_t:
    // Either cumsum_out_t feeds PCHIP x_index (cdf) and GatherV2(quant_cdfvals, x_index),
    // or quant_cdfvals feeds PCHIP x_index (invcdf) and GatherV2(cumsum_out_t, x_index).
    std::vector<double> cdfvals;
    auto is_cdf_const = [&](int ti, std::vector<double> &out) -> bool {
      auto sh = tensor_shape(ti);
      if (sh.size() != 2 || sh[0] != 1 || static_cast<size_t>(sh[1]) != nq + 1)
        return false;
      if (!get_const_f64(ti, out) || out.size() != nq + 1)
        return false;
      if (out.front() != 0.0 || out.back() != 1.0)
        return false;
      for (size_t i = 1; i < out.size(); ++i) {
        if (!(out[i] > out[i - 1]))
          return false;
      }
      return true;
    };

    // Case A (invcdf): cumsum_out_t is input 0 of a FlexGatherV2 whose indices
    // are computed directly from quant_cdfvals (via FlexLess(x, quant_cdfvals)).
    // Search ALL FlexGatherV2 consumers, never crossing another FlexGatherV2 or
    // FlexCumsum (so we cannot leak into an upstream fit), and pick the closest
    // quant_cdfvals!
    int best_depth = 1000;
    for (int coi : consumers[cumsum_out_t]) {
      if (op_name(coi) == "FlexGatherV2") {
        const auto *gop = sg->operators()->Get(coi);
        if (gop && gop->inputs() && gop->inputs()->size() >= 2 &&
            gop->inputs()->Get(0) == cumsum_out_t) {
          std::unordered_set<int> bvis;
          std::queue<std::pair<int, int>> bq;
          int idx_t = gop->inputs()->Get(1);
          bvis.insert(idx_t);
          bq.push({idx_t, 0});
          while (!bq.empty()) {
            auto [cur, depth] = bq.front();
            bq.pop();
            if (depth >= best_depth)
              break;
            std::vector<double> cand_cdf;
            if (is_cdf_const(cur, cand_cdf)) {
              best_depth = depth;
              cdfvals = std::move(cand_cdf);
              break;
            }
            if (depth >= 12)
              continue;
            int poi = producer[cur];
            if (poi < 0)
              continue;
            const std::string pname = op_name(poi);
            if (pname == "FlexCumsum" || pname == "FlexGatherV2")
              continue;
            const auto *pop = sg->operators()->Get(poi);
            if (!pop || !pop->inputs())
              continue;
            for (int ii : *pop->inputs()) {
              if (ii >= 0 && bvis.insert(ii).second) {
                bq.push({ii, depth + 1});
              }
            }
          }
        }
      }
    }

    // Case B (cdf): cumsum_out_t feeds FlexLess(..., quants) -> x_index, which
    // feeds FlexGatherV2(quant_cdfvals, x_index).
    if (cdfvals.empty()) {
      // BFS forward up to 8 hops from cumsum_out_t to find GatherV2(cdf_const, idx)
      std::unordered_set<int> fvis;
      std::queue<std::pair<int, int>> fq;
      fvis.insert(cumsum_out_t);
      fq.push({cumsum_out_t, 0});
      while (!fq.empty() && cdfvals.empty()) {
        auto [cur, depth] = fq.front();
        fq.pop();
        if (depth >= 9)
          continue;
        for (int coi : consumers[cur]) {
          const auto *op = sg->operators()->Get(coi);
          if (!op)
            continue;
          if (op_name(coi) == "FlexGatherV2" && op->inputs() &&
              op->inputs()->size() >= 2) {
            if (is_cdf_const(op->inputs()->Get(0), cdfvals))
              break;
          }
          if (op->outputs()) {
            for (int oi_out : *op->outputs()) {
              if (oi_out >= 0 && fvis.insert(oi_out).second) {
                fq.push({oi_out, depth + 1});
              }
            }
          }
        }
      }
    }

    if (cdfvals.size() != nq + 1)
      return false;

    fit.knots_qt = std::move(knots_qt);
    fit.quant_cdfvals = std::move(cdfvals);
    fit.ut_low = ut_low;
    fit.ut_high = ut_low + span;
    fit.parms_2d.resize(static_cast<Eigen::Index>(nq),
                        static_cast<Eigen::Index>(nk));
    std::memcpy(fit.parms_2d.data(), parms_flat.data(),
                nq * nk * sizeof(double));
    fit.finalize_precompute();
    return true;
  }

  // Find pt_max from FlexGreater(in_pt, pt_max).
  bool extract_pt_max(int in_pt, double &pt_max) const {
    for (int coi : consumers[in_pt]) {
      const std::string name = op_name(coi);
      const auto *op = sg->operators()->Get(coi);
      if (!op || !op->inputs() || op->inputs()->size() != 2)
        continue;
      if (name == "FlexGreater") {
        if (op->inputs()->Get(0) == in_pt &&
            get_const_scalar(op->inputs()->Get(1), pt_max)) {
          return true;
        }
      } else if (name == "FlexLess") {
        if (op->inputs()->Get(1) == in_pt &&
            get_const_scalar(op->inputs()->Get(0), pt_max)) {
          return true;
        }
      }
    }
    return false;
  }

  // Find ut_min, ut_max from FlexGreaterEqual(in_ut, ut_max) / FlexLessEqual(in_ut, ut_min)
  // (or Greater / Less for pdf_*).
  bool extract_ut_bounds(int in_ut, double &ut_min, double &ut_max) const {
    bool got_min = false, got_max = false;
    for (int coi : consumers[in_ut]) {
      const std::string name = op_name(coi);
      const auto *op = sg->operators()->Get(coi);
      if (!op || !op->inputs() || op->inputs()->size() != 2)
        continue;
      double val = 0.0;
      if (name == "FlexGreaterEqual" || name == "FlexGreater") {
        if (op->inputs()->Get(0) == in_ut &&
            get_const_scalar(op->inputs()->Get(1), val)) {
          ut_max = val;
          got_max = true;
        } else if (op->inputs()->Get(1) == in_ut &&
                   get_const_scalar(op->inputs()->Get(0), val)) {
          ut_min = val;
          got_min = true;
        }
      } else if (name == "FlexLessEqual" || name == "FlexLess") {
        if (op->inputs()->Get(0) == in_ut &&
            get_const_scalar(op->inputs()->Get(1), val)) {
          ut_min = val;
          got_min = true;
        } else if (op->inputs()->Get(1) == in_ut &&
                   get_const_scalar(op->inputs()->Get(0), val)) {
          ut_max = val;
          got_max = true;
        }
      }
    }
    return got_min && got_max;
  }

  // Match the explicit two-step clamp chain used by recoil pdf_* signatures:
  //   t_mid = SelectV2(Greater(in_ut, ut_max), ut_max, in_ut)
  //   t_out = SelectV2(Less(t_mid, ut_min), ut_min, t_mid)
  // (or Less first, then Greater). Rejects signatures that do not explicitly
  // clamp in_ut so NativeRecoilPdf::evaluate only clamps when the TF graph does.
  bool extract_ut_clamp_bounds(int in_ut, double &ut_min,
                               double &ut_max) const {
    auto match_clamp_step = [&](int t_in, bool &is_upper, double &bound,
                                int &t_out) -> bool {
      for (int coi : consumers[t_in]) {
        if (op_name(coi) != "FlexSelectV2")
          continue;
        const auto *sel = sg->operators()->Get(coi);
        if (!sel || !sel->inputs() || sel->inputs()->size() != 3 ||
            !sel->outputs() || sel->outputs()->size() < 1)
          continue;
        if (sel->inputs()->Get(2) != t_in)
          continue;
        double sel_val = 0.0;
        if (!get_const_scalar(sel->inputs()->Get(1), sel_val))
          continue;
        const int cond_t = sel->inputs()->Get(0);
        const int cmp_oi = (cond_t >= 0 && cond_t < static_cast<int>(producer.size()))
                               ? producer[cond_t]
                               : -1;
        if (cmp_oi < 0)
          continue;
        const std::string cname = op_name(cmp_oi);
        const auto *cmp = sg->operators()->Get(cmp_oi);
        if (!cmp || !cmp->inputs() || cmp->inputs()->size() != 2)
          continue;
        double cmp_val = 0.0;
        bool upper = false;
        bool matched = false;
        if (cname == "FlexGreater" || cname == "FlexGreaterEqual") {
          if (cmp->inputs()->Get(0) == t_in &&
              get_const_scalar(cmp->inputs()->Get(1), cmp_val)) {
            upper = true;
            matched = true;
          } else if (cmp->inputs()->Get(1) == t_in &&
                     get_const_scalar(cmp->inputs()->Get(0), cmp_val)) {
            upper = false;
            matched = true;
          }
        } else if (cname == "FlexLess" || cname == "FlexLessEqual") {
          if (cmp->inputs()->Get(0) == t_in &&
              get_const_scalar(cmp->inputs()->Get(1), cmp_val)) {
            upper = false;
            matched = true;
          } else if (cmp->inputs()->Get(1) == t_in &&
                     get_const_scalar(cmp->inputs()->Get(0), cmp_val)) {
            upper = true;
            matched = true;
          }
        }
        if (matched && cmp_val == sel_val) {
          is_upper = upper;
          bound = sel_val;
          t_out = sel->outputs()->Get(0);
          return true;
        }
      }
      return false;
    };

    bool u1 = false, u2 = false;
    double b1 = 0.0, b2 = 0.0;
    int t_mid = -1, t_final = -1;
    if (!match_clamp_step(in_ut, u1, b1, t_mid))
      return false;
    if (!match_clamp_step(t_mid, u2, b2, t_final))
      return false;
    if (u1 == u2)
      return false;
    ut_max = u1 ? b1 : b2;
    ut_min = u1 ? b2 : b1;
    return ut_min < ut_max;
  }
};

} // namespace recoil_fb_detail

// ---------------------------------------------------------------------------
// Native Recoil Base Transform (replaces RecoilCalibrationHelper TFLite Flex)
// ---------------------------------------------------------------------------
class NativeRecoilTransform {
public:
  bool load(const std::string &filename, const std::string &func_name) {
    auto fb = tflite::FlatBufferModel::BuildFromFile(filename.c_str());
    if (!fb)
      return false;
    const tflite::Model *model = fb->GetModel();

    recoil_fb_detail::SubgraphView sg;
    if (!sg.init(model, func_name))
      return false;

    auto ins = sg.sorted_sig_inputs();
    auto outs = sg.sorted_sig_outputs();
    if (ins.size() != 3 || outs.size() != 3)
      return false;
    const int in_pt = ins[0];
    const int in_ut_para = ins[1];
    const int in_ut_perp = ins[2];
    const int out_para = outs[0];
    const int out_perp = outs[1];
    const int out_unc = outs[2];

    if (!sg.extract_pt_max(in_pt, pt_max_))
      return false;
    if (!sg.extract_ut_bounds(in_ut_para, ut_min_para_, ut_max_para_))
      return false;
    if (!sg.extract_ut_bounds(in_ut_perp, ut_min_perp_, ut_max_perp_))
      return false;

    // Find all FlexCumsum outputs in this subgraph.
    std::vector<int> cumsums;
    for (int oi = 0; oi < sg.n_ops; ++oi) {
      if (sg.op_name(oi) == "FlexCumsum") {
        const auto *op = sg.sg->operators()->Get(oi);
        if (op && op->outputs() && op->outputs()->size() >= 1) {
          cumsums.push_back(op->outputs()->Get(0));
        }
      }
    }

    auto anc_para = sg.ancestors(out_para);
    auto anc_perp = sg.ancestors(out_perp);

    // Helper: identify source (cdf) vs target (invcdf) among the 2 cumsums in
    // anc_out using the exact dataflow topology:
    //   invcdf_target gathers from tgt_cumsum using an index computed from
    //   cdf_source, so src_cumsum is an ancestor of that FlexGatherV2's index!
    auto identify_pair = [&](const std::unordered_set<int> &anc_out,
                             int &src_cumsum, int &tgt_cumsum) -> bool {
      std::vector<int> cands;
      for (int ct : cumsums) {
        if (anc_out.count(ct))
          cands.push_back(ct);
      }
      if (cands.size() != 2)
        return false;

      auto gathers_using = [&](int target_ct, int source_ct) -> bool {
        for (int coi : sg.consumers[target_ct]) {
          if (sg.op_name(coi) == "FlexGatherV2") {
            const auto *op = sg.sg->operators()->Get(coi);
            if (op && op->inputs() && op->inputs()->size() >= 2 &&
                op->inputs()->Get(0) == target_ct) {
              auto ianc = sg.ancestors(op->inputs()->Get(1));
              if (ianc.count(source_ct))
                return true;
            }
          }
        }
        return false;
      };

      const bool b_uses_a = gathers_using(cands[1], cands[0]);
      const bool a_uses_b = gathers_using(cands[0], cands[1]);
      if (b_uses_a && !a_uses_b) {
        src_cumsum = cands[0];
        tgt_cumsum = cands[1];
        return true;
      }
      if (a_uses_b && !b_uses_a) {
        src_cumsum = cands[1];
        tgt_cumsum = cands[0];
        return true;
      }
      return false;
    };

    int cs_src_para = -1, cs_tgt_para = -1;
    int cs_src_perp = -1, cs_tgt_perp = -1;
    if (!identify_pair(anc_para, cs_src_para, cs_tgt_para))
      return false;
    if (!identify_pair(anc_perp, cs_src_perp, cs_tgt_perp))
      return false;

    if (!sg.extract_fit_from_cumsum(cs_src_para, src_para_))
      return false;
    if (!sg.extract_fit_from_cumsum(cs_tgt_para, tgt_para_))
      return false;
    if (!sg.extract_fit_from_cumsum(cs_src_perp, src_perp_))
      return false;
    if (!sg.extract_fit_from_cumsum(cs_tgt_perp, tgt_perp_))
      return false;

    // Extract the 4 vscaled matrices in exact output order by traversing the
    // ConcatV2 tree from out_unc!
    std::vector<int> vscaled_tensors;
    use_exp_weights_ = false;
    max_log_weight_ = 700.0;

    auto collect_vscaled = [&](auto &&self, int tidx) -> void {
      int poi = sg.producer[tidx];
      if (poi < 0)
        return;
      const std::string name = sg.op_name(poi);
      const auto *op = sg.sg->operators()->Get(poi);
      if (!op || !op->inputs())
        return;
      if (name == "FlexConcatV2") {
        // Inputs 0 .. n-2 are concatenated slices in order (last input is axis).
        const size_t nin = op->inputs()->size();
        for (size_t i = 0; i + 1 < nin; ++i) {
          self(self, op->inputs()->Get(i));
        }
      } else if (name == "FlexIdentity" || name == "FlexReshape" ||
                 name == "FlexNeg" || name == "FlexAddV2" ||
                 name == "FlexMaximum") {
        // Follow non-const input(s)
        for (int ii : *op->inputs()) {
          double dummy = 0.0;
          if (!sg.get_const_scalar(ii, dummy))
            self(self, ii);
        }
      } else if (name == "FlexMinimum") {
        for (int ii : *op->inputs()) {
          double cval = 0.0;
          if (sg.get_const_scalar(ii, cval) && cval > 0.0) {
            max_log_weight_ = cval;
          } else {
            self(self, ii);
          }
        }
      } else if (name == "FlexExp") {
        use_exp_weights_ = true;
        self(self, op->inputs()->Get(0));
      } else if (name == "FlexSelectV2") {
        // SelectV2(cond, a, b): one of (a, b) is constant ones, follow the non-const branch
        int a = op->inputs()->Get(1);
        int b = op->inputs()->Get(2);
        std::vector<double> tmp;
        if (!sg.get_const_f64(a, tmp))
          self(self, a);
        else if (!sg.get_const_f64(b, tmp))
          self(self, b);
      } else if (name == "FlexMatMul") {
        if (op->inputs()->size() >= 2) {
          vscaled_tensors.push_back(op->inputs()->Get(1));
        }
      }
    };
    collect_vscaled(collect_vscaled, out_unc);

    if (vscaled_tensors.size() != 4)
      return false;

    auto load_vscaled = [&](int ti, RecoilFit1D &fit) -> bool {
      auto sh = sg.tensor_shape(ti);
      if (sh.size() != 2 ||
          static_cast<size_t>(sh[0]) != fit.nq * fit.nk || sh[1] < 1) {
        return false;
      }
      std::vector<double> vals;
      if (!sg.get_const_f64(ti, vals) ||
          vals.size() != static_cast<size_t>(sh[0]) * static_cast<size_t>(sh[1])) {
        return false;
      }
      fit.neig = static_cast<size_t>(sh[1]);
      fit.vscaled.resize(static_cast<Eigen::Index>(sh[0]),
                         static_cast<Eigen::Index>(sh[1]));
      std::memcpy(fit.vscaled.data(), vals.data(), vals.size() * sizeof(double));
      return true;
    };

    if (!load_vscaled(vscaled_tensors[0], src_para_))
      return false;
    if (!load_vscaled(vscaled_tensors[1], tgt_para_))
      return false;
    if (!load_vscaled(vscaled_tensors[2], src_perp_))
      return false;
    if (!load_vscaled(vscaled_tensors[3], tgt_perp_))
      return false;

    nstat_ = src_para_.neig + tgt_para_.neig + src_perp_.neig + tgt_perp_.neig;
    loaded_ = true;
    return true;
  }

  bool is_loaded() const noexcept { return loaded_; }
  size_t nstat() const noexcept { return nstat_; }

  // Evaluate corrected (ut_para_corr, ut_perp_corr) WITHOUT uncertainty weights.
  inline void evaluate_no_unc(double pt, double ut_para, double ut_perp,
                              double &out_para,
                              double &out_perp) const noexcept {
    const double pt_c = (pt > pt_max_) ? pt_max_ : pt;

    if (ut_para >= ut_max_para_ || ut_para <= ut_min_para_) {
      out_para = ut_para;
    } else {
      RecoilFit1D::QuantileState st_src, st_tgt;
      src_para_.compute_quantiles(pt_c, st_src);
      tgt_para_.compute_quantiles(pt_c, st_tgt);
      const double cdf = src_para_.eval_cdf(st_src, ut_para);
      out_para = tgt_para_.eval_invcdf(st_tgt, cdf);
    }

    if (ut_perp >= ut_max_perp_ || ut_perp <= ut_min_perp_) {
      out_perp = ut_perp;
    } else {
      RecoilFit1D::QuantileState st_src, st_tgt;
      src_perp_.compute_quantiles(pt_c, st_src);
      tgt_perp_.compute_quantiles(pt_c, st_tgt);
      const double cdf = src_perp_.eval_cdf(st_src, ut_perp);
      out_perp = tgt_perp_.eval_invcdf(st_tgt, cdf);
    }
  }

  // Evaluate corrected (ut_para_corr, ut_perp_corr) AND all nstat_ unc weights.
  inline void evaluate_with_unc(double pt, double ut_para, double ut_perp,
                                double &out_para, double &out_perp,
                                double *unc_weights) const noexcept {
    const double pt_c = (pt > pt_max_) ? pt_max_ : pt;

    auto eval_comp = [&](const RecoilFit1D &src, const RecoilFit1D &tgt,
                         double ut, double ut_min, double ut_max,
                         double &out_u, double *w_out) noexcept {
      const size_t n_comp = src.neig + tgt.neig;
      if (ut >= ut_max || ut <= ut_min) {
        out_u = ut;
        for (size_t i = 0; i < n_comp; ++i)
          w_out[i] = 1.0;
        return;
      }

      RecoilFit1D::QuantileState st_src, st_tgt;
      src.compute_quantiles(pt_c, st_src);
      tgt.compute_quantiles(pt_c, st_tgt);
      const double cdf = src.eval_cdf(st_src, ut);
      out_u = tgt.eval_invcdf(st_tgt, cdf);

      const double pdf_s = src.eval_pdf_and_eig_grad(
          st_src, ut, -1.0, use_exp_weights_, w_out);
      const double pdf_t = tgt.eval_pdf_and_eig_grad(
          st_tgt, out_u, +1.0, use_exp_weights_, w_out + src.neig);

      if (use_exp_weights_) {
        if (!(pdf_s > 0.0) || !(pdf_t > 0.0)) {
          for (size_t i = 0; i < n_comp; ++i)
            w_out[i] = 1.0;
        } else {
          for (size_t i = 0; i < n_comp; ++i) {
            double lw = std::clamp(w_out[i], -max_log_weight_, max_log_weight_);
            w_out[i] = std::exp(lw);
          }
        }
      } else {
        for (size_t i = 0; i < n_comp; ++i) {
          w_out[i] = 1.0 + w_out[i];
        }
      }
    };

    eval_comp(src_para_, tgt_para_, ut_para, ut_min_para_, ut_max_para_,
              out_para, unc_weights);
    eval_comp(src_perp_, tgt_perp_, ut_perp, ut_min_perp_, ut_max_perp_,
              out_perp, unc_weights + src_para_.neig + tgt_para_.neig);
  }

private:
  bool loaded_ = false;
  bool use_exp_weights_ = false;
  double max_log_weight_ = 700.0;
  double pt_max_ = 500.0;
  double ut_min_para_ = -80.0, ut_max_para_ = 80.0;
  double ut_min_perp_ = -80.0, ut_max_perp_ = 80.0;
  size_t nstat_ = 0;

  RecoilFit1D src_para_;
  RecoilFit1D tgt_para_;
  RecoilFit1D src_perp_;
  RecoilFit1D tgt_perp_;
};

// ---------------------------------------------------------------------------
// Native Recoil Systematic Evaluator (replaces RecoilCalibrationSystematicHelper)
// ---------------------------------------------------------------------------
class NativeRecoilSystematic {
public:
  struct Factor {
    RecoilFit1D fit;
    bool is_numerator = true;
    bool uses_ut_corr = true;
  };

  bool load(const std::string &filename, const std::string &func_name) {
    auto fb = tflite::FlatBufferModel::BuildFromFile(filename.c_str());
    if (!fb)
      return false;
    const tflite::Model *model = fb->GetModel();

    recoil_fb_detail::SubgraphView sg;
    if (!sg.init(model, func_name))
      return false;

    auto ins = sg.sorted_sig_inputs();
    auto outs = sg.sorted_sig_outputs();
    if (ins.size() != 3 || outs.size() != 1)
      return false;
    const int in_pt = ins[0];
    const int in_ut = ins[1];
    const int in_ut_corr = ins[2];
    const int out_w = outs[0];

    if (!sg.extract_pt_max(in_pt, pt_max_))
      return false;
    if (!sg.extract_ut_bounds(in_ut, ut_min_, ut_max_))
      return false;

    // Walk back from out_w through FlexIdentity / FlexSelectV2 to reach the
    // weight expression (a product/quotient of 2 or 4 pdf(...) terms).
    int weight_t = out_w;
    for (int step = 0; step < 8 && weight_t >= 0; ++step) {
      int poi = sg.producer[weight_t];
      if (poi < 0)
        break;
      const std::string name = sg.op_name(poi);
      const auto *op = sg.sg->operators()->Get(poi);
      if (name == "FlexIdentity") {
        weight_t = op->inputs()->Get(0);
      } else if (name == "FlexSelectV2") {
        // SelectV2(valid, weight, 1.0)
        int a = op->inputs()->Get(1);
        int b = op->inputs()->Get(2);
        double dummy = 0.0;
        weight_t = sg.get_const_scalar(a, dummy) ? b : a;
      } else {
        break;
      }
    }

    // Recursively decompose Mul / RealDiv tree into (tensor, is_numerator) leaves,
    // where each leaf is a single pdf(fit, pt, ut_or_ut_corr) subgraph containing
    // exactly one FlexCumsum!
    std::vector<std::pair<int, bool>> leaves;
    auto decompose = [&](auto &&self, int tidx, bool is_num) -> void {
      int poi = sg.producer[tidx];
      if (poi < 0)
        return;
      const std::string name = sg.op_name(poi);
      const auto *op = sg.sg->operators()->Get(poi);
      if (!op || !op->inputs())
        return;
      if (name == "FlexRealDiv" && op->inputs()->size() == 2) {
        // Only split if BOTH sides depend on a FlexCumsum (i.e. ratio of pdfs,
        // NOT internal PCHIP RealDiv!).
        auto anc0 = sg.ancestors(op->inputs()->Get(0));
        auto anc1 = sg.ancestors(op->inputs()->Get(1));
        bool c0 = false, c1 = false;
        for (int t : anc0) {
          if (sg.producer[t] >= 0 && sg.op_name(sg.producer[t]) == "FlexCumsum") {
            c0 = true;
            break;
          }
        }
        for (int t : anc1) {
          if (sg.producer[t] >= 0 && sg.op_name(sg.producer[t]) == "FlexCumsum") {
            c1 = true;
            break;
          }
        }
        if (c0 && c1) {
          self(self, op->inputs()->Get(0), is_num);
          self(self, op->inputs()->Get(1), !is_num);
          return;
        }
      } else if (name == "FlexMul" && op->inputs()->size() == 2) {
        auto anc0 = sg.ancestors(op->inputs()->Get(0));
        auto anc1 = sg.ancestors(op->inputs()->Get(1));
        bool c0 = false, c1 = false;
        for (int t : anc0) {
          if (sg.producer[t] >= 0 && sg.op_name(sg.producer[t]) == "FlexCumsum") {
            c0 = true;
            break;
          }
        }
        for (int t : anc1) {
          if (sg.producer[t] >= 0 && sg.op_name(sg.producer[t]) == "FlexCumsum") {
            c1 = true;
            break;
          }
        }
        if (c0 && c1) {
          self(self, op->inputs()->Get(0), is_num);
          self(self, op->inputs()->Get(1), is_num);
          return;
        }
      }
      leaves.emplace_back(tidx, is_num);
    };
    decompose(decompose, weight_t, true);

    if (leaves.size() != 2 && leaves.size() != 4)
      return false;

    factors_.clear();
    factors_.reserve(leaves.size());
    for (auto [lt, is_num] : leaves) {
      auto anc = sg.ancestors(lt);
      int cs_t = -1;
      int cs_count = 0;
      for (int t : anc) {
        if (sg.producer[t] >= 0 && sg.op_name(sg.producer[t]) == "FlexCumsum") {
          cs_t = t;
          cs_count++;
        }
      }
      if (cs_count != 1)
        return false;

      const bool uses_ut = anc.count(in_ut) > 0;
      const bool uses_ut_corr = anc.count(in_ut_corr) > 0;
      if (uses_ut == uses_ut_corr)
        return false;

      Factor f;
      f.is_numerator = is_num;
      f.uses_ut_corr = uses_ut_corr;
      if (!sg.extract_fit_from_cumsum(cs_t, f.fit))
        return false;
      factors_.push_back(std::move(f));
    }

    loaded_ = true;
    return true;
  }

  bool is_loaded() const noexcept { return loaded_; }

  inline double evaluate(double pt, double ut, double ut_corr) const noexcept {
    if (ut >= ut_max_ || ut <= ut_min_) {
      return 1.0;
    }
    const double pt_c = (pt > pt_max_) ? pt_max_ : pt;
    double num = 1.0;
    double den = 1.0;
    RecoilFit1D::QuantileState st;
    for (const auto &f : factors_) {
      f.fit.compute_quantiles(pt_c, st);
      const double u = f.uses_ut_corr ? ut_corr : ut;
      const double pdf = f.fit.eval_pdf(st, u);
      if (f.is_numerator) {
        num *= pdf;
      } else {
        den *= pdf;
      }
    }
    const double w = num / den;
    return std::isfinite(w) ? w : 1.0;
  }

private:
  bool loaded_ = false;
  double pt_max_ = 500.0;
  double ut_min_ = -80.0;
  double ut_max_ = 80.0;
  std::vector<Factor> factors_;
};

// ---------------------------------------------------------------------------
// Native Recoil PDF Evaluator (replaces RecoilCalibrationUncertaintyHelper)
// ---------------------------------------------------------------------------
class NativeRecoilPdf {
public:
  bool load(const std::string &filename, const std::string &func_name) {
    auto fb = tflite::FlatBufferModel::BuildFromFile(filename.c_str());
    if (!fb)
      return false;
    const tflite::Model *model = fb->GetModel();

    recoil_fb_detail::SubgraphView sg;
    if (!sg.init(model, func_name))
      return false;

    auto ins = sg.sorted_sig_inputs();
    auto outs = sg.sorted_sig_outputs();
    if (ins.size() != 2 || outs.size() != 1)
      return false;
    const int in_pt = ins[0];
    const int in_ut = ins[1];

    if (!sg.extract_pt_max(in_pt, pt_max_))
      return false;
    // Verify the signature's explicit two-step SelectV2 clamp on in_ut so
    // evaluate() only clamps when the exported TF graph clamps ut before pdf().
    if (!sg.extract_ut_clamp_bounds(in_ut, ut_min_, ut_max_))
      return false;

    int cs_t = -1;
    int cs_count = 0;
    for (int oi = 0; oi < sg.n_ops; ++oi) {
      if (sg.op_name(oi) == "FlexCumsum") {
        cs_t = sg.sg->operators()->Get(oi)->outputs()->Get(0);
        cs_count++;
      }
    }
    if (cs_count != 1)
      return false;
    if (!sg.extract_fit_from_cumsum(cs_t, fit_))
      return false;

    loaded_ = true;
    return true;
  }

  bool is_loaded() const noexcept { return loaded_; }

  inline double evaluate(double pt, double ut) const noexcept {
    const double pt_c = (pt > pt_max_) ? pt_max_ : pt;
    const double ut_c = std::clamp(ut, ut_min_, ut_max_);
    RecoilFit1D::QuantileState st;
    fit_.compute_quantiles(pt_c, st);
    return fit_.eval_pdf(st, ut_c);
  }

private:
  bool loaded_ = false;
  double pt_max_ = 500.0;
  double ut_min_ = -80.0;
  double ut_max_ = 80.0;
  RecoilFit1D fit_;
};

// Lightweight FlatBuffer metadata readers for recoil_tools.py so it does not
// need to import TensorFlow or instantiate TfLiteFlexDelegate just to inspect
// nstat and signature names.
inline int64_t read_recoil_meta_nstat(const std::string &filename) {
  auto fb = tflite::FlatBufferModel::BuildFromFile(filename.c_str());
  if (!fb)
    return -1;
  const tflite::Model *model = fb->GetModel();
  recoil_fb_detail::SubgraphView sg;
  if (!sg.init(model, "meta"))
    return -1;
  auto outs = sg.sorted_sig_outputs();
  if (outs.size() != 1)
    return -1;
  int ti = outs[0];
  // Follow FlexIdentity back to the int64 constant tensor.
  for (int step = 0; step < 8 && ti >= 0; ++step) {
    const auto *t = sg.sg->tensors()->Get(ti);
    if (t && t->type() == tflite::TensorType_INT64) {
      uint32_t bi = t->buffer();
      if (bi < model->buffers()->size()) {
        const auto *buf = model->buffers()->Get(bi);
        if (buf && buf->data() && buf->data()->size() == sizeof(int64_t)) {
          int64_t val = 0;
          std::memcpy(&val, buf->data()->data(), sizeof(int64_t));
          return val;
        }
      }
    }
    int poi = sg.producer[ti];
    if (poi < 0)
      break;
    const auto *op = sg.sg->operators()->Get(poi);
    if (!op || !op->inputs() || op->inputs()->size() < 1)
      break;
    ti = op->inputs()->Get(0);
  }
  return -1;
}

inline std::vector<std::pair<std::string, int>>
list_recoil_syst_signatures(const std::string &filename) {
  std::vector<std::pair<std::string, int>> res;
  auto fb = tflite::FlatBufferModel::BuildFromFile(filename.c_str());
  if (!fb)
    return res;
  const tflite::Model *model = fb->GetModel();
  if (!model || !model->signature_defs())
    return res;
  for (const auto *sd : *model->signature_defs()) {
    if (!sd || !sd->signature_key())
      continue;
    std::string key = sd->signature_key()->str();
    if (key.rfind("syst_", 0) == 0) {
      int nin = sd->inputs() ? static_cast<int>(sd->inputs()->size()) : 0;
      res.emplace_back(std::move(key), nin);
    }
  }
  std::sort(res.begin(), res.end());
  return res;
}

} // namespace wrem

#endif
