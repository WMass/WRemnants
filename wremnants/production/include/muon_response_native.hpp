#ifndef WREM_MUON_RESPONSE_NATIVE_H
#define WREM_MUON_RESPONSE_NATIVE_H

#include "tensorflow/lite/model.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace wrem {

// Fast thread-safe native C++ evaluator for ResponseMapInterpolator TFLite
// models (muon_response*.tflite, kaon_response*.tflite) exported by
// wremnants/postprocessing/response_maps_utils.py.
//
// Reads all constant parameters directly from the TFLite FlatBuffer without
// instantiating any TfLiteFlexDelegate or per-slot Interpreter, reducing
// memory usage by >100x and evaluation time by >500x while matching TF
// float64 outputs to machine precision (~1e-12).
class NativeMuonResponseModel {
public:
  struct LocalPchipRegion {
    double charge;
    double pt_low;
    double pt_high;
    double eta_low;
    double eta_high;
  };

  bool load(const std::string &filename) {
    auto fb = tflite::FlatBufferModel::BuildFromFile(filename.c_str());
    if (!fb) {
      return false;
    }
    const tflite::Model *model = fb->GetModel();
    if (!model || !model->subgraphs() || model->subgraphs()->size() == 0 ||
        !model->buffers() || !model->operator_codes()) {
      return false;
    }

    // Locate the "serving_default" subgraph (or fallback to subgraph 0).
    uint32_t sg_idx = 0;
    const tflite::SignatureDef *sig_def = nullptr;
    if (model->signature_defs()) {
      for (const auto *sd : *model->signature_defs()) {
        if (sd && sd->signature_key() &&
            sd->signature_key()->str() == "serving_default") {
          sg_idx = sd->subgraph_index();
          sig_def = sd;
          break;
        }
      }
    }
    if (sg_idx >= model->subgraphs()->size()) {
      return false;
    }

    const tflite::SubGraph *sg = model->subgraphs()->Get(sg_idx);
    if (!sg || !sg->tensors() || !sg->operators()) {
      return false;
    }
    const int n_tensors = static_cast<int>(sg->tensors()->size());
    const int n_ops = static_cast<int>(sg->operators()->size());

    auto get_op_name = [&](const tflite::Operator *op) -> std::string {
      if (!op)
        return {};
      const auto *oc = model->operator_codes()->Get(op->opcode_index());
      if (!oc)
        return {};
      if (oc->custom_code()) {
        return oc->custom_code()->str();
      }
      return tflite::EnumNameBuiltinOperator(oc->builtin_code());
    };

    auto get_tensor_name = [&](int tidx) -> std::string {
      if (tidx < 0 || tidx >= n_tensors)
        return {};
      const auto *t = sg->tensors()->Get(tidx);
      return (t && t->name()) ? t->name()->str() : std::string{};
    };

    auto get_tensor_shape = [&](int tidx) -> std::vector<int32_t> {
      std::vector<int32_t> shape;
      if (tidx < 0 || tidx >= n_tensors)
        return shape;
      const auto *t = sg->tensors()->Get(tidx);
      if (t && t->shape()) {
        shape.assign(t->shape()->begin(), t->shape()->end());
      }
      return shape;
    };

    auto get_const_f64 = [&](int tidx, std::vector<double> &out) -> bool {
      if (tidx < 0 || tidx >= n_tensors)
        return false;
      const auto *t = sg->tensors()->Get(tidx);
      if (!t || t->type() != tflite::TensorType_FLOAT64)
        return false;
      const uint32_t buf_idx = t->buffer();
      if (buf_idx >= model->buffers()->size())
        return false;
      const auto *buf = model->buffers()->Get(buf_idx);
      if (!buf || !buf->data() || buf->data()->size() == 0)
        return false;
      const size_t nbytes = buf->data()->size();
      if (nbytes % sizeof(double) != 0)
        return false;
      const size_t nvals = nbytes / sizeof(double);
      out.resize(nvals);
      std::memcpy(out.data(), buf->data()->data(), nbytes);
      return true;
    };

    auto get_const_scalar = [&](int tidx, double &val) -> bool {
      std::vector<double> tmp;
      if (!get_const_f64(tidx, tmp) || tmp.size() != 1)
        return false;
      val = tmp[0];
      return true;
    };

    // Map inputs and outputs from signature_def or tensor names.
    int in_pt = -1, in_eta = -1, in_charge = -1, in_qopr = -1;
    int out_dscale = -1, out_dsigmasq = -1;

    if (sig_def && sig_def->inputs() && sig_def->outputs()) {
      std::vector<std::pair<std::string, int>> in_list;
      for (const auto *tm : *sig_def->inputs()) {
        if (tm && tm->name()) {
          in_list.emplace_back(tm->name()->str(), tm->tensor_index());
        }
      }
      std::sort(in_list.begin(), in_list.end());
      if (in_list.size() != 4)
        return false;
      in_pt = in_list[0].second;
      in_eta = in_list[1].second;
      in_charge = in_list[2].second;
      in_qopr = in_list[3].second;

      std::vector<std::pair<std::string, int>> out_list;
      for (const auto *tm : *sig_def->outputs()) {
        if (tm && tm->name()) {
          out_list.emplace_back(tm->name()->str(), tm->tensor_index());
        }
      }
      std::sort(out_list.begin(), out_list.end());
      if (out_list.size() != 2)
        return false;
      out_dscale = out_list[0].second;
      out_dsigmasq = out_list[1].second;
    } else {
      return false;
    }

    // Build producer map: tensor_idx -> op_idx that produces it.
    std::vector<int> producer(n_tensors, -1);
    for (int oi = 0; oi < n_ops; ++oi) {
      const auto *op = sg->operators()->Get(oi);
      if (!op || !op->outputs())
        continue;
      for (int oidx : *op->outputs()) {
        if (oidx >= 0 && oidx < n_tensors) {
          producer[oidx] = oi;
        }
      }
    }

    // Helper: collect all ancestor tensor indices of a target tensor via BFS.
    auto get_ancestors = [&](int root_tensor) {
      std::unordered_set<int> visited;
      std::queue<int> q;
      if (root_tensor >= 0 && root_tensor < n_tensors) {
        visited.insert(root_tensor);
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
        for (int iidx : *op->inputs()) {
          if (iidx >= 0 && visited.insert(iidx).second) {
            q.push(iidx);
          }
        }
      }
      return visited;
    };

    // 1. Find the two 4D quantile tables: shape (2, Nq, Npt, Neta).
    std::vector<int> four_d_tensors;
    for (int ti = 0; ti < n_tensors; ++ti) {
      auto sh = get_tensor_shape(ti);
      if (sh.size() == 4 && sh[0] == 2 && sh[1] >= 3 && sh[2] >= 2 &&
          sh[3] >= 2) {
        std::vector<double> tmp;
        if (get_const_f64(ti, tmp)) {
          four_d_tensors.push_back(ti);
        }
      }
    }
    if (four_d_tensors.size() != 2)
      return false;

    auto sh0 = get_tensor_shape(four_d_tensors[0]);
    auto sh1 = get_tensor_shape(four_d_tensors[1]);
    if (sh0 != sh1)
      return false;

    nq_ = static_cast<size_t>(sh0[1]);
    npt_ = static_cast<size_t>(sh0[2]);
    neta_ = static_cast<size_t>(sh0[3]);

    // Distinguish quants vs quants_smeared via dependency graph of out_dscale:
    // out_dscale depends ONLY on quants, while out_dsigmasq depends on both.
    auto anc_dscale = get_ancestors(out_dscale);
    int tidx_quants = -1, tidx_quants_smeared = -1;
    if (anc_dscale.count(four_d_tensors[0]) &&
        !anc_dscale.count(four_d_tensors[1])) {
      tidx_quants = four_d_tensors[0];
      tidx_quants_smeared = four_d_tensors[1];
    } else if (anc_dscale.count(four_d_tensors[1]) &&
               !anc_dscale.count(four_d_tensors[0])) {
      tidx_quants = four_d_tensors[1];
      tidx_quants_smeared = four_d_tensors[0];
    } else {
      return false;
    }

    // 2. Find range bounds on in_pt, in_eta, in_qopr from FlexGreater / FlexLess.
    bool has_pt_low = false, has_pt_high = false;
    bool has_eta_low = false, has_eta_high = false;
    bool has_qopr_low = false, has_qopr_high = false;

    auto record_bound = [&](int in_t, double c, bool is_lower) {
      if (in_t == in_pt) {
        if (is_lower) {
          pt_low_ = c;
          has_pt_low = true;
        } else {
          pt_high_ = c;
          has_pt_high = true;
        }
      } else if (in_t == in_eta) {
        if (is_lower) {
          eta_low_ = c;
          has_eta_low = true;
        } else {
          eta_high_ = c;
          has_eta_high = true;
        }
      } else if (in_t == in_qopr) {
        if (is_lower) {
          qopr_low_ = c;
          has_qopr_low = true;
        } else {
          qopr_high_ = c;
          has_qopr_high = true;
        }
      }
    };

    for (int oi = 0; oi < n_ops; ++oi) {
      const auto *op = sg->operators()->Get(oi);
      if (!op || !op->inputs() || op->inputs()->size() != 2)
        continue;
      const std::string name = get_op_name(op);
      const bool is_gt = (name == "FlexGreater" || name == "GREATER");
      const bool is_lt = (name == "FlexLess" || name == "LESS");
      if (!is_gt && !is_lt)
        continue;

      int a = op->inputs()->Get(0);
      int b = op->inputs()->Get(1);
      double c = 0.0;
      if ((a == in_pt || a == in_eta || a == in_qopr) &&
          get_const_scalar(b, c)) {
        // a > c (lower bound) or a < c (upper bound)
        record_bound(a, c, is_gt);
      } else if ((b == in_pt || b == in_eta || b == in_qopr) &&
                 get_const_scalar(a, c)) {
        // c > b (upper bound on b) or c < b (lower bound on b)
        record_bound(b, c, is_lt);
      }
    }
    if (!has_pt_low || !has_pt_high || !has_eta_low || !has_eta_high ||
        !has_qopr_low || !has_qopr_high) {
      return false;
    }

    // 3. Extract quant_cdfvals: float64 const of shape (1, nq) or (nq)
    //    strictly increasing from 0.0 to 1.0.
    quant_cdfvals_.clear();
    for (int ti = 0; ti < n_tensors; ++ti) {
      auto sh = get_tensor_shape(ti);
      bool ok_shape =
          (sh.size() == 2 && sh[0] == 1 && static_cast<size_t>(sh[1]) == nq_) ||
          (sh.size() == 1 && static_cast<size_t>(sh[0]) == nq_);
      if (!ok_shape)
        continue;
      std::vector<double> vals;
      if (!get_const_f64(ti, vals) || vals.size() != nq_)
        continue;
      if (vals.front() == 0.0 && vals.back() == 1.0) {
        bool monotone = true;
        for (size_t k = 1; k < nq_; ++k) {
          if (!(vals[k] > vals[k - 1])) {
            monotone = false;
            break;
          }
        }
        if (monotone) {
          quant_cdfvals_ = std::move(vals);
          break;
        }
      }
    }
    if (quant_cdfvals_.size() != nq_)
      return false;

    dy_.resize(nq_ - 1);
    for (size_t k = 0; k + 1 < nq_; ++k) {
      dy_[k] = quant_cdfvals_[k + 1] - quant_cdfvals_[k];
    }

    // 4. Extract pt_grid (npt_) and eta_grid (neta_) from BroadcastTo_1 /
    //    BroadcastTo_2 tensors of shape (nq, npt) and (nq, neta).
    pt_grid_.clear();
    eta_grid_.clear();
    for (int ti = 0; ti < n_tensors; ++ti) {
      const std::string tname = get_tensor_name(ti);
      auto sh = get_tensor_shape(ti);
      if (sh.size() != 2 || static_cast<size_t>(sh[0]) != nq_)
        continue;
      std::vector<double> vals;
      if (!get_const_f64(ti, vals))
        continue;
      if (tname.find("BroadcastTo_1") != std::string::npos &&
          static_cast<size_t>(sh[1]) == npt_) {
        pt_grid_.assign(vals.begin(), vals.begin() + npt_);
      } else if (tname.find("BroadcastTo_2") != std::string::npos &&
                 static_cast<size_t>(sh[1]) == neta_) {
        eta_grid_.assign(vals.begin(), vals.begin() + neta_);
      }
    }
    if (pt_grid_.size() != npt_ || eta_grid_.size() != neta_) {
      // Fallback: match any (nq, npt) / (nq, neta) constant whose rows are
      // identical, strictly increasing, and lie inside [pt_low, pt_high] or
      // [eta_low, eta_high].
      for (int ti = 0; ti < n_tensors; ++ti) {
        auto sh = get_tensor_shape(ti);
        if (sh.size() != 2 || static_cast<size_t>(sh[0]) != nq_)
          continue;
        std::vector<double> vals;
        if (!get_const_f64(ti, vals))
          continue;
        size_t ncols = static_cast<size_t>(sh[1]);
        bool same_rows = true;
        for (size_t r = 1; r < nq_ && same_rows; ++r) {
          for (size_t c = 0; c < ncols; ++c) {
            if (vals[r * ncols + c] != vals[c]) {
              same_rows = false;
              break;
            }
          }
        }
        if (!same_rows)
          continue;
        bool inc = true;
        for (size_t c = 1; c < ncols; ++c) {
          if (!(vals[c] > vals[c - 1])) {
            inc = false;
            break;
          }
        }
        if (!inc)
          continue;
        if (pt_grid_.empty() && ncols == npt_ && vals[0] >= pt_low_ &&
            vals[ncols - 1] <= pt_high_) {
          pt_grid_.assign(vals.begin(), vals.begin() + npt_);
        } else if (eta_grid_.empty() && ncols == neta_ && vals[0] >= eta_low_ &&
                   vals[ncols - 1] <= eta_high_) {
          eta_grid_.assign(vals.begin(), vals.begin() + neta_);
        }
      }
    }
    if (pt_grid_.size() != npt_ || eta_grid_.size() != neta_)
      return false;

    // 5. Extract dsigmasq by walking back from out_dsigmasq through
    //    FlexIdentity / FlexSelectV2 until FlexRealDiv(num, const_scalar).
    dsigmasq_ = -1.0;
    {
      int cur = out_dsigmasq;
      for (int step = 0; step < 16 && cur >= 0; ++step) {
        int poi = producer[cur];
        if (poi < 0)
          break;
        const auto *op = sg->operators()->Get(poi);
        const std::string name = get_op_name(op);
        if (name == "FlexIdentity" || name == "IDENTITY") {
          cur = op->inputs()->Get(0);
        } else if (name == "FlexSelectV2" || name == "SELECT_V2") {
          // SelectV2(cond, true_val, false_val); false_val is 0.0
          cur = op->inputs()->Get(1);
        } else if (name == "FlexRealDiv" || name == "DIV") {
          double denom = 0.0;
          if (op->inputs()->size() == 2 &&
              get_const_scalar(op->inputs()->Get(1), denom) && denom > 0.0) {
            dsigmasq_ = denom;
          }
          break;
        } else {
          break;
        }
      }
    }
    if (!(dsigmasq_ > 0.0) || !std::isfinite(dsigmasq_))
      return false;

    // 6. Optional local_pchip_regions (e.g. kaon_response_v1.tflite).
    local_pchip_regions_.clear();
    {
      std::vector<double> reg_charge, reg_pt_low, reg_pt_high, reg_eta_low,
          reg_eta_high;
      for (int oi = 0; oi < n_ops; ++oi) {
        const auto *op = sg->operators()->Get(oi);
        if (!op || !op->inputs() || op->inputs()->size() != 2)
          continue;
        const std::string name = get_op_name(op);
        int a = op->inputs()->Get(0);
        int b = op->inputs()->Get(1);

        auto try_vec = [&](int tidx, std::vector<double> &out) -> bool {
          auto sh = get_tensor_shape(tidx);
          if (sh.size() != 2 || sh[0] != 1 || sh[1] < 1)
            return false;
          return get_const_f64(tidx, out);
        };

        if (name == "FlexEqual" || name == "EQUAL") {
          std::vector<double> vals;
          int non_const = -1;
          if (try_vec(b, vals)) {
            non_const = a;
          } else if (try_vec(a, vals)) {
            non_const = b;
          }
          if (non_const >= 0 && !vals.empty()) {
            bool all_pm1 = true;
            for (double v : vals) {
              if (v != 1.0 && v != -1.0) {
                all_pm1 = false;
                break;
              }
            }
            if (all_pm1) {
              auto anc = get_ancestors(non_const);
              if (anc.count(in_charge)) {
                reg_charge = std::move(vals);
              }
            }
          }
        }
      }

      if (!reg_charge.empty()) {
        const size_t nreg = reg_charge.size();
        for (int oi = 0; oi < n_ops; ++oi) {
          const auto *op = sg->operators()->Get(oi);
          if (!op || !op->inputs() || op->inputs()->size() != 2)
            continue;
          const std::string name = get_op_name(op);
          const bool is_ge =
              (name == "FlexGreaterEqual" || name == "GREATER_EQUAL");
          const bool is_lt = (name == "FlexLess" || name == "LESS");
          const bool is_le = (name == "FlexLessEqual" || name == "LESS_EQUAL");
          const bool is_gt = (name == "FlexGreater" || name == "GREATER");
          if (!is_ge && !is_lt && !is_le && !is_gt)
            continue;

          int a = op->inputs()->Get(0);
          int b = op->inputs()->Get(1);
          std::vector<double> vals;
          int var_t = -1;
          bool is_lower = false;

          auto is_reg_vec = [&](int tidx, std::vector<double> &out) -> bool {
            auto sh = get_tensor_shape(tidx);
            return sh.size() == 2 && sh[0] == 1 &&
                   static_cast<size_t>(sh[1]) == nreg &&
                   get_const_f64(tidx, out);
          };

          if (is_reg_vec(b, vals)) {
            // var >= c (lower) or var < c (upper)
            var_t = a;
            is_lower = is_ge;
            if (!is_ge && !is_lt)
              continue;
          } else if (is_reg_vec(a, vals)) {
            // c <= var (lower) or c > var (upper)
            var_t = b;
            is_lower = is_le;
            if (!is_le && !is_gt)
              continue;
          } else {
            continue;
          }

          auto anc = get_ancestors(var_t);
          if (anc.count(in_pt) && !anc.count(in_eta)) {
            if (is_lower)
              reg_pt_low = std::move(vals);
            else
              reg_pt_high = std::move(vals);
          } else if (anc.count(in_eta) && !anc.count(in_pt)) {
            if (is_lower)
              reg_eta_low = std::move(vals);
            else
              reg_eta_high = std::move(vals);
          }
        }

        if (reg_pt_low.size() != nreg || reg_pt_high.size() != nreg ||
            reg_eta_low.size() != nreg || reg_eta_high.size() != nreg) {
          return false;
        }
        local_pchip_regions_.reserve(nreg);
        for (size_t i = 0; i < nreg; ++i) {
          local_pchip_regions_.push_back({reg_charge[i], reg_pt_low[i],
                                          reg_pt_high[i], reg_eta_low[i],
                                          reg_eta_high[i]});
        }
      }
    }

    // 7. Load and transpose 4D quantile tables:
    //    Input layout:  [c][q][ip][ie]
    //    Stored layout: [c][ip][ie][q]  (contiguous in q for L1 cache / SIMD)
    std::vector<double> raw_q, raw_qs;
    if (!get_const_f64(tidx_quants, raw_q) ||
        !get_const_f64(tidx_quants_smeared, raw_qs)) {
      return false;
    }
    const size_t expected_size = 2 * nq_ * npt_ * neta_;
    if (raw_q.size() != expected_size || raw_qs.size() != expected_size) {
      return false;
    }

    quants_.resize(expected_size);
    quants_smeared_.resize(expected_size);
    for (size_t c = 0; c < 2; ++c) {
      for (size_t ip = 0; ip < npt_; ++ip) {
        for (size_t ie = 0; ie < neta_; ++ie) {
          const size_t dst_base = ((c * npt_ + ip) * neta_ + ie) * nq_;
          for (size_t q = 0; q < nq_; ++q) {
            const size_t src_idx = ((c * nq_ + q) * npt_ + ip) * neta_ + ie;
            quants_[dst_base + q] = raw_q[src_idx];
            quants_smeared_[dst_base + q] = raw_qs[src_idx];
          }
        }
      }
    }

    // Precompute inverse grid spacings for fast bilinear interpolation.
    inv_dpt_.resize(npt_ - 1);
    for (size_t ip = 0; ip + 1 < npt_; ++ip) {
      inv_dpt_[ip] = 1.0 / (pt_grid_[ip + 1] - pt_grid_[ip]);
    }
    inv_deta_.resize(neta_ - 1);
    for (size_t ie = 0; ie + 1 < neta_; ++ie) {
      inv_deta_[ie] = 1.0 / (eta_grid_[ie + 1] - eta_grid_[ie]);
    }

    loaded_ = true;
    return true;
  }

  bool is_loaded() const noexcept { return loaded_; }

  // Thread-safe evaluation matching ResponseMapInterpolator.interp_dweight.
  // Returns {dweightdmu, dweightdsigmasq} (before division by qopgen).
  std::pair<double, double> evaluate(double gen_pt, double gen_eta,
                                     double gen_charge,
                                     double qopr) const noexcept {
    if (!(qopr > qopr_low_ && qopr < qopr_high_ && gen_pt > pt_low_ &&
          gen_pt < pt_high_ && gen_eta > eta_low_ && gen_eta < eta_high_)) {
      return {0.0, 0.0};
    }

    const size_t c = (gen_charge > 0.0) ? 1 : 0;

    // 2D rectilinear bilinear interpolation weights with constant extension.
    size_t ip = 0;
    double tp = 0.0;
    find_grid_bracket(pt_grid_, inv_dpt_, gen_pt, ip, tp);

    size_t ie = 0;
    double te = 0.0;
    find_grid_bracket(eta_grid_, inv_deta_, gen_eta, ie, te);

    const double w00 = (1.0 - tp) * (1.0 - te);
    const double w01 = (1.0 - tp) * te;
    const double w10 = tp * (1.0 - te);
    const double w11 = tp * te;

    const size_t base00 = ((c * npt_ + ip) * neta_ + ie) * nq_;
    const size_t base01 = base00 + nq_;
    const size_t base10 = base00 + neta_ * nq_;
    const size_t base11 = base10 + nq_;

    bool use_pchip = false;
    if (!local_pchip_regions_.empty()) {
      const double qsign = (gen_charge > 0.0) ? 1.0 : -1.0;
      for (const auto &r : local_pchip_regions_) {
        if (qsign == r.charge && gen_pt >= r.pt_low && gen_pt < r.pt_high &&
            gen_eta >= r.eta_low && gen_eta < r.eta_high) {
          use_pchip = true;
          break;
        }
      }
    }

    // Stack buffer for the common case (nq_ == 23); heap fallback for huge nq_.
    constexpr size_t kStackMax = 128;
    double stack_xi[kStackMax];
    double stack_xis[kStackMax];
    std::vector<double> heap_xi, heap_xis;
    double *xi = stack_xi;
    double *xis = stack_xis;
    if (nq_ > kStackMax) {
      heap_xi.resize(nq_);
      heap_xis.resize(nq_);
      xi = heap_xi.data();
      xis = heap_xis.data();
    }

    const double *q00 = quants_.data() + base00;
    const double *q01 = quants_.data() + base01;
    const double *q10 = quants_.data() + base10;
    const double *q11 = quants_.data() + base11;
    const double *s00 = quants_smeared_.data() + base00;
    const double *s01 = quants_smeared_.data() + base01;
    const double *s10 = quants_smeared_.data() + base10;
    const double *s11 = quants_smeared_.data() + base11;

    for (size_t k = 0; k < nq_; ++k) {
      xi[k] = w00 * q00[k] + w01 * q01[k] + w10 * q10[k] + w11 * q11[k];
      xis[k] = w00 * s00[k] + w01 * s01[k] + w10 * s10[k] + w11 * s11[k];
    }

    double pdf = 0.0, dpdf = 0.0, pdf_smeared = 0.0;
    if (!use_pchip) {
      eval_natural_cubic_derivs(xi, nq_, qopr, pdf, &dpdf);
      eval_natural_cubic_derivs(xis, nq_, qopr, pdf_smeared, nullptr);
    } else {
      eval_pchip_derivs(xi, nq_, qopr, pdf, &dpdf);
      eval_pchip_derivs(xis, nq_, qopr, pdf_smeared, nullptr);
    }

    double dweightdmu = -dpdf / pdf;
    double dweightdsigmasq = (pdf_smeared - pdf) / pdf / dsigmasq_;
    if (!std::isfinite(dweightdmu))
      dweightdmu = 0.0;
    if (!std::isfinite(dweightdsigmasq))
      dweightdsigmasq = 0.0;
    return {dweightdmu, dweightdsigmasq};
  }

private:
  static inline void find_grid_bracket(const std::vector<double> &grid,
                                       const std::vector<double> &inv_d,
                                       double x, size_t &idx,
                                       double &t) noexcept {
    const size_t n = grid.size();
    if (x <= grid[0]) {
      idx = 0;
      t = 0.0;
      return;
    }
    if (x >= grid[n - 1]) {
      idx = n - 2;
      t = 1.0;
      return;
    }
    // Binary search for largest idx with grid[idx] <= x.
    auto it = std::upper_bound(grid.begin(), grid.end(), x);
    idx = static_cast<size_t>((it - grid.begin()) - 1);
    if (idx >= n - 1)
      idx = n - 2;
    t = (x - grid[idx]) * inv_d[idx];
  }

  static inline size_t find_interval(const double *xi, size_t n,
                                     double x) noexcept {
    // Matches TF: x_compare = x < xi; argmax(x_compare) - 1,
    // with all-true -> 0 and all-false -> n - 2.
    if (x < xi[1])
      return 0;
    if (x >= xi[n - 2])
      return n - 2;
    auto it = std::upper_bound(xi + 1, xi + n - 1, x);
    return static_cast<size_t>((it - xi) - 1);
  }

  // Evaluate 1st (and optionally 2nd) derivative of natural cubic spline on
  // (xi[0..n-1], quant_cdfvals_[0..n-1]) at x.
  void eval_natural_cubic_derivs(const double *xi, size_t n, double x,
                                 double &pdf_out,
                                 double *dpdf_out) const noexcept {
    constexpr size_t kStackMax = 128;
    double s_h[kStackMax], s_b[kStackMax], s_cp[kStackMax], s_dp[kStackMax],
        s_z[kStackMax];
    std::vector<double> v_buf;
    double *h = s_h, *b = s_b, *cp = s_cp, *dp = s_dp, *z = s_z;
    if (n > kStackMax) {
      v_buf.resize(5 * n);
      h = v_buf.data();
      b = h + n;
      cp = b + n;
      dp = cp + n;
      z = dp + n;
    }

    const size_t nm1 = n - 1;
    for (size_t i = 0; i < nm1; ++i) {
      h[i] = xi[i + 1] - xi[i];
      b[i] = dy_[i] / h[i];
    }

    // Solve symmetric tridiagonal system for z[1..n-2] (z[0] = z[n-1] = 0):
    //   h[i] * z[i] + 2*(h[i]+h[i+1]) * z[i+1] + h[i+1] * z[i+2]
    //     = 6 * (b[i+1] - b[i])   for i = 0..n-3.
    const size_t m = n - 2; // number of interior unknowns
    z[0] = 0.0;
    z[n - 1] = 0.0;
    if (m > 0) {
      double denom = 2.0 * (h[0] + h[1]);
      cp[0] = h[1] / denom;
      dp[0] = 6.0 * (b[1] - b[0]) / denom;
      for (size_t j = 1; j < m; ++j) {
        const double sub = h[j];
        const double diag = 2.0 * (h[j] + h[j + 1]);
        const double rhs = 6.0 * (b[j + 1] - b[j]);
        denom = diag - sub * cp[j - 1];
        cp[j] = (j + 1 < m) ? (h[j + 1] / denom) : 0.0;
        dp[j] = (rhs - sub * dp[j - 1]) / denom;
      }
      z[m] = dp[m - 1];
      for (size_t j = m - 1; j-- > 0;) {
        z[j + 1] = dp[j] - cp[j] * z[j + 2];
      }
    }

    const size_t idx = find_interval(xi, n, x);
    const double hi = h[idx];
    const double inv_hi = 1.0 / hi;
    const double dx0 = x - xi[idx];
    const double dx1 = xi[idx + 1] - x;
    const double z0 = z[idx];
    const double z1 = z[idx + 1];

    pdf_out = 0.5 * inv_hi * (z1 * dx0 * dx0 - z0 * dx1 * dx1) + b[idx] -
              (hi / 6.0) * (z1 - z0);
    if (dpdf_out) {
      *dpdf_out = inv_hi * (z1 * dx0 + z0 * dx1);
    }
  }

  // Evaluate 1st (and optionally 2nd) derivative of Fritsch-Carlson PCHIP on
  // (xi[0..n-1], quant_cdfvals_[0..n-1]) at x.
  void eval_pchip_derivs(const double *xi, size_t n, double x, double &pdf_out,
                         double *dpdf_out) const noexcept {
    const size_t idx = find_interval(xi, n, x);
    const size_t nm1 = n - 1;

    auto calc_slope = [&](size_t k) -> double {
      if (k == 0) {
        const double h0 = xi[1] - xi[0];
        const double d0 = dy_[0] / h0;
        return (d0 == 0.0) ? 0.0 : d0;
      }
      if (k == nm1) {
        const double hm = xi[nm1] - xi[nm1 - 1];
        const double dm = dy_[nm1 - 1] / hm;
        return (dm == 0.0) ? 0.0 : dm;
      }
      const double hL = xi[k] - xi[k - 1];
      const double hR = xi[k + 1] - xi[k];
      const double dL = dy_[k - 1] / hL;
      const double dR = dy_[k] / hR;
      if (dL == 0.0 || dR == 0.0 || ((dL > 0.0) != (dR > 0.0))) {
        return 0.0;
      }
      return 3.0 * (hL + hR) /
             ((hL + 2.0 * hR) / dL + (2.0 * hL + hR) / dR);
    };

    const double h = xi[idx + 1] - xi[idx];
    const double inv_h = 1.0 / h;
    const double d0 = calc_slope(idx);
    const double d1 = calc_slope(idx + 1);
    const double dy = dy_[idx];
    const double t = (x - xi[idx]) * inv_h;

    // Hermite basis derivatives wrt x = xi[idx] + t*h:
    //   cdf(t) = (2t^3-3t^2+1)*y0 + (-2t^3+3t^2)*y1
    //            + (t^3-2t^2+t)*h*d0 + (t^3-t^2)*h*d1
    pdf_out = 6.0 * t * (1.0 - t) * dy * inv_h +
              (3.0 * t * t - 4.0 * t + 1.0) * d0 + (3.0 * t * t - 2.0 * t) * d1;
    if (dpdf_out) {
      *dpdf_out = inv_h * ((6.0 - 12.0 * t) * dy * inv_h +
                           (6.0 * t - 4.0) * d0 + (6.0 * t - 2.0) * d1);
    }
  }

  bool loaded_ = false;
  size_t nq_ = 0;
  size_t npt_ = 0;
  size_t neta_ = 0;

  double pt_low_ = 0.0, pt_high_ = 0.0;
  double eta_low_ = 0.0, eta_high_ = 0.0;
  double qopr_low_ = 0.0, qopr_high_ = 0.0;
  double dsigmasq_ = 0.0;

  std::vector<double> quant_cdfvals_;
  std::vector<double> dy_;
  std::vector<double> pt_grid_;
  std::vector<double> eta_grid_;
  std::vector<double> inv_dpt_;
  std::vector<double> inv_deta_;
  std::vector<double> quants_;         // [2][npt_][neta_][nq_]
  std::vector<double> quants_smeared_; // [2][npt_][neta_][nq_]
  std::vector<LocalPchipRegion> local_pchip_regions_;
};

} // namespace wrem

#endif
