#pragma once

#include <array>
#include <string>

#include "common/calib_config.hpp"

namespace real_policy {

constexpr int kObsDim = 78;
// Buffer capacity for flat recurrent hidden state (supports legacy 685-dim V4.1
// and 686-dim Real2Sim v2.2 with in-graph dt_since_fire cold/warm fire tracker).
constexpr int kHiddenDim = 686;
constexpr int kActionDim = 3;
constexpr int kEstPredDim = 15;
constexpr int kAuxFfDim = 4;  // [yaw_rate_ff, pitch_rate_ff, best_idx, has_valid_face]

// Abstract inference backend interface. Deliberately leaks no third-party
// inference SDK headers to callers.
class PolicyBackend {
 public:
  virtual ~PolicyBackend() = default;

  virtual bool load(const real_aim::CalibConfig& config, std::string* error_msg = nullptr) = 0;
  virtual bool is_loaded() const = 0;
  virtual bool has_aux_ff() const { return false; }

  virtual bool infer(const std::array<float, kObsDim>& obs,
                     const std::array<float, kHiddenDim>& h_in,
                     std::array<float, kActionDim>& action_mean,
                     std::array<float, kEstPredDim>& est_pred,
                     std::array<float, kHiddenDim>& h_out) = 0;

  // Extended inference entrypoint returning optional aux_ff [1, 4] when
  // supported by the loaded model. Default delegates to infer() with
  // aux_valid = false.
  virtual bool infer_with_aux(const std::array<float, kObsDim>& obs,
                              const std::array<float, kHiddenDim>& h_in,
                              std::array<float, kActionDim>& action_mean,
                              std::array<float, kEstPredDim>& est_pred,
                              std::array<float, kHiddenDim>& h_out,
                              std::array<float, kAuxFfDim>& aux_ff,
                              bool& aux_valid) {
    aux_ff.fill(0.0f);
    aux_valid = false;
    return infer(obs, h_in, action_mean, est_pred, h_out);
  }
};

}  // namespace real_policy
