#pragma once

#include <array>
#include <string>

#include "common/calib_config.hpp"

namespace real_policy {

constexpr int kObsDim = 78;
constexpr int kHiddenDim = 685;
constexpr int kActionDim = 3;
constexpr int kEstPredDim = 15;

// Abstract inference backend interface. Deliberately leaks no third-party
// inference SDK headers to callers.
class PolicyBackend {
 public:
  virtual ~PolicyBackend() = default;

  virtual bool load(const real_aim::CalibConfig& config, std::string* error_msg = nullptr) = 0;
  virtual bool is_loaded() const = 0;

  virtual bool infer(const std::array<float, kObsDim>& obs,
                     const std::array<float, kHiddenDim>& h_in,
                     std::array<float, kActionDim>& action_mean,
                     std::array<float, kEstPredDim>& est_pred,
                     std::array<float, kHiddenDim>& h_out) = 0;
};

}  // namespace real_policy
