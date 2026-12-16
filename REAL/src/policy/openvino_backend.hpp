#pragma once

#include <memory>
#include <string>

#include "policy/policy_backend.hpp"

namespace real_policy {

// Optional OpenVINO backend (backup for ONNXRuntime). In builds without
// OpenVINO runtime integration it behaves as a clear stub.
class OpenVinoBackend : public PolicyBackend {
 public:
  OpenVinoBackend();
  ~OpenVinoBackend() override;

  OpenVinoBackend(const OpenVinoBackend&) = delete;
  OpenVinoBackend& operator=(const OpenVinoBackend&) = delete;

  bool load(const real_aim::CalibConfig& config, std::string* error_msg = nullptr) override;
  bool is_loaded() const override;
  bool infer(const std::array<float, kObsDim>& obs,
             const std::array<float, kHiddenDim>& h_in,
             std::array<float, kActionDim>& action_mean,
             std::array<float, kEstPredDim>& est_pred,
             std::array<float, kHiddenDim>& h_out) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace real_policy
