#pragma once

#include <memory>
#include <string>

#include "policy/policy_backend.hpp"

namespace real_policy {

// ONNXRuntime CPU backend. Compiled against ONNXRuntime only when
// REAL_HAVE_ONNXRUNTIME is defined; otherwise behaves as a clear stub.
class OnnxRuntimeBackend : public PolicyBackend {
 public:
  OnnxRuntimeBackend();
  ~OnnxRuntimeBackend() override;

  OnnxRuntimeBackend(const OnnxRuntimeBackend&) = delete;
  OnnxRuntimeBackend& operator=(const OnnxRuntimeBackend&) = delete;

  bool load(const real_aim::CalibConfig& config, std::string* error_msg = nullptr) override;
  bool is_loaded() const override;
  bool has_aux_ff() const override;
  bool infer(const std::array<float, kObsDim>& obs,
             const std::array<float, kHiddenDim>& h_in,
             std::array<float, kActionDim>& action_mean,
             std::array<float, kEstPredDim>& est_pred,
             std::array<float, kHiddenDim>& h_out) override;
  bool infer_with_aux(const std::array<float, kObsDim>& obs,
                      const std::array<float, kHiddenDim>& h_in,
                      std::array<float, kActionDim>& action_mean,
                      std::array<float, kEstPredDim>& est_pred,
                      std::array<float, kHiddenDim>& h_out,
                      std::array<float, kAuxFfDim>& aux_ff,
                      bool& aux_valid) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace real_policy
