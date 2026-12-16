#include "policy/openvino_backend.hpp"

namespace real_policy {

struct OpenVinoBackend::Impl {
  bool loaded = false;
};

OpenVinoBackend::OpenVinoBackend() : impl_(std::make_unique<Impl>()) {}
OpenVinoBackend::~OpenVinoBackend() = default;

bool OpenVinoBackend::load(const real_aim::CalibConfig&, std::string* error_msg) {
  impl_->loaded = false;
  if (error_msg) {
    *error_msg =
        "OpenVINO backend is not available in this build; use runtime.inference.backend=onnxruntime "
        "or build with OpenVINO runtime support.";
  }
  return false;
}

bool OpenVinoBackend::is_loaded() const {
  return false;
}

bool OpenVinoBackend::infer(const std::array<float, kObsDim>&,
                            const std::array<float, kHiddenDim>&,
                            std::array<float, kActionDim>&,
                            std::array<float, kEstPredDim>&,
                            std::array<float, kHiddenDim>&) {
  return false;
}

}  // namespace real_policy
