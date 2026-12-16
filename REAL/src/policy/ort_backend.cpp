#include "policy/ort_backend.hpp"

#include <array>
#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#ifdef REAL_HAVE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace real_policy {

#ifdef REAL_HAVE_ONNXRUNTIME

namespace {

constexpr int64_t kObsShape[2] = {1, kObsDim};
constexpr int64_t kHiddenInputShape[3] = {1, 1, kHiddenDim};
constexpr int64_t kActionShape[2] = {1, kActionDim};
constexpr int64_t kEstShape[2] = {1, kEstPredDim};
constexpr int64_t kHiddenOutputShape[3] = {1, 1, kHiddenDim};

constexpr const char* kObsName = "obs";
constexpr const char* kHiddenInputName = "h_in";
constexpr const char* kActionName = "action_mean";
constexpr const char* kEstName = "est_pred";
constexpr const char* kHiddenOutputName = "h_out";

std::string shape_to_string(const std::vector<int64_t>& shape) {
  std::string s = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) s += ",";
    s += std::to_string(shape[i]);
  }
  s += "]";
  return s;
}

template <std::size_t N>
bool shape_matches(const std::vector<int64_t>& actual, const int64_t (&expected)[N]) {
  if (actual.size() != N) return false;
  for (std::size_t i = 0; i < N; ++i) {
    if (actual[i] != expected[i]) return false;
  }
  return true;
}

}  // namespace

struct OnnxRuntimeBackend::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "real_policy"};
  Ort::MemoryInfo memory_info{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
  std::unique_ptr<Ort::Session> session;
  bool loaded = false;

  // Preallocated buffers bound to Ort::Value each call; no heap allocation in
  // the hot inference path.
  std::array<float, kObsDim> obs_buf{};
  std::array<float, kHiddenDim> h_in_buf{};
  std::array<float, kActionDim> action_buf{};
  std::array<float, kEstPredDim> est_buf{};
  std::array<float, kHiddenDim> h_out_buf{};

  bool run_once() {
    Ort::Value input_tensors[2] = {
        Ort::Value::CreateTensor<float>(memory_info, obs_buf.data(), obs_buf.size(), kObsShape, 2),
        Ort::Value::CreateTensor<float>(memory_info, h_in_buf.data(), h_in_buf.size(), kHiddenInputShape, 3),
    };
    Ort::Value output_tensors[3] = {
        Ort::Value::CreateTensor<float>(memory_info, action_buf.data(), action_buf.size(), kActionShape, 2),
        Ort::Value::CreateTensor<float>(memory_info, est_buf.data(), est_buf.size(), kEstShape, 2),
        Ort::Value::CreateTensor<float>(memory_info, h_out_buf.data(), h_out_buf.size(), kHiddenOutputShape, 3),
    };
    static const char* const kInputNames[2] = {kObsName, kHiddenInputName};
    static const char* const kOutputNames[3] = {kActionName, kEstName, kHiddenOutputName};
    session->Run(Ort::RunOptions{nullptr}, kInputNames, input_tensors, 2, kOutputNames, output_tensors, 3);
    return true;
  }
};

OnnxRuntimeBackend::OnnxRuntimeBackend() : impl_(std::make_unique<Impl>()) {}

OnnxRuntimeBackend::~OnnxRuntimeBackend() = default;

bool OnnxRuntimeBackend::load(const real_aim::CalibConfig& config, std::string* error_msg) {
  impl_->loaded = false;
  impl_->session.reset();
  try {
    const auto* model = config.active_model();
    if (model == nullptr) {
      if (error_msg) *error_msg = "active model is not defined in configuration";
      return false;
    }
    if (model->onnx_path.empty()) {
      if (error_msg) *error_msg = "active model onnx_path is empty";
      return false;
    }
    const std::string model_path = config.resolve_path(model->onnx_path);

    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(config.runtime.inference.intra_op_threads);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);

    auto session = std::make_unique<Ort::Session>(impl_->env, model_path.c_str(), options);

    const std::size_t n_inputs = session->GetInputCount();
    const std::size_t n_outputs = session->GetOutputCount();
    if (n_inputs != 2 || n_outputs != 3) {
      if (error_msg) {
        *error_msg = "model I/O count mismatch: inputs=" + std::to_string(n_inputs) +
                     " outputs=" + std::to_string(n_outputs);
      }
      return false;
    }

    Ort::AllocatorWithDefaultOptions allocator;
    bool seen_obs = false;
    bool seen_h_in = false;
    for (std::size_t i = 0; i < n_inputs; ++i) {
      auto name_alloc = session->GetInputNameAllocated(i, allocator);
      const std::string name = name_alloc.get();
      auto type_info = session->GetInputTypeInfo(i);
      auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
      if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        if (error_msg) *error_msg = "input " + name + " is not float32";
        return false;
      }
      const std::vector<int64_t> shape = tensor_info.GetShape();
      if (name == kObsName) {
        if (!shape_matches(shape, kObsShape)) {
          if (error_msg) *error_msg = "input obs shape mismatch: " + shape_to_string(shape);
          return false;
        }
        seen_obs = true;
      } else if (name == kHiddenInputName) {
        if (!shape_matches(shape, kHiddenInputShape)) {
          if (error_msg) *error_msg = "input h_in shape mismatch: " + shape_to_string(shape);
          return false;
        }
        seen_h_in = true;
      } else {
        if (error_msg) *error_msg = "unexpected model input: " + name;
        return false;
      }
    }
    if (!seen_obs || !seen_h_in) {
      if (error_msg) *error_msg = "model missing required inputs obs/h_in";
      return false;
    }

    bool seen_action = false;
    bool seen_est = false;
    bool seen_h_out = false;
    for (std::size_t i = 0; i < n_outputs; ++i) {
      auto name_alloc = session->GetOutputNameAllocated(i, allocator);
      const std::string name = name_alloc.get();
      auto type_info = session->GetOutputTypeInfo(i);
      auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
      if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        if (error_msg) *error_msg = "output " + name + " is not float32";
        return false;
      }
      const std::vector<int64_t> shape = tensor_info.GetShape();
      if (name == kActionName) {
        if (!shape_matches(shape, kActionShape)) {
          if (error_msg) *error_msg = "output action_mean shape mismatch: " + shape_to_string(shape);
          return false;
        }
        seen_action = true;
      } else if (name == kEstName) {
        if (!shape_matches(shape, kEstShape)) {
          if (error_msg) *error_msg = "output est_pred shape mismatch: " + shape_to_string(shape);
          return false;
        }
        seen_est = true;
      } else if (name == kHiddenOutputName) {
        if (!shape_matches(shape, kHiddenOutputShape)) {
          if (error_msg) *error_msg = "output h_out shape mismatch: " + shape_to_string(shape);
          return false;
        }
        seen_h_out = true;
      } else {
        if (error_msg) *error_msg = "unexpected model output: " + name;
        return false;
      }
    }
    if (!seen_action || !seen_est || !seen_h_out) {
      if (error_msg) *error_msg = "model missing required outputs action_mean/est_pred/h_out";
      return false;
    }

    impl_->session = std::move(session);

    // 10 warmup iterations with zero inputs.
    impl_->obs_buf.fill(0.0f);
    impl_->h_in_buf.fill(0.0f);
    for (int i = 0; i < 10; ++i) {
      (void)impl_->run_once();
    }

    impl_->loaded = true;
    // Clear warmup outputs.
    impl_->action_buf.fill(0.0f);
    impl_->est_buf.fill(0.0f);
    impl_->h_out_buf.fill(0.0f);
    return true;
  } catch (const std::exception& e) {
    impl_->session.reset();
    impl_->loaded = false;
    if (error_msg) *error_msg = std::string("ONNXRuntime load failed: ") + e.what();
    return false;
  }
}

bool OnnxRuntimeBackend::is_loaded() const {
  return impl_->loaded && impl_->session != nullptr;
}

bool OnnxRuntimeBackend::infer(const std::array<float, kObsDim>& obs,
                               const std::array<float, kHiddenDim>& h_in,
                               std::array<float, kActionDim>& action_mean,
                               std::array<float, kEstPredDim>& est_pred,
                               std::array<float, kHiddenDim>& h_out) {
  if (!is_loaded()) {
    return false;
  }
  try {
    impl_->obs_buf = obs;
    impl_->h_in_buf = h_in;
    (void)impl_->run_once();
    action_mean = impl_->action_buf;
    est_pred = impl_->est_buf;
    h_out = impl_->h_out_buf;
    return true;
  } catch (...) {
    return false;
  }
}

#else  // !REAL_HAVE_ONNXRUNTIME

struct OnnxRuntimeBackend::Impl {
  bool loaded = false;
};

OnnxRuntimeBackend::OnnxRuntimeBackend() : impl_(std::make_unique<Impl>()) {}
OnnxRuntimeBackend::~OnnxRuntimeBackend() = default;

bool OnnxRuntimeBackend::load(const real_aim::CalibConfig&, std::string* error_msg) {
  impl_->loaded = false;
  if (error_msg) {
    *error_msg =
        "ONNXRuntime backend not compiled: REAL_HAVE_ONNXRUNTIME is not defined. "
        "Install the ONNXRuntime C++ SDK and configure with -DONNXRUNTIME_ROOT=<sdk_root>.";
  }
  return false;
}

bool OnnxRuntimeBackend::is_loaded() const {
  return false;
}

bool OnnxRuntimeBackend::infer(const std::array<float, kObsDim>&,
                               const std::array<float, kHiddenDim>&,
                               std::array<float, kActionDim>&,
                               std::array<float, kEstPredDim>&,
                               std::array<float, kHiddenDim>&) {
  return false;
}

#endif  // REAL_HAVE_ONNXRUNTIME

}  // namespace real_policy
