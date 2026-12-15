#include "rl_policy.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>

#ifdef USE_OPENVINO
#include <openvino/openvino.hpp>
#endif

namespace rlaim {

struct RLPolicyRunner::Impl {
#ifdef USE_OPENVINO
    ov::Core core;
    ov::CompiledModel compiled;
    ov::InferRequest req;
    bool loaded = false;
#else
    bool loaded = false;
#endif
};

RLPolicyRunner::RLPolicyRunner() : impl_(std::make_unique<Impl>()), h_state_(h_dim_, 0.0f) {
    reset_hidden();
}

RLPolicyRunner::~RLPolicyRunner() = default;

void RLPolicyRunner::reset_hidden() noexcept {
    std::fill(h_state_.begin(), h_state_.end(), 0.0f);
}

bool RLPolicyRunner::load_model(const std::string& onnx_or_xml_path, const std::string& device) {
    reset_hidden();
#ifdef USE_OPENVINO
    try {
        auto model = impl_->core.read_model(onnx_or_xml_path);
        // Dynamically inspect h_in flat hidden dimension (supports both 128-dim v2s2/1175 and 256/512-dim V3)
        auto h_pshape = model->input("h_in").get_partial_shape();
        if (h_pshape.rank().is_static() && h_pshape.rank().get_length() >= 3 && h_pshape[2].is_static()) {
            h_dim_ = static_cast<size_t>(h_pshape[2].get_length());
        } else {
            h_dim_ = static_cast<size_t>(kGruHidden);
        }
        h_state_.assign(h_dim_, 0.0f);
        // Pin OpenVINO to 1 thread with lowest latency hint on our dedicated P-core!
        ov::AnyMap cfg = {
            ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
            ov::inference_num_threads(1),
            ov::num_streams(1),
        };
        impl_->compiled = impl_->core.compile_model(model, device, cfg);
        impl_->req = impl_->compiled.create_infer_request();
        impl_->loaded = true;
        std::cout << "[RLPolicy] Loaded OpenVINO model: " << onnx_or_xml_path
                  << " on " << device << " (1-thread latency mode, h_dim=" << h_dim_ << ")\n";
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[RLPolicy] OpenVINO load failed: " << e.what() << "\n";
        return false;
    }
#else
    (void)device;
    std::cout << "[RLPolicy] Built without OpenVINO SDK (dry-run mock inference for: "
              << onnx_or_xml_path << ")\n";
    impl_->loaded = true;
    return true;
#endif
}

void RLPolicyRunner::infer(
    const std::array<float, kActorObsDim>& obs,
    std::array<float, kActionDim>& action_out,
    std::array<float, kEstPredDim>& est_out
) {
#ifdef USE_OPENVINO
    if (!impl_->loaded) {
        action_out.fill(0.0f);
        est_out.fill(0.0f);
        return;
    }
    ov::Tensor t_obs(ov::element::f32, {1, kActorObsDim}, const_cast<float*>(obs.data()));
    ov::Tensor t_h(ov::element::f32, {1, 1, h_dim_}, h_state_.data());
    impl_->req.set_tensor("obs", t_obs);
    impl_->req.set_tensor("h_in", t_h);
    impl_->req.infer();

    const float* p_act = impl_->req.get_tensor("action_mean").data<const float>();
    const float* p_est = impl_->req.get_tensor("est_pred").data<const float>();
    const float* p_h   = impl_->req.get_tensor("h_out").data<const float>();

    std::memcpy(action_out.data(), p_act, sizeof(float) * kActionDim);
    std::memcpy(est_out.data(), p_est, sizeof(float) * kEstPredDim);
    std::memcpy(h_state_.data(), p_h, sizeof(float) * h_dim_);
#else
    (void)obs;
    action_out = {0.0f, 0.0f, -1.0f};
    est_out.fill(0.0f);
#endif
}

} // namespace rlaim
