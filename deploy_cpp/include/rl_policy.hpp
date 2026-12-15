#pragma once
#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include "types.hpp"

namespace rlaim {

// Persistent-GRU Actor Inference Wrapper (Intel OpenVINO C++ Runtime on i7-13620H P-core)
// Dynamically adapts flat hidden state size from loaded ONNX h_in shape (e.g. 128 for v2s2/1175,
// 256/512 for V3 multi-layer GRU) with zero allocation in infer().
class RLPolicyRunner {
public:
    RLPolicyRunner();
    ~RLPolicyRunner();

    bool load_model(const std::string& onnx_or_xml_path, const std::string& device = "CPU");
    void reset_hidden() noexcept;
    size_t hidden_dim() const noexcept { return h_dim_; }

    // Single 100 Hz synchronous step (< 0.50 ms on i7-13620H P-core)
    void infer(
        const std::array<float, kActorObsDim>& obs,
        std::array<float, kActionDim>& action_out,
        std::array<float, kEstPredDim>& est_out
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    size_t h_dim_ = static_cast<size_t>(kGruHidden);
    std::vector<float> h_state_;
};

} // namespace rlaim
