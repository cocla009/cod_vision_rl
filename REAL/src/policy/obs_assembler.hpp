#pragma once

#include <array>
#include <cstdint>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "policy/policy_backend.hpp"

namespace real_policy {

// Builds the 78-dim actor observation exactly following SIM/sim/auto_aim_env.py
// and robot_calib.yaml. No external mean/variance normalization is applied
// (RunningObsNormalizer is baked inside the ONNX graph).
class ObsAssembler {
 public:
  explicit ObsAssembler(const real_aim::CalibConfig& config);

  std::array<float, kObsDim> assemble(const real_aim::VisionPacket& vis,
                                      const real_aim::RobotState& state,
                                      int64_t now_ns,
                                      uint64_t last_frame_seq,
                                      int cooldown_steps,
                                      const std::array<float, kActionDim>& prev_action) const;

  float compute_vision_age_s(const real_aim::VisionPacket& vis, int64_t now_ns) const;
  bool is_vision_stale(const real_aim::VisionPacket& vis, int64_t now_ns) const;

 private:
  real_aim::CalibConfig config_;
};

}  // namespace real_policy
