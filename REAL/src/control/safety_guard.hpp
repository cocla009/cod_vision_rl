#pragma once

#include <cstdint>

#include "common/calib_config.hpp"
#include "common/types.hpp"

namespace real_control {

enum class GuardStatus : uint8_t {
  OK = 0,
  AIM_DISABLED,
  REJECTED_NAN,
  IMU_STALE,
  WATCHDOG_TIMEOUT,
  VISION_LOSS_HOLD,
  VISION_LOSS_RELEASE,
};

// Pure control/safety layer: decodes normalized policy actions into inertial
// gimbal commands, applies Option-A pitch limits, fire interlocks and
// degradation policies. No threads, no I/O, no third-party dependencies.
class SafetyGuard {
 public:
  explicit SafetyGuard(const real_aim::CalibConfig& config);

  void reset();

  real_aim::GimbalCommand compute_command(const real_aim::PolicyOutput& out,
                                          const real_aim::RobotState& state,
                                          const real_aim::VisionPacket& vis,
                                          int64_t now_ns);

  GuardStatus last_status() const;

 private:
  real_aim::CalibConfig config_;
  GuardStatus last_status_ = GuardStatus::OK;

  bool has_prev_step_ = false;
  int64_t last_step_ts_ns_ = 0;

  bool has_last_cmd_ = false;
  float last_cmd_yaw_rad_ = 0.0f;
  float last_cmd_pitch_rad_ = 0.0f;

  // Physical 20 Hz fire lock history is NOT cleared by reset().
  bool has_fired_before_ = false;
  int64_t last_fire_ts_ns_ = 0;

  bool has_seen_valid_vision_ = false;
  bool has_valid_exposure_ = false;
  int64_t last_valid_exposure_ts_ns_ = 0;
  uint64_t last_valid_frame_seq_ = 0;
  bool has_vision_loss_start_ = false;
  int64_t vision_loss_start_ns_ = 0;
};

}  // namespace real_control
