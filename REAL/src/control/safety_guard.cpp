#include "control/safety_guard.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

namespace real_control {
namespace {

constexpr double kPi = 3.14159265358979323846;

double deg_to_rad(double deg) {
  return deg * kPi / 180.0;
}

float wrap_pi(float angle) {
  const double two_pi = 2.0 * kPi;
  double wrapped = std::fmod(static_cast<double>(angle) + kPi, two_pi);
  if (wrapped < 0.0) wrapped += two_pi;
  return static_cast<float>(wrapped - kPi);
}

struct PitchLimits {
  float min_rad = 0.0f;
  float max_rad = 0.0f;
};

PitchLimits effective_pitch_limits(const real_aim::CalibConfig& config,
                                   const real_aim::RobotState& state) {
  double base = 0.0;
  if (config.safety.pitch.relative_to == "chassis_pitch_tilt") {
    base = std::isfinite(state.chassis_pitch_tilt_rad)
               ? static_cast<double>(state.chassis_pitch_tilt_rad)
               : 0.0;
  }
  const double soft_min = deg_to_rad(config.safety.pitch.soft_min_deg);
  const double soft_max = deg_to_rad(config.safety.pitch.soft_max_deg);
  const double hard_min = deg_to_rad(config.safety.pitch.hard_min_deg);
  const double hard_max = deg_to_rad(config.safety.pitch.hard_max_deg);
  double lo = base + std::max(soft_min, hard_min);
  double hi = base + std::min(soft_max, hard_max);
  if (lo > hi) std::swap(lo, hi);
  return {static_cast<float>(lo), static_cast<float>(hi)};
}

bool action_finite(const real_aim::PolicyOutput& out) {
  for (float a : out.action_mean) {
    if (!std::isfinite(a)) return false;
  }
  return true;
}

}  // namespace

SafetyGuard::SafetyGuard(const real_aim::CalibConfig& config) : config_(config) {}

void SafetyGuard::reset() {
  last_status_ = GuardStatus::OK;
  has_prev_step_ = false;
  last_step_ts_ns_ = 0;
  has_last_cmd_ = false;
  last_cmd_yaw_rad_ = 0.0f;
  last_cmd_pitch_rad_ = 0.0f;
  has_seen_valid_vision_ = false;
  has_valid_exposure_ = false;
  last_valid_exposure_ts_ns_ = 0;
  last_valid_frame_seq_ = 0;
  has_vision_loss_start_ = false;
  vision_loss_start_ns_ = 0;
  // 20 Hz fire hard-lock history is intentionally preserved.
}

real_aim::GimbalCommand SafetyGuard::compute_command(const real_aim::PolicyOutput& out,
                                                     const real_aim::RobotState& state,
                                                     const real_aim::VisionPacket& vis,
                                                     int64_t now_ns) {
  const bool had_prev_step = has_prev_step_;
  const int64_t prev_step_ts_ns = last_step_ts_ns_;

  auto finish = [&](const real_aim::GimbalCommand& cmd, GuardStatus status) {
    last_status_ = status;
    last_step_ts_ns_ = now_ns;
    has_prev_step_ = true;
    return cmd;
  };

  auto make_release = [&]() {
    real_aim::GimbalCommand cmd{};
    cmd.control_active = false;
    cmd.fire = false;
    cmd.yaw_cmd_rad = std::isfinite(state.yaw_imu_rad) ? state.yaw_imu_rad : 0.0f;
    cmd.pitch_cmd_rad = std::isfinite(state.pitch_imu_rad) ? state.pitch_imu_rad : 0.0f;
    return cmd;
  };

  auto make_hold = [&]() {
    real_aim::GimbalCommand cmd{};
    cmd.control_active = true;
    cmd.fire = false;
    if (has_last_cmd_) {
      cmd.yaw_cmd_rad = last_cmd_yaw_rad_;
      cmd.pitch_cmd_rad = last_cmd_pitch_rad_;
      return cmd;
    }
    const float safe_yaw =
        std::isfinite(state.yaw_imu_rad) ? state.yaw_imu_rad : 0.0f;
    const float safe_pitch =
        std::isfinite(state.pitch_imu_rad) ? state.pitch_imu_rad : 0.0f;
    cmd.yaw_cmd_rad = config_.safety.yaw.continuous ? wrap_pi(safe_yaw) : safe_yaw;
    const PitchLimits limits = effective_pitch_limits(config_, state);
    cmd.pitch_cmd_rad = std::clamp(safe_pitch, limits.min_rad, limits.max_rad);
    return cmd;
  };

  auto degrade = [&](const std::string& policy, GuardStatus status) {
    if (policy == "hold_and_cease_fire") {
      return finish(make_hold(), status);
    }
    return finish(make_release(), status);
  };

  // Single-source vision age: only a newly validated exposure frame refreshes
  // the clock. Repeated reads of the same frame (88 Hz vs 100 Hz loop) must
  // not reset the timeout.
  const bool valid_target_frame =
      vis.frame_seq != 0 && vis.has_valid_target && vis.exposure_ts_ns > 0 &&
      vis.locked_id != real_aim::ArmorName::NOT_ARMOR;
  if (valid_target_frame && vis.frame_seq != last_valid_frame_seq_) {
    last_valid_exposure_ts_ns_ = vis.exposure_ts_ns;
    last_valid_frame_seq_ = vis.frame_seq;
    has_valid_exposure_ = true;
  }

  // Gate 1: NaN / Inf rejection.
  if (config_.safety.action.reject_on_nan) {
    const bool bad = !std::isfinite(out.infer_ms) || !action_finite(out) ||
                     !std::isfinite(state.yaw_imu_rad) ||
                     !std::isfinite(state.pitch_imu_rad) ||
                     !std::isfinite(state.chassis_pitch_tilt_rad);
    if (bad) {
      return degrade(config_.safety.watchdog.on_nan_or_timeout, GuardStatus::REJECTED_NAN);
    }
  }

  // Gate 2: aim disabled -> release control and refresh watchdog timestamp.
  if (!state.aim_enabled) {
    return finish(make_release(), GuardStatus::AIM_DISABLED);
  }

  // Gate 3: IMU validity/freshness.
  const int64_t imu_stale_ns = static_cast<int64_t>(
      std::llround(config_.timing.imu.stale_timeout_ms * 1e6));
  const bool imu_bad = (!state.valid) || (state.rx_ts_ns <= 0) ||
                       ((now_ns - state.rx_ts_ns) > imu_stale_ns);
  if (imu_bad) {
    return degrade(config_.safety.watchdog.on_imu_stale, GuardStatus::IMU_STALE);
  }

  // Gate 4: host watchdog timeout (loop jitter or slow inference).
  const int64_t watchdog_ns = static_cast<int64_t>(
      std::llround(config_.safety.watchdog.timeout_ms * 1e6));
  bool watchdog_timeout = false;
  if (had_prev_step && (now_ns - prev_step_ts_ns) > watchdog_ns) {
    watchdog_timeout = true;
  }
  if (out.infer_ms > config_.safety.watchdog.timeout_ms) {
    watchdog_timeout = true;
  }
  if (watchdog_timeout) {
    return degrade(config_.safety.watchdog.on_nan_or_timeout, GuardStatus::WATCHDOG_TIMEOUT);
  }

  // Gate 5: sustained vision loss measured from the last validated exposure.
  const int64_t vision_release_ns = static_cast<int64_t>(
      std::llround(std::max(0.0, config_.safety.watchdog.vision_loss_release_ms) * 1e6));
  const bool exposure_too_old =
      (now_ns - vis.exposure_ts_ns) >= vision_release_ns;
  const bool vision_lost_now =
      (!valid_target_frame) || exposure_too_old;
  if (!vision_lost_now) {
    has_seen_valid_vision_ = true;
    has_vision_loss_start_ = false;
    vision_loss_start_ns_ = 0;
  } else if (!has_seen_valid_vision_ || !has_valid_exposure_) {
    // Never acquired a valid target since startup/reset: release immediately
    // instead of commanding during an initial dead-reckoning window.
    return degrade("release_control", GuardStatus::VISION_LOSS_RELEASE);
  } else {
    if (!has_vision_loss_start_) {
      has_vision_loss_start_ = true;
      vision_loss_start_ns_ = last_valid_exposure_ts_ns_;
    }
    const int64_t elapsed_since_valid_ns = now_ns - last_valid_exposure_ts_ns_;
    if (elapsed_since_valid_ns >= vision_release_ns) {
      if (config_.safety.watchdog.on_vision_loss == "release_control") {
        return degrade("release_control", GuardStatus::VISION_LOSS_RELEASE);
      }
      return degrade("hold_and_cease_fire", GuardStatus::VISION_LOSS_HOLD);
    }
  }

  // Decode action -> inertial gimbal command.
  float clip_abs = static_cast<float>(config_.safety.action.clip_abs);
  if (!std::isfinite(clip_abs) || clip_abs <= 0.0f) {
    clip_abs = 1.0f;
  }
  auto clip_action = [clip_abs](float a) {
    if (!std::isfinite(a)) return 0.0f;
    return std::clamp(a, -clip_abs, clip_abs);
  };
  const float a0 = clip_action(out.action_mean[0]);
  const float a1 = clip_action(out.action_mean[1]);
  const float a2 = clip_action(out.action_mean[2]);

  const double max_bias_deg = config_.tunables.aim_trim.max_abs_bias_deg;
  const float max_bias_rad = static_cast<float>(deg_to_rad(std::max(0.0, max_bias_deg)));
  const float bias_yaw = std::clamp(static_cast<float>(config_.tunables.aim_trim.yaw_bias_rad),
                                    -max_bias_rad, max_bias_rad);
  const float bias_pitch = std::clamp(static_cast<float>(config_.tunables.aim_trim.pitch_bias_rad),
                                      -max_bias_rad, max_bias_rad);

  const float yaw_step_limit = static_cast<float>(
      deg_to_rad(config_.safety.action.max_cmd_step_deg.yaw));
  const float pitch_step_limit = static_cast<float>(
      deg_to_rad(config_.safety.action.max_cmd_step_deg.pitch));
  float dyaw = std::clamp(
      static_cast<float>(config_.model_contract.action_decode.yaw_scale_rad) * a0 + bias_yaw,
      -yaw_step_limit, yaw_step_limit);
  // P0 Saturated Slew Boost: preserve 100% pure neural smoothness for normal tracking
  // (|a0| < 0.92 or |cam_yaw| <= 10 deg), but when the policy saturates on a sudden large
  // yaw jump, release the single-step cap up to 25 deg toward the raw visible plate so the
  // MCU position loop delivers full slew torque immediately.
  if (std::fabs(a0) >= 0.92f && vis.has_valid_target && vis.plates[0].is_valid()) {
    const float pnp_div = static_cast<float>(config_.model_contract.obs_scaling.pnp_pos_div_m);
    const float px = vis.plates[0].pnp_pos_norm[0] * (pnp_div > 0.0f ? pnp_div : 8.0f);
    const float py = vis.plates[0].pnp_pos_norm[1] * (pnp_div > 0.0f ? pnp_div : 8.0f);
    if (std::isfinite(px) && std::isfinite(py) && px > 0.25f) {
      const float cam_yaw_rad = std::atan2(py, px);
      const float boost_thresh = static_cast<float>(deg_to_rad(10.0));
      if (std::fabs(cam_yaw_rad) > boost_thresh && (cam_yaw_rad * a0) > 0.0f) {
        const float boost_limit = static_cast<float>(deg_to_rad(25.0));
        const float boosted = std::clamp(cam_yaw_rad + bias_yaw, -boost_limit, boost_limit);
        if (std::fabs(boosted) > std::fabs(dyaw)) {
          dyaw = boosted;
        }
      }
    }
  }
  const float dpitch = std::clamp(
      static_cast<float>(config_.model_contract.action_decode.pitch_scale_rad) * a1 + bias_pitch,
      -pitch_step_limit, pitch_step_limit);

  float yaw_cmd = state.yaw_imu_rad + dyaw;
  if (config_.safety.yaw.continuous) {
    yaw_cmd = wrap_pi(yaw_cmd);
  }
  const PitchLimits limits = effective_pitch_limits(config_, state);
  const float pitch_cmd = std::clamp(state.pitch_imu_rad + dpitch, limits.min_rad, limits.max_rad);

  real_aim::GimbalCommand cmd{};
  cmd.control_active = true;
  cmd.yaw_cmd_rad = yaw_cmd;
  cmd.pitch_cmd_rad = pitch_cmd;
  cmd.fire = false;

  // Independent fire gating: every condition must hold regardless of a
  // negative fire_logit_threshold.
  const int64_t vision_age_ns = now_ns - vis.exposure_ts_ns;
  const int64_t fire_max_vision_age_ns = static_cast<int64_t>(
      std::llround(std::max(0.0, config_.safety.fire.max_vision_age_ms) * 1e6));
  const bool fire_vision_gate =
      out.inference_valid && vis.has_valid_target && vis.frame_seq != 0 &&
      vis.locked_id != real_aim::ArmorName::NOT_ARMOR &&
      vision_age_ns <= fire_max_vision_age_ns && vision_age_ns >= -5'000'000LL;
  const bool fire_color_gate =
      state.enemy_color == real_aim::Color::RED || state.enemy_color == real_aim::Color::BLUE;

  // Fire interlocks.
  if (config_.tunables.fire_control.enabled && out.fire_ready &&
      fire_vision_gate && fire_color_gate) {
    double min_interval_ms = config_.safety.fire.min_interval_ms;
    if (config_.safety.fire.max_hz > 0.0) {
      min_interval_ms = std::max(min_interval_ms, 1000.0 / config_.safety.fire.max_hz);
    }
    const int64_t min_interval_ns =
        static_cast<int64_t>(std::llround(min_interval_ms * 1e6));
    const bool host_rate_ok =
        (!has_fired_before_) || ((now_ns - last_fire_ts_ns_) >= min_interval_ns);

    bool heat_ok = true;
    if (config_.timing.referee.heat_protection_enabled) {
      heat_ok = static_cast<double>(state.heat_remaining) >=
                static_cast<double>(config_.timing.referee.heat_margin);
    }

    double thresh_lo = config_.tunables.fire_control.threshold_bounds[0];
    double thresh_hi = config_.tunables.fire_control.threshold_bounds[1];
    if (thresh_lo > thresh_hi) std::swap(thresh_lo, thresh_hi);
    const float fire_threshold = static_cast<float>(
        std::clamp(config_.tunables.fire_control.fire_logit_threshold, thresh_lo, thresh_hi));
    const bool threshold_ok = a2 > fire_threshold;

    if (host_rate_ok && heat_ok && threshold_ok) {
      cmd.fire = true;
      last_fire_ts_ns_ = now_ns;
      has_fired_before_ = true;
    }
  }

  has_last_cmd_ = true;
  last_cmd_yaw_rad_ = yaw_cmd;
  last_cmd_pitch_rad_ = pitch_cmd;
  return finish(cmd, GuardStatus::OK);
}

GuardStatus SafetyGuard::last_status() const {
  return last_status_;
}

}  // namespace real_control
