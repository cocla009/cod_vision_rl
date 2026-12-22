#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "control/safety_guard.hpp"

namespace {

using real_aim::CalibConfig;
using real_aim::GimbalCommand;
using real_aim::PolicyOutput;
using real_aim::RobotState;
using real_aim::VisionPacket;
using real_control::GuardStatus;
using real_control::SafetyGuard;

constexpr double kPi = 3.14159265358979323846;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";     \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

bool nearf(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) <= tol;
}

double deg2rad(double d) {
  return d * kPi / 180.0;
}

float wrap_pi(float angle) {
  const double two_pi = 2.0 * kPi;
  double w = std::fmod(static_cast<double>(angle) + kPi, two_pi);
  if (w < 0.0) w += two_pi;
  return static_cast<float>(w - kPi);
}

RobotState make_state(int64_t now_ns) {
  RobotState s{};
  s.rx_ts_ns = now_ns - 5'000'000LL;
  s.valid = true;
  s.yaw_imu_rad = 0.2f;
  s.pitch_imu_rad = 0.05f;
  s.chassis_pitch_tilt_rad = 0.0f;
  s.g_body = {{0.0f, 0.0f, -1.0f}};
  s.gyro_body_rads = {{0.0f, 0.0f, 0.0f}};
  s.accel_sf_body_ms2 = {{0.0f, 0.0f, 9.81f}};
  s.yaw_enc_rad = 0.0f;
  s.pitch_enc_rad = 0.0f;
  s.v_prev_ms = 24.5f;
  s.heat_remaining = 100.0f;
  s.enemy_color = real_aim::Color::RED;
  s.aim_enabled = true;
  return s;
}

VisionPacket make_vision(int64_t now_ns, uint64_t seq = 1) {
  VisionPacket v{};
  v.frame_seq = seq;
  v.exposure_ts_ns = now_ns - 20'000'000LL;
  v.has_valid_target = true;
  v.target_epoch = 1;
  v.locked_id = real_aim::ArmorName::ONE;
  v.plates[0].valid = 1.0f;
  return v;
}

PolicyOutput make_output(float a0 = 0.0f, float a1 = 0.0f, float a2 = 0.0f) {
  PolicyOutput out{};
  out.action_mean = {{a0, a1, a2}};
  out.est_pred.fill(0.0f);
  out.infer_ms = 0.5f;
  out.fire_ready = true;
  out.inference_valid = true;
  out.cooldown_steps = 0;
  return out;
}

bool test_decode_wrap_trim_step_clamp(const CalibConfig& base) {
  // Basic decode.
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    int64_t now = 1'000'000'000LL;
    RobotState st = make_state(now);
    st.yaw_imu_rad = 0.3f;
    st.pitch_imu_rad = 0.1f;
    PolicyOutput out = make_output(0.5f, -0.4f, 0.0f);
    VisionPacket vis = make_vision(now);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(cmd.control_active);
    const float max_bias = static_cast<float>(deg2rad(cfg.tunables.aim_trim.max_abs_bias_deg));
    const float bias_yaw = std::clamp(
        static_cast<float>(cfg.tunables.aim_trim.yaw_bias_rad), -max_bias, max_bias);
    const float bias_pitch = std::clamp(
        static_cast<float>(cfg.tunables.aim_trim.pitch_bias_rad), -max_bias, max_bias);
    const float dyaw = std::clamp(
        static_cast<float>(cfg.model_contract.action_decode.yaw_scale_rad) * 0.5f + bias_yaw,
        -static_cast<float>(deg2rad(cfg.safety.action.max_cmd_step_deg.yaw)),
        static_cast<float>(deg2rad(cfg.safety.action.max_cmd_step_deg.yaw)));
    const float dpitch = std::clamp(
        static_cast<float>(cfg.model_contract.action_decode.pitch_scale_rad) * (-0.4f) + bias_pitch,
        -static_cast<float>(deg2rad(cfg.safety.action.max_cmd_step_deg.pitch)),
        static_cast<float>(deg2rad(cfg.safety.action.max_cmd_step_deg.pitch)));
    CHECK(nearf(cmd.yaw_cmd_rad, wrap_pi(st.yaw_imu_rad + dyaw)));
    CHECK(nearf(cmd.pitch_cmd_rad, st.pitch_imu_rad + dpitch));
    CHECK(!cmd.fire);  // a2 == threshold 0.0, strict >
  }

  // Yaw wrap across +pi and -pi.
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    int64_t now = 1'100'000'000LL;
    RobotState st = make_state(now);
    st.yaw_imu_rad = static_cast<float>(kPi) - 0.05f;
    PolicyOutput out = make_output(1.0f, 0.0f, 0.0f);
    VisionPacket vis = make_vision(now);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::OK);
    const float max_bias_y = static_cast<float>(deg2rad(cfg.tunables.aim_trim.max_abs_bias_deg));
    const float bias_yaw = std::clamp(
        static_cast<float>(cfg.tunables.aim_trim.yaw_bias_rad), -max_bias_y, max_bias_y);
    const float yaw_step = static_cast<float>(deg2rad(cfg.safety.action.max_cmd_step_deg.yaw));
    const float expected = wrap_pi(
        st.yaw_imu_rad +
        std::clamp(static_cast<float>(cfg.model_contract.action_decode.yaw_scale_rad) + bias_yaw,
                   -yaw_step, yaw_step));
    CHECK(nearf(cmd.yaw_cmd_rad, expected));
    CHECK(cmd.yaw_cmd_rad < 0.0f);
    CHECK(cmd.yaw_cmd_rad >= -static_cast<float>(kPi) &&
          cmd.yaw_cmd_rad <= static_cast<float>(kPi));

    int64_t now2 = now + 10'000'000LL;
    st = make_state(now2);
    st.yaw_imu_rad = -static_cast<float>(kPi) + 0.05f;
    out = make_output(-1.0f, 0.0f, 0.0f);
    vis = make_vision(now2, 2);
    cmd = guard.compute_command(out, st, vis, now2);
    CHECK(guard.last_status() == GuardStatus::OK);
    const float expected2 = wrap_pi(
        st.yaw_imu_rad +
        std::clamp(-static_cast<float>(cfg.model_contract.action_decode.yaw_scale_rad) + bias_yaw,
                   -yaw_step, yaw_step));
    CHECK(nearf(cmd.yaw_cmd_rad, expected2));
    CHECK(cmd.yaw_cmd_rad > 0.0f);
  }

  // Aim trim bias clamping.
  {
    CalibConfig cfg = base;
    cfg.tunables.aim_trim.max_abs_bias_deg = 2.0;
    cfg.tunables.aim_trim.yaw_bias_rad = 0.5;
    cfg.tunables.aim_trim.pitch_bias_rad = -0.02;
    SafetyGuard guard(cfg);
    int64_t now = 1'200'000'000LL;
    RobotState st = make_state(now);
    st.yaw_imu_rad = 0.1f;
    st.pitch_imu_rad = 0.2f;
    PolicyOutput out = make_output(0.0f, 0.0f, 0.0f);
    VisionPacket vis = make_vision(now);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::OK);
    const float max_bias = static_cast<float>(deg2rad(2.0));
    CHECK(nearf(cmd.yaw_cmd_rad, wrap_pi(st.yaw_imu_rad + max_bias)));
    CHECK(nearf(cmd.pitch_cmd_rad, st.pitch_imu_rad - 0.02f));
  }

  // max_cmd_step_deg hard per-tick limit.
  {
    CalibConfig cfg = base;
    cfg.safety.action.max_cmd_step_deg.yaw = 3.0;
    cfg.safety.action.max_cmd_step_deg.pitch = 2.0;
    SafetyGuard guard(cfg);
    int64_t now = 1'300'000'000LL;
    RobotState st = make_state(now);
    st.yaw_imu_rad = 0.0f;
    st.pitch_imu_rad = 0.0f;
    PolicyOutput out = make_output(1.0f, 1.0f, 0.0f);
    VisionPacket vis = make_vision(now);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(nearf(cmd.yaw_cmd_rad, static_cast<float>(deg2rad(3.0))));
    CHECK(nearf(cmd.pitch_cmd_rad, static_cast<float>(deg2rad(2.0))));
  }
  return true;
}

bool test_pitch_limits_option_a(const CalibConfig& base) {
  CalibConfig cfg = base;
  SafetyGuard guard(cfg);
  int64_t now = 2'000'000'000LL;
  uint64_t seq = 1;

  auto run = [&](float pitch_imu_deg, float tilt_deg, float a1) {
    RobotState st = make_state(now);
    st.pitch_imu_rad = static_cast<float>(deg2rad(pitch_imu_deg));
    st.chassis_pitch_tilt_rad = static_cast<float>(deg2rad(tilt_deg));
    PolicyOutput out = make_output(0.0f, a1, 0.0f);
    VisionPacket vis = make_vision(now, seq++);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    now += 10'000'000LL;
    return cmd;
  };

  const double soft_min = cfg.safety.pitch.soft_min_deg;
  const double soft_max = cfg.safety.pitch.soft_max_deg;
  const double hard_min = cfg.safety.pitch.hard_min_deg;
  const double hard_max = cfg.safety.pitch.hard_max_deg;

  // Real-robot physical envelope synchronized in robot_calib.yaml.
  CHECK(nearf(static_cast<float>(soft_min), -24.0f));
  CHECK(nearf(static_cast<float>(soft_max), 28.0f));
  CHECK(nearf(static_cast<float>(hard_min), -24.0f));
  CHECK(nearf(static_cast<float>(hard_max), 28.0f));

  // Flat chassis: effective limits are soft limits [-24, +28] deg.
  {
    GimbalCommand cmd = run(45.0f, 0.0f, 1.0f);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(nearf(cmd.pitch_cmd_rad, static_cast<float>(deg2rad(soft_max))));
    cmd = run(-30.0f, 0.0f, -1.0f);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(nearf(cmd.pitch_cmd_rad, static_cast<float>(deg2rad(soft_min))));
  }

  // Uphill +10 deg: limits shift with chassis pitch tilt.
  {
    const double base_deg = 10.0;
    GimbalCommand cmd = run(45.0f, 10.0f, 1.0f);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(nearf(cmd.pitch_cmd_rad,
                static_cast<float>(deg2rad(base_deg + std::min(soft_max, hard_max)))));
    cmd = run(-30.0f, 10.0f, -1.0f);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(nearf(cmd.pitch_cmd_rad,
                static_cast<float>(deg2rad(base_deg + std::max(soft_min, hard_min)))));
  }

  // Downhill -10 deg.
  {
    const double base_deg = -10.0;
    GimbalCommand cmd = run(-50.0f, -10.0f, -1.0f);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(nearf(cmd.pitch_cmd_rad,
                static_cast<float>(deg2rad(base_deg + std::max(soft_min, hard_min)))));
    cmd = run(25.0f, -10.0f, 1.0f);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(nearf(cmd.pitch_cmd_rad,
                static_cast<float>(deg2rad(base_deg + std::min(soft_max, hard_max)))));
  }
  return true;
}

bool test_fire_locks(const CalibConfig& base) {
  // 20 Hz host hard lock: fire at 0, 50, ... ms.
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    int64_t t0 = 10'000'000'000LL;
    PolicyOutput out = make_output(0.0f, 0.0f, 1.0f);
    out.fire_ready = true;
    bool fired[10] = {};
    for (int i = 0; i < 10; ++i) {
      int64_t now = t0 + static_cast<int64_t>(i) * 10'000'000LL;
      RobotState st = make_state(now);
      st.heat_remaining = 100.0f;
      VisionPacket vis = make_vision(now, static_cast<uint64_t>(i + 1));
      GimbalCommand cmd = guard.compute_command(out, st, vis, now);
      CHECK(guard.last_status() == GuardStatus::OK);
      fired[i] = cmd.fire;
    }
    for (int i = 0; i < 10; ++i) {
      const bool expected = (i % 5 == 0);
      CHECK(fired[i] == expected);
    }
  }

  // Heat protection: margin 20.
  {
    CalibConfig cfg = base;
    int64_t now = 11'000'000'000LL;
    PolicyOutput out = make_output(0.0f, 0.0f, 1.0f);
    out.fire_ready = true;

    SafetyGuard guard_below(cfg);
    RobotState st = make_state(now);
    st.heat_remaining = 19.0f;
    VisionPacket vis = make_vision(now);
    GimbalCommand cmd = guard_below.compute_command(out, st, vis, now);
    CHECK(guard_below.last_status() == GuardStatus::OK);
    CHECK(!cmd.fire);

    SafetyGuard guard_at(cfg);
    st.heat_remaining = 20.0f;
    cmd = guard_at.compute_command(out, st, vis, now);
    CHECK(guard_at.last_status() == GuardStatus::OK);
    CHECK(cmd.fire);

    SafetyGuard guard_disabled(cfg);
    CalibConfig cfg_no_heat = cfg;
    cfg_no_heat.timing.referee.heat_protection_enabled = false;
    SafetyGuard guard_no_heat(cfg_no_heat);
    st.heat_remaining = 0.0f;
    cmd = guard_no_heat.compute_command(out, st, vis, now);
    CHECK(guard_no_heat.last_status() == GuardStatus::OK);
    CHECK(cmd.fire);
    (void)guard_disabled;
  }

  // Fire logit threshold strict >, threshold bounds clamp, fire_ready, enabled.
  {
    CalibConfig cfg = base;
    cfg.tunables.fire_control.enabled = true;
    cfg.tunables.fire_control.fire_logit_threshold = 0.3;
    cfg.tunables.fire_control.threshold_bounds = {{-1.0, 1.0}};
    int64_t now = 12'000'000'000LL;
    RobotState st = make_state(now);
    VisionPacket vis = make_vision(now);

    SafetyGuard guard_eq(cfg);
    PolicyOutput out = make_output(0.0f, 0.0f, 0.3f);
    out.fire_ready = true;
    GimbalCommand cmd = guard_eq.compute_command(out, st, vis, now);
    CHECK(guard_eq.last_status() == GuardStatus::OK);
    CHECK(!cmd.fire);

    SafetyGuard guard_gt(cfg);
    out = make_output(0.0f, 0.0f, 0.31f);
    out.fire_ready = true;
    cmd = guard_gt.compute_command(out, st, vis, now);
    CHECK(guard_gt.last_status() == GuardStatus::OK);
    CHECK(cmd.fire);

    SafetyGuard guard_not_ready(cfg);
    out = make_output(0.0f, 0.0f, 0.9f);
    out.fire_ready = false;
    cmd = guard_not_ready.compute_command(out, st, vis, now);
    CHECK(guard_not_ready.last_status() == GuardStatus::OK);
    CHECK(!cmd.fire);

    CalibConfig cfg_off = cfg;
    cfg_off.tunables.fire_control.enabled = false;
    SafetyGuard guard_off(cfg_off);
    out = make_output(0.0f, 0.0f, 0.9f);
    out.fire_ready = true;
    cmd = guard_off.compute_command(out, st, vis, now);
    CHECK(guard_off.last_status() == GuardStatus::OK);
    CHECK(!cmd.fire);

    // Threshold clamped to bounds: 5.0 -> 1.0, a2 clipped to 1.0 -> false.
    CalibConfig cfg_clamped = cfg;
    cfg_clamped.tunables.fire_control.fire_logit_threshold = 5.0;
    SafetyGuard guard_clamped(cfg_clamped);
    out = make_output(0.0f, 0.0f, 1.0f);
    out.fire_ready = true;
    cmd = guard_clamped.compute_command(out, st, vis, now);
    CHECK(guard_clamped.last_status() == GuardStatus::OK);
    CHECK(!cmd.fire);
  }
  return true;
}

bool test_degradation_paths(const CalibConfig& base) {
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();

  // NaN action.
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    int64_t now = 13'000'000'000LL;
    RobotState st = make_state(now);
    VisionPacket vis = make_vision(now);
    PolicyOutput out = make_output(0.1f, 0.1f, 0.1f);
    out.action_mean[1] = nan_f;
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::REJECTED_NAN);
    CHECK(!cmd.control_active);
    CHECK(!cmd.fire);
    CHECK(std::isfinite(cmd.yaw_cmd_rad));
    CHECK(std::isfinite(cmd.pitch_cmd_rad));
    CHECK(nearf(cmd.yaw_cmd_rad, st.yaw_imu_rad));
    CHECK(nearf(cmd.pitch_cmd_rad, st.pitch_imu_rad));
  }

  // Non-finite infer_ms.
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    int64_t now = 13'100'000'000LL;
    RobotState st = make_state(now);
    VisionPacket vis = make_vision(now);
    PolicyOutput out = make_output(0.1f, 0.1f, 0.1f);
    out.infer_ms = inf_f;
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::REJECTED_NAN);
    CHECK(!cmd.control_active && !cmd.fire);
    CHECK(std::isfinite(cmd.yaw_cmd_rad) && std::isfinite(cmd.pitch_cmd_rad));
  }

  // IMU invalid.
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    int64_t now = 13'200'000'000LL;
    RobotState st = make_state(now);
    st.valid = false;
    VisionPacket vis = make_vision(now);
    PolicyOutput out = make_output(0.1f, 0.1f, 0.1f);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::IMU_STALE);
    CHECK(!cmd.control_active && !cmd.fire);
    CHECK(std::isfinite(cmd.yaw_cmd_rad) && std::isfinite(cmd.pitch_cmd_rad));
  }

  // IMU stale (>50 ms) and boundary (==50 ms is fresh).
  {
    CalibConfig cfg = base;
    int64_t now = 13'300'000'000LL;
    RobotState st = make_state(now);
    st.rx_ts_ns = now - 60'000'000LL;
    VisionPacket vis = make_vision(now);
    PolicyOutput out = make_output(0.1f, 0.1f, 0.1f);
    SafetyGuard guard(cfg);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::IMU_STALE);
    CHECK(!cmd.control_active && !cmd.fire);
    CHECK(std::isfinite(cmd.yaw_cmd_rad) && std::isfinite(cmd.pitch_cmd_rad));

    SafetyGuard guard_edge(cfg);
    st.rx_ts_ns = now - 50'000'000LL;
    cmd = guard_edge.compute_command(out, st, vis, now);
    CHECK(guard_edge.last_status() == GuardStatus::OK);
    CHECK(cmd.control_active);
  }

  // Watchdog loop interval (>100 ms).
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    int64_t t0 = 13'400'000'000LL;
    RobotState st = make_state(t0);
    VisionPacket vis = make_vision(t0);
    PolicyOutput out = make_output(0.1f, 0.1f, 0.1f);
    GimbalCommand cmd = guard.compute_command(out, st, vis, t0);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(cmd.control_active);

    int64_t t1 = t0 + 150'000'000LL;
    st = make_state(t1);
    vis = make_vision(t1, 2);
    cmd = guard.compute_command(out, st, vis, t1);
    CHECK(guard.last_status() == GuardStatus::WATCHDOG_TIMEOUT);
    CHECK(!cmd.control_active && !cmd.fire);
    CHECK(std::isfinite(cmd.yaw_cmd_rad) && std::isfinite(cmd.pitch_cmd_rad));
  }

  // Watchdog slow inference (>100 ms).
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    int64_t now = 13'500'000'000LL;
    RobotState st = make_state(now);
    VisionPacket vis = make_vision(now);
    PolicyOutput out = make_output(0.1f, 0.1f, 0.1f);
    out.infer_ms = 150.0f;
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::WATCHDOG_TIMEOUT);
    CHECK(!cmd.control_active && !cmd.fire);
    CHECK(std::isfinite(cmd.yaw_cmd_rad) && std::isfinite(cmd.pitch_cmd_rad));
  }

  // Aim disabled releases and refreshes watchdog timestamp.
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    int64_t t0 = 13'600'000'000LL;
    RobotState st = make_state(t0);
    st.aim_enabled = false;
    VisionPacket vis = make_vision(t0);
    PolicyOutput out = make_output(0.1f, 0.1f, 0.1f);
    GimbalCommand cmd = guard.compute_command(out, st, vis, t0);
    CHECK(guard.last_status() == GuardStatus::AIM_DISABLED);
    CHECK(!cmd.control_active && !cmd.fire);
    CHECK(std::isfinite(cmd.yaw_cmd_rad) && std::isfinite(cmd.pitch_cmd_rad));

    int64_t t1 = t0 + 10'000'000LL;
    st = make_state(t1);
    vis = make_vision(t1, 2);
    cmd = guard.compute_command(out, st, vis, t1);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(cmd.control_active);
  }
  return true;
}

bool test_vision_loss_policy(const CalibConfig& base) {
  // Startup with no target ever seen -> immediate release_control.
  {
    CalibConfig cfg = base;
    cfg.safety.watchdog.on_vision_loss = "hold_and_cease_fire";
    SafetyGuard guard(cfg);
    int64_t t0 = 13'900'000'000LL;
    RobotState st = make_state(t0);
    VisionPacket empty{};
    empty.has_valid_target = false;
    PolicyOutput out = make_output(0.5f, 0.2f, 1.0f);
    out.fire_ready = true;
    GimbalCommand cmd = guard.compute_command(out, st, empty, t0);
    CHECK(guard.last_status() == GuardStatus::VISION_LOSS_RELEASE);
    CHECK(!cmd.control_active);
    CHECK(!cmd.fire);
  }

  // hold_and_cease_fire (default).
  {
    CalibConfig cfg = base;
    cfg.safety.watchdog.on_vision_loss = "hold_and_cease_fire";
    cfg.safety.watchdog.vision_loss_release_ms = 500.0;
    SafetyGuard guard(cfg);
    int64_t t0 = 14'000'000'000LL;
    RobotState st = make_state(t0);
    VisionPacket vis = make_vision(t0, 1);
    PolicyOutput out = make_output(0.1f, 0.1f, 0.0f);
    GimbalCommand last_cmd = guard.compute_command(out, st, vis, t0);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(last_cmd.control_active);

    const int64_t t_loss = t0 + 10'000'000LL;
    VisionPacket lost{};
    lost.frame_seq = 0;
    lost.exposure_ts_ns = 0;
    lost.has_valid_target = false;
    lost.target_epoch = 1;

    PolicyOutput fire_out = make_output(0.0f, 0.0f, 1.0f);
    fire_out.fire_ready = true;

    for (int i = 0; i < 10; ++i) {
      const int64_t now = t_loss + static_cast<int64_t>(i) * 50'000'000LL;
      st = make_state(now);
      GimbalCommand cmd = guard.compute_command(fire_out, st, lost, now);
      CHECK(guard.last_status() == GuardStatus::OK);
      CHECK(cmd.control_active);
      last_cmd = cmd;
    }

    const int64_t hold_ts = t_loss + 500'000'000LL;
    st = make_state(hold_ts);
    GimbalCommand cmd = guard.compute_command(fire_out, st, lost, hold_ts);
    CHECK(guard.last_status() == GuardStatus::VISION_LOSS_HOLD);
    CHECK(cmd.control_active);
    CHECK(!cmd.fire);
    CHECK(nearf(cmd.yaw_cmd_rad, last_cmd.yaw_cmd_rad));
    CHECK(nearf(cmd.pitch_cmd_rad, last_cmd.pitch_cmd_rad));
  }

  // release_control config.
  {
    CalibConfig cfg = base;
    cfg.safety.watchdog.on_vision_loss = "release_control";
    cfg.safety.watchdog.vision_loss_release_ms = 500.0;
    SafetyGuard guard(cfg);
    int64_t t0 = 14'100'000'000LL;
    RobotState st = make_state(t0);
    VisionPacket vis = make_vision(t0, 1);
    PolicyOutput out = make_output(0.1f, 0.1f, 0.0f);
    GimbalCommand cmd = guard.compute_command(out, st, vis, t0);
    CHECK(guard.last_status() == GuardStatus::OK);

    const int64_t t_loss = t0 + 10'000'000LL;
    VisionPacket lost{};
    lost.frame_seq = 0;
    lost.exposure_ts_ns = 0;
    lost.has_valid_target = false;
    PolicyOutput fire_out = make_output(0.0f, 0.0f, 1.0f);
    fire_out.fire_ready = true;

    for (int i = 0; i < 10; ++i) {
      const int64_t now = t_loss + static_cast<int64_t>(i) * 50'000'000LL;
      st = make_state(now);
      cmd = guard.compute_command(fire_out, st, lost, now);
      CHECK(guard.last_status() == GuardStatus::OK);
      CHECK(cmd.control_active);
    }
    const int64_t release_ts = t_loss + 500'000'000LL;
    st = make_state(release_ts);
    cmd = guard.compute_command(fire_out, st, lost, release_ts);
    CHECK(guard.last_status() == GuardStatus::VISION_LOSS_RELEASE);
    CHECK(!cmd.control_active);
    CHECK(!cmd.fire);
    CHECK(std::isfinite(cmd.yaw_cmd_rad) && std::isfinite(cmd.pitch_cmd_rad));
  }
  return true;
}

bool test_independent_fire_gates(const CalibConfig& base) {
  // 1. Camera frozen on the first valid packet (exposure 20 ms old), repeated
  //    every 10 ms with action[2] = +1.0. Fire must stop within 50 ms of the
  //    exposure age and vision loss must degrade at vision_loss_release_ms
  //    measured from the last valid exposure (not ~990 ms).
  {
    CalibConfig cfg = base;
    SafetyGuard guard(cfg);
    const int64_t t0 = 15'000'000'000LL;
    VisionPacket vis = make_vision(t0, 1);
    PolicyOutput out = make_output(0.0f, 0.0f, 1.0f);
    out.fire_ready = true;
    const int64_t fire_max_age_ns = static_cast<int64_t>(
        std::llround(cfg.safety.fire.max_vision_age_ms * 1e6));
    const int64_t release_ns = static_cast<int64_t>(
        std::llround(cfg.safety.watchdog.vision_loss_release_ms * 1e6));
    const int64_t expected_degrade_ms =
        (vis.exposure_ts_ns + release_ns - t0) / 1'000'000LL;

    int64_t first_degrade_offset_ms = -1;
    int64_t last_fire_offset_ms = -1;
    int fire_count = 0;
    for (int i = 0; i <= 60; ++i) {
      const int64_t now = t0 + static_cast<int64_t>(i) * 10'000'000LL;
      RobotState st = make_state(now);
      st.heat_remaining = 100.0f;
      GimbalCommand cmd = guard.compute_command(out, st, vis, now);
      const int64_t age_ns = now - vis.exposure_ts_ns;
      if (age_ns > fire_max_age_ns) {
        CHECK(!cmd.fire);
      }
      if (cmd.fire) {
        ++fire_count;
        last_fire_offset_ms = i * 10;
        CHECK(age_ns <= fire_max_age_ns);
      }
      if (now - vis.exposure_ts_ns < release_ns) {
        CHECK(guard.last_status() == GuardStatus::OK);
      }
      if (first_degrade_offset_ms < 0 && guard.last_status() != GuardStatus::OK) {
        first_degrade_offset_ms = i * 10;
        CHECK(guard.last_status() == GuardStatus::VISION_LOSS_HOLD);
        CHECK(!cmd.fire);
      }
      if (first_degrade_offset_ms >= 0) {
        CHECK(guard.last_status() == GuardStatus::VISION_LOSS_HOLD);
        CHECK(!cmd.fire);
      }
    }
    CHECK(fire_count >= 1);
    CHECK(last_fire_offset_ms <= 30);  // age <= 50 ms at t0+30 ms
    CHECK(first_degrade_offset_ms == expected_degrade_ms);
    CHECK(first_degrade_offset_ms <= 450);  // not the old double timeout (~990 ms)
  }

  // 2. Explicit no-target frame with negative fire_logit_threshold: fire is
  //    blocked immediately even while the vision-loss grace window is active.
  {
    CalibConfig cfg = base;
    cfg.tunables.fire_control.fire_logit_threshold = -1.0;
    SafetyGuard guard(cfg);
    const int64_t t0 = 16'000'000'000LL;
    RobotState st = make_state(t0);
    VisionPacket vis = make_vision(t0, 1);
    PolicyOutput out = make_output(0.0f, 0.0f, 0.0f);
    out.fire_ready = false;
    GimbalCommand cmd = guard.compute_command(out, st, vis, t0);
    CHECK(guard.last_status() == GuardStatus::OK);

    const int64_t t1 = t0 + 10'000'000LL;
    RobotState st1 = make_state(t1);
    VisionPacket no_target{};
    no_target.frame_seq = 2;
    no_target.exposure_ts_ns = t1 - 5'000'000LL;
    no_target.has_valid_target = false;
    no_target.locked_id = real_aim::ArmorName::NOT_ARMOR;
    PolicyOutput fire_out = make_output(0.0f, 0.0f, 1.0f);
    fire_out.fire_ready = true;
    cmd = guard.compute_command(fire_out, st1, no_target, t1);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(!cmd.fire);
  }

  // 3. inference_valid == false with negative threshold: fire is blocked.
  {
    CalibConfig cfg = base;
    cfg.tunables.fire_control.fire_logit_threshold = -1.0;
    SafetyGuard guard(cfg);
    const int64_t now = 17'000'000'000LL;
    RobotState st = make_state(now);
    VisionPacket vis = make_vision(now, 1);
    PolicyOutput out = make_output(0.0f, 0.0f, 1.0f);
    out.fire_ready = true;
    out.inference_valid = false;
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(guard.last_status() == GuardStatus::OK);
    CHECK(!cmd.fire);

    // Sanity: identical request with inference_valid=true does fire.
    SafetyGuard guard_ok(cfg);
    PolicyOutput valid_out = make_output(0.0f, 0.0f, 1.0f);
    valid_out.fire_ready = true;
    valid_out.inference_valid = true;
    cmd = guard_ok.compute_command(valid_out, st, vis, now);
    CHECK(guard_ok.last_status() == GuardStatus::OK);
    CHECK(cmd.fire);
  }

  // 4. Unknown / extinguished enemy color: fire is blocked even with negative
  //    threshold; RED and BLUE are still permitted.
  {
    CalibConfig cfg = base;
    cfg.tunables.fire_control.fire_logit_threshold = -1.0;
    const int64_t now = 18'000'000'000LL;
    VisionPacket vis = make_vision(now, 1);
    PolicyOutput out = make_output(0.0f, 0.0f, 1.0f);
    out.fire_ready = true;

    for (real_aim::Color color :
         {real_aim::Color::EXTINGUISH, real_aim::Color::PURPLE}) {
      SafetyGuard guard(cfg);
      RobotState st = make_state(now);
      st.enemy_color = color;
      GimbalCommand cmd = guard.compute_command(out, st, vis, now);
      CHECK(guard.last_status() == GuardStatus::OK);
      CHECK(!cmd.fire);
    }
    for (real_aim::Color color : {real_aim::Color::RED, real_aim::Color::BLUE}) {
      SafetyGuard guard(cfg);
      RobotState st = make_state(now);
      st.enemy_color = color;
      GimbalCommand cmd = guard.compute_command(out, st, vis, now);
      CHECK(guard.last_status() == GuardStatus::OK);
      CHECK(cmd.fire);
    }
  }
  return true;
}

bool test_saturated_slew_boost(const CalibConfig& base) {
  CalibConfig cfg = base;
  cfg.tunables.aim_trim.yaw_bias_rad = 0.0;
  SafetyGuard guard(cfg);
  int64_t now = 1'000'000'000LL;
  RobotState st = make_state(now);
  st.yaw_imu_rad = 0.0f;

  // 1. Small angle (cam_yaw = 5 deg): even if a0 is saturated, stays at normal yaw_scale_rad
  {
    VisionPacket vis = make_vision(now);
    const float d = 2.5f;
    const float ang = static_cast<float>(deg2rad(5.0));
    vis.plates[0].pnp_pos_norm = {{d * std::cos(ang) / 8.0f, d * std::sin(ang) / 8.0f, 0.0f}};
    PolicyOutput out = make_output(1.0f, 0.0f, 0.0f);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now);
    CHECK(nearf(cmd.yaw_cmd_rad, static_cast<float>(cfg.model_contract.action_decode.yaw_scale_rad)));
  }

  // 2. Large sudden jump (cam_yaw = 20 deg) with saturated a0 = +1.0: boosts to 20 deg!
  {
    VisionPacket vis = make_vision(now + 10'000'000LL, 2);
    const float d = 2.5f;
    const float ang = static_cast<float>(deg2rad(20.0));
    vis.plates[0].pnp_pos_norm = {{d * std::cos(ang) / 8.0f, d * std::sin(ang) / 8.0f, 0.0f}};
    PolicyOutput out = make_output(1.0f, 0.0f, 0.0f);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now + 10'000'000LL);
    CHECK(nearf(cmd.yaw_cmd_rad, ang, 1e-3f));
  }

  // 3. Very large jump (cam_yaw = -35 deg) with saturated a0 = -1.0: clamped safely at -25 deg!
  {
    VisionPacket vis = make_vision(now + 20'000'000LL, 3);
    const float d = 2.5f;
    const float ang = static_cast<float>(deg2rad(-35.0));
    vis.plates[0].pnp_pos_norm = {{d * std::cos(ang) / 8.0f, d * std::sin(ang) / 8.0f, 0.0f}};
    PolicyOutput out = make_output(-1.0f, 0.0f, 0.0f);
    GimbalCommand cmd = guard.compute_command(out, st, vis, now + 20'000'000LL);
    CHECK(nearf(cmd.yaw_cmd_rad, static_cast<float>(deg2rad(-25.0)), 1e-3f));
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cfg_path = (argc > 1) ? argv[1] : "configs/robot_calib.yaml";
  CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(cfg_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config " << cfg_path << ": " << e.what() << "\n";
    return 2;
  }

  struct Case {
    const char* name;
    bool (*fn)(const CalibConfig&);
  };
  const Case cases[] = {
      {"decode_wrap_trim_step_clamp", test_decode_wrap_trim_step_clamp},
      {"pitch_limits_option_a", test_pitch_limits_option_a},
      {"fire_locks", test_fire_locks},
      {"degradation_paths", test_degradation_paths},
      {"vision_loss_policy", test_vision_loss_policy},
      {"independent_fire_gates", test_independent_fire_gates},
      {"saturated_slew_boost", test_saturated_slew_boost},
  };
  int passed = 0;
  int total = 0;
  for (const auto& c : cases) {
    ++total;
    const bool ok = c.fn(cfg);
    if (ok) {
      ++passed;
      std::cout << "[PASS] control/" << c.name << "\n";
    } else {
      std::cerr << "[FAIL] control/" << c.name << "\n";
    }
  }
  std::cout << "control_module: " << passed << "/" << total << " passed\n";
  return (passed == total) ? 0 : 1;
}
