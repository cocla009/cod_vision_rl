#include "policy/obs_assembler.hpp"

#include <algorithm>
#include <cmath>

namespace real_policy {
namespace {

bool finite_value(float v) {
  return std::isfinite(v);
}

bool plate_finite(const real_aim::PlateObs18& p) {
  for (float v : p.corners_norm) {
    if (!std::isfinite(v)) return false;
  }
  for (float v : p.pnp_pos_norm) {
    if (!std::isfinite(v)) return false;
  }
  for (float v : p.pnp_rot6d) {
    if (!std::isfinite(v)) return false;
  }
  return std::isfinite(p.valid);
}

bool vec3_finite(const std::array<float, 3>& v) {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

}  // namespace

ObsAssembler::ObsAssembler(const real_aim::CalibConfig& config) : config_(config) {}

float ObsAssembler::compute_vision_age_s(const real_aim::VisionPacket& vis, int64_t now_ns) const {
  // vision.exposure_ts_ns is already aligned to exposure-center time on the
  // host monotonic clock by CameraDriver::compute_exposure_ts_ns(), regardless
  // of timing.vision.timestamp_source. Never re-apply fallback delays here:
  // doing so would double-count them, and a fixed constant would stop the age
  // from growing while a frame is held.
  const double raw_age_s = static_cast<double>(now_ns - vis.exposure_ts_ns) * 1e-9;
  const double bias_s = config_.tunables.latency_trim.vision_age_bias_ms * 1e-3;
  const double age_s = raw_age_s + bias_s;
  return static_cast<float>(std::max(0.0, age_s));
}

bool ObsAssembler::is_vision_stale(const real_aim::VisionPacket& vis, int64_t now_ns) const {
  if (vis.frame_seq == 0) {
    return true;
  }
  if (vis.exposure_ts_ns <= 0) {
    return true;
  }
  const int64_t timeout_ns = static_cast<int64_t>(
      std::llround(config_.vision.timing_vision.stale_timeout_ms * 1e6));
  return (now_ns - vis.exposure_ts_ns) > timeout_ns;
}

std::array<float, kObsDim> ObsAssembler::assemble(const real_aim::VisionPacket& vis,
                                                  const real_aim::RobotState& state,
                                                  int64_t now_ns,
                                                  uint64_t last_frame_seq,
                                                  int cooldown_steps,
                                                  const std::array<float, kActionDim>& prev_action) const {
  std::array<float, kObsDim> obs{};
  obs.fill(0.0f);

  const auto& sc = config_.model_contract.obs_scaling;
  const bool stale = is_vision_stale(vis, now_ns);

  // [0:54] three armor plates
  if (!stale) {
    for (std::size_t slot = 0; slot < 3; ++slot) {
      const real_aim::PlateObs18& p = vis.plates[slot];
      if (!p.is_valid() || !plate_finite(p)) {
        continue;  // whole 18-dim slot remains zero
      }
      const std::size_t base = slot * 18;
      for (std::size_t i = 0; i < 8; ++i) {
        obs[base + i] = p.corners_norm[i];
      }
      for (std::size_t i = 0; i < 3; ++i) {
        obs[base + 8 + i] = p.pnp_pos_norm[i];
      }
      for (std::size_t i = 0; i < 6; ++i) {
        obs[base + 11 + i] = p.pnp_rot6d[i];
      }
      obs[base + 17] = p.valid;
    }

    obs[54] = (vis.frame_seq != 0 && vis.frame_seq != last_frame_seq) ? 1.0f : 0.0f;
    const float age_s = compute_vision_age_s(vis, now_ns);
    const float age_norm_s = (sc.vision_age_norm_s > 0.0) ? static_cast<float>(sc.vision_age_norm_s) : 0.20f;
    obs[55] = std::clamp(age_s / age_norm_s, 0.0f, 1.0f);
    obs[56] = std::isfinite(vis.armor_size) ? vis.armor_size : 0.0f;
    for (std::size_t i = 0; i < 3; ++i) {
      obs[57 + i] = std::isfinite(vis.cls_onehot[i]) ? vis.cls_onehot[i] : 0.0f;
    }
  } else {
    // Vision timeout: obs[0:54]=0, is_new_frame=0, age=1, armor_size=0, cls=0
    obs[54] = 0.0f;
    obs[55] = 1.0f;
    obs[56] = 0.0f;
  }

  // [60:63] g_body
  {
    const auto& g = state.g_body;
    const bool finite = vec3_finite(g);
    const double norm = std::sqrt(static_cast<double>(g[0]) * g[0] + static_cast<double>(g[1]) * g[1] +
                                  static_cast<double>(g[2]) * g[2]);
    if (!finite || !(norm >= 1e-3)) {
      obs[60] = 0.0f;
      obs[61] = 0.0f;
      obs[62] = -1.0f;
    } else {
      obs[60] = g[0];
      obs[61] = g[1];
      obs[62] = g[2];
    }
  }

  // [63:66] gyro * gyro_obs_scale
  if (vec3_finite(state.gyro_body_rads)) {
    const float scale = static_cast<float>(sc.gyro_obs_scale);
    for (std::size_t i = 0; i < 3; ++i) {
      obs[63 + i] = state.gyro_body_rads[i] * scale;
    }
  } else {
    obs[63] = obs[64] = obs[65] = 0.0f;
  }

  // [66:69] accel specific force * accel_obs_scale
  if (vec3_finite(state.accel_sf_body_ms2)) {
    const float scale = static_cast<float>(sc.accel_obs_scale);
    for (std::size_t i = 0; i < 3; ++i) {
      obs[66 + i] = state.accel_sf_body_ms2[i] * scale;
    }
  } else {
    obs[66] = 0.0f;
    obs[67] = 0.0f;
    obs[68] = 9.81f * static_cast<float>(sc.accel_obs_scale);
  }

  // [69:72] [pitch_enc, sin(yaw_enc), cos(yaw_enc)]
  if (std::isfinite(state.pitch_enc_rad) && std::isfinite(state.yaw_enc_rad)) {
    obs[69] = state.pitch_enc_rad;
    obs[70] = std::sin(state.yaw_enc_rad);
    obs[71] = std::cos(state.yaw_enc_rad);
  } else {
    obs[69] = 0.0f;
    obs[70] = 0.0f;
    obs[71] = 1.0f;
  }

  // [72] v_prev_norm with range filter
  {
    double v_prev = static_cast<double>(state.v_prev_ms);
    const double lo = config_.timing.referee.v_prev_valid_range_ms[0];
    const double hi = config_.timing.referee.v_prev_valid_range_ms[1];
    const bool valid_range = std::isfinite(v_prev) && v_prev >= lo && v_prev <= hi;
    if (!valid_range) {
      v_prev = config_.timing.referee.v_prev_init_ms;
    }
    if (!std::isfinite(v_prev)) {
      v_prev = sc.v_prev_center_ms;
    }
    const double span = (std::abs(sc.v_prev_span_ms) > 1e-9) ? sc.v_prev_span_ms : 1.0;
    obs[72] = static_cast<float>((v_prev - sc.v_prev_center_ms) / span);
  }

  // [73:75] fire_ready / cooldown_rem
  {
    const int cd = std::max(cooldown_steps, 0);
    obs[73] = (cd == 0) ? 1.0f : 0.0f;
    const int cooldown_steps_total = std::max(sc.fire_cooldown_steps, 1);
    obs[74] = std::clamp(static_cast<float>(cd) / static_cast<float>(cooldown_steps_total), 0.0f, 1.0f);
  }

  // [75:78] previous clipped action
  {
    float clip_abs = static_cast<float>(config_.safety.action.clip_abs);
    if (!std::isfinite(clip_abs) || clip_abs <= 0.0f) {
      clip_abs = 1.0f;
    }
    for (std::size_t i = 0; i < 3; ++i) {
      const float a = prev_action[i];
      obs[75 + i] = finite_value(a) ? std::clamp(a, -clip_abs, clip_abs) : 0.0f;
    }
  }

  return obs;
}

}  // namespace real_policy
