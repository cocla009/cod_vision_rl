#include "policy/policy_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>

#include <Eigen/Geometry>

#include "policy/openvino_backend.hpp"
#include "policy/ort_backend.hpp"

namespace real_policy {
namespace {

constexpr double kPi = 3.14159265358979323846;

double wrap_pi_d(double angle) {
  const double two_pi = 2.0 * kPi;
  double wrapped = std::fmod(angle + kPi, two_pi);
  if (wrapped < 0.0) wrapped += two_pi;
  return wrapped - kPi;
}

bool finite3f(float a, float b, float c) {
  return std::isfinite(a) && std::isfinite(b) && std::isfinite(c);
}

}  // namespace

PolicyRunner::PolicyRunner(const real_aim::CalibConfig& config)
    : config_(config), assembler_(config) {
  const std::string& backend_name = config_.runtime.inference.backend;
  if (backend_name == "onnxruntime" || backend_name.empty()) {
    backend_ = std::make_unique<OnnxRuntimeBackend>();
  } else if (backend_name == "openvino") {
    backend_ = std::make_unique<OpenVinoBackend>();
  } else {
    backend_.reset();
  }
  std::string ignored;
  (void)initialize(&ignored);
}

PolicyRunner::PolicyRunner(const real_aim::CalibConfig& config,
                           std::unique_ptr<PolicyBackend> backend)
    : config_(config), assembler_(config), backend_(std::move(backend)) {
  std::string ignored;
  (void)initialize(&ignored);
}

PolicyRunner::~PolicyRunner() = default;

bool PolicyRunner::initialize(std::string* error_msg) {
  if (!backend_) {
    ready_ = false;
    if (error_msg) *error_msg = "policy backend is null or unsupported backend name";
    return false;
  }
  if (ready_) {
    return true;
  }
  std::string err;
  const bool ok = backend_->load(config_, &err);
  ready_ = ok && backend_->is_loaded();
  if (!ready_ && error_msg) {
    if (!err.empty()) {
      *error_msg = err;
    } else if (ok) {
      *error_msg = "backend load returned true but is_loaded() is false";
    } else {
      *error_msg = "backend load failed";
    }
  }
  return ready_;
}

bool PolicyRunner::is_ready() const {
  return ready_;
}

bool PolicyRunner::has_aux_ff() const {
  return ready_ && backend_ && backend_->has_aux_ff();
}

void PolicyRunner::clear_blind_latch() {
  has_blind_latch_ = false;
  last_valid_est_pred_.fill(0.0f);
  last_valid_est_ts_ns_ = 0;
  last_valid_yaw_rad_ = 0.0f;
  last_valid_pitch_rad_ = 0.0f;
  last_aim_yaw_rad_ = 0.0f;
  last_aim_pitch_rad_ = 0.0f;
}

void PolicyRunner::reset() {
  h_state_.fill(0.0f);
  ++hidden_reset_count_;
  prev_action_.fill(0.0f);
  last_obs_.fill(0.0f);
  last_frame_seq_ = 0;
  last_target_epoch_ = 0;
  has_seen_epoch_ = false;
  vision_loss_start_ns_ = 0;
  has_seen_valid_target_ = false;
  has_vision_loss_start_ = false;
  loss_reset_done_ = false;
  last_valid_vis_ = real_aim::VisionPacket{};
  has_last_valid_vis_ = false;
  last_aux_ff_ = AuxFeedforward{};
  clear_blind_latch();
  // Physical fire cooldown is intentionally preserved.
}

void PolicyRunner::reset_hidden() {
  h_state_.fill(0.0f);
  ++hidden_reset_count_;
}

real_aim::PolicyOutput PolicyRunner::step(const real_aim::VisionPacket& vis,
                                          const real_aim::RobotState& state,
                                          int64_t now_ns) {
  // 1. Hidden-state reset on target epoch switch.
  const bool epoch_switched =
      has_seen_epoch_ && (vis.target_epoch != last_target_epoch_);
  if (config_.runtime.state_machine.h_reset_on_target_switch) {
    if (!has_seen_epoch_) {
      last_target_epoch_ = vis.target_epoch;
      has_seen_epoch_ = true;
    } else if (epoch_switched) {
      reset_hidden();
      last_valid_vis_ = real_aim::VisionPacket{};
      has_last_valid_vis_ = false;
      last_target_epoch_ = vis.target_epoch;
    }
  } else {
    last_target_epoch_ = vis.target_epoch;
    has_seen_epoch_ = true;
  }
  if (epoch_switched) {
    clear_blind_latch();
  }

  const double hold_ms = config_.runtime.state_machine.occlusion_hold_ms;
  const double coast_ms = config_.runtime.state_machine.occlusion_coast_ms;
  const int64_t hold_ns =
      static_cast<int64_t>(std::llround(std::max(0.0, hold_ms) * 1e6));
  const int64_t coast_ns = static_cast<int64_t>(
      std::llround(std::max(hold_ms, coast_ms) * 1e6));
  const int64_t reset_after_ns = static_cast<int64_t>(
      std::llround(std::max(0.0, config_.runtime.state_machine.h_reset_on_vision_loss_ms) *
                    1e6));

  // 2. Hidden-state reset after sustained vision loss; skip inference when idle
  //    (before first valid target or after sustained vision loss timeout) so
  //    the hidden state does not drift on empty scenes.
  const bool vision_stale = assembler_.is_vision_stale(vis, now_ns);
  const bool has_fresh_target = (!vision_stale) && vis.has_valid_target;
  if (has_fresh_target) {
    has_seen_valid_target_ = true;
    last_valid_vis_ = vis;
    has_last_valid_vis_ = true;
    vision_loss_start_ns_ = 0;
    has_vision_loss_start_ = false;
    loss_reset_done_ = false;
  } else if (has_seen_valid_target_) {
    if (!has_vision_loss_start_) {
      has_vision_loss_start_ = true;
      // Single-source loss timer: anchor on the last valid exposure timestamp
      // so frozen/repeated packets or explicit no-target frames do not add an
      // extra stale_timeout delay before h_reset_on_vision_loss_ms is counted.
      if (has_last_valid_vis_ && last_valid_vis_.exposure_ts_ns > 0) {
        vision_loss_start_ns_ = last_valid_vis_.exposure_ts_ns;
      } else {
        vision_loss_start_ns_ = now_ns;
      }
    }
    if (!loss_reset_done_ && (now_ns - vision_loss_start_ns_) >= reset_after_ns) {
      reset_hidden();
      prev_action_.fill(0.0f);
      last_valid_vis_ = real_aim::VisionPacket{};
      has_last_valid_vis_ = false;
      clear_blind_latch();
      loss_reset_done_ = true;
    }
  }
  const bool skip_idle_infer = (!has_fresh_target) && (!has_seen_valid_target_ || loss_reset_done_);

  // 2b. Bounded occlusion relay classification:
  //   0..hold             -> ONNX hold_latched (is_new_frame=0, age grows)
  //   hold..coast         -> relative-decay blind coast (fire disabled)
  //   coast..h_reset      -> frozen last aiming angle (no p_c_free branch)
  //   >= h_reset          -> hidden state + latches cleared, inference skipped
  const bool loss_timer_active =
      (!has_fresh_target) && has_seen_valid_target_ && has_vision_loss_start_ &&
      (!loss_reset_done_);
  const int64_t loss_elapsed_ns =
      loss_timer_active ? (now_ns - vision_loss_start_ns_) : 0;
  const bool blind_stage =
      loss_timer_active && has_blind_latch_ && (loss_elapsed_ns > hold_ns) &&
      (loss_elapsed_ns < reset_after_ns);
  const bool blind_no_latch_skip =
      loss_timer_active && (!has_blind_latch_) && (loss_elapsed_ns > hold_ns);

  // 3. Assemble observation. During brief occlusion / hit-blink (<= hold) on
  //    the same target, keep feeding the last valid vision packet with
  //    is_new_frame=0 and advancing vision_age_norm so the ONNX graph stays on
  //    its gyro-stabilized hold_latched path instead of hard-switching to the
  //    biased p_c_free head.
  const bool hold_last_valid =
      (!has_fresh_target) && (!skip_idle_infer) && (!blind_stage) &&
      has_last_valid_vis_ &&
      (last_valid_vis_.target_epoch == vis.target_epoch) &&
      has_vision_loss_start_ &&
      (loss_elapsed_ns <= hold_ns) &&
      (!assembler_.is_vision_stale(last_valid_vis_, now_ns));
  const real_aim::VisionPacket& vis_for_obs = hold_last_valid ? last_valid_vis_ : vis;
  last_obs_ = assembler_.assemble(vis_for_obs, state, now_ns, last_frame_seq_, cooldown_steps_, prev_action_);
  if (vis_for_obs.frame_seq != 0) {
    last_frame_seq_ = vis_for_obs.frame_seq;
  }

  real_aim::PolicyOutput out{};
  out.fire_ready = (cooldown_steps_ == 0);
  out.inference_valid = false;
  out.cooldown_steps = cooldown_steps_;
  out.action_mean.fill(0.0f);
  out.est_pred.fill(0.0f);
  out.infer_ms = 0.0f;
  // Always clear aux_ff at step start so idle / blind_stage / invalid ticks
  // never leak stale velocity feedforward to the MCU.
  last_aux_ff_ = AuxFeedforward{};

  if (blind_stage) {
    // Bounded relative-decay blind coast: never run ONNX p_c_free here and
    // never allow firing.
    float yaw_scale = static_cast<float>(config_.model_contract.action_decode.yaw_scale_rad);
    float pitch_scale = static_cast<float>(config_.model_contract.action_decode.pitch_scale_rad);
    if (!std::isfinite(yaw_scale) || yaw_scale <= 0.0f) yaw_scale = 0.20f;
    if (!std::isfinite(pitch_scale) || pitch_scale <= 0.0f) pitch_scale = 0.15f;

    bool freeze = false;
    if (!std::isfinite(last_valid_yaw_rad_) || !std::isfinite(last_valid_pitch_rad_) ||
        !std::isfinite(last_aim_yaw_rad_) || !std::isfinite(last_aim_pitch_rad_)) {
      freeze = true;
    }
    for (float v : last_valid_est_pred_) {
      if (!std::isfinite(v)) {
        freeze = true;
        break;
      }
    }

    const float p_scale = 8.0f;
    const float v_scale = 4.0f;
    const float omega_scale = 12.0f;
    const double p_cb_x = static_cast<double>(last_valid_est_pred_[0]) * p_scale;
    const double p_cb_y = static_cast<double>(last_valid_est_pred_[1]) * p_scale;
    const double p_cb_z = static_cast<double>(last_valid_est_pred_[2]) * p_scale;
    const double v_rel_x = static_cast<double>(last_valid_est_pred_[3]) * v_scale;
    const double v_rel_y = static_cast<double>(last_valid_est_pred_[4]) * v_scale;
    const double v_rel_z = static_cast<double>(last_valid_est_pred_[5]) * v_scale;
    const double omega = static_cast<double>(last_valid_est_pred_[6]) * omega_scale;
    const double p_norm = std::sqrt(p_cb_x * p_cb_x + p_cb_y * p_cb_y + p_cb_z * p_cb_z);
    const double gyro_z = static_cast<double>(state.gyro_body_rads[2]);
    if (!std::isfinite(omega) || !std::isfinite(p_norm) || !std::isfinite(gyro_z) ||
        !finite3f(last_valid_est_pred_[0], last_valid_est_pred_[1], last_valid_est_pred_[2]) ||
        !finite3f(last_valid_est_pred_[3], last_valid_est_pred_[4], last_valid_est_pred_[5]) ||
        std::abs(omega) > 0.8 || std::abs(gyro_z) > 2.5 || p_norm < 0.3) {
      freeze = true;
    }

    double yaw_coast = static_cast<double>(last_aim_yaw_rad_);
    double pitch_coast = static_cast<double>(last_aim_pitch_rad_);
    if (!freeze && loss_elapsed_ns <= coast_ns) {
      // Rotate last body-frame target estimate into the latched inertial frame.
      const Eigen::AngleAxisd yaw_rot(static_cast<double>(last_valid_yaw_rad_),
                                      Eigen::Vector3d::UnitZ());
      const Eigen::AngleAxisd pitch_rot(-static_cast<double>(last_valid_pitch_rad_),
                                        Eigen::Vector3d::UnitY());
      const Eigen::Matrix3d R_inertial_from_body = (yaw_rot * pitch_rot).toRotationMatrix();
      const Eigen::Vector3d p_0 = R_inertial_from_body *
                                  Eigen::Vector3d(p_cb_x, p_cb_y, p_cb_z);
      const Eigen::Vector3d v_0 = R_inertial_from_body *
                                  Eigen::Vector3d(v_rel_x, v_rel_y, v_rel_z);
      const double v_norm = v_0.norm();
      const double v_ratio = v_norm / 0.20;
      const double w_v = std::clamp(v_ratio * v_ratio, 0.0, 1.0);
      const double dt_coast =
          std::max(0.0, static_cast<double>(now_ns - last_valid_est_ts_ns_) * 1e-9);
      constexpr double kTau = 0.15;
      const double dt_eff = kTau * (1.0 - std::exp(-dt_coast / kTau));
      const Eigen::Vector3d p_pred = p_0 + (w_v * v_0) * dt_eff;
      const double xy_norm = std::hypot(p_pred.x(), p_pred.y());
      if (finite3f(static_cast<float>(p_pred.x()), static_cast<float>(p_pred.y()),
                   static_cast<float>(p_pred.z())) &&
          p_pred.norm() >= 0.3 && xy_norm > 1e-6) {
        const double yaw = std::atan2(p_pred.y(), p_pred.x());
        const double pitch = std::atan2(p_pred.z(), xy_norm);
        if (std::isfinite(yaw) && std::isfinite(pitch)) {
          yaw_coast = yaw;
          pitch_coast = pitch;
        } else {
          freeze = true;
        }
      } else {
        freeze = true;
      }
    }

    double yaw_aim = static_cast<double>(last_aim_yaw_rad_);
    double pitch_aim = static_cast<double>(last_aim_pitch_rad_);
    if (!freeze) {
      // Cosine-blend from the latched aim to the coast aim over the first
      // 50 ms of the coast window to avoid any command step at the boundary.
      const double coast_elapsed_ms =
          static_cast<double>(loss_elapsed_ns) * 1e-6 - hold_ms;
      const double blend = std::clamp(coast_elapsed_ms / 50.0, 0.0, 1.0);
      const double w = 0.5 * (1.0 - std::cos(kPi * blend));
      yaw_aim = wrap_pi_d(static_cast<double>(last_aim_yaw_rad_) +
                          w * wrap_pi_d(yaw_coast - static_cast<double>(last_aim_yaw_rad_)));
      pitch_aim = static_cast<double>(last_aim_pitch_rad_) +
                  w * (pitch_coast - static_cast<double>(last_aim_pitch_rad_));
      if (!std::isfinite(yaw_aim) || !std::isfinite(pitch_aim)) {
        freeze = true;
        yaw_aim = static_cast<double>(last_aim_yaw_rad_);
        pitch_aim = static_cast<double>(last_aim_pitch_rad_);
      }
    }

    float act0 = 0.0f;
    float act1 = 0.0f;
    if (std::isfinite(state.yaw_imu_rad) && std::isfinite(state.pitch_imu_rad)) {
      const double dyaw = wrap_pi_d(yaw_aim - static_cast<double>(state.yaw_imu_rad));
      const double dpitch = pitch_aim - static_cast<double>(state.pitch_imu_rad);
      if (std::isfinite(dyaw) && std::isfinite(dpitch)) {
        act0 = static_cast<float>(std::clamp(dyaw / yaw_scale, -1.0, 1.0));
        act1 = static_cast<float>(std::clamp(dpitch / pitch_scale, -1.0, 1.0));
      }
    }
    out.action_mean = {{act0, act1, -1.0f}};
    out.fire_ready = false;
    out.inference_valid = true;
    out.est_pred = last_valid_est_pred_;
    out.infer_ms = 0.0f;
    out.cooldown_steps = cooldown_steps_;

    float clip_abs = static_cast<float>(config_.safety.action.clip_abs);
    if (!std::isfinite(clip_abs) || clip_abs <= 0.0f) clip_abs = 1.0f;
    for (std::size_t i = 0; i < kActionDim; ++i) {
      const float a = out.action_mean[i];
      prev_action_[i] = std::isfinite(a) ? std::clamp(a, -clip_abs, clip_abs) : 0.0f;
    }
    cooldown_steps_ = std::max(cooldown_steps_ - 1, 0);
    return out;
  }

  if (!ready_ || !backend_ || skip_idle_infer || blind_no_latch_skip) {
    if (skip_idle_infer || blind_no_latch_skip) {
      prev_action_.fill(0.0f);
    }
    cooldown_steps_ = std::max(cooldown_steps_ - 1, 0);
    return out;
  }

  std::array<float, kActionDim> action_mean{};
  std::array<float, kEstPredDim> est_pred{};
  std::array<float, kHiddenDim> h_out{};
  std::array<float, kAuxFfDim> aux_ff{};
  bool aux_valid = false;
  action_mean.fill(0.0f);
  est_pred.fill(0.0f);
  h_out.fill(0.0f);
  aux_ff.fill(0.0f);

  const auto t0 = std::chrono::steady_clock::now();
  const bool infer_ok = backend_->infer_with_aux(
      last_obs_, h_state_, action_mean, est_pred, h_out, aux_ff, aux_valid);
  const auto t1 = std::chrono::steady_clock::now();
  out.infer_ms =
      static_cast<float>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) * 1e-6f;

  if (!infer_ok) {
    action_mean.fill(std::numeric_limits<float>::quiet_NaN());
    est_pred.fill(0.0f);
    out.inference_valid = false;
  } else {
    auto all_finite = [](const auto& values) {
      for (float v : values) {
        if (!std::isfinite(v)) {
          return false;
        }
      }
      return true;
    };
    const bool action_finite = all_finite(action_mean);
    const bool est_pred_finite = all_finite(est_pred);
    const bool h_out_finite = all_finite(h_out);
    if (!action_finite || !est_pred_finite || !h_out_finite) {
      // Do not let a corrupted hidden state or garbage action poison the next
      // step; discard this tick's output and mark inference invalid.
      h_state_.fill(0.0f);
      ++hidden_reset_count_;
      action_mean.fill(0.0f);
      est_pred.fill(0.0f);
      out.inference_valid = false;
    } else {
      h_state_ = h_out;
      out.inference_valid = true;
      if (aux_valid && all_finite(aux_ff) && aux_ff[3] > 0.5f) {
        // Clamp to MCU v2 hard safety bounds (05_MCU_SYNC_SPEC.md section 2.2).
        last_aux_ff_.yaw_rate_ff_rads = std::clamp(aux_ff[0], -3.0f, 3.0f);
        last_aux_ff_.pitch_rate_ff_rads = std::clamp(aux_ff[1], -2.0f, 2.0f);
        last_aux_ff_.best_plate_idx = static_cast<int>(std::lround(aux_ff[2]));
        last_aux_ff_.has_valid_face = true;
        last_aux_ff_.valid = true;
      }
      if (has_fresh_target) {
        // Latch the valid inference estimate and inertial aim for the bounded
        // occlusion relay.
        last_valid_est_pred_ = est_pred;
        last_valid_est_ts_ns_ = now_ns;
        last_valid_yaw_rad_ = state.yaw_imu_rad;
        last_valid_pitch_rad_ = state.pitch_imu_rad;
        float yaw_scale =
            static_cast<float>(config_.model_contract.action_decode.yaw_scale_rad);
        float pitch_scale =
            static_cast<float>(config_.model_contract.action_decode.pitch_scale_rad);
        if (!std::isfinite(yaw_scale) || yaw_scale <= 0.0f) yaw_scale = 0.20f;
        if (!std::isfinite(pitch_scale) || pitch_scale <= 0.0f) pitch_scale = 0.15f;
        const float a0 = std::clamp(action_mean[0], -1.0f, 1.0f);
        const float a1 = std::clamp(action_mean[1], -1.0f, 1.0f);
        if (std::isfinite(state.yaw_imu_rad) && std::isfinite(state.pitch_imu_rad) &&
            std::isfinite(a0) && std::isfinite(a1)) {
          last_aim_yaw_rad_ = state.yaw_imu_rad + yaw_scale * a0;
          last_aim_pitch_rad_ = state.pitch_imu_rad + pitch_scale * a1;
          has_blind_latch_ = true;
        }
      }
    }
  }

  out.action_mean = action_mean;
  out.est_pred = est_pred;

  float clip_abs = static_cast<float>(config_.safety.action.clip_abs);
  if (!std::isfinite(clip_abs) || clip_abs <= 0.0f) {
    clip_abs = 1.0f;
  }
  for (std::size_t i = 0; i < kActionDim; ++i) {
    const float a = action_mean[i];
    prev_action_[i] = std::isfinite(a) ? std::clamp(a, -clip_abs, clip_abs) : 0.0f;
  }

  // Cooldown used by this step's obs/output has already been observed; now
  // advance one 100 Hz tick.
  cooldown_steps_ = std::max(cooldown_steps_ - 1, 0);
  return out;
}

void PolicyRunner::notify_fire_executed() {
  const int total = std::max(config_.model_contract.obs_scaling.fire_cooldown_steps, 1);
  cooldown_steps_ = std::max(total - 1, 0);
}

const std::array<float, kObsDim>& PolicyRunner::last_obs() const {
  return last_obs_;
}

const AuxFeedforward& PolicyRunner::last_aux_ff() const {
  return last_aux_ff_;
}

uint64_t PolicyRunner::hidden_reset_count() const {
  return hidden_reset_count_;
}

}  // namespace real_policy
