#include "policy/policy_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>

#include "policy/openvino_backend.hpp"
#include "policy/ort_backend.hpp"

namespace real_policy {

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

void PolicyRunner::reset() {
  h_state_.fill(0.0f);
  ++hidden_reset_count_;
  prev_action_.fill(0.0f);
  last_obs_.fill(0.0f);
  last_frame_seq_ = 0;
  last_target_epoch_ = 0;
  has_seen_epoch_ = false;
  vision_loss_start_ns_ = 0;
  has_vision_loss_start_ = false;
  loss_reset_done_ = false;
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
  if (config_.runtime.state_machine.h_reset_on_target_switch) {
    if (!has_seen_epoch_) {
      last_target_epoch_ = vis.target_epoch;
      has_seen_epoch_ = true;
    } else if (vis.target_epoch != last_target_epoch_) {
      reset_hidden();
      last_target_epoch_ = vis.target_epoch;
    }
  } else {
    last_target_epoch_ = vis.target_epoch;
    has_seen_epoch_ = true;
  }

  // 2. Hidden-state reset after sustained vision loss.
  const bool vision_stale = assembler_.is_vision_stale(vis, now_ns);
  const bool has_fresh_target = (!vision_stale) && vis.has_valid_target;
  if (has_fresh_target) {
    vision_loss_start_ns_ = 0;
    has_vision_loss_start_ = false;
    loss_reset_done_ = false;
  } else {
    if (!has_vision_loss_start_) {
      has_vision_loss_start_ = true;
      vision_loss_start_ns_ = now_ns;
    }
    const int64_t reset_after_ns = static_cast<int64_t>(
        std::llround(config_.runtime.state_machine.h_reset_on_vision_loss_ms * 1e6));
    if (!loss_reset_done_ && (now_ns - vision_loss_start_ns_) >= reset_after_ns) {
      reset_hidden();
      loss_reset_done_ = true;
    }
  }

  // 3. Assemble observation.
  last_obs_ = assembler_.assemble(vis, state, now_ns, last_frame_seq_, cooldown_steps_, prev_action_);
  if (vis.frame_seq != 0) {
    last_frame_seq_ = vis.frame_seq;
  }

  real_aim::PolicyOutput out{};
  out.fire_ready = (cooldown_steps_ == 0);
  out.cooldown_steps = cooldown_steps_;
  out.action_mean.fill(0.0f);
  out.est_pred.fill(0.0f);
  out.infer_ms = 0.0f;

  if (!ready_ || !backend_) {
    cooldown_steps_ = std::max(cooldown_steps_ - 1, 0);
    return out;
  }

  std::array<float, kActionDim> action_mean{};
  std::array<float, kEstPredDim> est_pred{};
  std::array<float, kHiddenDim> h_out{};
  action_mean.fill(0.0f);
  est_pred.fill(0.0f);
  h_out.fill(0.0f);

  const auto t0 = std::chrono::steady_clock::now();
  const bool infer_ok = backend_->infer(last_obs_, h_state_, action_mean, est_pred, h_out);
  const auto t1 = std::chrono::steady_clock::now();
  out.infer_ms =
      static_cast<float>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) * 1e-6f;

  if (!infer_ok) {
    action_mean.fill(std::numeric_limits<float>::quiet_NaN());
    est_pred.fill(0.0f);
  } else {
    bool h_out_finite = true;
    for (float v : h_out) {
      if (!std::isfinite(v)) {
        h_out_finite = false;
        break;
      }
    }
    if (!h_out_finite) {
      // Do not let a corrupted hidden state poison the next step; still pass
      // the raw action_mean through to safety/control.
      h_state_.fill(0.0f);
      ++hidden_reset_count_;
    } else {
      h_state_ = h_out;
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

uint64_t PolicyRunner::hidden_reset_count() const {
  return hidden_reset_count_;
}

}  // namespace real_policy
