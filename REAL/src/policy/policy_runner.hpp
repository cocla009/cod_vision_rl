#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "policy/obs_assembler.hpp"
#include "policy/policy_backend.hpp"

namespace real_policy {

// Optional analytical velocity feedforward extracted from 4-output ONNX models
// (aux_ff = [yaw_rate_ff, pitch_rate_ff, best_idx, has_valid_face]).
// Kept outside real_aim::PolicyOutput to preserve the fixed 464-byte
// BlackBoxFrame binary layout.
struct AuxFeedforward {
  float yaw_rate_ff_rads = 0.0f;
  float pitch_rate_ff_rads = 0.0f;
  int best_plate_idx = -1;
  bool has_valid_face = false;
  bool valid = false;
};

// Owns the backend, hidden GRU state, fire cooldown and vision frame tracking
// for the 100 Hz policy loop.
class PolicyRunner {
 public:
  explicit PolicyRunner(const real_aim::CalibConfig& config);
  PolicyRunner(const real_aim::CalibConfig& config, std::unique_ptr<PolicyBackend> backend);
  ~PolicyRunner();

  PolicyRunner(const PolicyRunner&) = delete;
  PolicyRunner& operator=(const PolicyRunner&) = delete;

  bool initialize(std::string* error_msg = nullptr);
  bool is_ready() const;
  bool has_aux_ff() const;

  // Zero hidden state, prev_action and vision tracking state; does NOT clear
  // the physical fire cooldown.
  void reset();
  void reset_hidden();

  real_aim::PolicyOutput step(const real_aim::VisionPacket& vis,
                              const real_aim::RobotState& state,
                              int64_t now_ns);

  // Called when the fire control layer decides to actually fire this tick.
  void notify_fire_executed();

  const std::array<float, kObsDim>& last_obs() const;
  const AuxFeedforward& last_aux_ff() const;
  uint64_t hidden_reset_count() const;

 private:
  real_aim::CalibConfig config_;
  ObsAssembler assembler_;
  std::unique_ptr<PolicyBackend> backend_;
  bool ready_ = false;

  std::array<float, kHiddenDim> h_state_{};
  std::array<float, kObsDim> last_obs_{};
  std::array<float, kActionDim> prev_action_{};

  int cooldown_steps_ = 0;
  uint64_t last_frame_seq_ = 0;

  uint64_t last_target_epoch_ = 0;
  bool has_seen_epoch_ = false;

  int64_t vision_loss_start_ns_ = 0;
  bool has_seen_valid_target_ = false;
  bool has_vision_loss_start_ = false;
  bool loss_reset_done_ = false;

  real_aim::VisionPacket last_valid_vis_{};
  bool has_last_valid_vis_ = false;

  // Blind-coast latch captured on the last valid inference tick.
  bool has_blind_latch_ = false;
  std::array<float, kEstPredDim> last_valid_est_pred_{};
  int64_t last_valid_est_ts_ns_ = 0;
  float last_valid_yaw_rad_ = 0.0f;
  float last_valid_pitch_rad_ = 0.0f;
  float last_aim_yaw_rad_ = 0.0f;
  float last_aim_pitch_rad_ = 0.0f;

  void clear_blind_latch();

  AuxFeedforward last_aux_ff_{};
  uint64_t hidden_reset_count_ = 0;
};

}  // namespace real_policy
