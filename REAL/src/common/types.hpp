#pragma once

#include <array>
#include <cstdint>

#include <Eigen/Dense>

namespace real_aim {

enum class Color : uint8_t { RED = 0, BLUE = 1, EXTINGUISH = 2, PURPLE = 3 };

enum class ArmorType : uint8_t { SMALL = 0, BIG = 1 };

enum class ArmorName : uint8_t {
  NOT_ARMOR = 0,
  ONE = 1,
  TWO = 2,
  THREE = 3,
  FOUR = 4,
  FIVE = 5,
  SENTRY = 7,
  OUTPOST = 8,
  BASE = 9,
};

// Single armor plate 18-dim observation matching obs[0:18] / [18:36] / [36:54]
struct PlateObs18 {
  std::array<float, 8> corners_norm{};
  std::array<float, 3> pnp_pos_norm{};
  std::array<float, 6> pnp_rot6d{};
  float valid = 0.0f;

  void clear() {
    corners_norm.fill(0.0f);
    pnp_pos_norm.fill(0.0f);
    pnp_rot6d.fill(0.0f);
    valid = 0.0f;
  }

  bool is_valid() const { return valid > 0.5f; }
};

struct VisionPacket {
  uint64_t frame_seq = 0;
  int64_t exposure_ts_ns = 0;

  std::array<PlateObs18, 3> plates{};
  float armor_size = 0.0f;
  std::array<float, 3> cls_onehot{};

  ArmorName locked_id = ArmorName::NOT_ARMOR;
  uint64_t target_epoch = 0;
  bool has_valid_target = false;
};

// Calibrated robot/IMU state latched by comms (1000 Hz raw -> latest snapshot)
struct RobotState {
  int64_t rx_ts_ns = 0;
  bool valid = false;

  float yaw_imu_rad = 0.0f;
  float pitch_imu_rad = 0.0f;
  float chassis_pitch_tilt_rad = 0.0f;

  std::array<float, 3> g_body{{0.0f, 0.0f, -1.0f}};
  std::array<float, 3> gyro_body_rads{};
  std::array<float, 3> accel_sf_body_ms2{{0.0f, 0.0f, 9.81f}};

  float yaw_enc_rad = 0.0f;
  float pitch_enc_rad = 0.0f;

  float v_prev_ms = 24.5f;
  float heat_remaining = 0.0f;
  Color enemy_color = Color::RED;
  bool aim_enabled = true;
};

struct PolicyOutput {
  std::array<float, 3> action_mean{};
  std::array<float, 15> est_pred{};
  float infer_ms = 0.0f;
  bool fire_ready = false;
  bool inference_valid = false;
  int cooldown_steps = 0;
};

struct GimbalCommand {
  bool control_active = false;
  float yaw_cmd_rad = 0.0f;
  float pitch_cmd_rad = 0.0f;
  bool fire = false;
};

struct BlackBoxFrame {
  int64_t now_ns = 0;
  VisionPacket vision{};
  RobotState robot_state{};
  PolicyOutput policy_output{};
  GimbalCommand gimbal_command{};
};

}  // namespace real_aim
