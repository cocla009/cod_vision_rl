#pragma once

#include <cstdint>

#include <Eigen/Dense>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "comms/protocol.hpp"

namespace real_comms {

// Converts raw MCU payloads into the single standard Z-up pitch_link body
// frame defined by SYSTEM_ARCHITECTURE.md. All calibration values are loaded
// from CalibConfig at construction time.
class SensorCalibrator {
 public:
  explicit SensorCalibrator(const real_aim::CalibConfig& config);

  real_aim::RobotState calibrate(const McuToHostPayload& raw, int64_t rx_ts_ns);
  void reset();

  float last_valid_v_prev_ms() const;

 private:
  real_aim::CalibConfig config_;
  Eigen::Matrix3d R_pitch_from_imu_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d gyro_bias_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d accel_bias_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyro_scale_ = Eigen::Vector3d::Ones();
  Eigen::Vector3d accel_scale_ = Eigen::Vector3d::Ones();
  Eigen::Vector3d r_imu_delta_m_ = Eigen::Vector3d::Zero();
  bool apply_r_imu_compensation_ = false;

  double yaw_sign_ = 1.0;
  double pitch_sign_ = 1.0;
  double yaw_zero_offset_rad_ = 0.0;
  double pitch_zero_offset_rad_ = 0.0;

  double v_prev_init_ms_ = 24.5;
  double v_prev_min_ms_ = 15.0;
  double v_prev_max_ms_ = 30.0;
  float last_valid_v_prev_ms_ = 24.5f;
};

}  // namespace real_comms
