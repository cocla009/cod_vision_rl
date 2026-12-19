#include "comms/sensor_calibrator.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace real_comms {
namespace {

constexpr double kPi = 3.14159265358979323846;

double wrap_pi(double angle) {
  const double two_pi = 2.0 * kPi;
  double wrapped = std::fmod(angle + kPi, two_pi);
  if (wrapped < 0.0) wrapped += two_pi;
  return wrapped - kPi;
}

Eigen::Matrix3d rotation_from_quaternion(double w, double x, double y, double z) {
  // Input quaternion must already be normalized.
  const double xx = x * x;
  const double yy = y * y;
  const double zz = z * z;
  const double xy = x * y;
  const double xz = x * z;
  const double yz = y * z;
  const double wx = w * x;
  const double wy = w * y;
  const double wz = w * z;

  Eigen::Matrix3d r;
  r << 1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
      2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
      2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy);
  return r;
}

bool finite_vec3(const std::array<float, 3>& v) {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

bool finite_state(const real_aim::RobotState& s) {
  if (!std::isfinite(s.yaw_imu_rad) || !std::isfinite(s.pitch_imu_rad) ||
      !std::isfinite(s.chassis_pitch_tilt_rad) || !std::isfinite(s.yaw_enc_rad) ||
      !std::isfinite(s.pitch_enc_rad) || !std::isfinite(s.v_prev_ms) ||
      !std::isfinite(s.heat_remaining)) {
    return false;
  }
  return finite_vec3(s.g_body) && finite_vec3(s.gyro_body_rads) &&
         finite_vec3(s.accel_sf_body_ms2);
}

}  // namespace

SensorCalibrator::SensorCalibrator(const real_aim::CalibConfig& config) : config_(config) {
  const auto& imu = config_.extrinsics.imu_to_pitch_link;
  R_pitch_from_imu_ = imu.R_pitch_from_imu;
  gyro_bias_ = Eigen::Vector3d(imu.gyro_bias_rads[0], imu.gyro_bias_rads[1], imu.gyro_bias_rads[2]);
  accel_bias_ =
      Eigen::Vector3d(imu.accel_bias_ms2[0], imu.accel_bias_ms2[1], imu.accel_bias_ms2[2]);
  gyro_scale_ = Eigen::Vector3d(imu.gyro_scale[0], imu.gyro_scale[1], imu.gyro_scale[2]);
  accel_scale_ = Eigen::Vector3d(imu.accel_scale[0], imu.accel_scale[1], imu.accel_scale[2]);
  apply_r_imu_compensation_ = imu.apply_model_r_imu_compensation;

  Eigen::Vector3d baked_r = imu.r_imu_true_m;
  const auto* model = config_.active_model();
  if (model != nullptr) {
    baked_r = model->baked_scalars.r_imu_pitch_m;
  }
  r_imu_delta_m_ = imu.r_imu_true_m - baked_r;

  const auto& enc = config_.extrinsics.encoders;
  yaw_sign_ = enc.yaw_sign_to_std_ccw;
  pitch_sign_ = enc.pitch_sign_to_std_elev_up;
  yaw_zero_offset_rad_ = enc.yaw_zero_offset_rad;
  pitch_zero_offset_rad_ = enc.pitch_zero_offset_rad;

  const auto& ref = config_.timing.referee;
  v_prev_init_ms_ = ref.v_prev_init_ms;
  v_prev_min_ms_ = ref.v_prev_valid_range_ms[0];
  v_prev_max_ms_ = ref.v_prev_valid_range_ms[1];
  last_valid_v_prev_ms_ = static_cast<float>(v_prev_init_ms_);
}

void SensorCalibrator::reset() {
  last_valid_v_prev_ms_ = static_cast<float>(v_prev_init_ms_);
}

float SensorCalibrator::last_valid_v_prev_ms() const {
  return last_valid_v_prev_ms_;
}

real_aim::RobotState SensorCalibrator::calibrate(const McuToHostPayload& raw, int64_t rx_ts_ns) {
  real_aim::RobotState state{};
  state.rx_ts_ns = rx_ts_ns;
  switch (raw.enemy_color) {
    case 0u:
      state.enemy_color = real_aim::Color::RED;
      break;
    case 1u:
      state.enemy_color = real_aim::Color::BLUE;
      break;
    default:
      state.enemy_color = real_aim::Color::EXTINGUISH;
      break;
  }
  state.aim_enabled = (raw.flags & kFlagAimEnabled) != 0u;

  // 1. IMU bias/scale removal and extrinsic rotation into pitch_link body.
  const Eigen::Vector3d gyro_raw(raw.gyro_raw_rads[0], raw.gyro_raw_rads[1],
                                 raw.gyro_raw_rads[2]);
  const Eigen::Vector3d accel_raw(raw.accel_raw_ms2[0], raw.accel_raw_ms2[1],
                                  raw.accel_raw_ms2[2]);
  const Eigen::Vector3d gyro_body =
      R_pitch_from_imu_ * ((gyro_raw - gyro_bias_).cwiseProduct(gyro_scale_));
  Eigen::Vector3d accel_body =
      R_pitch_from_imu_ * ((accel_raw - accel_bias_).cwiseProduct(accel_scale_));

  // 2. Model r_imu lever-arm / centripetal difference compensation.
  if (apply_r_imu_compensation_) {
    const Eigen::Vector3d centripetal = gyro_body.cross(gyro_body.cross(r_imu_delta_m_));
    accel_body -= centripetal;
  }

  state.gyro_body_rads = {
      static_cast<float>(gyro_body.x()),
      static_cast<float>(gyro_body.y()),
      static_cast<float>(gyro_body.z()),
  };
  state.accel_sf_body_ms2 = {
      static_cast<float>(accel_body.x()),
      static_cast<float>(accel_body.y()),
      static_cast<float>(accel_body.z()),
  };

  // 3. Attitude / gravity extraction.
  const bool quat_valid_flag = (raw.flags & kFlagQuatValid) != 0u;
  bool used_quat = false;
  double yaw = 0.0;
  double pitch = 0.0;
  Eigen::Vector3d g_body(0.0, 0.0, -1.0);

  if (quat_valid_flag) {
    const double w = raw.quat_wxyz[0];
    const double x = raw.quat_wxyz[1];
    const double y = raw.quat_wxyz[2];
    const double z = raw.quat_wxyz[3];
    const bool q_finite = std::isfinite(w) && std::isfinite(x) && std::isfinite(y) &&
                          std::isfinite(z);
    const double norm = q_finite ? std::sqrt(w * w + x * x + y * y + z * z) : 0.0;
    if (q_finite && norm > 1e-3) {
      const double inv = 1.0 / norm;
      const Eigen::Matrix3d R_world_from_imu =
          rotation_from_quaternion(w * inv, x * inv, y * inv, z * inv);
      const Eigen::Matrix3d R_world_from_pitch =
          R_world_from_imu * R_pitch_from_imu_.transpose();

      Eigen::Vector3d g =
          R_world_from_pitch.transpose() * Eigen::Vector3d(0.0, 0.0, -1.0);
      const double g_norm = g.norm();
      if (g_norm > 1e-9 && std::isfinite(g_norm)) {
        g /= g_norm;
      } else {
        g = Eigen::Vector3d(0.0, 0.0, -1.0);
      }
      const Eigen::Vector3d f = R_world_from_pitch * Eigen::Vector3d(1.0, 0.0, 0.0);
      yaw = wrap_pi(std::atan2(f.y(), f.x()));
      pitch = std::asin(std::clamp(f.z(), -1.0, 1.0));
      g_body = g;
      used_quat = true;
    }
  }

  if (!used_quat) {
    yaw = wrap_pi(static_cast<double>(raw.yaw_imu_rad));
    pitch = static_cast<double>(raw.pitch_imu_rad);
    g_body = Eigen::Vector3d(-std::sin(pitch), 0.0, -std::cos(pitch));
  }

  state.yaw_imu_rad = static_cast<float>(yaw);
  state.pitch_imu_rad = static_cast<float>(pitch);
  state.chassis_pitch_tilt_rad = raw.chassis_pitch_tilt_rad;
  state.g_body = {
      static_cast<float>(g_body.x()),
      static_cast<float>(g_body.y()),
      static_cast<float>(g_body.z()),
  };

  // 4. Encoder signs and zero offsets.
  const double yaw_enc = wrap_pi(yaw_sign_ *
                                 (static_cast<double>(raw.yaw_enc_raw_rad) - yaw_zero_offset_rad_));
  const double pitch_enc = wrap_pi(
      pitch_sign_ * (static_cast<double>(raw.pitch_enc_raw_rad) - pitch_zero_offset_rad_));
  state.yaw_enc_rad = static_cast<float>(yaw_enc);
  state.pitch_enc_rad = static_cast<float>(pitch_enc);

  // 5. Referee bullet-speed filter.
  const double v_in = static_cast<double>(raw.v_prev_ms);
  if (std::isfinite(v_in) && v_in >= v_prev_min_ms_ && v_in <= v_prev_max_ms_) {
    last_valid_v_prev_ms_ = static_cast<float>(v_in);
  }
  state.v_prev_ms = last_valid_v_prev_ms_;
  state.heat_remaining = raw.heat_remaining;

  // 6. Validity gate: imu_valid flag AND all key outputs finite.
  const bool imu_valid = (raw.flags & kFlagImuValid) != 0u;
  state.valid = imu_valid && finite_state(state);
  return state;
}

}  // namespace real_comms
