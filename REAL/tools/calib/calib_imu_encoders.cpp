#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "comms/protocol.hpp"
#include "comms/sensor_calibrator.hpp"
#include "comms/serial_transport.hpp"
#include "comms/transport.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Options {
  std::string config_path = "configs/robot_calib.yaml";
  std::string mode = "static";
  double duration_s = 5.0;
  double step_timeout_s = 20.0;
  int protocol = 0;  // 0 = from config; 1 (v1 legacy) | 2 (CRC16 v2)
  bool offline_demo = false;
  bool help = false;
};

bool parse_args(int argc, char** argv, Options& opts) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](std::string& out) -> bool {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << arg << "\n";
        return false;
      }
      out = argv[++i];
      return true;
    };
    std::string value;
    try {
      if (arg == "--config") {
        if (!need_value(opts.config_path)) return false;
      } else if (arg == "--mode") {
        if (!need_value(opts.mode)) return false;
      } else if (arg == "--duration-s") {
        if (!need_value(value)) return false;
        opts.duration_s = std::stod(value);
      } else if (arg == "--step-timeout-s") {
        if (!need_value(value)) return false;
        opts.step_timeout_s = std::stod(value);
      } else if (arg == "--protocol") {
        if (!need_value(value)) return false;
        if (value != "1" && value != "2") {
          std::cerr << "Invalid --protocol: " << value << " (expected 1|2)\n";
          return false;
        }
        opts.protocol = (value == "2") ? 2 : 1;
      } else if (arg == "--offline-demo") {
        opts.offline_demo = true;
      } else if (arg == "--help" || arg == "-h") {
        opts.help = true;
        return true;
      } else {
        std::cerr << "Unknown argument: " << arg << "\n";
        return false;
      }
    } catch (const std::exception&) {
      std::cerr << "Invalid numeric value for " << arg << "\n";
      return false;
    }
  }
  return true;
}

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog
            << " --config <path> --mode <static|check-signs|zero-offset>"
               " [--duration-s 5.0] [--step-timeout-s 20.0] [--protocol 1|2]"
               " [--offline-demo]\n";
}

int64_t monotonic_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Known synthetic sensor biases / encoder raw values used by --offline-demo.
constexpr std::array<double, 3> kDemoGyroBias = {{0.0123, -0.0045, 0.0067}};
constexpr std::array<double, 3> kDemoAccelBias = {{0.05, -0.08, 0.12}};
constexpr float kDemoYawEncRaw = 0.1234f;
constexpr float kDemoPitchEncRaw = -0.0456f;
constexpr double kDemoGravity = 9.81;

class DemoTransport final : public real_comms::ByteTransport {
 public:
  DemoTransport(const real_aim::CalibConfig& cfg, bool check_signs_mode,
                int protocol_version)
      : R_pitch_from_imu_(cfg.extrinsics.imu_to_pitch_link.R_pitch_from_imu),
        accel_scale_(cfg.extrinsics.imu_to_pitch_link.accel_scale[0],
                     cfg.extrinsics.imu_to_pitch_link.accel_scale[1],
                     cfg.extrinsics.imu_to_pitch_link.accel_scale[2]),
        check_signs_mode_(check_signs_mode),
        protocol_version_(protocol_version),
        yaw_sign_(cfg.extrinsics.encoders.yaw_sign_to_std_ccw),
        pitch_sign_(cfg.extrinsics.encoders.pitch_sign_to_std_elev_up),
        yaw_zero_offset_(cfg.extrinsics.encoders.yaw_zero_offset_rad),
        pitch_zero_offset_(cfg.extrinsics.encoders.pitch_zero_offset_rad) {}

  bool open() override {
    open_ = true;
    return true;
  }
  void close() override {
    open_ = false;
  }
  bool is_open() const override {
    return open_;
  }

  int read_some(uint8_t* buffer, std::size_t max_len, int timeout_ms) override {
    (void)timeout_ms;
    if (!open_) return -1;
    if (buffer == nullptr || max_len == 0) return 0;
    if (offset_ >= frame_.size()) {
      frame_ = encode_frame_for_protocol();
      offset_ = 0;
    }
    const std::size_t n = std::min(max_len, frame_.size() - offset_);
    std::memcpy(buffer, frame_.data() + offset_, n);
    offset_ += n;
    return static_cast<int>(n);
  }

  bool write_all(const uint8_t* data, std::size_t len) override {
    if (!open_) return false;
    if (data == nullptr && len > 0) return false;
    return true;
  }

 private:
  std::vector<uint8_t> encode_frame_for_protocol() {
    const real_comms::McuToHostPayload p = make_payload();
    if (protocol_version_ == 2) {
      real_comms::McuToHostPayloadV2 v2{};
      std::memcpy(&v2, &p, sizeof(p));
      v2.mcu_ts_us = static_cast<uint32_t>(p.seq) * 1000u;
      v2.status_flags = real_comms::kMcuStatusFrictionReady |
                        real_comms::kMcuStatusFeederReady |
                        real_comms::kMcuStatusFfActive;
      v2.last_fire_ack_id = 0;
      v2.shots_fired_count = 0;
      v2.error_code = 0;
      return real_comms::encode_rx_frame_v2(v2);
    }
    return real_comms::encode_rx_frame(p);
  }

  real_comms::McuToHostPayload make_payload() {
    const uint16_t frame_index = seq_++;
    real_comms::McuToHostPayload p{};
    p.seq = frame_index;
    p.enemy_color = 0;
    p.flags = real_comms::kFlagImuValid | real_comms::kFlagAimEnabled;
    p.quat_wxyz[0] = 1.0f;
    p.quat_wxyz[1] = 0.0f;
    p.quat_wxyz[2] = 0.0f;
    p.quat_wxyz[3] = 0.0f;
    p.yaw_imu_rad = 0.0f;
    p.pitch_imu_rad = 0.0f;
    p.chassis_pitch_tilt_rad = 0.0f;
    for (int i = 0; i < 3; ++i) {
      p.gyro_raw_rads[i] = static_cast<float>(kDemoGyroBias[static_cast<std::size_t>(i)]);
    }
    const Eigen::Vector3d expected_body(0.0, 0.0, kDemoGravity);
    Eigen::Vector3d ideal_raw = R_pitch_from_imu_.transpose() * expected_body;
    for (int i = 0; i < 3; ++i) {
      const double s = accel_scale_[i];
      ideal_raw[i] = (std::abs(s) > 1e-12) ? (ideal_raw[i] / s) : 0.0;
      p.accel_raw_ms2[i] =
          static_cast<float>(ideal_raw[i] + kDemoAccelBias[static_cast<std::size_t>(i)]);
    }
    p.yaw_enc_raw_rad = kDemoYawEncRaw;
    p.pitch_enc_raw_rad = kDemoPitchEncRaw;

    if (check_signs_mode_) {
      p.flags = real_comms::kFlagImuValid | real_comms::kFlagAimEnabled |
                real_comms::kFlagQuatValid;
      double yaw_rad = 0.0;
      double pitch_rad = 0.0;
      if (frame_index < 50) {
        yaw_rad = 0.0;
        pitch_rad = 0.0;
      } else if (frame_index < 150) {
        const double frac = static_cast<double>(frame_index - 50) / 99.0;
        yaw_rad = (25.0 * frac) * kPi / 180.0;
        pitch_rad = 0.0;
      } else {
        yaw_rad = 25.0 * kPi / 180.0;
        const double frac =
            std::clamp(static_cast<double>(frame_index - 150) / 99.0, 0.0, 1.0);
        pitch_rad = (18.0 * frac) * kPi / 180.0;
      }
      // Calibrated pitch_link body frame has +yaw CCW and +pitch UP with
      // g_body = [-sin(pitch), 0, -cos(pitch)]. The raw IMU orientation must
      // include R_pitch_from_imu so that
      // R_world_from_pitch = R_world_from_imu * R_pitch_from_imu^T.
      const Eigen::Matrix3d R_world_from_pitch =
          (Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ()) *
           Eigen::AngleAxisd(-pitch_rad, Eigen::Vector3d::UnitY()))
              .toRotationMatrix();
      const Eigen::Matrix3d R_world_from_imu =
          R_world_from_pitch * R_pitch_from_imu_;
      const Eigen::Quaterniond q(R_world_from_imu);
      p.quat_wxyz[0] = static_cast<float>(q.w());
      p.quat_wxyz[1] = static_cast<float>(q.x());
      p.quat_wxyz[2] = static_cast<float>(q.y());
      p.quat_wxyz[3] = static_cast<float>(q.z());
      p.yaw_imu_rad = static_cast<float>(yaw_rad);
      p.pitch_imu_rad = static_cast<float>(pitch_rad);
      // Inverse of SensorCalibrator encoder transform:
      // calibrated = wrap(sign * (raw - zero)) => raw = zero + calibrated * sign.
      p.yaw_enc_raw_rad =
          static_cast<float>(yaw_zero_offset_ + yaw_rad * yaw_sign_);
      p.pitch_enc_raw_rad =
          static_cast<float>(pitch_zero_offset_ + pitch_rad * pitch_sign_);
    }
    p.v_prev_ms = 24.5f;
    p.heat_remaining = 100.0f;
    return p;
  }

  Eigen::Matrix3d R_pitch_from_imu_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d accel_scale_ = Eigen::Vector3d::Ones();
  bool check_signs_mode_ = false;
  int protocol_version_ = 1;
  double yaw_sign_ = -1.0;
  double pitch_sign_ = -1.0;
  double yaw_zero_offset_ = 0.0;
  double pitch_zero_offset_ = 0.0;
  bool open_ = false;
  std::vector<uint8_t> frame_;
  std::size_t offset_ = 0;
  uint16_t seq_ = 0;
};

struct RawAccumulator {
  uint64_t count = 0;
  Eigen::Vector3d gyro_sum = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyro_sumsq = Eigen::Vector3d::Zero();
  Eigen::Vector3d accel_sum = Eigen::Vector3d::Zero();
  double yaw_sin_sum = 0.0;
  double yaw_cos_sum = 0.0;
  double pitch_sin_sum = 0.0;
  double pitch_cos_sum = 0.0;
  bool has_last = false;
  real_comms::McuToHostPayload last{};

  void add(const real_comms::McuToHostPayload& p) {
    for (int i = 0; i < 3; ++i) {
      if (!std::isfinite(p.gyro_raw_rads[i]) || !std::isfinite(p.accel_raw_ms2[i])) {
        return;
      }
    }
    if (!std::isfinite(p.yaw_enc_raw_rad) || !std::isfinite(p.pitch_enc_raw_rad)) {
      return;
    }
    ++count;
    for (int i = 0; i < 3; ++i) {
      const double g = static_cast<double>(p.gyro_raw_rads[i]);
      const double a = static_cast<double>(p.accel_raw_ms2[i]);
      gyro_sum[i] += g;
      gyro_sumsq[i] += g * g;
      accel_sum[i] += a;
    }
    const double yaw_enc_raw = static_cast<double>(p.yaw_enc_raw_rad);
    yaw_sin_sum += std::sin(yaw_enc_raw);
    yaw_cos_sum += std::cos(yaw_enc_raw);
    const double pitch_enc_raw = static_cast<double>(p.pitch_enc_raw_rad);
    pitch_sin_sum += std::sin(pitch_enc_raw);
    pitch_cos_sum += std::cos(pitch_enc_raw);
    last = p;
    has_last = true;
  }
};

bool acquire_packets(const Options& opts, const real_aim::CalibConfig& cfg,
                     real_comms::ByteTransport& transport, bool check_signs_mode,
                     RawAccumulator& acc) {
  real_comms::StreamParser parser;
  parser.set_protocol_version(opts.protocol);
  std::array<uint8_t, 1024> buffer{};
  const int timeout_ms =
      std::max(1, static_cast<int>(std::llround(cfg.runtime.comms.rx_timeout_ms)));

  std::size_t offline_target = 50;
  if (opts.offline_demo) {
    if (!check_signs_mode) {
      offline_target = std::max<std::size_t>(
          200, static_cast<std::size_t>(std::llround(opts.duration_s * 1000.0)));
    }
  }
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    if (opts.offline_demo) {
      if (acc.count >= offline_target) break;
    } else {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      if (check_signs_mode) {
        if (acc.count >= 1) break;
        if (elapsed >= std::max(1.0, opts.duration_s)) break;
      } else {
        if (elapsed >= opts.duration_s && acc.count >= 200) break;
        if (elapsed >= opts.duration_s + 2.0) break;
      }
    }
    const int n = transport.read_some(buffer.data(), buffer.size(), timeout_ms);
    if (n > 0) {
      parser.feed(buffer.data(), static_cast<std::size_t>(n));
      real_comms::McuToHostPayload payload{};
      while (real_comms::pop_payload_compat(parser, payload)) {
        acc.add(payload);
      }
    } else if (n < 0) {
      std::cerr << "Read error from transport\n";
      return false;
    }
  }
  return true;
}

void print_config_header(const real_aim::CalibConfig& cfg) {
  std::cout << "config: " << cfg.config_file << "\n";
}

double wrap_pi_double(double angle) {
  const double two_pi = 2.0 * kPi;
  double wrapped = std::fmod(angle + kPi, two_pi);
  if (wrapped < 0.0) wrapped += two_pi;
  return wrapped - kPi;
}

bool finite_state(const real_aim::RobotState& s) {
  if (!std::isfinite(s.yaw_imu_rad) || !std::isfinite(s.pitch_imu_rad) ||
      !std::isfinite(s.yaw_enc_rad) || !std::isfinite(s.pitch_enc_rad)) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(s.g_body[static_cast<std::size_t>(i)])) return false;
  }
  return true;
}

int run_check_signs_wizard(const Options& opts, const real_aim::CalibConfig& cfg,
                           real_comms::ByteTransport& transport) {
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "[Step 1/3] Keep gimbal level & stationary facing forward; capturing "
               "baseline...\n";

  enum class Phase { Baseline, Yaw, Pitch, Done };
  Phase phase = Phase::Baseline;
  const auto phase_begin = [&]() { return std::chrono::steady_clock::now(); };
  auto phase_start = phase_begin();
  auto last_progress = phase_start;
  uint64_t phase_packets = 0;

  real_comms::StreamParser parser;
  parser.set_protocol_version(opts.protocol);
  std::array<uint8_t, 1024> buffer{};
  const int timeout_ms =
      std::max(1, static_cast<int>(std::llround(cfg.runtime.comms.rx_timeout_ms)));
  real_comms::SensorCalibrator calibrator(cfg);

  bool has_prev = false;
  double prev_yaw_imu = 0.0;
  double prev_yaw_enc = 0.0;
  double prev_pitch_enc = 0.0;
  double yaw_imu_unwrapped = 0.0;
  double yaw_enc_unwrapped = 0.0;
  double pitch_enc_unwrapped = 0.0;

  uint64_t base_count = 0;
  double base_yaw_imu_sum = 0.0;
  double base_pitch_imu_sum = 0.0;
  double base_yaw_enc_sum = 0.0;
  double base_pitch_enc_sum = 0.0;
  Eigen::Vector3d base_g_body_sum = Eigen::Vector3d::Zero();

  double yaw_imu_0 = 0.0;
  double pitch_imu_0 = 0.0;
  double yaw_enc_0 = 0.0;
  double pitch_enc_0 = 0.0;
  Eigen::Vector3d g_body_0(0.0, 0.0, -1.0);

  int yaw_consecutive = 0;
  int pitch_consecutive = 0;
  double locked_yaw_imu_deg = 0.0;
  double locked_yaw_enc_deg = 0.0;
  double locked_pitch_imu_deg = 0.0;
  double locked_pitch_enc_deg = 0.0;
  double locked_d_g_body_x = 0.0;
  bool yaw_imu_ok = false;
  bool yaw_enc_ok = false;
  bool pitch_imu_ok = false;
  bool pitch_enc_ok = false;
  bool g_body_ok = false;
  bool yaw_enc_should_flip = false;
  bool pitch_enc_should_flip = false;

  auto elapsed_since_phase_s = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - phase_start)
        .count();
  };
  auto print_timeout = [&]() {
    if (phase == Phase::Baseline) {
      std::cout << "[TIMEOUT] Step 1/3 baseline capture timed out\n";
    } else if (phase == Phase::Yaw) {
      std::cout << "[TIMEOUT] Step 2/3 Yaw excitation < 20 deg\n";
    } else if (phase == Phase::Pitch) {
      std::cout << "[TIMEOUT] Step 3/3 Pitch excitation < 12 deg\n";
    }
  };
  auto print_progress_due = [&](const std::chrono::steady_clock::time_point& now,
                                std::chrono::steady_clock::time_point& last) {
    if (opts.offline_demo) {
      if (phase_packets == 1 || (phase_packets % 25) == 0) {
        last = now;
        return true;
      }
      return false;
    }
    if (std::chrono::duration<double>(now - last).count() >= 0.1) {
      last = now;
      return true;
    }
    return false;
  };

  while (phase != Phase::Done) {
    if (elapsed_since_phase_s() > opts.step_timeout_s) {
      print_timeout();
      return 1;
    }
    const int n = transport.read_some(buffer.data(), buffer.size(), timeout_ms);
    if (n < 0) {
      std::cerr << "Read error from transport\n";
      return 1;
    }
    if (n == 0) continue;
    parser.feed(buffer.data(), static_cast<std::size_t>(n));
    real_comms::McuToHostPayload payload{};
    while (phase != Phase::Done &&
           real_comms::pop_payload_compat(parser, payload)) {
      const real_aim::RobotState state = calibrator.calibrate(payload, monotonic_now_ns());
      if (!state.valid || !finite_state(state)) continue;

      if (!has_prev) {
        yaw_imu_unwrapped = static_cast<double>(state.yaw_imu_rad);
        yaw_enc_unwrapped = static_cast<double>(state.yaw_enc_rad);
        pitch_enc_unwrapped = static_cast<double>(state.pitch_enc_rad);
        prev_yaw_imu = yaw_imu_unwrapped;
        prev_yaw_enc = yaw_enc_unwrapped;
        prev_pitch_enc = pitch_enc_unwrapped;
        has_prev = true;
      } else {
        yaw_imu_unwrapped += wrap_pi_double(static_cast<double>(state.yaw_imu_rad) -
                                            prev_yaw_imu);
        yaw_enc_unwrapped += wrap_pi_double(static_cast<double>(state.yaw_enc_rad) -
                                            prev_yaw_enc);
        pitch_enc_unwrapped += wrap_pi_double(static_cast<double>(state.pitch_enc_rad) -
                                              prev_pitch_enc);
        prev_yaw_imu = static_cast<double>(state.yaw_imu_rad);
        prev_yaw_enc = static_cast<double>(state.yaw_enc_rad);
        prev_pitch_enc = static_cast<double>(state.pitch_enc_rad);
      }

      const auto now = std::chrono::steady_clock::now();
      if (std::chrono::duration<double>(now - phase_start).count() > opts.step_timeout_s) {
        print_timeout();
        return 1;
      }
      ++phase_packets;

      if (phase == Phase::Baseline) {
        base_yaw_imu_sum += yaw_imu_unwrapped;
        base_pitch_imu_sum += static_cast<double>(state.pitch_imu_rad);
        base_yaw_enc_sum += yaw_enc_unwrapped;
        base_pitch_enc_sum += pitch_enc_unwrapped;
        base_g_body_sum += Eigen::Vector3d(state.g_body[0], state.g_body[1],
                                           state.g_body[2]);
        ++base_count;
        const double elapsed = std::chrono::duration<double>(now - phase_start).count();
        const bool done = opts.offline_demo ? (base_count >= 30)
                                            : (base_count >= 20 && elapsed >= 0.5);
        if (done) {
          const double inv = 1.0 / static_cast<double>(base_count);
          yaw_imu_0 = base_yaw_imu_sum * inv;
          pitch_imu_0 = base_pitch_imu_sum * inv;
          yaw_enc_0 = base_yaw_enc_sum * inv;
          pitch_enc_0 = base_pitch_enc_sum * inv;
          g_body_0 = base_g_body_sum * inv;
          std::cout << "[Step 1/3 DONE] baseline: yaw_imu=" << yaw_imu_0 * 180.0 / kPi
                    << " deg pitch_imu=" << pitch_imu_0 * 180.0 / kPi
                    << " deg yaw_enc=" << yaw_enc_0 * 180.0 / kPi
                    << " deg pitch_enc=" << pitch_enc_0 * 180.0 / kPi
                    << " deg g_body=[" << g_body_0.x() << ", " << g_body_0.y() << ", "
                    << g_body_0.z() << "]\n";
          phase = Phase::Yaw;
          phase_start = now;
          last_progress = now;
          phase_packets = 0;
          yaw_consecutive = 0;
          std::cout << "[Step 2/3] Please rotate gimbal LEFT (CCW from above) by at "
                       "least 20 deg...\n";
        }
      } else if (phase == Phase::Yaw) {
        const double d_yaw_imu_deg = (yaw_imu_unwrapped - yaw_imu_0) * 180.0 / kPi;
        const double d_yaw_enc_deg = (yaw_enc_unwrapped - yaw_enc_0) * 180.0 / kPi;
        if (print_progress_due(now, last_progress)) {
          std::cout << "[Step 2/3] d_yaw_imu=" << d_yaw_imu_deg
                    << " deg | d_yaw_enc=" << d_yaw_enc_deg
                    << " deg (target >= 20 deg)\n";
        }
        const bool cond =
            std::abs(d_yaw_imu_deg) >= 20.0 || std::abs(d_yaw_enc_deg) >= 20.0;
        yaw_consecutive = cond ? (yaw_consecutive + 1) : 0;
        if (yaw_consecutive >= 5) {
          locked_yaw_imu_deg = d_yaw_imu_deg;
          locked_yaw_enc_deg = d_yaw_enc_deg;
          yaw_imu_ok = (d_yaw_imu_deg >= 20.0);
          yaw_enc_ok = (d_yaw_enc_deg >= 15.0);
          if (d_yaw_enc_deg <= -15.0) yaw_enc_should_flip = true;
          std::cout << "[Step 2/3 DONE] d_yaw_imu=" << locked_yaw_imu_deg
                    << " deg yaw_imu_ok=" << (yaw_imu_ok ? 1 : 0)
                    << " | d_yaw_enc=" << locked_yaw_enc_deg
                    << " deg yaw_enc_ok=" << (yaw_enc_ok ? 1 : 0);
          if (yaw_enc_should_flip) std::cout << " [sign_reverse_detected]";
          std::cout << "\n";
          phase = Phase::Pitch;
          phase_start = now;
          last_progress = now;
          phase_packets = 0;
          pitch_consecutive = 0;
          std::cout << "[Step 3/3] Please tilt muzzle UP by at least 12 deg...\n";
        }
      } else if (phase == Phase::Pitch) {
        const double d_pitch_imu_deg =
            (static_cast<double>(state.pitch_imu_rad) - pitch_imu_0) * 180.0 / kPi;
        const double d_pitch_enc_deg =
            (pitch_enc_unwrapped - pitch_enc_0) * 180.0 / kPi;
        const double d_g_body_x = static_cast<double>(state.g_body[0]) - g_body_0.x();
        if (print_progress_due(now, last_progress)) {
          std::cout << "[Step 3/3] d_pitch_imu=" << d_pitch_imu_deg
                    << " deg | d_pitch_enc=" << d_pitch_enc_deg
                    << " deg | d_g_body_x=" << d_g_body_x
                    << " (target >= 12 deg)\n";
        }
        const bool cond =
            std::abs(d_pitch_imu_deg) >= 12.0 || std::abs(d_pitch_enc_deg) >= 12.0;
        pitch_consecutive = cond ? (pitch_consecutive + 1) : 0;
        if (pitch_consecutive >= 5) {
          locked_pitch_imu_deg = d_pitch_imu_deg;
          locked_pitch_enc_deg = d_pitch_enc_deg;
          locked_d_g_body_x = d_g_body_x;
          pitch_imu_ok = (d_pitch_imu_deg >= 12.0);
          pitch_enc_ok = (d_pitch_enc_deg >= 10.0);
          if (d_pitch_enc_deg <= -10.0) pitch_enc_should_flip = true;
          g_body_ok = (d_g_body_x <= -0.15);
          std::cout << "[Step 3/3 DONE] d_pitch_imu=" << locked_pitch_imu_deg
                    << " deg pitch_imu_ok=" << (pitch_imu_ok ? 1 : 0)
                    << " | d_pitch_enc=" << locked_pitch_enc_deg
                    << " deg pitch_enc_ok=" << (pitch_enc_ok ? 1 : 0)
                    << " | d_g_body_x=" << locked_d_g_body_x
                    << " g_body_ok=" << (g_body_ok ? 1 : 0);
          if (pitch_enc_should_flip) std::cout << " [sign_reverse_detected]";
          std::cout << "\n";
          phase = Phase::Done;
        }
      }
    }
  }

  std::cout << "=== check-signs summary ===\n";
  std::cout << (yaw_imu_ok ? "[OK]" : "[FAIL]") << " yaw_imu d_yaw=" << locked_yaw_imu_deg
            << " deg (need >= +20 deg)\n";
  std::cout << (yaw_enc_ok ? "[OK]" : "[FAIL]") << " yaw_enc d_yaw=" << locked_yaw_enc_deg
            << " deg (need >= +15 deg)\n";
  std::cout << (pitch_imu_ok ? "[OK]" : "[FAIL]")
            << " pitch_imu d_pitch=" << locked_pitch_imu_deg << " deg (need >= +12 deg)\n";
  std::cout << (pitch_enc_ok ? "[OK]" : "[FAIL]")
            << " pitch_enc d_pitch=" << locked_pitch_enc_deg << " deg (need >= +10 deg)\n";
  std::cout << (g_body_ok ? "[OK]" : "[FAIL]") << " g_body.x d_gx=" << locked_d_g_body_x
            << " (need <= -0.15)\n";

  auto print_sign = [](const char* name, double value) {
    std::cout << "    " << name << ": ";
    if (std::abs(value - 1.0) < 1e-9) {
      std::cout << "1";
    } else if (std::abs(value + 1.0) < 1e-9) {
      std::cout << "-1";
    } else {
      std::cout << value;
    }
    std::cout << "\n";
  };
  if (yaw_enc_should_flip || pitch_enc_should_flip) {
    std::cout << "--- robot_calib.yaml extrinsics.encoders suggestion ---\n";
    std::cout << "extrinsics:\n";
    std::cout << "  encoders:\n";
    const double yaw_suggest =
        yaw_enc_should_flip ? -cfg.extrinsics.encoders.yaw_sign_to_std_ccw
                            : cfg.extrinsics.encoders.yaw_sign_to_std_ccw;
    const double pitch_suggest =
        pitch_enc_should_flip ? -cfg.extrinsics.encoders.pitch_sign_to_std_elev_up
                              : cfg.extrinsics.encoders.pitch_sign_to_std_elev_up;
    print_sign("yaw_sign_to_std_ccw", yaw_suggest);
    print_sign("pitch_sign_to_std_elev_up", pitch_suggest);
  }
  const bool all_ok =
      yaw_imu_ok && yaw_enc_ok && pitch_imu_ok && pitch_enc_ok && g_body_ok;
  return all_ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  Options opts;
  if (!parse_args(argc, argv, opts)) {
    print_usage(argv[0]);
    return 2;
  }
  if (opts.help) {
    print_usage(argv[0]);
    return 0;
  }
  if (opts.mode != "static" && opts.mode != "check-signs" && opts.mode != "zero-offset") {
    std::cerr << "Invalid --mode: " << opts.mode
              << " (expected static|check-signs|zero-offset)\n";
    return 2;
  }
  if (!(opts.duration_s > 0.0)) {
    std::cerr << "--duration-s must be > 0\n";
    return 2;
  }
  if (!(opts.step_timeout_s > 0.0)) {
    std::cerr << "--step-timeout-s must be > 0\n";
    return 2;
  }

  real_aim::CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(opts.config_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config " << opts.config_path << ": " << e.what() << "\n";
    return 1;
  }
  if (opts.protocol == 0) {
    opts.protocol = (cfg.runtime.comms.protocol_version == 2) ? 2 : 1;
  }
  print_config_header(cfg);
  std::cout << "protocol: v" << opts.protocol << "\n";

  const bool check_signs_mode = (opts.mode == "check-signs");
  std::unique_ptr<real_comms::ByteTransport> transport;
  if (opts.offline_demo) {
    transport = std::make_unique<DemoTransport>(cfg, check_signs_mode, opts.protocol);
  } else {
    transport = std::make_unique<real_comms::SerialTransport>(cfg);
  }
  if (!transport->open()) {
    std::cerr << "Failed to open transport"
              << (opts.offline_demo ? " (offline-demo)" : (" on " + cfg.runtime.comms.device))
              << "\n";
    return 1;
  }
  if (check_signs_mode) {
    const int rc = run_check_signs_wizard(opts, cfg, *transport);
    transport->close();
    return rc;
  }

  RawAccumulator acc;
  if (!acquire_packets(opts, cfg, *transport, false, acc)) {
    transport->close();
    return 1;
  }
  transport->close();

  std::cout << std::fixed << std::setprecision(6);
  const real_aim::RobotState state =
      acc.has_last
          ? real_comms::SensorCalibrator(cfg).calibrate(acc.last, monotonic_now_ns())
          : real_aim::RobotState{};

  if (opts.mode == "static") {
    if (acc.count < 200) {
      std::cerr << "Insufficient valid MCU_TO_HOST packets: " << acc.count
                << " (need >= 200)\n";
      return 1;
    }
    const double n = static_cast<double>(acc.count);
    const Eigen::Vector3d gyro_mean = acc.gyro_sum / n;
    Eigen::Vector3d gyro_std = Eigen::Vector3d::Zero();
    for (int i = 0; i < 3; ++i) {
      const double var = acc.gyro_sumsq[i] / n - gyro_mean[i] * gyro_mean[i];
      gyro_std[i] = std::sqrt(std::max(0.0, var));
    }
    const Eigen::Vector3d accel_mean_raw = acc.accel_sum / n;
    const Eigen::Matrix3d R = cfg.extrinsics.imu_to_pitch_link.R_pitch_from_imu;
    const double gravity = kDemoGravity;
    const Eigen::Vector3d expected_body(0.0, 0.0, gravity);
    const Eigen::Vector3d accel_body_mean = R * accel_mean_raw;
    // Invert SensorCalibrator's a_body = R * ((a_raw - bias) .* accel_scale):
    // ideal_raw = (R^T * expected_body) / accel_scale; bias = mean_raw - ideal_raw.
    Eigen::Vector3d ideal_raw = R.transpose() * expected_body;
    const auto& accel_scale = cfg.extrinsics.imu_to_pitch_link.accel_scale;
    for (int i = 0; i < 3; ++i) {
      const double s = accel_scale[static_cast<std::size_t>(i)];
      ideal_raw[i] = (std::abs(s) > 1e-12) ? (ideal_raw[i] / s) : 0.0;
    }
    const Eigen::Vector3d accel_bias_suggestion = accel_mean_raw - ideal_raw;

    const Eigen::Vector3d g_body(state.g_body[0], state.g_body[1], state.g_body[2]);
    double angle_deg = 0.0;
    if (g_body.norm() > 1e-9) {
      const double dot = std::clamp(
          g_body.normalized().dot(Eigen::Vector3d(0.0, 0.0, -1.0)), -1.0, 1.0);
      angle_deg = std::acos(dot) * 180.0 / kPi;
    }

    std::cout << "mode: static samples=" << acc.count << "\n";
    std::cout << "gyro_raw_mean: [" << gyro_mean.x() << ", " << gyro_mean.y() << ", "
              << gyro_mean.z() << "]\n";
    std::cout << "gyro_std: [" << gyro_std.x() << ", " << gyro_std.y() << ", "
              << gyro_std.z() << "]\n";
    std::cout << "accel_body_mean: [" << accel_body_mean.x() << ", "
              << accel_body_mean.y() << ", " << accel_body_mean.z()
              << "] expected=[0, 0, 9.81]\n";
    std::cout << "g_body: [" << state.g_body[0] << ", " << state.g_body[1] << ", "
              << state.g_body[2] << "] angle_to_[0,0,-1]=" << angle_deg << " deg\n";
    if (angle_deg > 2.0) {
      std::cout << "[WARN] g_body angle > 2 deg; check IMU horizontal mounting or "
                   "R_pitch_from_imu\n";
    }
    std::cout << "--- robot_calib.yaml extrinsics snippet ---\n";
    std::cout << "extrinsics:\n";
    std::cout << "  imu_to_pitch_link:\n";
    std::cout << "    gyro_bias_rads: [" << gyro_mean.x() << ", " << gyro_mean.y() << ", "
              << gyro_mean.z() << "]\n";
    std::cout << "    accel_bias_ms2: [" << accel_bias_suggestion.x() << ", "
              << accel_bias_suggestion.y() << ", " << accel_bias_suggestion.z() << "]\n";
    return 0;
  }

  if (opts.mode == "zero-offset") {
    if (acc.count == 0) {
      std::cerr << "No valid MCU_TO_HOST packets received\n";
      return 1;
    }
    const double yaw_zero = std::atan2(acc.yaw_sin_sum, acc.yaw_cos_sum);
    const double pitch_zero = std::atan2(acc.pitch_sin_sum, acc.pitch_cos_sum);
    std::cout << "mode: zero-offset samples=" << acc.count << "\n";
    std::cout << "raw_yaw_enc_mean_rad: " << yaw_zero << "\n";
    std::cout << "raw_pitch_enc_mean_rad: " << pitch_zero << "\n";
    std::cout << "--- robot_calib.yaml encoders snippet ---\n";
    std::cout << "extrinsics:\n";
    std::cout << "  encoders:\n";
    std::cout << "    yaw_zero_offset_rad: " << yaw_zero << "\n";
    std::cout << "    pitch_zero_offset_rad: " << pitch_zero << "\n";
    return 0;
  }

  return 1;
}
