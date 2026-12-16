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
               " [--duration-s 5.0] [--offline-demo]\n";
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
  explicit DemoTransport(const real_aim::CalibConfig& cfg)
      : R_pitch_from_imu_(cfg.extrinsics.imu_to_pitch_link.R_pitch_from_imu),
        accel_scale_(cfg.extrinsics.imu_to_pitch_link.accel_scale[0],
                     cfg.extrinsics.imu_to_pitch_link.accel_scale[1],
                     cfg.extrinsics.imu_to_pitch_link.accel_scale[2]) {}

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
      frame_ = real_comms::encode_rx_frame(make_payload());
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
  real_comms::McuToHostPayload make_payload() {
    real_comms::McuToHostPayload p{};
    p.seq = seq_++;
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
    p.v_prev_ms = 24.5f;
    p.heat_remaining = 100.0f;
    return p;
  }

  Eigen::Matrix3d R_pitch_from_imu_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d accel_scale_ = Eigen::Vector3d::Ones();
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
  double pitch_enc_sum = 0.0;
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
    pitch_enc_sum += static_cast<double>(p.pitch_enc_raw_rad);
    last = p;
    has_last = true;
  }
};

bool acquire_packets(const Options& opts, const real_aim::CalibConfig& cfg,
                     real_comms::ByteTransport& transport, bool check_signs_mode,
                     RawAccumulator& acc) {
  real_comms::StreamParser parser;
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
      while (parser.pop_payload(payload)) {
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

  real_aim::CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(opts.config_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config " << opts.config_path << ": " << e.what() << "\n";
    return 1;
  }
  print_config_header(cfg);

  std::unique_ptr<real_comms::ByteTransport> transport;
  if (opts.offline_demo) {
    transport = std::make_unique<DemoTransport>(cfg);
  } else {
    transport = std::make_unique<real_comms::SerialTransport>(cfg);
  }
  if (!transport->open()) {
    std::cerr << "Failed to open transport"
              << (opts.offline_demo ? " (offline-demo)" : (" on " + cfg.runtime.comms.device))
              << "\n";
    return 1;
  }

  RawAccumulator acc;
  const bool check_signs_mode = (opts.mode == "check-signs");
  if (!acquire_packets(opts, cfg, *transport, check_signs_mode, acc)) {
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
    const double n = static_cast<double>(acc.count);
    const double yaw_zero = std::atan2(acc.yaw_sin_sum, acc.yaw_cos_sum);
    const double pitch_zero = acc.pitch_enc_sum / n;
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

  // check-signs
  if (!acc.has_last) {
    std::cerr << "No valid MCU_TO_HOST snapshot received\n";
    return 1;
  }
  std::cout << "mode: check-signs samples=" << acc.count << "\n";
  std::cout << "state.valid=" << (state.valid ? 1 : 0) << "\n";
  std::cout << "yaw_imu_rad: " << state.yaw_imu_rad << "\n";
  std::cout << "pitch_imu_rad: " << state.pitch_imu_rad << "\n";
  std::cout << "g_body: [" << state.g_body[0] << ", " << state.g_body[1] << ", "
            << state.g_body[2] << "]\n";
  std::cout << "yaw_enc_rad: " << state.yaw_enc_rad << "\n";
  std::cout << "pitch_enc_rad: " << state.pitch_enc_rad << "\n";
  std::cout << "sign conventions: turn left => +yaw_imu_rad; raise muzzle => +pitch_imu_rad "
               "and g_body.x < 0\n";
  if (std::abs(state.pitch_imu_rad) > 0.02f) {
    if (state.pitch_imu_rad > 0.0f && state.g_body[0] < 0.0f) {
      std::cout << "[OK] pitch up gives +pitch_imu_rad and g_body.x < 0\n";
    } else if (state.pitch_imu_rad > 0.0f && state.g_body[0] >= 0.0f) {
      std::cout << "[WARN] +pitch_imu_rad but g_body.x >= 0; check R_pitch_from_imu / IMU sign\n";
    } else {
      std::cout << "[INFO] pitch below horizontal; verify sign manually\n";
    }
  } else {
    std::cout << "[INFO] pitch near 0; tilt muzzle up to verify g_body.x < 0\n";
  }
  return 0;
}
