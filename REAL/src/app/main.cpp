#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "comms/comms_manager.hpp"
#include "comms/protocol.hpp"
#include "comms/transport.hpp"
#include "control/safety_guard.hpp"
#include "policy/policy_runner.hpp"
#include "telemetry/blackbox_logger.hpp"
#include "vision/vision_pipeline.hpp"

namespace {

volatile std::sig_atomic_t g_running = 1;

void handle_signal(int) {
  g_running = 0;
}

int64_t monotonic_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog
            << " [--config <path>] [--no-camera] [--dry-run] [--steps <N>]"
               " [--session-tag <tag>]\n";
}

// Synthetic MCU stream used only by --dry-run: no serial port or camera is
// touched; a background RX reader receives valid ~1000 Hz MCU_TO_HOST frames.
class DryRunTransport final : public real_comms::ByteTransport {
 public:
  bool open() override {
    open_.store(true);
    return true;
  }

  void close() override {
    open_.store(false);
  }

  bool is_open() const override {
    return open_.load();
  }

  int read_some(uint8_t* buffer, std::size_t max_len, int timeout_ms) override {
    (void)timeout_ms;
    if (!open_.load()) return -1;
    if (buffer == nullptr || max_len == 0) return 0;
    if (offset_ >= frame_.size()) {
      // Pace synthetic frames at roughly 1 kHz.
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      frame_ = real_comms::encode_rx_frame(make_payload());
      offset_ = 0;
    }
    const std::size_t n = std::min(max_len, frame_.size() - offset_);
    std::memcpy(buffer, frame_.data() + offset_, n);
    offset_ += n;
    return static_cast<int>(n);
  }

  bool write_all(const uint8_t* data, std::size_t len) override {
    if (!open_.load()) return false;
    if (data == nullptr && len > 0) return false;
    tx_bytes_.fetch_add(len, std::memory_order_relaxed);
    return true;
  }

 private:
  real_comms::McuToHostPayload make_payload() {
    real_comms::McuToHostPayload p{};
    p.seq = seq_++;
    p.enemy_color = 0;
    p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid |
              real_comms::kFlagQuatValid;
    p.quat_wxyz[0] = 1.0f;
    p.quat_wxyz[1] = 0.0f;
    p.quat_wxyz[2] = 0.0f;
    p.quat_wxyz[3] = 0.0f;
    p.yaw_imu_rad = 0.0f;
    p.pitch_imu_rad = 0.0f;
    p.chassis_pitch_tilt_rad = 0.0f;
    p.gyro_raw_rads[0] = 0.0f;
    p.gyro_raw_rads[1] = 0.0f;
    p.gyro_raw_rads[2] = 0.0f;
    p.accel_raw_ms2[0] = 0.0f;
    p.accel_raw_ms2[1] = 0.0f;
    p.accel_raw_ms2[2] = 9.81f;
    p.yaw_enc_raw_rad = 0.0f;
    p.pitch_enc_raw_rad = 0.0f;
    p.v_prev_ms = 24.5f;
    p.heat_remaining = 100.0f;
    return p;
  }

  std::atomic<bool> open_{false};
  std::vector<uint8_t> frame_;
  std::size_t offset_ = 0;
  uint16_t seq_ = 0;
  std::atomic<uint64_t> tx_bytes_{0};
};

struct Options {
  std::string config_path = "configs/robot_calib.yaml";
  bool no_camera = false;
  bool dry_run = false;
  uint64_t steps = 0;
  std::string session_tag;
  bool show_help = false;
};

bool parse_args(int argc, char** argv, Options& opts) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --config\n";
        return false;
      }
      opts.config_path = argv[++i];
    } else if (arg == "--no-camera") {
      opts.no_camera = true;
    } else if (arg == "--dry-run") {
      opts.dry_run = true;
    } else if (arg == "--steps") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --steps\n";
        return false;
      }
      const std::string value = argv[++i];
      if (value.empty() || value[0] == '-') {
        std::cerr << "Invalid --steps value: " << value << "\n";
        return false;
      }
      try {
        std::size_t consumed = 0;
        const unsigned long long parsed = std::stoull(value, &consumed, 10);
        if (consumed != value.size()) {
          std::cerr << "Invalid --steps value: " << value << "\n";
          return false;
        }
        opts.steps = static_cast<uint64_t>(parsed);
      } catch (const std::exception&) {
        std::cerr << "Invalid --steps value: " << value << "\n";
        return false;
      }
    } else if (arg == "--session-tag") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --session-tag\n";
        return false;
      }
      opts.session_tag = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      opts.show_help = true;
      return true;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options opts;
  if (!parse_args(argc, argv, opts)) {
    print_usage(argv[0]);
    return 2;
  }
  if (opts.show_help) {
    print_usage(argv[0]);
    return 0;
  }

  real_aim::CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(opts.config_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config " << opts.config_path << ": " << e.what() << "\n";
    return 1;
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  g_running = 1;

  std::unique_ptr<real_comms::CommsManager> comms;
  if (opts.dry_run) {
    comms = std::make_unique<real_comms::CommsManager>(
        cfg, std::make_unique<DryRunTransport>());
  } else {
    comms = std::make_unique<real_comms::CommsManager>(cfg);
  }

  real_vision::VisionPipeline vision(cfg.vision);
  real_policy::PolicyRunner policy(cfg);
  std::string policy_error;
  if (!policy.initialize(&policy_error)) {
    std::cerr << "Policy initialization failed: " << policy_error << "\n";
    return 1;
  }
  real_control::SafetyGuard guard(cfg);
  real_telemetry::BlackBoxLogger blackbox(cfg);

  if (!comms->start()) {
    std::cerr << "CommsManager failed to start\n";
    return 1;
  }
  if (!opts.dry_run && !opts.no_camera) {
    if (!vision.start()) {
      std::cerr << "[real_aim_app] WARN: camera start failed; continuing with latest vision packet\n";
    }
  }
  if (!blackbox.start(opts.session_tag)) {
    std::cerr << "BlackBoxLogger failed to start\n";
    vision.stop();
    comms->stop();
    return 1;
  }

  const int64_t period_ns =
      static_cast<int64_t>(std::llround(cfg.timing.policy_period_ms * 1e6));
  if (period_ns <= 0) {
    std::cerr << "Invalid timing.policy_period_ms\n";
    blackbox.stop();
    vision.stop();
    comms->stop();
    return 1;
  }

  uint64_t ticks = 0;
  auto next_tick = std::chrono::steady_clock::now();
  while (g_running != 0 && (opts.steps == 0 || ticks < opts.steps)) {
    const int64_t now_ns = monotonic_now_ns();
    const real_aim::RobotState state = comms->get_latest_state();

    vision.update_g_body(Eigen::Vector3f(state.g_body[0], state.g_body[1], state.g_body[2]));
    vision.set_enemy_color(state.enemy_color);
    const real_aim::VisionPacket vis = vision.get_latest_packet();

    const real_aim::PolicyOutput out = policy.step(vis, state, now_ns);
    const real_aim::GimbalCommand cmd = guard.compute_command(out, state, vis, now_ns);
    if (cmd.fire) {
      policy.notify_fire_executed();
    }

    (void)comms->send_command(cmd);
    real_aim::BlackBoxFrame frame{};
    frame.now_ns = now_ns;
    frame.vision = vis;
    frame.robot_state = state;
    frame.policy_output = out;
    frame.gimbal_command = cmd;
    (void)blackbox.record(frame);

    ++ticks;
    next_tick += std::chrono::nanoseconds(period_ns);
    const auto after = std::chrono::steady_clock::now();
    if (after > next_tick + std::chrono::nanoseconds(period_ns)) {
      next_tick = after;
    }
    std::this_thread::sleep_until(next_tick);
  }

  // Safe release frame, then ordered shutdown.
  real_aim::GimbalCommand release{};
  release.control_active = false;
  release.yaw_cmd_rad = 0.0f;
  release.pitch_cmd_rad = 0.0f;
  release.fire = false;
  (void)comms->send_command(release);

  blackbox.stop();
  vision.stop();
  comms->stop();

  const real_telemetry::TelemetryStats ts = blackbox.get_stats();
  const real_comms::CommsStats cs = comms->get_stats();

  std::cout << "=== real_aim_app summary ===\n";
  std::cout << "mode: " << (opts.dry_run ? "dry-run" : "real") << "\n";
  std::cout << "ticks: " << ticks << "\n";
  std::cout << "policy: ready=1 hidden_reset_count=" << policy.hidden_reset_count() << "\n";
  std::cout << "blackbox: frames_recorded=" << ts.frames_recorded
            << " frames_written=" << ts.frames_written
            << " frames_dropped=" << ts.frames_dropped << " infer_ms_p50=" << std::fixed
            << std::setprecision(3) << ts.infer_ms_p50 << " infer_ms_p99=" << ts.infer_ms_p99
            << " infer_ms_max=" << ts.infer_ms_max << " file=" << blackbox.active_file_path()
            << "\n";
  std::cout << "comms: rx_frames_ok=" << cs.rx_frames_ok
            << " rx_crc_errors=" << cs.rx_crc_errors
            << " rx_eof_errors=" << cs.rx_eof_errors
            << " tx_frames_sent=" << cs.tx_frames_sent << " tx_errors=" << cs.tx_errors
            << " reconnect_count=" << cs.reconnect_count << "\n";
  return 0;
}
