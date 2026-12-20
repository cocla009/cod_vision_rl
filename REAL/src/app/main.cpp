#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "comms/comms_manager.hpp"
#include "comms/protocol.hpp"
#include "comms/transport.hpp"
#include "control/safety_guard.hpp"
#include "policy/policy_runner.hpp"
#include "telemetry/blackbox_logger.hpp"
#include "telemetry/rerun_bridge.hpp"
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
               " [--session-tag <tag>] [--rerun-addr <host:port>]"
               " [--rerun-img-hz <0..60>] [--rerun-raw-img]\n"
            << "       [--video <path>] [--video-fps <hz>] [--video-loop]"
               " [--virtual-mcu] [--enemy-color <red|blue>]"
               " [--virtual-pitch-deg <deg>]\n";
}

std::string lower_ascii(std::string value) {
  for (char& c : value) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return value;
}

bool parse_host_port(const std::string& text, std::string& host, uint16_t& port) {
  const std::size_t colon = text.rfind(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 >= text.size()) {
    return false;
  }
  host = text.substr(0, colon);
  const std::string port_text = text.substr(colon + 1);
  for (unsigned char c : port_text) {
    if (c < '0' || c > '9') return false;
  }
  try {
    const unsigned long value = std::stoul(port_text);
    if (value == 0 || value > 65535UL) return false;
    port = static_cast<uint16_t>(value);
  } catch (const std::exception&) {
    return false;
  }
  return !host.empty();
}

std::string armor_name_string(real_aim::ArmorName name) {
  switch (name) {
    case real_aim::ArmorName::ONE: return "1";
    case real_aim::ArmorName::TWO: return "2";
    case real_aim::ArmorName::THREE: return "3";
    case real_aim::ArmorName::FOUR: return "4";
    case real_aim::ArmorName::FIVE: return "5";
    case real_aim::ArmorName::SENTRY: return "SENTRY";
    case real_aim::ArmorName::OUTPOST: return "OUTPOST";
    case real_aim::ArmorName::BASE: return "BASE";
    case real_aim::ArmorName::NOT_ARMOR:
    default: return "NONE";
  }
}

std::string color_string(real_aim::Color color) {
  switch (color) {
    case real_aim::Color::RED: return "RED";
    case real_aim::Color::BLUE: return "BLUE";
    case real_aim::Color::EXTINGUISH: return "EXTINGUISH";
    case real_aim::Color::PURPLE: return "PURPLE";
  }
  return "UNKNOWN";
}

enum class RunMode { IDLE, AUTO_AIM };

const char* guard_status_name(real_control::GuardStatus status) {
  switch (status) {
    case real_control::GuardStatus::OK: return "OK";
    case real_control::GuardStatus::AIM_DISABLED: return "AIM_DISABLED";
    case real_control::GuardStatus::REJECTED_NAN: return "REJECTED_NAN";
    case real_control::GuardStatus::IMU_STALE: return "IMU_STALE";
    case real_control::GuardStatus::WATCHDOG_TIMEOUT: return "WATCHDOG_TIMEOUT";
    case real_control::GuardStatus::VISION_LOSS_HOLD: return "VISION_LOSS_HOLD";
    case real_control::GuardStatus::VISION_LOSS_RELEASE: return "VISION_LOSS_RELEASE";
  }
  return "UNKNOWN";
}

real_aim::GimbalCommand make_release_command() {
  real_aim::GimbalCommand cmd{};
  cmd.control_active = false;
  cmd.yaw_cmd_rad = 0.0f;
  cmd.pitch_cmd_rad = 0.0f;
  cmd.fire = false;
  return cmd;
}

cv::Mat draw_detected_overlay(const cv::Mat& raw_small,
                              const real_vision::VisionDebugSnapshot& snap,
                              const real_aim::VisionConfig& vision_cfg) {
  cv::Mat out = raw_small.clone();
  if (out.empty()) return out;
  const double sx = snap.raw_bgr.empty()
                        ? 1.0
                        : static_cast<double>(out.cols) /
                              static_cast<double>(snap.raw_bgr.cols);
  const double sy = snap.raw_bgr.empty()
                        ? 1.0
                        : static_cast<double>(out.rows) /
                              static_cast<double>(snap.raw_bgr.rows);
  const auto& intr = vision_cfg.camera.intrinsics;
  for (std::size_t i = 0; i < snap.debug.armors.size(); ++i) {
    const real_vision::Armor& a = snap.debug.armors[i];
    const int slot = (i < snap.debug.slot_indices.size()) ? snap.debug.slot_indices[i] : -1;
    cv::Scalar col(160, 160, 160);
    if (slot == 0) {
      col = cv::Scalar(60, 255, 60);
    } else if (slot == 1) {
      col = cv::Scalar(60, 220, 255);
    } else if (slot == 2) {
      col = cv::Scalar(255, 120, 60);
    }
    std::vector<cv::Point> lb_poly;
    lb_poly.reserve(4);
    for (std::size_t k = 0; k < 4; ++k) {
      const cv::Point2f& p = a.lightbar_pts_px[k];
      if (!std::isfinite(p.x) || !std::isfinite(p.y)) continue;
      const cv::Point sp(static_cast<int>(std::lround(p.x * sx)),
                         static_cast<int>(std::lround(p.y * sy)));
      lb_poly.push_back(sp);
      cv::circle(out, sp, 3, col, -1, cv::LINE_AA);
    }
    if (lb_poly.size() == 4) {
      cv::polylines(out, lb_poly, true, col, 1, cv::LINE_AA);
    }
    if (a.pnp_valid) {
      std::vector<cv::Point> full_poly;
      full_poly.reserve(4);
      for (int k = 0; k < 4; ++k) {
        const float nx = a.corners_norm[static_cast<std::size_t>(2 * k)];
        const float ny = a.corners_norm[static_cast<std::size_t>(2 * k + 1)];
        const double px = static_cast<double>(intr.fx) * nx + intr.cx;
        const double py = static_cast<double>(intr.fy) * ny + intr.cy;
        full_poly.emplace_back(static_cast<int>(std::lround(px * sx)),
                               static_cast<int>(std::lround(py * sy)));
      }
      if (full_poly.size() == 4) {
        cv::polylines(out, full_poly, true, col, 2, cv::LINE_AA);
      }
    }
    if (!a.lightbar_pts_px.empty() && std::isfinite(a.lightbar_pts_px[0].x) &&
        std::isfinite(a.lightbar_pts_px[0].y)) {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2)
          << (slot >= 0 ? ("SLOT " + std::to_string(slot)) : std::string("cand"))
          << " ID=" << armor_name_string(a.name) << " " << color_string(a.color)
          << " conf=" << a.confidence;
      if (a.pnp_valid) {
        oss << " p=(" << a.p_body_m.x() << "," << a.p_body_m.y() << ","
            << a.p_body_m.z() << ")";
      }
      const int tx = static_cast<int>(std::lround(a.lightbar_pts_px[0].x * sx)) + 5;
      const int ty = std::max(14, static_cast<int>(
          std::lround(a.lightbar_pts_px[0].y * sy)) - 6);
      cv::putText(out, oss.str(), cv::Point(tx, ty), cv::FONT_HERSHEY_SIMPLEX, 0.42,
                  col, 1, cv::LINE_AA);
    }
  }
  const auto& pkt = snap.debug.packet;
  std::ostringstream hdr;
  hdr << "frame=" << pkt.frame_seq << " target=" << (pkt.has_valid_target ? 1 : 0)
      << " locked=" << armor_name_string(pkt.locked_id)
      << " backend=" << (snap.debug.used_traditional_backend ? "traditional" : "yolo");
  cv::putText(out, hdr.str(), cv::Point(10, 22), cv::FONT_HERSHEY_SIMPLEX, 0.55,
              cv::Scalar(240, 240, 240), 1, cv::LINE_AA);
  return out;
}

struct VirtualMcuConfig {
  uint8_t enemy_color = 0;  // 0 = RED, 1 = BLUE
  float pitch_rad = 0.0f;   // +pitch up = rotation about +Y by -pitch_rad
  int protocol_version = 1;
};

// Synthetic MCU stream used by --dry-run and --virtual-mcu: no serial port is
// touched; a background RX reader receives valid ~1000 Hz MCU_TO_HOST frames.
class DryRunTransport final : public real_comms::ByteTransport {
 public:
  explicit DryRunTransport(VirtualMcuConfig cfg = VirtualMcuConfig())
      : cfg_(cfg) {}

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
      if (cfg_.protocol_version == 2) {
        frame_ = real_comms::encode_rx_frame_v2(make_payload_v2());
      } else {
        frame_ = real_comms::encode_rx_frame(make_payload());
      }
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
    p.enemy_color = cfg_.enemy_color;
    p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid |
              real_comms::kFlagQuatValid;
    p.quat_wxyz[0] = std::cos(-0.5f * cfg_.pitch_rad);
    p.quat_wxyz[1] = 0.0f;
    p.quat_wxyz[2] = std::sin(-0.5f * cfg_.pitch_rad);
    p.quat_wxyz[3] = 0.0f;
    p.yaw_imu_rad = 0.0f;
    p.pitch_imu_rad = cfg_.pitch_rad;
    p.chassis_pitch_tilt_rad = 0.0f;
    p.gyro_raw_rads[0] = 0.0f;
    p.gyro_raw_rads[1] = 0.0f;
    p.gyro_raw_rads[2] = 0.0f;
    p.accel_raw_ms2[0] = 9.81f * std::sin(cfg_.pitch_rad);
    p.accel_raw_ms2[1] = 0.0f;
    p.accel_raw_ms2[2] = 9.81f * std::cos(cfg_.pitch_rad);
    p.yaw_enc_raw_rad = 0.0f;
    p.pitch_enc_raw_rad = 0.0f;
    p.v_prev_ms = 24.5f;
    p.heat_remaining = 100.0f;
    return p;
  }

  real_comms::McuToHostPayloadV2 make_payload_v2() {
    const real_comms::McuToHostPayload v1 = make_payload();
    real_comms::McuToHostPayloadV2 p{};
    p.seq = v1.seq;
    p.enemy_color = v1.enemy_color;
    p.flags = v1.flags;
    for (int i = 0; i < 4; ++i) p.quat_wxyz[i] = v1.quat_wxyz[i];
    p.yaw_imu_rad = v1.yaw_imu_rad;
    p.pitch_imu_rad = v1.pitch_imu_rad;
    p.chassis_pitch_tilt_rad = v1.chassis_pitch_tilt_rad;
    for (int i = 0; i < 3; ++i) {
      p.gyro_raw_rads[i] = v1.gyro_raw_rads[i];
      p.accel_raw_ms2[i] = v1.accel_raw_ms2[i];
    }
    p.yaw_enc_raw_rad = v1.yaw_enc_raw_rad;
    p.pitch_enc_raw_rad = v1.pitch_enc_raw_rad;
    p.v_prev_ms = v1.v_prev_ms;
    p.heat_remaining = v1.heat_remaining;
    p.mcu_ts_us = static_cast<uint32_t>(
        static_cast<uint64_t>(monotonic_now_ns()) / 1000ull);
    p.status_flags = real_comms::kMcuStatusFrictionReady |
                     real_comms::kMcuStatusFeederReady;
    p.last_fire_ack_id = 0;
    p.shots_fired_count = 0;
    p.error_code = 0;
    return p;
  }

  VirtualMcuConfig cfg_;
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
  std::string rerun_addr;
  double rerun_img_hz = 15.0;
  bool rerun_raw_img = false;
  std::string video_path;
  double video_fps = 0.0;
  bool video_loop = false;
  bool virtual_mcu = false;
  uint8_t enemy_color = 0;  // 0 = RED, 1 = BLUE
  double virtual_pitch_deg = 0.0;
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
    } else if (arg == "--rerun-addr") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --rerun-addr\n";
        return false;
      }
      opts.rerun_addr = argv[++i];
    } else if (arg == "--rerun-img-hz") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --rerun-img-hz\n";
        return false;
      }
      const std::string value = argv[++i];
      try {
        std::size_t consumed = 0;
        const double hz = std::stod(value, &consumed);
        if (consumed != value.size() || !std::isfinite(hz) || hz < 0.0 ||
            hz > 60.0) {
          std::cerr << "Invalid --rerun-img-hz value (expected 0..60): " << value
                    << "\n";
          return false;
        }
        opts.rerun_img_hz = hz;
      } catch (const std::exception&) {
        std::cerr << "Invalid --rerun-img-hz value: " << value << "\n";
        return false;
      }
    } else if (arg == "--rerun-raw-img") {
      opts.rerun_raw_img = true;
    } else if (arg == "--video") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --video\n";
        return false;
      }
      opts.video_path = argv[++i];
      if (opts.video_path.empty()) {
        std::cerr << "Invalid --video value: empty path\n";
        return false;
      }
    } else if (arg == "--video-fps") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --video-fps\n";
        return false;
      }
      const std::string value = argv[++i];
      try {
        std::size_t consumed = 0;
        const double hz = std::stod(value, &consumed);
        if (consumed != value.size() || !std::isfinite(hz) || hz < 0.0) {
          std::cerr << "Invalid --video-fps value (expected >= 0): " << value
                    << "\n";
          return false;
        }
        opts.video_fps = hz;
      } catch (const std::exception&) {
        std::cerr << "Invalid --video-fps value: " << value << "\n";
        return false;
      }
    } else if (arg == "--video-loop") {
      opts.video_loop = true;
    } else if (arg == "--virtual-mcu") {
      opts.virtual_mcu = true;
    } else if (arg == "--enemy-color") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --enemy-color\n";
        return false;
      }
      const std::string raw = argv[++i];
      const std::string value = lower_ascii(raw);
      if (value == "red") {
        opts.enemy_color = 0;
      } else if (value == "blue") {
        opts.enemy_color = 1;
      } else {
        std::cerr << "Invalid --enemy-color value (expected red|blue): " << raw
                  << "\n";
        return false;
      }
    } else if (arg == "--virtual-pitch-deg") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --virtual-pitch-deg\n";
        return false;
      }
      const std::string value = argv[++i];
      try {
        std::size_t consumed = 0;
        const double deg = std::stod(value, &consumed);
        if (consumed != value.size() || !std::isfinite(deg) || deg < -45.0 ||
            deg > 45.0) {
          std::cerr << "Invalid --virtual-pitch-deg value (expected -45..45): "
                    << value << "\n";
          return false;
        }
        opts.virtual_pitch_deg = deg;
      } catch (const std::exception&) {
        std::cerr << "Invalid --virtual-pitch-deg value: " << value << "\n";
        return false;
      }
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
  std::string rerun_host;
  uint16_t rerun_port = 0;
  const bool rerun_requested = !opts.rerun_addr.empty();
  if (rerun_requested && !parse_host_port(opts.rerun_addr, rerun_host, rerun_port)) {
    std::cerr << "[ERROR] invalid --rerun-addr: " << opts.rerun_addr
              << " (expected host:port)\n";
    return 2;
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

  const bool video_enabled = !opts.video_path.empty();
  const bool use_virtual_mcu = opts.dry_run || opts.virtual_mcu;
  const char* mode_label = opts.dry_run
                               ? "dry-run"
                               : (opts.virtual_mcu ? "virtual-mcu" : "real");
  VirtualMcuConfig vmcu_cfg;
  vmcu_cfg.enemy_color = opts.enemy_color;
  vmcu_cfg.pitch_rad = static_cast<float>(
      opts.virtual_pitch_deg * 3.14159265358979323846 / 180.0);

  cv::VideoCapture video_cap;
  double effective_video_fps = 0.0;
  if (video_enabled) {
    if (!video_cap.open(opts.video_path) || !video_cap.isOpened()) {
      std::cerr << "[ERROR] failed to open video: " << opts.video_path << "\n";
      return 1;
    }
    if (opts.video_fps > 0.0) {
      effective_video_fps = opts.video_fps;
    } else {
      const double detected = video_cap.get(cv::CAP_PROP_FPS);
      effective_video_fps =
          (std::isfinite(detected) && detected > 0.0) ? detected : 60.0;
    }
    if (!std::isfinite(effective_video_fps) || effective_video_fps <= 0.0) {
      effective_video_fps = 60.0;
    }
  }

  std::unique_ptr<real_comms::CommsManager> comms;
  vmcu_cfg.protocol_version = cfg.runtime.comms.protocol_version;
  if (use_virtual_mcu) {
    comms = std::make_unique<real_comms::CommsManager>(
        cfg, std::make_unique<DryRunTransport>(vmcu_cfg));
  } else {
    comms = std::make_unique<real_comms::CommsManager>(cfg);
  }

  std::cout << "=== real_aim_app ===\n";
  std::cout << "config: " << opts.config_path << "\n";
  std::cout << "mode: " << mode_label
            << " steps: " << opts.steps
            << " session_tag: " << (opts.session_tag.empty() ? "(none)" : opts.session_tag)
            << "\n";
  std::cout << "mcu: " << (use_virtual_mcu ? "virtual" : "real") << "\n";
  {
    std::ostringstream oss;
    oss << "video: " << (video_enabled ? opts.video_path : std::string("(none)"))
        << " fps=" << std::fixed << std::setprecision(2)
        << (video_enabled ? effective_video_fps : 0.0)
        << " loop=" << (opts.video_loop ? 1 : 0);
    std::cout << oss.str() << "\n";
  }
  std::cout << "enemy_color: " << (opts.enemy_color == 0 ? "red" : "blue") << "\n";
  std::cout << "virtual_pitch_deg: " << opts.virtual_pitch_deg << "\n";
  std::cout << "serial: device=" << cfg.runtime.comms.device
            << " baud=" << cfg.runtime.comms.baudrate
            << " protocol_version=" << cfg.runtime.comms.protocol_version << "\n";
  std::cout << "model: " << cfg.meta.active_model << "\n";
  std::cout.flush();

  real_vision::VisionPipeline vision(cfg.vision);
  real_policy::PolicyRunner policy(cfg);
  std::cout << "[INFO] initializing policy..." << std::endl;
  std::string policy_error;
  if (!policy.initialize(&policy_error)) {
    std::cerr << "Policy initialization failed: " << policy_error << "\n";
    return 1;
  }
  std::cout << "[INFO] policy ready (aux_ff=" << (policy.has_aux_ff() ? 1 : 0)
            << ")" << std::endl;
  real_control::SafetyGuard guard(cfg);
  real_telemetry::BlackBoxLogger blackbox(cfg);

  std::cout << "[INFO] starting comms manager..." << std::endl;
  if (!comms->start()) {
    std::cerr << "CommsManager failed to start\n";
    return 1;
  }
  std::cout << "[INFO] comms manager started (background RX/reconnect active)" << std::endl;
  // Exposure-time gravity for PnP only (never double-rotate ONNX inputs).
  vision.set_g_body_query(
      [comms_ptr = comms.get()](int64_t exposure_ts_ns, Eigen::Vector3f& out_g_body) {
        return comms_ptr->query_g_body_at(exposure_ts_ns, out_g_body);
      });
  const bool camera_enabled = (!opts.dry_run && !opts.no_camera && !video_enabled);
  const bool vision_input_enabled = camera_enabled || video_enabled;
  if (camera_enabled) {
    std::cout << "[INFO] starting camera..." << std::endl;
    if (!vision.start()) {
      std::cerr << "[real_aim_app] WARN: camera start failed; continuing with latest vision packet\n";
    } else {
      std::cout << "[INFO] camera started" << std::endl;
    }
  } else if (video_enabled) {
    std::cout << "[INFO] camera disabled (video replay mode)" << std::endl;
  } else if (opts.dry_run) {
    std::cout << "[INFO] camera disabled in dry-run mode" << std::endl;
  } else {
    std::cout << "[INFO] camera disabled (--no-camera)" << std::endl;
  }
  std::cout << "[INFO] starting blackbox logger..." << std::endl;
  if (!blackbox.start(opts.session_tag)) {
    std::cerr << "BlackBoxLogger failed to start\n";
    vision.stop();
    comms->stop();
    return 1;
  }
  const std::string blackbox_path = blackbox.active_file_path();
  std::cout << "[INFO] blackbox logger started: "
            << (blackbox_path.empty() ? "(disabled)" : blackbox_path) << std::endl;
  std::cout << "[INFO] entering 100 Hz main loop (Ctrl+C to stop)..." << std::endl;

  const int64_t period_ns =
      static_cast<int64_t>(std::llround(cfg.timing.policy_period_ms * 1e6));
  if (period_ns <= 0) {
    std::cerr << "Invalid timing.policy_period_ms\n";
    blackbox.stop();
    vision.stop();
    comms->stop();
    return 1;
  }

  real_telemetry::RerunBridge rerun_bridge;
  bool rerun_active = false;
  if (rerun_requested) {
    if (rerun_bridge.start(rerun_host, rerun_port)) {
      rerun_active = true;
      std::cout << "[INFO] rerun bridge started -> " << rerun_host << ":"
                << rerun_port << std::endl;
    } else {
      std::cout << "[WARN] Rerun bridge start failed (" << opts.rerun_addr
                << "); continuing without Rerun streaming" << std::endl;
    }
  }
  std::atomic<float> latest_g_body_x{0.0f};
  std::atomic<float> latest_g_body_y{0.0f};
  std::atomic<float> latest_g_body_z{-1.0f};
  std::atomic<bool> rerun_img_stop{false};
  std::thread rerun_img_thread;
  if (rerun_active && vision_input_enabled && opts.rerun_img_hz > 0.0) {
    vision.set_debug_capture_enabled(true);
    vision.set_debug_capture_hz(opts.rerun_img_hz);
    rerun_img_thread = std::thread([&]() {
      const int64_t min_period_ns =
          static_cast<int64_t>(1e9 / opts.rerun_img_hz);
      int64_t next_allowed_ns = 0;
      uint64_t last_sent_seq = 0;
      const std::vector<int> jpeg_params = {cv::IMWRITE_JPEG_QUALITY, 60};
      while (!rerun_img_stop.load(std::memory_order_relaxed)) {
        const int64_t now_ns = monotonic_now_ns();
        if (now_ns < next_allowed_ns) {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          continue;
        }
        real_vision::VisionDebugSnapshot snap;
        if (!vision.get_latest_debug_snapshot(snap) || snap.raw_bgr.empty() ||
            snap.frame_seq == 0 || snap.frame_seq == last_sent_seq) {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          continue;
        }
        last_sent_seq = snap.frame_seq;
        next_allowed_ns = now_ns + min_period_ns;
        cv::Mat raw_small;
        if (snap.raw_bgr.cols > 640) {
          const double scale = 640.0 / static_cast<double>(snap.raw_bgr.cols);
          const cv::Size resized_size(
              std::max(1, static_cast<int>(std::lround(snap.raw_bgr.cols * scale))),
              std::max(1, static_cast<int>(std::lround(snap.raw_bgr.rows * scale))));
          cv::resize(snap.raw_bgr, raw_small, resized_size, 0.0, 0.0, cv::INTER_AREA);
        } else {
          raw_small = snap.raw_bgr;
        }
        if (opts.rerun_raw_img) {
          std::vector<uchar> raw_jpg;
          if (cv::imencode(".jpg", raw_small, raw_jpg, jpeg_params)) {
            rerun_bridge.push_image_jpeg(
                real_telemetry::kRerunChanRawImage, snap.exposure_ts_ns,
                std::vector<uint8_t>(raw_jpg.begin(), raw_jpg.end()));
          }
        }
        const cv::Mat det_small = draw_detected_overlay(raw_small, snap, cfg.vision);
        std::vector<uchar> det_jpg;
        if (cv::imencode(".jpg", det_small, det_jpg, jpeg_params)) {
          rerun_bridge.push_image_jpeg(
              real_telemetry::kRerunChanDetectedImage, snap.exposure_ts_ns,
              std::vector<uint8_t>(det_jpg.begin(), det_jpg.end()));
        }
      }
    });
    std::cout << "[INFO] rerun image thread started at " << opts.rerun_img_hz
              << " Hz (raw_img=" << (opts.rerun_raw_img ? 1 : 0) << ")"
              << std::endl;
  }

  std::atomic<bool> video_stop{false};
  std::thread video_thread;
  if (video_enabled) {
    const double video_period_ns_d = 1e9 / effective_video_fps;
    int64_t video_period_ns = 1;
    if (std::isfinite(video_period_ns_d) && video_period_ns_d >= 1.0 &&
        video_period_ns_d <= 9.0e18) {
      video_period_ns = static_cast<int64_t>(std::llround(video_period_ns_d));
    }
    video_thread = std::thread([&]() {
      auto next_frame_tick = std::chrono::steady_clock::now();
      const auto max_sleep = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::milliseconds(2));
      auto wait_until_or_stop = [&](const std::chrono::steady_clock::time_point& deadline) {
        while (g_running != 0 && !video_stop.load(std::memory_order_relaxed)) {
          const auto now = std::chrono::steady_clock::now();
          if (now >= deadline) break;
          const auto remaining =
              std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now);
          if (remaining <= std::chrono::nanoseconds::zero()) break;
          std::this_thread::sleep_for(remaining < max_sleep ? remaining : max_sleep);
        }
      };
      while (g_running != 0 && !video_stop.load(std::memory_order_relaxed)) {
        cv::Mat frame;
        if (!video_cap.read(frame) || frame.empty()) {
          if (opts.video_loop) {
            video_cap.set(cv::CAP_PROP_POS_FRAMES, 0.0);
            if (!video_cap.read(frame) || frame.empty()) {
              next_frame_tick += std::chrono::nanoseconds(video_period_ns);
              wait_until_or_stop(next_frame_tick);
              continue;
            }
          } else {
            // A fixed --steps run still finishes its requested black-box frames
            // even when a short clip reaches EOF first; otherwise EOF exits.
            if (opts.steps == 0) {
              g_running = 0;
            }
            break;
          }
        }
        const Eigen::Vector3f g_body(
            latest_g_body_x.load(std::memory_order_relaxed),
            latest_g_body_y.load(std::memory_order_relaxed),
            latest_g_body_z.load(std::memory_order_relaxed));
        const int64_t exposure_ts_ns = monotonic_now_ns();
        (void)vision.process_frame(frame, exposure_ts_ns, g_body);
        next_frame_tick += std::chrono::nanoseconds(video_period_ns);
        const auto after = std::chrono::steady_clock::now();
        if (after > next_frame_tick + std::chrono::nanoseconds(video_period_ns)) {
          next_frame_tick = after;
        }
        wait_until_or_stop(next_frame_tick);
      }
    });
    std::cout << "[INFO] video replay thread started: " << opts.video_path
              << " (effective_fps=" << effective_video_fps
              << ", loop=" << (opts.video_loop ? 1 : 0) << ")" << std::endl;
  }

  uint64_t ticks = 0;
  uint64_t fire_requests = 0;
  uint64_t fire_tx_ok = 0;
  uint64_t fire_tx_fail = 0;
  uint16_t next_fire_req_id = 0;
  uint64_t deadline_overruns = 0;
  uint64_t loop_overrun_ticks = 0;
  uint64_t mode_switches = 0;
  bool logged_state_valid = false;
  bool logged_first_vision_frame = false;
  bool logged_first_target = false;
  bool warned_no_mcu = false;
  bool warned_no_vision = false;
  uint64_t last_vision_frame_seq = 0;
  bool last_vision_target_valid = false;
  const int64_t imu_stale_ns = static_cast<int64_t>(
      std::llround(std::max(0.0, cfg.timing.imu.stale_timeout_ms) * 1e6));
  const int64_t watchdog_ns = static_cast<int64_t>(
      std::llround(std::max(0.0, cfg.safety.watchdog.timeout_ms) * 1e6));
  const int64_t deadline_ns = std::min(2 * period_ns, watchdog_ns);
  RunMode run_mode = RunMode::IDLE;
  bool arm_pending = false;
  uint64_t enable_frame_seq = 0;
  uint64_t last_reconnect_count = comms->get_stats().reconnect_count;
  float yaw_ff_lpf_rads = 0.0f;
  float pitch_ff_lpf_rads = 0.0f;
  bool ff_lpf_initialized = false;
  uint64_t ff_last_target_epoch = 0;
  float omega_abs_lpf = 0.0f;
  float omega_signed_lpf = 0.0f;
  bool omega_lpf_initialized = false;
  bool center_lock_active = false;
  int center_lock_enter_ticks = 0;
  int center_lock_exit_ticks = 0;
  float center_lock_weight = 0.0f;
  uint64_t spin_last_target_epoch = 0;
  bool center_ab_initialized = false;
  float center_w_x = 0.0f;
  float center_w_y = 0.0f;
  float center_w_vx = 0.0f;
  float center_w_vy = 0.0f;
  int64_t last_sent_fire_ts_ns = 0;
  bool has_sent_fire_before = false;

  auto enter_idle = [&](const std::string& reason) {
    const bool was_auto_aim = (run_mode == RunMode::AUTO_AIM);
    // Clean every piece of AUTO_AIM session state; physical fire cooldown
    // history in PolicyRunner / SafetyGuard is intentionally preserved.
    policy.reset();
    guard.reset();
    vision.reset_lock();
    arm_pending = false;
    enable_frame_seq = 0;
    yaw_ff_lpf_rads = 0.0f;
    pitch_ff_lpf_rads = 0.0f;
    ff_lpf_initialized = false;
    ff_last_target_epoch = 0;
    omega_abs_lpf = 0.0f;
    omega_signed_lpf = 0.0f;
    omega_lpf_initialized = false;
    center_lock_active = false;
    center_lock_enter_ticks = 0;
    center_lock_exit_ticks = 0;
    center_lock_weight = 0.0f;
    spin_last_target_epoch = 0;
    center_ab_initialized = false;
    center_w_x = 0.0f;
    center_w_y = 0.0f;
    center_w_vx = 0.0f;
    center_w_vy = 0.0f;
    if (was_auto_aim) {
      run_mode = RunMode::IDLE;
      ++mode_switches;
      std::cout << "[INFO] mode switch: AUTO_AIM -> IDLE (" << reason << ")"
                << std::endl;
    } else {
      std::cout << "[INFO] mode reset: IDLE (" << reason << ")" << std::endl;
    }
  };

  const int64_t loop_start_ns = monotonic_now_ns();
  int64_t next_status_ns = loop_start_ns + 1'000'000'000LL;
  auto next_tick = std::chrono::steady_clock::now();
  while (g_running != 0 && (opts.steps == 0 || ticks < opts.steps)) {
    const int64_t now_ns = monotonic_now_ns();
    const real_aim::RobotState state = comms->get_latest_state();
    const real_comms::CommsStats cs_tick = comms->get_stats();
    const bool reconnect_event = cs_tick.reconnect_count > last_reconnect_count;
    if (reconnect_event) {
      last_reconnect_count = cs_tick.reconnect_count;
    }
    latest_g_body_x.store(state.g_body[0], std::memory_order_relaxed);
    latest_g_body_y.store(state.g_body[1], std::memory_order_relaxed);
    latest_g_body_z.store(state.g_body[2], std::memory_order_relaxed);

    vision.update_g_body(Eigen::Vector3f(state.g_body[0], state.g_body[1], state.g_body[2]));
    vision.set_enemy_color(state.enemy_color);
    const real_aim::VisionPacket vis = vision.get_latest_packet();
    last_vision_frame_seq = vis.frame_seq;
    last_vision_target_valid = vis.has_valid_target;

    // Explicit IDLE / AUTO_AIM mode state machine.
    if (run_mode == RunMode::AUTO_AIM) {
      if (reconnect_event || !state.valid || !state.aim_enabled) {
        std::string reason;
        if (reconnect_event) {
          reason = "serial_reconnect";
        } else if (!state.valid) {
          reason = "state_invalid";
        } else {
          reason = "aim_disabled";
        }
        enter_idle(reason);
      }
    } else if (reconnect_event) {
      enter_idle("serial_reconnect");
    } else if (state.valid && state.aim_enabled) {
      const bool imu_fresh =
          state.rx_ts_ns > 0 && (now_ns - state.rx_ts_ns) <= imu_stale_ns;
      if (!imu_fresh) {
        arm_pending = false;
      } else {
        if (!arm_pending) {
          arm_pending = true;
          enable_frame_seq = vis.frame_seq;
        }
        // Require a vision packet produced after entering AUTO_AIM (when a
        // vision input exists) so backlogged IDLE frames never feed the new
        // session. In no-vision modes this wait is skipped.
        const bool fresh_frame_ready =
            (!vision_input_enabled) || (vis.frame_seq > enable_frame_seq);
        if (fresh_frame_ready) {
          run_mode = RunMode::AUTO_AIM;
          arm_pending = false;
          ++mode_switches;
          std::cout << "[INFO] mode switch: IDLE -> AUTO_AIM (frame_seq="
                    << vis.frame_seq << ")" << std::endl;
        }
      }
    } else {
      arm_pending = false;
    }

    real_aim::PolicyOutput out{};
    real_aim::GimbalCommand cmd{};
    if (run_mode == RunMode::AUTO_AIM) {
      out = policy.step(vis, state, now_ns);
      cmd = guard.compute_command(out, state, vis, now_ns);
      const real_control::GuardStatus guard_status = guard.last_status();
      if (guard_status == real_control::GuardStatus::WATCHDOG_TIMEOUT ||
          guard_status == real_control::GuardStatus::IMU_STALE) {
        enter_idle(std::string("guard=") + guard_status_name(guard_status));
        cmd = make_release_command();
      } else {
        // Pre-send deadline and authorization recheck against the freshest
        // monotonic time and MCU state snapshot.
        const int64_t send_now_ns = monotonic_now_ns();
        const real_aim::RobotState latest_state = comms->get_latest_state();
        const bool deadline_missed =
            (send_now_ns - now_ns) > deadline_ns;
        if (deadline_missed) {
          ++deadline_overruns;
        }
        const bool latest_unauthorized =
            (!latest_state.valid) || (!latest_state.aim_enabled);
        const bool latest_imu_stale =
            (!latest_state.valid) || (latest_state.rx_ts_ns <= 0) ||
            ((send_now_ns - latest_state.rx_ts_ns) > imu_stale_ns);
        if (deadline_missed || latest_unauthorized || latest_imu_stale) {
          cmd = make_release_command();
          if (latest_unauthorized || latest_imu_stale) {
            std::string reason;
            if (!latest_state.valid) {
              reason = "latest_state_invalid";
            } else if (!latest_state.aim_enabled) {
              reason = "latest_aim_disabled";
            } else {
              reason = "latest_imu_stale";
            }
            enter_idle(reason);
          }
        }
      }
    } else {
      // IDLE: keep camera/vision warm, skip inference so hidden state does
      // not drift while idle, and always send a clean release command.
      out.inference_valid = false;
      out.fire_ready = false;
      out.infer_ms = 0.0f;
      out.action_mean.fill(0.0f);
      out.est_pred.fill(0.0f);
      out.cooldown_steps = 0;
      cmd = make_release_command();
    }

    // Spin-aware control shaping:
    //   1) World-frame alpha-beta spin-center tracker (rejects 5 Hz plate-switch
    //      velocity ripple while tracking slow chassis translation with zero lag)
    //      + Schmitt trigger (5.5 / 4.2 rad/s, dwell 150 / 250 ms, 0.25 s ramp)
    //      + phase-predictive center-window firing for fast spin.
    //   2) Sweet-spot + steady-gimbal fire gate for slow/medium spin
    //      (1.5 <= |omega| < 5.5 rad/s).
    //   3) Tracking-error fire gate during non-center-lock strafe reversals.
    if (run_mode == RunMode::AUTO_AIM && cmd.control_active && out.inference_valid) {
      constexpr float kPi = 3.14159265358979323846f;
      constexpr float kHalfPi = 0.5f * kPi;
      constexpr float kQuarterPi = 0.25f * kPi;
      constexpr float kOmegaLpfAlpha = 0.04f;  // tau ~= 0.25 s at 100 Hz
      constexpr float kCenterLockEnterRads = 5.5f;
      constexpr float kCenterLockExitRads = 4.2f;
      constexpr int kCenterLockEnterTicks = 15;     // 150 ms
      constexpr int kCenterLockExitTicks = 25;      // 250 ms
      constexpr float kCenterLockRampStep = 0.04f;  // 0.25 s smooth blend
      constexpr float kCenterAbAlpha = 0.04f;
      constexpr float kCenterAbBeta = 0.0008f;
      constexpr float kDtTick = 0.01f;

      const float omega_signed = std::isfinite(out.est_pred[6])
                                     ? (out.est_pred[6] * 12.0f)
                                     : 0.0f;
      const float omega_abs_raw = std::abs(omega_signed);
      if (!omega_lpf_initialized || vis.target_epoch != spin_last_target_epoch) {
        omega_abs_lpf = omega_abs_raw;
        omega_signed_lpf = omega_signed;
        omega_lpf_initialized = true;
        center_lock_active = false;
        center_lock_enter_ticks = 0;
        center_lock_exit_ticks = 0;
        center_lock_weight = 0.0f;
        center_ab_initialized = false;
        center_w_x = 0.0f;
        center_w_y = 0.0f;
        center_w_vx = 0.0f;
        center_w_vy = 0.0f;
        spin_last_target_epoch = vis.target_epoch;
      } else {
        omega_abs_lpf += kOmegaLpfAlpha * (omega_abs_raw - omega_abs_lpf);
        omega_signed_lpf += kOmegaLpfAlpha * (omega_signed - omega_signed_lpf);
      }

      // Update world-frame alpha-beta spin-center tracker continuously so it is
      // already converged when center_lock_weight ramps up.
      const float pc_x = out.est_pred[0] * 8.0f;
      const float pc_y = out.est_pred[1] * 8.0f;
      if (std::isfinite(pc_x) && std::isfinite(pc_y) && pc_x > 0.3f &&
          std::isfinite(state.yaw_imu_rad)) {
        const float cy = std::cos(state.yaw_imu_rad);
        const float sy = std::sin(state.yaw_imu_rad);
        const float meas_wx = cy * pc_x - sy * pc_y;
        const float meas_wy = sy * pc_x + cy * pc_y;
        if (!center_ab_initialized) {
          center_w_x = meas_wx;
          center_w_y = meas_wy;
          center_w_vx = 0.0f;
          center_w_vy = 0.0f;
          center_ab_initialized = true;
        } else {
          center_w_x += center_w_vx * kDtTick;
          center_w_y += center_w_vy * kDtTick;
          const float rx = meas_wx - center_w_x;
          const float ry = meas_wy - center_w_y;
          center_w_x += kCenterAbAlpha * rx;
          center_w_y += kCenterAbAlpha * ry;
          center_w_vx = std::clamp(
              center_w_vx + (kCenterAbBeta / kDtTick) * rx, -3.0f, 3.0f);
          center_w_vy = std::clamp(
              center_w_vy + (kCenterAbBeta / kDtTick) * ry, -3.0f, 3.0f);
        }
      }

      if (!center_lock_active) {
        if (omega_abs_lpf >= kCenterLockEnterRads) {
          if (++center_lock_enter_ticks >= kCenterLockEnterTicks) {
            center_lock_active = true;
            center_lock_exit_ticks = 0;
          }
        } else {
          center_lock_enter_ticks = 0;
        }
      } else {
        if (omega_abs_lpf <= kCenterLockExitRads) {
          if (++center_lock_exit_ticks >= kCenterLockExitTicks) {
            center_lock_active = false;
            center_lock_enter_ticks = 0;
          }
        } else {
          center_lock_exit_ticks = 0;
        }
      }

      center_lock_weight = std::clamp(
          center_lock_weight +
              (center_lock_active ? kCenterLockRampStep : -kCenterLockRampStep),
          0.0f, 1.0f);

      auto wrap_pi_f = [](float a) -> float {
        constexpr float kTwoPi = 2.0f * kPi;
        a = std::fmod(a + kPi, kTwoPi);
        if (a < 0.0f) a += kTwoPi;
        return a - kPi;
      };

      if (center_lock_weight > 0.0f && center_ab_initialized) {
        const float dist_xy = std::hypot(center_w_x, center_w_y);
        const float v_bullet =
            (std::isfinite(state.v_prev_ms) && state.v_prev_ms > 10.0f)
                ? state.v_prev_ms
                : 23.5f;
        const float t_imp =
            0.035f +
            std::clamp((dist_xy - 0.236f) / v_bullet, 0.02f, 0.40f);
        const float pred_wx = center_w_x + center_w_vx * t_imp;
        const float pred_wy = center_w_y + center_w_vy * t_imp;
        if (std::hypot(pred_wx, pred_wy) > 0.2f) {
          const float yaw_w_center =
              std::atan2(pred_wy, pred_wx) +
              static_cast<float>(cfg.tunables.aim_trim.yaw_bias_rad);
          const float max_step =
              static_cast<float>(cfg.safety.action.max_cmd_step_deg.yaw) *
              (kPi / 180.0f);
          const float dyaw_center = std::clamp(
              wrap_pi_f(yaw_w_center - state.yaw_imu_rad), -max_step, max_step);
          const float yaw_cmd_center =
              wrap_pi_f(state.yaw_imu_rad + dyaw_center);
          const float blend_delta = wrap_pi_f(yaw_cmd_center - cmd.yaw_cmd_rad);
          cmd.yaw_cmd_rad =
              wrap_pi_f(cmd.yaw_cmd_rad + center_lock_weight * blend_delta);

          if (center_lock_weight > 0.5f) {
            // Fast-spin phase-predictive center-window firing:
            // Replace policy fire decision with exact impact-phase prediction
            // while enforcing every SafetyGuard fire interlock.
            cmd.fire = false;
            const int64_t vision_age_ns = now_ns - vis.exposure_ts_ns;
            const int64_t fire_max_vision_age_ns = static_cast<int64_t>(
                std::llround(
                    std::max(0.0, cfg.safety.fire.max_vision_age_ms) * 1e6));
            const bool fire_vision_gate =
                vis.has_valid_target && vis.plates[0].is_valid() &&
                vis.frame_seq != 0 &&
                vis.locked_id != real_aim::ArmorName::NOT_ARMOR &&
                vision_age_ns <= fire_max_vision_age_ns &&
                vision_age_ns >= -5'000'000LL;
            const bool fire_color_gate =
                state.enemy_color == real_aim::Color::RED ||
                state.enemy_color == real_aim::Color::BLUE;
            double min_interval_ms = cfg.safety.fire.min_interval_ms;
            if (cfg.safety.fire.max_hz > 0.0) {
              min_interval_ms =
                  std::max(min_interval_ms, 1000.0 / cfg.safety.fire.max_hz);
            }
            const int64_t min_interval_ns =
                static_cast<int64_t>(std::llround(min_interval_ms * 1e6));
            const bool host_rate_ok =
                (!has_sent_fire_before) ||
                ((now_ns - last_sent_fire_ts_ns) >= min_interval_ns);
            const bool heat_ok =
                (!cfg.timing.referee.heat_protection_enabled) ||
                (static_cast<double>(state.heat_remaining) >=
                 static_cast<double>(cfg.timing.referee.heat_margin));
            const float center_err_abs =
                std::abs(wrap_pi_f(state.yaw_imu_rad - yaw_cmd_center));
            if (cfg.tunables.fire_control.enabled && out.fire_ready &&
                fire_vision_gate && fire_color_gate && host_rate_ok &&
                heat_ok && center_err_abs <= 0.030f) {
              const float nrm_x = vis.plates[0].pnp_rot6d[0];
              const float nrm_y = vis.plates[0].pnp_rot6d[1];
              if (std::isfinite(nrm_x) && std::isfinite(nrm_y) &&
                  nrm_x < -0.1f) {
                const float vis_age_s = std::clamp(
                    static_cast<float>(vision_age_ns) * 1e-9f, 0.0f, 0.05f);
                const float t_phase = vis_age_s + t_imp;
                const float phi_now = std::atan2(nrm_y, -nrm_x);
                const float phi_imp = phi_now - omega_signed_lpf * t_phase;
                float rem = std::fmod(phi_imp + kQuarterPi, kHalfPi);
                if (rem < 0.0f) rem += kHalfPi;
                rem -= kQuarterPi;
                // Directional phase relative to spin motion (- -> 0 -> +) so
                // firing triggers across dead-center [-3 deg, +6 deg] instead
                // of firing early on the leading edge.
                const float srem =
                    rem * ((omega_signed_lpf < 0.0f) ? 1.0f : -1.0f);
                if (srem >= -0.0524f && srem <= 0.1047f) {
                  cmd.fire = true;
                }
              }
            }
          }
        }
      }

      if (center_lock_weight <= 0.5f && cmd.fire) {
        // Gentle leaving-plate suppression during slow/medium spin only;
        // preserve full fire rate during strafe and incoming/center windows.
        if (omega_abs_lpf >= 1.5f && vis.has_valid_target &&
            vis.plates[0].is_valid()) {
          const float nrm_y = vis.plates[0].pnp_rot6d[1];
          if (std::isfinite(nrm_y)) {
            const float omega_sign =
                (omega_signed_lpf >= 0.0f) ? 1.0f : -1.0f;
            const float phase_leaving = nrm_y * (-omega_sign);
            if (phase_leaving > 0.15f) {
              cmd.fire = false;
            }
          }
        }
      }
    } else {
      omega_lpf_initialized = false;
      omega_abs_lpf = 0.0f;
      omega_signed_lpf = 0.0f;
      center_lock_active = false;
      center_lock_enter_ticks = 0;
      center_lock_exit_ticks = 0;
      center_lock_weight = 0.0f;
      center_ab_initialized = false;
      center_w_x = 0.0f;
      center_w_y = 0.0f;
      center_w_vx = 0.0f;
      center_w_vy = 0.0f;
    }

    uint16_t tx_fire_req_id = 0;
    if (cmd.fire) {
      ++fire_requests;
      last_sent_fire_ts_ns = now_ns;
      has_sent_fire_before = true;
      // Strictly monotonic non-zero single-shot ID for MCU v2 deduplication.
      next_fire_req_id = (next_fire_req_id == 0xFFFFu)
                             ? static_cast<uint16_t>(1u)
                             : static_cast<uint16_t>(next_fire_req_id + 1u);
      tx_fire_req_id = next_fire_req_id;
      // Conservative cooldown: keep the physical cooldown even if the TX fails;
      // never auto-retry an unconfirmed request.
      policy.notify_fire_executed();
    }
    float yaw_rate_ff_rads = 0.0f;
    float pitch_rate_ff_rads = 0.0f;
    bool ff_valid = false;
    if (run_mode == RunMode::AUTO_AIM && cmd.control_active && out.inference_valid) {
      const real_policy::AuxFeedforward& aux_ff = policy.last_aux_ff();
      if (aux_ff.valid) {
        // Attenuate unidirectional yaw_rate_ff during target spin so the MCU
        // velocity loop is not dragged off-center while the gimbal only needs
        // small oscillations around the spin center (est_pred[6] = omega / 12).
        constexpr float kSpinFadeStartRads = 1.2f;
        constexpr float kSpinFadeEndRads = 3.0f;
        constexpr float kFfLpfAlpha = 0.55f;
        const float spin_scale =
            std::clamp((kSpinFadeEndRads - omega_abs_lpf) /
                           (kSpinFadeEndRads - kSpinFadeStartRads),
                       0.0f, 1.0f);
        const float target_yaw_ff = aux_ff.yaw_rate_ff_rads * spin_scale;
        const float target_pitch_ff = aux_ff.pitch_rate_ff_rads;
        if (!ff_lpf_initialized || vis.target_epoch != ff_last_target_epoch) {
          yaw_ff_lpf_rads = target_yaw_ff;
          pitch_ff_lpf_rads = target_pitch_ff;
          ff_lpf_initialized = true;
          ff_last_target_epoch = vis.target_epoch;
        } else {
          yaw_ff_lpf_rads += kFfLpfAlpha * (target_yaw_ff - yaw_ff_lpf_rads);
          pitch_ff_lpf_rads += kFfLpfAlpha * (target_pitch_ff - pitch_ff_lpf_rads);
        }
        yaw_rate_ff_rads = yaw_ff_lpf_rads;
        pitch_rate_ff_rads = pitch_ff_lpf_rads;
        ff_valid = true;
      } else {
        ff_lpf_initialized = false;
        yaw_ff_lpf_rads = 0.0f;
        pitch_ff_lpf_rads = 0.0f;
      }
    } else {
      ff_lpf_initialized = false;
      yaw_ff_lpf_rads = 0.0f;
      pitch_ff_lpf_rads = 0.0f;
    }
    const bool tx_ok = comms->send_command_with_ff(
        cmd, yaw_rate_ff_rads, pitch_rate_ff_rads, ff_valid, tx_fire_req_id);
    if (cmd.fire) {
      if (tx_ok) {
        ++fire_tx_ok;
      } else {
        ++fire_tx_fail;
      }
    }
    real_aim::BlackBoxFrame frame{};
    frame.now_ns = now_ns;
    frame.vision = vis;
    frame.robot_state = state;
    frame.policy_output = out;
    frame.gimbal_command = cmd;
    (void)blackbox.record(frame);
    if (rerun_active) {
      rerun_bridge.push_frame(frame);
    }

    if (state.valid && !logged_state_valid) {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(3)
          << "[INFO] MCU state valid: rx_frames_ok=" << comms->get_stats().rx_frames_ok
          << " yaw_deg=" << state.yaw_imu_rad * 180.0 / 3.14159265358979323846
          << " pitch_deg=" << state.pitch_imu_rad * 180.0 / 3.14159265358979323846;
      std::cout << oss.str() << std::endl;
      logged_state_valid = true;
    }
    if (vis.frame_seq > 0 && !logged_first_vision_frame) {
      std::ostringstream oss;
      oss << "[INFO] first vision frame processed: frame_seq=" << vis.frame_seq
          << " target=" << (vis.has_valid_target ? 1 : 0);
      std::cout << oss.str() << std::endl;
      logged_first_vision_frame = true;
    }
    if (vis.has_valid_target && !logged_first_target) {
      const double div = cfg.vision.pnp_pos_div_m;
      const auto& p = vis.plates[0].pnp_pos_norm;
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(3)
          << "[INFO] first vision target acquired: frame_seq=" << vis.frame_seq
          << " id=" << static_cast<int>(vis.locked_id) << " p_body=["
          << static_cast<double>(p[0]) * div << ", "
          << static_cast<double>(p[1]) * div << ", "
          << static_cast<double>(p[2]) * div << "] m";
      std::cout << oss.str() << std::endl;
      logged_first_target = true;
    }

    if (now_ns >= next_status_ns) {
      next_status_ns += 1'000'000'000LL;
      if (next_status_ns <= now_ns) next_status_ns = now_ns + 1'000'000'000LL;
      const real_comms::CommsStats cs_now = comms->get_stats();
      int valid_plates = 0;
      for (const auto& plate : vis.plates) {
        if (plate.is_valid()) ++valid_plates;
      }
      const double elapsed_s =
          static_cast<double>(now_ns - loop_start_ns) / 1e9;
      const double vis_age_ms =
          (vis.exposure_ts_ns > 0 && now_ns >= vis.exposure_ts_ns)
              ? static_cast<double>(now_ns - vis.exposure_ts_ns) / 1e6
              : -1.0;
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2)
          << "[STATUS] t=" << elapsed_s << "s ticks=" << ticks
          << " | mcu valid=" << (state.valid ? 1 : 0)
          << " aim=" << (state.aim_enabled ? 1 : 0) << " rx=" << cs_now.rx_frames_ok
          << " eof=" << cs_now.rx_eof_errors << " crc=" << cs_now.rx_crc_errors
          << " reconn=" << cs_now.reconnect_count
          << " | tx=" << cs_now.tx_frames_sent << " tx_err=" << cs_now.tx_errors
          << " | imu yaw_deg=" << state.yaw_imu_rad * 180.0 / 3.14159265358979323846
          << " pitch_deg=" << state.pitch_imu_rad * 180.0 / 3.14159265358979323846
          << " | vision frames=" << vis.frame_seq << " age_ms=" << vis_age_ms
          << " target=" << (vis.has_valid_target ? 1 : 0) << " plates=" << valid_plates;
      if (vis.has_valid_target) {
        const double div = cfg.vision.pnp_pos_div_m;
        const auto& p = vis.plates[0].pnp_pos_norm;
        oss << std::setprecision(3) << " id=" << static_cast<int>(vis.locked_id)
            << " p_body=[" << static_cast<double>(p[0]) * div << ", "
            << static_cast<double>(p[1]) * div << ", "
            << static_cast<double>(p[2]) * div << "]";
      }
      oss << std::setprecision(3) << " | act=[" << out.action_mean[0] << ", "
          << out.action_mean[1] << ", " << out.action_mean[2] << "]"
          << " | policy infer_ms=" << out.infer_ms
          << " fire_ready=" << (out.fire_ready ? 1 : 0)
          << " | cmd active=" << (cmd.control_active ? 1 : 0)
          << " fire=" << (cmd.fire ? 1 : 0) << " yaw=" << cmd.yaw_cmd_rad
          << " pitch=" << cmd.pitch_cmd_rad;
      if (cfg.runtime.comms.protocol_version == 2) {
        const real_comms::McuV2Status v2 = comms->get_latest_v2_status();
        oss << " | v2 ff_tx=" << (ff_valid ? 1 : 0)
            << " yaw_ff=" << yaw_rate_ff_rads
            << " mcu_ff=" << ((v2.status_flags & real_comms::kMcuStatusFfActive) ? 1 : 0)
            << " ack=" << v2.last_fire_ack_id
            << " shots=" << v2.shots_fired_count
            << " err=" << v2.error_code;
      }
      std::cout << oss.str() << std::endl;
      if (!warned_no_mcu && elapsed_s >= 3.0 && cs_now.rx_frames_ok == 0) {
        std::cout << "[WARN] no valid MCU frames after 3.0s (device="
                  << cfg.runtime.comms.device << " baud=" << cfg.runtime.comms.baudrate
                  << "); check serial connection/baud/device path" << std::endl;
        warned_no_mcu = true;
      }
      if (vision_input_enabled && !warned_no_vision && elapsed_s >= 3.0 &&
          vis.frame_seq == 0) {
        std::cout << "[WARN] no vision frames processed after 3.0s; check camera "
                     "connection or video input"
                  << std::endl;
        warned_no_vision = true;
      }
    }

    ++ticks;
    next_tick += std::chrono::nanoseconds(period_ns);
    const auto after = std::chrono::steady_clock::now();
    if (after > next_tick) {
      // Overrun tick: strictly skip catch-up instead of running dense ticks
      // that would fabricate 10 ms motion.
      ++loop_overrun_ticks;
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
  if (!comms->send_command(release)) {
    std::cerr << "[WARN] failed to send final release command\n";
  }

  if (rerun_img_thread.joinable()) {
    rerun_img_stop.store(true, std::memory_order_relaxed);
    rerun_img_thread.join();
  }
  if (video_thread.joinable()) {
    video_stop.store(true, std::memory_order_relaxed);
    video_thread.join();
  }
  blackbox.stop();
  vision.stop();
  if (rerun_active) {
    rerun_bridge.stop();
    rerun_active = false;
  }
  comms->stop();

  const real_telemetry::TelemetryStats ts = blackbox.get_stats();
  const real_comms::CommsStats cs = comms->get_stats();

  std::cout << "=== real_aim_app summary ===\n";
  std::cout << "mode: " << mode_label << "\n";
  std::cout << "ticks: " << ticks << "\n";
  std::cout << "policy: ready=1 hidden_reset_count=" << policy.hidden_reset_count() << "\n";
  std::cout << "fire: requests=" << fire_requests
            << " tx_ok=" << fire_tx_ok << " tx_fail=" << fire_tx_fail << "\n";
  std::cout << "blackbox: frames_recorded=" << ts.frames_recorded
            << " frames_written=" << ts.frames_written
            << " frames_dropped=" << ts.frames_dropped << " infer_ms_p50=" << std::fixed
            << std::setprecision(3) << ts.infer_ms_p50 << " infer_ms_p99=" << ts.infer_ms_p99
            << " infer_ms_max=" << ts.infer_ms_max << " file=" << blackbox.active_file_path()
            << "\n";
  std::cout << "comms: rx_frames_ok=" << cs.rx_frames_ok
            << " rx_eof_errors=" << cs.rx_eof_errors
            << " rx_crc_errors=" << cs.rx_crc_errors
            << " tx_frames_sent=" << cs.tx_frames_sent << " tx_errors=" << cs.tx_errors
            << " reconnect_count=" << cs.reconnect_count << "\n";
  std::cout << "vision: frames=" << last_vision_frame_seq
            << " target_valid=" << (last_vision_target_valid ? 1 : 0) << "\n";
  std::cout << "runtime: deadline_overruns=" << deadline_overruns
            << " loop_overrun_ticks=" << loop_overrun_ticks
            << " mode_switches=" << mode_switches << "\n";
  const real_telemetry::RerunBridgeStats rs = rerun_bridge.stats();
  std::cout << "rerun: frames_sent=" << rs.frames_sent
            << " images_sent=" << rs.images_sent
            << " dropped=" << rs.dropped_packets
            << " udp_packets=" << rs.udp_packets_sent
            << " send_errors=" << rs.send_errors << "\n";
  return 0;
}
