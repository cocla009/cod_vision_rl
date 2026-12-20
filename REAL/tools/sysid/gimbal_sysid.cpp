// Gimbal closed-loop system identification stimulus generator + full-rate logger.
//
// Safety-critical bench tool:
//   * 100 Hz fixed-rate TX waveform generator (cosine ramps, steps, sine sweeps)
//   * Full-rate RX logging of every MCU_TO_HOST payload (500~1000 Hz, no decimation)
//   * Pitch soft clamp / hard trip, aim_enabled gate, 50 ms RX watchdog, fire=0 forever
//   * Direction sign probe before excitation (unless --skip-probe)
//
// Coordinate convention (standard RobotState frame after SensorCalibrator):
//   +X forward, +Y left, +Z up; yaw +CCW (left), pitch +up.
// Raw MCU payload yaw_imu_rad / pitch_imu_rad are logged alongside the
// calibrated values so sign conventions are unambiguous in the CSVs.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "comms/protocol.hpp"
#include "comms/sensor_calibrator.hpp"
#include "comms/serial_transport.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

constexpr int kTxHz = 100;
constexpr int64_t kTxPeriodNs = 1'000'000'000LL / kTxHz;
constexpr double kTxDtS = 0.01;

constexpr int64_t kRxWatchdogMs = 50;
constexpr int64_t kRxWatchdogNs = kRxWatchdogMs * 1'000'000LL;
constexpr int kReleaseFrameCount = 5;
constexpr int64_t kReleaseIntervalNs = 10'000'000LL;

// Fixed physical safety envelope (standard frame: +pitch up).
// Hard limits may not be relaxed beyond 28.0 deg up / 24.0 deg down.
constexpr double kMaxPitchHardUpDeg = 28.0;
constexpr double kMaxPitchHardDownDeg = 24.0;
constexpr double kPitchPhysicalUpDeg = 28.0;
constexpr double kPitchPhysicalDownDeg = 24.0;
// Raw MPU/payload field sign on the real robot: up is negative, down positive.
constexpr double kRawPitchPhysicalUpDeg = -28.0;
constexpr double kRawPitchPhysicalDownDeg = 24.0;
constexpr double kRawPitchHardMinDeg = -28.0;
constexpr double kRawPitchHardMaxDeg = 24.0;
constexpr double kRawPitchSoftMinDeg = -28.0;
constexpr double kRawPitchSoftMaxDeg = 24.0;

constexpr double kMaxYawStepDeg = 30.0;
constexpr double kMaxPitchStepDeg = 20.0;

// Hard caps for host velocity feedforward (v2 only); never relaxed.
constexpr double kYawRateFfHardLimitRads = 3.0;
constexpr double kPitchRateFfHardLimitRads = 2.0;

constexpr float kProbePitchStepDeg = 2.0f;
constexpr float kProbeYawStepDeg = 3.0f;
constexpr int kProbeTicks = 60;  // 0.6 s

// Restricted low-amplitude high-frequency (HF) excitation defaults and hard caps.
// Used for safe modal identification of the ~10.9 Hz gimbal mechanical mode.
constexpr double kHfYawAmpDefaultDeg = 1.5;
constexpr double kHfPitchAmpDefaultDeg = 1.0;
constexpr double kHfYawAmpHardMaxDeg = 3.0;
constexpr double kHfPitchAmpHardMaxDeg = 2.0;
constexpr double kHfFStartDefaultHz = 3.0;
constexpr double kHfFEndDefaultHz = 22.0;
// 100 Hz TX sampling -> 50 Hz Nyquist; stay below half of that (25 Hz).
constexpr double kHfFEndHardMaxHz = 25.0;
constexpr double kHfDurationDefaultS = 8.0;
constexpr double kHfRingdownDefaultS = 2.0;
constexpr double kHfFadeDefaultS = 0.5;
constexpr int64_t kHfViolationHoldNs = 100'000'000LL;  // 100 ms continuous

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_stop_signal(int) {
  g_stop_requested = 1;
}

int64_t monotonic_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

double wrap_pi(double angle) {
  const double two_pi = 2.0 * kPi;
  double wrapped = std::fmod(angle + kPi, two_pi);
  if (wrapped < 0.0) wrapped += two_pi;
  return wrapped - kPi;
}

double clampd(double v, double lo, double hi) {
  return (v < lo) ? lo : ((v > hi) ? hi : v);
}

bool parse_double(const std::string& text, double& out) {
  try {
    std::size_t idx = 0;
    const double v = std::stod(text, &idx);
    if (idx != text.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
  } catch (...) {
    return false;
  }
}

std::string lower_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

std::string sanitize_tag(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (std::isalnum(uc) != 0 || c == '_' || c == '-') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  if (out.empty()) out = "run";
  return out;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    const unsigned char uc = static_cast<unsigned char>(c);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (uc < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(uc));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

std::string timestamp_string() {
  const std::time_t now = std::time(nullptr);
  std::tm tmv{};
  localtime_r(&now, &tmv);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tmv);
  return std::string(buf);
}

// -----------------------------------------------------------------------------
// CLI options
// -----------------------------------------------------------------------------
struct Options {
  std::string config_path = "REAL/configs/robot_calib.yaml";
  std::string device;
  bool device_set = false;
  std::string mode = "all";  // all | step | sine | baseline | hf
  bool enable_hf = false;    // append HF chirp/ringdown stages to --mode all
  int protocol = 0;          // 0 = from config; 1 (v1 legacy) | 2 (CRC16 v2)
  bool protocol_set = false;
  bool enable_ff = false;    // v2-only velocity feedforward injection
  std::string axis = "both"; // both | yaw | pitch
  // HF chirp parameters (hard clamps applied during validation).
  double hf_yaw_amp_deg = kHfYawAmpDefaultDeg;
  double hf_pitch_amp_deg = kHfPitchAmpDefaultDeg;
  double hf_f_start_hz = kHfFStartDefaultHz;
  double hf_f_end_hz = kHfFEndDefaultHz;
  double hf_duration_s = kHfDurationDefaultS;
  double hf_ringdown_s = kHfRingdownDefaultS;
  double pitch_up_max_deg = 28.0;     // standard frame +up soft clamp
  double pitch_down_max_deg = 24.0;   // standard frame -down soft clamp magnitude
  double pitch_hard_up_max_deg = kMaxPitchHardUpDeg;
  double pitch_hard_down_max_deg = kMaxPitchHardDownDeg;
  double pitch_center_deg = 0.0;
  std::string output_dir = "REAL/logs/sysid";
  std::string tag = "bench";
  bool dry_run = false;
  bool skip_probe = false;
  double chassis_tilt_max_deg = 0.0;  // <= 0 disables optional tilt guard
  bool show_help = false;
};

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " [options]\n"
      << "  --config <path>               robot_calib.yaml (default REAL/configs/robot_calib.yaml)\n"
      << "  --device <path>               serial device (default from config runtime.comms.device)\n"
      << "  --mode <all|step|sine|baseline|hf>  excitation set (default all)\n"
      << "                                hf = restricted low-amplitude HF log-chirp +\n"
      << "                                2 s ringdown for ~10.9 Hz modal ID\n"
      << "  --enable-hf                   append HF chirp/ringdown stages to --mode all\n"
      << "                                (off by default; default all stays ~75-90 s)\n"
      << "  --protocol <1|2>              MCU protocol version (default from config runtime.comms.protocol_version)\n"
      << "  --enable-ff                   v2 only: inject analytic velocity FF on sine/chirp stages\n"
      << "                                (off by default; steps/static/ringdown stay FF=0)\n"
      << "  --axis <both|yaw|pitch>       axis to excite (default both)\n"
      << "  --hf-yaw-amp-deg <deg>        HF chirp yaw amplitude (default 1.5, hard cap 3.0)\n"
      << "  --hf-pitch-amp-deg <deg>      HF chirp pitch amplitude (default 1.0, hard cap 2.0)\n"
      << "  --hf-f0-hz <hz>               HF log-chirp start frequency (default 3.0)\n"
      << "  --hf-f1-hz <hz>               HF log-chirp end frequency (default 22.0, max 25.0)\n"
      << "  --hf-duration-s <s>           HF chirp duration (default 8.0, 0.5 s fade in/out)\n"
      << "  --hf-ringdown-s <s>           post-chirp ringdown hold duration (default 2.0)\n"
      << "  --pitch-up-max-deg <deg>      standard-frame +pitch soft clamp (default 28.0, max 28.0)\n"
      << "  --pitch-down-max-deg <deg>    standard-frame -pitch soft clamp magnitude (default 24.0, max 24.0)\n"
      << "  --pitch-hard-up-max-deg <deg> hard trip +pitch limit (default/ceiling 28.0)\n"
      << "  --pitch-hard-down-max-deg <deg> hard trip -pitch magnitude (default/ceiling 24.0)\n"
      << "  --pitch-center-deg <deg>      pitch center angle, standard frame (default 0.0)\n"
      << "  --output-dir <dir>            output root (default REAL/logs/sysid)\n"
      << "  --tag <name>                  session tag (default bench)\n"
      << "  --dry-run                     RX only: print live angles/limits, never control_active=1\n"
      << "  --skip-probe                  skip automatic direction sign probe\n"
      << "  --chassis-tilt-max-deg <deg>  optional chassis tilt abort threshold (default 0=off)\n"
      << "  --help, -h                    show this help\n";
}

bool parse_args(int argc, char** argv, Options& opts) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](std::string& value) -> bool {
      if (i + 1 >= argc) {
        std::cerr << "[ERROR] " << arg << " requires a value\n";
        return false;
      }
      value = argv[++i];
      return true;
    };

    if (arg == "--config") {
      if (!need_value(opts.config_path)) return false;
    } else if (arg == "--device") {
      if (!need_value(opts.device)) return false;
      opts.device_set = true;
    } else if (arg == "--mode") {
      std::string val;
      if (!need_value(val)) return false;
      val = lower_ascii(val);
      if (val != "all" && val != "step" && val != "sine" &&
          val != "baseline" && val != "hf") {
        std::cerr << "[ERROR] invalid --mode: " << val
                  << " (expected all|step|sine|baseline|hf)\n";
        return false;
      }
      opts.mode = val;
    } else if (arg == "--enable-hf") {
      opts.enable_hf = true;
    } else if (arg == "--protocol") {
      std::string val;
      if (!need_value(val)) return false;
      if (val != "1" && val != "2") {
        std::cerr << "[ERROR] invalid --protocol: " << val << " (expected 1|2)\n";
        return false;
      }
      opts.protocol = (val == "2") ? 2 : 1;
      opts.protocol_set = true;
    } else if (arg == "--enable-ff") {
      opts.enable_ff = true;
    } else if (arg == "--hf-yaw-amp-deg") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.hf_yaw_amp_deg)) {
        std::cerr << "[ERROR] invalid --hf-yaw-amp-deg\n";
        return false;
      }
    } else if (arg == "--hf-pitch-amp-deg") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.hf_pitch_amp_deg)) {
        std::cerr << "[ERROR] invalid --hf-pitch-amp-deg\n";
        return false;
      }
    } else if (arg == "--hf-f0-hz") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.hf_f_start_hz)) {
        std::cerr << "[ERROR] invalid --hf-f0-hz\n";
        return false;
      }
    } else if (arg == "--hf-f1-hz") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.hf_f_end_hz)) {
        std::cerr << "[ERROR] invalid --hf-f1-hz\n";
        return false;
      }
    } else if (arg == "--hf-duration-s") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.hf_duration_s)) {
        std::cerr << "[ERROR] invalid --hf-duration-s\n";
        return false;
      }
    } else if (arg == "--hf-ringdown-s") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.hf_ringdown_s)) {
        std::cerr << "[ERROR] invalid --hf-ringdown-s\n";
        return false;
      }
    } else if (arg == "--axis") {
      std::string val;
      if (!need_value(val)) return false;
      val = lower_ascii(val);
      if (val != "both" && val != "yaw" && val != "pitch") {
        std::cerr << "[ERROR] invalid --axis: " << val << " (expected both|yaw|pitch)\n";
        return false;
      }
      opts.axis = val;
    } else if (arg == "--pitch-up-max-deg") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.pitch_up_max_deg)) {
        std::cerr << "[ERROR] invalid --pitch-up-max-deg\n";
        return false;
      }
    } else if (arg == "--pitch-down-max-deg") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.pitch_down_max_deg)) {
        std::cerr << "[ERROR] invalid --pitch-down-max-deg\n";
        return false;
      }
    } else if (arg == "--pitch-hard-up-max-deg") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.pitch_hard_up_max_deg)) {
        std::cerr << "[ERROR] invalid --pitch-hard-up-max-deg\n";
        return false;
      }
    } else if (arg == "--pitch-hard-down-max-deg") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.pitch_hard_down_max_deg)) {
        std::cerr << "[ERROR] invalid --pitch-hard-down-max-deg\n";
        return false;
      }
    } else if (arg == "--pitch-center-deg") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.pitch_center_deg)) {
        std::cerr << "[ERROR] invalid --pitch-center-deg\n";
        return false;
      }
    } else if (arg == "--output-dir") {
      if (!need_value(opts.output_dir)) return false;
    } else if (arg == "--tag") {
      if (!need_value(opts.tag)) return false;
    } else if (arg == "--dry-run") {
      opts.dry_run = true;
    } else if (arg == "--skip-probe") {
      opts.skip_probe = true;
    } else if (arg == "--chassis-tilt-max-deg") {
      std::string val;
      if (!need_value(val) || !parse_double(val, opts.chassis_tilt_max_deg)) {
        std::cerr << "[ERROR] invalid --chassis-tilt-max-deg\n";
        return false;
      }
    } else if (arg == "--help" || arg == "-h") {
      opts.show_help = true;
      return true;
    } else {
      std::cerr << "[ERROR] unknown argument: " << arg << "\n";
      return false;
    }
  }

  // Validate safety limits. Hard limits can be tightened but never relaxed.
  if (!(opts.pitch_up_max_deg > 0.0) || !(opts.pitch_down_max_deg > 0.0)) {
    std::cerr << "[ERROR] pitch soft limits must be > 0\n";
    return false;
  }
  if (!(opts.pitch_hard_up_max_deg > 0.0) ||
      opts.pitch_hard_up_max_deg > kMaxPitchHardUpDeg + 1e-9) {
    std::cerr << "[ERROR] --pitch-hard-up-max-deg must be in (0, "
              << kMaxPitchHardUpDeg << "] (physical safety ceiling)\n";
    return false;
  }
  if (!(opts.pitch_hard_down_max_deg > 0.0) ||
      opts.pitch_hard_down_max_deg > kMaxPitchHardDownDeg + 1e-9) {
    std::cerr << "[ERROR] --pitch-hard-down-max-deg must be in (0, "
              << kMaxPitchHardDownDeg << "] (physical safety ceiling)\n";
    return false;
  }
  if (opts.pitch_up_max_deg > opts.pitch_hard_up_max_deg + 1e-9) {
    std::cerr << "[ERROR] --pitch-up-max-deg (" << opts.pitch_up_max_deg
              << ") exceeds hard limit (" << opts.pitch_hard_up_max_deg << ")\n";
    return false;
  }
  if (opts.pitch_down_max_deg > opts.pitch_hard_down_max_deg + 1e-9) {
    std::cerr << "[ERROR] --pitch-down-max-deg (" << opts.pitch_down_max_deg
              << ") exceeds hard limit (" << opts.pitch_hard_down_max_deg << ")\n";
    return false;
  }
  if (opts.pitch_center_deg < -opts.pitch_down_max_deg - 1e-9 ||
      opts.pitch_center_deg > opts.pitch_up_max_deg + 1e-9) {
    std::cerr << "[ERROR] --pitch-center-deg " << opts.pitch_center_deg
              << " outside soft limits [" << -opts.pitch_down_max_deg << ", "
              << opts.pitch_up_max_deg << "]\n";
    return false;
  }
  if (opts.chassis_tilt_max_deg < 0.0) {
    std::cerr << "[ERROR] --chassis-tilt-max-deg must be >= 0\n";
    return false;
  }

  // HF excitation validation: amplitudes are hard-clamped to the restricted
  // low-amplitude envelope; frequency stays below half the 50 Hz Nyquist.
  if (!(opts.hf_yaw_amp_deg > 0.0) || !(opts.hf_pitch_amp_deg > 0.0)) {
    std::cerr << "[ERROR] HF chirp amplitudes must be > 0\n";
    return false;
  }
  if (opts.hf_yaw_amp_deg > kHfYawAmpHardMaxDeg + 1e-9) {
    std::cout << "[WARN] --hf-yaw-amp-deg " << opts.hf_yaw_amp_deg
              << " exceeds hard cap " << kHfYawAmpHardMaxDeg
              << " deg; clamped to cap\n";
    opts.hf_yaw_amp_deg = kHfYawAmpHardMaxDeg;
  }
  if (opts.hf_pitch_amp_deg > kHfPitchAmpHardMaxDeg + 1e-9) {
    std::cout << "[WARN] --hf-pitch-amp-deg " << opts.hf_pitch_amp_deg
              << " exceeds hard cap " << kHfPitchAmpHardMaxDeg
              << " deg; clamped to cap\n";
    opts.hf_pitch_amp_deg = kHfPitchAmpHardMaxDeg;
  }
  if (!(opts.hf_f_start_hz > 0.0) ||
      !(opts.hf_f_end_hz > opts.hf_f_start_hz)) {
    std::cerr << "[ERROR] HF chirp frequencies must satisfy 0 < --hf-f0-hz < "
                 "--hf-f1-hz\n";
    return false;
  }
  if (opts.hf_f_end_hz > kHfFEndHardMaxHz + 1e-9) {
    std::cerr << "[ERROR] --hf-f1-hz must be <= " << kHfFEndHardMaxHz
              << " Hz (below half of the 50 Hz Nyquist at 100 Hz sampling)\n";
    return false;
  }
  if (opts.hf_duration_s < 1.0) {
    std::cerr << "[ERROR] --hf-duration-s must be >= 1.0 s (0.5 s fades)\n";
    return false;
  }
  if (!(opts.hf_ringdown_s > 0.0)) {
    std::cerr << "[ERROR] --hf-ringdown-s must be > 0\n";
    return false;
  }
  return true;
}

// -----------------------------------------------------------------------------
// RX shared state / logging
// -----------------------------------------------------------------------------
struct RxRecord {
  int64_t t_rx_ns = 0;
  uint16_t seq = 0;
  uint8_t aim_enabled = 0;
  uint8_t imu_valid = 0;
  float yaw_imu_rad = 0.0f;
  float pitch_imu_rad = 0.0f;
  float raw_yaw_imu_rad = 0.0f;
  float raw_pitch_imu_rad = 0.0f;
  float chassis_pitch_tilt_rad = 0.0f;
  float gyro_x_rads = 0.0f;
  float gyro_y_rads = 0.0f;
  float gyro_z_rads = 0.0f;
  float yaw_enc_rad = 0.0f;
  float pitch_enc_rad = 0.0f;
};

constexpr const char* kRxCsvHeader =
    "t_rx_ns,seq_rx,aim_enabled,imu_valid,yaw_imu_rad,pitch_imu_rad,"
    "raw_yaw_imu_rad,raw_pitch_imu_rad,chassis_pitch_tilt_rad,"
    "gyro_x_rads,gyro_y_rads,gyro_z_rads,yaw_enc_rad,pitch_enc_rad\n";

class RxCsvLogger {
 public:
  struct Stats {
    uint64_t records = 0;
    int64_t first_ts_ns = 0;
    int64_t last_ts_ns = 0;
    bool write_error = false;
  };

  RxCsvLogger() = default;
  ~RxCsvLogger() { stop(); }
  RxCsvLogger(const RxCsvLogger&) = delete;
  RxCsvLogger& operator=(const RxCsvLogger&) = delete;

  bool open(const std::filesystem::path& path) {
    ofs_.open(path, std::ios::out | std::ios::trunc);
    if (!ofs_.is_open()) return false;
    ofs_ << kRxCsvHeader;
    if (!ofs_.good()) return false;
    thread_ = std::thread([this]() { run(); });
    return true;
  }

  void enqueue(const RxRecord& rec) {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push_back(rec);
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    if (ofs_.is_open()) {
      ofs_.flush();
      ofs_.close();
    }
  }

  Stats stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return stats_;
  }

 private:
  static void format_record(const RxRecord& r, char* line, std::size_t line_size) {
    std::snprintf(
        line, line_size,
        "%lld,%u,%u,%u,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
        static_cast<long long>(r.t_rx_ns), static_cast<unsigned>(r.seq),
        static_cast<unsigned>(r.aim_enabled), static_cast<unsigned>(r.imu_valid),
        static_cast<double>(r.yaw_imu_rad), static_cast<double>(r.pitch_imu_rad),
        static_cast<double>(r.raw_yaw_imu_rad), static_cast<double>(r.raw_pitch_imu_rad),
        static_cast<double>(r.chassis_pitch_tilt_rad), static_cast<double>(r.gyro_x_rads),
        static_cast<double>(r.gyro_y_rads), static_cast<double>(r.gyro_z_rads),
        static_cast<double>(r.yaw_enc_rad), static_cast<double>(r.pitch_enc_rad));
  }

  void run() {
    std::vector<RxRecord> batch;
    std::string out;
    out.reserve(64 * 1024);
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        if (queue_.empty() && !stopping_) {
          cv_.wait_for(lock, std::chrono::milliseconds(20));
        }
        if (queue_.empty()) {
          if (stopping_) break;
          continue;
        }
        batch.assign(queue_.begin(), queue_.end());
        queue_.clear();
      }

      out.clear();
      char line[512];
      for (const RxRecord& rec : batch) {
        format_record(rec, line, sizeof(line));
        out += line;
      }
      ofs_.write(out.data(), static_cast<std::streamsize>(out.size()));
      ofs_.flush();
      const bool err = !ofs_.good();
      {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        if (stats_.records == 0 && !batch.empty()) {
          stats_.first_ts_ns = batch.front().t_rx_ns;
        }
        if (!batch.empty()) stats_.last_ts_ns = batch.back().t_rx_ns;
        stats_.records += static_cast<uint64_t>(batch.size());
        if (err) stats_.write_error = true;
      }
      if (err) break;
    }
  }

  std::ofstream ofs_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<RxRecord> queue_;
  bool stopping_ = false;
  std::thread thread_;
  mutable std::mutex stats_mutex_;
  Stats stats_{};
};

struct SharedRxState {
  std::mutex mutex;
  real_aim::RobotState state{};
  real_comms::McuToHostPayload payload{};
  bool has_frame = false;
  bool payload_finite = true;
  bool state_finite = true;
  bool imu_valid = false;
  bool quat_valid = false;
  bool aim_enabled = false;
  bool link_broken = false;
  uint64_t frames_ok = 0;
  uint64_t eof_errors = 0;
  uint64_t crc_errors = 0;
  uint64_t seq_gaps = 0;
  uint64_t non_finite_events = 0;
  int64_t last_frame_ts_ns = 0;
  int64_t last_valid_ts_ns = 0;
  bool has_prev_seq = false;
  uint16_t prev_seq = 0;
  int protocol_version = 1;
  bool has_v2_status = false;
  uint32_t v2_mcu_ts_us = 0;
  uint16_t v2_status_flags = 0;
  uint16_t v2_last_fire_ack_id = 0;
  uint16_t v2_shots_fired_count = 0;
  uint16_t v2_error_code = 0;
};

struct RxSnapshot {
  real_aim::RobotState state{};
  real_comms::McuToHostPayload payload{};
  bool has_frame = false;
  bool payload_finite = true;
  bool state_finite = true;
  bool imu_valid = false;
  bool quat_valid = false;
  bool aim_enabled = false;
  bool link_broken = false;
  uint64_t frames_ok = 0;
  uint64_t eof_errors = 0;
  uint64_t crc_errors = 0;
  uint64_t seq_gaps = 0;
  uint64_t non_finite_events = 0;
  int64_t last_frame_ts_ns = 0;
  int64_t last_valid_ts_ns = 0;
  int protocol_version = 1;
  bool has_v2_status = false;
  uint32_t v2_mcu_ts_us = 0;
  uint16_t v2_status_flags = 0;
  uint16_t v2_last_fire_ack_id = 0;
  uint16_t v2_shots_fired_count = 0;
  uint16_t v2_error_code = 0;
};

RxSnapshot snapshot_rx(SharedRxState& shared) {
  std::lock_guard<std::mutex> lock(shared.mutex);
  RxSnapshot s;
  s.state = shared.state;
  s.payload = shared.payload;
  s.has_frame = shared.has_frame;
  s.payload_finite = shared.payload_finite;
  s.state_finite = shared.state_finite;
  s.imu_valid = shared.imu_valid;
  s.quat_valid = shared.quat_valid;
  s.aim_enabled = shared.aim_enabled;
  s.link_broken = shared.link_broken;
  s.frames_ok = shared.frames_ok;
  s.eof_errors = shared.eof_errors;
  s.crc_errors = shared.crc_errors;
  s.seq_gaps = shared.seq_gaps;
  s.non_finite_events = shared.non_finite_events;
  s.last_frame_ts_ns = shared.last_frame_ts_ns;
  s.last_valid_ts_ns = shared.last_valid_ts_ns;
  s.protocol_version = shared.protocol_version;
  s.has_v2_status = shared.has_v2_status;
  s.v2_mcu_ts_us = shared.v2_mcu_ts_us;
  s.v2_status_flags = shared.v2_status_flags;
  s.v2_last_fire_ack_id = shared.v2_last_fire_ack_id;
  s.v2_shots_fired_count = shared.v2_shots_fired_count;
  s.v2_error_code = shared.v2_error_code;
  return s;
}

bool payload_is_finite(const real_comms::McuToHostPayload& p) {
  for (float v : p.quat_wxyz) {
    if (!std::isfinite(v)) return false;
  }
  if (!std::isfinite(p.yaw_imu_rad) || !std::isfinite(p.pitch_imu_rad) ||
      !std::isfinite(p.chassis_pitch_tilt_rad)) {
    return false;
  }
  for (float v : p.gyro_raw_rads) {
    if (!std::isfinite(v)) return false;
  }
  for (float v : p.accel_raw_ms2) {
    if (!std::isfinite(v)) return false;
  }
  if (!std::isfinite(p.yaw_enc_raw_rad) || !std::isfinite(p.pitch_enc_raw_rad) ||
      !std::isfinite(p.v_prev_ms) || !std::isfinite(p.heat_remaining)) {
    return false;
  }
  return true;
}

bool state_key_finite(const real_aim::RobotState& s) {
  if (!std::isfinite(s.yaw_imu_rad) || !std::isfinite(s.pitch_imu_rad) ||
      !std::isfinite(s.chassis_pitch_tilt_rad) || !std::isfinite(s.yaw_enc_rad) ||
      !std::isfinite(s.pitch_enc_rad)) {
    return false;
  }
  for (float v : s.gyro_body_rads) {
    if (!std::isfinite(v)) return false;
  }
  for (float v : s.accel_sf_body_ms2) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

void rx_thread_main(real_comms::SerialTransport& transport,
                    const real_aim::CalibConfig& cfg, SharedRxState& shared,
                    RxCsvLogger& logger, std::atomic<bool>& rx_log_enabled,
                    std::atomic<bool>& rx_running, int protocol_version) {
  real_comms::StreamParser parser;
  parser.set_protocol_version(protocol_version);
  real_comms::SensorCalibrator calibrator(cfg);
  std::array<uint8_t, 1024> buffer{};

  while (rx_running.load(std::memory_order_acquire)) {
    const int n = transport.read_some(buffer.data(), buffer.size(), 10);
    if (n > 0) {
      parser.feed(buffer.data(), static_cast<std::size_t>(n));
      real_comms::McuToHostPayload payload{};
      real_comms::McuToHostPayloadV2 payload_v2{};
      while (real_comms::pop_payload_compat(parser, payload, &payload_v2)) {
        const int64_t ts = monotonic_now_ns();
        const bool pfin = payload_is_finite(payload);
        const real_aim::RobotState st = calibrator.calibrate(payload, ts);
        const bool sfin = state_key_finite(st);
        const bool quat = (payload.flags & real_comms::kFlagQuatValid) != 0u;
        const bool imu = (payload.flags & real_comms::kFlagImuValid) != 0u;
        const bool aim = (payload.flags & real_comms::kFlagAimEnabled) != 0u;
        {
          std::lock_guard<std::mutex> lock(shared.mutex);
          shared.payload = payload;
          shared.state = st;
          shared.has_frame = true;
          shared.payload_finite = pfin;
          shared.state_finite = sfin;
          shared.quat_valid = quat;
          shared.imu_valid = imu;
          shared.aim_enabled = aim;
          shared.frames_ok++;
          if (shared.has_prev_seq &&
              payload.seq != static_cast<uint16_t>(shared.prev_seq + 1)) {
            shared.seq_gaps++;
          }
          shared.prev_seq = payload.seq;
          shared.has_prev_seq = true;
          if (!pfin || !sfin) shared.non_finite_events++;
          shared.last_frame_ts_ns = ts;
          if (st.valid && pfin && sfin) shared.last_valid_ts_ns = ts;
          shared.eof_errors = parser.rx_eof_errors();
          shared.crc_errors = parser.rx_crc_errors();
          shared.protocol_version = protocol_version;
          if (protocol_version == 2) {
            shared.has_v2_status = true;
            shared.v2_mcu_ts_us = payload_v2.mcu_ts_us;
            shared.v2_status_flags = payload_v2.status_flags;
            shared.v2_last_fire_ack_id = payload_v2.last_fire_ack_id;
            shared.v2_shots_fired_count = payload_v2.shots_fired_count;
            shared.v2_error_code = payload_v2.error_code;
          }
        }

        if (rx_log_enabled.load(std::memory_order_relaxed)) {
          RxRecord rec;
          rec.t_rx_ns = ts;
          rec.seq = payload.seq;
          rec.aim_enabled = aim ? 1u : 0u;
          rec.imu_valid = imu ? 1u : 0u;
          rec.yaw_imu_rad = st.yaw_imu_rad;
          rec.pitch_imu_rad = st.pitch_imu_rad;
          rec.raw_yaw_imu_rad = payload.yaw_imu_rad;
          rec.raw_pitch_imu_rad = payload.pitch_imu_rad;
          rec.chassis_pitch_tilt_rad = st.chassis_pitch_tilt_rad;
          rec.gyro_x_rads = st.gyro_body_rads[0];
          rec.gyro_y_rads = st.gyro_body_rads[1];
          rec.gyro_z_rads = st.gyro_body_rads[2];
          rec.yaw_enc_rad = st.yaw_enc_rad;
          rec.pitch_enc_rad = st.pitch_enc_rad;
          logger.enqueue(rec);
        }
      }
    } else if (n == 0) {
      std::lock_guard<std::mutex> lock(shared.mutex);
      shared.eof_errors = parser.rx_eof_errors();
      shared.crc_errors = parser.rx_crc_errors();
    } else {
      std::lock_guard<std::mutex> lock(shared.mutex);
      shared.link_broken = true;
      shared.eof_errors = parser.rx_eof_errors();
      shared.crc_errors = parser.rx_crc_errors();
      break;
    }
  }
}

// -----------------------------------------------------------------------------
// TX helper: mirrors CommsManager::send_command transforms exactly.
// -----------------------------------------------------------------------------
class TxSender {
 public:
  TxSender(real_comms::SerialTransport& transport, const real_aim::CalibConfig& cfg,
           int protocol_version)
      : transport_(transport), cfg_(cfg), protocol_version_(protocol_version) {}

  // fire is unconditionally forced to 0.
  bool send(bool control_active, double yaw_cmd_rad, double pitch_cmd_rad,
            uint16_t* out_seq, double yaw_rate_ff_rads = 0.0,
            double pitch_rate_ff_rads = 0.0, bool ff_valid = false) {
    const auto& c = cfg_.runtime.comms;
    const double yaw_tx =
        wrap_pi(c.tx_yaw_sign * yaw_cmd_rad + c.tx_yaw_offset_rad);
    const double pitch_tx =
        c.tx_pitch_sign * pitch_cmd_rad + c.tx_pitch_offset_rad;
    if (protocol_version_ == 2) {
      real_comms::HostToMcuPayloadV2 payload{};
      payload.seq = tx_seq_++;
      payload.control_active = control_active ? 1u : 0u;
      payload.fire = 0u;
      payload.flags = (control_active && ff_valid) ? real_comms::kHostFlagFfValid : 0u;
      payload.reserved = 0u;
      payload.fire_req_id = 0u;
      payload.yaw_cmd_rad = static_cast<float>(yaw_tx);
      payload.pitch_cmd_rad = static_cast<float>(pitch_tx);
      // Rate FF gets sign transform only (no offset, no wrap), then hard clamp.
      const double yaw_ff_tx = clampd(c.tx_yaw_sign * yaw_rate_ff_rads,
                                      -kYawRateFfHardLimitRads,
                                      kYawRateFfHardLimitRads);
      const double pitch_ff_tx = clampd(c.tx_pitch_sign * pitch_rate_ff_rads,
                                        -kPitchRateFfHardLimitRads,
                                        kPitchRateFfHardLimitRads);
      payload.yaw_rate_ff_rads = static_cast<float>(yaw_ff_tx);
      payload.pitch_rate_ff_rads = static_cast<float>(pitch_ff_tx);
      payload.host_ts_us = static_cast<uint32_t>(
          static_cast<uint64_t>(monotonic_now_ns()) / 1000ull);
      if (out_seq != nullptr) *out_seq = payload.seq;
      const std::vector<uint8_t> frame = real_comms::encode_tx_frame_v2(payload);
      return transport_.write_all(frame.data(), frame.size());
    }
    real_comms::HostToMcuPayload payload{};
    payload.seq = tx_seq_++;
    payload.control_active = control_active ? 1u : 0u;
    payload.fire = 0u;
    payload.yaw_cmd_rad = static_cast<float>(yaw_tx);
    payload.pitch_cmd_rad = static_cast<float>(pitch_tx);
    payload.reserved = 0u;
    if (out_seq != nullptr) *out_seq = payload.seq;
    const std::vector<uint8_t> frame = real_comms::encode_tx_frame(payload);
    return transport_.write_all(frame.data(), frame.size());
  }

  void send_release_frames() {
    for (int i = 0; i < kReleaseFrameCount; ++i) {
      if (i > 0) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(kReleaseIntervalNs));
      }
      (void)send(false, 0.0, 0.0, nullptr);
    }
  }

 private:
  real_comms::SerialTransport& transport_;
  const real_aim::CalibConfig& cfg_;
  int protocol_version_ = 1;
  uint16_t tx_seq_ = 0;
};

// -----------------------------------------------------------------------------
// Safety limits + checks
// -----------------------------------------------------------------------------
struct SafetyLimits {
  double soft_min_deg = -24.0;
  double soft_max_deg = 28.0;
  double hard_min_deg = -24.0;
  double hard_max_deg = 28.0;
  double center_rad = 0.0;
  double chassis_tilt_max_deg = 0.0;
};

std::string check_control_safety(const RxSnapshot& snap, int64_t now_ns,
                                 const SafetyLimits& lim,
                                 uint64_t nonfinite_baseline) {
  if (snap.link_broken) return "serial_disconnected";
  if (snap.non_finite_events != nonfinite_baseline) {
    return "nan_or_inf_in_feedback";
  }
  if (!snap.has_frame || snap.last_valid_ts_ns == 0 ||
      (now_ns - snap.last_valid_ts_ns) > kRxWatchdogNs) {
    if (snap.has_frame && !snap.imu_valid) return "imu_valid_lost";
    if (snap.has_frame && (!snap.payload_finite || !snap.state_finite)) {
      return "nan_or_inf_in_feedback";
    }
    return "rx_watchdog_timeout_gt_50ms";
  }
  if (!snap.aim_enabled) return "aim_enabled_lost";
  if (!snap.state.valid) return "mcu_state_invalid";

  const double pitch_std_deg = static_cast<double>(snap.state.pitch_imu_rad) * kRadToDeg;
  const double pitch_raw_deg = static_cast<double>(snap.payload.pitch_imu_rad) * kRadToDeg;
  if (pitch_std_deg > lim.hard_max_deg + 1e-6) {
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "pitch_hard_limit_up_exceeded (std=%.2f deg > %.2f deg)",
                  pitch_std_deg, lim.hard_max_deg);
    return buf;
  }
  if (pitch_std_deg < lim.hard_min_deg - 1e-6) {
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "pitch_hard_limit_down_exceeded (std=%.2f deg < %.2f deg)",
                  pitch_std_deg, lim.hard_min_deg);
    return buf;
  }
  if (pitch_raw_deg > kRawPitchHardMaxDeg + 1e-6 ||
      pitch_raw_deg < kRawPitchHardMinDeg - 1e-6) {
    char buf[192];
    std::snprintf(buf, sizeof(buf),
                  "pitch_hard_limit_raw_exceeded (raw=%.2f deg outside [%.2f, %.2f] deg)",
                  pitch_raw_deg, kRawPitchHardMinDeg, kRawPitchHardMaxDeg);
    return buf;
  }
  if (lim.chassis_tilt_max_deg > 0.0) {
    const double tilt_deg =
        std::fabs(static_cast<double>(snap.state.chassis_pitch_tilt_rad)) * kRadToDeg;
    if (tilt_deg > lim.chassis_tilt_max_deg) {
      char buf[160];
      std::snprintf(buf, sizeof(buf),
                    "chassis_tilt_exceeded (%.2f deg > %.2f deg)", tilt_deg,
                    lim.chassis_tilt_max_deg);
      return buf;
    }
  }
  return std::string();
}

// -----------------------------------------------------------------------------
// Stage plan / waveform generation
// -----------------------------------------------------------------------------
enum class StageKind {
  Static,
  Steps,
  Sine,
  Chirp,
  StartupRamp,
  Probe,
  RampToCenter
};

struct SineSegment {
  double freq_hz = 1.0;
  double amp_deg = 5.0;
  int ticks = 100;
};

struct StageSpec {
  int id = 0;
  std::string name;
  std::string axis = "both";
  StageKind kind = StageKind::Static;
  int ticks = 0;
  std::vector<double> levels_deg;
  int ticks_per_level = 0;
  std::vector<SineSegment> sine_segments;
  // Log-chirp waveform parameters (StageKind::Chirp).
  double chirp_f0_hz = kHfFStartDefaultHz;
  double chirp_f1_hz = kHfFEndDefaultHz;
  double chirp_amp_deg = kHfYawAmpDefaultDeg;
  double chirp_fade_s = kHfFadeDefaultS;
  double probe_delta_deg = 0.0;
  int startup_ramp_ticks = 100;
  double startup_start_yaw_delta_rad = 0.0;
  double startup_start_pitch_delta_rad = 0.0;
  // When true no 1.2 s ramp_to_center is inserted before this stage (used so
  // the 2.0 s ringdown hold follows the chirp immediately).
  bool no_ramp_before = false;
};

StageSpec make_step_stage(int id, const std::string& name, const std::string& axis,
                          const std::vector<double>& levels_deg, int ticks_per_level,
                          const std::string& opts_log) {
  StageSpec s;
  s.id = id;
  s.name = name;
  s.axis = axis;
  s.kind = StageKind::Steps;
  s.ticks_per_level = ticks_per_level;
  const double max_amp = (axis == "yaw") ? kMaxYawStepDeg : kMaxPitchStepDeg;
  s.levels_deg = levels_deg;
  for (double& lv : s.levels_deg) {
    if (std::fabs(lv) > max_amp + 1e-9) {
      std::cout << "[WARN] stage " << name << ": step amplitude " << lv
                << " deg exceeds " << axis << " cap " << max_amp
                << " deg; clipped" << std::endl;
      lv = (lv > 0.0) ? max_amp : -max_amp;
    }
  }
  s.ticks = static_cast<int>(s.levels_deg.size()) * ticks_per_level;
  (void)opts_log;
  return s;
}

StageSpec make_sine_stage(int id, const std::string& name, const std::string& axis,
                          const std::vector<SineSegment>& segs) {
  StageSpec s;
  s.id = id;
  s.name = name;
  s.axis = axis;
  s.kind = StageKind::Sine;
  s.sine_segments = segs;
  s.ticks = 0;
  for (const SineSegment& seg : segs) s.ticks += seg.ticks;
  return s;
}

StageSpec make_helper_stage(int id, const std::string& name, const std::string& axis,
                            StageKind kind, int ticks) {
  StageSpec s;
  s.id = id;
  s.name = name;
  s.axis = axis;
  s.kind = kind;
  s.ticks = ticks;
  return s;
}

StageSpec make_chirp_stage(int id, const std::string& name, const std::string& axis,
                           const Options& opts) {
  StageSpec s;
  s.id = id;
  s.name = name;
  s.axis = axis;
  s.kind = StageKind::Chirp;
  s.chirp_f0_hz = opts.hf_f_start_hz;
  s.chirp_f1_hz = opts.hf_f_end_hz;
  const double amp_cap =
      (axis == "yaw") ? kHfYawAmpHardMaxDeg : kHfPitchAmpHardMaxDeg;
  double amp = (axis == "yaw") ? opts.hf_yaw_amp_deg : opts.hf_pitch_amp_deg;
  if (amp > amp_cap + 1e-9) {
    std::cout << "[WARN] HF stage " << name << ": amplitude " << amp
              << " deg exceeds hard cap " << amp_cap << " deg; clamped\n";
    amp = amp_cap;
  }
  s.chirp_amp_deg = amp;
  s.chirp_fade_s = kHfFadeDefaultS;
  s.ticks = std::max(1, static_cast<int>(
                             std::llround(opts.hf_duration_s / kTxDtS)));
  return s;
}

StageSpec make_ringdown_stage(int id, const std::string& name,
                              const std::string& axis, double ringdown_s) {
  StageSpec s = make_helper_stage(
      id, name, axis, StageKind::Static,
      std::max(1, static_cast<int>(std::llround(ringdown_s / kTxDtS))));
  s.no_ramp_before = true;
  return s;
}

constexpr int kIdStartupRamp = 90;
constexpr int kIdProbePitch = 91;
constexpr int kIdProbeYaw = 92;
constexpr int kIdRampToCenter = 93;

struct ProbeConfig {
  bool enable_pitch = false;
  bool enable_yaw = false;
};

std::vector<StageSpec> build_plan(const Options& opts, const ProbeConfig& probes,
                                  double startup_pitch_delta_rad) {
  const bool want_yaw = (opts.axis == "both" || opts.axis == "yaw");
  const bool want_pitch = (opts.axis == "both" || opts.axis == "pitch");

  std::vector<StageSpec> plan;

  StageSpec startup =
      make_helper_stage(kIdStartupRamp, "startup_ramp", "both",
                        StageKind::StartupRamp, 130);
  startup.startup_ramp_ticks = 100;  // 1.0 s cosine ramp + 0.3 s hold
  startup.startup_start_yaw_delta_rad = 0.0;
  startup.startup_start_pitch_delta_rad = startup_pitch_delta_rad;
  plan.push_back(startup);

  if (probes.enable_pitch) {
    StageSpec probe =
        make_helper_stage(kIdProbePitch, "probe_pitch", "pitch", StageKind::Probe,
                          kProbeTicks);
    probe.probe_delta_deg = kProbePitchStepDeg;
    plan.push_back(probe);
    plan.push_back(make_helper_stage(kIdRampToCenter, "ramp_to_center", "both",
                                     StageKind::RampToCenter, 120));
  }
  if (probes.enable_yaw) {
    StageSpec probe =
        make_helper_stage(kIdProbeYaw, "probe_yaw", "yaw", StageKind::Probe,
                          kProbeTicks);
    probe.probe_delta_deg = kProbeYawStepDeg;
    plan.push_back(probe);
    plan.push_back(make_helper_stage(kIdRampToCenter, "ramp_to_center", "both",
                                     StageKind::RampToCenter, 120));
  }

  std::vector<StageSpec> main_stages;
  main_stages.push_back(
      make_helper_stage(0, "static_baseline", "both", StageKind::Static, 300));

  const std::vector<double> small_levels = {0.0, 2.0, 0.0, -2.0, 0.0,
                                            5.0, 0.0, -5.0, 0.0};
  const std::vector<double> yaw_large_levels = {0.0, 15.0, 0.0, -15.0, 0.0,
                                                25.0, 0.0, -25.0, 0.0};
  const std::vector<double> pitch_large_levels = {0.0, 12.0, 0.0, -12.0, 0.0,
                                                  18.0, 0.0, -18.0, 0.0};

  const std::vector<SineSegment> yaw_sine = {
      {0.5, 10.0, 400}, {1.0, 10.0, 300}, {1.5, 8.0, 300},
      {2.0, 7.0, 300},  {2.5, 6.0, 250},  {3.0, 5.0, 250}};
  const std::vector<SineSegment> pitch_sine = {
      {0.5, 8.0, 400}, {1.0, 8.0, 300}, {2.0, 6.0, 300}, {3.0, 4.0, 250}};

  if (opts.mode == "all") {
    if (want_yaw) {
      main_stages.push_back(
          make_step_stage(1, "yaw_step_small", "yaw", small_levels, 120, ""));
      main_stages.push_back(
          make_step_stage(2, "yaw_step_large", "yaw", yaw_large_levels, 180, ""));
      main_stages.push_back(make_sine_stage(3, "yaw_sine_sweep", "yaw", yaw_sine));
    }
    if (want_pitch) {
      main_stages.push_back(
          make_step_stage(4, "pitch_step_small", "pitch", small_levels, 120, ""));
      main_stages.push_back(make_step_stage(5, "pitch_step_large", "pitch",
                                            pitch_large_levels, 180, ""));
      main_stages.push_back(
          make_sine_stage(6, "pitch_sine_sweep", "pitch", pitch_sine));
    }
  } else if (opts.mode == "step") {
    if (want_yaw) {
      main_stages.push_back(
          make_step_stage(1, "yaw_step_small", "yaw", small_levels, 120, ""));
      main_stages.push_back(
          make_step_stage(2, "yaw_step_large", "yaw", yaw_large_levels, 180, ""));
    }
    if (want_pitch) {
      main_stages.push_back(
          make_step_stage(4, "pitch_step_small", "pitch", small_levels, 120, ""));
      main_stages.push_back(make_step_stage(5, "pitch_step_large", "pitch",
                                            pitch_large_levels, 180, ""));
    }
  } else if (opts.mode == "sine") {
    if (want_yaw) {
      main_stages.push_back(make_sine_stage(3, "yaw_sine_sweep", "yaw", yaw_sine));
    }
    if (want_pitch) {
      main_stages.push_back(
          make_sine_stage(6, "pitch_sine_sweep", "pitch", pitch_sine));
    }
  }
  // mode == "baseline": only static_baseline

  // Restricted low-amplitude high-frequency (HF) modal-ID stages.
  // In --mode all these are opt-in via --enable-hf so the standard ~75-90 s
  // sequence is unchanged by default.
  const bool include_hf =
      (opts.mode == "hf") || (opts.mode == "all" && opts.enable_hf);
  if (include_hf) {
    if (want_yaw) {
      main_stages.push_back(
          make_chirp_stage(7, "yaw_hf_chirp", "yaw", opts));
      main_stages.push_back(make_ringdown_stage(
          8, "yaw_ringdown", "yaw", opts.hf_ringdown_s));
    }
    if (want_pitch) {
      main_stages.push_back(
          make_chirp_stage(9, "pitch_hf_chirp", "pitch", opts));
      main_stages.push_back(make_ringdown_stage(
          10, "pitch_ringdown", "pitch", opts.hf_ringdown_s));
    }
  }
  if (opts.enable_hf && !include_hf) {
    std::cout << "[WARN] --enable-hf only applies to --mode all; ignored for "
                 "--mode "
              << opts.mode << "\n";
  }

  for (std::size_t i = 0; i < main_stages.size(); ++i) {
    if (i > 0 && !main_stages[i].no_ramp_before) {
      plan.push_back(make_helper_stage(kIdRampToCenter, "ramp_to_center", "both",
                                       StageKind::RampToCenter, 120));
    }
    plan.push_back(main_stages[i]);
  }
  // Final return-to-center ramp.
  plan.push_back(make_helper_stage(kIdRampToCenter, "ramp_to_center", "both",
                                   StageKind::RampToCenter, 120));
  return plan;
}

void generate_waveform(const StageSpec& s, const SafetyLimits& lim,
                       double& cur_dy, double& cur_dp, std::vector<double>& dy,
                       std::vector<double>& dp, bool& pitch_clipped,
                       std::vector<double>& dy_ff, std::vector<double>& dp_ff) {
  dy.assign(static_cast<std::size_t>(s.ticks), 0.0);
  dp.assign(static_cast<std::size_t>(s.ticks), 0.0);
  // Analytic velocity feedforward (rad/s) is populated only for Sine and Chirp
  // stages; steps/static/ringdown/helpers stay at 0 (ff_valid=false).
  dy_ff.assign(static_cast<std::size_t>(s.ticks), 0.0);
  dp_ff.assign(static_cast<std::size_t>(s.ticks), 0.0);
  const int n = s.ticks;

  switch (s.kind) {
    case StageKind::Static:
      break;
    case StageKind::StartupRamp: {
      const int ramp_ticks = std::max(2, s.startup_ramp_ticks);
      for (int i = 0; i < n; ++i) {
        if (i < ramp_ticks) {
          const double frac = static_cast<double>(i) /
                              static_cast<double>(ramp_ticks - 1);
          const double blend = 0.5 * (1.0 - std::cos(kPi * frac));
          dy[static_cast<std::size_t>(i)] =
              s.startup_start_yaw_delta_rad * (1.0 - blend);
          dp[static_cast<std::size_t>(i)] =
              s.startup_start_pitch_delta_rad * (1.0 - blend);
        }
      }
      break;
    }
    case StageKind::RampToCenter: {
      const double start_dy = cur_dy;
      const double start_dp = cur_dp;
      const int denom = std::max(1, n - 1);
      for (int i = 0; i < n; ++i) {
        const double frac =
            static_cast<double>(i) / static_cast<double>(denom);
        const double blend = 0.5 * (1.0 - std::cos(kPi * frac));
        dy[static_cast<std::size_t>(i)] = start_dy * (1.0 - blend);
        dp[static_cast<std::size_t>(i)] = start_dp * (1.0 - blend);
      }
      break;
    }
    case StageKind::Steps: {
      if (s.ticks_per_level <= 0 || s.levels_deg.empty()) break;
      for (int i = 0; i < n; ++i) {
        std::size_t lvl = static_cast<std::size_t>(i / s.ticks_per_level);
        if (lvl >= s.levels_deg.size()) lvl = s.levels_deg.size() - 1;
        const double val = s.levels_deg[lvl] * kDegToRad;
        if (s.axis == "yaw") {
          dy[static_cast<std::size_t>(i)] = val;
        } else {
          dp[static_cast<std::size_t>(i)] = val;
        }
      }
      break;
    }
    case StageKind::Sine: {
      double phase = 0.0;
      int idx = 0;
      for (const SineSegment& seg : s.sine_segments) {
        const double amp_rad = seg.amp_deg * kDegToRad;
        const double dphase = 2.0 * kPi * seg.freq_hz * kTxDtS;
        for (int j = 0; j < seg.ticks && idx < n; ++j, ++idx) {
          const double val = amp_rad * std::sin(phase);
          // d/dt [A sin(2*pi*f*t)] = A * 2*pi*f * cos(2*pi*f*t)
          const double dval = amp_rad * 2.0 * kPi * seg.freq_hz * std::cos(phase);
          if (s.axis == "yaw") {
            dy[static_cast<std::size_t>(idx)] = val;
            dy_ff[static_cast<std::size_t>(idx)] = dval;
          } else {
            dp[static_cast<std::size_t>(idx)] = val;
            dp_ff[static_cast<std::size_t>(idx)] = dval;
          }
          phase += dphase;
          if (phase > 1.0e6) phase = std::fmod(phase, 2.0 * kPi);
        }
      }
      break;
    }
    case StageKind::Chirp: {
      // Low-amplitude logarithmic chirp with 0.5 s cosine fade-in/out window
      // to avoid exciting mechanical shock at stage boundaries.
      const double duration_s = static_cast<double>(n) * kTxDtS;
      const double f0 = s.chirp_f0_hz;
      const double f1 = s.chirp_f1_hz;
      const double amp_rad = s.chirp_amp_deg * kDegToRad;
      const double fade_s =
          std::min(s.chirp_fade_s, 0.5 * duration_s);
      const double log_ratio =
          (f1 > f0 + 1e-9) ? std::log(f1 / f0) : 0.0;
      for (int i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) * kTxDtS;
        double phase = 0.0;
        if (log_ratio > 0.0) {
          phase = 2.0 * kPi * f0 * duration_s / log_ratio *
                  (std::exp(t * log_ratio / duration_s) - 1.0);
        } else {
          phase = 2.0 * kPi * f0 * t;
        }
        double win = 1.0;
        double dwin_dt = 0.0;
        if (fade_s > 0.0) {
          if (t < fade_s) {
            win = 0.5 * (1.0 - std::cos(kPi * t / fade_s));
            dwin_dt = 0.5 * (kPi / fade_s) * std::sin(kPi * t / fade_s);
          } else if (t > duration_s - fade_s) {
            win = 0.5 *
                  (1.0 - std::cos(kPi * (duration_s - t) / fade_s));
            dwin_dt = -0.5 * (kPi / fade_s) *
                      std::sin(kPi * (duration_s - t) / fade_s);
          }
        }
        if (i == n - 1) {
          win = 0.0;
          dwin_dt = 0.0;
        }
        const double val = amp_rad * win * std::sin(phase);
        // Instantaneous frequency f_inst(t) = f0 * exp(t * log_ratio / duration).
        const double f_inst =
            (log_ratio > 0.0) ? f0 * std::exp(t * log_ratio / duration_s) : f0;
        // Product rule on A*win(t)*sin(phi(t)):
        //   d/dt = A * (dwin/dt * sin(phi) + win * 2*pi*f_inst(t) * cos(phi)).
        const double dval =
            amp_rad * (dwin_dt * std::sin(phase) +
                       win * 2.0 * kPi * f_inst * std::cos(phase));
        if (s.axis == "yaw") {
          dy[static_cast<std::size_t>(i)] = val;
          dy_ff[static_cast<std::size_t>(i)] = dval;
        } else {
          dp[static_cast<std::size_t>(i)] = val;
          dp_ff[static_cast<std::size_t>(i)] = dval;
        }
      }
      break;
    }
    case StageKind::Probe: {
      const double val = s.probe_delta_deg * kDegToRad;
      for (int i = 0; i < n; ++i) {
        if (s.axis == "yaw") {
          dy[static_cast<std::size_t>(i)] = val;
        } else {
          dp[static_cast<std::size_t>(i)] = val;
        }
      }
      break;
    }
  }

  // Soft clamp pitch command deltas around pitch_center.
  pitch_clipped = false;
  const double soft_min_rad = lim.soft_min_deg * kDegToRad;
  const double soft_max_rad = lim.soft_max_deg * kDegToRad;
  const double dp_min = soft_min_rad - lim.center_rad;
  const double dp_max = soft_max_rad - lim.center_rad;
  for (double& v : dp) {
    if (v < dp_min) {
      v = dp_min;
      pitch_clipped = true;
    } else if (v > dp_max) {
      v = dp_max;
      pitch_clipped = true;
    }
  }
}

// -----------------------------------------------------------------------------
// Dry run
// -----------------------------------------------------------------------------
int run_dry_run_impl(real_comms::SerialTransport& transport,
                     SharedRxState& shared, TxSender& tx, const Options& opts,
                     const SafetyLimits& lim) {
  std::cout << "=== gimbal_sysid dry-run ===\n";
  std::cout << "Pitch limits (standard frame, +up): soft [" << lim.soft_min_deg << ", "
            << lim.soft_max_deg << "] hard [" << lim.hard_min_deg << ", "
            << lim.hard_max_deg << "] deg\n";
  std::cout << "Pitch limits (raw MCU payload, up negative): physical ["
            << kRawPitchPhysicalUpDeg << ", " << kRawPitchPhysicalDownDeg
            << "] soft [" << kRawPitchSoftMinDeg << ", " << kRawPitchSoftMaxDeg
            << "] hard [" << kRawPitchHardMinDeg << ", " << kRawPitchHardMaxDeg
            << "] deg\n";
  std::cout << "Ctrl-C to exit. TX control_active=0 (release frames only), fire=0.\n";
  (void)opts;

  auto next_tick = std::chrono::steady_clock::now();
  int64_t next_print_ns = monotonic_now_ns();
  uint64_t prev_frames = 0;
  int64_t prev_print_ns = next_print_ns;
  bool warned_tx = false;
  bool warned_hard = false;
  bool warned_no_rx = false;
  const int64_t start_ns = monotonic_now_ns();

  while (g_stop_requested == 0) {
    RxSnapshot snap = snapshot_rx(shared);
    if (snap.link_broken) {
      std::cout << "[ERROR] serial read error / link broken\n";
      return 1;
    }

    if (!tx.send(false, 0.0, 0.0, nullptr) && !warned_tx) {
      std::cout << "[WARN] release frame write failed in dry-run\n";
      warned_tx = true;
    }

    const int64_t now_ns = monotonic_now_ns();
    if (now_ns >= next_print_ns) {
      const double dt_s =
          std::max(1e-3, static_cast<double>(now_ns - prev_print_ns) / 1e9);
      const double rx_hz =
          static_cast<double>(snap.frames_ok - prev_frames) / dt_s;
      prev_frames = snap.frames_ok;
      prev_print_ns = now_ns;
      next_print_ns = now_ns + 200'000'000LL;

      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2);
      oss << "[DRY-RUN] t=" << (static_cast<double>(now_ns - start_ns) / 1e9)
          << "s rx_hz=" << rx_hz << " frames=" << snap.frames_ok;
      if (!snap.has_frame) {
        oss << " | waiting for MCU frames...";
        if (!warned_no_rx &&
            static_cast<double>(now_ns - start_ns) / 1e9 > 3.0) {
          std::cout << "[WARN] no valid MCU frames after 3.0s\n";
          warned_no_rx = true;
        }
      } else {
        const double yaw_std = static_cast<double>(snap.state.yaw_imu_rad) * kRadToDeg;
        const double pitch_std =
            static_cast<double>(snap.state.pitch_imu_rad) * kRadToDeg;
        const double yaw_raw =
            static_cast<double>(snap.payload.yaw_imu_rad) * kRadToDeg;
        const double pitch_raw =
            static_cast<double>(snap.payload.pitch_imu_rad) * kRadToDeg;
        const double tilt = static_cast<double>(snap.state.chassis_pitch_tilt_rad) *
                            kRadToDeg;
        const double margin_up = lim.soft_max_deg - pitch_std;
        const double margin_down = pitch_std - lim.soft_min_deg;
        const bool std_hard_ok =
            pitch_std <= lim.hard_max_deg + 1e-6 &&
            pitch_std >= lim.hard_min_deg - 1e-6;
        const bool raw_hard_ok =
            pitch_raw <= kRawPitchHardMaxDeg + 1e-6 &&
            pitch_raw >= kRawPitchHardMinDeg - 1e-6;
        const bool soft_ok = margin_up >= -1e-6 && margin_down >= -1e-6;
        oss << " | std yaw=" << yaw_std << " pitch=" << pitch_std
            << " deg raw yaw=" << yaw_raw << " pitch=" << pitch_raw << " deg"
            << " | pitch margin(up=" << margin_up << " down=" << margin_down
            << ") soft=" << (soft_ok ? "OK" : "OUT")
            << " hard=" << ((std_hard_ok && raw_hard_ok) ? "OK" : "TRIP")
            << " | tilt=" << tilt << " deg"
            << " | flags aim=" << (snap.aim_enabled ? 1 : 0)
            << " imu=" << (snap.imu_valid ? 1 : 0)
            << " quat=" << (snap.quat_valid ? 1 : 0)
            << " | proto=" << snap.protocol_version
            << " eof_err=" << snap.eof_errors << " crc_err=" << snap.crc_errors
            << " seq_gaps=" << snap.seq_gaps
            << " nonfinite=" << snap.non_finite_events;
        if (snap.protocol_version == 2) {
          oss << " | v2 status=" << snap.v2_status_flags
              << " err=" << snap.v2_error_code;
        }
        if (!(std_hard_ok && raw_hard_ok) && !warned_hard) {
          std::cout << "[WARN] pitch outside hard trip range in dry-run!\n";
          warned_hard = true;
        }
      }
      std::cout << oss.str() << std::endl;
    }

    next_tick += std::chrono::nanoseconds(kTxPeriodNs);
    const auto after = std::chrono::steady_clock::now();
    if (after > next_tick + std::chrono::nanoseconds(kTxPeriodNs)) {
      next_tick = after;
    }
    std::this_thread::sleep_until(next_tick);
  }

  (void)transport;
  tx.send_release_frames();
  std::cout << "=== gimbal_sysid dry-run summary ===\n";
  std::cout << "interrupted by signal; frames_ok=" << snapshot_rx(shared).frames_ok
            << " control_active never set\n";
  return 0;
}

// -----------------------------------------------------------------------------
// Wait for valid frame + aim_enabled gate
// -----------------------------------------------------------------------------
int wait_for_ready(SharedRxState& shared, TxSender& tx) {
  std::cout << "[INFO] waiting for valid RX frame with imu_valid=1 and aim_enabled=1 "
               "(flip remote into aim-enabled gear; Ctrl-C to abort)...\n";
  auto next_tick = std::chrono::steady_clock::now();
  int64_t next_status_ns = monotonic_now_ns() + 1'000'000'000LL;
  while (g_stop_requested == 0) {
    RxSnapshot snap = snapshot_rx(shared);
    if (snap.link_broken) {
      std::cout << "[ERROR] serial read error / link broken while waiting\n";
      return 1;
    }
    if (snap.has_frame && snap.state.valid && snap.payload_finite &&
        snap.state_finite && snap.aim_enabled) {
      std::cout << "[INFO] MCU ready: rx_frames=" << snap.frames_ok
                << " aim_enabled=1 imu_valid=1\n";
      return 0;
    }
    (void)tx.send(false, 0.0, 0.0, nullptr);

    const int64_t now_ns = monotonic_now_ns();
    if (now_ns >= next_status_ns) {
      next_status_ns = now_ns + 1'000'000'000LL;
      std::cout << "[WAIT] frames=" << snap.frames_ok
                << " imu_valid=" << (snap.imu_valid ? 1 : 0)
                << " aim_enabled=" << (snap.aim_enabled ? 1 : 0)
                << " state_valid=" << (snap.state.valid ? 1 : 0)
                << " nonfinite=" << snap.non_finite_events << std::endl;
    }

    next_tick += std::chrono::nanoseconds(kTxPeriodNs);
    const auto after = std::chrono::steady_clock::now();
    if (after > next_tick + std::chrono::nanoseconds(kTxPeriodNs)) {
      next_tick = after;
    }
    std::this_thread::sleep_until(next_tick);
  }
  std::cout << "[INFO] interrupted while waiting for MCU readiness\n";
  return 130;
}

// -----------------------------------------------------------------------------
// Recent state history for sign probes
// -----------------------------------------------------------------------------
struct AngleSample {
  int64_t ts_ns = 0;
  double yaw = 0.0;
  double pitch = 0.0;
};

bool compute_angle_window(const std::deque<AngleSample>& samples, int64_t from_ns,
                          int64_t to_ns, double& yaw_out, double& pitch_out,
                          int& count_out) {
  count_out = 0;
  double yaw_ref = 0.0;
  double yaw_sum = 0.0;
  double pitch_sum = 0.0;
  for (const AngleSample& s : samples) {
    if (s.ts_ns < from_ns || s.ts_ns > to_ns) continue;
    if (count_out == 0) yaw_ref = s.yaw;
    yaw_sum += wrap_pi(s.yaw - yaw_ref);
    pitch_sum += s.pitch;
    ++count_out;
  }
  if (count_out == 0) return false;
  yaw_out = wrap_pi(yaw_ref + yaw_sum / static_cast<double>(count_out));
  pitch_out = pitch_sum / static_cast<double>(count_out);
  return true;
}

// -----------------------------------------------------------------------------
// Failure diagnosis helper
// -----------------------------------------------------------------------------
void print_open_fail_diagnosis(const std::string& device, int baud) {
  errno = 0;
  const int fd = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  const int err = (fd < 0) ? errno : 0;
  if (fd >= 0) ::close(fd);
  std::cout << "[ERROR] failed to open serial device " << device << " @ " << baud
            << " baud";
  if (fd < 0) {
    std::cout << ": errno=" << err << " (" << std::strerror(err) << ")";
  }
  std::cout << "\n";
  if (fd < 0 && err == ENOENT) {
    std::cout << "  [HINT] device node missing; check cable and ls /dev/ttyACM* "
                 "/dev/ttyUSB*\n";
  } else if (fd < 0 && (err == EACCES || err == EPERM)) {
    std::cout << "  [HINT] permission denied; add user to dialout group or check "
                 "permissions\n";
  } else if (fd < 0 && err == EBUSY) {
    std::cout << "  [HINT] device busy; another process may hold it\n";
  }
}

struct ExecutedStage {
  int stage_id = 0;
  std::string stage_name;
  std::string axis;
  int64_t t_start_ns = 0;
  int64_t t_end_ns = 0;
};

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
    std::cerr << "[ERROR] failed to load config " << opts.config_path << ": "
              << e.what() << "\n";
    return 2;
  }

  const int protocol_version =
      opts.protocol_set
          ? opts.protocol
          : ((cfg.runtime.comms.protocol_version == 2) ? 2 : 1);
  const bool enable_ff = opts.enable_ff && (protocol_version == 2);
  if (opts.enable_ff && protocol_version != 2) {
    std::cout << "[WARN] --enable-ff is only effective with protocol v2; "
                 "disabled for protocol v"
              << protocol_version << "\n";
  }

  const std::string device =
      opts.device_set ? opts.device : cfg.runtime.comms.device;
  const int baud = cfg.runtime.comms.baudrate;

  SafetyLimits lim;
  lim.soft_min_deg = -opts.pitch_down_max_deg;
  lim.soft_max_deg = opts.pitch_up_max_deg;
  lim.hard_min_deg = -opts.pitch_hard_down_max_deg;
  lim.hard_max_deg = opts.pitch_hard_up_max_deg;
  lim.center_rad = opts.pitch_center_deg * kDegToRad;
  lim.chassis_tilt_max_deg = opts.chassis_tilt_max_deg;

  const bool want_yaw = (opts.axis == "both" || opts.axis == "yaw");
  const bool want_pitch = (opts.axis == "both" || opts.axis == "pitch");
  ProbeConfig probes;
  if (!opts.skip_probe && opts.mode != "baseline") {
    probes.enable_pitch = want_pitch;
    probes.enable_yaw = want_yaw;
  }

  // Pre-flight check: a +2 deg pitch probe must fit inside the soft clamp.
  if (probes.enable_pitch) {
    const double probe_target = opts.pitch_center_deg + kProbePitchStepDeg;
    if (probe_target > lim.soft_max_deg + 1e-9 ||
        probe_target < lim.soft_min_deg - 1e-9) {
      std::cerr << "[ERROR] +" << kProbePitchStepDeg
                << " deg pitch probe from center " << opts.pitch_center_deg
                << " deg exceeds soft limits [" << lim.soft_min_deg << ", "
                << lim.soft_max_deg << "] deg; lower center or use --skip-probe\n";
      return 2;
    }
  }

  real_comms::SerialTransport transport(device, baud);
  if (!transport.open()) {
    print_open_fail_diagnosis(device, baud);
    return 1;
  }

  std::signal(SIGINT, handle_stop_signal);
  std::signal(SIGTERM, handle_stop_signal);
  g_stop_requested = 0;

  SharedRxState shared;
  shared.protocol_version = protocol_version;
  RxCsvLogger rx_logger;
  std::atomic<bool> rx_log_enabled{false};
  std::atomic<bool> rx_running{true};
  std::thread rx_thread([&]() {
    rx_thread_main(transport, cfg, shared, rx_logger, rx_log_enabled, rx_running,
                   protocol_version);
  });

  TxSender tx(transport, cfg, protocol_version);

  auto stop_rx_thread = [&]() {
    rx_running.store(false, std::memory_order_release);
    if (rx_thread.joinable()) rx_thread.join();
  };

  if (opts.dry_run) {
    const int rc = run_dry_run_impl(transport, shared, tx, opts, lim);
    stop_rx_thread();
    transport.close();
    return rc;
  }

  // Wait for MCU readiness (no control takeover yet).
  const int wait_rc = wait_for_ready(shared, tx);
  if (wait_rc != 0) {
    tx.send_release_frames();
    stop_rx_thread();
    transport.close();
    return wait_rc;
  }

  const RxSnapshot ready_snap = snapshot_rx(shared);
  const double yaw_center_rad = static_cast<double>(ready_snap.state.yaw_imu_rad);
  const double pitch_center_rad = lim.center_rad;
  const double soft_min_rad = lim.soft_min_deg * kDegToRad;
  const double soft_max_rad = lim.soft_max_deg * kDegToRad;
  const double pitch_start_cmd =
      clampd(static_cast<double>(ready_snap.state.pitch_imu_rad), soft_min_rad, soft_max_rad);
  const double startup_pitch_delta_rad = pitch_start_cmd - pitch_center_rad;
  const uint64_t nonfinite_baseline = ready_snap.non_finite_events;

  const std::vector<StageSpec> plan = build_plan(opts, probes, startup_pitch_delta_rad);

  // Create output directory and files.
  const std::string tag = sanitize_tag(opts.tag);
  const std::filesystem::path run_dir =
      std::filesystem::path(opts.output_dir) /
      ("sysid_" + tag + "_" + timestamp_string());
  std::error_code ec;
  std::filesystem::create_directories(run_dir, ec);
  if (ec) {
    std::cerr << "[ERROR] failed to create output directory " << run_dir.string()
              << ": " << ec.message() << "\n";
    tx.send_release_frames();
    stop_rx_thread();
    transport.close();
    return 1;
  }

  std::ofstream tx_ofs(run_dir / "tx_cmd.csv", std::ios::out | std::ios::trunc);
  if (!tx_ofs.is_open()) {
    std::cerr << "[ERROR] failed to open tx_cmd.csv in " << run_dir.string() << "\n";
    tx.send_release_frames();
    stop_rx_thread();
    transport.close();
    return 1;
  }
  tx_ofs << "t_tx_ns,seq_tx,stage_id,stage_name,axis,control_active,"
            "yaw_cmd_rad,pitch_cmd_rad,delta_yaw_cmd_rad,delta_pitch_cmd_rad,"
            "yaw_rate_ff_rads,pitch_rate_ff_rads,ff_valid\n";
  if (!tx_ofs.good() ||
      !rx_logger.open(run_dir / "rx_feedback.csv")) {
    std::cerr << "[ERROR] failed to open output CSV files in " << run_dir.string()
              << "\n";
    rx_logger.stop();
    tx_ofs.close();
    tx.send_release_frames();
    stop_rx_thread();
    transport.close();
    return 1;
  }

  std::cout << "=== gimbal_sysid ===\n";
  std::cout << "config: " << opts.config_path << " device: " << device
            << " baud: " << baud << "\n";
  std::cout << "mode: " << opts.mode << " axis: " << opts.axis
            << " protocol: " << protocol_version
            << " enable_ff: " << (enable_ff ? 1 : 0)
            << " output_dir: " << run_dir.string() << "\n";
  std::cout << std::fixed << std::setprecision(2)
            << "pitch center=" << opts.pitch_center_deg << " deg soft=["
            << lim.soft_min_deg << ", " << lim.soft_max_deg << "] hard=["
            << lim.hard_min_deg << ", " << lim.hard_max_deg << "] deg (std frame)\n"
            << "tx signs: tx_yaw_sign=" << cfg.runtime.comms.tx_yaw_sign
            << " tx_pitch_sign=" << cfg.runtime.comms.tx_pitch_sign
            << " | probes: pitch=" << (probes.enable_pitch ? 1 : 0)
            << " yaw=" << (probes.enable_yaw ? 1 : 0) << "\n"
            << "yaw_center=" << yaw_center_rad * kRadToDeg << " deg pitch_center="
            << pitch_center_rad * kRadToDeg << " deg\n";
  std::cout << std::defaultfloat << std::setprecision(9);
  std::cout.flush();

  std::vector<ExecutedStage> executed;
  std::deque<AngleSample> recent;
  double cur_dy = 0.0;
  double cur_dp = 0.0;
  bool aborted = false;
  std::string abort_reason;
  int exit_code = 0;
  uint64_t tx_logged = 0;
  bool first_tx_logged = false;

  auto next_tick = std::chrono::steady_clock::now();
  int64_t auto_log_flush_counter = 0;

  for (std::size_t si = 0; si < plan.size() && !aborted; ++si) {
    const StageSpec& stage = plan[si];
    std::vector<double> dy;
    std::vector<double> dp;
    std::vector<double> dy_ff;
    std::vector<double> dp_ff;
    bool pitch_clipped = false;
    generate_waveform(stage, lim, cur_dy, cur_dp, dy, dp, pitch_clipped, dy_ff,
                      dp_ff);
    if (pitch_clipped) {
      std::cout << "[WARN] stage " << stage.name
                << ": pitch command clipped to soft limits [" << lim.soft_min_deg
                << ", " << lim.soft_max_deg << "] deg\n";
    }

    const int64_t stage_start_ns = monotonic_now_ns();
    double probe_base_yaw = 0.0;
    double probe_base_pitch = 0.0;
    int probe_base_count = 0;
    if (stage.kind == StageKind::Probe) {
      (void)compute_angle_window(recent, stage_start_ns - 150'000'000LL,
                                 stage_start_ns + 1'000'000LL, probe_base_yaw,
                                 probe_base_pitch, probe_base_count);
      if (probe_base_count < 3) {
        aborted = true;
        abort_reason = "probe_baseline_not_available";
        exit_code = 1;
        break;
      }
    }

    executed.push_back(
        ExecutedStage{stage.id, stage.name, stage.axis, stage_start_ns,
                      stage_start_ns});
    const std::size_t exec_index = executed.size() - 1;

    if (stage.kind == StageKind::Chirp) {
      std::cout << "[INFO] HF chirp " << stage.name
                << ": axis=" << stage.axis
                << " amp=+/-" << stage.chirp_amp_deg << " deg f="
                << stage.chirp_f0_hz << "->" << stage.chirp_f1_hz
                << " Hz duration="
                << (static_cast<double>(stage.ticks) * kTxDtS)
                << " s fade=" << stage.chirp_fade_s << " s" << std::endl;
    }
    int64_t hf_violation_start_ns = 0;

    for (int i = 0; i < stage.ticks; ++i) {
      if (g_stop_requested != 0) {
        aborted = true;
        abort_reason = "user_interrupt (SIGINT/SIGTERM)";
        exit_code = 130;
        break;
      }

      const int64_t now_ns = monotonic_now_ns();
      const RxSnapshot snap = snapshot_rx(shared);
      const std::string why =
          check_control_safety(snap, now_ns, lim, nonfinite_baseline);
      if (!why.empty()) {
        aborted = true;
        abort_reason = why;
        exit_code = 1;
        break;
      }

      // HF chirp runtime protection: monitor measured angle deviation and
      // angular rate. If abnormal amplitude growth persists > 100 ms, or any
      // hard limit is touched (pitch hard trip handled above), stop at once
      // and send 5 release frames (control_active=0, fire=0).
      if (stage.kind == StageKind::Chirp && snap.has_frame &&
          snap.state.valid && snap.state_finite && snap.payload_finite) {
        const double amp_deg = stage.chirp_amp_deg;
        double delta_meas_deg = 0.0;
        double gyro_axis_rads = 0.0;
        if (stage.axis == "yaw") {
          delta_meas_deg =
              wrap_pi(static_cast<double>(snap.state.yaw_imu_rad) -
                      yaw_center_rad) *
              kRadToDeg;
          gyro_axis_rads = static_cast<double>(snap.state.gyro_body_rads[2]);
        } else {
          delta_meas_deg =
              (static_cast<double>(snap.state.pitch_imu_rad) - pitch_center_rad) *
              kRadToDeg;
          gyro_axis_rads = static_cast<double>(snap.state.gyro_body_rads[1]);
        }
        const double angle_thresh_deg = 4.0 * amp_deg + 3.0;
        const double ref_peak_rate_rads =
            2.0 * kPi * stage.chirp_f1_hz * (amp_deg * kDegToRad);
        const double gyro_thresh_rads = 4.0 * ref_peak_rate_rads + 2.0;
        const bool abnormal =
            std::fabs(delta_meas_deg) > angle_thresh_deg ||
            std::fabs(gyro_axis_rads) > gyro_thresh_rads;
        if (abnormal) {
          if (hf_violation_start_ns == 0) {
            hf_violation_start_ns = now_ns;
          } else if (now_ns - hf_violation_start_ns > kHfViolationHoldNs) {
            std::ostringstream oss;
            oss << "hf_abnormal_amplitude_growth (axis=" << stage.axis
                << " delta_meas=" << delta_meas_deg << " deg limit="
                << angle_thresh_deg << " deg gyro=" << gyro_axis_rads
                << " rad/s limit=" << gyro_thresh_rads
                << " rad/s sustained>100ms)";
            std::cout << "[ERROR] " << oss.str() << std::endl;
            aborted = true;
            abort_reason = oss.str();
            exit_code = 1;
            tx.send_release_frames();
            break;
          }
        } else {
          hf_violation_start_ns = 0;
        }
      }

      const double pitch_cmd =
          clampd(pitch_center_rad + dp[static_cast<std::size_t>(i)], soft_min_rad,
                 soft_max_rad);
      const double yaw_cmd =
          wrap_pi(yaw_center_rad + dy[static_cast<std::size_t>(i)]);
      const int64_t t_tx_ns = monotonic_now_ns();
      if (!first_tx_logged) {
        rx_log_enabled.store(true, std::memory_order_relaxed);
        first_tx_logged = true;
      }
      const bool ff_stage =
          (stage.kind == StageKind::Sine || stage.kind == StageKind::Chirp);
      const bool ff_valid = enable_ff && ff_stage;
      const double yaw_rate_ff =
          ff_valid ? dy_ff[static_cast<std::size_t>(i)] : 0.0;
      const double pitch_rate_ff =
          ff_valid ? dp_ff[static_cast<std::size_t>(i)] : 0.0;
      uint16_t seq_tx = 0;
      if (!tx.send(true, yaw_cmd, pitch_cmd, &seq_tx, yaw_rate_ff, pitch_rate_ff,
                   ff_valid)) {
        aborted = true;
        abort_reason = "tx_write_failed";
        exit_code = 1;
        break;
      }

      char line[512];
      std::snprintf(
          line, sizeof(line), "%lld,%u,%d,%s,%s,1,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%d\n",
          static_cast<long long>(t_tx_ns), static_cast<unsigned>(seq_tx), stage.id,
          stage.name.c_str(), stage.axis.c_str(), yaw_cmd, pitch_cmd,
          dy[static_cast<std::size_t>(i)], pitch_cmd - pitch_center_rad,
          yaw_rate_ff, pitch_rate_ff, ff_valid ? 1 : 0);
      tx_ofs << line;
      ++tx_logged;
      if (++auto_log_flush_counter >= 100) {
        auto_log_flush_counter = 0;
        tx_ofs.flush();
      }

      if (snap.has_frame && snap.payload_finite && snap.state_finite &&
          snap.state.valid) {
        recent.push_back(AngleSample{now_ns, snap.state.yaw_imu_rad,
                                     snap.state.pitch_imu_rad});
        while (recent.size() > 300) recent.pop_front();
        while (!recent.empty() && (now_ns - recent.front().ts_ns) > 1'500'000'000LL) {
          recent.pop_front();
        }
      }

      next_tick += std::chrono::nanoseconds(kTxPeriodNs);
      const auto after = std::chrono::steady_clock::now();
      if (after > next_tick + std::chrono::nanoseconds(kTxPeriodNs)) {
        next_tick = after;
      }
      std::this_thread::sleep_until(next_tick);
    }

    const int64_t stage_end_ns = monotonic_now_ns();
    executed[exec_index].t_end_ns = stage_end_ns;
    if (aborted) break;

    if (!dy.empty()) cur_dy = dy.back();
    if (!dp.empty()) cur_dp = dp.back();

    if (stage.kind == StageKind::Probe) {
      double end_yaw = 0.0;
      double end_pitch = 0.0;
      int end_count = 0;
      const bool ok_win =
          compute_angle_window(recent, stage_end_ns - 160'000'000LL,
                               stage_end_ns + 1'000'000LL, end_yaw, end_pitch,
                               end_count);
      if (!ok_win || end_count < 3) {
        aborted = true;
        abort_reason = "probe_end_window_not_available";
        exit_code = 1;
        break;
      }
      double delta_deg = 0.0;
      if (stage.axis == "pitch") {
        delta_deg = (end_pitch - probe_base_pitch) * kRadToDeg;
      } else {
        delta_deg = wrap_pi(end_yaw - probe_base_yaw) * kRadToDeg;
      }
      const double upper = (stage.axis == "pitch") ? 5.0 : 8.0;
      const double cmd_deg = stage.probe_delta_deg;
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(2);
      if (!(delta_deg > 0.5 && delta_deg < upper)) {
        oss << "[ERROR] sign probe " << stage.axis << " FAILED: command +"
            << cmd_deg << " deg produced measured delta " << delta_deg
            << " deg (expected 0.5 ~ " << upper << " deg)";
        if (delta_deg <= 0.5) {
          oss << "; check tx_" << stage.axis
              << "_sign / sensor calibration / actuator enable";
        } else {
          oss << "; excessive or wrong motion, check tx_" << stage.axis
              << "_sign and mechanical limits";
        }
        std::cout << oss.str() << std::endl;
        aborted = true;
        abort_reason = "probe_" + stage.axis + "_failed (measured " +
                       std::to_string(delta_deg) + " deg)";
        exit_code = 1;
        break;
      }
      oss << "[INFO] sign probe " << stage.axis << " PASS: command +" << cmd_deg
          << " deg, measured " << delta_deg << " deg";
      std::cout << oss.str() << std::endl;
    }
  }

  if (!aborted) {
    std::cout << "[INFO] all stages completed (" << plan.size() << " stages)\n";
  } else {
    std::cout << "[ERROR] aborted: " << abort_reason << "\n";
  }

  // Safety release: at least 5 frames control_active=0, fire=0 at 10 ms spacing.
  rx_log_enabled.store(false, std::memory_order_relaxed);
  tx.send_release_frames();

  stop_rx_thread();
  rx_logger.stop();
  tx_ofs.flush();
  tx_ofs.close();

  const RxSnapshot final_snap = snapshot_rx(shared);
  const RxCsvLogger::Stats rx_stats = rx_logger.stats();
  double rx_hz_measured = 0.0;
  if (rx_stats.records > 1 && rx_stats.last_ts_ns > rx_stats.first_ts_ns) {
    rx_hz_measured =
        static_cast<double>(rx_stats.records - 1) /
        (static_cast<double>(rx_stats.last_ts_ns - rx_stats.first_ts_ns) / 1e9);
  }

  // Write meta.json.
  {
    std::ofstream meta_ofs(run_dir / "meta.json", std::ios::out | std::ios::trunc);
    if (!meta_ofs.is_open()) {
      std::cerr << "[ERROR] failed to write meta.json in " << run_dir.string()
                << "\n";
      transport.close();
      return 1;
    }
    meta_ofs << std::setprecision(9);
    meta_ofs << "{\n";
    meta_ofs << "  \"config_path\": \"" << json_escape(opts.config_path) << "\",\n";
    meta_ofs << "  \"device\": \"" << json_escape(device) << "\",\n";
    meta_ofs << "  \"baudrate\": " << baud << ",\n";
    meta_ofs << "  \"tx_hz\": " << kTxHz << ",\n";
    meta_ofs << "  \"protocol_version\": " << protocol_version << ",\n";
    meta_ofs << "  \"enable_ff\": " << (enable_ff ? "true" : "false") << ",\n";
    meta_ofs << "  \"mode\": \"" << json_escape(opts.mode) << "\",\n";
    meta_ofs << "  \"axis\": \"" << json_escape(opts.axis) << "\",\n";
    meta_ofs << "  \"tag\": \"" << json_escape(opts.tag) << "\",\n";
    meta_ofs << "  \"enable_hf\": " << (opts.enable_hf ? "true" : "false")
             << ",\n";
    meta_ofs << "  \"hf_yaw_amp_deg\": " << opts.hf_yaw_amp_deg << ",\n";
    meta_ofs << "  \"hf_pitch_amp_deg\": " << opts.hf_pitch_amp_deg << ",\n";
    meta_ofs << "  \"hf_f0_hz\": " << opts.hf_f_start_hz << ",\n";
    meta_ofs << "  \"hf_f1_hz\": " << opts.hf_f_end_hz << ",\n";
    meta_ofs << "  \"hf_duration_s\": " << opts.hf_duration_s << ",\n";
    meta_ofs << "  \"hf_ringdown_s\": " << opts.hf_ringdown_s << ",\n";
    meta_ofs << "  \"yaw_center_rad\": " << yaw_center_rad << ",\n";
    meta_ofs << "  \"pitch_center_rad\": " << pitch_center_rad << ",\n";
    meta_ofs << "  \"pitch_center_deg\": " << opts.pitch_center_deg << ",\n";
    meta_ofs << "  \"pitch_soft_min_deg\": " << lim.soft_min_deg << ",\n";
    meta_ofs << "  \"pitch_soft_max_deg\": " << lim.soft_max_deg << ",\n";
    meta_ofs << "  \"pitch_hard_min_deg\": " << lim.hard_min_deg << ",\n";
    meta_ofs << "  \"pitch_hard_max_deg\": " << lim.hard_max_deg << ",\n";
    meta_ofs << "  \"pitch_frame\": \"standard (+up)\",\n";
    meta_ofs << "  \"tx_yaw_sign\": " << cfg.runtime.comms.tx_yaw_sign << ",\n";
    meta_ofs << "  \"tx_pitch_sign\": " << cfg.runtime.comms.tx_pitch_sign << ",\n";
    meta_ofs << "  \"rx_hz_measured\": " << rx_hz_measured << ",\n";
    meta_ofs << "  \"tx_frames_logged\": " << tx_logged << ",\n";
    meta_ofs << "  \"rx_frames_logged\": " << rx_stats.records << ",\n";
    meta_ofs << "  \"rx_frames_total\": " << final_snap.frames_ok << ",\n";
    meta_ofs << "  \"rx_eof_errors\": " << final_snap.eof_errors << ",\n";
    meta_ofs << "  \"rx_crc_errors\": " << final_snap.crc_errors << ",\n";
    meta_ofs << "  \"v2_status_valid\": "
             << (final_snap.has_v2_status ? "true" : "false") << ",\n";
    meta_ofs << "  \"v2_status_flags\": " << final_snap.v2_status_flags << ",\n";
    meta_ofs << "  \"v2_error_code\": " << final_snap.v2_error_code << ",\n";
    meta_ofs << "  \"v2_mcu_ts_us\": " << final_snap.v2_mcu_ts_us << ",\n";
    meta_ofs << "  \"v2_last_fire_ack_id\": " << final_snap.v2_last_fire_ack_id
             << ",\n";
    meta_ofs << "  \"v2_shots_fired_count\": " << final_snap.v2_shots_fired_count
             << ",\n";
    meta_ofs << "  \"rx_seq_gaps\": " << final_snap.seq_gaps << ",\n";
    meta_ofs << "  \"non_finite_events\": " << final_snap.non_finite_events << ",\n";
    meta_ofs << "  \"aborted\": " << (aborted ? "true" : "false") << ",\n";
    meta_ofs << "  \"abort_reason\": \"" << json_escape(abort_reason) << "\",\n";
    meta_ofs << "  \"stages\": [\n";
    for (std::size_t i = 0; i < executed.size(); ++i) {
      const ExecutedStage& s = executed[i];
      meta_ofs << "    {\"stage_id\": " << s.stage_id << ", \"stage_name\": \""
               << json_escape(s.stage_name) << "\", \"axis\": \""
               << json_escape(s.axis) << "\", \"t_start_ns\": " << s.t_start_ns
               << ", \"t_end_ns\": " << s.t_end_ns << "}";
      if (i + 1 < executed.size()) meta_ofs << ",";
      meta_ofs << "\n";
    }
    meta_ofs << "  ]\n";
    meta_ofs << "}\n";
    meta_ofs.flush();
    if (!meta_ofs.good()) {
      std::cerr << "[ERROR] failed while writing meta.json\n";
      transport.close();
      return 1;
    }
  }

  transport.close();

  const double elapsed_s =
      executed.empty()
          ? 0.0
          : static_cast<double>(executed.back().t_end_ns - executed.front().t_start_ns) /
                1e9;
  std::cout << "=== gimbal_sysid summary ===\n";
  std::cout << "output_dir: " << run_dir.string() << "\n";
  std::cout << "aborted: " << (aborted ? 1 : 0)
            << " reason: " << (abort_reason.empty() ? "(none)" : abort_reason)
            << "\n";
  std::cout << "elapsed_s: " << std::fixed << std::setprecision(2) << elapsed_s
            << " stages: " << executed.size() << " tx_frames: " << tx_logged
            << " rx_frames_logged: " << rx_stats.records
            << " rx_hz: " << rx_hz_measured << "\n";
  std::cout << "protocol: " << protocol_version
            << " enable_ff: " << (enable_ff ? 1 : 0) << "\n";
  std::cout << "rx_total: " << final_snap.frames_ok
            << " eof_errors: " << final_snap.eof_errors
            << " crc_errors: " << final_snap.crc_errors
            << " seq_gaps: " << final_snap.seq_gaps
            << " nonfinite: " << final_snap.non_finite_events;
  if (protocol_version == 2) {
    std::cout << " v2_status_valid: " << (final_snap.has_v2_status ? 1 : 0)
              << " v2_status_flags: " << final_snap.v2_status_flags
              << " v2_error_code: " << final_snap.v2_error_code;
  }
  std::cout << " write_error: " << (rx_stats.write_error ? 1 : 0) << "\n";
  return exit_code;
}
