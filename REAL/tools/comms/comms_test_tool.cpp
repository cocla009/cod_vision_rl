#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <termios.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "common/calib_config.hpp"
#include "comms/protocol.hpp"
#include "comms/serial_transport.hpp"
#include "comms/transport.hpp"

namespace {

using real_aim::CalibConfig;
using real_comms::ByteTransport;
using real_comms::HostToMcuPayload;
using real_comms::McuToHostPayload;
using real_comms::SerialTransport;
using real_comms::StreamParser;

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;

enum class TxPattern { Ones, Zeros, RawOnes, None };
enum class OfflineFault { None, Silence, NoSof, BadEof };

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_stop_signal(int) {
  g_stop_requested = 1;
}

struct Options {
  std::string config_path = "configs/robot_calib.yaml";
  std::string device;
  bool device_set = false;
  int baud = 0;
  bool baud_set = false;
  TxPattern tx_pattern = TxPattern::Ones;
  double tx_hz = 50.0;
  int tx_active = -1;
  int tx_fire = -1;
  double tx_yaw = 0.0;
  double tx_pitch = 0.0;
  bool tx_yaw_set = false;
  bool tx_pitch_set = false;
  double tx_yaw_ff = 0.0;
  double tx_pitch_ff = 0.0;
  bool tx_yaw_ff_set = false;
  bool tx_pitch_ff_set = false;
  int tx_ff_valid = -1;
  int protocol = 0;  // 0 = from config; 1 (v1 legacy) | 2 (CRC16 v2)
  bool protocol_set = false;
  double print_hz = 10.0;
  bool raw_hex = false;
  double duration_s = 0.0;
  bool offline_demo = false;
  OfflineFault offline_fault = OfflineFault::None;
};

struct TxExpectation {
  TxPattern pattern = TxPattern::Ones;
  uint8_t control_active = 1;
  uint8_t fire = 1;
  float yaw_cmd_rad = 1.0f;
  float pitch_cmd_rad = 1.0f;
  uint32_t reserved = 0x01010101u;
  bool ff_valid = false;
  float yaw_rate_ff_rads = 0.0f;
  float pitch_rate_ff_rads = 0.0f;
};

struct RuntimeState {
  uint64_t rx_bytes_total = 0;
  uint64_t sof_hits = 0;
  uint64_t tx_ok = 0;
  uint64_t tx_errors = 0;
  uint64_t seq_gap_count = 0;
  uint64_t non_finite_count = 0;
  bool has_prev_seq = false;
  uint16_t prev_seq = 0;
  bool have_latest_payload = false;
  McuToHostPayload latest_payload{};
  bool have_latest_v2 = false;
  real_comms::McuToHostPayloadV2 latest_v2{};
  std::vector<uint8_t> latest_tx_frame;
  std::vector<uint8_t> rx_recent_sample;
  std::vector<uint8_t> rx_first_sample;
  uint64_t diag_prints = 0;
  std::string last_diag_label;
};

const char* pattern_name(TxPattern p) {
  switch (p) {
    case TxPattern::Ones:
      return "ones";
    case TxPattern::Zeros:
      return "zeros";
    case TxPattern::RawOnes:
      return "raw-ones";
    case TxPattern::None:
      return "none";
  }
  return "unknown";
}

const char* fault_name(OfflineFault f) {
  switch (f) {
    case OfflineFault::None:
      return "none";
    case OfflineFault::Silence:
      return "silence";
    case OfflineFault::NoSof:
      return "no-sof";
    case OfflineFault::BadEof:
      return "bad-eof";
  }
  return "unknown";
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

bool parse_int(const std::string& text, int& out) {
  try {
    std::size_t idx = 0;
    const int v = std::stoi(text, &idx);
    if (idx != text.size()) return false;
    out = v;
    return true;
  } catch (...) {
    return false;
  }
}

bool parse_pattern(const std::string& text, TxPattern& out) {
  if (text == "ones") {
    out = TxPattern::Ones;
  } else if (text == "zeros") {
    out = TxPattern::Zeros;
  } else if (text == "raw-ones") {
    out = TxPattern::RawOnes;
  } else if (text == "none") {
    out = TxPattern::None;
  } else {
    return false;
  }
  return true;
}

bool parse_fault(const std::string& text, OfflineFault& out) {
  if (text == "none") {
    out = OfflineFault::None;
  } else if (text == "silence") {
    out = OfflineFault::Silence;
  } else if (text == "no-sof") {
    out = OfflineFault::NoSof;
  } else if (text == "bad-eof") {
    out = OfflineFault::BadEof;
  } else {
    return false;
  }
  return true;
}

void print_usage() {
  std::cout
      << "Usage: comms_test_tool --config <path> [--device <path>] [--baud <int>]\n"
      << "                       [--tx-pattern <ones|zeros|raw-ones|none>] [--tx-hz 50.0]\n"
      << "                       [--tx-active <0|1>] [--tx-fire <0|1>]\n"
      << "                       [--tx-yaw <rad>] [--tx-pitch <rad>]\n"
      << "                       [--protocol <1|2>]\n"
      << "                       [--tx-yaw-ff <rads>] [--tx-pitch-ff <rads>]\n"
      << "                       [--tx-ff-valid <0|1>]\n"
      << "                       [--print-hz 10.0] [--raw-hex] [--duration-s 0.0]\n"
      << "                       [--offline-demo]\n"
      << "                       [--offline-fault <none|silence|no-sof|bad-eof>]\n";
}

bool parse_options(int argc, char** argv, Options& opts) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const char* name, std::string& value) -> bool {
      if (i + 1 >= argc) {
        std::cout << "[ERROR] " << name << " requires a value\n";
        return false;
      }
      value = argv[++i];
      return true;
    };

    if (arg == "--config") {
      if (!need_value("--config", opts.config_path)) return false;
    } else if (arg == "--device") {
      if (!need_value("--device", opts.device)) return false;
      opts.device_set = true;
    } else if (arg == "--baud") {
      std::string val;
      if (!need_value("--baud", val)) return false;
      if (!parse_int(val, opts.baud)) {
        std::cout << "[ERROR] invalid --baud value: " << val << "\n";
        return false;
      }
      opts.baud_set = true;
    } else if (arg == "--tx-pattern") {
      std::string val;
      if (!need_value("--tx-pattern", val)) return false;
      if (!parse_pattern(val, opts.tx_pattern)) {
        std::cout << "[ERROR] invalid --tx-pattern value: " << val << "\n";
        return false;
      }
    } else if (arg == "--tx-hz") {
      std::string val;
      if (!need_value("--tx-hz", val)) return false;
      if (!parse_double(val, opts.tx_hz)) {
        std::cout << "[ERROR] invalid --tx-hz value: " << val << "\n";
        return false;
      }
    } else if (arg == "--tx-active" || arg == "--tx-fire") {
      std::string val;
      if (!need_value(arg.c_str(), val)) return false;
      int iv = -1;
      if (!parse_int(val, iv) || (iv != 0 && iv != 1)) {
        std::cout << "[ERROR] " << arg << " must be 0 or 1\n";
        return false;
      }
      if (arg == "--tx-active") {
        opts.tx_active = iv;
      } else {
        opts.tx_fire = iv;
      }
    } else if (arg == "--tx-yaw") {
      std::string val;
      if (!need_value("--tx-yaw", val)) return false;
      if (!parse_double(val, opts.tx_yaw)) {
        std::cout << "[ERROR] invalid --tx-yaw value: " << val << "\n";
        return false;
      }
      opts.tx_yaw_set = true;
    } else if (arg == "--tx-pitch") {
      std::string val;
      if (!need_value("--tx-pitch", val)) return false;
      if (!parse_double(val, opts.tx_pitch)) {
        std::cout << "[ERROR] invalid --tx-pitch value: " << val << "\n";
        return false;
      }
      opts.tx_pitch_set = true;
    } else if (arg == "--protocol") {
      std::string val;
      if (!need_value("--protocol", val)) return false;
      if (val != "1" && val != "2") {
        std::cout << "[ERROR] invalid --protocol value: " << val << " (expected 1|2)\n";
        return false;
      }
      opts.protocol = (val == "2") ? 2 : 1;
      opts.protocol_set = true;
    } else if (arg == "--tx-yaw-ff") {
      std::string val;
      if (!need_value("--tx-yaw-ff", val)) return false;
      if (!parse_double(val, opts.tx_yaw_ff)) {
        std::cout << "[ERROR] invalid --tx-yaw-ff value: " << val << "\n";
        return false;
      }
      opts.tx_yaw_ff_set = true;
    } else if (arg == "--tx-pitch-ff") {
      std::string val;
      if (!need_value("--tx-pitch-ff", val)) return false;
      if (!parse_double(val, opts.tx_pitch_ff)) {
        std::cout << "[ERROR] invalid --tx-pitch-ff value: " << val << "\n";
        return false;
      }
      opts.tx_pitch_ff_set = true;
    } else if (arg == "--tx-ff-valid") {
      std::string val;
      if (!need_value("--tx-ff-valid", val)) return false;
      int iv = -1;
      if (!parse_int(val, iv) || (iv != 0 && iv != 1)) {
        std::cout << "[ERROR] --tx-ff-valid must be 0 or 1\n";
        return false;
      }
      opts.tx_ff_valid = iv;
    } else if (arg == "--print-hz") {
      std::string val;
      if (!need_value("--print-hz", val)) return false;
      if (!parse_double(val, opts.print_hz)) {
        std::cout << "[ERROR] invalid --print-hz value: " << val << "\n";
        return false;
      }
    } else if (arg == "--raw-hex") {
      opts.raw_hex = true;
    } else if (arg == "--duration-s") {
      std::string val;
      if (!need_value("--duration-s", val)) return false;
      if (!parse_double(val, opts.duration_s)) {
        std::cout << "[ERROR] invalid --duration-s value: " << val << "\n";
        return false;
      }
    } else if (arg == "--offline-demo") {
      opts.offline_demo = true;
    } else if (arg == "--offline-fault") {
      std::string val;
      if (!need_value("--offline-fault", val)) return false;
      if (!parse_fault(val, opts.offline_fault)) {
        std::cout << "[ERROR] invalid --offline-fault value: " << val << "\n";
        return false;
      }
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return false;
    } else {
      std::cout << "[ERROR] unknown argument: " << arg << "\n";
      return false;
    }
  }

  if (!(opts.tx_hz > 0.0)) {
    std::cout << "[ERROR] --tx-hz must be > 0\n";
    return false;
  }
  if (opts.duration_s < 0.0) {
    std::cout << "[ERROR] --duration-s must be >= 0\n";
    return false;
  }
  return true;
}

bool supported_baud(int baud) {
  switch (baud) {
    case 9600:
    case 19200:
    case 38400:
    case 57600:
    case 115200:
    case 230400:
#ifdef B460800
    case 460800:
#endif
#ifdef B500000
    case 500000:
#endif
#ifdef B921600
    case 921600:
#endif
#ifdef B1000000
    case 1000000:
#endif
      return true;
    default:
      return false;
  }
}

int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void print_open_fail_diagnosis(const std::string& device, int baud) {
  errno = 0;
  const int fd = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
  const int err = (fd < 0) ? errno : 0;
  if (fd >= 0) {
    ::close(fd);
    std::cout << "[DIAG][OPEN_FAIL] SerialTransport::open() failed for " << device << " @ "
              << baud << " baud, but raw ::open() unexpectedly succeeded (termios setup "
              << "failed); check device driver and permissions\n";
    return;
  }

  std::cout << "[DIAG][OPEN_FAIL] failed to open " << device << " @ " << baud
            << " baud: errno=" << err << " (" << std::strerror(err) << ")\n";
  if (err == ENOENT) {
    std::cout << "  [HINT] device node does not exist. Check the USB cable and run: "
              << "ls /dev/ttyACM* /dev/ttyUSB*\n";
  } else if (err == EACCES || err == EPERM) {
    std::cout << "  [HINT] permission denied. Run: sudo usermod -aG dialout $USER "
              << "(then log out and log back in), or check device permissions.\n";
  } else if (err == EBUSY) {
    std::cout << "  [HINT] device is busy / already in use. Check with: lsof " << device
              << " or fuser " << device << "\n";
  } else {
    std::cout << "  [HINT] open failed: " << std::strerror(err) << "\n";
  }
}

McuToHostPayload make_offline_rx_payload(uint16_t seq) {
  McuToHostPayload p{};
  p.seq = seq;
  p.enemy_color = 1;  // BLUE
  p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid |
            real_comms::kFlagQuatValid;
  p.quat_wxyz[0] = 1.0f;
  p.quat_wxyz[1] = 0.0f;
  p.quat_wxyz[2] = 0.0f;
  p.quat_wxyz[3] = 0.0f;
  p.yaw_imu_rad = 0.125f;
  p.pitch_imu_rad = 0.045f;
  p.chassis_pitch_tilt_rad = 0.010f;
  p.gyro_raw_rads[0] = 0.010f;
  p.gyro_raw_rads[1] = -0.020f;
  p.gyro_raw_rads[2] = 0.030f;
  p.accel_raw_ms2[0] = 0.0f;
  p.accel_raw_ms2[1] = 0.0f;
  p.accel_raw_ms2[2] = 9.81f;
  p.yaw_enc_raw_rad = 0.120f;
  p.pitch_enc_raw_rad = -0.050f;
  p.v_prev_ms = 24.5f;
  p.heat_remaining = 100.0f;
  return p;
}

real_comms::McuToHostPayloadV2 make_offline_rx_payload_v2(uint16_t seq) {
  const McuToHostPayload p = make_offline_rx_payload(seq);
  real_comms::McuToHostPayloadV2 v2{};
  std::memcpy(&v2, &p, sizeof(p));
  v2.mcu_ts_us = static_cast<uint32_t>(seq) * 1000u;
  v2.status_flags = real_comms::kMcuStatusFrictionReady |
                    real_comms::kMcuStatusFeederReady |
                    real_comms::kMcuStatusFfActive;
  v2.last_fire_ack_id = seq;
  v2.shots_fired_count = 3;
  v2.error_code = 0;
  return v2;
}

class OfflineDemoTransport final : public ByteTransport {
 public:
  OfflineDemoTransport(OfflineFault fault, int protocol_version)
      : fault_(fault), protocol_version_(protocol_version) {}

  bool open() override {
    open_ = true;
    return true;
  }

  void close() override { open_ = false; }

  bool is_open() const override { return open_; }

  int read_some(uint8_t* buffer, std::size_t max_len, int /*timeout_ms*/) override {
    if (!open_ || buffer == nullptr || max_len == 0) return -1;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (fault_ == OfflineFault::Silence) return 0;
    if (pending_.empty()) generate_chunk();
    if (pending_.empty()) return 0;
    const std::size_t n = std::min(max_len, pending_.size());
    for (std::size_t i = 0; i < n; ++i) {
      buffer[i] = pending_[i];
    }
    pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(n));
    return static_cast<int>(n);
  }

  bool write_all(const uint8_t* data, std::size_t len) override {
    if (!open_ || (data == nullptr && len > 0)) return false;
    if (len > 0) tx_bytes_.insert(tx_bytes_.end(), data, data + len);
    ++write_calls_;
    return true;
  }

  bool verify_tx(const TxExpectation& exp, std::string& message) const {
    if (exp.pattern == TxPattern::None) {
      if (write_calls_ != 0 || !tx_bytes_.empty()) {
        message = "unexpected TX bytes in none mode";
        return false;
      }
      message = "no TX expected and none sent";
      return true;
    }
    if (write_calls_ == 0 || tx_bytes_.empty()) {
      message = "no TX frames recorded";
      return false;
    }
    const std::size_t frame_size =
        (protocol_version_ == 2) ? real_comms::kHostToMcuFrameV2Size
                                 : real_comms::kHostToMcuFrameSize;
    if (exp.pattern == TxPattern::RawOnes) {
      if (tx_bytes_.size() % frame_size != 0 ||
          write_calls_ != tx_bytes_.size() / frame_size) {
        message = "raw-ones TX size is not a multiple of " +
                  std::to_string(frame_size) + " bytes";
        return false;
      }
      for (std::size_t i = 0; i < tx_bytes_.size(); ++i) {
        if (tx_bytes_[i] != 0x01) {
          message = "raw-ones TX contains a byte != 0x01 at offset " + std::to_string(i);
          return false;
        }
      }
      message = "raw " + std::to_string(frame_size) + "-byte frames all 0x01";
      return true;
    }

    if (protocol_version_ == 2) {
      if (tx_bytes_.size() % frame_size != 0 ||
          write_calls_ != tx_bytes_.size() / frame_size) {
        message = "TX size is not a multiple of " + std::to_string(frame_size) + " bytes";
        return false;
      }
      const std::size_t frames = tx_bytes_.size() / frame_size;
      uint16_t expected_seq = 1;
      uint16_t expected_req_id = 1;
      for (std::size_t i = 0; i < frames; ++i) {
        real_comms::HostToMcuPayloadV2 decoded{};
        const uint8_t* frame = tx_bytes_.data() + i * frame_size;
        if (!real_comms::decode_tx_frame_v2(frame, frame_size, decoded)) {
          message = "decode_tx_frame_v2 failed at frame " + std::to_string(i);
          return false;
        }
        if (decoded.seq != expected_seq) {
          message = "TX seq mismatch at frame " + std::to_string(i);
          return false;
        }
        if (decoded.control_active != exp.control_active || decoded.fire != exp.fire ||
            decoded.yaw_cmd_rad != exp.yaw_cmd_rad ||
            decoded.pitch_cmd_rad != exp.pitch_cmd_rad || decoded.reserved != 0) {
          message = "TX v2 payload field mismatch at frame " + std::to_string(i);
          return false;
        }
        const bool expect_ff = exp.ff_valid;
        const bool expect_edge = (exp.fire != 0) && (i == 0);
        if (((decoded.flags & real_comms::kHostFlagFfValid) != 0) != expect_ff ||
            ((decoded.flags & real_comms::kHostFlagFireEdge) != 0) != expect_edge) {
          message = "TX v2 flags mismatch at frame " + std::to_string(i);
          return false;
        }
        if (decoded.yaw_rate_ff_rads != exp.yaw_rate_ff_rads ||
            decoded.pitch_rate_ff_rads != exp.pitch_rate_ff_rads) {
          message = "TX v2 ff rate mismatch at frame " + std::to_string(i);
          return false;
        }
        if (exp.fire != 0) {
          if (decoded.fire_req_id == 0 || decoded.fire_req_id != expected_req_id) {
            message = "TX v2 fire_req_id mismatch at frame " + std::to_string(i);
            return false;
          }
          expected_req_id = static_cast<uint16_t>(expected_req_id + 1);
          if (expected_req_id == 0) expected_req_id = 1;
        } else if (decoded.fire_req_id != 0) {
          message = "TX v2 fire_req_id must be 0 when fire=0 at frame " +
                    std::to_string(i);
          return false;
        }
        expected_seq = static_cast<uint16_t>(expected_seq + 1);
      }
      message = std::string(pattern_name(exp.pattern)) + " v2 frames=" +
                std::to_string(frames) + " decoded OK seq=1.." +
                std::to_string(frames) + " fields OK";
      return true;
    }

    if (tx_bytes_.size() % real_comms::kHostToMcuFrameSize != 0 ||
        write_calls_ != tx_bytes_.size() / real_comms::kHostToMcuFrameSize) {
      message = "TX size is not a multiple of 18 bytes";
      return false;
    }
    const std::size_t frames = tx_bytes_.size() / real_comms::kHostToMcuFrameSize;
    uint16_t expected_seq = 1;
    for (std::size_t i = 0; i < frames; ++i) {
      HostToMcuPayload decoded{};
      const uint8_t* frame = tx_bytes_.data() + i * real_comms::kHostToMcuFrameSize;
      if (!real_comms::decode_tx_frame(frame, real_comms::kHostToMcuFrameSize, decoded)) {
        message = "decode_tx_frame failed at frame " + std::to_string(i);
        return false;
      }
      if (decoded.seq != expected_seq) {
        message = "TX seq mismatch at frame " + std::to_string(i);
        return false;
      }
      if (decoded.control_active != exp.control_active || decoded.fire != exp.fire ||
          decoded.yaw_cmd_rad != exp.yaw_cmd_rad ||
          decoded.pitch_cmd_rad != exp.pitch_cmd_rad || decoded.reserved != exp.reserved) {
        message = "TX payload field mismatch at frame " + std::to_string(i);
        return false;
      }
      expected_seq = static_cast<uint16_t>(expected_seq + 1);
    }
    message = std::string(pattern_name(exp.pattern)) + " frames=" + std::to_string(frames) +
              " decoded OK seq=1.." + std::to_string(frames) + " fields OK";
    return true;
  }

  uint64_t write_calls() const { return write_calls_; }
  const std::vector<uint8_t>& tx_bytes() const { return tx_bytes_; }

 private:
  void generate_chunk() {
    if (fault_ == OfflineFault::NoSof) {
      const std::array<uint8_t, 16> pattern = {
          0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88,
          0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x12, 0x34};
      pending_.insert(pending_.end(), pattern.begin(), pattern.end());
      pending_.insert(pending_.end(), pattern.begin(), pattern.end());
      return;
    }
    const uint16_t seq = next_rx_seq_;
    const uint16_t next_seq = static_cast<uint16_t>(next_rx_seq_ + 1);
    next_rx_seq_ = (next_seq == 0) ? 1 : next_seq;
    std::vector<uint8_t> frame;
    if (protocol_version_ == 2) {
      frame = real_comms::encode_rx_frame_v2(make_offline_rx_payload_v2(seq));
    } else {
      frame = real_comms::encode_rx_frame(make_offline_rx_payload(seq));
    }
    if (fault_ == OfflineFault::BadEof) {
      frame.back() = 0xFF;
    }
    pending_.insert(pending_.end(), frame.begin(), frame.end());
  }

  OfflineFault fault_ = OfflineFault::None;
  int protocol_version_ = 1;
  bool open_ = false;
  uint16_t next_rx_seq_ = 1;
  std::vector<uint8_t> pending_;
  std::vector<uint8_t> tx_bytes_;
  uint64_t write_calls_ = 0;
};

std::string to_hex(const std::vector<uint8_t>& bytes) {
  std::ostringstream oss;
  oss << std::hex << std::uppercase << std::setfill('0');
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    if (i > 0) oss << ' ';
    oss << std::setw(2) << static_cast<unsigned>(bytes[i]);
  }
  return oss.str();
}

void append_rolling_sample(std::vector<uint8_t>& sample, const uint8_t* data,
                           std::size_t len, std::size_t cap) {
  if (len == 0) return;
  sample.insert(sample.end(), data, data + len);
  if (sample.size() > cap) {
    sample.erase(sample.begin(),
                 sample.begin() + static_cast<std::ptrdiff_t>(sample.size() - cap));
  }
}

void append_first_sample(std::vector<uint8_t>& sample, const uint8_t* data,
                         std::size_t len, std::size_t cap) {
  if (sample.size() >= cap || len == 0) return;
  const std::size_t take = std::min(len, cap - sample.size());
  sample.insert(sample.end(), data, data + take);
}

bool payload_finite(const McuToHostPayload& p) {
  if (!std::isfinite(p.yaw_imu_rad) || !std::isfinite(p.pitch_imu_rad) ||
      !std::isfinite(p.chassis_pitch_tilt_rad) || !std::isfinite(p.yaw_enc_raw_rad) ||
      !std::isfinite(p.pitch_enc_raw_rad) || !std::isfinite(p.v_prev_ms) ||
      !std::isfinite(p.heat_remaining)) {
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(p.quat_wxyz[i])) return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(p.gyro_raw_rads[i])) return false;
    if (!std::isfinite(p.accel_raw_ms2[i])) return false;
  }
  return true;
}

void print_rx_report(const Options& opts, const RuntimeState& st, uint64_t frames_ok,
                     uint64_t eof_errors, uint64_t crc_errors, int64_t elapsed_ns) {
  const McuToHostPayload& p = st.latest_payload;
  const double elapsed_s = static_cast<double>(std::max<int64_t>(elapsed_ns, 0)) / 1e9;
  const double hz = static_cast<double>(frames_ok) / std::max(elapsed_s, 1e-3);
  const bool aim = (p.flags & real_comms::kFlagAimEnabled) != 0u;
  const bool imu = (p.flags & real_comms::kFlagImuValid) != 0u;
  const bool quat = (p.flags & real_comms::kFlagQuatValid) != 0u;

  std::cout << std::fixed << std::setprecision(1)
            << "[RX OK] frames=" << frames_ok << " (" << hz << " Hz) | TX=" << st.tx_ok
            << " (err=" << st.tx_errors << ") | err(eof=" << eof_errors
            << " crc=" << crc_errors
            << " gap=" << st.seq_gap_count << " nan=" << st.non_finite_count << ")\n";
  std::cout << "  seq=" << p.seq
            << " enemy_color=" << (p.enemy_color == 1u ? "BLUE" : "RED") << " flags=0x"
            << std::hex << std::setw(2) << std::setfill('0')
            << static_cast<unsigned>(p.flags) << std::dec << std::setfill(' ') << "(aim="
            << (aim ? 1 : 0) << " imu=" << (imu ? 1 : 0) << " quat=" << (quat ? 1 : 0)
            << ")\n";
  std::cout << std::fixed << std::setprecision(4)
            << "  imu: yaw=" << p.yaw_imu_rad << " rad (" << (p.yaw_imu_rad * kRadToDeg)
            << " deg) pitch=" << p.pitch_imu_rad << " rad ("
            << (p.pitch_imu_rad * kRadToDeg) << " deg) chassis_pitch="
            << p.chassis_pitch_tilt_rad << " rad ("
            << (p.chassis_pitch_tilt_rad * kRadToDeg) << " deg)\n";
  std::cout << "  quat_wxyz=[" << p.quat_wxyz[0] << ", " << p.quat_wxyz[1] << ", "
            << p.quat_wxyz[2] << ", " << p.quat_wxyz[3] << "]\n";
  std::cout << "  gyro_raw=[" << p.gyro_raw_rads[0] << ", " << p.gyro_raw_rads[1] << ", "
            << p.gyro_raw_rads[2] << "] accel_raw=[" << p.accel_raw_ms2[0] << ", "
            << p.accel_raw_ms2[1] << ", " << p.accel_raw_ms2[2] << "]\n";
  std::cout << "  enc_raw: yaw=" << p.yaw_enc_raw_rad << " rad pitch="
            << p.pitch_enc_raw_rad << " rad\n";
  std::cout << "  v_prev=" << std::fixed << std::setprecision(2) << p.v_prev_ms
            << " m/s heat=" << p.heat_remaining << "\n";
  if (opts.protocol == 2 && st.have_latest_v2) {
    const auto& v2 = st.latest_v2;
    const bool fric = (v2.status_flags & real_comms::kMcuStatusFrictionReady) != 0u;
    const bool feed = (v2.status_flags & real_comms::kMcuStatusFeederReady) != 0u;
    const bool ff = (v2.status_flags & real_comms::kMcuStatusFfActive) != 0u;
    std::cout << "  v2: mcu_ts_us=" << v2.mcu_ts_us << " status(fric="
              << (fric ? 1 : 0) << " feed=" << (feed ? 1 : 0) << " ff="
              << (ff ? 1 : 0) << ") ack_id=" << v2.last_fire_ack_id
              << " shots=" << v2.shots_fired_count << " err=" << v2.error_code
              << "\n";
  }

  if (st.seq_gap_count > 0) {
    std::cout << "  [WARN] SEQ_GAP count=" << st.seq_gap_count
              << " (frames skipped or dropped)\n";
  }
  if (st.non_finite_count > 0) {
    std::cout << "  [WARN] NON_FINITE frames=" << st.non_finite_count
              << " (NaN/Inf in payload)\n";
  }
  if (!imu) {
    std::cout << "  [WARN] imu_valid=0 flags=0x" << std::hex << static_cast<unsigned>(p.flags)
              << std::dec << " (MCU IMU not ready)\n";
  }
  if (eof_errors > 0) {
    std::cout << "  [WARN] rx_eof_errors=" << eof_errors << " (resync/line errors)\n";
  }
  if (crc_errors > 0) {
    std::cout << "  [WARN] rx_crc_errors=" << crc_errors << " (CRC16 mismatches)\n";
  }

  if (opts.raw_hex) {
    std::cout << "  tx_hex(" << st.latest_tx_frame.size() << "B)="
              << (st.latest_tx_frame.empty() ? "(none)" : to_hex(st.latest_tx_frame)) << "\n";
    std::cout << "  rx_hex(" << st.rx_recent_sample.size() << "B)="
              << (st.rx_recent_sample.empty() ? "(none)" : to_hex(st.rx_recent_sample))
              << "\n";
  }
  std::cout << std::defaultfloat << std::setprecision(6);
}

bool emit_diagnosis(const Options& opts, RuntimeState& st, uint64_t frames_ok,
                    uint64_t eof_errors, uint64_t crc_errors, int64_t elapsed_ns,
                    int64_t& last_diag_ns, bool force) {
  if (frames_ok > 0) return false;
  const char* label = nullptr;
  if (st.rx_bytes_total == 0) {
    label = "RX_SILENCE";
  } else if (st.sof_hits == 0) {
    label = "NO_SOF";
  } else if (eof_errors > 0) {
    label = "EOF_ERROR";
  } else if (crc_errors > 0) {
    label = "CRC_ERROR";
  } else {
    return false;
  }

  const int64_t diag_interval_ns = opts.offline_demo ? 150000000LL : 1000000000LL;
  if (last_diag_ns < 0) {
    if (!force && elapsed_ns < diag_interval_ns) return false;
  } else if (!force && elapsed_ns - last_diag_ns < diag_interval_ns) {
    return true;
  }

  if (std::strcmp(label, "RX_SILENCE") == 0) {
    std::cout << "[DIAG][RX_SILENCE] rx_bytes_total=0: serial port is open but no bytes "
                 "arrived. Check TX/RX wiring (cross-connect), common ground, MCU power "
                 "and TX enable, and the device path.\n";
  } else if (std::strcmp(label, "NO_SOF") == 0) {
    std::cout << "[DIAG][NO_SOF] rx_bytes_total=" << st.rx_bytes_total
              << " sof_hits=0: raw bytes received but no 0xA5 SOF found. Check baudrate "
                 "/ 8N1 configuration and the 0xA5 SOF frame definition. first_32_bytes="
              << (st.rx_first_sample.empty() ? "(empty)" : to_hex(st.rx_first_sample))
              << "\n";
  } else if (std::strcmp(label, "EOF_ERROR") == 0) {
    const std::vector<uint8_t>& sample =
        st.rx_recent_sample.empty() ? st.rx_first_sample : st.rx_recent_sample;
    std::cout << "[DIAG][EOF_ERROR] rx_bytes_total=" << st.rx_bytes_total
              << " sof_hits=" << st.sof_hits << " rx_eof_errors=" << eof_errors
              << " rx_crc_errors=" << crc_errors
              << " rx_frames_ok=0: aligned at 0xA5 but EOF byte is not 0x5A. Check MCU "
                 "payload struct is packed (#pragma pack(1)), EOF must be 0x5A, or "
                 "line interference. sample_hex="
              << (sample.empty() ? "(empty)" : to_hex(sample)) << "\n";
  } else {
    const std::vector<uint8_t>& sample =
        st.rx_recent_sample.empty() ? st.rx_first_sample : st.rx_recent_sample;
    std::cout << "[DIAG][CRC_ERROR] rx_bytes_total=" << st.rx_bytes_total
              << " sof_hits=" << st.sof_hits << " rx_crc_errors=" << crc_errors
              << " rx_eof_errors=" << eof_errors
              << " rx_frames_ok=0: frames aligned at 0xA5 but CRC16-CCITT failed or "
                 "version/length byte mismatch. Check v2 framing (A5 02 payload_len "
                 "payload crc_lo crc_hi 5A) and line noise. sample_hex="
              << (sample.empty() ? "(empty)" : to_hex(sample)) << "\n";
  }
  last_diag_ns = elapsed_ns;
  ++st.diag_prints;
  st.last_diag_label = std::string("[DIAG][") + label + "]";
  std::cout.flush();
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options opts;
  if (!parse_options(argc, argv, opts)) {
    print_usage();
    return 2;
  }

  CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(opts.config_path);
  } catch (const std::exception& e) {
    std::cout << "[ERROR] failed to load config " << opts.config_path << ": " << e.what()
              << "\n";
    return 2;
  }

  if (!opts.protocol_set) {
    opts.protocol = (cfg.runtime.comms.protocol_version == 2) ? 2 : 1;
  }

  const std::string device =
      opts.device_set ? opts.device : cfg.runtime.comms.device;
  const int baud = opts.baud_set ? opts.baud : cfg.runtime.comms.baudrate;

  TxExpectation tx_exp;
  tx_exp.pattern = opts.tx_pattern;
  if (opts.tx_pattern == TxPattern::Ones) {
    tx_exp.control_active = 1;
    tx_exp.fire = 1;
    tx_exp.yaw_cmd_rad = 1.0f;
    tx_exp.pitch_cmd_rad = 1.0f;
    tx_exp.reserved = 0x01010101u;
  } else if (opts.tx_pattern == TxPattern::Zeros) {
    tx_exp.control_active = 0;
    tx_exp.fire = 0;
    tx_exp.yaw_cmd_rad = 0.0f;
    tx_exp.pitch_cmd_rad = 0.0f;
    tx_exp.reserved = 0u;
  }
  if (opts.tx_active >= 0) {
    tx_exp.control_active = static_cast<uint8_t>(opts.tx_active);
  }
  if (opts.tx_fire >= 0) {
    tx_exp.fire = static_cast<uint8_t>(opts.tx_fire);
  }
  if (opts.tx_yaw_set) {
    tx_exp.yaw_cmd_rad = static_cast<float>(opts.tx_yaw);
  }
  if (opts.tx_pitch_set) {
    tx_exp.pitch_cmd_rad = static_cast<float>(opts.tx_pitch);
  }
  if (opts.tx_yaw_ff_set) {
    tx_exp.yaw_rate_ff_rads = static_cast<float>(opts.tx_yaw_ff);
  }
  if (opts.tx_pitch_ff_set) {
    tx_exp.pitch_rate_ff_rads = static_cast<float>(opts.tx_pitch_ff);
  }
  if (opts.tx_ff_valid >= 0) {
    tx_exp.ff_valid = (opts.tx_ff_valid != 0);
  }

  std::cout << "=== comms_test_tool ===\n";
  std::cout << "config: " << opts.config_path << "\n";
  std::cout << "protocol: v" << opts.protocol << "\n";
  std::cout << "mode: " << (opts.offline_demo ? "offline-demo" : "serial")
            << " offline_fault=" << fault_name(opts.offline_fault) << "\n";
  std::cout << "device: " << device << " baud: " << baud << "\n";
  std::cout << std::fixed << std::setprecision(2) << "tx_pattern: "
            << pattern_name(opts.tx_pattern) << " tx_hz: " << opts.tx_hz
            << " print_hz: " << opts.print_hz << " duration_s: " << opts.duration_s
            << " raw_hex: " << (opts.raw_hex ? 1 : 0) << "\n";
  std::cout << std::defaultfloat << std::setprecision(6);

  if (!supported_baud(baud)) {
    std::cout << "[DIAG][OPEN_FAIL] unsupported baudrate=" << baud
              << " (SerialTransport supports 9600..1000000)\n";
    return 1;
  }

  const bool protocol_tx =
      opts.tx_pattern == TxPattern::Ones || opts.tx_pattern == TxPattern::Zeros;
  if (protocol_tx && tx_exp.fire != 0) {
    std::cout << "[WARN] TX fire=1 enabled! Ensure friction wheels / feeder power is OFF "
                 "during bench test (or pass --tx-fire 0 / --tx-pattern zeros).\n";
  }

  std::unique_ptr<ByteTransport> transport;
  OfflineDemoTransport* offline_ptr = nullptr;
  if (opts.offline_demo) {
    auto offline =
        std::make_unique<OfflineDemoTransport>(opts.offline_fault, opts.protocol);
    offline_ptr = offline.get();
    transport = std::move(offline);
  } else {
    transport = std::make_unique<SerialTransport>(device, baud);
  }

  if (!transport->open()) {
    if (opts.offline_demo) {
      std::cout << "[DIAG][OPEN_FAIL] offline demo transport failed to open\n";
    } else {
      print_open_fail_diagnosis(device, baud);
    }
    return 1;
  }

  std::signal(SIGINT, handle_stop_signal);
  std::signal(SIGTERM, handle_stop_signal);
  g_stop_requested = 0;

  StreamParser parser;
  parser.set_protocol_version(opts.protocol);
  RuntimeState st;
  std::array<uint8_t, 1024> rx_buffer{};
  uint16_t tx_seq = 1;
  uint16_t next_fire_req_id = 1;
  bool prev_fire = false;
  int64_t last_diag_ns = -1;
  int64_t last_tx_error_diag_ns = -1;
  int64_t last_print_ns = -1;
  const int64_t start_ns = steady_now_ns();
  const int64_t tx_period_ns =
      static_cast<int64_t>(1e9 / opts.tx_hz);
  const int64_t print_period_ns =
      opts.print_hz > 0.0 ? static_cast<int64_t>(1e9 / opts.print_hz) : 0;
  int64_t next_tx_ns = start_ns;
  const bool tx_enabled = opts.tx_pattern != TxPattern::None;
  const std::size_t host_frame_size =
      (opts.protocol == 2) ? real_comms::kHostToMcuFrameV2Size
                           : real_comms::kHostToMcuFrameSize;
  const std::vector<uint8_t> raw_ones_frame(host_frame_size, 0x01);

  auto send_one_tx = [&](int64_t now_ns) {
    std::vector<uint8_t> frame;
    if (opts.tx_pattern == TxPattern::RawOnes) {
      frame = raw_ones_frame;
    } else if (opts.protocol == 2) {
      real_comms::HostToMcuPayloadV2 payload{};
      payload.seq = tx_seq;
      payload.control_active = tx_exp.control_active;
      payload.fire = tx_exp.fire;
      const bool fire_asserted = tx_exp.fire != 0;
      const bool fire_edge = fire_asserted && !prev_fire;
      prev_fire = fire_asserted;
      uint8_t flags = 0;
      if (tx_exp.ff_valid) flags |= real_comms::kHostFlagFfValid;
      if (fire_edge) flags |= real_comms::kHostFlagFireEdge;
      payload.flags = flags;
      payload.reserved = 0;
      if (fire_asserted) {
        payload.fire_req_id = next_fire_req_id;
        next_fire_req_id = static_cast<uint16_t>(next_fire_req_id + 1);
        if (next_fire_req_id == 0) next_fire_req_id = 1;
      } else {
        payload.fire_req_id = 0;
      }
      payload.yaw_cmd_rad = tx_exp.yaw_cmd_rad;
      payload.pitch_cmd_rad = tx_exp.pitch_cmd_rad;
      payload.yaw_rate_ff_rads = tx_exp.yaw_rate_ff_rads;
      payload.pitch_rate_ff_rads = tx_exp.pitch_rate_ff_rads;
      payload.host_ts_us = static_cast<uint32_t>(
          static_cast<uint64_t>(now_ns) / 1000ull);
      tx_seq = static_cast<uint16_t>(tx_seq + 1);
      frame = real_comms::encode_tx_frame_v2(payload);
    } else {
      HostToMcuPayload payload{};
      payload.seq = tx_seq;
      payload.control_active = tx_exp.control_active;
      payload.fire = tx_exp.fire;
      payload.yaw_cmd_rad = tx_exp.yaw_cmd_rad;
      payload.pitch_cmd_rad = tx_exp.pitch_cmd_rad;
      payload.reserved = tx_exp.reserved;
      tx_seq = static_cast<uint16_t>(tx_seq + 1);
      frame = real_comms::encode_tx_frame(payload);
    }
    if (transport->write_all(frame.data(), frame.size())) {
      ++st.tx_ok;
      st.latest_tx_frame = frame;
    } else {
      ++st.tx_errors;
      const int64_t diag_interval_ns = opts.offline_demo ? 150000000LL : 1000000000LL;
      if (last_tx_error_diag_ns < 0 || now_ns - last_tx_error_diag_ns >= diag_interval_ns) {
        std::cout << "[DIAG][TX_ERROR] write_all() failed (tx_errors=" << st.tx_errors
                  << "): USB disconnected or serial port hung; check cable and device.\n";
        last_tx_error_diag_ns = now_ns;
      }
    }
  };

  for (;;) {
    const int64_t now_ns = steady_now_ns();
    const int64_t elapsed_ns = now_ns - start_ns;
    if (g_stop_requested != 0) break;
    if (opts.duration_s > 0.0 &&
        static_cast<double>(elapsed_ns) / 1e9 >= opts.duration_s) {
      break;
    }

    if (tx_enabled && now_ns >= next_tx_ns) {
      send_one_tx(now_ns);
      next_tx_ns += tx_period_ns;
      if (next_tx_ns < now_ns) {
        next_tx_ns = now_ns + tx_period_ns;
      }
    }

    const int n = transport->read_some(rx_buffer.data(), rx_buffer.size(), 5);
    if (n > 0) {
      const std::size_t count = static_cast<std::size_t>(n);
      st.rx_bytes_total += count;
      for (std::size_t i = 0; i < count; ++i) {
        if (rx_buffer[i] == real_comms::kSof) ++st.sof_hits;
      }
      append_rolling_sample(st.rx_recent_sample, rx_buffer.data(), count, 32);
      append_first_sample(st.rx_first_sample, rx_buffer.data(), count, 32);
      parser.feed(rx_buffer.data(), count);

      bool new_frames = false;
      McuToHostPayload payload{};
      real_comms::McuToHostPayloadV2 payload_v2{};
      while (real_comms::pop_payload_compat(parser, payload, &payload_v2)) {
        new_frames = true;
        if (st.has_prev_seq &&
            payload.seq != static_cast<uint16_t>(st.prev_seq + 1)) {
          ++st.seq_gap_count;
        }
        st.prev_seq = payload.seq;
        st.has_prev_seq = true;
        if (!payload_finite(payload)) {
          ++st.non_finite_count;
        }
        st.latest_payload = payload;
        st.have_latest_payload = true;
        if (opts.protocol == 2) {
          st.latest_v2 = payload_v2;
          st.have_latest_v2 = true;
        }

        if (opts.print_hz <= 0.0) {
          const int64_t report_now = steady_now_ns();
          print_rx_report(opts, st, parser.rx_frames_ok(), parser.rx_eof_errors(),
                          parser.rx_crc_errors(), report_now - start_ns);
          last_print_ns = report_now;
        }
      }

      if (new_frames && opts.print_hz > 0.0 && st.have_latest_payload) {
        const int64_t report_now = steady_now_ns();
        if (last_print_ns < 0 || report_now - last_print_ns >= print_period_ns) {
          print_rx_report(opts, st, parser.rx_frames_ok(), parser.rx_eof_errors(),
                          parser.rx_crc_errors(), report_now - start_ns);
          last_print_ns = report_now;
        }
      }
    } else if (n < 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    const int64_t diag_now_ns = steady_now_ns();
    emit_diagnosis(opts, st, parser.rx_frames_ok(), parser.rx_eof_errors(),
                   parser.rx_crc_errors(), diag_now_ns - start_ns, last_diag_ns,
                   false);
  }

  const int64_t end_ns = steady_now_ns();
  const int64_t elapsed_ns = end_ns - start_ns;

  if (parser.rx_frames_ok() == 0 && st.diag_prints == 0) {
    emit_diagnosis(opts, st, parser.rx_frames_ok(), parser.rx_eof_errors(),
                   parser.rx_crc_errors(), elapsed_ns, last_diag_ns, true);
  }

  if (offline_ptr != nullptr) {
    std::string verify_msg;
    const bool tx_verify_ok = offline_ptr->verify_tx(tx_exp, verify_msg);
    std::cout << "[SELF-CHECK] TX pattern=" << pattern_name(tx_exp.pattern)
              << " writes=" << offline_ptr->write_calls()
              << " bytes=" << offline_ptr->tx_bytes().size() << " "
              << (tx_verify_ok ? "PASS" : "FAIL") << ": " << verify_msg << "\n";
    if (!tx_verify_ok) {
      ++st.tx_errors;
    }
  }

  const uint64_t frames_ok = parser.rx_frames_ok();
  const uint64_t eof_errors = parser.rx_eof_errors();
  const uint64_t crc_errors = parser.rx_crc_errors();
  const int exit_code =
      (frames_ok > 0 && st.tx_errors == 0 && eof_errors == 0 && crc_errors == 0)
          ? 0
          : 1;

  std::cout << "=== comms_test_tool summary ===\n";
  std::cout << "protocol: v" << opts.protocol << "\n";
  std::cout << "mode: " << (opts.offline_demo ? "offline-demo" : "serial")
            << " offline_fault=" << fault_name(opts.offline_fault) << "\n";
  std::cout << "device: " << device << " baud: " << baud
            << " tx_pattern: " << pattern_name(opts.tx_pattern) << "\n";
  std::cout << "rx_bytes_total=" << st.rx_bytes_total << " sof_hits=" << st.sof_hits
            << " rx_frames_ok=" << frames_ok << " rx_eof_errors=" << eof_errors
            << " rx_crc_errors=" << crc_errors
            << " seq_gap_count=" << st.seq_gap_count
            << " non_finite_count=" << st.non_finite_count << "\n";
  std::cout << "tx_ok=" << st.tx_ok << " tx_errors=" << st.tx_errors
            << " elapsed_s=" << std::fixed << std::setprecision(3)
            << (static_cast<double>(elapsed_ns) / 1e9) << std::defaultfloat
            << std::setprecision(6) << "\n";
  std::cout << "diag_prints=" << st.diag_prints << " last_diag="
            << (st.last_diag_label.empty() ? "NONE" : st.last_diag_label) << "\n";
  if (st.seq_gap_count > 0) {
    std::cout << "[WARN] SEQ_GAP count=" << st.seq_gap_count << "\n";
  }
  if (st.non_finite_count > 0) {
    std::cout << "[WARN] NON_FINITE frames=" << st.non_finite_count << "\n";
  }
  if (st.have_latest_payload &&
      (st.latest_payload.flags & real_comms::kFlagImuValid) == 0u) {
    std::cout << "[WARN] imu_valid=0 in latest packet\n";
  }
  std::cout << "exit_code=" << exit_code << "\n";

  transport->close();
  return exit_code;
}
