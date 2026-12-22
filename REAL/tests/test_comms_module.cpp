#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "comms/comms_manager.hpp"
#include "comms/protocol.hpp"
#include "comms/sensor_calibrator.hpp"
#include "comms/transport.hpp"

namespace {

using real_aim::CalibConfig;
using real_aim::GimbalCommand;
using real_aim::RobotState;
using real_comms::ByteTransport;
using real_comms::CommsManager;
using real_comms::CommsStats;
using real_comms::HostToMcuPayload;
using real_comms::McuToHostPayload;
using real_comms::SensorCalibrator;
using real_comms::StreamParser;

constexpr double kPi = 3.14159265358979323846;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";     \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

bool nearf(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) <= tol;
}

double wrap_pi(double angle) {
  const double two_pi = 2.0 * kPi;
  double w = std::fmod(angle + kPi, two_pi);
  if (w < 0.0) w += two_pi;
  return w - kPi;
}

McuToHostPayload make_payload() {
  McuToHostPayload p{};
  p.seq = 1;
  p.enemy_color = 0;
  p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid;
  for (int i = 0; i < 4; ++i) p.quat_wxyz[i] = 0.0f;
  p.quat_wxyz[0] = 1.0f;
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

void set_quat(McuToHostPayload& p, const std::array<float, 4>& q) {
  p.quat_wxyz[0] = q[0];
  p.quat_wxyz[1] = q[1];
  p.quat_wxyz[2] = q[2];
  p.quat_wxyz[3] = q[3];
}

std::array<float, 4> quat_from_axis_angle(float ax, float ay, float az, double angle_rad) {
  const double norm = std::sqrt(static_cast<double>(ax) * ax + static_cast<double>(ay) * ay +
                                static_cast<double>(az) * az);
  const double half = angle_rad * 0.5;
  const double s = std::sin(half) / norm;
  return {static_cast<float>(std::cos(half)), static_cast<float>(ax * s),
          static_cast<float>(ay * s), static_cast<float>(az * s)};
}

void set_gyro(McuToHostPayload& p, float x, float y, float z) {
  p.gyro_raw_rads[0] = x;
  p.gyro_raw_rads[1] = y;
  p.gyro_raw_rads[2] = z;
}

void set_accel(McuToHostPayload& p, float x, float y, float z) {
  p.accel_raw_ms2[0] = x;
  p.accel_raw_ms2[1] = y;
  p.accel_raw_ms2[2] = z;
}

bool payload_fields_equal(const McuToHostPayload& a, const McuToHostPayload& b) {
  if (a.seq != b.seq || a.enemy_color != b.enemy_color || a.flags != b.flags) return false;
  for (int i = 0; i < 4; ++i) {
    if (a.quat_wxyz[i] != b.quat_wxyz[i]) return false;
  }
  if (a.yaw_imu_rad != b.yaw_imu_rad || a.pitch_imu_rad != b.pitch_imu_rad ||
      a.chassis_pitch_tilt_rad != b.chassis_pitch_tilt_rad) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (a.gyro_raw_rads[i] != b.gyro_raw_rads[i]) return false;
    if (a.accel_raw_ms2[i] != b.accel_raw_ms2[i]) return false;
  }
  return a.yaw_enc_raw_rad == b.yaw_enc_raw_rad &&
         a.pitch_enc_raw_rad == b.pitch_enc_raw_rad &&
         a.v_prev_ms == b.v_prev_ms && a.heat_remaining == b.heat_remaining;
}

bool wait_until(const std::function<bool()>& pred, int timeout_ms) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (pred()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return pred();
}

class MockTransport : public ByteTransport {
 public:
  bool open() override {
    std::lock_guard<std::mutex> lk(mutex_);
    open_ = true;
    cv_.notify_all();
    return true;
  }

  void close() override {
    std::lock_guard<std::mutex> lk(mutex_);
    open_ = false;
    cv_.notify_all();
  }

  bool is_open() const override {
    std::lock_guard<std::mutex> lk(mutex_);
    return open_;
  }

  int read_some(uint8_t* buffer, std::size_t max_len, int timeout_ms) override {
    std::unique_lock<std::mutex> lk(mutex_);
    if (!open_) return -1;
    int fail = fail_reads_.load();
    if (fail > 0) {
      fail_reads_.store(fail - 1);
      return -1;
    }
    if (rx_.empty()) {
      if (timeout_ms < 0) {
        cv_.wait(lk, [&] { return !rx_.empty() || !open_; });
      } else {
        cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                     [&] { return !rx_.empty() || !open_; });
      }
    }
    if (!open_) return -1;
    if (rx_.empty() || max_len == 0) return 0;
    const std::size_t n = std::min(max_len, rx_.size());
    for (std::size_t i = 0; i < n; ++i) {
      buffer[i] = rx_.front();
      rx_.pop_front();
    }
    return static_cast<int>(n);
  }

  bool write_all(const uint8_t* data, std::size_t len) override {
    std::lock_guard<std::mutex> lk(mutex_);
    if (!open_) return false;
    if (len > 0) tx_.insert(tx_.end(), data, data + len);
    cv_.notify_all();
    return true;
  }

  void push_rx(const std::vector<uint8_t>& bytes) {
    std::lock_guard<std::mutex> lk(mutex_);
    rx_.insert(rx_.end(), bytes.begin(), bytes.end());
    cv_.notify_all();
  }

  std::vector<uint8_t> tx_bytes() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return tx_;
  }

  void fail_next_reads(int n) { fail_reads_.store(n); }

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool open_ = false;
  std::deque<uint8_t> rx_;
  std::vector<uint8_t> tx_;
  std::atomic<int> fail_reads_{0};
};

bool test_protocol_codec(const CalibConfig&) {
  CHECK(real_comms::kFrameOverhead == 2);
  CHECK(real_comms::kMcuToHostFrameSize == 74);
  CHECK(real_comms::kMcuToHostFrameSize == real_comms::kFrameOverhead + sizeof(McuToHostPayload));
  CHECK(real_comms::kHostToMcuFrameSize == 18);
  CHECK(real_comms::kHostToMcuFrameSize == real_comms::kFrameOverhead + sizeof(HostToMcuPayload));

  McuToHostPayload p = make_payload();
  p.seq = 0x1234;
  p.enemy_color = 1;
  p.flags = 0x07;
  set_quat(p, {0.9f, 0.1f, -0.2f, 0.3f});
  p.yaw_imu_rad = 0.25f;
  p.pitch_imu_rad = -0.1f;
  p.chassis_pitch_tilt_rad = 0.02f;
  set_gyro(p, 1.0f, 2.0f, 3.0f);
  set_accel(p, 0.0f, 0.0f, 9.81f);
  p.yaw_enc_raw_rad = 0.4f;
  p.pitch_enc_raw_rad = -0.2f;
  p.v_prev_ms = 24.5f;
  p.heat_remaining = 77.5f;

  const std::vector<uint8_t> frame = real_comms::encode_rx_frame(p);
  CHECK(frame.size() == 74);
  CHECK(frame[0] == 0xA5);
  CHECK(frame[1] == 0x34 && frame[2] == 0x12);  // little-endian seq at payload offset 0
  CHECK(frame.back() == 0x5A);

  McuToHostPayload decoded{};
  CHECK(real_comms::decode_rx_frame(frame.data(), frame.size(), decoded));
  CHECK(payload_fields_equal(p, decoded));
  CHECK(!real_comms::decode_rx_frame(frame.data(), frame.size() - 1, decoded));
  CHECK(!real_comms::decode_rx_frame(nullptr, frame.size(), decoded));

  HostToMcuPayload tx{};
  tx.seq = 0x0102;
  tx.control_active = 1;
  tx.fire = 1;
  tx.yaw_cmd_rad = 0.5f;
  tx.pitch_cmd_rad = -0.3f;
  tx.reserved = 0;
  const std::vector<uint8_t> txf = real_comms::encode_tx_frame(tx);
  CHECK(txf.size() == 18);
  CHECK(txf[0] == 0xA5);
  CHECK(txf[1] == 0x02 && txf[2] == 0x01);
  CHECK(txf.back() == 0x5A);
  HostToMcuPayload tx_decoded{};
  CHECK(real_comms::decode_tx_frame(txf.data(), txf.size(), tx_decoded));
  CHECK(tx_decoded.seq == tx.seq && tx_decoded.control_active == 1 && tx_decoded.fire == 1);
  CHECK(tx_decoded.yaw_cmd_rad == tx.yaw_cmd_rad && tx_decoded.pitch_cmd_rad == tx.pitch_cmd_rad);
  CHECK(tx_decoded.reserved == 0);

  // Header tamper -> decode rejects; parser emits no frame.
  {
    std::vector<uint8_t> bad = frame;
    bad[0] = 0x5A;
    CHECK(!real_comms::decode_rx_frame(bad.data(), bad.size(), decoded));
    StreamParser parser;
    parser.feed(bad);
    CHECK(parser.rx_frames_ok() == 0);
    McuToHostPayload out{};
    CHECK(!parser.pop_payload(out));
  }
  // EOF tamper -> decode rejects; parser counts one EOF error and no frame.
  {
    std::vector<uint8_t> bad = frame;
    bad[frame.size() - 1] ^= 0x01;
    CHECK(!real_comms::decode_rx_frame(bad.data(), bad.size(), decoded));
    StreamParser parser;
    parser.feed(bad);
    CHECK(parser.rx_frames_ok() == 0);
    CHECK(parser.rx_eof_errors() == 1);
    McuToHostPayload out{};
    CHECK(!parser.pop_payload(out));
  }
  return true;
}

bool test_stream_parser_fragmentation(const CalibConfig&) {
  std::vector<McuToHostPayload> sent(3);
  for (int i = 0; i < 3; ++i) {
    sent[static_cast<std::size_t>(i)] = make_payload();
    sent[static_cast<std::size_t>(i)].seq = static_cast<uint16_t>(100 + i);
    sent[static_cast<std::size_t>(i)].yaw_imu_rad = 0.1f * static_cast<float>(i + 1);
  }

  std::vector<uint8_t> stream;
  // Leading noise including pseudo SOF bytes.
  const std::vector<uint8_t> noise1 = {0x00, 0xA5, 0x11, 0x22, 0xA5, 0x33, 0x44, 0xA5};
  stream.insert(stream.end(), noise1.begin(), noise1.end());
  const auto f0 = real_comms::encode_rx_frame(sent[0]);
  stream.insert(stream.end(), f0.begin(), f0.end());
  const std::vector<uint8_t> noise2 = {0xA5, 0x33, 0x5A};
  stream.insert(stream.end(), noise2.begin(), noise2.end());
  const auto f1 = real_comms::encode_rx_frame(sent[1]);
  const auto f2 = real_comms::encode_rx_frame(sent[2]);
  stream.insert(stream.end(), f1.begin(), f1.end());
  stream.insert(stream.end(), f2.begin(), f2.end());
  const std::vector<uint8_t> noise3 = {0xFF, 0x0D, 0x0A, 0xA5, 0x5A};
  stream.insert(stream.end(), noise3.begin(), noise3.end());

  StreamParser parser;
  std::size_t pos = 0;
  std::size_t chunk = 1;
  while (pos < stream.size()) {
    const std::size_t take = std::min(chunk, stream.size() - pos);
    parser.feed(stream.data() + pos, take);
    pos += take;
    chunk = (chunk % 7) + 1;  // 1..7 byte fragments
  }
  const auto got = parser.take_payloads();
  CHECK(got.size() == 3);
  for (std::size_t i = 0; i < sent.size(); ++i) {
    CHECK(got[i].seq == sent[i].seq);
    CHECK(payload_fields_equal(got[i], sent[i]));
  }
  CHECK(parser.rx_frames_ok() == 3);
  CHECK(parser.pending_frames() == 0);

  // Clean back-to-back frames must parse with zero EOF errors.
  StreamParser clean;
  clean.feed(f0);
  clean.feed(f1);
  clean.feed(f2);
  const auto clean_got = clean.take_payloads();
  CHECK(clean_got.size() == 3);
  CHECK(clean_got[0].seq == 100 && clean_got[1].seq == 101 && clean_got[2].seq == 102);
  CHECK(clean.rx_frames_ok() == 3);
  CHECK(clean.rx_eof_errors() == 0);
  return true;
}

bool test_calibrator_imu_transform(const CalibConfig& base) {
  CalibConfig cfg = base;
  auto& imu = cfg.extrinsics.imu_to_pitch_link;
  Eigen::Matrix3d R;
  R << 0.0, -1.0, 0.0,
       1.0, 0.0, 0.0,
       0.0, 0.0, 1.0;
  imu.R_pitch_from_imu = R;
  imu.gyro_bias_rads = {{0.1, -0.2, 0.05}};
  imu.gyro_scale = {{1.5, 0.5, 2.0}};
  imu.accel_bias_ms2 = {{0.2, 0.0, -0.1}};
  imu.accel_scale = {{1.0, 2.0, 0.5}};
  const Eigen::Vector3d baked(0.1, 0.2, 0.3);
  const Eigen::Vector3d delta(0.0, 0.02, 0.0);
  cfg.meta.models[cfg.meta.active_model].baked_scalars.r_imu_pitch_m = baked;
  imu.r_imu_true_m = baked + delta;
  imu.apply_model_r_imu_compensation = true;

  SensorCalibrator cal(cfg);
  McuToHostPayload p = make_payload();
  p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid;  // quat disabled
  p.yaw_imu_rad = 0.1f;
  p.pitch_imu_rad = 0.05f;
  p.chassis_pitch_tilt_rad = 0.02f;
  set_gyro(p, 1.0f, 0.4f, 0.2f);
  set_accel(p, 1.0f, 2.0f, 9.81f);
  p.v_prev_ms = 24.5f;
  p.heat_remaining = 50.0f;

  const RobotState st = cal.calibrate(p, 123'456'789LL);
  CHECK(st.valid);
  CHECK(st.rx_ts_ns == 123'456'789LL);
  CHECK(nearf(st.chassis_pitch_tilt_rad, 0.02f));
  CHECK(st.aim_enabled);

  const Eigen::Vector3d gyro_raw(1.0, 0.4, 0.2);
  const Eigen::Vector3d gyro_b = Eigen::Vector3d(0.1, -0.2, 0.05);
  const Eigen::Vector3d gyro_s(1.5, 0.5, 2.0);
  const Eigen::Vector3d exp_gyro = R * ((gyro_raw - gyro_b).cwiseProduct(gyro_s));
  const Eigen::Vector3d accel_raw(1.0, 2.0, 9.81);
  const Eigen::Vector3d accel_b(0.2, 0.0, -0.1);
  const Eigen::Vector3d accel_s(1.0, 2.0, 0.5);
  Eigen::Vector3d exp_accel = R * ((accel_raw - accel_b).cwiseProduct(accel_s));
  const Eigen::Vector3d a_body = exp_accel;
  exp_accel -= exp_gyro.cross(exp_gyro.cross(delta));

  for (int i = 0; i < 3; ++i) {
    CHECK(nearf(st.gyro_body_rads[i], static_cast<float>(exp_gyro[i]), 1e-5f));
    CHECK(nearf(st.accel_sf_body_ms2[i], static_cast<float>(exp_accel[i]), 1e-5f));
  }

  // Compensation disabled -> raw body acceleration without centripetal term.
  CalibConfig cfg_no = cfg;
  cfg_no.extrinsics.imu_to_pitch_link.apply_model_r_imu_compensation = false;
  SensorCalibrator cal_no(cfg_no);
  const RobotState st_no = cal_no.calibrate(p, 123);
  CHECK(st_no.valid);
  for (int i = 0; i < 3; ++i) {
    CHECK(nearf(st_no.accel_sf_body_ms2[i], static_cast<float>(a_body[i]), 1e-5f));
  }
  return true;
}

bool test_calibrator_attitude_signs(const CalibConfig& base) {
  CalibConfig cfg = base;
  auto& imu = cfg.extrinsics.imu_to_pitch_link;
  imu.R_pitch_from_imu = Eigen::Matrix3d::Identity();
  imu.gyro_bias_rads = {{0.0, 0.0, 0.0}};
  imu.accel_bias_ms2 = {{0.0, 0.0, 0.0}};
  imu.gyro_scale = {{1.0, 1.0, 1.0}};
  imu.accel_scale = {{1.0, 1.0, 1.0}};
  imu.apply_model_r_imu_compensation = false;
  SensorCalibrator cal(cfg);

  auto run_quat = [&](const std::array<float, 4>& q) {
    McuToHostPayload p = make_payload();
    p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid |
              real_comms::kFlagQuatValid;
    set_quat(p, q);
    p.yaw_imu_rad = 0.0f;
    p.pitch_imu_rad = 0.0f;
    return cal.calibrate(p, 1);
  };

  const double deg = kPi / 180.0;
  // Horizontal identity.
  {
    const RobotState st = run_quat({1.0f, 0.0f, 0.0f, 0.0f});
    CHECK(st.valid);
    CHECK(nearf(st.yaw_imu_rad, 0.0f, 1e-5f));
    CHECK(nearf(st.pitch_imu_rad, 0.0f, 1e-5f));
    CHECK(nearf(st.g_body[0], 0.0f, 1e-5f));
    CHECK(nearf(st.g_body[1], 0.0f, 1e-5f));
    CHECK(nearf(st.g_body[2], -1.0f, 1e-5f));
  }
  // Yaw +30 deg about +Z.
  {
    const RobotState st = run_quat(quat_from_axis_angle(0.0f, 0.0f, 1.0f, 30.0 * deg));
    CHECK(st.valid);
    CHECK(nearf(st.yaw_imu_rad, static_cast<float>(30.0 * deg), 1e-4f));
    CHECK(nearf(st.pitch_imu_rad, 0.0f, 1e-4f));
    CHECK(nearf(st.g_body[0], 0.0f, 1e-4f));
    CHECK(nearf(st.g_body[1], 0.0f, 1e-4f));
    CHECK(nearf(st.g_body[2], -1.0f, 1e-4f));
  }
  // Pitch up +20 deg: rotation about -Y by +20 deg.
  {
    const RobotState st =
        run_quat(quat_from_axis_angle(0.0f, -1.0f, 0.0f, 20.0 * deg));
    CHECK(st.valid);
    CHECK(nearf(st.yaw_imu_rad, 0.0f, 1e-4f));
    CHECK(nearf(st.pitch_imu_rad, static_cast<float>(20.0 * deg), 1e-4f));
    CHECK(nearf(st.g_body[0], static_cast<float>(-std::sin(20.0 * deg)), 1e-4f));
    CHECK(nearf(st.g_body[1], 0.0f, 1e-4f));
    CHECK(nearf(st.g_body[2], static_cast<float>(-std::cos(20.0 * deg)), 1e-4f));
  }
  // Fallback when quat_valid == 0.
  {
    McuToHostPayload p = make_payload();
    p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid;
    p.quat_wxyz[0] = std::numeric_limits<float>::quiet_NaN();
    p.yaw_imu_rad = static_cast<float>(30.0 * deg);
    p.pitch_imu_rad = static_cast<float>(20.0 * deg);
    const RobotState st = cal.calibrate(p, 2);
    CHECK(st.valid);
    CHECK(nearf(st.yaw_imu_rad, static_cast<float>(30.0 * deg), 1e-4f));
    CHECK(nearf(st.pitch_imu_rad, static_cast<float>(20.0 * deg), 1e-4f));
    CHECK(nearf(st.g_body[0], static_cast<float>(-std::sin(20.0 * deg)), 1e-4f));
    CHECK(nearf(st.g_body[1], 0.0f, 1e-4f));
    CHECK(nearf(st.g_body[2], static_cast<float>(-std::cos(20.0 * deg)), 1e-4f));
  }
  // quat_valid flag set but zero-length quaternion -> fallback too.
  {
    McuToHostPayload p = make_payload();
    p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid |
              real_comms::kFlagQuatValid;
    for (int i = 0; i < 4; ++i) p.quat_wxyz[i] = 0.0f;
    p.yaw_imu_rad = static_cast<float>(-12.0 * deg);
    p.pitch_imu_rad = static_cast<float>(5.0 * deg);
    const RobotState st = cal.calibrate(p, 3);
    CHECK(st.valid);
    CHECK(nearf(st.yaw_imu_rad, static_cast<float>(-12.0 * deg), 1e-4f));
    CHECK(nearf(st.pitch_imu_rad, static_cast<float>(5.0 * deg), 1e-4f));
  }
  return true;
}

bool test_calibrator_encoders_and_v_prev(const CalibConfig& base) {
  CalibConfig cfg = base;
  auto& enc = cfg.extrinsics.encoders;
  enc.yaw_sign_to_std_ccw = -1.0;
  enc.pitch_sign_to_std_elev_up = -1.0;
  enc.yaw_zero_offset_rad = 0.3;
  enc.pitch_zero_offset_rad = 0.2;
  const float init_v = static_cast<float>(cfg.timing.referee.v_prev_init_ms);

  SensorCalibrator cal(cfg);
  McuToHostPayload p = make_payload();
  p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid;
  p.yaw_enc_raw_rad = 4.0f;
  p.pitch_enc_raw_rad = -1.0f;
  p.v_prev_ms = 0.0f;  // invalid first packet -> init
  p.heat_remaining = 10.0f;

  RobotState st = cal.calibrate(p, 10);
  CHECK(st.valid);
  CHECK(nearf(st.yaw_enc_rad, static_cast<float>(wrap_pi(-1.0 * (4.0 - 0.3))), 1e-4f));
  CHECK(nearf(st.pitch_enc_rad, 1.2f, 1e-4f));
  CHECK(nearf(st.v_prev_ms, init_v));
  CHECK(nearf(st.heat_remaining, 10.0f));

  p.v_prev_ms = 26.0f;
  st = cal.calibrate(p, 11);
  CHECK(nearf(st.v_prev_ms, 26.0f));
  p.v_prev_ms = 99.0f;
  st = cal.calibrate(p, 12);
  CHECK(nearf(st.v_prev_ms, 26.0f));
  p.v_prev_ms = 0.0f;
  st = cal.calibrate(p, 13);
  CHECK(nearf(st.v_prev_ms, 26.0f));
  p.v_prev_ms = std::numeric_limits<float>::quiet_NaN();
  st = cal.calibrate(p, 14);
  CHECK(nearf(st.v_prev_ms, 26.0f));
  p.v_prev_ms = 20.0f;
  st = cal.calibrate(p, 15);
  CHECK(nearf(st.v_prev_ms, 20.0f));
  p.v_prev_ms = 14.9f;
  st = cal.calibrate(p, 16);
  CHECK(nearf(st.v_prev_ms, 20.0f));
  p.v_prev_ms = 30.0f;
  st = cal.calibrate(p, 17);
  CHECK(nearf(st.v_prev_ms, 30.0f));

  cal.reset();
  CHECK(nearf(cal.last_valid_v_prev_ms(), init_v));
  p.v_prev_ms = 0.0f;
  st = cal.calibrate(p, 18);
  CHECK(nearf(st.v_prev_ms, init_v));
  return true;
}

bool test_calibrator_enemy_color_mapping(const CalibConfig& base) {
  SensorCalibrator cal(base);
  auto color_for = [&](uint8_t raw_color) {
    McuToHostPayload p = make_payload();
    p.enemy_color = raw_color;
    p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid;
    return cal.calibrate(p, 100).enemy_color;
  };
  CHECK(color_for(0u) == real_aim::Color::RED);
  CHECK(color_for(1u) == real_aim::Color::BLUE);
  CHECK(color_for(2u) == real_aim::Color::EXTINGUISH);
  CHECK(color_for(3u) == real_aim::Color::EXTINGUISH);
  CHECK(color_for(255u) == real_aim::Color::EXTINGUISH);
  return true;
}

bool test_comms_manager_loopback(const CalibConfig& base) {
  CalibConfig cfg = base;
  cfg.runtime.comms.protocol_version = 1;
  cfg.runtime.comms.rx_timeout_ms = 5.0;
  auto mock = std::make_unique<MockTransport>();
  MockTransport* raw = mock.get();
  CommsManager mgr(cfg, std::move(mock));
  CHECK(mgr.start());

  McuToHostPayload p = make_payload();
  p.seq = 7;
  p.enemy_color = 1;
  p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid;
  p.yaw_imu_rad = 0.25f;
  p.pitch_imu_rad = 0.1f;
  p.chassis_pitch_tilt_rad = 0.02f;
  set_gyro(p, 0.0f, 0.0f, 0.0f);
  set_accel(p, 0.0f, 0.0f, 9.81f);
  p.v_prev_ms = 24.5f;
  p.heat_remaining = 80.0f;
  raw->push_rx(real_comms::encode_rx_frame(p));

  CHECK(wait_until([&] {
    const RobotState st = mgr.get_latest_state();
    return st.valid && st.rx_ts_ns > 0;
  }, 1000));

  RobotState state = mgr.get_latest_state();
  CHECK(state.valid);
  CHECK(state.rx_ts_ns > 0);
  CHECK(nearf(state.yaw_imu_rad, 0.25f));
  CHECK(nearf(state.pitch_imu_rad, 0.1f));
  CHECK(nearf(state.chassis_pitch_tilt_rad, 0.02f));
  CHECK(nearf(state.heat_remaining, 80.0f));
  CHECK(state.enemy_color == real_aim::Color::BLUE);
  CHECK(state.aim_enabled);

  GimbalCommand cmd{};
  cmd.control_active = true;
  cmd.yaw_cmd_rad = 0.5f;
  cmd.pitch_cmd_rad = -0.2f;
  cmd.fire = true;
  CHECK(mgr.send_command(cmd));
  const std::vector<uint8_t> tx = raw->tx_bytes();
  CHECK(tx.size() == real_comms::kHostToMcuFrameSize);
  HostToMcuPayload txp{};
  CHECK(real_comms::decode_tx_frame(tx.data(), tx.size(), txp));
  CHECK(txp.control_active == 1 && txp.fire == 1);
  CHECK(nearf(txp.yaw_cmd_rad, 0.5f) && nearf(txp.pitch_cmd_rad, -0.2f));
  CHECK(txp.reserved == 0);

  CommsStats stats = mgr.get_stats();
  CHECK(stats.rx_frames_ok >= 1);
  CHECK(stats.rx_eof_errors == 0);
  CHECK(stats.tx_frames_sent == 1);
  CHECK(stats.tx_errors == 0);

  // Simulate a read error and verify background reconnect + recovery.
  raw->fail_next_reads(1);
  CHECK(wait_until([&] { return mgr.get_stats().reconnect_count >= 1; }, 1500));
  McuToHostPayload p2 = p;
  p2.seq = 8;
  p2.yaw_imu_rad = 0.4f;
  p2.pitch_imu_rad = 0.12f;
  const uint64_t old_seq = state.rx_ts_ns;
  (void)old_seq;
  raw->push_rx(real_comms::encode_rx_frame(p2));
  CHECK(wait_until([&] {
    const RobotState st = mgr.get_latest_state();
    return st.valid && nearf(st.yaw_imu_rad, 0.4f, 1e-4f);
  }, 1500));

  mgr.stop();
  const CommsStats after = mgr.get_stats();
  CHECK(after.reconnect_count >= 1);
  CHECK(after.tx_frames_sent >= 1);
  CHECK(!mgr.send_command(cmd));
  CHECK(mgr.get_stats().tx_errors >= 1);
  return true;
}

bool test_protocol_v2_codec_and_crc(const CalibConfig&) {
  using real_comms::HostToMcuPayloadV2;
  using real_comms::McuToHostPayloadV2;

  const char* vector = "123456789";
  CHECK(real_comms::crc16_ccitt(reinterpret_cast<const uint8_t*>(vector), 9) == 0x29B1u);
  CHECK(real_comms::crc16_ccitt(nullptr, 0) == 0xFFFFu);

  CHECK(sizeof(HostToMcuPayloadV2) == 28);
  CHECK(sizeof(McuToHostPayloadV2) == 84);
  CHECK(real_comms::kHostToMcuPayloadV2Size == 28);
  CHECK(real_comms::kMcuToHostPayloadV2Size == 84);
  CHECK(real_comms::kHostToMcuFrameV2Size == 34);
  CHECK(real_comms::kMcuToHostFrameV2Size == 90);

  HostToMcuPayloadV2 tx{};
  tx.seq = 0x1234;
  tx.control_active = 1;
  tx.fire = 1;
  tx.flags = real_comms::kHostFlagFfValid | real_comms::kHostFlagFireEdge;
  tx.reserved = 0;
  tx.fire_req_id = 0xBEEF;
  tx.yaw_cmd_rad = 0.25f;
  tx.pitch_cmd_rad = -0.5f;
  tx.yaw_rate_ff_rads = 1.5f;
  tx.pitch_rate_ff_rads = -2.0f;
  tx.host_ts_us = 0x11223344u;

  const std::vector<uint8_t> txf = real_comms::encode_tx_frame_v2(tx);
  CHECK(txf.size() == 34);
  CHECK(txf[0] == 0xA5);
  CHECK(txf[1] == 0x02);
  CHECK(txf[2] == 28);
  CHECK(txf[3] == 0x34 && txf[4] == 0x12);  // little-endian seq
  CHECK(txf.back() == 0x5A);
  {
    const uint16_t crc = real_comms::crc16_ccitt(txf.data() + 1, 2 + 28);
    CHECK(txf[31] == static_cast<uint8_t>(crc & 0xFFu));
    CHECK(txf[32] == static_cast<uint8_t>((crc >> 8) & 0xFFu));
  }
  HostToMcuPayloadV2 tx_decoded{};
  CHECK(real_comms::decode_tx_frame_v2(txf.data(), txf.size(), tx_decoded));
  CHECK(tx_decoded.seq == tx.seq && tx_decoded.control_active == 1 &&
        tx_decoded.fire == 1 && tx_decoded.flags == tx.flags);
  CHECK(tx_decoded.reserved == 0 && tx_decoded.fire_req_id == tx.fire_req_id);
  CHECK(tx_decoded.yaw_cmd_rad == tx.yaw_cmd_rad &&
        tx_decoded.pitch_cmd_rad == tx.pitch_cmd_rad);
  CHECK(tx_decoded.yaw_rate_ff_rads == tx.yaw_rate_ff_rads &&
        tx_decoded.pitch_rate_ff_rads == tx.pitch_rate_ff_rads);
  CHECK(tx_decoded.host_ts_us == tx.host_ts_us);
  CHECK(!real_comms::decode_tx_frame_v2(txf.data(), txf.size() - 1, tx_decoded));
  CHECK(!real_comms::decode_tx_frame_v2(nullptr, txf.size(), tx_decoded));
  {
    std::vector<uint8_t> bad = txf;
    bad[10] ^= 0x01;  // single-bit flip in payload must fail CRC
    CHECK(!real_comms::decode_tx_frame_v2(bad.data(), bad.size(), tx_decoded));
  }

  McuToHostPayloadV2 rx{};
  rx.seq = 0x4321;
  rx.enemy_color = 1;
  rx.flags = 0x07;
  rx.quat_wxyz[0] = 1.0f;
  rx.quat_wxyz[1] = 0.0f;
  rx.quat_wxyz[2] = 0.0f;
  rx.quat_wxyz[3] = 0.0f;
  rx.yaw_imu_rad = 0.3f;
  rx.pitch_imu_rad = -0.1f;
  rx.chassis_pitch_tilt_rad = 0.02f;
  rx.gyro_raw_rads[0] = 1.0f;
  rx.gyro_raw_rads[1] = 2.0f;
  rx.gyro_raw_rads[2] = 3.0f;
  rx.accel_raw_ms2[0] = 0.1f;
  rx.accel_raw_ms2[1] = 0.2f;
  rx.accel_raw_ms2[2] = 9.81f;
  rx.yaw_enc_raw_rad = 0.4f;
  rx.pitch_enc_raw_rad = -0.2f;
  rx.v_prev_ms = 24.5f;
  rx.heat_remaining = 77.5f;
  rx.mcu_ts_us = 0xAABBCCDDu;
  rx.status_flags = real_comms::kMcuStatusFrictionReady |
                    real_comms::kMcuStatusFeederReady |
                    real_comms::kMcuStatusFfActive;
  rx.last_fire_ack_id = 0x1010;
  rx.shots_fired_count = 42;
  rx.error_code = 3;

  const std::vector<uint8_t> rxf = real_comms::encode_rx_frame_v2(rx);
  CHECK(rxf.size() == 90);
  CHECK(rxf[0] == 0xA5 && rxf[1] == 0x02 && rxf[2] == 84);
  CHECK(rxf.back() == 0x5A);
  McuToHostPayloadV2 rx_decoded{};
  CHECK(real_comms::decode_rx_frame_v2(rxf.data(), rxf.size(), rx_decoded));
  CHECK(rx_decoded.seq == rx.seq && rx_decoded.enemy_color == 1 &&
        rx_decoded.flags == 0x07);
  CHECK(rx_decoded.yaw_imu_rad == rx.yaw_imu_rad &&
        rx_decoded.pitch_imu_rad == rx.pitch_imu_rad);
  CHECK(rx_decoded.mcu_ts_us == rx.mcu_ts_us &&
        rx_decoded.status_flags == rx.status_flags);
  CHECK(rx_decoded.last_fire_ack_id == rx.last_fire_ack_id &&
        rx_decoded.shots_fired_count == rx.shots_fired_count &&
        rx_decoded.error_code == rx.error_code);
  {
    std::vector<uint8_t> bad = rxf;
    bad[40] ^= 0x01;  // single-bit payload flip
    CHECK(!real_comms::decode_rx_frame_v2(bad.data(), bad.size(), rx_decoded));
  }

  // StreamParser v2: fragmented stream with leading/between noise resyncs.
  StreamParser parser;
  parser.set_protocol_version(2);
  CHECK(parser.protocol_version() == 2);
  std::vector<uint8_t> stream;
  const std::vector<uint8_t> noise1 = {0x00, 0xA5, 0x11, 0x22, 0xA5};
  stream.insert(stream.end(), noise1.begin(), noise1.end());
  stream.insert(stream.end(), rxf.begin(), rxf.end());
  const std::vector<uint8_t> noise2 = {0xFF, 0x0D, 0x0A};
  stream.insert(stream.end(), noise2.begin(), noise2.end());
  McuToHostPayloadV2 rx2 = rx;
  rx2.seq = 0x4322;
  rx2.yaw_imu_rad = 0.55f;
  const std::vector<uint8_t> rxf2 = real_comms::encode_rx_frame_v2(rx2);
  stream.insert(stream.end(), rxf2.begin(), rxf2.end());
  std::size_t pos = 0;
  std::size_t chunk = 1;
  while (pos < stream.size()) {
    const std::size_t take = std::min(chunk, stream.size() - pos);
    parser.feed(stream.data() + pos, take);
    pos += take;
    chunk = (chunk % 7) + 1;
  }
  const auto got = parser.take_payloads_v2();
  CHECK(got.size() == 2);
  CHECK(got[0].seq == rx.seq && got[0].yaw_imu_rad == rx.yaw_imu_rad);
  CHECK(got[1].seq == rx2.seq && got[1].yaw_imu_rad == rx2.yaw_imu_rad);
  CHECK(parser.rx_frames_ok() == 2);

  // Single-bit flip in a v2 frame: rejected with rx_crc_errors increment and
  // parser resynchronizes on the following valid frame.
  StreamParser corrupt;
  corrupt.set_protocol_version(2);
  std::vector<uint8_t> bad_rx = rxf;
  bad_rx[20] ^= 0x01;
  corrupt.feed(bad_rx);
  CHECK(corrupt.rx_frames_ok() == 0);
  CHECK(corrupt.rx_crc_errors() >= 1);
  McuToHostPayloadV2 out{};
  CHECK(!corrupt.pop_payload_v2(out));
  corrupt.feed(rxf2);
  CHECK(corrupt.rx_frames_ok() == 1);
  CHECK(corrupt.pop_payload_v2(out));
  CHECK(out.seq == rx2.seq);

  // Clean v2 stream: zero CRC/EOF errors.
  StreamParser clean;
  clean.set_protocol_version(2);
  clean.feed(rxf);
  clean.feed(rxf2);
  const auto clean_got = clean.take_payloads_v2();
  CHECK(clean_got.size() == 2);
  CHECK(clean.rx_frames_ok() == 2);
  CHECK(clean.rx_crc_errors() == 0);
  CHECK(clean.rx_eof_errors() == 0);

  // Default parser remains v1; v2 frames must not be mistaken for v1 frames.
  StreamParser v1_parser;
  CHECK(v1_parser.protocol_version() == 1);
  v1_parser.feed(rxf);
  CHECK(v1_parser.rx_frames_ok() == 0);
  return true;
}

bool test_protocol_compat_helpers(const CalibConfig&) {
  using real_comms::McuToHostPayloadV2;

  McuToHostPayload ref = make_payload();
  ref.seq = 0x2345;
  ref.enemy_color = 1;
  ref.flags = 0x05;
  set_quat(ref, {0.8f, -0.1f, 0.2f, 0.3f});
  ref.yaw_imu_rad = 0.45f;
  ref.pitch_imu_rad = -0.12f;
  ref.chassis_pitch_tilt_rad = 0.03f;
  set_gyro(ref, 0.5f, -1.5f, 2.5f);
  set_accel(ref, 0.1f, -0.2f, 9.81f);
  ref.yaw_enc_raw_rad = 0.7f;
  ref.pitch_enc_raw_rad = -0.35f;
  ref.v_prev_ms = 23.75f;
  ref.heat_remaining = 88.0f;

  McuToHostPayloadV2 v2{};
  std::memcpy(&v2, &ref, sizeof(ref));
  v2.mcu_ts_us = 0xDEAD0001u;
  v2.status_flags = real_comms::kMcuStatusFrictionReady |
                    real_comms::kMcuStatusFeederReady |
                    real_comms::kMcuStatusFfActive;
  v2.last_fire_ack_id = 0x00A5;
  v2.shots_fired_count = 17;
  v2.error_code = 2;

  // Projection is lossless over the 0..71 prefix.
  const McuToHostPayload projected = real_comms::to_v1_payload(v2);
  CHECK(payload_fields_equal(projected, ref));

  // v1 mode: pops into out_v1 and zero-fills optional out_v2.
  {
    StreamParser parser;
    CHECK(parser.protocol_version() == 1);
    parser.feed(real_comms::encode_rx_frame(ref));
    McuToHostPayload out{};
    McuToHostPayloadV2 out_v2{};
    out_v2.error_code = 0xFFFF;
    CHECK(real_comms::pop_payload_compat(parser, out, &out_v2));
    CHECK(payload_fields_equal(out, ref));
    CHECK(out_v2.seq == 0 && out_v2.mcu_ts_us == 0 && out_v2.error_code == 0);
    CHECK(!real_comms::pop_payload_compat(parser, out, &out_v2));
  }

  // v2 mode: fills both out_v1 (projected) and optional out_v2 (full payload).
  {
    StreamParser parser;
    parser.set_protocol_version(2);
    parser.feed(real_comms::encode_rx_frame_v2(v2));
    McuToHostPayload out{};
    McuToHostPayloadV2 out_v2{};
    CHECK(real_comms::pop_payload_compat(parser, out, &out_v2));
    CHECK(payload_fields_equal(out, ref));
    CHECK(out_v2.mcu_ts_us == v2.mcu_ts_us);
    CHECK(out_v2.status_flags == v2.status_flags);
    CHECK(out_v2.last_fire_ack_id == v2.last_fire_ack_id);
    CHECK(out_v2.shots_fired_count == v2.shots_fired_count);
    CHECK(out_v2.error_code == v2.error_code);
    CHECK(!real_comms::pop_payload_compat(parser, out, &out_v2));

    McuToHostPayloadV2 v2_b = v2;
    v2_b.seq = 0x2346;
    v2_b.yaw_imu_rad = 0.9f;
    parser.feed(real_comms::encode_rx_frame_v2(v2_b));
    McuToHostPayload out_b{};
    CHECK(real_comms::pop_payload_compat(parser, out_b));
    CHECK(out_b.seq == 0x2346);
    CHECK(nearf(out_b.yaw_imu_rad, 0.9f));
  }

  // v2 frame on a v1 parser is not exposed through the compat helper.
  {
    StreamParser parser;
    parser.feed(real_comms::encode_rx_frame_v2(v2));
    McuToHostPayload out{};
    CHECK(!real_comms::pop_payload_compat(parser, out));
  }
  return true;
}

bool test_comms_manager_v2_tx_and_rx(const CalibConfig& base) {
  using real_comms::HostToMcuPayloadV2;
  using real_comms::McuToHostPayloadV2;

  CalibConfig cfg = base;
  cfg.runtime.comms.protocol_version = 2;
  cfg.runtime.comms.rx_timeout_ms = 5.0;
  cfg.runtime.comms.tx_yaw_sign = -1.0;
  cfg.runtime.comms.tx_pitch_sign = 1.0;
  cfg.runtime.comms.tx_yaw_offset_rad = 0.3;
  cfg.runtime.comms.tx_pitch_offset_rad = -0.1;
  auto mock = std::make_unique<MockTransport>();
  MockTransport* raw = mock.get();
  CommsManager mgr(cfg, std::move(mock));
  CHECK(mgr.start());

  GimbalCommand cmd{};
  cmd.control_active = true;
  cmd.fire = true;
  cmd.yaw_cmd_rad = 0.5f;
  cmd.pitch_cmd_rad = -0.2f;
  CHECK(mgr.send_command_with_ff(cmd, 1.2f, -0.4f, true, 0x1234));

  std::vector<uint8_t> tx = raw->tx_bytes();
  CHECK(tx.size() == real_comms::kHostToMcuFrameV2Size);
  HostToMcuPayloadV2 p{};
  CHECK(real_comms::decode_tx_frame_v2(tx.data(), tx.size(), p));
  CHECK(p.control_active == 1 && p.fire == 1);
  CHECK((p.flags & real_comms::kHostFlagFfValid) != 0);
  CHECK((p.flags & real_comms::kHostFlagFireEdge) != 0);
  CHECK(p.reserved == 0);
  CHECK(p.fire_req_id == 0x1234);
  CHECK(nearf(p.yaw_cmd_rad, static_cast<float>(wrap_pi(-1.0 * 0.5 + 0.3))));
  CHECK(nearf(p.pitch_cmd_rad, -0.2f - 0.1f));
  // Feedforward rates: sign applied, angle offsets NOT applied.
  CHECK(nearf(p.yaw_rate_ff_rads, -1.2f));
  CHECK(nearf(p.pitch_rate_ff_rads, -0.4f));
  CHECK(p.host_ts_us > 0);

  // Holding fire does not re-assert fire_edge.
  CHECK(mgr.send_command_with_ff(cmd, 0.0f, 0.0f, false, 0x1235));
  tx = raw->tx_bytes();
  CHECK(tx.size() == 2 * real_comms::kHostToMcuFrameV2Size);
  HostToMcuPayloadV2 p2{};
  CHECK(real_comms::decode_tx_frame_v2(
      tx.data() + real_comms::kHostToMcuFrameV2Size,
      real_comms::kHostToMcuFrameV2Size, p2));
  CHECK((p2.flags & real_comms::kHostFlagFfValid) == 0);
  CHECK((p2.flags & real_comms::kHostFlagFireEdge) == 0);
  CHECK(p2.seq == static_cast<uint16_t>(p.seq + 1));

  // Plain send_command also emits a valid v2 frame.
  GimbalCommand plain{};
  plain.control_active = true;
  plain.yaw_cmd_rad = 0.1f;
  plain.pitch_cmd_rad = 0.05f;
  CHECK(mgr.send_command(plain));
  tx = raw->tx_bytes();
  CHECK(tx.size() == 3 * real_comms::kHostToMcuFrameV2Size);
  HostToMcuPayloadV2 p3{};
  CHECK(real_comms::decode_tx_frame_v2(
      tx.data() + 2 * real_comms::kHostToMcuFrameV2Size,
      real_comms::kHostToMcuFrameV2Size, p3));
  CHECK(p3.control_active == 1 && p3.fire == 0);
  CHECK((p3.flags & real_comms::kHostFlagFfValid) == 0);
  CHECK(p3.yaw_rate_ff_rads == 0.0f && p3.pitch_rate_ff_rads == 0.0f);

  // RX v2 path feeds the calibrator and stats.
  McuToHostPayloadV2 rx{};
  rx.seq = 7;
  rx.enemy_color = 1;
  rx.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid;
  rx.quat_wxyz[0] = 1.0f;
  rx.quat_wxyz[1] = 0.0f;
  rx.quat_wxyz[2] = 0.0f;
  rx.quat_wxyz[3] = 0.0f;
  rx.yaw_imu_rad = 0.25f;
  rx.pitch_imu_rad = 0.1f;
  rx.chassis_pitch_tilt_rad = 0.02f;
  rx.accel_raw_ms2[2] = 9.81f;
  rx.v_prev_ms = 24.5f;
  rx.heat_remaining = 80.0f;
  rx.mcu_ts_us = 1234567u;
  rx.status_flags = real_comms::kMcuStatusFrictionReady |
                    real_comms::kMcuStatusFeederReady |
                    real_comms::kMcuStatusFfActive;
  rx.last_fire_ack_id = 0x1234;
  rx.shots_fired_count = 42;
  rx.error_code = 0;
  raw->push_rx(real_comms::encode_rx_frame_v2(rx));
  CHECK(wait_until([&] {
    const RobotState st = mgr.get_latest_state();
    return st.valid && st.rx_ts_ns > 0;
  }, 1000));
  const RobotState st = mgr.get_latest_state();
  CHECK(st.valid);
  CHECK(nearf(st.yaw_imu_rad, 0.25f, 1e-4f));
  CHECK(nearf(st.pitch_imu_rad, 0.1f, 1e-4f));
  CHECK(nearf(st.heat_remaining, 80.0f));
  const real_comms::McuV2Status v2st = mgr.get_latest_v2_status();
  CHECK(v2st.valid);
  CHECK(v2st.mcu_ts_us == 1234567u);
  CHECK((v2st.status_flags & real_comms::kMcuStatusFfActive) != 0);
  CHECK(v2st.last_fire_ack_id == 0x1234);
  CHECK(v2st.shots_fired_count == 42);
  CHECK(v2st.error_code == 0);
  const CommsStats stats = mgr.get_stats();
  CHECK(stats.rx_frames_ok >= 1);
  CHECK(stats.rx_crc_errors == 0);
  CHECK(stats.rx_eof_errors == 0);
  mgr.stop();
  return true;
}

bool test_comms_manager_imu_history(const CalibConfig& base) {
  CalibConfig cfg = base;
  cfg.runtime.comms.protocol_version = 1;
  cfg.runtime.comms.rx_timeout_ms = 5.0;
  cfg.timing.imu.packet_rate_hz = 1000.0;
  auto mock = std::make_unique<MockTransport>();
  MockTransport* raw = mock.get();
  CommsManager mgr(cfg, std::move(mock));
  CHECK(mgr.start());

  const double deg = kPi / 180.0;
  auto make_frame = [&](uint16_t seq, double pitch_deg) {
    McuToHostPayload p = make_payload();
    p.seq = seq;
    p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid;
    p.pitch_imu_rad = static_cast<float>(pitch_deg * deg);
    p.accel_raw_ms2[0] = 0.0f;
    p.accel_raw_ms2[1] = 0.0f;
    p.accel_raw_ms2[2] = 9.81f;
    return p;
  };
  auto append = [](std::vector<uint8_t>& dst, const McuToHostPayload& p) {
    const auto f = real_comms::encode_rx_frame(p);
    dst.insert(dst.end(), f.begin(), f.end());
  };

  // Three coalesced frames in one read_some(): seq 20(-60 deg), 21(0), 22(+60).
  std::vector<uint8_t> batch;
  append(batch, make_frame(20, -60.0));
  append(batch, make_frame(21, 0.0));
  append(batch, make_frame(22, 60.0));
  raw->push_rx(batch);
  CHECK(wait_until([&] {
    const RobotState st = mgr.get_latest_state();
    return st.valid && nearf(st.pitch_imu_rad, static_cast<float>(60.0 * deg), 1e-4f);
  }, 1000));
  const RobotState st = mgr.get_latest_state();
  const int64_t t_newest = st.rx_ts_ns;
  CHECK(t_newest > 0);

  Eigen::Vector3f g;
  // Exact newest sample (+60 deg): (-sin60, 0, -cos60).
  CHECK(mgr.query_g_body_at(t_newest, g));
  CHECK(nearf(g.x(), static_cast<float>(-std::sin(60.0 * deg)), 1e-3f));
  CHECK(nearf(g.y(), 0.0f, 1e-3f));
  CHECK(nearf(g.z(), static_cast<float>(-std::cos(60.0 * deg)), 1e-3f));
  CHECK(nearf(g.norm(), 1.0f, 1e-4f));

  // Back-extrapolated 1 ms earlier -> seq 21 (0 deg): (0, 0, -1).
  CHECK(mgr.query_g_body_at(t_newest - 1'000'000LL, g));
  CHECK(nearf(g.x(), 0.0f, 1e-3f));
  CHECK(nearf(g.z(), -1.0f, 1e-3f));

  // Midpoint between seq 20(-60) and seq 21(0) -> -30 deg, re-normalized.
  CHECK(mgr.query_g_body_at(t_newest - 1'500'000LL, g));
  CHECK(nearf(g.x(), static_cast<float>(std::sin(30.0 * deg)), 1e-3f));
  CHECK(nearf(g.z(), static_cast<float>(-std::cos(30.0 * deg)), 1e-3f));
  CHECK(nearf(g.norm(), 1.0f, 1e-4f));

  // Slightly-newer samples (<=15 ms) fall back to latest; >15 ms rejected.
  CHECK(mgr.query_g_body_at(t_newest + 10'000'000LL, g));
  CHECK(nearf(g.x(), static_cast<float>(-std::sin(60.0 * deg)), 1e-3f));
  CHECK(nearf(g.norm(), 1.0f, 1e-4f));
  CHECK(!mgr.query_g_body_at(t_newest + 20'000'000LL, g));
  // Stale query (>50 ms older than latest) rejected.
  CHECK(!mgr.query_g_body_at(t_newest - 60'000'000LL, g));

  // Gap > 25 ms between batches: queries inside the hole must be rejected.
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  std::vector<uint8_t> batch2;
  append(batch2, make_frame(23, 10.0));
  append(batch2, make_frame(24, 10.0));
  append(batch2, make_frame(25, 10.0));
  raw->push_rx(batch2);
  CHECK(wait_until([&] {
    const RobotState s = mgr.get_latest_state();
    return nearf(s.pitch_imu_rad, static_cast<float>(10.0 * deg), 1e-4f);
  }, 1000));
  const int64_t t_batch2 = mgr.get_latest_state().rx_ts_ns;
  CHECK(t_batch2 - t_newest > 25'000'000LL);
  CHECK(!mgr.query_g_body_at(t_newest + 5'000'000LL, g));

  // Reconnect increments session_epoch: pre-reconnect timestamps are rejected.
  const int64_t t_pre_reconnect = mgr.get_latest_state().rx_ts_ns;
  raw->fail_next_reads(1);
  CHECK(wait_until([&] { return mgr.get_stats().reconnect_count >= 1; }, 1500));
  CHECK(!mgr.query_g_body_at(t_pre_reconnect, g));

  // New session works again after a fresh frame.
  raw->push_rx(real_comms::encode_rx_frame(make_frame(40, 30.0)));
  CHECK(wait_until([&] {
    const RobotState s = mgr.get_latest_state();
    return nearf(s.pitch_imu_rad, static_cast<float>(30.0 * deg), 1e-4f);
  }, 1500));
  const RobotState st_new = mgr.get_latest_state();
  CHECK(mgr.query_g_body_at(st_new.rx_ts_ns, g));
  CHECK(nearf(g.x(), static_cast<float>(-std::sin(30.0 * deg)), 1e-3f));
  CHECK(nearf(g.z(), static_cast<float>(-std::cos(30.0 * deg)), 1e-3f));
  CHECK(nearf(g.norm(), 1.0f, 1e-4f));
  CHECK(!mgr.query_g_body_at(t_pre_reconnect, g));

  mgr.stop();
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cfg_path = (argc > 1) ? argv[1] : "configs/robot_calib.yaml";
  CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(cfg_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config " << cfg_path << ": " << e.what() << "\n";
    return 2;
  }

  struct Case {
    const char* name;
    bool (*fn)(const CalibConfig&);
  };
  const Case cases[] = {
      {"protocol_codec", test_protocol_codec},
      {"stream_parser_fragmentation", test_stream_parser_fragmentation},
      {"calibrator_imu_transform", test_calibrator_imu_transform},
      {"calibrator_attitude_signs", test_calibrator_attitude_signs},
      {"calibrator_encoders_and_v_prev", test_calibrator_encoders_and_v_prev},
      {"calibrator_enemy_color_mapping", test_calibrator_enemy_color_mapping},
      {"comms_manager_loopback", test_comms_manager_loopback},
      {"protocol_v2_codec_and_crc", test_protocol_v2_codec_and_crc},
      {"protocol_compat_helpers", test_protocol_compat_helpers},
      {"comms_manager_v2_tx_and_rx", test_comms_manager_v2_tx_and_rx},
      {"comms_manager_imu_history", test_comms_manager_imu_history},
  };
  int passed = 0;
  int total = 0;
  for (const auto& c : cases) {
    ++total;
    const bool ok = c.fn(cfg);
    if (ok) {
      ++passed;
      std::cout << "[PASS] comms/" << c.name << "\n";
    } else {
      std::cerr << "[FAIL] comms/" << c.name << "\n";
    }
  }
  std::cout << "comms_module: " << passed << "/" << total << " passed\n";
  return (passed == total) ? 0 : 1;
}
