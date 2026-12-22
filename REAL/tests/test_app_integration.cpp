#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <sys/wait.h>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "comms/comms_manager.hpp"
#include "comms/protocol.hpp"
#include "comms/transport.hpp"
#include "control/safety_guard.hpp"
#include "policy/policy_backend.hpp"
#include "policy/policy_runner.hpp"
#include "telemetry/blackbox_format.hpp"
#include "telemetry/blackbox_logger.hpp"
#include "vision/vision_pipeline.hpp"
#include "vision/vision_types.hpp"

namespace {

using real_aim::BlackBoxFrame;
using real_aim::CalibConfig;
using real_aim::GimbalCommand;
using real_aim::PolicyOutput;
using real_aim::RobotState;
using real_aim::VisionPacket;
using real_comms::ByteTransport;
using real_comms::CommsManager;
using real_comms::HostToMcuPayload;
using real_comms::McuToHostPayload;
using real_policy::PolicyBackend;
using real_policy::PolicyRunner;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";     \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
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

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool open_ = false;
  std::deque<uint8_t> rx_;
  std::vector<uint8_t> tx_;
};

class PeriodicFeeder {
 public:
  template <typename F>
  explicit PeriodicFeeder(F&& f) {
    thread_ = std::thread([this, fn = std::forward<F>(f)]() mutable {
      while (running_.load(std::memory_order_acquire)) {
        fn();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });
  }

  ~PeriodicFeeder() {
    stop();
  }

  void stop() {
    running_.store(false, std::memory_order_release);
    if (thread_.joinable()) thread_.join();
  }

 private:
  std::atomic<bool> running_{true};
  std::thread thread_;
};

class MockBackend : public PolicyBackend {
 public:
  bool load(const CalibConfig&, std::string*) override {
    loaded_ = true;
    return true;
  }
  bool is_loaded() const override { return loaded_; }
  bool infer(const std::array<float, 78>&,
             const std::array<float, real_policy::kHiddenDim>&,
             std::array<float, 3>& action_mean,
             std::array<float, 15>& est_pred,
             std::array<float, real_policy::kHiddenDim>& h_out) override {
    action_mean = {{0.02f, -0.01f, 0.1f}};
    est_pred.fill(0.0f);
    h_out.fill(0.05f);
    return true;
  }

 private:
  bool loaded_ = false;
};

Eigen::Matrix3d frontal_orientation() {
  Eigen::Matrix3d R;
  R.col(0) = Eigen::Vector3d(0.0, -1.0, 0.0);
  R.col(1) = Eigen::Vector3d(0.0, 0.0, 1.0);
  R.col(2) = Eigen::Vector3d(-1.0, 0.0, 0.0);
  return R;
}

real_vision::Armor make_synthetic_armor(const real_aim::VisionConfig& cfg) {
  const real_aim::CameraIntrinsics& intr = cfg.camera.intrinsics;
  const double half_w = cfg.armor_width(real_aim::ArmorType::SMALL) * 0.5;
  const double half_h = cfg.lightbar_height(real_aim::ArmorType::SMALL) * 0.5;
  const std::array<Eigen::Vector3d, 4> obj_pts = {
      Eigen::Vector3d(-half_w, half_h, 0.0),
      Eigen::Vector3d(half_w, half_h, 0.0),
      Eigen::Vector3d(half_w, -half_h, 0.0),
      Eigen::Vector3d(-half_w, -half_h, 0.0),
  };
  const Eigen::Matrix3d R_body_armor = frontal_orientation();
  const Eigen::Matrix3d R_pb = cfg.camera_extrinsic.R_pitch_from_camera;
  const Eigen::Vector3d p_body(2.0, 0.0, 0.0);

  real_vision::Armor armor;
  armor.color = real_aim::Color::RED;
  armor.type = real_aim::ArmorType::SMALL;
  armor.name = real_aim::ArmorName::THREE;
  armor.confidence = 1.0f;
  for (std::size_t i = 0; i < 4; ++i) {
    const Eigen::Vector3d p = p_body + R_body_armor * obj_pts[i];
    const Eigen::Vector3d p_cv = R_pb.transpose() * p;
    const double z = p_cv.z();
    const double u = intr.fx * (p_cv.x() / z) + intr.cx;
    const double v = intr.fy * (p_cv.y() / z) + intr.cy;
    armor.lightbar_pts_px[i] = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
  }
  return armor;
}

std::filesystem::path make_temp_dir() {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("real_app_integration_" + std::to_string(ns));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  ec.clear();
  std::filesystem::create_directories(dir, ec);
  return dir;
}

McuToHostPayload make_mcu_payload(uint16_t seq) {
  McuToHostPayload p{};
  p.seq = seq;
  p.enemy_color = 0;
  p.flags = real_comms::kFlagAimEnabled | real_comms::kFlagImuValid;
  p.quat_wxyz[0] = 1.0f;
  p.quat_wxyz[1] = 0.0f;
  p.quat_wxyz[2] = 0.0f;
  p.quat_wxyz[3] = 0.0f;
  p.yaw_imu_rad = 0.1f;
  p.pitch_imu_rad = 0.05f;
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

bool test_full_chain_integration(const CalibConfig& base) {
  const std::filesystem::path tmp = make_temp_dir();
  CalibConfig cfg = base;
  cfg.runtime.comms.rx_timeout_ms = 5.0;
  cfg.runtime.blackbox_log.enabled = true;
  cfg.runtime.blackbox_log.output_dir = tmp.string();
  cfg.runtime.blackbox_log.flush_interval_steps = 5;

  cfg.runtime.comms.protocol_version = 1;
  auto mock = std::make_unique<MockTransport>();
  MockTransport* raw = mock.get();
  CommsManager comms(cfg, std::move(mock));
  CHECK(comms.start());

  // Choose real ONNXRuntime policy when available; otherwise fall back to mock.
  std::unique_ptr<PolicyRunner> policy;
  {
    auto real_candidate = std::make_unique<PolicyRunner>(cfg);
    std::string err;
    if (real_candidate->initialize(&err) && real_candidate->is_ready()) {
      policy = std::move(real_candidate);
    } else {
      policy = std::make_unique<PolicyRunner>(cfg, std::make_unique<MockBackend>());
    }
  }
  CHECK(policy->is_ready());

  real_control::SafetyGuard guard(cfg);
  real_telemetry::BlackBoxLogger blackbox(cfg);
  real_vision::VisionPipeline vision(cfg.vision);
  CHECK(blackbox.start("integration"));
  const std::string bbx_path = blackbox.active_file_path();
  CHECK(!bbx_path.empty());

  // 1000 Hz synthetic MCU attitude stream fed through MockTransport.
  std::atomic<uint16_t> feeder_seq{0};
  PeriodicFeeder feeder([&] {
    const uint16_t seq = feeder_seq.fetch_add(1, std::memory_order_relaxed);
    raw->push_rx(real_comms::encode_rx_frame(make_mcu_payload(seq)));
  });

  CHECK(wait_until([&] {
    const RobotState st = comms.get_latest_state();
    return st.valid && st.rx_ts_ns > 0;
  }, 1000));

  const real_vision::Armor armor = make_synthetic_armor(cfg.vision);
  constexpr int kTicks = 30;
  std::vector<int64_t> expected_ts;
  std::vector<uint64_t> expected_vis_seq;
  expected_ts.reserve(kTicks);
  expected_vis_seq.reserve(kTicks);

  auto next_tick = std::chrono::steady_clock::now();
  for (int i = 0; i < kTicks; ++i) {
    const int64_t now_ns = steady_now_ns();
    const RobotState state = comms.get_latest_state();
    CHECK(state.valid);
    CHECK(now_ns - state.rx_ts_ns < 50'000'000LL);

    const Eigen::Vector3f g(state.g_body[0], state.g_body[1], state.g_body[2]);
    vision.update_g_body(g);
    vision.set_enemy_color(state.enemy_color);
    const VisionPacket vis = vision.process_detections({armor}, now_ns, g);
    CHECK(vis.has_valid_target);

    const PolicyOutput out = policy->step(vis, state, now_ns);
    const GimbalCommand cmd = guard.compute_command(out, state, vis, now_ns);
    if (cmd.fire) {
      policy->notify_fire_executed();
    }
    CHECK(comms.send_command(cmd));

    BlackBoxFrame frame{};
    frame.now_ns = now_ns;
    frame.vision = vis;
    frame.robot_state = state;
    frame.policy_output = out;
    frame.gimbal_command = cmd;
    CHECK(blackbox.record(frame));

    for (float a : out.action_mean) CHECK(std::isfinite(a));
    for (float e : out.est_pred) CHECK(std::isfinite(e));
    CHECK(std::isfinite(out.infer_ms));
    CHECK(std::isfinite(cmd.yaw_cmd_rad));
    CHECK(std::isfinite(cmd.pitch_cmd_rad));
    CHECK(state.rx_ts_ns > 0);
    for (float gv : state.g_body) CHECK(std::isfinite(gv));
    for (const auto& plate : vis.plates) {
      if (!std::isfinite(plate.valid)) return false;
      for (float c : plate.corners_norm) {
        if (!std::isfinite(c)) return false;
      }
    }

    expected_ts.push_back(now_ns);
    expected_vis_seq.push_back(vis.frame_seq);

    next_tick += std::chrono::milliseconds(10);
    const auto after = std::chrono::steady_clock::now();
    if (after > next_tick + std::chrono::milliseconds(10)) {
      next_tick = after;
    }
    std::this_thread::sleep_until(next_tick);
  }

  feeder.stop();
  blackbox.stop();
  vision.stop();
  comms.stop();

  // Verify 30 legal HOST_TO_MCU frames received by the mock MCU.
  const std::vector<uint8_t> tx = raw->tx_bytes();
  CHECK(tx.size() == static_cast<std::size_t>(kTicks) * real_comms::kHostToMcuFrameSize);
  for (int i = 0; i < kTicks; ++i) {
    HostToMcuPayload decoded{};
    const uint8_t* frame_ptr = tx.data() + static_cast<std::size_t>(i) * real_comms::kHostToMcuFrameSize;
    CHECK(real_comms::decode_tx_frame(frame_ptr, real_comms::kHostToMcuFrameSize, decoded));
    CHECK(decoded.reserved == 0);
  }
  const real_comms::CommsStats cstats = comms.get_stats();
  CHECK(cstats.tx_frames_sent == static_cast<uint64_t>(kTicks));
  CHECK(cstats.tx_errors == 0);
  CHECK(cstats.rx_frames_ok > 0);
  CHECK(cstats.rx_eof_errors == 0);

  // Verify black-box readback: 30 frames, monotonic frame_seq and timestamps.
  const real_telemetry::TelemetryStats tstats = blackbox.get_stats();
  CHECK(tstats.frames_recorded == static_cast<uint64_t>(kTicks));
  CHECK(tstats.frames_written == static_cast<uint64_t>(kTicks));
  CHECK(tstats.frames_dropped == 0);

  std::ifstream in(bbx_path, std::ios::binary);
  CHECK(in.is_open());
  real_telemetry::BlackBoxFileHeader hdr{};
  in.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
  CHECK(in.gcount() == static_cast<std::streamsize>(sizeof(hdr)));
  CHECK(std::memcmp(hdr.magic, "RLAIMBB1", 8) == 0);
  CHECK(hdr.version == real_telemetry::kBlackBoxVersion);
  CHECK(hdr.record_size == sizeof(BlackBoxFrame));
  CHECK(hdr.start_steady_ns > 0);

  int64_t prev_ts = 0;
  uint64_t prev_seq = 0;
  for (int i = 0; i < kTicks; ++i) {
    BlackBoxFrame got{};
    in.read(reinterpret_cast<char*>(&got), static_cast<std::streamsize>(sizeof(got)));
    CHECK(in.gcount() == static_cast<std::streamsize>(sizeof(got)));
    CHECK(got.now_ns == expected_ts[static_cast<std::size_t>(i)]);
    CHECK(got.vision.frame_seq == expected_vis_seq[static_cast<std::size_t>(i)]);
    CHECK(got.now_ns > prev_ts);
    CHECK(got.vision.frame_seq > prev_seq);
    for (float a : got.policy_output.action_mean) CHECK(std::isfinite(a));
    CHECK(std::isfinite(got.gimbal_command.yaw_cmd_rad));
    CHECK(std::isfinite(got.gimbal_command.pitch_cmd_rad));
    prev_ts = got.now_ns;
    prev_seq = got.vision.frame_seq;
  }
  char extra = 0;
  in.read(&extra, 1);
  CHECK(in.gcount() == 0);
  in.close();
  CHECK(std::filesystem::file_size(bbx_path) ==
        sizeof(real_telemetry::BlackBoxFileHeader) +
            static_cast<std::uintmax_t>(kTicks) * sizeof(BlackBoxFrame));

  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  return true;
}

bool test_mode_switch_clears_state_and_blocks_unauthorized(const CalibConfig& base) {
  CalibConfig cfg = base;
  cfg.runtime.comms.protocol_version = 1;
  cfg.runtime.comms.rx_timeout_ms = 5.0;
  cfg.runtime.blackbox_log.enabled = false;

  auto mock = std::make_unique<MockTransport>();
  MockTransport* raw = mock.get();
  CommsManager comms(cfg, std::move(mock));
  CHECK(comms.start());

  PolicyRunner policy(cfg, std::make_unique<MockBackend>());
  CHECK(policy.is_ready());
  real_control::SafetyGuard guard(cfg);
  real_vision::VisionPipeline vision(cfg.vision);

  std::atomic<uint16_t> feeder_seq{0};
  PeriodicFeeder feeder([&] {
    const uint16_t seq = feeder_seq.fetch_add(1, std::memory_order_relaxed);
    raw->push_rx(real_comms::encode_rx_frame(make_mcu_payload(seq)));
  });
  CHECK(wait_until([&] {
    const RobotState st = comms.get_latest_state();
    return st.valid && st.rx_ts_ns > 0;
  }, 1000));

  const real_vision::Armor armor = make_synthetic_armor(cfg.vision);
  const int64_t now_ns = steady_now_ns();
  const RobotState state = comms.get_latest_state();
  CHECK(state.valid && state.aim_enabled);
  const Eigen::Vector3f g(state.g_body[0], state.g_body[1], state.g_body[2]);
  vision.update_g_body(g);
  vision.set_enemy_color(state.enemy_color);

  const VisionPacket vis_lock = vision.process_detections({armor}, now_ns, g);
  CHECK(vis_lock.has_valid_target);
  CHECK(vis_lock.target_epoch >= 1);

  const PolicyOutput out_auto = policy.step(vis_lock, state, now_ns);
  CHECK(out_auto.inference_valid);
  const GimbalCommand cmd_auto =
      guard.compute_command(out_auto, state, vis_lock, now_ns);
  CHECK(std::isfinite(cmd_auto.yaw_cmd_rad));
  CHECK(std::isfinite(cmd_auto.pitch_cmd_rad));

  // Unauthorized paths must release control and never fire.
  RobotState disabled_state = state;
  disabled_state.aim_enabled = false;
  const GimbalCommand cmd_disabled =
      guard.compute_command(out_auto, disabled_state, vis_lock, now_ns + 1);
  CHECK(!cmd_disabled.control_active && !cmd_disabled.fire);
  CHECK(guard.last_status() == real_control::GuardStatus::AIM_DISABLED);

  RobotState invalid_state = state;
  invalid_state.valid = false;
  const GimbalCommand cmd_invalid =
      guard.compute_command(out_auto, invalid_state, vis_lock, now_ns + 2);
  CHECK(!cmd_invalid.control_active && !cmd_invalid.fire);
  CHECK(guard.last_status() == real_control::GuardStatus::IMU_STALE);

  // AUTO_AIM -> IDLE transition actions: clear hidden state, guard history and
  // vision target lock.
  const uint64_t resets_before = policy.hidden_reset_count();
  policy.reset();
  guard.reset();
  vision.reset_lock();
  CHECK(policy.hidden_reset_count() == resets_before + 1);
  CHECK(guard.last_status() == real_control::GuardStatus::OK);

  const VisionPacket vis_empty =
      vision.process_detections({}, now_ns + 10'000'000LL, g);
  CHECK(!vis_empty.has_valid_target);
  CHECK(vis_empty.locked_id == real_aim::ArmorName::NOT_ARMOR);
  CHECK(vis_empty.target_epoch > vis_lock.target_epoch);

  // IDLE -> AUTO_AIM: only a frame produced after latching enable_frame_seq
  // is accepted for the new session.
  const uint64_t enable_frame_seq = vis_empty.frame_seq;
  const VisionPacket vis_relock =
      vision.process_detections({armor}, now_ns + 20'000'000LL, g);
  CHECK(vis_relock.frame_seq > enable_frame_seq);
  CHECK(vis_relock.has_valid_target);
  CHECK(vis_relock.target_epoch > vis_empty.target_epoch);

  // Physical fire cooldown is preserved across policy.reset(); inference
  // resumes cleanly on the fresh frame.
  policy.notify_fire_executed();
  policy.reset();
  const PolicyOutput out_resume =
      policy.step(vis_relock, state, now_ns + 20'000'000LL);
  CHECK(out_resume.inference_valid);
  CHECK(out_resume.cooldown_steps > 0);

  // Even with a firing-valid policy output, invalid state cannot control/fire.
  const GimbalCommand cmd_invalid_after = guard.compute_command(
      out_resume, invalid_state, vis_relock, now_ns + 20'000'000LL);
  CHECK(!cmd_invalid_after.control_active && !cmd_invalid_after.fire);

  feeder.stop();
  vision.stop();
  comms.stop();
  return true;
}

struct TestPathCleanup {
  std::filesystem::path dir;
  std::string file;

  ~TestPathCleanup() {
    std::error_code ec;
    if (!file.empty()) {
      std::filesystem::remove(file, ec);
    }
    ec.clear();
    if (!dir.empty()) {
      std::filesystem::remove_all(dir, ec);
    }
  }
};

std::string shell_quote(const std::string& value) {
  std::string out = "'";
  for (char c : value) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out += c;
    }
  }
  out += "'";
  return out;
}

std::string extract_line_value(const std::string& text, const std::string& prefix) {
  const std::size_t pos = text.find(prefix);
  if (pos == std::string::npos) return {};
  const std::size_t start = pos + prefix.size();
  const std::size_t end = text.find('\n', start);
  std::string value =
      text.substr(start, end == std::string::npos ? std::string::npos : end - start);
  while (!value.empty() &&
         (value.back() == '\r' || value.back() == ' ' || value.back() == '\t')) {
    value.pop_back();
  }
  return value;
}

bool parse_token_uint(const std::string& text, const std::string& token,
                      uint64_t& out) {
  const std::size_t pos = text.find(token);
  if (pos == std::string::npos) return false;
  const std::size_t start = pos + token.size();
  std::size_t end = start;
  while (end < text.size() &&
         std::isdigit(static_cast<unsigned char>(text[end]))) {
    ++end;
  }
  if (end == start) return false;
  try {
    out = std::stoull(text.substr(start, end - start));
  } catch (const std::exception&) {
    return false;
  }
  return true;
}

bool run_app_capture(const std::string& cmd, std::string& output) {
  FILE* pipe = popen(cmd.c_str(), "r");
  if (pipe == nullptr) return false;
  char buffer[512];
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    output += buffer;
  }
  const int status = pclose(pipe);
  return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

bool write_synthetic_armor_video(const std::filesystem::path& path) {
  cv::VideoWriter writer;
  const int fourcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
  const cv::Size size(640, 480);
  if (!writer.open(path.string(), fourcc, 30.0, size) || !writer.isOpened()) {
    return false;
  }
  for (int i = 0; i < 15; ++i) {
    cv::Mat frame(size, CV_8UC3, cv::Scalar(24, 24, 28));
    const int cx = 320 + (i - 7) * 2;
    const int cy = 240;
    const int bar_w = 16;
    const int bar_h = 112;
    const int gap = 84;
    cv::rectangle(frame,
                  cv::Rect(cx - gap / 2 - bar_w, cy - bar_h / 2, bar_w, bar_h),
                  cv::Scalar(0, 0, 255), cv::FILLED);
    cv::rectangle(frame, cv::Rect(cx + gap / 2, cy - bar_h / 2, bar_w, bar_h),
                  cv::Scalar(0, 0, 255), cv::FILLED);
    cv::rectangle(frame, cv::Rect(cx - gap / 2, cy - 36, gap, 72),
                  cv::Scalar(25, 25, 85), cv::FILLED);
    writer.write(frame);
  }
  writer.release();
  std::error_code ec;
  return std::filesystem::exists(path, ec) &&
         std::filesystem::file_size(path, ec) > 0;
}

bool test_virtual_mcu_video_replay(const std::string& cfg_path,
                                   const std::filesystem::path& app_bin) {
  const std::filesystem::path tmp = make_temp_dir();
  TestPathCleanup cleanup;
  cleanup.dir = tmp;
  const std::filesystem::path video_path = tmp / "synthetic_red_armor.avi";
  CHECK(std::filesystem::exists(app_bin));
  CHECK(write_synthetic_armor_video(video_path));

  const std::string cmd =
      shell_quote(app_bin.string()) + " --config " + shell_quote(cfg_path) +
      " --virtual-mcu --enemy-color red --virtual-pitch-deg 5.0 --video " +
      shell_quote(video_path.string()) +
      " --video-fps 60 --steps 30 --session-tag video_test 2>&1";
  FILE* pipe = popen(cmd.c_str(), "r");
  CHECK(pipe != nullptr);
  std::string output;
  char buffer[512];
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    output += buffer;
  }
  const int status = pclose(pipe);
  if (!(WIFEXITED(status) && WEXITSTATUS(status) == 0)) {
    std::cerr << "real_aim_app failed (status=" << status << ")\n"
              << output << "\n";
    return false;
  }

  CHECK(output.find("video:") != std::string::npos);
  CHECK(output.find("[INFO] mode switch: IDLE -> AUTO_AIM") != std::string::npos);
  const std::size_t frames_pos = output.find("vision: frames=");
  CHECK(frames_pos != std::string::npos);
  const std::size_t num_start = frames_pos + std::string("vision: frames=").size();
  std::size_t num_end = num_start;
  while (num_end < output.size() &&
         std::isdigit(static_cast<unsigned char>(output[num_end]))) {
    ++num_end;
  }
  CHECK(num_end > num_start);
  const unsigned long long vision_frames =
      std::stoull(output.substr(num_start, num_end - num_start));
  CHECK(vision_frames > 0);

  const std::string bbx_path =
      extract_line_value(output, "blackbox logger started: ");
  CHECK(!bbx_path.empty() && bbx_path != "(disabled)");
  cleanup.file = bbx_path;
  CHECK(std::filesystem::exists(bbx_path));

  std::ifstream in(bbx_path, std::ios::binary);
  CHECK(in.is_open());
  real_telemetry::BlackBoxFileHeader hdr{};
  in.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
  CHECK(in.gcount() == static_cast<std::streamsize>(sizeof(hdr)));
  CHECK(std::memcmp(hdr.magic, "RLAIMBB1", 8) == 0);
  CHECK(hdr.version == real_telemetry::kBlackBoxVersion);
  CHECK(hdr.record_size == sizeof(BlackBoxFrame));
  const std::uintmax_t file_size = std::filesystem::file_size(bbx_path);
  CHECK(file_size >= sizeof(real_telemetry::BlackBoxFileHeader));
  CHECK((file_size - sizeof(real_telemetry::BlackBoxFileHeader)) %
            sizeof(BlackBoxFrame) ==
        0);
  const std::uintmax_t frame_count =
      (file_size - sizeof(real_telemetry::BlackBoxFileHeader)) /
      sizeof(BlackBoxFrame);
  CHECK(frame_count == 30);

  int64_t prev_ts = 0;
  for (std::uintmax_t i = 0; i < frame_count; ++i) {
    BlackBoxFrame got{};
    in.read(reinterpret_cast<char*>(&got), static_cast<std::streamsize>(sizeof(got)));
    CHECK(in.gcount() == static_cast<std::streamsize>(sizeof(got)));
    CHECK(got.now_ns > prev_ts);
    CHECK(std::isfinite(got.gimbal_command.yaw_cmd_rad));
    CHECK(std::isfinite(got.gimbal_command.pitch_cmd_rad));
    prev_ts = got.now_ns;
  }
  char extra = 0;
  in.read(&extra, 1);
  CHECK(in.gcount() == 0);
  return true;
}

bool test_dry_run_summary(const std::string& cfg_path,
                          const std::filesystem::path& app_bin) {
  CHECK(std::filesystem::exists(app_bin));
  const std::filesystem::path tmp = make_temp_dir();
  TestPathCleanup cleanup;
  cleanup.dir = tmp;
  const std::string cmd =
      shell_quote(app_bin.string()) + " --config " + shell_quote(cfg_path) +
      " --dry-run --steps 30 --session-tag task028_dry_run 2>&1";
  std::string output;
  if (!run_app_capture(cmd, output)) {
    std::cerr << "real_aim_app --dry-run failed\n" << output << "\n";
    return false;
  }
  CHECK(output.find("[INFO] mode switch: IDLE -> AUTO_AIM") != std::string::npos);
  uint64_t mode_switches = 0;
  uint64_t deadline_overruns = 0;
  uint64_t loop_overrun_ticks = 0;
  CHECK(parse_token_uint(output, "mode_switches=", mode_switches));
  CHECK(parse_token_uint(output, "deadline_overruns=", deadline_overruns));
  CHECK(parse_token_uint(output, "loop_overrun_ticks=", loop_overrun_ticks));
  CHECK(mode_switches >= 1);
  // No target in dry-run: guard/policy must not issue any release-exempt
  // control or fire request.
  uint64_t fire_requests = 0;
  CHECK(parse_token_uint(output, "fire: requests=", fire_requests));
  CHECK(fire_requests == 0);
  const std::string bbx_path =
      extract_line_value(output, "blackbox logger started: ");
  if (!bbx_path.empty() && bbx_path != "(disabled)") {
    cleanup.file = bbx_path;
  }
  return true;
}

bool test_v2_aux_dry_run(const std::string& cfg_path,
                         const std::filesystem::path& app_bin) {
  CHECK(std::filesystem::exists(app_bin));
  const std::filesystem::path tmp = make_temp_dir();
  TestPathCleanup cleanup;
  cleanup.dir = tmp;

  // Build a temp config with protocol_version: 2 and active_model: real2sim_ff65_15_aux.
  const CalibConfig base_cfg = real_aim::load_calib_config(cfg_path);
  const std::filesystem::path real_model_dir =
      std::filesystem::path(base_cfg.resolve_path("model"));
  std::error_code ec;
  std::filesystem::create_directory_symlink(real_model_dir, tmp / "model", ec);
  CHECK(!ec);
  std::ifstream in(cfg_path);
  CHECK(in.is_open());
  std::string yaml_text((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  auto replace_once = [](std::string& s, const std::string& from, const std::string& to) {
    const std::size_t pos = s.find(from);
    if (pos == std::string::npos) return false;
    s.replace(pos, from.size(), to);
    return true;
  };
  if (yaml_text.find("protocol_version: 2") == std::string::npos) {
    CHECK(replace_once(yaml_text, "protocol_version: 1", "protocol_version: 2"));
  }
  const std::filesystem::path v2_cfg = tmp / "robot_calib_v2_aux.yaml";
  {
    std::ofstream out(v2_cfg);
    out << yaml_text;
  }
  const std::string cmd =
      shell_quote(app_bin.string()) + " --config " + shell_quote(v2_cfg.string()) +
      " --dry-run --steps 30 --session-tag v2_aux_dry_run 2>&1";
  std::string output;
  if (!run_app_capture(cmd, output)) {
    std::cerr << "real_aim_app v2 aux --dry-run failed\n" << output << "\n";
    return false;
  }
  CHECK(output.find("protocol_version=2") != std::string::npos);
  CHECK(output.find("aux_ff=1") != std::string::npos);
  uint64_t rx_ok = 0;
  uint64_t rx_crc = 0;
  uint64_t tx_sent = 0;
  uint64_t tx_err = 0;
  CHECK(parse_token_uint(output, "rx_frames_ok=", rx_ok));
  CHECK(parse_token_uint(output, "rx_crc_errors=", rx_crc));
  CHECK(parse_token_uint(output, "tx_frames_sent=", tx_sent));
  CHECK(parse_token_uint(output, "tx_errors=", tx_err));
  CHECK(rx_ok > 0);
  CHECK(rx_crc == 0);
  CHECK(tx_sent >= 30);
  CHECK(tx_err == 0);
  const std::string bbx_path =
      extract_line_value(output, "blackbox logger started: ");
  if (!bbx_path.empty() && bbx_path != "(disabled)") {
    cleanup.file = bbx_path;
  }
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
  const bool full_chain_ok = test_full_chain_integration(cfg);
  if (full_chain_ok) {
    std::cout << "[PASS] app_integration/full_chain_30_ticks\n";
  } else {
    std::cerr << "[FAIL] app_integration/full_chain_30_ticks\n";
  }

  std::filesystem::path app_bin;
  {
    std::error_code ec;
    app_bin = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec || app_bin.empty()) {
      ec.clear();
      app_bin = std::filesystem::absolute(argv[0], ec);
    }
    app_bin = app_bin.parent_path() / "real_aim_app";
  }
  const bool mode_switch_ok =
      test_mode_switch_clears_state_and_blocks_unauthorized(cfg);
  if (mode_switch_ok) {
    std::cout << "[PASS] app_integration/mode_state_machine\n";
  } else {
    std::cerr << "[FAIL] app_integration/mode_state_machine\n";
  }

  const bool video_replay_ok = test_virtual_mcu_video_replay(cfg_path, app_bin);
  if (video_replay_ok) {
    std::cout << "[PASS] app_integration/virtual_mcu_video_replay\n";
  } else {
    std::cerr << "[FAIL] app_integration/virtual_mcu_video_replay\n";
  }

  const bool dry_run_ok = test_dry_run_summary(cfg_path, app_bin);
  if (dry_run_ok) {
    std::cout << "[PASS] app_integration/dry_run_summary\n";
  } else {
    std::cerr << "[FAIL] app_integration/dry_run_summary\n";
  }

  const bool v2_aux_ok = test_v2_aux_dry_run(cfg_path, app_bin);
  if (v2_aux_ok) {
    std::cout << "[PASS] app_integration/v2_aux_dry_run\n";
  } else {
    std::cerr << "[FAIL] app_integration/v2_aux_dry_run\n";
  }

  const int passed = (full_chain_ok ? 1 : 0) + (mode_switch_ok ? 1 : 0) +
                     (video_replay_ok ? 1 : 0) + (dry_run_ok ? 1 : 0) +
                     (v2_aux_ok ? 1 : 0);
  std::cout << "app_integration: " << passed << "/5 passed\n";
  return (full_chain_ok && mode_switch_ok && video_replay_ok && dry_run_ok && v2_aux_ok) ? 0 : 1;
}
