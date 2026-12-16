#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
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

#include <Eigen/Dense>
#include <opencv2/core.hpp>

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
             const std::array<float, 685>&,
             std::array<float, 3>& action_mean,
             std::array<float, 15>& est_pred,
             std::array<float, 685>& h_out) override {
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
  CHECK(cstats.rx_crc_errors == 0);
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
  const bool ok = test_full_chain_integration(cfg);
  if (ok) {
    std::cout << "[PASS] app_integration/full_chain_30_ticks\n";
    std::cout << "app_integration: 1/1 passed\n";
    return 0;
  }
  std::cerr << "[FAIL] app_integration/full_chain_30_ticks\n";
  std::cout << "app_integration: 0/1 passed\n";
  return 1;
}
