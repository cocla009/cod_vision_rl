#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "telemetry/blackbox_format.hpp"
#include "telemetry/blackbox_logger.hpp"

namespace {

using real_aim::BlackBoxFrame;
using real_aim::CalibConfig;
using real_telemetry::BlackBoxFileHeader;
using real_telemetry::BlackBoxLogger;
using real_telemetry::TelemetryStats;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";     \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

bool nearf(float a, float b, float tol = 1e-3f) {
  return std::fabs(a - b) <= tol;
}

std::filesystem::path make_temp_dir(const std::string& tag) {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("real_telemetry_test_" + tag + "_" + std::to_string(ns));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  ec.clear();
  std::filesystem::create_directories(dir, ec);
  return dir;
}

bool test_async_write_and_readback(const CalibConfig& base) {
  CalibConfig cfg = base;
  const std::filesystem::path tmp = make_temp_dir("normal");
  cfg.runtime.blackbox_log.enabled = true;
  cfg.runtime.blackbox_log.output_dir = tmp.string();
  cfg.runtime.blackbox_log.flush_interval_steps = 10;

  BlackBoxLogger logger(cfg, 2048);
  CHECK(logger.start("unit"));
  const std::string path = logger.active_file_path();
  CHECK(!path.empty());

  std::vector<BlackBoxFrame> frames(250);
  for (int i = 0; i < 250; ++i) {
    BlackBoxFrame& f = frames[static_cast<std::size_t>(i)];
    f = BlackBoxFrame{};
    f.now_ns = 1'000'000LL + static_cast<int64_t>(i) * 10'000'000LL;
    f.vision.frame_seq = static_cast<uint64_t>(i + 1);
    f.vision.exposure_ts_ns = f.now_ns - 20'000'000LL;
    f.vision.plates[0].valid = 1.0f;
    f.vision.plates[0].corners_norm[0] = 0.01f * static_cast<float>(i);
    f.vision.armor_size = 0.135f;
    f.vision.cls_onehot = {{1.0f, 0.0f, 0.0f}};
    f.vision.target_epoch = static_cast<uint64_t>(i / 50 + 1);
    f.vision.has_valid_target = (i % 3) != 0;
    f.robot_state.rx_ts_ns = f.now_ns - 5'000'000LL;
    f.robot_state.valid = true;
    f.robot_state.yaw_imu_rad = 0.001f * static_cast<float>(i);
    f.robot_state.pitch_imu_rad = 0.02f;
    f.policy_output.action_mean = {{0.1f, -0.2f, 0.3f}};
    f.policy_output.infer_ms = 0.5f + 0.01f * static_cast<float>(i);
    f.policy_output.fire_ready = (i % 5) == 0;
    f.policy_output.cooldown_steps = i % 6;
    f.gimbal_command.control_active = true;
    f.gimbal_command.yaw_cmd_rad = 0.002f * static_cast<float>(i);
    f.gimbal_command.pitch_cmd_rad = 0.03f;
    f.gimbal_command.fire = (i % 5) == 0;
    CHECK(logger.record(f));
  }
  logger.stop();
  logger.stop();  // idempotent

  const TelemetryStats stats = logger.get_stats();
  CHECK(stats.frames_recorded == 250);
  CHECK(stats.frames_written == 250);
  CHECK(stats.frames_dropped == 0);

  std::ifstream in(path, std::ios::binary);
  CHECK(in.is_open());
  BlackBoxFileHeader hdr{};
  in.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
  CHECK(in.gcount() == static_cast<std::streamsize>(sizeof(hdr)));
  CHECK(std::memcmp(hdr.magic, "RLAIMBB1", 8) == 0);
  CHECK(hdr.version == real_telemetry::kBlackBoxVersion);
  CHECK(hdr.record_size == sizeof(BlackBoxFrame));
  CHECK(hdr.start_steady_ns > 0);
  for (uint8_t b : hdr.reserved) CHECK(b == 0);

  for (int i = 0; i < 250; ++i) {
    BlackBoxFrame got{};
    in.read(reinterpret_cast<char*>(&got), static_cast<std::streamsize>(sizeof(got)));
    CHECK(in.gcount() == static_cast<std::streamsize>(sizeof(got)));
    const BlackBoxFrame& exp = frames[static_cast<std::size_t>(i)];
    CHECK(got.now_ns == exp.now_ns);
    CHECK(got.vision.frame_seq == exp.vision.frame_seq);
    CHECK(got.vision.exposure_ts_ns == exp.vision.exposure_ts_ns);
    CHECK(got.vision.plates[0].valid == exp.vision.plates[0].valid);
    CHECK(got.vision.plates[0].corners_norm[0] == exp.vision.plates[0].corners_norm[0]);
    CHECK(got.vision.armor_size == exp.vision.armor_size);
    CHECK(got.vision.cls_onehot == exp.vision.cls_onehot);
    CHECK(got.vision.target_epoch == exp.vision.target_epoch);
    CHECK(got.vision.has_valid_target == exp.vision.has_valid_target);
    CHECK(got.robot_state.rx_ts_ns == exp.robot_state.rx_ts_ns);
    CHECK(got.robot_state.valid == exp.robot_state.valid);
    CHECK(got.robot_state.yaw_imu_rad == exp.robot_state.yaw_imu_rad);
    CHECK(got.robot_state.pitch_imu_rad == exp.robot_state.pitch_imu_rad);
    CHECK(got.policy_output.action_mean == exp.policy_output.action_mean);
    CHECK(got.policy_output.infer_ms == exp.policy_output.infer_ms);
    CHECK(got.policy_output.fire_ready == exp.policy_output.fire_ready);
    CHECK(got.policy_output.cooldown_steps == exp.policy_output.cooldown_steps);
    CHECK(got.gimbal_command.control_active == exp.gimbal_command.control_active);
    CHECK(got.gimbal_command.yaw_cmd_rad == exp.gimbal_command.yaw_cmd_rad);
    CHECK(got.gimbal_command.pitch_cmd_rad == exp.gimbal_command.pitch_cmd_rad);
    CHECK(got.gimbal_command.fire == exp.gimbal_command.fire);
  }
  char extra = 0;
  in.read(&extra, 1);
  CHECK(in.gcount() == 0);
  in.close();

  CHECK(std::filesystem::file_size(path) ==
        sizeof(BlackBoxFileHeader) + 250 * sizeof(BlackBoxFrame));

  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  return true;
}

bool test_ring_overflow_and_stats(const CalibConfig& base) {
  CalibConfig cfg = base;
  const std::filesystem::path tmp = make_temp_dir("ring");
  cfg.runtime.blackbox_log.enabled = true;
  cfg.runtime.blackbox_log.output_dir = tmp.string();
  cfg.runtime.blackbox_log.flush_interval_steps = 1000;

  BlackBoxLogger logger(cfg, 8);
  CHECK(logger.start("ring"));
  const int kFrames = 200;
  int false_returns = 0;

  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kFrames; ++i) {
    BlackBoxFrame f{};
    f.now_ns = i;
    f.policy_output.infer_ms = static_cast<float>(i + 1);
    if (!logger.record(f)) {
      ++false_returns;
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  logger.stop();

  const TelemetryStats stats = logger.get_stats();
  CHECK(stats.frames_recorded == static_cast<uint64_t>(kFrames));
  CHECK(stats.frames_written + stats.frames_dropped == stats.frames_recorded);
  CHECK(stats.frames_written <= static_cast<uint64_t>(kFrames));
  CHECK(false_returns == static_cast<int>(stats.frames_dropped));
  CHECK(elapsed_ms < 100.0);  // record() never blocks on disk I/O

  // Latency stats over all recorded frames (values 1..200), linear percentile.
  CHECK(nearf(stats.infer_ms_p50, 100.5f, 0.05f));
  CHECK(nearf(stats.infer_ms_p95, 190.05f, 0.05f));
  CHECK(nearf(stats.infer_ms_p99, 198.01f, 0.05f));
  CHECK(nearf(stats.infer_ms_max, 200.0f, 1e-3f));

  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  return true;
}

bool test_disabled_silent_mode(const CalibConfig& base) {
  CalibConfig cfg = base;
  const std::filesystem::path tmp_parent = std::filesystem::temp_directory_path();
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  const std::filesystem::path tmp =
      tmp_parent / ("real_telemetry_disabled_" + std::to_string(ns));
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  ec.clear();

  cfg.runtime.blackbox_log.enabled = false;
  cfg.runtime.blackbox_log.output_dir = tmp.string();

  BlackBoxLogger logger(cfg, 8);
  CHECK(logger.start("disabled"));
  CHECK(logger.active_file_path().empty());

  BlackBoxFrame f{};
  f.now_ns = 42;
  f.policy_output.infer_ms = 0.25f;
  for (int i = 0; i < 10; ++i) {
    CHECK(logger.record(f));
  }
  logger.stop();
  logger.stop();

  CHECK(!std::filesystem::exists(tmp));
  const TelemetryStats stats = logger.get_stats();
  CHECK(stats.frames_recorded == 10);
  CHECK(stats.frames_written == 0);
  CHECK(stats.frames_dropped == 0);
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

  struct Case {
    const char* name;
    bool (*fn)(const CalibConfig&);
  };
  const Case cases[] = {
      {"async_write_readback", test_async_write_and_readback},
      {"ring_overflow_stats", test_ring_overflow_and_stats},
      {"disabled_silent", test_disabled_silent_mode},
  };
  int passed = 0;
  int total = 0;
  for (const auto& c : cases) {
    ++total;
    const bool ok = c.fn(cfg);
    if (ok) {
      ++passed;
      std::cout << "[PASS] telemetry/" << c.name << "\n";
    } else {
      std::cerr << "[FAIL] telemetry/" << c.name << "\n";
    }
  }
  std::cout << "telemetry_module: " << passed << "/" << total << " passed\n";
  return (passed == total) ? 0 : 1;
}
