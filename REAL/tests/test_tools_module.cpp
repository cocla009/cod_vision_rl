#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <sys/wait.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "telemetry/blackbox_logger.hpp"

namespace {

using real_aim::BlackBoxFrame;
using real_aim::CalibConfig;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";     \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

bool near(double a, double b, double tol) {
  return std::fabs(a - b) <= tol;
}

struct TempDir {
  std::filesystem::path path;

  TempDir() {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    path = std::filesystem::temp_directory_path() /
           ("real_tools_test_" + std::to_string(ns));
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    ec.clear();
    std::filesystem::create_directories(path, ec);
  }

  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }

  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
};

std::string shell_quote(const std::string& s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out += c;
    }
  }
  out += "'";
  return out;
}

int run_tool(const std::filesystem::path& exe, const std::vector<std::string>& args,
             std::string* output = nullptr) {
  std::string cmd = shell_quote(exe.string());
  for (const auto& a : args) {
    cmd += " " + shell_quote(a);
  }
  cmd += " 2>&1";
  FILE* pipe = ::popen(cmd.c_str(), "r");
  if (pipe == nullptr) return -1;
  std::string captured;
  char buffer[4096];
  while (std::fgets(buffer, static_cast<int>(sizeof(buffer)), pipe) != nullptr) {
    captured += buffer;
  }
  const int status = ::pclose(pipe);
  if (output != nullptr) *output = captured;
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return -1;
}

int count_substr(const std::string& text, const std::string& needle) {
  int count = 0;
  std::size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    ++count;
    pos += needle.size();
  }
  return count;
}

bool extract_double(const std::string& text, const std::string& key, double& value) {
  const std::size_t pos = text.find(key);
  if (pos == std::string::npos) return false;
  const char* start = text.c_str() + pos + key.size();
  char* end = nullptr;
  const double v = std::strtod(start, &end);
  if (end == start || !std::isfinite(v)) return false;
  value = v;
  return true;
}

bool extract_list3(const std::string& text, const std::string& key,
                   std::array<double, 3>& out) {
  const std::size_t key_pos = text.find(key);
  if (key_pos == std::string::npos) return false;
  const std::size_t lb = text.find('[', key_pos + key.size());
  if (lb == std::string::npos) return false;
  const std::size_t rb = text.find(']', lb + 1);
  if (rb == std::string::npos) return false;
  std::string body = text.substr(lb + 1, rb - lb - 1);
  std::replace(body.begin(), body.end(), ',', ' ');
  std::istringstream iss(body);
  return static_cast<bool>(iss >> out[0] >> out[1] >> out[2]);
}

std::filesystem::path tool_exe(const std::string& tool_dir, const std::string& name) {
  return std::filesystem::path(tool_dir) / name;
}

bool test_preflight(const std::string& tool_dir, const std::string& config_path) {
  const auto exe = tool_exe(tool_dir, "calib_preflight_check");
  std::string out;
  const int rc_default = run_tool(exe, {"--config", config_path}, &out);
  if (rc_default != 0) {
    std::cerr << "preflight default output:\n" << out << "\n";
  }
  CHECK(rc_default == 0);
  CHECK(out.find("[ERROR]") == std::string::npos);
  CHECK(count_substr(out, "[TODO]") == 10);
  CHECK(out.find("calibration_status") != std::string::npos);

  std::string strict_out;
  const int rc_strict = run_tool(exe, {"--config", config_path, "--strict"}, &strict_out);
  CHECK(rc_strict != 0);
  CHECK(strict_out.find("[TODO]") != std::string::npos);
  std::cout << "[PASS] tools/calib_preflight_check default=0 strict=" << rc_strict
            << " todo=10\n";
  return true;
}

bool generate_chessboard_images(const std::filesystem::path& dir, double& true_fx,
                                double& true_fy) {
  constexpr int kCols = 9;
  constexpr int kRows = 6;
  constexpr double kSquareM = 0.025;
  constexpr int kTilePx = 100;
  const int tex_w = (kCols + 1) * kTilePx;
  const int tex_h = (kRows + 1) * kTilePx;

  cv::Mat tex(tex_h, tex_w, CV_8UC3);
  for (int r = 0; r <= kRows; ++r) {
    for (int c = 0; c <= kCols; ++c) {
      const bool white = ((r + c) % 2 == 0);
      const cv::Scalar color = white ? cv::Scalar(255, 255, 255) : cv::Scalar(0, 0, 0);
      tex(cv::Rect(c * kTilePx, r * kTilePx, kTilePx, kTilePx)).setTo(color);
    }
  }

  true_fx = 900.0;
  true_fy = 900.0;
  const double cx = 640.0;
  const double cy = 480.0;
  const int img_w = 1280;
  const int img_h = 960;

  struct Pose {
    double rx, ry, rz;
    double cx_t, cy_t, cz_t;
  };
  const std::array<Pose, 8> poses = {{
      {0.00, 0.00, 0.00, 0.00, 0.00, 0.65},
      {0.15, 0.05, 0.05, -0.04, 0.02, 0.63},
      {-0.15, 0.08, -0.06, 0.05, -0.02, 0.68},
      {0.05, 0.20, 0.03, -0.03, -0.03, 0.61},
      {0.08, -0.20, -0.04, 0.04, 0.03, 0.66},
      {-0.20, 0.12, 0.10, -0.05, 0.01, 0.64},
      {0.18, -0.12, -0.08, 0.02, -0.04, 0.70},
      {0.10, 0.15, -0.12, -0.01, 0.04, 0.62},
  }};

  const Eigen::Vector3d board_center(static_cast<double>(kCols - 1) * kSquareM * 0.5,
                                     static_cast<double>(kRows - 1) * kSquareM * 0.5,
                                     0.0);
  for (std::size_t idx = 0; idx < poses.size(); ++idx) {
    const Pose& pose = poses[idx];
    const Eigen::Matrix3d R =
        (Eigen::AngleAxisd(pose.rx, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(pose.ry, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(pose.rz, Eigen::Vector3d::UnitZ()))
            .toRotationMatrix();
    const Eigen::Vector3d target(pose.cx_t, pose.cy_t, pose.cz_t);
    const Eigen::Vector3d tvec = target - R * board_center;

    auto project = [&](double x, double y, double z) -> cv::Point2f {
      const Eigen::Vector3d pc = R * Eigen::Vector3d(x, y, z) + tvec;
      const double zc = pc.z();
      const double u = true_fx * pc.x() / zc + cx;
      const double v = true_fy * pc.y() / zc + cy;
      return cv::Point2f(static_cast<float>(u), static_cast<float>(v));
    };

    const double sq = kSquareM;
    const std::vector<cv::Point2f> src = {
        cv::Point2f(0.0f, 0.0f),
        cv::Point2f(static_cast<float>(tex_w), 0.0f),
        cv::Point2f(static_cast<float>(tex_w), static_cast<float>(tex_h)),
        cv::Point2f(0.0f, static_cast<float>(tex_h)),
    };
    const std::vector<cv::Point2f> dst = {
        project(-sq, -sq, 0.0),
        project(kCols * sq, -sq, 0.0),
        project(kCols * sq, kRows * sq, 0.0),
        project(-sq, kRows * sq, 0.0),
    };
    const cv::Mat H = cv::getPerspectiveTransform(src, dst);
    cv::Mat img;
    cv::warpPerspective(tex, img, H, cv::Size(img_w, img_h), cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(255, 255, 255));
    const std::filesystem::path file =
        dir / ("board_" + std::to_string(idx) + ".png");
    if (!cv::imwrite(file.string(), img)) {
      return false;
    }
  }
  return true;
}

bool test_camera(const std::string& tool_dir, const std::string& /*config_path*/) {
  TempDir tmp;
  const std::filesystem::path images_dir = tmp.path / "images";
  std::error_code ec;
  std::filesystem::create_directories(images_dir, ec);
  double true_fx = 0.0;
  double true_fy = 0.0;
  CHECK(generate_chessboard_images(images_dir, true_fx, true_fy));

  const auto exe = tool_exe(tool_dir, "calib_camera");
  std::string out;
  const int rc = run_tool(exe,
                          {"--images-dir", images_dir.string(),
                           "--cols", "9", "--rows", "6", "--square-mm", "25",
                           "--max-rms-px", "0.5"},
                          &out);
  if (rc != 0) {
    std::cerr << "calib_camera output:\n" << out << "\n";
  }
  CHECK(rc == 0);
  double rms = 0.0;
  double fx = 0.0;
  double fy = 0.0;
  CHECK(extract_double(out, "RMS reprojection error:", rms));
  CHECK(extract_double(out, "fx:", fx));
  CHECK(extract_double(out, "fy:", fy));
  CHECK(rms >= 0.0 && rms < 0.5);
  CHECK(std::fabs(fx - true_fx) / true_fx < 0.05);
  CHECK(std::fabs(fy - true_fy) / true_fy < 0.05);
  CHECK(out.find("resolution_px:") != std::string::npos);
  CHECK(out.find("width_px:") == std::string::npos);
  std::cout << "[PASS] tools/calib_camera synthetic chessboard RMS=" << rms
            << " fx=" << fx << " fy=" << fy << " resolution_px=yes\n";
  return true;
}

bool test_imu_encoders(const std::string& tool_dir, const std::string& config_path) {
  const auto exe = tool_exe(tool_dir, "calib_imu_encoders");
  {
    std::string out;
    const int rc = run_tool(exe,
                            {"--config", config_path, "--mode", "static",
                             "--offline-demo"},
                            &out);
    if (rc != 0) std::cerr << "calib_imu_encoders static output:\n" << out << "\n";
    CHECK(rc == 0);
    CHECK(out.find("gyro_bias_rads:") != std::string::npos);
    CHECK(out.find("accel_bias_ms2:") != std::string::npos);
    std::array<double, 3> gyro{};
    std::array<double, 3> accel{};
    CHECK(extract_list3(out, "gyro_bias_rads:", gyro));
    CHECK(extract_list3(out, "accel_bias_ms2:", accel));
    CHECK(near(gyro[0], 0.0123, 1e-4));
    CHECK(near(gyro[1], -0.0045, 1e-4));
    CHECK(near(gyro[2], 0.0067, 1e-4));
    CHECK(near(accel[0], 0.05, 1e-4));
    CHECK(near(accel[1], -0.08, 1e-4));
    CHECK(near(accel[2], 0.12, 1e-4));
  }
  {
    std::string out;
    const int rc = run_tool(exe,
                            {"--config", config_path, "--mode", "zero-offset",
                             "--offline-demo"},
                            &out);
    if (rc != 0) std::cerr << "calib_imu_encoders zero-offset output:\n" << out << "\n";
    CHECK(rc == 0);
    CHECK(out.find("yaw_zero_offset_rad:") != std::string::npos);
    CHECK(out.find("pitch_zero_offset_rad:") != std::string::npos);
    double yaw_zero = 0.0;
    double pitch_zero = 0.0;
    CHECK(extract_double(out, "yaw_zero_offset_rad:", yaw_zero));
    CHECK(extract_double(out, "pitch_zero_offset_rad:", pitch_zero));
    CHECK(near(yaw_zero, 0.1234, 1e-4));
    CHECK(near(pitch_zero, -0.0456, 1e-4));
  }
  std::cout << "[PASS] tools/calib_imu_encoders offline static + zero-offset\n";
  return true;
}

bool test_handeye(const std::string& tool_dir, const std::string& config_path) {
  const std::filesystem::path cfg_path(config_path);
  const std::filesystem::path real_root = cfg_path.parent_path().parent_path();
  const std::filesystem::path image =
      real_root / "tests/data/sp_vision25_demo_frame100.jpg";
  const auto exe = tool_exe(tool_dir, "calib_handeye_verify");
  std::string out;
  const int rc = run_tool(exe,
                          {"--config", config_path, "--image", image.string(),
                           "--true-dist-m", "2.0"},
                          &out);
  if (rc != 0) std::cerr << "calib_handeye_verify output:\n" << out << "\n";
  CHECK(rc == 0);
  CHECK(out.find("p_body_m:") != std::string::npos);
  CHECK(out.find("cos_inc:") != std::string::npos);
  CHECK(out.find("n_body:") != std::string::npos);
  CHECK(out.find("t_body:") != std::string::npos);
  std::cout << "[PASS] tools/calib_handeye_verify static demo image report OK\n";
  return true;
}

bool test_blackbox_inspect(const std::string& tool_dir, const std::string& config_path) {
  TempDir tmp;
  CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(config_path);
  } catch (const std::exception&) {
    return false;
  }
  cfg.runtime.blackbox_log.enabled = true;
  const std::filesystem::path log_dir = tmp.path / "blackbox";
  cfg.runtime.blackbox_log.output_dir = log_dir.string();
  cfg.runtime.blackbox_log.flush_interval_steps = 10;

  std::string bbx_path;
  {
    real_telemetry::BlackBoxLogger logger(cfg, 256);
    CHECK(logger.start("tools_test"));
    bbx_path = logger.active_file_path();
    CHECK(!bbx_path.empty());
    const int64_t t0 = 5'000'000'000LL;
    for (int i = 0; i < 40; ++i) {
      BlackBoxFrame frame{};
      frame.now_ns = t0 + static_cast<int64_t>(i) * 10'000'000LL;
      frame.vision.frame_seq = static_cast<uint64_t>(i + 1);
      frame.vision.exposure_ts_ns = frame.now_ns - 20'000'000LL;
      frame.vision.has_valid_target = true;
      frame.vision.target_epoch = static_cast<uint64_t>(i < 20 ? 1 : 2);
      frame.vision.plates[0].valid = 1.0f;
      frame.vision.plates[0].pnp_pos_norm = {{0.25f, 0.0f, 0.0f}};
      frame.robot_state.rx_ts_ns = frame.now_ns - 5'000'000LL;
      frame.robot_state.valid = true;
      frame.robot_state.yaw_imu_rad = 0.01f * static_cast<float>(i);
      frame.robot_state.pitch_imu_rad = 0.02f;
      frame.robot_state.chassis_pitch_tilt_rad = 0.0f;
      frame.robot_state.g_body = {{0.0f, 0.0f, -1.0f}};
      frame.robot_state.v_prev_ms = 24.0f + 0.01f * static_cast<float>(i);
      frame.robot_state.heat_remaining = 100.0f - static_cast<float>(i);
      frame.policy_output.action_mean = {{0.1f, -0.2f, 0.3f}};
      frame.policy_output.infer_ms = 0.5f + 0.01f * static_cast<float>(i);
      frame.policy_output.fire_ready = true;
      frame.policy_output.cooldown_steps = 0;
      frame.gimbal_command.control_active = true;
      frame.gimbal_command.yaw_cmd_rad = 0.01f * static_cast<float>(i);
      frame.gimbal_command.pitch_cmd_rad = 0.02f;
      frame.gimbal_command.fire = (i == 0 || i == 5);
      CHECK(logger.record(frame));
    }
    logger.stop();
    const auto stats = logger.get_stats();
    CHECK(stats.frames_written == 40);
  }

  const std::filesystem::path csv_path = tmp.path / "out.csv";
  const auto exe = tool_exe(tool_dir, "blackbox_inspect");
  std::string out;
  const int rc = run_tool(exe,
                          {"--input", bbx_path, "--config", config_path,
                           "--export-csv", csv_path.string()},
                          &out);
  if (rc != 0) std::cerr << "blackbox_inspect output:\n" << out << "\n";
  CHECK(rc == 0);

  double frames_val = 0.0;
  double fire_count = 0.0;
  double fire_avg = 0.0;
  double fire_min_interval = 0.0;
  double epoch_switches = 0.0;
  CHECK(extract_double(out, "frames:", frames_val));
  CHECK(extract_double(out, "fire_count:", fire_count));
  CHECK(extract_double(out, "fire_avg_hz:", fire_avg));
  CHECK(extract_double(out, "fire_min_interval_ms:", fire_min_interval));
  CHECK(extract_double(out, "target_epoch_switches:", epoch_switches));
  CHECK(near(frames_val, 40.0, 1e-9));
  CHECK(near(fire_count, 2.0, 1e-9));
  CHECK(near(fire_avg, 20.0, 1e-3));
  CHECK(near(fire_min_interval, 50.0, 1e-3));
  CHECK(near(epoch_switches, 1.0, 1e-9));

  std::ifstream csv(csv_path);
  CHECK(csv.is_open());
  std::string header;
  CHECK(static_cast<bool>(std::getline(csv, header)));
  CHECK(header ==
        "tick,now_ns,frame_seq,vis_valid,vis_age_ms,p0_x,p0_y,p0_z,yaw_imu,pitch_imu,"
        "chassis_pitch,g_x,g_y,g_z,act0,act1,act2,infer_ms,fire_ready,control_active,"
        "yaw_cmd,pitch_cmd,fire,v_prev_ms,heat_remaining");
  int data_rows = 0;
  std::string line;
  int first_commas = -1;
  while (std::getline(csv, line)) {
    if (line.empty()) continue;
    ++data_rows;
    if (first_commas < 0) {
      first_commas = static_cast<int>(std::count(line.begin(), line.end(), ','));
    }
  }
  CHECK(data_rows == 40);
  CHECK(first_commas == 24);  // 25 columns
  std::cout << "[PASS] tools/blackbox_inspect report + CSV rows=" << data_rows << "\n";
  return true;
}

bool test_calib_latency(const std::string& tool_dir, const std::string& config_path) {
  TempDir tmp;
  CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(config_path);
  } catch (const std::exception&) {
    return false;
  }
  cfg.runtime.blackbox_log.enabled = true;
  cfg.runtime.blackbox_log.output_dir = (tmp.path / "blackbox").string();
  cfg.runtime.blackbox_log.flush_interval_steps = 10;

  constexpr int kFrames = 300;
  constexpr int64_t kT0 = 10'000'000'000LL;
  constexpr int64_t kDtNs = 10'000'000LL;
  constexpr double kDtS = 0.01;
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kTauDelayS = 0.006;
  constexpr double kTauMotorS = 0.015;
  constexpr double kVisionBiasS = 0.018;
  constexpr int64_t kImuAgeNs = 3'000'000LL;
  constexpr double kImuAgeS = 0.003;

  auto yaw_cmd_fn = [&](double t_s) -> double {
    const double phase = 2.0 * kPi * 1.1 * t_s + 0.6 * std::sin(2.0 * kPi * 0.37 * t_s);
    return 0.4 * std::sin(phase);
  };

  std::vector<double> u(kFrames);
  for (int i = 0; i < kFrames; ++i) {
    u[static_cast<std::size_t>(i)] = yaw_cmd_fn(static_cast<double>(i) * kDtS);
  }
  auto interp_sample = [&](const std::vector<double>& series, double pos) -> double {
    if (pos <= 0.0) return series.front();
    if (pos >= static_cast<double>(series.size() - 1)) return series.back();
    const std::size_t i0 = static_cast<std::size_t>(std::floor(pos));
    const double frac = pos - static_cast<double>(i0);
    return series[i0] * (1.0 - frac) + series[i0 + 1] * frac;
  };

  const double alpha = 1.0 - std::exp(-kDtS / kTauMotorS);
  std::vector<double> m(kFrames, 0.0);
  for (int i = 2; i < kFrames; ++i) {
    // Main-loop causal order: at tick k, m[k] is read before u[k] is sent;
    // m[k-1] -> m[k] is driven by u(t_{k-1} - tau_d).
    const double pos = static_cast<double>(i - 1) - kTauDelayS / kDtS;
    const double u_delayed = interp_sample(u, pos);
    m[static_cast<std::size_t>(i)] =
        m[static_cast<std::size_t>(i - 1)] +
        alpha * (u_delayed - m[static_cast<std::size_t>(i - 1)]);
  }

  std::vector<float> v_prev(kFrames, 24.5f);
  for (int i = 46; i < kFrames; ++i) v_prev[static_cast<std::size_t>(i)] = 25.0f;
  for (int i = 166; i < kFrames; ++i) v_prev[static_cast<std::size_t>(i)] = 24.7f;

  const float div = static_cast<float>(cfg.vision.pnp_pos_div_m);
  std::string bbx_path;
  {
    real_telemetry::BlackBoxLogger logger(cfg, 512);
    CHECK(logger.start("latency_test"));
    bbx_path = logger.active_file_path();
    CHECK(!bbx_path.empty());

    uint64_t frame_seq = 0;
    real_aim::VisionPacket latest_vis{};
    for (int i = 0; i < kFrames; ++i) {
      const int64_t now_ns = kT0 + static_cast<int64_t>(i) * kDtNs;
      if (i >= 2 && (i % 2 == 0)) {
        ++frame_seq;
        latest_vis = real_aim::VisionPacket{};
        latest_vis.frame_seq = frame_seq;
        latest_vis.exposure_ts_ns = now_ns;
        latest_vis.has_valid_target = true;
        latest_vis.target_epoch = 1;
        // IMU samples represent the physical gimbal angle at rx_ts_ns =
        // now_ns - 3 ms; the true exposure is now_ns - 18 ms.
        const double t_true_pos =
            static_cast<double>(i) - kVisionBiasS / kDtS + kImuAgeS / kDtS;
        const double yaw_true = interp_sample(m, t_true_pos);
        const double px = 2.0 * std::cos(yaw_true);
        const double py = -2.0 * std::sin(yaw_true);
        latest_vis.plates[0].pnp_pos_norm = {
            static_cast<float>(px / static_cast<double>(div)),
            static_cast<float>(py / static_cast<double>(div)), 0.0f};
        latest_vis.plates[0].valid = 1.0f;
      }

      BlackBoxFrame frame{};
      frame.now_ns = now_ns;
      frame.vision = latest_vis;
      frame.robot_state.rx_ts_ns = now_ns - kImuAgeNs;
      frame.robot_state.valid = true;
      frame.robot_state.yaw_imu_rad = static_cast<float>(m[static_cast<std::size_t>(i)]);
      frame.robot_state.pitch_imu_rad = 0.02f;
      frame.robot_state.chassis_pitch_tilt_rad = 0.0f;
      frame.robot_state.g_body = {{0.0f, 0.0f, -1.0f}};
      frame.robot_state.v_prev_ms = v_prev[static_cast<std::size_t>(i)];
      frame.robot_state.heat_remaining = 100.0f;
      frame.policy_output.action_mean = {{0.0f, 0.0f, 0.0f}};
      frame.policy_output.infer_ms = 0.6f;
      frame.policy_output.fire_ready = true;
      frame.gimbal_command.control_active = true;
      frame.gimbal_command.yaw_cmd_rad = static_cast<float>(u[static_cast<std::size_t>(i)]);
      frame.gimbal_command.pitch_cmd_rad = 0.0f;
      frame.gimbal_command.fire = (i == 40 || i == 160);
      CHECK(logger.record(frame));
    }
    logger.stop();
    CHECK(logger.get_stats().frames_written == static_cast<uint64_t>(kFrames));
  }

  const auto exe = tool_exe(tool_dir, "calib_latency");
  std::string out;
  const int rc = run_tool(exe,
                          {"--input", bbx_path, "--config", config_path,
                           "--mode", "all"},
                          &out);
  if (rc != 0) std::cerr << "calib_latency output:\n" << out << "\n";
  CHECK(rc == 0);
  CHECK(out.find("--- code ---") != std::string::npos);
  CHECK(out.find("--- vision-imu ---") != std::string::npos);
  CHECK(out.find("--- gimbal-cmd ---") != std::string::npos);
  CHECK(out.find("--- fire ---") != std::string::npos);
  CHECK(out.find("fire.samples=2") != std::string::npos);

  double vision_bias_ms = 0.0;
  double host_to_mcu_ms = 0.0;
  CHECK(extract_double(out, "vision_age_bias_ms:", vision_bias_ms));
  CHECK(extract_double(out, "host_to_mcu_ms:", host_to_mcu_ms));
  CHECK(std::fabs(vision_bias_ms - 18.0) < 2.5);
  CHECK(std::fabs(host_to_mcu_ms - 6.0) < 2.5);
  double total_lag_ms = 0.0;
  if (extract_double(out, "gimbal.total_lag_ms=", total_lag_ms)) {
    // Causal direction check: gimbal response lags command increment.
    CHECK(total_lag_ms > 0.0);
  }
  std::cout << "[PASS] tools/calib_latency vision_age_bias_ms=" << vision_bias_ms
            << " host_to_mcu_ms=" << host_to_mcu_ms
            << " total_lag_ms=" << total_lag_ms << "\n";
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <tool_bin_dir> <robot_calib.yaml>\n";
    return 2;
  }
  const std::string tool_dir = argv[1];
  const std::string config_path = argv[2];

  struct Case {
    const char* name;
    bool (*fn)(const std::string&, const std::string&);
  };
  const Case cases[] = {
      {"preflight", test_preflight},
      {"camera", test_camera},
      {"imu_encoders", test_imu_encoders},
      {"handeye", test_handeye},
      {"blackbox_inspect", test_blackbox_inspect},
      {"calib_latency", test_calib_latency},
  };
  int passed = 0;
  int total = 0;
  for (const auto& c : cases) {
    ++total;
    const bool ok = c.fn(tool_dir, config_path);
    if (ok) {
      ++passed;
    } else {
      std::cerr << "[FAIL] tools/" << c.name << "\n";
    }
  }
  std::cout << "tools_module: " << passed << "/" << total << " passed\n";
  return (passed == total) ? 0 : 1;
}
