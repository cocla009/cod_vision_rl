#include <algorithm>
#include <array>
#include <cerrno>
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

#include <csignal>
#include <sys/wait.h>
#include <unistd.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "calib/calib_camera_quality.hpp"
#include "calib/calib_handeye_solver.hpp"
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
  std::cout << "[PASS] tools/calib/calib_preflight_check default=0 strict=" << rc_strict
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

cv::Mat make_checker_texture(int cols, int rows, int tile) {
  cv::Mat tex((rows + 1) * tile, (cols + 1) * tile, CV_8UC3);
  for (int r = 0; r <= rows; ++r) {
    for (int c = 0; c <= cols; ++c) {
      const bool white = ((r + c) % 2 == 0);
      tex(cv::Rect(c * tile, r * tile, tile, tile))
          .setTo(white ? cv::Scalar(255, 255, 255) : cv::Scalar(0, 0, 0));
    }
  }
  return tex;
}

cv::Mat warp_board_to_quad(const cv::Mat& tex, const cv::Size& img_size,
                           const std::array<cv::Point2f, 4>& dst) {
  const std::vector<cv::Point2f> src = {
      cv::Point2f(0.0f, 0.0f),
      cv::Point2f(static_cast<float>(tex.cols), 0.0f),
      cv::Point2f(static_cast<float>(tex.cols), static_cast<float>(tex.rows)),
      cv::Point2f(0.0f, static_cast<float>(tex.rows)),
  };
  const std::vector<cv::Point2f> dst_vec(dst.begin(), dst.end());
  const cv::Mat H = cv::getPerspectiveTransform(src, dst_vec);
  cv::Mat img;
  cv::warpPerspective(tex, img, H, img_size, cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                      cv::Scalar(255, 255, 255));
  return img;
}

bool test_camera_quality_grading() {
  const cv::Mat tex = make_checker_texture(9, 6, 100);
  const cv::Size img_size(1280, 960);
  const std::array<cv::Point2f, 4> large_quad = {
      cv::Point2f(200.0f, 160.0f), cv::Point2f(1000.0f, 120.0f),
      cv::Point2f(1080.0f, 840.0f), cv::Point2f(140.0f, 810.0f)};
  const cv::Mat good = warp_board_to_quad(tex, img_size, large_quad);
  const cv::Size board(9, 6);

  const FrameQualityResult q_good = evaluate_chessboard_frame(good, board, {});
  std::cout << "[INFO] quality good: found=" << q_good.found
            << " grade=" << static_cast<int>(q_good.grade)
            << " sharp=" << q_good.sharpness << " area=" << q_good.area_ratio
            << " margin=" << q_good.min_margin_ratio << " skew=" << q_good.skew
            << " reason=" << q_good.reason << "\n";
  CHECK(q_good.found);
  CHECK(q_good.grade == FrameQualityGrade::EXCELLENT);
  CHECK(q_good.can_save);
  CHECK(q_good.sharpness >= 120.0);
  CHECK(q_good.area_ratio >= 0.10 && q_good.area_ratio <= 0.55);
  CHECK(q_good.min_margin_ratio >= 0.03);
  CHECK(q_good.skew >= 0.08);

  // Duplicate frame against history -> POOR / DUPLICATE.
  std::vector<SavedBoardSample> history = {q_good.sample};
  const FrameQualityResult q_dup = evaluate_chessboard_frame(good, board, history);
  CHECK(q_dup.found);
  CHECK(q_dup.grade == FrameQualityGrade::POOR);
  CHECK(!q_dup.can_save);
  CHECK(q_dup.reason == "DUPLICATE");

  // Strong Gaussian blur -> POOR / BLURRY.
  cv::Mat blurred;
  cv::GaussianBlur(good, blurred, cv::Size(21, 21), 7.0);
  const FrameQualityResult q_blur = evaluate_chessboard_frame(blurred, board, {});
  std::cout << "[INFO] quality blurred: found=" << q_blur.found
            << " grade=" << static_cast<int>(q_blur.grade)
            << " sharp=" << q_blur.sharpness << " reason=" << q_blur.reason << "\n";
  CHECK(q_blur.grade == FrameQualityGrade::POOR);
  CHECK(!q_blur.can_save);
  // Heavy blur may either be detected then rejected as BLURRY or fall below
  // detection entirely (NO_BOARD); both must be POOR and non-saveable.
  CHECK(q_blur.reason == "BLURRY" || q_blur.reason == "NO_BOARD");

  // Tiny board (< 3% image area) -> POOR / TOO_SMALL.
  const std::array<cv::Point2f, 4> tiny_quad = {
      cv::Point2f(530.0f, 403.0f), cv::Point2f(750.0f, 403.0f),
      cv::Point2f(750.0f, 557.0f), cv::Point2f(530.0f, 557.0f)};
  const cv::Mat tiny = warp_board_to_quad(tex, img_size, tiny_quad);
  const FrameQualityResult q_tiny = evaluate_chessboard_frame(tiny, board, {});
  std::cout << "[INFO] quality tiny: found=" << q_tiny.found
            << " grade=" << static_cast<int>(q_tiny.grade)
            << " area=" << q_tiny.area_ratio << " reason=" << q_tiny.reason << "\n";
  CHECK(q_tiny.found);
  CHECK(q_tiny.area_ratio < 0.03);
  CHECK(q_tiny.grade == FrameQualityGrade::POOR);
  CHECK(!q_tiny.can_save);
  CHECK(q_tiny.reason == "TOO_SMALL");

  // Pure black image -> NO_BOARD.
  const cv::Mat black(img_size, CV_8UC3, cv::Scalar(0, 0, 0));
  const FrameQualityResult q_black = evaluate_chessboard_frame(black, board, {});
  CHECK(!q_black.found);
  CHECK(q_black.grade == FrameQualityGrade::POOR);
  CHECK(!q_black.can_save);
  CHECK(q_black.reason == "NO_BOARD");

  // fast_live_mode regression: 1440x1080 clear chessboard must still be found
  // and saveable while using the scaled FAST_CHECK single-pass path.
  {
    const cv::Mat tex_1440 = make_checker_texture(9, 6, 100);
    const cv::Size full_size(1440, 1080);
    const std::array<cv::Point2f, 4> live_quad = {
        cv::Point2f(220.0f, 180.0f), cv::Point2f(1180.0f, 140.0f),
        cv::Point2f(1260.0f, 930.0f), cv::Point2f(160.0f, 900.0f)};
    const cv::Mat live_good = warp_board_to_quad(tex_1440, full_size, live_quad);
    const auto live_t0 = std::chrono::steady_clock::now();
    const FrameQualityResult q_live =
        evaluate_chessboard_frame(live_good, board, {}, /*fast_live_mode=*/true);
    const auto live_t1 = std::chrono::steady_clock::now();
    const double live_ms =
        std::chrono::duration<double, std::milli>(live_t1 - live_t0).count();
    std::cout << "[INFO] quality fast_live 1440x1080 board: found=" << q_live.found
              << " grade=" << static_cast<int>(q_live.grade)
              << " can_save=" << q_live.can_save << " sharp=" << q_live.sharpness
              << " area=" << q_live.area_ratio << " reason=" << q_live.reason
              << " elapsed_ms=" << live_ms << "\n";
    CHECK(q_live.found);
    CHECK(q_live.can_save);
    CHECK(live_ms < 150.0);
  }

  // fast_live_mode regression: high-texture noisy 1440x1080 frame with grid
  // interference must reject quickly without the slow fallback search.
  {
    cv::Mat noisy(1080, 1440, CV_8UC3);
    cv::RNG rng(0x5A17C0DEu);
    rng.fill(noisy, cv::RNG::UNIFORM, 0, 256);
    for (int x = 10; x < noisy.cols; x += 23) {
      cv::line(noisy, cv::Point(x, 0), cv::Point(x, noisy.rows - 1),
               cv::Scalar((x * 7) % 256, (x * 13) % 256, (x * 29) % 256), 1,
               cv::LINE_AA);
    }
    for (int y = 12; y < noisy.rows; y += 19) {
      cv::line(noisy, cv::Point(0, y), cv::Point(noisy.cols - 1, y),
               cv::Scalar((y * 11) % 256, (y * 17) % 256, (y * 31) % 256), 1,
               cv::LINE_AA);
    }
    const auto noisy_t0 = std::chrono::steady_clock::now();
    const FrameQualityResult q_noisy =
        evaluate_chessboard_frame(noisy, board, {}, /*fast_live_mode=*/true);
    const auto noisy_t1 = std::chrono::steady_clock::now();
    const double noisy_ms =
        std::chrono::duration<double, std::milli>(noisy_t1 - noisy_t0).count();
    std::cout << "[INFO] quality fast_live 1440x1080 noisy: found=" << q_noisy.found
              << " reason=" << q_noisy.reason << " elapsed_ms=" << noisy_ms << "\n";
    CHECK(!q_noisy.found);
    CHECK(noisy_ms < 150.0);
  }

  // HUD draw must not crash and must preserve image size/type.
  cv::Mat canvas = good.clone();
  const cv::Size before = canvas.size();
  const int before_type = canvas.type();
  std::array<int, 9> grid_counts{};
  grid_counts.fill(0);
  grid_counts[0] = 1;
  grid_counts[4] = 2;
  draw_capture_hud(canvas, q_good, 3, 20, grid_counts, "SAVED: calib_0001.png");
  CHECK(canvas.size() == before);
  CHECK(canvas.type() == before_type);

  std::cout << "[PASS] tools/calib/calib_camera_quality grades EXCELLENT/DUPLICATE/BLUR/"
               "TOO_SMALL/NO_BOARD + HUD\n";
  return true;
}

bool test_camera(const std::string& tool_dir, const std::string& /*config_path*/) {
  CHECK(test_camera_quality_grading());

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
                          {"--mode", "calibrate", "--images-dir", images_dir.string(),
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
  CHECK(out.find("--- per-image reprojection RMS ---") != std::string::npos);
  CHECK(out.find("[RMS]") != std::string::npos);
  std::cout << "[PASS] tools/calib/calib_camera synthetic chessboard RMS=" << rms
            << " fx=" << fx << " fy=" << fy << " resolution_px=yes per_image_rms=yes\n";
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
  {
    std::string out;
    const int rc = run_tool(exe,
                            {"--config", config_path, "--mode", "check-signs",
                             "--offline-demo"},
                            &out);
    if (rc != 0) std::cerr << "calib_imu_encoders check-signs output:\n" << out << "\n";
    CHECK(rc == 0);
    CHECK(out.find("[Step 1/3 DONE]") != std::string::npos);
    CHECK(out.find("[Step 2/3 DONE]") != std::string::npos);
    CHECK(out.find("[Step 3/3 DONE]") != std::string::npos);
    CHECK(out.find("[OK] yaw_imu") != std::string::npos);
    CHECK(out.find("[OK] yaw_enc") != std::string::npos);
    CHECK(out.find("[OK] pitch_imu") != std::string::npos);
    CHECK(out.find("[OK] pitch_enc") != std::string::npos);
    CHECK(out.find("[OK] g_body.x") != std::string::npos);
    CHECK(count_substr(out, "[OK]") == 5);
  }
  std::cout << "[PASS] tools/calib/calib_imu_encoders offline static + zero-offset + check-signs "
               "wizard\n";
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
  std::cout << "[PASS] tools/calib/calib_handeye_verify static demo image report OK\n";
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
  std::cout << "[PASS] tools/viz/blackbox_inspect report + CSV rows=" << data_rows << "\n";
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
  std::cout << "[PASS] tools/calib/calib_latency vision_age_bias_ms=" << vision_bias_ms
            << " host_to_mcu_ms=" << host_to_mcu_ms
            << " total_lag_ms=" << total_lag_ms << "\n";
  return true;
}

bool test_comms_test_tool(const std::string& tool_dir, const std::string& config_path) {
  const auto exe = tool_exe(tool_dir, "comms_test_tool");

  std::string out_ones;
  const int rc_ones = run_tool(
      exe, {"--config", config_path, "--offline-demo", "--offline-fault", "none",
            "--tx-pattern", "ones", "--duration-s", "0.15"},
      &out_ones);
  if (rc_ones != 0) std::cerr << "comms_test_tool ones output:\n" << out_ones << "\n";
  CHECK(rc_ones == 0);
  CHECK(out_ones.find("[RX OK]") != std::string::npos);
  CHECK(out_ones.find("[SELF-CHECK]") != std::string::npos);
  CHECK(out_ones.find("PASS") != std::string::npos);
  CHECK(out_ones.find("enemy_color=") != std::string::npos);
  CHECK(out_ones.find("flags=0x") != std::string::npos);
  CHECK(out_ones.find("quat_wxyz=") != std::string::npos);
  CHECK(out_ones.find("gyro_raw=") != std::string::npos);
  CHECK(out_ones.find("accel_raw=") != std::string::npos);
  CHECK(out_ones.find("v_prev=") != std::string::npos);
  CHECK(out_ones.find("[WARN] TX fire=1 enabled!") != std::string::npos);

  std::string out_raw;
  const int rc_raw = run_tool(
      exe, {"--config", config_path, "--offline-demo", "--offline-fault", "none",
            "--tx-pattern", "raw-ones", "--raw-hex", "--duration-s", "0.15"},
      &out_raw);
  if (rc_raw != 0) std::cerr << "comms_test_tool raw-ones output:\n" << out_raw << "\n";
  CHECK(rc_raw == 0);
  CHECK(out_raw.find("[RX OK]") != std::string::npos);
  CHECK(out_raw.find("tx_hex(18B)=") != std::string::npos);
  CHECK(out_raw.find("01 01 01 01") != std::string::npos);
  CHECK(out_raw.find("rx_hex(") != std::string::npos);
  CHECK(out_raw.find("[SELF-CHECK]") != std::string::npos);
  CHECK(out_raw.find("PASS") != std::string::npos);

  const struct {
    const char* fault;
    const char* expected_tag;
  } fault_cases[] = {
      {"silence", "[DIAG][RX_SILENCE]"},
      {"no-sof", "[DIAG][NO_SOF]"},
      {"bad-eof", "[DIAG][EOF_ERROR]"},
  };
  for (const auto& fc : fault_cases) {
    std::string out;
    const int rc = run_tool(
        exe, {"--config", config_path, "--offline-demo", "--offline-fault", fc.fault,
              "--duration-s", "0.25"},
        &out);
    if (rc == 0 || out.find(fc.expected_tag) == std::string::npos) {
      std::cerr << "comms_test_tool fault=" << fc.fault << " rc=" << rc
                << " output:\n" << out << "\n";
    }
    CHECK(rc == 1);
    CHECK(out.find(fc.expected_tag) != std::string::npos);
  }

  std::cout << "[PASS] tools/comms/comms_test_tool offline ones/raw-ones + RX_SILENCE/NO_SOF/"
               "EOF_ERROR diagnostics\n";
  return true;
}

bool test_protocol_v2_tools(const std::string& tool_dir, const std::string& config_path) {
  // comms_test_tool: v2 offline demo (CRC16 framing, v2 RX fields, self-check).
  {
    const auto exe = tool_exe(tool_dir, "comms_test_tool");
    std::string out;
    const int rc = run_tool(exe,
                            {"--config", config_path, "--offline-demo", "--protocol",
                             "2", "--duration-s", "0.5"},
                            &out);
    if (rc != 0) std::cerr << "comms_test_tool v2 output:\n" << out << "\n";
    CHECK(rc == 0);
    CHECK(out.find("protocol: v2") != std::string::npos);
    CHECK(out.find("[RX OK]") != std::string::npos);
    CHECK(out.find("crc=0") != std::string::npos);
    CHECK(out.find("mcu_ts_us=") != std::string::npos);
    CHECK(out.find("status(fric=1 feed=1 ff=1)") != std::string::npos);
    CHECK(out.find("ack_id=") != std::string::npos);
    CHECK(out.find("shots=3") != std::string::npos);
    CHECK(out.find(" err=0") != std::string::npos);
    CHECK(out.find("[SELF-CHECK]") != std::string::npos);
    CHECK(out.find("v2 frames=") != std::string::npos);
    CHECK(out.find("PASS") != std::string::npos);
    CHECK(out.find("rx_crc_errors=0") != std::string::npos);
  }
  // comms_test_tool: v2 FF flags + raw-ones v2 34-byte frame size.
  {
    const auto exe = tool_exe(tool_dir, "comms_test_tool");
    std::string out_ff;
    const int rc_ff = run_tool(
        exe, {"--config", config_path, "--offline-demo", "--protocol", "2",
              "--tx-pattern", "ones", "--tx-yaw-ff", "0.5", "--tx-pitch-ff", "-0.25",
              "--tx-ff-valid", "1", "--duration-s", "0.15"},
        &out_ff);
    if (rc_ff != 0) std::cerr << "comms_test_tool v2 ff output:\n" << out_ff << "\n";
    CHECK(rc_ff == 0);
    CHECK(out_ff.find("[SELF-CHECK]") != std::string::npos);
    CHECK(out_ff.find("PASS") != std::string::npos);

    std::string out_raw;
    const int rc_raw = run_tool(
        exe, {"--config", config_path, "--offline-demo", "--protocol", "2",
              "--tx-pattern", "raw-ones", "--raw-hex", "--duration-s", "0.15"},
        &out_raw);
    if (rc_raw != 0) std::cerr << "comms_test_tool v2 raw output:\n" << out_raw << "\n";
    CHECK(rc_raw == 0);
    CHECK(out_raw.find("tx_hex(34B)=") != std::string::npos);
    CHECK(out_raw.find("raw 34-byte frames all 0x01") != std::string::npos);
    CHECK(out_raw.find("PASS") != std::string::npos);
  }
  // calib_imu_encoders: v2 offline static acquisition.
  {
    const auto exe = tool_exe(tool_dir, "calib_imu_encoders");
    std::string out;
    const int rc = run_tool(exe,
                            {"--config", config_path, "--offline-demo", "--protocol",
                             "2", "--mode", "static", "--duration-s", "0.5"},
                            &out);
    if (rc != 0) std::cerr << "calib_imu_encoders v2 output:\n" << out << "\n";
    CHECK(rc == 0);
    CHECK(out.find("protocol: v2") != std::string::npos);
    CHECK(out.find("gyro_bias_rads:") != std::string::npos);
    CHECK(out.find("accel_bias_ms2:") != std::string::npos);
    std::array<double, 3> gyro{};
    CHECK(extract_list3(out, "gyro_bias_rads:", gyro));
    CHECK(near(gyro[0], 0.0123, 1e-4));
    CHECK(near(gyro[1], -0.0045, 1e-4));
    CHECK(near(gyro[2], 0.0067, 1e-4));
  }
  // gimbal_sysid: --help documents --protocol and --enable-ff.
  {
    const auto exe = tool_exe(tool_dir, "gimbal_sysid");
    std::string out;
    const int rc = run_tool(exe, {"--help"}, &out);
    CHECK(rc == 0);
    CHECK(out.find("--protocol") != std::string::npos);
    CHECK(out.find("--enable-ff") != std::string::npos);
  }
  std::cout << "[PASS] tools protocol v2 offline regression (comms_test_tool v2 + "
               "calib_imu_encoders v2 + gimbal_sysid help)\n";
  return true;
}

Eigen::Matrix3d handeye_rot_zyx(double roll_deg, double pitch_deg, double yaw_deg) {
  const double d2r = 3.14159265358979323846 / 180.0;
  return (Eigen::AngleAxisd(yaw_deg * d2r, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(pitch_deg * d2r, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(roll_deg * d2r, Eigen::Vector3d::UnitX()))
      .toRotationMatrix();
}

double handeye_angle_deg(const Eigen::Matrix3d& R_a, const Eigen::Matrix3d& R_b) {
  const Eigen::Matrix3d d = R_a.transpose() * R_b;
  const double c = std::clamp(0.5 * (d.trace() - 1.0), -1.0, 1.0);
  return std::acos(c) * 180.0 / 3.14159265358979323846;
}

bool write_temp_handeye_config(const std::filesystem::path& src_config,
                               const std::filesystem::path& dst_config) {
  std::ifstream in(src_config);
  if (!in.is_open()) return false;
  std::ofstream out(dst_config);
  if (!out.is_open()) return false;
  std::string line;
  while (std::getline(in, line)) {
    auto replace_key = [&](const std::string& key, const std::string& value) {
      const std::size_t pos = line.find(key);
      if (pos == std::string::npos) return;
      const std::size_t first_non_space = line.find_first_not_of(" \t");
      if (first_non_space != pos) return;
      line = line.substr(0, pos) + key + " " + value;
    };
    replace_key("fx:", "900.0");
    replace_key("fy:", "900.0");
    replace_key("cx:", "640.0");
    replace_key("cy:", "480.0");
    replace_key("k1:", "0.0");
    replace_key("k2:", "0.0");
    replace_key("p1:", "0.0");
    replace_key("p2:", "0.0");
    replace_key("k3:", "0.0");
    out << line << "\n";
  }
  return out.good();
}

bool generate_handeye_dataset(const std::filesystem::path& data_dir,
                              const Eigen::Matrix3d& R_true,
                              const Eigen::Matrix3d& R_pitch_from_imu) {
  constexpr int kCols = 7;
  constexpr int kRows = 5;
  constexpr double kSquareM = 0.025;
  constexpr int kTilePx = 100;
  constexpr double kFx = 900.0;
  constexpr double kFy = 900.0;
  constexpr double kCx = 640.0;
  constexpr double kCy = 480.0;
  const int tex_w = (kCols + 1) * kTilePx;
  const int tex_h = (kRows + 1) * kTilePx;
  const cv::Mat tex = make_checker_texture(kCols, kRows, kTilePx);

  const Eigen::Vector3d board_center(
      static_cast<double>(kCols - 1) * kSquareM * 0.5,
      static_cast<double>(kRows - 1) * kSquareM * 0.5, 0.0);
  const Eigen::Vector3d target(0.0, 0.0, 0.55);
  const Eigen::Matrix3d W_const = R_true;

  struct GimbalPose {
    double yaw_deg;
    double pitch_deg;
  };
  const std::array<GimbalPose, 10> poses = {{
      {0.0, 0.0},    {-25.0, 0.0},  {25.0, 0.0},   {0.0, -15.0},  {0.0, 15.0},
      {-18.0, -12.0}, {18.0, -12.0}, {-18.0, 12.0}, {18.0, 12.0}, {12.0, -5.0},
  }};

  const std::filesystem::path csv_path = data_dir / "samples.csv";
  std::ofstream csv(csv_path);
  if (!csv.is_open()) return false;
  csv << "image_file,qw,qx,qy,qz,yaw_imu_rad,pitch_imu_rad,flags\n";
  csv << std::setprecision(10);

  const double d2r = 3.14159265358979323846 / 180.0;
  for (std::size_t idx = 0; idx < poses.size(); ++idx) {
    const double yaw_rad = poses[idx].yaw_deg * d2r;
    const double pitch_rad = poses[idx].pitch_deg * d2r;
    const Eigen::Matrix3d P =
        (Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-pitch_rad, Eigen::Vector3d::UnitY()))
            .toRotationMatrix();
    const Eigen::Matrix3d C = R_true.transpose() * P.transpose() * W_const;
    const Eigen::Vector3d tvec = target - C * board_center;

    auto project = [&](double x, double y, double z) -> cv::Point2f {
      const Eigen::Vector3d pc = C * Eigen::Vector3d(x, y, z) + tvec;
      const double zc = pc.z();
      const double u = kFx * pc.x() / zc + kCx;
      const double v = kFy * pc.y() / zc + kCy;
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
    cv::warpPerspective(tex, img, H, cv::Size(1280, 960), cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(255, 255, 255));
    std::ostringstream name_ss;
    name_ss << "sample_" << std::setw(4) << std::setfill('0') << (idx + 1) << ".png";
    const std::string filename = name_ss.str();
    if (!cv::imwrite((data_dir / filename).string(), img)) return false;

    // Raw IMU orientation includes R_pitch_from_imu so the tool's calibrated
    // pitch_link orientation equals P.
    const Eigen::Quaterniond q(P * R_pitch_from_imu);
    csv << filename << "," << q.w() << "," << q.x() << "," << q.y()
        << "," << q.z() << "," << yaw_rad << "," << pitch_rad << ",7\n";
  }
  return csv.good();
}

bool test_calib_handeye(const std::string& tool_dir, const std::string& config_path) {
  const Eigen::Matrix3d R_nom = (Eigen::Matrix3d() << 0.0, 0.0, 1.0, -1.0, 0.0, 0.0,
                                 0.0, -1.0, 0.0)
                                    .finished();
  const double truth_roll = 2.5;
  const double truth_pitch = -1.8;
  const double truth_yaw = 3.2;
  const Eigen::Matrix3d R_delta =
      handeye_rot_zyx(truth_roll, truth_pitch, truth_yaw);
  const Eigen::Matrix3d R_true = R_delta * R_nom;

  // 8.1 pure solver unit test.
  {
    const double d2r = 3.14159265358979323846 / 180.0;
    const Eigen::Matrix3d W_const =
        (Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.05, Eigen::Vector3d::UnitY()))
            .toRotationMatrix();
    std::vector<real_tools::HandEyeSample> samples;
    for (int i = 0; i < 15; ++i) {
      const int yi = i / 3;
      const int pi = i % 3;
      const double yaw_deg = -30.0 + 15.0 * yi;
      const double pitch_deg = -20.0 + 20.0 * pi;
      Eigen::Matrix3d P =
          (Eigen::AngleAxisd(yaw_deg * d2r, Eigen::Vector3d::UnitZ()) *
           Eigen::AngleAxisd(-pitch_deg * d2r, Eigen::Vector3d::UnitY()))
              .toRotationMatrix();
      Eigen::Matrix3d C = R_true.transpose() * P.transpose() * W_const;
      const Eigen::Vector3d axis_p =
          Eigen::Vector3d(std::cos(0.7 * i), std::sin(1.1 * i), 0.4 * std::sin(0.3 * i))
              .normalized();
      const Eigen::Vector3d axis_c =
          Eigen::Vector3d(std::sin(0.5 * i + 0.2), -std::cos(0.9 * i + 0.1),
                          0.5 * std::cos(0.4 * i))
              .normalized();
      P = Eigen::AngleAxisd(0.05 * d2r, axis_p).toRotationMatrix() * P;
      C = Eigen::AngleAxisd(0.05 * d2r, axis_c).toRotationMatrix() * C;
      real_tools::HandEyeSample sample;
      sample.R_world_from_pitch = P;
      sample.R_cam_from_board = C;
      samples.push_back(sample);
    }
    const real_tools::HandEyeResult result = real_tools::solve_handeye_rotation(samples);
    if (!result.ok) std::cerr << "solver error: " << result.error_msg << "\n";
    CHECK(result.ok);
    const Eigen::Matrix3d R_est = result.R_pitch_from_camera;
    const double recover_err_deg = handeye_angle_deg(R_true, R_est);
    const double ortho_err =
        (R_est.transpose() * R_est - Eigen::Matrix3d::Identity()).norm();
    const double det = R_est.determinant();
    std::cout << "[INFO] handeye solver: recover_err=" << recover_err_deg
              << " deg ortho_err=" << ortho_err << " det=" << det
              << " rot_rms_deg=" << result.rot_rms_deg
              << " used_pairs=" << result.used_pairs
              << " mount(roll,pitch,yaw)=(" << result.mount_roll_deg << ","
              << result.mount_pitch_deg << "," << result.mount_yaw_deg << ")\n";
    CHECK(recover_err_deg < 0.25);
    CHECK(ortho_err < 1e-10);
    CHECK(det > 0.9999);
    CHECK(result.per_sample_rot_err_deg.size() == 15);
    CHECK(result.used_pairs >= 3);
    CHECK(result.rot_rms_deg >= 0.0 && std::isfinite(result.rot_rms_deg));
    CHECK(near(result.mount_roll_deg, truth_roll, 0.5));
    CHECK(near(result.mount_pitch_deg, truth_pitch, 0.5));
    CHECK(near(result.mount_yaw_deg, truth_yaw, 0.5));

    std::vector<real_tools::HandEyeSample> too_few(samples.begin(), samples.begin() + 3);
    CHECK(!real_tools::solve_handeye_rotation(too_few).ok);

    std::vector<real_tools::HandEyeSample> single_axis;
    for (int i = 0; i < 8; ++i) {
      const Eigen::Matrix3d P =
          Eigen::AngleAxisd((10.0 * i) * d2r, Eigen::Vector3d::UnitZ())
              .toRotationMatrix();
      real_tools::HandEyeSample sample;
      sample.R_world_from_pitch = P;
      sample.R_cam_from_board = R_true.transpose() * P.transpose() * W_const;
      single_axis.push_back(sample);
    }
    const real_tools::HandEyeResult degenerate =
        real_tools::solve_handeye_rotation(single_axis);
    CHECK(!degenerate.ok);
    CHECK(degenerate.error_msg.find("excitation") != std::string::npos);
  }

  // 8.2 end-to-end CLI calibrate test.
  TempDir tmp;
  const std::filesystem::path data_dir = tmp.path / "data";
  std::error_code ec;
  std::filesystem::create_directories(data_dir, ec);
  CHECK(!ec);
  const std::filesystem::path tmp_cfg = tmp.path / "robot_calib.yaml";
  CHECK(write_temp_handeye_config(config_path, tmp_cfg));
  CalibConfig cfg_for_handeye;
  try {
    cfg_for_handeye = real_aim::load_calib_config(config_path);
  } catch (const std::exception&) {
    return false;
  }
  CHECK(generate_handeye_dataset(
      data_dir, R_true,
      cfg_for_handeye.extrinsics.imu_to_pitch_link.R_pitch_from_imu));

  const auto exe = tool_exe(tool_dir, "calib_handeye");
  std::string out;
  const int rc = run_tool(
      exe, {"--mode", "calibrate", "--data-dir", data_dir.string(), "--cols", "7",
            "--rows", "5", "--square-mm", "25.0", "--config", tmp_cfg.string(),
            "--max-rot-rms-deg", "1.0"},
      &out);
  if (rc != 0) std::cerr << "calib_handeye output:\n" << out << "\n";
  CHECK(rc == 0);
  CHECK(out.find("R_pitch_from_camera:") != std::string::npos);
  CHECK(out.find("[SAMPLE") != std::string::npos);
  CHECK(out.find("mount_delta_deg:") != std::string::npos);
  double rot_rms = 0.0;
  CHECK(extract_double(out, "rot_rms_deg:", rot_rms));
  CHECK(rot_rms >= 0.0 && rot_rms < 1.0);
  double m_roll = 0.0;
  double m_pitch = 0.0;
  double m_yaw = 0.0;
  CHECK(extract_double(out, "roll=", m_roll));
  CHECK(extract_double(out, "pitch=", m_pitch));
  CHECK(extract_double(out, "yaw=", m_yaw));
  CHECK(near(m_roll, truth_roll, 0.5));
  CHECK(near(m_pitch, truth_pitch, 0.5));
  CHECK(near(m_yaw, truth_yaw, 0.5));
  std::cout << "[PASS] tools/calib/calib_handeye solver+CLI rot_rms=" << rot_rms
            << " mount(roll,pitch,yaw)=(" << m_roll << "," << m_pitch << "," << m_yaw
            << ")\n";
  return true;
}

bool write_all_fd(int fd, const void* data, std::size_t size) {
  const unsigned char* ptr = static_cast<const unsigned char*>(data);
  std::size_t sent = 0;
  while (sent < size) {
    const ssize_t w = ::write(fd, ptr + sent, size - sent);
    if (w > 0) {
      sent += static_cast<std::size_t>(w);
      continue;
    }
    if (w < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

bool read_all_fd(int fd, void* data, std::size_t size) {
  unsigned char* ptr = static_cast<unsigned char*>(data);
  std::size_t got = 0;
  while (got < size) {
    const ssize_t r = ::read(fd, ptr + got, size - got);
    if (r > 0) {
      got += static_cast<std::size_t>(r);
      continue;
    }
    if (r == 0) return false;
    if (errno == EINTR) continue;
    return false;
  }
  return true;
}

struct BridgeChild {
  pid_t pid = -1;
  int to_child = -1;
  int from_child = -1;
  bool waited = false;

  ~BridgeChild() {
    if (to_child >= 0) ::close(to_child);
    if (from_child >= 0) ::close(from_child);
    if (pid > 0 && !waited) {
      ::kill(pid, SIGKILL);
      int status = 0;
      (void)::waitpid(pid, &status, 0);
    }
  }
};

bool test_sim_closedloop_bridge(const std::string& tool_dir, const std::string& config_path) {
  const auto exe = tool_exe(tool_dir, "sim_closedloop_bridge");
  CHECK(std::filesystem::exists(exe));

  int in_pipe[2] = {-1, -1};
  int out_pipe[2] = {-1, -1};
  CHECK(::pipe(in_pipe) == 0);
  CHECK(::pipe(out_pipe) == 0);
  const pid_t pid = ::fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    ::close(in_pipe[1]);
    ::close(out_pipe[0]);
    (void)::dup2(in_pipe[0], STDIN_FILENO);
    (void)::dup2(out_pipe[1], STDOUT_FILENO);
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::execl(exe.c_str(), exe.c_str(), "--config", config_path.c_str(),
            static_cast<char*>(nullptr));
    ::_exit(127);
  }
  ::close(in_pipe[0]);
  ::close(out_pipe[1]);
  BridgeChild child;
  child.pid = pid;
  child.to_child = in_pipe[1];
  child.from_child = out_pipe[0];

  constexpr uint32_t kMagicReset = 0x52535431u;
  constexpr uint32_t kMagicStep = 0x53545031u;
  constexpr uint32_t kMagicQuit = 0x51554954u;
  constexpr uint32_t kReplyOk = 0x4F4B3030u;
  CHECK(sizeof(real_aim::VisionPacket) == 272);
  CHECK(sizeof(real_aim::RobotState) == 80);
  CHECK(sizeof(real_aim::GimbalCommand) == 16);
  CHECK(sizeof(real_aim::PolicyOutput) == 84);

  // RST1
  {
    uint32_t magic = kMagicReset;
    CHECK(write_all_fd(child.to_child, &magic, sizeof(magic)));
    uint32_t reply = 0;
    CHECK(read_all_fd(child.from_child, &reply, sizeof(reply)));
    CHECK(reply == kReplyOk);
  }

  auto make_vis = [](uint64_t seq, int64_t now_ns) {
    real_aim::VisionPacket vis{};
    vis.frame_seq = seq;
    vis.exposure_ts_ns = now_ns - 20'000'000LL;
    real_aim::PlateObs18& plate = vis.plates[0];
    plate.corners_norm = {{-0.038f, 0.024f, 0.038f, 0.024f, 0.038f, -0.024f, -0.038f, -0.024f}};
    plate.pnp_pos_norm = {{0.25f, 0.0f, -0.02f}};
    plate.pnp_rot6d = {{-1.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f}};
    plate.valid = 1.0f;
    vis.armor_size = 0.0f;
    vis.cls_onehot = {{1.0f, 0.0f, 0.0f}};
    vis.locked_id = real_aim::ArmorName::THREE;
    vis.target_epoch = 0;
    vis.has_valid_target = true;
    return vis;
  };
  auto make_state = [](int64_t now_ns, float yaw) {
    real_aim::RobotState st{};
    st.rx_ts_ns = now_ns;
    st.valid = true;
    st.yaw_imu_rad = yaw;
    st.pitch_imu_rad = 0.02f;
    st.chassis_pitch_tilt_rad = 0.0f;
    st.g_body = {{0.0f, 0.0f, -1.0f}};
    st.gyro_body_rads = {{0.0f, 0.0f, 0.1f}};
    st.accel_sf_body_ms2 = {{0.0f, 0.0f, 9.81f}};
    st.yaw_enc_rad = 0.01f;
    st.pitch_enc_rad = 0.02f;
    st.v_prev_ms = 24.5f;
    st.heat_remaining = 100.0f;
    st.enemy_color = real_aim::Color::RED;
    st.aim_enabled = true;
    return st;
  };

  for (int tick = 0; tick < 2; ++tick) {
    const int64_t now_ns = 1'000'000'000LL + static_cast<int64_t>(tick) * 10'000'000LL;
    uint32_t magic = kMagicStep;
    const real_aim::VisionPacket vis = make_vis(static_cast<uint64_t>(tick + 1), now_ns);
    const real_aim::RobotState st = make_state(now_ns, 0.01f * static_cast<float>(tick));
    CHECK(write_all_fd(child.to_child, &magic, sizeof(magic)));
    CHECK(write_all_fd(child.to_child, &now_ns, sizeof(now_ns)));
    CHECK(write_all_fd(child.to_child, &vis, sizeof(vis)));
    CHECK(write_all_fd(child.to_child, &st, sizeof(st)));

    uint32_t ok = 0;
    real_aim::GimbalCommand cmd{};
    real_aim::PolicyOutput po{};
    std::array<float, 78> obs{};
    CHECK(read_all_fd(child.from_child, &ok, sizeof(ok)));
    CHECK(ok == kReplyOk);
    CHECK(read_all_fd(child.from_child, &cmd, sizeof(cmd)));
    CHECK(read_all_fd(child.from_child, &po, sizeof(po)));
    CHECK(read_all_fd(child.from_child, obs.data(), obs.size() * sizeof(float)));

    CHECK(cmd.control_active);
    CHECK(std::isfinite(cmd.yaw_cmd_rad));
    CHECK(std::isfinite(cmd.pitch_cmd_rad));
    CHECK(std::isfinite(po.infer_ms) && po.infer_ms >= 0.0f);
    CHECK(po.cooldown_steps >= 0 && po.cooldown_steps <= 5);
    for (float a : po.action_mean) CHECK(std::isfinite(a));
    for (float e : po.est_pred) CHECK(std::isfinite(e));
    for (float v : obs) CHECK(std::isfinite(v));
  }

  // QUIT
  {
    uint32_t magic = kMagicQuit;
    CHECK(write_all_fd(child.to_child, &magic, sizeof(magic)));
    ::close(child.to_child);
    child.to_child = -1;
    int status = 0;
    CHECK(::waitpid(child.pid, &status, 0) == child.pid);
    child.waited = true;
    CHECK(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);
    ::close(child.from_child);
    child.from_child = -1;
  }

  std::cout << "[PASS] tools/sim_verify/sim_closedloop_bridge RST1 + 2xSTP1 + QUIT protocol OK\n";
  return true;
}

bool test_rerun_viewer(const std::string& /*tool_dir*/, const std::string& config_path) {
  std::filesystem::path script_path;
  const std::filesystem::path cfg_path(config_path);
  const std::array<std::filesystem::path, 4> candidates = {
      cfg_path.parent_path().parent_path() / "tools" / "viz" / "rerun_viewer.py",
      cfg_path.parent_path() / "tools" / "viz" / "rerun_viewer.py",
      std::filesystem::path("REAL") / "tools" / "viz" / "rerun_viewer.py",
      std::filesystem::path("tools") / "viz" / "rerun_viewer.py",
  };
  for (const auto& candidate : candidates) {
    std::error_code ec;
    if (std::filesystem::exists(candidate, ec)) {
      script_path = candidate;
      break;
    }
  }
  if (script_path.empty()) {
    std::cerr << "rerun_viewer.py not found\n";
    return false;
  }

  TempDir tmp;
  CalibConfig cfg = real_aim::load_calib_config(config_path);
  cfg.runtime.blackbox_log.enabled = true;
  cfg.runtime.blackbox_log.output_dir = tmp.path.string();
  cfg.runtime.blackbox_log.flush_interval_steps = 1;
  real_telemetry::BlackBoxLogger logger(cfg, 16);
  CHECK(logger.start("rerun_test"));

  const std::array<double, 3> p_c_true = {2.0, 0.4, -0.1};
  const std::array<double, 3> v_rel_true = {0.5, -1.0, 0.0};
  const double omega_true = 6.0;
  const double r_a_true = 0.26;
  const double r_b_true = 0.22;
  const double dz_true = 0.04;
  const double yaw_imu_true = 0.123456;
  const double pitch_imu_true = -0.067890;
  const double yaw_cmd_true = 0.234567;
  const double pitch_cmd_true = -0.123456;

  for (int i = 0; i < 2; ++i) {
    BlackBoxFrame f{};
    f.now_ns = 1'000'000'000LL + static_cast<int64_t>(i) * 10'000'000LL;
    f.vision.frame_seq = static_cast<uint64_t>(i + 1);
    f.vision.exposure_ts_ns = f.now_ns - 10'000'000LL;
    f.vision.plates[0].valid = 1.0f;
    f.vision.plates[0].pnp_pos_norm = {2.0f / 8.0f, 0.4f / 8.0f, -0.1f / 8.0f};
    f.vision.plates[0].pnp_rot6d = {-1.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f};
    f.vision.armor_size = 0.0f;
    f.vision.cls_onehot = {{1.0f, 0.0f, 0.0f}};
    f.vision.locked_id = real_aim::ArmorName::THREE;
    f.vision.target_epoch = 1;
    f.vision.has_valid_target = true;
    f.robot_state.rx_ts_ns = f.now_ns - 1'000'000LL;
    f.robot_state.valid = true;
    f.robot_state.yaw_imu_rad = static_cast<float>(yaw_imu_true);
    f.robot_state.pitch_imu_rad = static_cast<float>(pitch_imu_true);
    f.robot_state.g_body = {{0.0f, 0.0f, -1.0f}};
    f.robot_state.accel_sf_body_ms2 = {{0.0f, 0.0f, 9.81f}};
    f.policy_output.action_mean = {{0.1f, -0.2f, 0.3f}};
    f.policy_output.est_pred.fill(0.0f);
    for (int k = 0; k < 3; ++k) {
      f.policy_output.est_pred[static_cast<std::size_t>(k)] =
          static_cast<float>(p_c_true[static_cast<std::size_t>(k)] / 8.0);
      f.policy_output.est_pred[static_cast<std::size_t>(3 + k)] =
          static_cast<float>(v_rel_true[static_cast<std::size_t>(k)] / 4.0);
    }
    f.policy_output.est_pred[6] = static_cast<float>(omega_true / 12.0);
    f.policy_output.est_pred[10] = static_cast<float>(r_a_true / 0.4);
    f.policy_output.est_pred[11] = static_cast<float>(r_b_true / 0.4);
    f.policy_output.est_pred[12] = static_cast<float>(dz_true / 0.15);
    f.policy_output.infer_ms = 1.25f;
    f.policy_output.fire_ready = true;
    f.policy_output.cooldown_steps = 0;
    f.gimbal_command.control_active = true;
    f.gimbal_command.yaw_cmd_rad = static_cast<float>(yaw_cmd_true);
    f.gimbal_command.pitch_cmd_rad = static_cast<float>(pitch_cmd_true);
    f.gimbal_command.fire = true;
    CHECK(logger.record(f));
  }
  logger.stop();
  const std::string bbx_path = logger.active_file_path();
  CHECK(!bbx_path.empty());

  std::string out;
  const int rc = run_tool(std::filesystem::path("python3"),
                          {script_path.string(), "--verify-bbx", bbx_path}, &out);
  if (rc != 0) std::cerr << "rerun_viewer verify output:\n" << out << "\n";
  CHECK(rc == 0);
  CHECK(out.find("first_frame:") != std::string::npos);
  CHECK(out.find("last_frame:") != std::string::npos);
  for (int k = 0; k < 4; ++k) {
    CHECK(out.find("armor_plate_" + std::to_string(k) + "=") != std::string::npos);
  }
  double yaw_imu = 0.0;
  double pitch_imu = 0.0;
  double yaw_cmd = 0.0;
  double pitch_cmd = 0.0;
  CHECK(extract_double(out, "yaw_imu=", yaw_imu));
  CHECK(extract_double(out, "pitch_imu=", pitch_imu));
  CHECK(extract_double(out, "yaw_cmd=", yaw_cmd));
  CHECK(extract_double(out, "pitch_cmd=", pitch_cmd));
  CHECK(near(yaw_imu, yaw_imu_true, 1e-3));
  CHECK(near(pitch_imu, pitch_imu_true, 1e-3));
  CHECK(near(yaw_cmd, yaw_cmd_true, 1e-3));
  CHECK(near(pitch_cmd, pitch_cmd_true, 1e-3));
  std::array<double, 3> p_c{};
  std::array<double, 3> v_rel{};
  CHECK(extract_list3(out, "p_c=", p_c));
  CHECK(extract_list3(out, "v_rel=", v_rel));
  for (int k = 0; k < 3; ++k) {
    CHECK(near(p_c[static_cast<std::size_t>(k)], p_c_true[static_cast<std::size_t>(k)], 1e-3));
    CHECK(near(v_rel[static_cast<std::size_t>(k)],
               v_rel_true[static_cast<std::size_t>(k)], 1e-3));
  }
  double omega = 0.0;
  double r_a = 0.0;
  double r_b = 0.0;
  double dz = 0.0;
  CHECK(extract_double(out, "omega=", omega));
  CHECK(extract_double(out, "r_A=", r_a));
  CHECK(extract_double(out, "r_B=", r_b));
  CHECK(extract_double(out, "dz=", dz));
  CHECK(near(omega, omega_true, 1e-3));
  CHECK(near(r_a, r_a_true, 1e-3));
  CHECK(near(r_b, r_b_true, 1e-3));
  CHECK(near(dz, dz_true, 1e-3));
  for (int k = 0; k < 4; ++k) {
    std::array<double, 3> plate{};
    CHECK(extract_list3(out, "armor_plate_" + std::to_string(k) + "=", plate));
    for (double v : plate) CHECK(std::isfinite(v));
  }
  std::cout << "[PASS] tools/viz/rerun_viewer.py verify-bbx p_c=["
            << p_c[0] << "," << p_c[1] << "," << p_c[2] << "] omega=" << omega
            << " r_A=" << r_a << " r_B=" << r_b << " dz=" << dz
            << " plates=4\n";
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
      {"comms_test_tool", test_comms_test_tool},
      {"calib_handeye", test_calib_handeye},
      {"sim_closedloop_bridge", test_sim_closedloop_bridge},
      {"rerun_viewer", test_rerun_viewer},
      {"protocol_v2_tools", test_protocol_v2_tools},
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
