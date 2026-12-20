#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "calib_handeye_solver.hpp"
#include "common/calib_config.hpp"
#include "comms/protocol.hpp"
#include "comms/serial_transport.hpp"
#include "vision/camera_driver.hpp"

namespace {

using real_aim::CalibConfig;
using real_comms::McuToHostPayload;
using real_comms::StreamParser;

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;

struct Options {
  std::string mode = "calibrate";
  std::string source = "hik";
  int camera_id = 0;
  std::string video_path;
  std::string data_dir;
  int cols = 0;
  int rows = 0;
  double square_mm = 0.0;
  std::string config_path;
  std::string device;
  bool device_set = false;
  int baud = 0;
  bool baud_set = false;
  int target_count = 15;
  double max_gyro_rads = 0.05;
  double max_rot_rms_deg = 1.0;
  int protocol = 0;  // 0 = from config; 1 (v1 legacy) | 2 (CRC16 v2)
  bool help = false;
};

bool parse_args(int argc, char** argv, Options& opts) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](std::string& out) -> bool {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << arg << "\n";
        return false;
      }
      out = argv[++i];
      return true;
    };
    std::string value;
    try {
      if (arg == "--mode") {
        if (!need_value(opts.mode)) return false;
      } else if (arg == "--source") {
        if (!need_value(opts.source)) return false;
      } else if (arg == "--camera-id") {
        if (!need_value(value)) return false;
        opts.camera_id = std::stoi(value);
      } else if (arg == "--video") {
        if (!need_value(opts.video_path)) return false;
      } else if (arg == "--data-dir") {
        if (!need_value(opts.data_dir)) return false;
      } else if (arg == "--cols") {
        if (!need_value(value)) return false;
        opts.cols = std::stoi(value);
      } else if (arg == "--rows") {
        if (!need_value(value)) return false;
        opts.rows = std::stoi(value);
      } else if (arg == "--square-mm") {
        if (!need_value(value)) return false;
        opts.square_mm = std::stod(value);
      } else if (arg == "--config") {
        if (!need_value(opts.config_path)) return false;
      } else if (arg == "--device") {
        if (!need_value(opts.device)) return false;
        opts.device_set = true;
      } else if (arg == "--baud") {
        if (!need_value(value)) return false;
        opts.baud = std::stoi(value);
        opts.baud_set = true;
      } else if (arg == "--target-count") {
        if (!need_value(value)) return false;
        opts.target_count = std::stoi(value);
      } else if (arg == "--max-gyro-rads") {
        if (!need_value(value)) return false;
        opts.max_gyro_rads = std::stod(value);
      } else if (arg == "--max-rot-rms-deg") {
        if (!need_value(value)) return false;
        opts.max_rot_rms_deg = std::stod(value);
      } else if (arg == "--protocol") {
        if (!need_value(value)) return false;
        if (value != "1" && value != "2") {
          std::cerr << "Invalid --protocol: " << value << " (expected 1|2)\n";
          return false;
        }
        opts.protocol = (value == "2") ? 2 : 1;
      } else if (arg == "--help" || arg == "-h") {
        opts.help = true;
        return true;
      } else {
        std::cerr << "Unknown argument: " << arg << "\n";
        return false;
      }
    } catch (const std::exception&) {
      std::cerr << "Invalid numeric value for " << arg << "\n";
      return false;
    }
  }
  return true;
}

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " [--mode <capture|calibrate>] --data-dir <dir> --cols <inner_cols>"
         " --rows <inner_rows> --square-mm <mm> --config <robot_calib.yaml>\n"
      << "       capture options: [--source <hik|v4l2|video>] [--camera-id 0]"
         " [--video <path>] [--device /dev/ttyACM0] [--baud 921600]\n"
      << "                        [--protocol <1|2>] [--target-count 15]"
         " [--max-gyro-rads 0.05]\n"
      << "       calibrate options: [--max-rot-rms-deg 1.0]\n";
}

int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string trim_copy(const std::string& s) {
  std::size_t begin = 0;
  while (begin < s.size() &&
         std::isspace(static_cast<unsigned char>(s[begin])) != 0) {
    ++begin;
  }
  std::size_t end = s.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(s[end - 1])) != 0) {
    --end;
  }
  return s.substr(begin, end - begin);
}

std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> fields;
  std::string current;
  for (char c : line) {
    if (c == ',') {
      fields.push_back(trim_copy(current));
      current.clear();
    } else {
      current.push_back(c);
    }
  }
  fields.push_back(trim_copy(current));
  return fields;
}

struct SampleRow {
  std::string image_file;
  double qw = 1.0;
  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
  double yaw_imu_rad = 0.0;
  double pitch_imu_rad = 0.0;
  unsigned int flags = 0;
};

bool load_samples_csv(const std::filesystem::path& csv_path,
                      std::vector<SampleRow>& rows) {
  std::ifstream in(csv_path);
  if (!in.is_open()) return false;
  std::string line;
  std::size_t line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    line = trim_copy(line);
    if (line.empty()) continue;
    const std::vector<std::string> fields = split_csv_line(line);
    if (!fields.empty() && fields[0] == "image_file") continue;
    if (fields.size() < 8) {
      std::cerr << "[WARN] samples.csv line " << line_no << ": expected 8 columns\n";
      continue;
    }
    try {
      SampleRow row;
      row.image_file = fields[0];
      row.qw = std::stod(fields[1]);
      row.qx = std::stod(fields[2]);
      row.qy = std::stod(fields[3]);
      row.qz = std::stod(fields[4]);
      row.yaw_imu_rad = std::stod(fields[5]);
      row.pitch_imu_rad = std::stod(fields[6]);
      row.flags = static_cast<unsigned int>(std::stoul(fields[7], nullptr, 0));
      rows.push_back(row);
    } catch (const std::exception&) {
      std::cerr << "[WARN] samples.csv line " << line_no << ": invalid numeric field\n";
    }
  }
  return true;
}

Eigen::Matrix3d compute_world_from_pitch(double qw, double qx, double qy, double qz,
                                         double yaw_imu_rad, double pitch_imu_rad,
                                         unsigned int flags,
                                         const Eigen::Matrix3d& R_pitch_from_imu) {
  const bool quat_valid_flag = (flags & real_comms::kFlagQuatValid) != 0u;
  if (quat_valid_flag) {
    const bool q_finite = std::isfinite(qw) && std::isfinite(qx) &&
                          std::isfinite(qy) && std::isfinite(qz);
    const double norm =
        q_finite ? std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz) : 0.0;
    if (q_finite && norm > 1e-3) {
      Eigen::Quaterniond q(qw, qx, qy, qz);
      q.normalize();
      const Eigen::Matrix3d R_world_from_imu = q.toRotationMatrix();
      return R_world_from_imu * R_pitch_from_imu.transpose();
    }
  }
  const Eigen::Matrix3d Rz =
      Eigen::AngleAxisd(yaw_imu_rad, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const Eigen::Matrix3d Ry =
      Eigen::AngleAxisd(-pitch_imu_rad, Eigen::Vector3d::UnitY()).toRotationMatrix();
  return Rz * Ry;
}

Eigen::Matrix3d compute_world_from_pitch(const McuToHostPayload& p,
                                         const Eigen::Matrix3d& R_pitch_from_imu) {
  return compute_world_from_pitch(
      p.quat_wxyz[0], p.quat_wxyz[1], p.quat_wxyz[2], p.quat_wxyz[3],
      p.yaw_imu_rad, p.pitch_imu_rad, static_cast<unsigned int>(p.flags),
      R_pitch_from_imu);
}

Eigen::Matrix3d compute_world_from_pitch(const SampleRow& row,
                                         const Eigen::Matrix3d& R_pitch_from_imu) {
  return compute_world_from_pitch(row.qw, row.qx, row.qy, row.qz, row.yaw_imu_rad,
                                  row.pitch_imu_rad, row.flags, R_pitch_from_imu);
}

bool matrix_finite(const Eigen::Matrix3d& m) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(m(r, c))) return false;
    }
  }
  return true;
}

bool append_csv_row(const std::filesystem::path& csv_path,
                    const std::string& image_name, const McuToHostPayload& raw,
                    std::string& error) {
  bool need_header = true;
  std::error_code ec;
  if (std::filesystem::exists(csv_path, ec) && !ec) {
    const uintmax_t size = std::filesystem::file_size(csv_path, ec);
    if (!ec && size > 0) need_header = false;
  }
  std::ofstream out(csv_path, std::ios::app);
  if (!out.is_open()) {
    error = "cannot open " + csv_path.string() + " for append";
    return false;
  }
  if (need_header) {
    out << "image_file,qw,qx,qy,qz,yaw_imu_rad,pitch_imu_rad,flags\n";
  }
  out << image_name << "," << std::setprecision(9) << raw.quat_wxyz[0] << ","
      << raw.quat_wxyz[1] << "," << raw.quat_wxyz[2] << "," << raw.quat_wxyz[3]
      << "," << raw.yaw_imu_rad << "," << raw.pitch_imu_rad << ","
      << static_cast<unsigned int>(raw.flags) << "\n";
  if (!out.good()) {
    error = "failed while writing " + csv_path.string();
    return false;
  }
  return true;
}

std::vector<cv::Point3f> make_object_points(int cols, int rows, double square_m) {
  std::vector<cv::Point3f> points;
  points.reserve(static_cast<std::size_t>(cols * rows));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      points.emplace_back(static_cast<float>(c * square_m),
                          static_cast<float>(r * square_m), 0.0f);
    }
  }
  return points;
}

bool detect_chessboard(const cv::Mat& bgr, const cv::Size& board_size,
                       std::vector<cv::Point2f>& corners, bool fast_live_mode = false) {
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  const int flags_fast = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE |
                         cv::CALIB_CB_FAST_CHECK;
  const int flags_fallback = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;
  bool found = false;
  if (fast_live_mode) {
    cv::Mat detect_gray;
    double scale = 1.0;
    if (gray.cols > 640) {
      scale = 640.0 / static_cast<double>(gray.cols);
      cv::resize(gray, detect_gray, cv::Size(), scale, scale, cv::INTER_AREA);
    } else {
      detect_gray = gray;
    }
    found = cv::findChessboardCorners(detect_gray, board_size, corners, flags_fast);
    if (!found ||
        corners.size() !=
            static_cast<std::size_t>(board_size.width * board_size.height)) {
      return false;
    }
    if (scale < 1.0) {
      const float inv_scale = static_cast<float>(1.0 / scale);
      for (auto& p : corners) {
        p.x *= inv_scale;
        p.y *= inv_scale;
      }
    }
  } else {
    found = cv::findChessboardCorners(gray, board_size, corners, flags_fast);
    if (!found) {
      found = cv::findChessboardCorners(gray, board_size, corners, flags_fallback);
    }
    if (!found ||
        corners.size() !=
            static_cast<std::size_t>(board_size.width * board_size.height)) {
      return false;
    }
  }
  cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
                   cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER,
                                    30, 0.001));
  // OpenCV may return a 180-degree-reversed corner sequence depending on view.
  // Normalize the start corner toward the image top-left so the board frame is
  // consistent across all views (the chessboard itself is 180-deg symmetric).
  if (corners.size() >= 2) {
    const cv::Point2f& front = corners.front();
    const cv::Point2f& back = corners.back();
    if (back.y < front.y || (back.y == front.y && back.x < front.x)) {
      std::reverse(corners.begin(), corners.end());
    }
  }
  return true;
}

int sample_index_from_name(const std::string& filename) {
  const std::string stem = std::filesystem::path(filename).stem().string();
  if (stem.rfind("sample_", 0) != 0) return 0;
  const std::string digits = stem.substr(7);
  if (digits.empty()) return 0;
  for (unsigned char c : digits) {
    if (std::isdigit(c) == 0) return 0;
  }
  try {
    return std::stoi(digits);
  } catch (const std::exception&) {
    return 0;
  }
}

int max_sample_index(const std::filesystem::path& dir,
                     const std::vector<SampleRow>& rows) {
  int max_num = 0;
  for (const auto& row : rows) {
    max_num = std::max(max_num, sample_index_from_name(row.image_file));
  }
  std::error_code ec;
  if (std::filesystem::is_directory(dir, ec)) {
    for (const auto& entry :
         std::filesystem::directory_iterator(dir, ec)) {
      if (ec) break;
      if (!entry.is_regular_file()) continue;
      max_num = std::max(max_num, sample_index_from_name(entry.path().filename().string()));
    }
  }
  return max_num;
}

std::string sample_filename(int index) {
  std::ostringstream oss;
  oss << "sample_" << std::setw(4) << std::setfill('0') << index << ".png";
  return oss.str();
}

void put_outlined_text(cv::Mat& img, const std::string& text, const cv::Point& org,
                       double scale, const cv::Scalar& color) {
  cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, cv::Scalar(0, 0, 0), 3,
              cv::LINE_AA);
  cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}

void draw_capture_hud(cv::Mat& img, const cv::Size& board_size, bool board_found,
                      const std::vector<cv::Point2f>& corners, bool imu_ok,
                      double age_ms, bool still, double gyro_norm, bool novel,
                      double d_ang_deg, int saved_count, int target_count,
                      bool ready, const std::string& wait_reason,
                      const std::string& status_banner) {
  if (board_found && !corners.empty()) {
    cv::drawChessboardCorners(img, board_size, corners, true);
  }
  int y = 30;
  const int x = 15;
  const double scale = 0.65;
  const cv::Scalar white(255, 255, 255);
  const cv::Scalar green(0, 220, 0);
  const cv::Scalar red(0, 0, 230);
  const cv::Scalar yellow(0, 220, 255);

  put_outlined_text(img, board_found ? "BOARD: OK" : "BOARD: NONE", cv::Point(x, y),
                    scale, board_found ? green : red);
  y += 26;
  std::ostringstream imu_line;
  if (imu_ok) {
    imu_line << "IMU: OK (age=" << std::fixed << std::setprecision(1) << age_ms << " ms)";
  } else {
    imu_line << "IMU: STALE (age=" << std::fixed << std::setprecision(1) << age_ms
             << " ms)";
  }
  put_outlined_text(img, imu_line.str(), cv::Point(x, y), scale, imu_ok ? green : red);
  y += 26;
  std::ostringstream motion_line;
  motion_line << "MOTION: " << (still ? "STILL" : "MOVING") << " (gyro="
              << std::fixed << std::setprecision(4) << gyro_norm << " rad/s)";
  put_outlined_text(img, motion_line.str(), cv::Point(x, y), scale,
                    still ? green : red);
  y += 26;
  std::ostringstream novelty_line;
  novelty_line << "NOVELTY: d_ang=" << std::fixed << std::setprecision(2)
               << d_ang_deg << " deg";
  put_outlined_text(img, novelty_line.str(), cv::Point(x, y), scale,
                    novel ? green : yellow);
  y += 26;
  const std::string ready_line =
      ready ? std::string("[READY - Press S]") : ("[WAIT - " + wait_reason + "]");
  put_outlined_text(img, ready_line, cv::Point(x, y), scale, ready ? green : yellow);
  y += 26;
  const std::string saved_line = "Saved: " + std::to_string(saved_count) + " / " +
                                 std::to_string(target_count);
  put_outlined_text(img, saved_line, cv::Point(x, y), scale, white);
  if (!status_banner.empty()) {
    y += 26;
    put_outlined_text(img, status_banner, cv::Point(x, y), scale, white);
  }
  const std::string help_line = "[S] Save  [F] Force  [C] Calibrate  [Q/ESC] Quit";
  put_outlined_text(img, help_line, cv::Point(x, img.rows - 15), scale, white);
}

int run_calibrate(const Options& opts, const CalibConfig& cfg) {
  const std::filesystem::path data_dir(opts.data_dir);
  const std::filesystem::path csv_path = data_dir / "samples.csv";
  std::vector<SampleRow> rows;
  if (!load_samples_csv(csv_path, rows)) {
    std::cerr << "[ERROR] cannot open " << csv_path.string() << "\n";
    return 1;
  }
  if (rows.empty()) {
    std::cerr << "[ERROR] no samples found in " << csv_path.string() << "\n";
    return 1;
  }

  const double square_m = opts.square_mm * 1e-3;
  const cv::Size board_size(opts.cols, opts.rows);
  const std::vector<cv::Point3f> object_points =
      make_object_points(opts.cols, opts.rows, square_m);

  const auto& cam = cfg.vision.camera;
  cv::Mat K = cv::Mat::zeros(3, 3, CV_64F);
  K.at<double>(0, 0) = cam.intrinsics.fx;
  K.at<double>(1, 1) = cam.intrinsics.fy;
  K.at<double>(0, 2) = cam.intrinsics.cx;
  K.at<double>(1, 2) = cam.intrinsics.cy;
  K.at<double>(2, 2) = 1.0;
  const cv::Mat dist = (cv::Mat_<double>(5, 1) << cam.distortion.k1,
                        cam.distortion.k2, cam.distortion.p1,
                        cam.distortion.p2, cam.distortion.k3);
  const Eigen::Matrix3d R_pitch_from_imu =
      cfg.extrinsics.imu_to_pitch_link.R_pitch_from_imu;

  std::vector<real_tools::HandEyeSample> samples;
  std::vector<std::string> sample_names;
  std::vector<double> sample_pnp_rms;
  for (std::size_t idx = 0; idx < rows.size(); ++idx) {
    const SampleRow& row = rows[idx];
    std::filesystem::path image_path(row.image_file);
    if (image_path.is_relative()) {
      image_path = data_dir / image_path;
    }
    const cv::Mat img = cv::imread(image_path.string(), cv::IMREAD_COLOR);
    if (img.empty()) {
      std::cerr << "[WARN] sample " << (idx + 1) << " file=" << row.image_file
                << ": cannot read image, skipped\n";
      continue;
    }
    std::vector<cv::Point2f> corners;
    if (!detect_chessboard(img, board_size, corners)) {
      std::cerr << "[WARN] sample " << (idx + 1) << " file=" << row.image_file
                << ": chessboard not found, skipped\n";
      continue;
    }
    cv::Mat rvec;
    cv::Mat tvec;
    bool pnp_ok = false;
    try {
      pnp_ok = cv::solvePnP(object_points, corners, K, dist, rvec, tvec, false,
                            cv::SOLVEPNP_ITERATIVE);
    } catch (const cv::Exception&) {
      pnp_ok = false;
    }
    if (!pnp_ok) {
      std::cerr << "[WARN] sample " << (idx + 1) << " file=" << row.image_file
                << ": solvePnP failed, skipped\n";
      continue;
    }
    cv::Mat R_cv;
    cv::Rodrigues(rvec, R_cv);
    Eigen::Matrix3d R_cam_from_board = Eigen::Matrix3d::Identity();
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        R_cam_from_board(r, c) = R_cv.at<double>(r, c);
      }
    }
    double pnp_rms = 0.0;
    try {
      std::vector<cv::Point2f> projected;
      cv::projectPoints(object_points, rvec, tvec, K, dist, projected);
      if (!projected.empty() && projected.size() == corners.size()) {
        double sum_sq = 0.0;
        for (std::size_t k = 0; k < projected.size(); ++k) {
          const double dx = static_cast<double>(projected[k].x) -
                            static_cast<double>(corners[k].x);
          const double dy = static_cast<double>(projected[k].y) -
                            static_cast<double>(corners[k].y);
          sum_sq += dx * dx + dy * dy;
        }
        pnp_rms = std::sqrt(sum_sq / static_cast<double>(projected.size()));
      }
    } catch (const cv::Exception&) {
      pnp_rms = 0.0;
    }
    const Eigen::Matrix3d R_world_from_pitch =
        compute_world_from_pitch(row, R_pitch_from_imu);
    if (!matrix_finite(R_world_from_pitch) || !matrix_finite(R_cam_from_board)) {
      std::cerr << "[WARN] sample " << (idx + 1) << " file=" << row.image_file
                << ": non-finite rotation, skipped\n";
      continue;
    }
    real_tools::HandEyeSample sample;
    sample.R_world_from_pitch = R_world_from_pitch;
    sample.R_cam_from_board = R_cam_from_board;
    samples.push_back(sample);
    sample_names.push_back(row.image_file);
    sample_pnp_rms.push_back(pnp_rms);
  }

  if (samples.empty()) {
    std::cerr << "[ERROR] no valid chessboard samples for hand-eye calibration\n";
    return 1;
  }

  const real_tools::HandEyeResult result =
      real_tools::solve_handeye_rotation(samples);
  if (!result.ok) {
    std::cerr << "[ERROR] hand-eye solve failed: " << result.error_msg << "\n";
    return 1;
  }

  std::cout << std::fixed << std::setprecision(4);
  for (std::size_t i = 0; i < sample_names.size(); ++i) {
    std::cout << "[SAMPLE " << std::setw(2) << std::setfill('0') << (i + 1)
              << std::setfill(' ') << "] file=" << sample_names[i]
              << " pnp_rms=" << sample_pnp_rms[i] << " px rot_err="
              << result.per_sample_rot_err_deg[i] << " deg\n";
  }
  std::cout << "--- handeye result ---\n";
  std::cout << "samples_used: " << result.per_sample_rot_err_deg.size() << "\n";
  std::cout << "used_pairs: " << result.used_pairs << "\n";
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "rot_rms_deg: " << result.rot_rms_deg << "\n";
  std::cout << "rot_max_deg: " << result.rot_max_deg << "\n";
  std::cout << "metrics: rot_rms_deg=" << result.rot_rms_deg
            << " rot_max_deg=" << result.rot_max_deg
            << " used_pairs=" << result.used_pairs << "\n";
  std::cout << "mount_delta_deg: roll=" << result.mount_roll_deg
            << " pitch=" << result.mount_pitch_deg
            << " yaw=" << result.mount_yaw_deg << "\n";
  std::cout << "--- robot_calib.yaml extrinsics.camera_to_pitch_link snippet ---\n";
  std::cout << "extrinsics:\n";
  std::cout << "  camera_to_pitch_link:\n";
  std::cout << "    R_pitch_from_camera:\n";
  std::cout << std::fixed << std::setprecision(8);
  for (int r = 0; r < 3; ++r) {
    std::cout << "      - [" << result.R_pitch_from_camera(r, 0) << ", "
              << result.R_pitch_from_camera(r, 1) << ", "
              << result.R_pitch_from_camera(r, 2) << "]\n";
  }
  if (result.rot_rms_deg <= opts.max_rot_rms_deg) {
    return 0;
  }
  std::cout << "[WARN] rot_rms_deg " << result.rot_rms_deg
            << " deg exceeds max_rot_rms_deg " << opts.max_rot_rms_deg << " deg\n";
  return 1;
}

int run_capture(const Options& opts, const CalibConfig& cfg) {
  const char* display_env = std::getenv("DISPLAY");
  const char* wayland_env = std::getenv("WAYLAND_DISPLAY");
  const bool has_display =
      (display_env != nullptr && display_env[0] != '\0') ||
      (wayland_env != nullptr && wayland_env[0] != '\0');
  if (!has_display) {
    std::cerr << "[ERROR] DISPLAY / WAYLAND_DISPLAY is not set. Run on a desktop session or "
                 "enable X11 forwarding (ssh -X).\n";
    return 1;
  }
  std::error_code ec;
  const std::filesystem::path data_dir(opts.data_dir);
  std::filesystem::create_directories(data_dir, ec);
  if (ec) {
    std::cerr << "[ERROR] failed to create data directory " << opts.data_dir << "\n";
    return 1;
  }
  const std::filesystem::path csv_path = data_dir / "samples.csv";
  const Eigen::Matrix3d R_pitch_from_imu =
      cfg.extrinsics.imu_to_pitch_link.R_pitch_from_imu;
  const cv::Size board_size(opts.cols, opts.rows);

  std::vector<SampleRow> existing_rows;
  if (std::filesystem::exists(csv_path, ec)) {
    if (!load_samples_csv(csv_path, existing_rows)) {
      std::cerr << "[ERROR] cannot read existing " << csv_path.string() << "\n";
      return 1;
    }
  }
  std::vector<Eigen::Matrix3d> history;
  history.reserve(existing_rows.size());
  for (const auto& row : existing_rows) {
    const Eigen::Matrix3d R = compute_world_from_pitch(row, R_pitch_from_imu);
    if (matrix_finite(R)) history.push_back(R);
  }
  int saved_count = static_cast<int>(existing_rows.size());
  int next_index = max_sample_index(data_dir, existing_rows) + 1;
  if (saved_count > 0) {
    std::cout << "[PRELOAD] existing samples=" << saved_count << " in "
              << opts.data_dir << "\n";
  }

  const std::string device =
      opts.device_set ? opts.device : cfg.runtime.comms.device;
  const int baud = opts.baud_set ? opts.baud : cfg.runtime.comms.baudrate;
  std::cout << "[INFO] Opening serial device (" << device << " @ " << baud << " baud)...\n"
            << std::flush;
  real_comms::SerialTransport serial(device, baud);
  if (!serial.open()) {
    std::cerr << "[ERROR] failed to open serial device " << device << " @ " << baud
              << " baud\n";
    return 1;
  }
  std::cout << "[INFO] Serial opened successfully.\n" << std::flush;

  std::cout << "[INFO] Opening camera (source=" << opts.source << ")...\n"
            << std::flush;
  std::unique_ptr<real_vision::CameraDriver> hik_camera;
  cv::VideoCapture cap;
  if (opts.source == "hik") {
    hik_camera = std::make_unique<real_vision::CameraDriver>();
    if (!hik_camera->open(cfg.vision)) {
      std::cerr << "[ERROR] HIK camera open failed (ENABLE_HIK_CAMERA=OFF or device "
                   "unavailable). Use --source v4l2 or --source video.\n";
      serial.close();
      return 1;
    }
  } else if (opts.source == "v4l2") {
    cap.open(opts.camera_id);
    if (!cap.isOpened()) {
      std::cerr << "[ERROR] failed to open V4L2 camera id=" << opts.camera_id << "\n";
      serial.close();
      return 1;
    }
  } else if (opts.source == "video") {
    if (opts.video_path.empty()) {
      std::cerr << "[ERROR] --source video requires --video <path>\n";
      serial.close();
      return 1;
    }
    cap.open(opts.video_path);
    if (!cap.isOpened()) {
      std::cerr << "[ERROR] failed to open video file: " << opts.video_path << "\n";
      serial.close();
      return 1;
    }
  } else {
    std::cerr << "[ERROR] invalid --source: " << opts.source
              << " (expected hik|v4l2|video)\n";
    serial.close();
    return 1;
  }
  std::cout << "[INFO] Camera opened successfully.\n" << std::flush;

  const std::string window_name = "REAL Hand-Eye Calibration";
  std::cout << "[INFO] Creating GUI window...\n" << std::flush;
  try {
    cv::namedWindow(window_name, cv::WINDOW_NORMAL);
  } catch (const cv::Exception& e) {
    std::cerr << "[ERROR] cannot create GUI window: " << e.what() << "\n";
    serial.close();
    if (hik_camera) {
      hik_camera->close();
    } else {
      cap.release();
    }
    return 1;
  }
  std::cout << "[INFO] Grabbing frames (press S to save, C to calibrate, Q/ESC to quit)...\n"
            << std::flush;

  StreamParser parser;
  parser.set_protocol_version(opts.protocol);
  McuToHostPayload latest{};
  bool has_packet = false;
  int64_t last_packet_ns = 0;
  auto drain_serial = [&]() {
    std::array<uint8_t, 1024> buffer{};
    for (int iter = 0; iter < 64; ++iter) {
      const int n = serial.read_some(buffer.data(), buffer.size(), 0);
      if (n <= 0) break;
      parser.feed(buffer.data(), static_cast<std::size_t>(n));
      McuToHostPayload payload{};
      while (real_comms::pop_payload_compat(parser, payload)) {
        latest = payload;
        has_packet = true;
        last_packet_ns = steady_now_ns();
      }
    }
  };
  auto allocate_sample_path = [&]() {
    for (;;) {
      const std::filesystem::path candidate = data_dir / sample_filename(next_index);
      if (!std::filesystem::exists(candidate, ec)) return candidate;
      ++next_index;
    }
  };

  std::string status_banner = "Ready - find chessboard";
  bool run_calibration_after_loop = false;
  bool frame_failure = false;
  bool first_frame_logged = false;
  int consecutive_failures = 0;
  for (;;) {
    cv::Mat raw_bgr;
    bool grabbed = false;
    if (hik_camera) {
      int64_t ts_ns = 0;
      grabbed = hik_camera->grab(raw_bgr, ts_ns);
    } else {
      grabbed = cap.read(raw_bgr);
    }
    if (!grabbed || raw_bgr.empty()) {
      if (opts.source == "video") break;
      ++consecutive_failures;
      const int timeout_key_raw = cv::waitKey(10);
      const int timeout_key =
          (timeout_key_raw >= 0) ? (timeout_key_raw & 0xFF) : -1;
      if (timeout_key == 'q' || timeout_key == 'Q' || timeout_key == 27) {
        break;
      }
      if (consecutive_failures >= 5) {
        std::cerr << "[ERROR] Failed to grab frame (5 consecutive timeouts)\n";
        frame_failure = true;
        break;
      }
      continue;
    }
    consecutive_failures = 0;
    if (!first_frame_logged) {
      std::cout << "[INFO] First frame received: " << raw_bgr.cols << "x" << raw_bgr.rows
                << "\n"
                << std::flush;
      first_frame_logged = true;
    }

    std::vector<cv::Point2f> corners;
    const bool board_found =
        detect_chessboard(raw_bgr, board_size, corners, /*fast_live_mode=*/true);
    drain_serial();
    const int64_t now_ns = steady_now_ns();
    const double age_ms =
        has_packet
            ? std::max(0.0, static_cast<double>(now_ns - last_packet_ns) / 1e6)
            : 1e9;
    const bool imu_flag_ok =
        has_packet && ((latest.flags & real_comms::kFlagImuValid) != 0u);
    const bool imu_ok = imu_flag_ok && age_ms < 100.0;
    double gyro_norm = 1e9;
    if (has_packet) {
      const double gx = latest.gyro_raw_rads[0];
      const double gy = latest.gyro_raw_rads[1];
      const double gz = latest.gyro_raw_rads[2];
      if (std::isfinite(gx) && std::isfinite(gy) && std::isfinite(gz)) {
        gyro_norm = std::sqrt(gx * gx + gy * gy + gz * gz);
      }
    }
    const bool still = has_packet && gyro_norm <= opts.max_gyro_rads;
    Eigen::Matrix3d R_current = Eigen::Matrix3d::Identity();
    if (has_packet) {
      R_current = compute_world_from_pitch(latest, R_pitch_from_imu);
    }
    double d_ang_deg = 180.0;
    bool novel = false;
    if (has_packet && matrix_finite(R_current)) {
      if (history.empty()) {
        novel = true;
        d_ang_deg = 180.0;
      } else {
        double min_ang = 180.0;
        for (const auto& R_hist : history) {
          const Eigen::AngleAxisd diff(R_hist.transpose() * R_current);
          const double ang_deg = std::fabs(diff.angle()) * kRadToDeg;
          if (ang_deg < min_ang) min_ang = ang_deg;
        }
        d_ang_deg = min_ang;
        novel = min_ang >= 5.0;
      }
    }
    std::string wait_reason;
    if (!board_found) {
      wait_reason = "NO_BOARD";
    } else if (!imu_ok) {
      wait_reason = "IMU_STALE";
    } else if (!still) {
      wait_reason = "MOVING";
    } else if (!novel) {
      wait_reason = "NOT_NOVEL";
    }
    const bool ready = board_found && imu_ok && still && novel;

    cv::Mat vis_bgr = raw_bgr.clone();
    draw_capture_hud(vis_bgr, board_size, board_found, corners, imu_ok, age_ms,
                     still, gyro_norm, novel, d_ang_deg, saved_count,
                     opts.target_count, ready, wait_reason, status_banner);
    cv::imshow(window_name, vis_bgr);
    const int raw_key = cv::waitKey(10);
    const int key = (raw_key >= 0) ? (raw_key & 0xFF) : -1;

    auto save_sample = [&](const char* tag) -> bool {
      const std::filesystem::path out_path = allocate_sample_path();
      if (!cv::imwrite(out_path.string(), raw_bgr)) {
        status_banner = "SAVE FAILED";
        std::cerr << "[ERROR] failed to write " << out_path.string() << "\n";
        return false;
      }
      std::string err;
      if (!append_csv_row(csv_path, out_path.filename().string(), latest, err)) {
        std::cerr << "[ERROR] " << err << "\n";
        status_banner = "CSV APPEND FAILED";
        return false;
      }
      ++next_index;
      history.push_back(R_current);
      ++saved_count;
      status_banner = std::string(tag) + ": " + out_path.filename().string();
      std::cout << "[" << tag << "] " << out_path.string()
                << " saved=" << saved_count << "\n";
      return true;
    };

    if (key == 's' || key == 'S') {
      if (ready) {
        (void)save_sample("SAVED");
      } else {
        status_banner = "REJECTED: " + wait_reason + " (press F to force)";
        std::cout << "[REJECTED] " << status_banner << "\n";
      }
    } else if (key == 'f' || key == 'F') {
      if (board_found && has_packet) {
        (void)save_sample("FORCE SAVED");
      } else {
        status_banner = "REJECTED: NO_BOARD_OR_NO_IMU";
        std::cout << "[REJECTED] " << status_banner << "\n";
      }
    } else if (key == 'c' || key == 'C') {
      if (saved_count >= 8) {
        run_calibration_after_loop = true;
        break;
      }
      status_banner = "NEED >=8 SAMPLES (saved " + std::to_string(saved_count) + ")";
      std::cout << "[INFO] " << status_banner << "\n";
    } else if (key == 'q' || key == 'Q' || key == 27) {
      break;
    }
  }

  serial.close();
  if (hik_camera) {
    hik_camera->close();
  } else {
    cap.release();
  }
  try {
    cv::destroyWindow(window_name);
  } catch (const cv::Exception&) {
  }

  if (run_calibration_after_loop) {
    std::cout << "Starting calibration on " << saved_count << " saved samples...\n";
    return run_calibrate(opts, cfg);
  }
  if (frame_failure) {
    std::cerr << "[ERROR] frame source failed during capture\n";
    return 1;
  }
  std::cout << "Capture finished. Saved samples: " << saved_count << " in "
            << opts.data_dir << "\n";
  std::cout << "Next: calib_handeye --mode calibrate --data-dir " << opts.data_dir
            << " --cols " << opts.cols << " --rows " << opts.rows
            << " --square-mm " << opts.square_mm << " --config " << opts.config_path
            << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options opts;
  if (!parse_args(argc, argv, opts)) {
    print_usage(argv[0]);
    return 2;
  }
  if (opts.help) {
    print_usage(argv[0]);
    return 0;
  }
  if (opts.mode != "capture" && opts.mode != "calibrate") {
    std::cerr << "Invalid --mode: " << opts.mode << " (expected capture|calibrate)\n";
    return 2;
  }
  if (opts.data_dir.empty() || opts.cols <= 0 || opts.rows <= 0 ||
      !(opts.square_mm > 0.0) || opts.config_path.empty() || opts.camera_id < 0 ||
      opts.target_count <= 0 || !(opts.max_gyro_rads > 0.0) ||
      !(opts.max_rot_rms_deg > 0.0)) {
    std::cerr << "Invalid arguments: --data-dir, --cols, --rows, --square-mm, --config "
                 "are required; --max-gyro-rads > 0, --max-rot-rms-deg > 0, "
                 "--camera-id >= 0, --target-count > 0\n";
    print_usage(argv[0]);
    return 2;
  }

  CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(opts.config_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config " << opts.config_path << ": " << e.what() << "\n";
    return 1;
  }
  if (opts.protocol == 0) {
    opts.protocol = (cfg.runtime.comms.protocol_version == 2) ? 2 : 1;
  }

  if (opts.mode == "capture") {
    return run_capture(opts, cfg);
  }
  return run_calibrate(opts, cfg);
}
