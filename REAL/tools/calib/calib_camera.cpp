#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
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

#include "calib_camera_quality.hpp"
#include "common/calib_config.hpp"
#include "vision/camera_driver.hpp"

namespace {

struct Options {
  std::string mode = "calibrate";
  std::string images_dir;
  int cols = 0;
  int rows = 0;
  double square_mm = 0.0;
  std::string config_path;
  double max_rms_px = 0.5;
  std::string source = "hik";
  int camera_id = 0;
  std::string video_path;
  int target_count = 20;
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
      } else if (arg == "--images-dir") {
        if (!need_value(opts.images_dir)) return false;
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
      } else if (arg == "--max-rms-px") {
        if (!need_value(value)) return false;
        opts.max_rms_px = std::stod(value);
      } else if (arg == "--source") {
        if (!need_value(opts.source)) return false;
      } else if (arg == "--camera-id") {
        if (!need_value(value)) return false;
        opts.camera_id = std::stoi(value);
      } else if (arg == "--video") {
        if (!need_value(opts.video_path)) return false;
      } else if (arg == "--target-count") {
        if (!need_value(value)) return false;
        opts.target_count = std::stoi(value);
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
      << " [--mode <capture|calibrate>] --images-dir <dir> --cols <inner_cols>"
         " --rows <inner_rows> --square-mm <mm> [--config <path>] [--max-rms-px 0.5]\n"
         "       capture options: [--source <hik|v4l2|video>] [--camera-id 0]"
         " [--video <path>] [--target-count 20]\n";
}

std::string lower_ext(const std::filesystem::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return ext;
}

bool is_image_file(const std::filesystem::path& path) {
  const std::string ext = lower_ext(path);
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp";
}

std::vector<std::filesystem::path> collect_images(const std::filesystem::path& dir) {
  std::vector<std::filesystem::path> paths;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return paths;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    if (!entry.is_regular_file()) continue;
    if (is_image_file(entry.path())) paths.push_back(entry.path());
  }
  std::sort(paths.begin(), paths.end(),
            [](const std::filesystem::path& a, const std::filesystem::path& b) {
              return a.filename().string() < b.filename().string();
            });
  return paths;
}

std::string grade_name(FrameQualityGrade grade) {
  switch (grade) {
    case FrameQualityGrade::EXCELLENT:
      return "EXCELLENT";
    case FrameQualityGrade::MEDIUM:
      return "MEDIUM";
    case FrameQualityGrade::POOR:
    default:
      return "POOR";
  }
}

int max_calib_index(const std::vector<std::filesystem::path>& paths) {
  int max_num = 0;
  for (const auto& p : paths) {
    const std::string stem = p.stem().string();
    if (stem.rfind("calib_", 0) != 0) continue;
    const std::string digits = stem.substr(6);
    if (digits.empty()) continue;
    bool all_digits = true;
    for (unsigned char c : digits) {
      if (!std::isdigit(c)) {
        all_digits = false;
        break;
      }
    }
    if (!all_digits) continue;
    try {
      max_num = std::max(max_num, std::stoi(digits));
    } catch (const std::exception&) {
    }
  }
  return max_num;
}

std::string calib_filename(int index) {
  std::ostringstream oss;
  oss << "calib_" << std::setw(4) << std::setfill('0') << index << ".png";
  return oss.str();
}

int run_calibrate(const Options& opts, const real_aim::CalibConfig& cfg, bool has_config) {
  std::error_code ec;
  if (!std::filesystem::is_directory(opts.images_dir, ec)) {
    std::cerr << "Images directory not found: " << opts.images_dir << "\n";
    return 1;
  }
  const std::vector<std::filesystem::path> image_paths =
      collect_images(std::filesystem::path(opts.images_dir));
  if (image_paths.empty()) {
    std::cerr << "No .png/.jpg/.jpeg/.bmp images found in " << opts.images_dir << "\n";
    return 1;
  }

  const double square_m = opts.square_mm * 1e-3;
  const cv::Size board_size(opts.cols, opts.rows);
  std::vector<cv::Point3f> object_template;
  object_template.reserve(static_cast<std::size_t>(opts.cols * opts.rows));
  for (int r = 0; r < opts.rows; ++r) {
    for (int c = 0; c < opts.cols; ++c) {
      object_template.emplace_back(static_cast<float>(c * square_m),
                                   static_cast<float>(r * square_m), 0.0f);
    }
  }

  std::vector<std::string> used_names;
  std::vector<std::string> used_grades;
  std::vector<std::vector<cv::Point3f>> object_points;
  std::vector<std::vector<cv::Point2f>> image_points;
  cv::Size image_size;
  int valid_images = 0;
  int resolution_mismatches = 0;

  for (const auto& path : image_paths) {
    cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (img.empty()) {
      std::cout << "[FAIL] " << path.filename().string() << ": cannot read image\n";
      continue;
    }
    if (has_config &&
        (img.cols != cfg.vision.camera.width_px || img.rows != cfg.vision.camera.height_px)) {
      ++resolution_mismatches;
      std::cout << "[WARN] " << path.filename().string() << ": resolution " << img.cols << "x"
                << img.rows << " differs from config " << cfg.vision.camera.width_px << "x"
                << cfg.vision.camera.height_px << "\n";
    }
    if (image_size.width == 0) {
      image_size = img.size();
    } else if (img.size() != image_size) {
      std::cout << "[FAIL] " << path.filename().string() << ": inconsistent resolution "
                << img.cols << "x" << img.rows << "\n";
      continue;
    }

    const FrameQualityResult q = evaluate_chessboard_frame(img, board_size, {});
    const std::string gname = grade_name(q.grade);
    std::cout << "[GRADE] " << path.filename().string() << ": [" << gname << "] "
              << "sharp=" << q.sharpness << " area=" << q.area_ratio
              << " margin=" << q.min_margin_ratio << " skew=" << q.skew
              << " reason=" << q.reason << "\n";
    if (!q.found || q.corners.empty()) {
      std::cout << "[FAIL] " << path.filename().string() << ": chessboard not found\n";
      continue;
    }
    object_points.push_back(object_template);
    image_points.push_back(q.corners);
    used_names.push_back(path.filename().string());
    used_grades.push_back(gname);
    ++valid_images;
    std::cout << "[OK] " << path.filename().string() << ": corners=" << q.corners.size()
              << " grade=" << gname << "\n";
  }

  std::cout << "Images scanned=" << image_paths.size() << " valid=" << valid_images
            << " resolution_mismatches=" << resolution_mismatches << "\n";
  if (valid_images < 5) {
    std::cerr << "[ERROR] need at least 5 valid chessboard images, got " << valid_images << "\n";
    return 1;
  }

  cv::Mat camera_matrix;
  cv::Mat dist_coeffs;
  std::vector<cv::Mat> rvecs;
  std::vector<cv::Mat> tvecs;
  double rms = 0.0;
  try {
    rms = cv::calibrateCamera(object_points, image_points, image_size, camera_matrix,
                              dist_coeffs, rvecs, tvecs);
  } catch (const cv::Exception& e) {
    std::cerr << "[ERROR] calibrateCamera failed: " << e.what() << "\n";
    return 1;
  }
  if (!std::isfinite(rms) || camera_matrix.empty() || camera_matrix.rows != 3 ||
      camera_matrix.cols != 3) {
    std::cerr << "[ERROR] calibrateCamera returned invalid result\n";
    return 1;
  }

  std::cout << "--- per-image reprojection RMS ---\n";
  for (std::size_t i = 0; i < object_points.size(); ++i) {
    double img_rms = 0.0;
    try {
      std::vector<cv::Point2f> projected;
      cv::projectPoints(object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs,
                        projected);
      if (!projected.empty() && projected.size() == image_points[i].size()) {
        double sum_sq = 0.0;
        for (std::size_t k = 0; k < projected.size(); ++k) {
          const double dx = static_cast<double>(projected[k].x) -
                            static_cast<double>(image_points[i][k].x);
          const double dy = static_cast<double>(projected[k].y) -
                            static_cast<double>(image_points[i][k].y);
          sum_sq += dx * dx + dy * dy;
        }
        img_rms = std::sqrt(sum_sq / static_cast<double>(projected.size()));
      }
    } catch (const cv::Exception&) {
      img_rms = 0.0;
    }
    std::cout << "[RMS] " << used_names[i] << ": " << img_rms << " px (grade="
              << used_grades[i] << ")\n";
  }

  auto dist_val = [&](int idx) -> double {
    if (dist_coeffs.empty() ||
        static_cast<std::size_t>(idx) >= static_cast<std::size_t>(dist_coeffs.total())) {
      return 0.0;
    }
    const cv::Mat flat = dist_coeffs.reshape(1, 1);
    return flat.at<double>(0, idx);
  };
  const double fx = camera_matrix.at<double>(0, 0);
  const double fy = camera_matrix.at<double>(1, 1);
  const double cx = camera_matrix.at<double>(0, 2);
  const double cy = camera_matrix.at<double>(1, 2);
  const double k1 = dist_val(0);
  const double k2 = dist_val(1);
  const double p1 = dist_val(2);
  const double p2 = dist_val(3);
  const double k3 = dist_val(4);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "image_size: [" << image_size.width << ", " << image_size.height << "]\n";
  std::cout << "RMS reprojection error: " << rms << " px\n";
  std::cout << "--- robot_calib.yaml camera snippet ---\n";
  std::cout << "camera:\n";
  std::cout << "  resolution_px: [" << image_size.width << ", " << image_size.height
            << "]\n";
  std::cout << "  intrinsics:\n";
  std::cout << "    fx: " << fx << "\n";
  std::cout << "    fy: " << fy << "\n";
  std::cout << "    cx: " << cx << "\n";
  std::cout << "    cy: " << cy << "\n";
  std::cout << "  distortion:\n";
  std::cout << "    k1: " << k1 << "\n";
  std::cout << "    k2: " << k2 << "\n";
  std::cout << "    p1: " << p1 << "\n";
  std::cout << "    p2: " << p2 << "\n";
  std::cout << "    k3: " << k3 << "\n";

  if (rms > opts.max_rms_px) {
    std::cerr << "[ERROR] RMS reprojection error " << rms << " px exceeds max_rms_px "
              << opts.max_rms_px << " px\n";
    return 1;
  }
  return 0;
}

int run_capture(const Options& opts, const real_aim::CalibConfig& cfg, bool has_config) {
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
  const std::filesystem::path images_dir(opts.images_dir);
  std::filesystem::create_directories(images_dir, ec);
  if (ec) {
    std::cerr << "Failed to create images directory " << opts.images_dir << "\n";
    return 1;
  }

  const cv::Size board_size(opts.cols, opts.rows);
  std::vector<SavedBoardSample> history;
  std::array<int, 9> grid_counts{};
  grid_counts.fill(0);
  int saved_count = 0;
  int next_index = 1;

  const std::vector<std::filesystem::path> existing = collect_images(images_dir);
  next_index = max_calib_index(existing) + 1;
  for (const auto& path : existing) {
    cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (img.empty()) continue;
    const FrameQualityResult q = evaluate_chessboard_frame(img, board_size, {});
    if (!q.found) continue;
    history.push_back(q.sample);
    if (q.grid_cell >= 0 && q.grid_cell < 9) {
      ++grid_counts[static_cast<std::size_t>(q.grid_cell)];
    }
    ++saved_count;
  }
  if (saved_count > 0) {
    std::cout << "[PRELOAD] existing valid images=" << saved_count << " in "
              << opts.images_dir << "\n";
  }

  std::cout << "[INFO] Opening camera (source=" << opts.source << ")...\n"
            << std::flush;
  std::unique_ptr<real_vision::CameraDriver> hik_camera;
  cv::VideoCapture cap;
  if (opts.source == "hik") {
    if (!has_config) {
      std::cerr << "[ERROR] --source hik requires --config <robot_calib.yaml>\n";
      return 1;
    }
    hik_camera = std::make_unique<real_vision::CameraDriver>();
    if (!hik_camera->open(cfg.vision)) {
      std::cerr << "[ERROR] HIK camera open failed (ENABLE_HIK_CAMERA=OFF or device "
                   "unavailable). Use --source v4l2 or --source video.\n";
      return 1;
    }
  } else if (opts.source == "v4l2") {
    cap.open(opts.camera_id);
    if (!cap.isOpened()) {
      std::cerr << "[ERROR] failed to open V4L2 camera id=" << opts.camera_id << "\n";
      return 1;
    }
  } else if (opts.source == "video") {
    if (opts.video_path.empty()) {
      std::cerr << "[ERROR] --source video requires --video <path>\n";
      return 1;
    }
    cap.open(opts.video_path);
    if (!cap.isOpened()) {
      std::cerr << "[ERROR] failed to open video file: " << opts.video_path << "\n";
      return 1;
    }
  } else {
    std::cerr << "[ERROR] invalid --source: " << opts.source
              << " (expected hik|v4l2|video)\n";
    return 1;
  }
  std::cout << "[INFO] Camera opened successfully.\n" << std::flush;

  const std::string window_name = "REAL Camera Calibration";
  std::cout << "[INFO] Creating GUI window...\n" << std::flush;
  try {
    cv::namedWindow(window_name, cv::WINDOW_NORMAL);
  } catch (const cv::Exception& e) {
    std::cerr << "[ERROR] cannot create GUI window: " << e.what() << "\n";
    return 1;
  }
  std::cout << "[INFO] Grabbing frames (press S to save, C to calibrate, Q/ESC to quit)...\n"
            << std::flush;

  auto allocate_output_path = [&]() {
    for (;;) {
      const std::filesystem::path candidate = images_dir / calib_filename(next_index);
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

    const FrameQualityResult q =
        evaluate_chessboard_frame(raw_bgr, board_size, history, /*fast_live_mode=*/true);
    cv::Mat vis_bgr = raw_bgr.clone();
    draw_capture_hud(vis_bgr, q, saved_count, opts.target_count, grid_counts, status_banner);
    cv::imshow(window_name, vis_bgr);
    const int raw_key = cv::waitKey(10);
    const int key = (raw_key >= 0) ? (raw_key & 0xFF) : -1;

    if (key == 's' || key == 'S') {
      if (q.can_save) {
        const std::filesystem::path out_path = allocate_output_path();
        if (cv::imwrite(out_path.string(), raw_bgr)) {
          ++next_index;
          history.push_back(q.sample);
          if (q.grid_cell >= 0 && q.grid_cell < 9) {
            ++grid_counts[static_cast<std::size_t>(q.grid_cell)];
          }
          ++saved_count;
          status_banner = "SAVED: " + out_path.filename().string() + " [" +
                          grade_name(q.grade) + "]";
          std::cout << "[SAVED] " << out_path.string() << " grade=" << grade_name(q.grade)
                    << "\n";
        } else {
          status_banner = "SAVE FAILED";
          std::cerr << "[ERROR] failed to write " << out_path.string() << "\n";
        }
      } else {
        status_banner = "REJECTED: " +
                        (q.reason.empty() ? std::string("POOR") : q.reason) +
                        " (press F to force)";
        std::cout << "[REJECTED] " << status_banner << "\n";
      }
    } else if (key == 'f' || key == 'F') {
      if (q.found) {
        const std::filesystem::path out_path = allocate_output_path();
        if (cv::imwrite(out_path.string(), raw_bgr)) {
          ++next_index;
          history.push_back(q.sample);
          if (q.grid_cell >= 0 && q.grid_cell < 9) {
            ++grid_counts[static_cast<std::size_t>(q.grid_cell)];
          }
          ++saved_count;
          status_banner = "FORCE SAVED: " + out_path.filename().string();
          std::cout << "[FORCE SAVED] " << out_path.string() << " grade="
                    << grade_name(q.grade) << " reason=" << q.reason << "\n";
        } else {
          status_banner = "SAVE FAILED";
        }
      } else {
        status_banner = "REJECTED: NO_BOARD";
      }
    } else if (key == 'c' || key == 'C') {
      if (saved_count >= 5) {
        run_calibration_after_loop = true;
        break;
      }
      status_banner = "NEED >=5 IMAGES (saved " + std::to_string(saved_count) + ")";
      std::cout << "[INFO] " << status_banner << "\n";
    } else if (key == 'q' || key == 'Q' || key == 27) {
      break;
    }
  }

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
    std::cout << "Starting calibration on " << saved_count << " saved images...\n";
    return run_calibrate(opts, cfg, has_config);
  }
  if (frame_failure) {
    std::cerr << "[ERROR] frame source failed during capture\n";
    return 1;
  }
  std::cout << "Capture finished. Saved images: " << saved_count << " in " << opts.images_dir
            << "\n";
  std::cout << "Next: calib_camera --mode calibrate --images-dir " << opts.images_dir
            << " --cols " << opts.cols << " --rows " << opts.rows << " --square-mm "
            << opts.square_mm;
  if (!opts.config_path.empty()) std::cout << " --config " << opts.config_path;
  std::cout << "\n";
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
  if (opts.images_dir.empty() || opts.cols <= 0 || opts.rows <= 0 ||
      !(opts.square_mm > 0.0) || !(opts.max_rms_px > 0.0) ||
      opts.camera_id < 0 || opts.target_count <= 0) {
    std::cerr << "Invalid arguments: --images-dir, --cols, --rows, --square-mm are required; "
                 "--max-rms-px > 0, --camera-id >= 0, --target-count > 0\n";
    print_usage(argv[0]);
    return 2;
  }

  real_aim::CalibConfig cfg;
  bool has_config = false;
  if (!opts.config_path.empty()) {
    try {
      cfg = real_aim::load_calib_config(opts.config_path);
      has_config = true;
    } catch (const std::exception& e) {
      std::cerr << "Failed to load config " << opts.config_path << ": " << e.what() << "\n";
      return 1;
    }
  }

  if (opts.mode == "capture") {
    return run_capture(opts, cfg, has_config);
  }
  return run_calibrate(opts, cfg, has_config);
}
