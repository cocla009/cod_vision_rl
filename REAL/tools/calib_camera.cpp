#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common/calib_config.hpp"

namespace {

struct Options {
  std::string images_dir;
  int cols = 0;
  int rows = 0;
  double square_mm = 0.0;
  std::string config_path;
  double max_rms_px = 0.5;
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
      if (arg == "--images-dir") {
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
  std::cout << "Usage: " << prog
            << " --images-dir <dir> --cols <inner_cols> --rows <inner_rows>"
               " --square-mm <mm> [--config <path>] [--max-rms-px 0.5]\n";
}

std::string lower_ext(const std::filesystem::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return ext;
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
  if (opts.images_dir.empty() || opts.cols <= 0 || opts.rows <= 0 ||
      !(opts.square_mm > 0.0) || !(opts.max_rms_px > 0.0)) {
    std::cerr << "Invalid arguments: --images-dir, --cols, --rows, --square-mm are required "
                 "and --max-rms-px must be > 0\n";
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

  std::error_code ec;
  if (!std::filesystem::is_directory(opts.images_dir, ec)) {
    std::cerr << "Images directory not found: " << opts.images_dir << "\n";
    return 1;
  }
  std::vector<std::filesystem::path> image_paths;
  for (const auto& entry : std::filesystem::directory_iterator(opts.images_dir, ec)) {
    if (ec) break;
    if (!entry.is_regular_file()) continue;
    const std::string ext = lower_ext(entry.path());
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp") {
      image_paths.push_back(entry.path());
    }
  }
  std::sort(image_paths.begin(), image_paths.end(),
            [](const std::filesystem::path& a, const std::filesystem::path& b) {
              return a.filename().string() < b.filename().string();
            });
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

  std::vector<std::vector<cv::Point3f>> object_points;
  std::vector<std::vector<cv::Point2f>> image_points;
  cv::Size image_size;
  int valid_images = 0;
  int resolution_mismatches = 0;

  const int find_flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE |
                         cv::CALIB_CB_FAST_CHECK;
  const int fallback_flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE;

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

    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    std::vector<cv::Point2f> corners;
    bool found = cv::findChessboardCorners(gray, board_size, corners, find_flags);
    if (!found) {
      found = cv::findChessboardCorners(gray, board_size, corners, fallback_flags);
    }
    if (!found || static_cast<int>(corners.size()) != opts.cols * opts.rows) {
      std::cout << "[FAIL] " << path.filename().string() << ": chessboard not found\n";
      continue;
    }
    cv::cornerSubPix(
        gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
        cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 30, 0.001));
    object_points.push_back(object_template);
    image_points.push_back(corners);
    ++valid_images;
    std::cout << "[OK] " << path.filename().string() << ": corners=" << corners.size() << "\n";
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
