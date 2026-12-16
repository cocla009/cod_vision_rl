#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "vision/vision_pipeline.hpp"

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Options {
  std::string config_path = "configs/robot_calib.yaml";
  std::string image_path;
  double true_dist_m = 0.0;
  bool has_true_dist = false;
  double true_y_m = 0.0;
  double true_z_m = 0.0;
  std::string enemy_color;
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
      if (arg == "--config") {
        if (!need_value(opts.config_path)) return false;
      } else if (arg == "--image") {
        if (!need_value(opts.image_path)) return false;
      } else if (arg == "--true-dist-m") {
        if (!need_value(value)) return false;
        opts.true_dist_m = std::stod(value);
        opts.has_true_dist = true;
      } else if (arg == "--true-y-m") {
        if (!need_value(value)) return false;
        opts.true_y_m = std::stod(value);
      } else if (arg == "--true-z-m") {
        if (!need_value(value)) return false;
        opts.true_z_m = std::stod(value);
      } else if (arg == "--enemy-color") {
        if (!need_value(opts.enemy_color)) return false;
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
            << " --config <path> --image <path> --true-dist-m <d>"
               " [--true-y-m 0.0] [--true-z-m 0.0] [--enemy-color <red|blue>]\n";
}

std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

int64_t monotonic_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

double wrap_pi(double angle) {
  const double two_pi = 2.0 * kPi;
  double wrapped = std::fmod(angle + kPi, two_pi);
  if (wrapped < 0.0) wrapped += two_pi;
  return wrapped - kPi;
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
  if (opts.image_path.empty() || !opts.has_true_dist || !(opts.true_dist_m > 0.0)) {
    std::cerr << "--image <path> and --true-dist-m <positive d> are required\n";
    print_usage(argv[0]);
    return 2;
  }

  real_aim::Color requested_color = real_aim::Color::RED;
  bool has_color_arg = false;
  if (!opts.enemy_color.empty()) {
    const std::string c = to_lower(opts.enemy_color);
    if (c == "red") {
      requested_color = real_aim::Color::RED;
      has_color_arg = true;
    } else if (c == "blue") {
      requested_color = real_aim::Color::BLUE;
      has_color_arg = true;
    } else {
      std::cerr << "--enemy-color must be 'red' or 'blue'\n";
      return 2;
    }
  }

  real_aim::CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(opts.config_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config " << opts.config_path << ": " << e.what() << "\n";
    return 1;
  }

  cv::Mat image = cv::imread(opts.image_path, cv::IMREAD_COLOR);
  if (image.empty()) {
    std::cerr << "Failed to read image: " << opts.image_path << "\n";
    return 1;
  }

  try {
    real_vision::VisionPipeline pipeline(cfg.vision);
    const Eigen::Vector3f g_body(0.0f, 0.0f, -1.0f);
    pipeline.update_g_body(g_body);

    auto run_once = [&](real_aim::Color color, real_vision::VisionFrameDebug& dbg) {
      pipeline.set_enemy_color(color);
      const int64_t ts_ns = monotonic_now_ns();
      dbg = pipeline.process_frame_debug(image, ts_ns, g_body);
      return dbg.packet.has_valid_target && dbg.packet.plates[0].is_valid();
    };

    real_vision::VisionFrameDebug dbg{};
    real_aim::Color used_color = requested_color;
    bool ok = false;
    if (has_color_arg) {
      ok = run_once(requested_color, dbg);
    } else {
      const std::string cfg_color = to_lower(cfg.vision.target_selection.enemy_color);
      if (cfg_color == "red") {
        used_color = real_aim::Color::RED;
        ok = run_once(used_color, dbg);
      } else if (cfg_color == "blue") {
        used_color = real_aim::Color::BLUE;
        ok = run_once(used_color, dbg);
      } else {
        // "auto_from_referee" without live referee stream: try red then blue.
        used_color = real_aim::Color::RED;
        ok = run_once(used_color, dbg);
        if (!ok) {
          used_color = real_aim::Color::BLUE;
          ok = run_once(used_color, dbg);
        }
      }
    }
    if (!ok) {
      std::cerr << "[ERROR] no valid target detected/decoded in image (enemy_color="
                << (used_color == real_aim::Color::BLUE ? "blue" : "red")
                << ", detections=" << dbg.armors.size() << ")\n";
      return 1;
    }

    const real_aim::PlateObs18& plate = dbg.packet.plates[0];
    const double div = cfg.vision.pnp_pos_div_m;
    const Eigen::Vector3d p_body(
        static_cast<double>(plate.pnp_pos_norm[0]) * div,
        static_cast<double>(plate.pnp_pos_norm[1]) * div,
        static_cast<double>(plate.pnp_pos_norm[2]) * div);
    const Eigen::Vector3d n_body(plate.pnp_rot6d[0], plate.pnp_rot6d[1], plate.pnp_rot6d[2]);
    const Eigen::Vector3d t_body(plate.pnp_rot6d[3], plate.pnp_rot6d[4], plate.pnp_rot6d[5]);
    const Eigen::Vector3d truth(opts.true_dist_m, opts.true_y_m, opts.true_z_m);
    const Eigen::Vector3d err_m = p_body - truth;
    const Eigen::Vector3d err_mm = err_m * 1000.0;

    auto vec_angles = [](const Eigen::Vector3d& v, double& yaw_rad, double& pitch_rad) {
      yaw_rad = std::atan2(v.y(), v.x());
      pitch_rad = std::atan2(v.z(), std::hypot(v.x(), v.y()));
    };
    double yaw_est = 0.0;
    double pitch_est = 0.0;
    double yaw_true = 0.0;
    double pitch_true = 0.0;
    vec_angles(p_body, yaw_est, pitch_est);
    vec_angles(truth, yaw_true, pitch_true);
    const double yaw_err = wrap_pi(yaw_est - yaw_true);
    const double pitch_err = pitch_est - pitch_true;
    const double cos_inc = (-p_body.normalized()).dot(n_body);
    const Eigen::Vector3d up_body = -Eigen::Vector3d(
        static_cast<double>(g_body.x()), static_cast<double>(g_body.y()),
        static_cast<double>(g_body.z()));
    const double abs_dot_n_up = std::abs(n_body.dot(up_body));

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=== calib_handeye_verify ===\n";
    std::cout << "config: " << cfg.config_file << "\n";
    std::cout << "image: " << opts.image_path << " (" << image.cols << "x" << image.rows << ")\n";
    std::cout << "enemy_color: " << (used_color == real_aim::Color::BLUE ? "blue" : "red")
              << " target_name=" << static_cast<int>(dbg.packet.locked_id) << "\n";
    std::cout << "p_body_m: [" << p_body.x() << ", " << p_body.y() << ", " << p_body.z()
              << "]\n";
    std::cout << "true_p_m (relative to camera optical center): [" << truth.x() << ", "
              << truth.y() << ", " << truth.z() << "]\n";
    std::cout << "error_mm: [" << err_mm.x() << ", " << err_mm.y() << ", " << err_mm.z()
              << "]\n";
    std::cout << "yaw_est_rad: " << yaw_est << " yaw_true_rad: " << yaw_true
              << " yaw_err_rad: " << yaw_err << " yaw_err_deg: " << (yaw_err * 180.0 / kPi)
              << "\n";
    std::cout << "pitch_est_rad: " << pitch_est << " pitch_true_rad: " << pitch_true
              << " pitch_err_rad: " << pitch_err
              << " pitch_err_deg: " << (pitch_err * 180.0 / kPi) << "\n";
    std::cout << "n_body: [" << n_body.x() << ", " << n_body.y() << ", " << n_body.z()
              << "]\n";
    std::cout << "t_body: [" << t_body.x() << ", " << t_body.y() << ", " << t_body.z()
              << "]\n";
    std::cout << "cos_inc: " << cos_inc << "\n";
    std::cout << "abs_dot_n_body_up_body: " << abs_dot_n_up << "\n";

    const double max_bias_rad =
        cfg.tunables.aim_trim.max_abs_bias_deg * kPi / 180.0;
    const double yaw_bias_suggest = wrap_pi(-yaw_err);
    const double pitch_bias_suggest = -pitch_err;
    if (std::abs(yaw_err) <= max_bias_rad && std::abs(pitch_err) <= max_bias_rad) {
      std::cout << "--- robot_calib.yaml aim_trim suggestion ---\n";
      std::cout << "tunables:\n";
      std::cout << "  aim_trim:\n";
      std::cout << "    yaw_bias_rad: " << yaw_bias_suggest << "\n";
      std::cout << "    pitch_bias_rad: " << pitch_bias_suggest << "\n";
    } else {
      std::cout << "[WARN] angular error exceeds max_abs_bias_deg="
                << cfg.tunables.aim_trim.max_abs_bias_deg
                << " deg; 禁止用 aim_trim 掩盖，须先排查外参 R_pitch_from_camera 或内参\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Vision processing failed: " << e.what() << "\n";
    return 1;
  }
}
