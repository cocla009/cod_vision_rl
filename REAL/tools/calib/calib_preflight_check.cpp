#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "common/calib_config.hpp"

namespace {

struct Options {
  std::string config_path = "configs/robot_calib.yaml";
  bool strict = false;
  bool help = false;
};

bool parse_args(int argc, char** argv, Options& opts) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--config") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --config\n";
        return false;
      }
      opts.config_path = argv[++i];
    } else if (arg == "--strict") {
      opts.strict = true;
    } else if (arg == "--help" || arg == "-h") {
      opts.help = true;
      return true;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return false;
    }
  }
  return true;
}

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [--config <path>] [--strict]\n";
}

double rad_to_deg(double rad) {
  return rad * 180.0 / 3.14159265358979323846;
}

double deg_to_rad(double deg) {
  return deg * 3.14159265358979323846 / 180.0;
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

  real_aim::CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(opts.config_path);
  } catch (const std::exception& e) {
    std::cout << "[ERROR] failed to load config '" << opts.config_path << "': " << e.what()
              << "\n";
    std::cout << "=== preflight summary: errors=1 warnings=0 todo=0 ===\n";
    return 1;
  }

  int errors = 0;
  int warnings = 0;
  int todo = 0;

  auto report_error = [&](const std::string& msg) {
    ++errors;
    std::cout << "[ERROR] " << msg << "\n";
  };
  auto report_warn = [&](const std::string& msg) {
    ++warnings;
    std::cout << "[WARN] " << msg << "\n";
  };
  auto report_ok = [&](const std::string& msg) {
    std::cout << "[OK] " << msg << "\n";
  };

  std::cout << "=== REAL preflight check ===\n";
  std::cout << "config: " << cfg.config_file << "\n";

  // 1. Active model.
  const real_aim::ModelEntryConfig* model = cfg.active_model();
  if (model == nullptr) {
    report_error("active_model is not defined or not found in meta.models: '" +
                 cfg.meta.active_model + "'");
  } else {
    report_ok("active_model: " + cfg.meta.active_model + " (" + model->name + ")");
  }

  // 2. Model files.
  auto check_regular_file = [&](const std::string& label, const std::string& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec)) {
      report_error("missing " + label + ": " + path);
      return false;
    }
    report_ok(label + ": " + path);
    return true;
  };

  if (model != nullptr) {
    const std::string onnx_path = cfg.resolve_path(model->onnx_path);
    (void)check_regular_file("active_model.onnx_path", onnx_path);
  }
  const std::string yolo_xml =
      cfg.resolve_path(cfg.vision.detector.yolo.model_path);
  if (check_regular_file("vision_detector.yolo.model_path", yolo_xml)) {
    const std::filesystem::path bin_path =
        std::filesystem::path(yolo_xml).replace_extension(".bin");
    (void)check_regular_file("vision_detector.yolo.model_bin", bin_path.string());
  }
  const std::string clf_path =
      cfg.resolve_path(cfg.vision.detector.traditional.classifier_model_path);
  (void)check_regular_file("vision_detector.traditional.classifier_model_path",
                           clf_path);

  // 3. Rotation matrix validity.
  auto check_rotation = [&](const std::string& name, const Eigen::Matrix3d& R) {
    const double ortho_err =
        (R.transpose() * R - Eigen::Matrix3d::Identity()).norm();
    const double det = R.determinant();
    if (!std::isfinite(ortho_err) || !std::isfinite(det) || ortho_err >= 1e-4 ||
        std::abs(det - 1.0) >= 1e-4) {
      report_error(name + " invalid rotation: ||R^T R - I||_F=" +
                   std::to_string(ortho_err) + " det=" + std::to_string(det));
    } else {
      report_ok(name + " valid rotation: ||R^T R - I||_F=" +
                std::to_string(ortho_err) + " det=" + std::to_string(det));
    }
  };
  check_rotation("extrinsics.camera_to_pitch_link.R_pitch_from_camera",
                 cfg.extrinsics.camera_to_pitch_link.R_pitch_from_camera);
  check_rotation("extrinsics.imu_to_pitch_link.R_pitch_from_imu",
                 cfg.extrinsics.imu_to_pitch_link.R_pitch_from_imu);

  // 4. Safety invariant checks.
  const auto& pitch_safety = cfg.safety.pitch;
  if (!(pitch_safety.soft_min_deg >= pitch_safety.hard_min_deg &&
        pitch_safety.soft_max_deg <= pitch_safety.hard_max_deg &&
        pitch_safety.soft_min_deg < pitch_safety.soft_max_deg)) {
    report_error("safety.pitch soft/hard bounds invalid: soft=[" +
                 std::to_string(pitch_safety.soft_min_deg) + "," +
                 std::to_string(pitch_safety.soft_max_deg) + "] hard=[" +
                 std::to_string(pitch_safety.hard_min_deg) + "," +
                 std::to_string(pitch_safety.hard_max_deg) + "]");
  } else {
    report_ok("safety.pitch Option-A bounds valid");
  }

  const auto& fire_safety = cfg.safety.fire;
  if (!(fire_safety.max_hz > 0.0)) {
    report_error("safety.fire.max_hz must be > 0");
  } else {
    const double required_interval = 1000.0 / fire_safety.max_hz;
    const bool interval_ok =
        fire_safety.min_interval_ms >= required_interval - 1e-6;
    const bool rate_ok = fire_safety.max_hz <= 20.0 + 1e-6;
    if (!interval_ok || !rate_ok) {
      report_error("safety.fire hard lock invalid: max_hz=" +
                   std::to_string(fire_safety.max_hz) + " min_interval_ms=" +
                   std::to_string(fire_safety.min_interval_ms));
    } else {
      report_ok("safety.fire 20Hz hard lock valid: max_hz=" +
                std::to_string(fire_safety.max_hz) + " min_interval_ms=" +
                std::to_string(fire_safety.min_interval_ms));
    }
  }

  const auto& fc = cfg.tunables.fire_control;
  const double thresh_lo = std::min(fc.threshold_bounds[0], fc.threshold_bounds[1]);
  const double thresh_hi = std::max(fc.threshold_bounds[0], fc.threshold_bounds[1]);
  if (fc.fire_logit_threshold < thresh_lo || fc.fire_logit_threshold > thresh_hi) {
    report_error("tunables.fire_control.fire_logit_threshold out of bounds: " +
                 std::to_string(fc.fire_logit_threshold));
  } else {
    report_ok("tunables.fire_control.fire_logit_threshold within bounds");
  }

  const auto& trim = cfg.tunables.aim_trim;
  const double max_bias_rad = deg_to_rad(std::max(0.0, trim.max_abs_bias_deg));
  const double yaw_bias = std::abs(trim.yaw_bias_rad);
  const double pitch_bias = std::abs(trim.pitch_bias_rad);
  if (yaw_bias > max_bias_rad + 1e-12 || pitch_bias > max_bias_rad + 1e-12) {
    report_warn("tunables.aim_trim bias exceeds max_abs_bias_deg=" +
                std::to_string(trim.max_abs_bias_deg) + " (yaw=" +
                std::to_string(rad_to_deg(trim.yaw_bias_rad)) + " deg, pitch=" +
                std::to_string(rad_to_deg(trim.pitch_bias_rad)) + " deg)");
  } else {
    report_ok("tunables.aim_trim within max_abs_bias_deg limit");
  }

  // 5. Measured physical quantities vs ONNX baked scalars drift checks.
  if (model != nullptr) {
    const auto& baked = model->baked_scalars;
    const double cam_off_delta =
        (cfg.extrinsics.camera_to_pitch_link.cam_off_true_m -
         baked.cam_off_pivot_m)
            .norm();
    if (cam_off_delta > 0.05) {
      report_warn("cam_off_true_m drifts from baked cam_off_pivot_m by " +
                  std::to_string(cam_off_delta) + " m (> 0.05 m)");
    } else {
      report_ok("cam_off_true_m vs baked delta=" + std::to_string(cam_off_delta) + " m");
    }

    const double muzzle_delta =
        std::abs(cfg.extrinsics.muzzle_to_pitch_link.muzzle_fwd_true_m -
                 baked.ballistics.muzzle_fwd_m);
    if (muzzle_delta > 0.03) {
      report_warn("muzzle_fwd_true_m differs from baked muzzle_fwd_m by " +
                  std::to_string(muzzle_delta) + " m (> 0.03 m); re-export model");
    } else {
      report_ok("muzzle_fwd_true_m vs baked delta=" + std::to_string(muzzle_delta) + " m");
    }

    const double baked_k = baked.ballistics.air_drag_k;
    const double measured_k = cfg.ballistics_measured.air_drag_k_1_per_m;
    const double rel_drag =
        std::abs(measured_k - baked_k) / std::max(std::abs(baked_k), 1e-9);
    if (rel_drag > 0.15) {
      report_warn("ballistics_measured.air_drag_k deviates from baked air_drag_k by " +
                  std::to_string(rel_drag * 100.0) + "% (> 15%)");
    } else {
      report_ok("ballistics_measured.air_drag_k within 15% of baked");
    }
  }

  const auto& action_fire = cfg.timing.action_and_fire;
  if (action_fire.host_to_mcu_ms < 3.0 || action_fire.host_to_mcu_ms > 9.0) {
    report_warn("timing.action_and_fire.host_to_mcu_ms=" +
                std::to_string(action_fire.host_to_mcu_ms) +
                " outside training DR [3, 9] ms");
  } else {
    report_ok("timing.action_and_fire.host_to_mcu_ms within DR [3, 9] ms");
  }
  if (action_fire.trigger_to_exit_delay_ms < 28.0 ||
      action_fire.trigger_to_exit_delay_ms > 42.0) {
    report_warn("timing.action_and_fire.trigger_to_exit_delay_ms=" +
                std::to_string(action_fire.trigger_to_exit_delay_ms) +
                " outside training DR [28, 42] ms");
  } else {
    report_ok("timing.action_and_fire.trigger_to_exit_delay_ms within DR");
  }

  // 5b. Protocol v2 UART bandwidth check.
  if (cfg.runtime.comms.protocol_version == 2 &&
      cfg.runtime.comms.transport == "serial" &&
      cfg.runtime.comms.baudrate <= 921600) {
    report_warn("protocol_version=2 over serial at baudrate=" +
                std::to_string(cfg.runtime.comms.baudrate) +
                " saturates ~97.7% UART bandwidth at 1 kHz; prefer USB CDC or higher baudrate");
  }

  // 6. 10-item calibration_status checklist.
  struct StatusItem {
    const char* name;
    bool calibrated;
  };
  const auto& cs = cfg.meta.calibration_status;
  const std::vector<StatusItem> items = {
      {"camera", cs.camera},
      {"extrinsics_camera", cs.extrinsics_camera},
      {"extrinsics_imu", cs.extrinsics_imu},
      {"extrinsics_muzzle", cs.extrinsics_muzzle},
      {"encoders", cs.encoders},
      {"timing_vision", cs.timing_vision},
      {"timing_action_fire", cs.timing_action_fire},
      {"ballistics", cs.ballistics},
      {"fire_threshold", cs.fire_threshold},
      {"aim_trim", cs.aim_trim},
  };
  std::cout << "--- calibration_status (10 items) ---\n";
  for (const auto& item : items) {
    if (item.calibrated) {
      std::cout << "[OK] calibration_status." << item.name << "\n";
    } else {
      ++todo;
      std::cout << "[TODO] calibration_status." << item.name << "\n";
    }
  }
  if (todo > 0) {
    report_warn(std::to_string(todo) + " of " + std::to_string(items.size()) +
                " calibration_status items are still uncalibrated");
  }

  std::cout << "=== preflight summary: errors=" << errors
            << " warnings=" << warnings << " todo=" << todo << " ===\n";
  if (errors > 0) return 1;
  if (opts.strict && todo > 0) return 1;
  return 0;
}
