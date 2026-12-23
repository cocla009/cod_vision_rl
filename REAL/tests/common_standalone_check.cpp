#include <cmath>
#include <iostream>
#include <string>

#include "common/calib_config.hpp"
#include "common/types.hpp"

int main(int argc, char** argv) {
  using namespace real_aim;  // NOLINT

  // Value types compile and default-initialize without any OpenCV dependency.
  RobotState state;
  PolicyOutput output;
  GimbalCommand command;
  VisionPacket packet;
  PlateObs18 plate;
  BlackBoxFrame frame;
  frame.now_ns = 123456;
  frame.vision = packet;
  frame.robot_state = state;
  frame.policy_output = output;
  frame.gimbal_command = command;
  plate.clear();
  if (frame.now_ns != 123456 || packet.has_valid_target || state.valid || output.fire_ready ||
      output.cooldown_steps != 0 || command.control_active || command.fire || plate.is_valid()) {
    std::cerr << "[FAIL] unexpected default values in common types\n";
    return 1;
  }

  const std::string cfg_path =
      (argc > 1) ? std::string(argv[1]) : std::string("configs/robot_calib.yaml");
  try {
    const CalibConfig cfg = load_calib_config(cfg_path);
    const ModelEntryConfig* active = cfg.active_model();
    if (active == nullptr) {
      std::cerr << "[FAIL] active_model() returned null\n";
      return 1;
    }
    if (cfg.meta.active_model != "real2sim_v24_tau65_aux" ||
        active->onnx_path != "model/real2sim_v24/v3_real2sim_v24_ff50_22_cl26_40_lv30_tau065_aux.onnx") {
      std::cerr << "[FAIL] unexpected meta.active_model / onnx_path\n";
      return 1;
    }
    if (cfg.model_contract.obs_dim != 78 || cfg.model_contract.hidden_dim != 686 ||
        cfg.model_contract.action_dim != 3 || cfg.model_contract.est_pred_dim != 15) {
      std::cerr << "[FAIL] model_contract shape parse mismatch\n";
      return 1;
    }
    if (std::abs(cfg.model_contract.obs_scaling.pnp_pos_div_m - 8.0) > 1e-9 ||
        std::abs(cfg.model_contract.action_decode.yaw_scale_rad - 0.20) > 1e-9 ||
        std::abs(cfg.model_contract.action_decode.pitch_scale_rad - 0.15) > 1e-9) {
      std::cerr << "[FAIL] model_contract scaling / action_decode parse mismatch\n";
      return 1;
    }
    if (std::abs(cfg.safety.pitch.soft_min_deg + 24.0) > 1e-9 ||
        std::abs(cfg.safety.pitch.soft_max_deg - 28.0) > 1e-9 ||
        std::abs(cfg.safety.pitch.hard_min_deg + 24.0) > 1e-9 ||
        std::abs(cfg.safety.pitch.hard_max_deg - 28.0) > 1e-9 ||
        std::abs(cfg.safety.fire.min_interval_ms - 50.0) > 1e-9 ||
        std::abs(cfg.safety.fire.max_vision_age_ms - 50.0) > 1e-9 ||
        std::abs(cfg.safety.watchdog.vision_loss_release_ms - 400.0) > 1e-9) {
      std::cerr << "[FAIL] safety parse mismatch\n";
      return 1;
    }
    if (std::abs(cfg.vision.target_selection.lock_hold_ms - 300.0) > 1e-9 ||
        std::abs(cfg.vision.target_selection.switch_after_missing_ms - 150.0) > 1e-9 ||
        cfg.vision.target_selection.switch_confirm_frames != 2 ||
        std::abs(cfg.vision.timing_vision.stale_timeout_ms - 500.0) > 1e-9) {
      std::cerr << "[FAIL] target_selection/timing_vision parse mismatch\n";
      return 1;
    }
    if (cfg.tunables.fire_control.enabled != true ||
        std::abs(cfg.tunables.fire_control.fire_logit_threshold) > 1e-9 ||
        std::abs(cfg.tunables.aim_trim.yaw_bias_rad + 0.008) > 1e-9 ||
        std::abs(cfg.tunables.aim_trim.pitch_bias_rad - 0.005) > 1e-9 ||
        cfg.tunables.latency_trim.calibrated != true ||
        std::abs(cfg.tunables.latency_trim.vision_age_bias_ms - 7.206) > 1e-9) {
      std::cerr << "[FAIL] tunables parse mismatch\n";
      return 1;
    }
    if (cfg.runtime.inference.backend != "onnxruntime" ||
        cfg.runtime.inference.intra_op_threads != 1 ||
        cfg.runtime.comms.baudrate != 921600 ||
        std::abs(cfg.runtime.state_machine.occlusion_hold_ms - 50.0) > 1e-9 ||
        std::abs(cfg.runtime.state_machine.occlusion_coast_ms - 250.0) > 1e-9 ||
        std::abs(cfg.runtime.state_machine.h_reset_on_vision_loss_ms - 300.0) > 1e-9) {
      std::cerr << "[FAIL] runtime parse mismatch\n";
      return 1;
    }
    if (cfg.extrinsics.imu_to_pitch_link.r_imu_true_m.x() != -0.0455 ||
        cfg.extrinsics.encoders.yaw_sign_to_std_ccw != 1.0 ||
        cfg.extrinsics.encoders.pitch_sign_to_std_elev_up != -1.0 ||
        cfg.extrinsics.encoders.calibrated != true ||
        std::abs(cfg.extrinsics.encoders.yaw_zero_offset_rad - 0.120964) > 1e-9 ||
        std::abs(cfg.extrinsics.encoders.pitch_zero_offset_rad - 3.068583) > 1e-9 ||
        cfg.timing.referee.heat_protection_enabled != true ||
        cfg.vision.cam_off_pivot_m.x() != 0.1650) {
      std::cerr << "[FAIL] extrinsics/timing/vision bridge parse mismatch\n";
      return 1;
    }
    const VisionConfig vcfg = load_vision_config(cfg_path);
    if (std::abs(vcfg.camera.intrinsics.fx - 1796.540327) > 1e-9 ||
        std::abs(vcfg.camera.intrinsics.fy - 1796.969056) > 1e-9 ||
        std::abs(vcfg.camera.intrinsics.cx - 711.359168) > 1e-9 ||
        std::abs(vcfg.camera.intrinsics.cy - 551.517407) > 1e-9 ||
        vcfg.camera.calibrated != true ||
        std::abs(vcfg.camera.distortion.k1 + 0.081090) > 1e-9 ||
        std::abs(vcfg.camera.distortion.k3 + 0.182910) > 1e-9 ||
        std::abs(vcfg.camera.exposure_us - 2000.0) > 1e-9 ||
        std::abs(vcfg.camera.gain_db - 12.0) > 1e-9 ||
        vcfg.detector.yolo.use_traditional_refine != true ||
        vcfg.active_model_name != "real2sim_v24_tau65_aux" ||
        std::abs(vcfg.pnp_pos_div_m - 8.0) > 1e-9) {
      std::cerr << "[FAIL] load_vision_config convenience wrapper mismatch\n";
      return 1;
    }
    if (cfg.meta.robot_name != "果冻布丁总装配" ||
        cfg.extrinsics.camera_to_pitch_link.R_pitch_from_camera(0, 2) < 0.99 ||
        cfg.extrinsics.imu_to_pitch_link.R_pitch_from_imu(0, 1) != -1.0 ||
        std::abs(cfg.extrinsics.imu_to_pitch_link.gyro_bias_rads[0] + 0.000055) > 1e-12 ||
        std::abs(cfg.extrinsics.imu_to_pitch_link.accel_bias_ms2[0] - 0.213370) > 1e-9) {
      std::cerr << "[FAIL] calibrated extras parse mismatch\n";
      return 1;
    }
    std::cout << "[PASS] real_common standalone check | active_model=" << cfg.meta.active_model
              << " obs=" << cfg.model_contract.obs_dim << " h=" << cfg.model_contract.hidden_dim
              << " fx=" << cfg.vision.camera.intrinsics.fx << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FATAL] " << e.what() << "\n";
    return 1;
  }
}
