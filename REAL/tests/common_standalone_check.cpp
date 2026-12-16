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
    if (cfg.meta.active_model != "ff12_tuned" ||
        active->onnx_path != "model/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx") {
      std::cerr << "[FAIL] unexpected meta.active_model / onnx_path\n";
      return 1;
    }
    if (cfg.model_contract.obs_dim != 78 || cfg.model_contract.hidden_dim != 685 ||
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
    if (std::abs(cfg.safety.pitch.soft_min_deg + 9.5) > 1e-9 ||
        std::abs(cfg.safety.pitch.hard_max_deg - 45.0) > 1e-9 ||
        std::abs(cfg.safety.fire.min_interval_ms - 50.0) > 1e-9) {
      std::cerr << "[FAIL] safety parse mismatch\n";
      return 1;
    }
    if (cfg.tunables.fire_control.enabled != true ||
        std::abs(cfg.tunables.fire_control.fire_logit_threshold) > 1e-9 ||
        std::abs(cfg.tunables.aim_trim.yaw_bias_rad) > 1e-9 ||
        std::abs(cfg.tunables.latency_trim.vision_age_bias_ms) > 1e-9) {
      std::cerr << "[FAIL] tunables parse mismatch\n";
      return 1;
    }
    if (cfg.runtime.inference.backend != "onnxruntime" ||
        cfg.runtime.inference.intra_op_threads != 1 ||
        cfg.runtime.comms.baudrate != 921600 ||
        cfg.runtime.state_machine.h_reset_on_vision_loss_ms != 500.0) {
      std::cerr << "[FAIL] runtime parse mismatch\n";
      return 1;
    }
    if (cfg.extrinsics.imu_to_pitch_link.r_imu_true_m.x() != -0.0455 ||
        cfg.extrinsics.encoders.yaw_sign_to_std_ccw != -1.0 ||
        cfg.timing.referee.heat_protection_enabled != true ||
        cfg.vision.cam_off_pivot_m.x() != 0.1650) {
      std::cerr << "[FAIL] extrinsics/timing/vision bridge parse mismatch\n";
      return 1;
    }
    const VisionConfig vcfg = load_vision_config(cfg_path);
    if (std::abs(vcfg.camera.intrinsics.fx - 1739.13) > 1e-9 ||
        vcfg.active_model_name != "ff12_tuned" ||
        std::abs(vcfg.pnp_pos_div_m - 8.0) > 1e-9) {
      std::cerr << "[FAIL] load_vision_config convenience wrapper mismatch\n";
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
