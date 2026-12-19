#pragma once

#include <array>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "common/types.hpp"

namespace real_aim {

// -----------------------------------------------------------------------------
// Vision configuration (consumed by vision/)
// -----------------------------------------------------------------------------
struct CameraIntrinsics {
  double fx = 1739.13;
  double fy = 1739.13;
  double cx = 720.0;
  double cy = 540.0;
};

struct CameraDistortion {
  double k1 = 0.0;
  double k2 = 0.0;
  double p1 = 0.0;
  double p2 = 0.0;
  double k3 = 0.0;
};

struct CameraConfig {
  bool calibrated = false;
  int width_px = 1440;
  int height_px = 1080;
  CameraIntrinsics intrinsics;
  CameraDistortion distortion;
  bool undistort_before_obs = true;
  bool extrapolate_lightbar_to_full_armor = true;
  std::string corner_order = "TL,TR,BR,BL";
  double exposure_us = 2000.0;
  double gain_db = 12.0;
  bool auto_exposure = false;
  std::string trigger_mode = "continuous";
};

struct YoloClassMapping {
  int class_id = 0;
  Color color = Color::RED;
  ArmorName name = ArmorName::NOT_ARMOR;
  ArmorType type = ArmorType::SMALL;
};

struct YoloConfig {
  std::string yolo_name = "yolov5";
  std::string model_path = "model/vision/yolov5.xml";
  std::string device = "CPU";
  int input_width = 640;
  int input_height = 640;
  double score_threshold = 0.65;
  double nms_threshold = 0.45;
  bool use_traditional_refine = false;
  // Optional configurable class-index table. Empty by default: the detector
  // refuses to guess class indices until the table is verified against the
  // exact sp_vision_25 version used to export the weights.
  std::vector<YoloClassMapping> class_map;
};

struct TraditionalConfig {
  int binary_threshold = 150;
  double lightbar_min_ratio = 1.5;
  double lightbar_max_ratio = 15.0;
  double lightbar_max_tilt_deg = 35.0;
  std::string classifier_model_path = "model/vision/tiny_resnet.onnx";
  double classifier_confidence_min = 0.70;
  // Optional classifier output index -> ArmorName mapping. Empty default:
  // classification is skipped rather than guessing sp_vision_25 indices.
  std::vector<ArmorName> classifier_labels;
};

struct VisionDetectorConfig {
  std::string backend = "yolo";
  YoloConfig yolo;
  TraditionalConfig traditional;
};

struct TargetClassInfo {
  float armor_size = 0.0f;
  std::array<float, 3> cls_onehot{{1.0f, 0.0f, 0.0f}};
};

struct ArmorGeometryConfig {
  double small_width = 0.135;
  double small_height = 0.125;
  double small_lightbar_height = 0.055;
  double large_width = 0.230;
  double large_height = 0.127;
  double large_lightbar_height = 0.055;
  double visibility_cos_inc_min = 0.342;
  std::map<int, TargetClassInfo> id_to_target_class;
  TargetClassInfo default_class;
};

struct TargetSelectionConfig {
  std::string enemy_color = "auto_from_referee";
  std::string priority_mode = "nearest_center";
  double lock_hold_ms = 300.0;
  double switch_after_missing_ms = 150.0;
  int switch_confirm_frames = 2;
  int max_plates_per_target = 3;
};

struct CameraExtrinsicConfig {
  Eigen::Matrix3d R_pitch_from_camera = Eigen::Matrix3d::Identity();
  Eigen::Vector3d cam_off_true_m = Eigen::Vector3d::Zero();
  bool apply_model_cam_off_compensation = true;
};

struct TimingVisionConfig {
  bool calibrated = false;
  std::string timestamp_source = "exposure_center";
  double fallback_exposure_half_ms = 1.5;
  double fallback_total_delay_ms = 21.5;
  double new_frame_max_age_ms = 50.0;
  double stale_timeout_ms = 500.0;
};

struct VisionConfig {
  std::string config_file;
  std::string real_root;

  std::string active_model_name;
  std::string active_model_onnx_path;
  Eigen::Vector3d cam_off_pivot_m = Eigen::Vector3d::Zero();
  double pnp_pos_div_m = 8.0;

  CameraConfig camera;
  VisionDetectorConfig detector;
  ArmorGeometryConfig armor_geometry;
  TargetSelectionConfig target_selection;
  CameraExtrinsicConfig camera_extrinsic;
  TimingVisionConfig timing_vision;
  double vision_age_bias_ms = 0.0;

  std::string resolve_path(const std::string& path) const;
  double armor_width(ArmorType type) const;
  double armor_height(ArmorType type) const;
  double lightbar_height(ArmorType type) const;
  TargetClassInfo class_info_for(ArmorName name) const;
};

// -----------------------------------------------------------------------------
// Top-level configuration structures (one-to-one with robot_calib.yaml keys)
// -----------------------------------------------------------------------------
struct FireTauConfig {
  double tau_near = 0.73;
  double d0_m = 3.2;
  double slope = 0.06;
  double tau_min = 0.50;
  double spin_boost = 0.01;
};

struct BallisticsScalarsConfig {
  double muzzle_fwd_m = 0.236;
  double v_nom_ms = 24.5;
  double air_drag_k = 0.019;
  double g_ms2 = 9.81;
  std::array<double, 2> pitch_hard_deg{{-10.0, 45.0}};
};

struct ResidualLimitsConfig {
  double yaw = 0.05;
  double pitch = 0.035;
};

struct ModelBakedScalarsConfig {
  Eigen::Vector3d cam_off_pivot_m = Eigen::Vector3d(0.1650, -0.0524, -0.0097);
  Eigen::Vector3d r_imu_pitch_m = Eigen::Vector3d(-0.0455, 0.0, 0.0031);
  double dt_aim_ff_ms = 12.0;
  FireTauConfig fire_tau;
  BallisticsScalarsConfig ballistics;
  ResidualLimitsConfig residual_limits_rad;
};

struct ModelEntryConfig {
  std::string name;
  std::string onnx_path;
  std::string pt_path;
  ModelBakedScalarsConfig baked_scalars;
};

struct MetaConfig {
  int schema_version = 2;
  std::string updated;
  std::string robot_name;
  std::string active_model;
  std::map<std::string, ModelEntryConfig> models;
  struct CalibrationStatus {
    bool camera = false;
    bool extrinsics_camera = false;
    bool extrinsics_imu = false;
    bool extrinsics_muzzle = false;
    bool encoders = false;
    bool timing_vision = false;
    bool timing_action_fire = false;
    bool ballistics = false;
    bool fire_threshold = false;
    bool aim_trim = false;
  } calibration_status;
};

struct ModelContractConfig {
  int opset = 17;
  int obs_dim = 78;
  int est_pred_dim = 15;
  int action_dim = 3;
  int hidden_dim = 685;
  bool obs_normalizer_in_graph = true;

  struct ObsScaling {
    std::string corners_norm_def;
    double pnp_pos_div_m = 8.0;
    double vision_age_norm_s = 0.20;
    double gyro_obs_scale = 0.2;
    double accel_obs_scale = 0.1;
    double v_prev_center_ms = 24.5;
    double v_prev_span_ms = 1.0;
    int fire_cooldown_steps = 5;
  } obs_scaling;

  struct ActionDecode {
    std::string reference_frame = "inertial_gimbal_imu";
    double yaw_scale_rad = 0.20;
    double pitch_scale_rad = 0.15;
  } action_decode;
};

struct ImuExtrinsicConfig {
  bool calibrated = false;
  Eigen::Matrix3d R_pitch_from_imu = Eigen::Matrix3d::Identity();
  Eigen::Vector3d r_imu_true_m = Eigen::Vector3d(-0.0455, 0.0001, 0.0031);
  std::array<double, 3> gyro_bias_rads{{0.0, 0.0, 0.0}};
  std::array<double, 3> accel_bias_ms2{{0.0, 0.0, 0.0}};
  std::array<double, 3> gyro_scale{{1.0, 1.0, 1.0}};
  std::array<double, 3> accel_scale{{1.0, 1.0, 1.0}};
  bool apply_model_r_imu_compensation = true;
  std::string g_body_source = "imu_attitude";
};

struct MuzzleExtrinsicConfig {
  bool calibrated = false;
  double muzzle_fwd_true_m = 0.2360;
};

struct EncodersConfig {
  bool calibrated = false;
  double yaw_sign_to_std_ccw = -1.0;
  double pitch_sign_to_std_elev_up = -1.0;
  double yaw_zero_offset_rad = 0.0;
  double pitch_zero_offset_rad = 0.0;
  bool pitch_enc_relative_to_chassis = true;
  std::string chassis_pitch_tilt_source = "imu_estimate";
};

struct ExtrinsicsConfig {
  CameraExtrinsicConfig camera_to_pitch_link;
  ImuExtrinsicConfig imu_to_pitch_link;
  MuzzleExtrinsicConfig muzzle_to_pitch_link;
  EncodersConfig encoders;
};

struct TimingExtrasConfig {
  double policy_period_ms = 10.0;

  struct Imu {
    bool calibrated = false;
    double packet_rate_hz = 1000.0;
    double stale_timeout_ms = 50.0;
  } imu;

  struct ActionAndFire {
    bool calibrated = false;
    double host_to_mcu_ms = 6.0;
    double trigger_to_exit_delay_ms = 35.0;
  } action_and_fire;

  struct Referee {
    double v_prev_init_ms = 24.5;
    std::array<double, 2> v_prev_valid_range_ms{{15.0, 30.0}};
    bool heat_protection_enabled = true;
    int heat_margin = 20;
  } referee;
};

struct BallisticsMeasuredConfig {
  bool calibrated = false;
  std::array<double, 2> bullet_speed_range_ms{{24.0, 25.0}};
  double air_drag_k_1_per_m = 0.019;
};

struct TunablesConfig {
  struct FireControl {
    bool calibrated = false;
    bool enabled = true;
    double fire_logit_threshold = 0.0;
    std::array<double, 2> threshold_bounds{{-1.0, 1.0}};
  } fire_control;

  struct AimTrim {
    bool calibrated = false;
    double yaw_bias_rad = 0.0;
    double pitch_bias_rad = 0.0;
    double max_abs_bias_deg = 2.0;
  } aim_trim;

  struct LatencyTrim {
    bool calibrated = false;
    double vision_age_bias_ms = 0.0;
  } latency_trim;
};

struct SafetyConfig {
  struct Pitch {
    double soft_min_deg = -9.5;
    double soft_max_deg = 40.0;
    double hard_min_deg = -10.0;
    double hard_max_deg = 45.0;
    std::string relative_to = "chassis_pitch_tilt";
  } pitch;

  struct Fire {
    double max_hz = 20.0;
    double min_interval_ms = 50.0;
    double max_vision_age_ms = 50.0;
  } fire;

  struct Action {
    double clip_abs = 1.0;
    struct MaxCmdStepDeg {
      double yaw = 12.0;
      double pitch = 9.0;
    } max_cmd_step_deg;
    bool reject_on_nan = true;
  } action;

  struct Yaw {
    bool continuous = true;
    std::string wrap_unit = "rad";
  } yaw;

  struct Watchdog {
    double timeout_ms = 100.0;
    // Falls back to timing.vision.stale_timeout_ms when omitted in YAML.
    double vision_loss_release_ms = 400.0;
    std::string on_vision_loss = "hold_and_cease_fire";
    std::string on_imu_stale = "release_control";
    std::string on_nan_or_timeout = "release_control";
  } watchdog;
};

struct RuntimeConfig {
  struct Inference {
    std::string backend = "onnxruntime";
    std::string device = "cpu";
    int intra_op_threads = 1;
  } inference;

  struct Comms {
    std::string transport = "serial";
    std::string device = "/dev/ttyACM0";
    int baudrate = 921600;
    double rx_timeout_ms = 20.0;
    int protocol_version = 1;  // 1 = legacy v1 (default), 2 = CRC16 v2
    double tx_yaw_sign = 1.0;
    double tx_yaw_offset_rad = 0.0;
    double tx_pitch_sign = 1.0;
    double tx_pitch_offset_rad = 0.0;
  } comms;

  struct StateMachine {
    bool h_reset_on_target_switch = true;
    double occlusion_hold_ms = 50.0;
    double occlusion_coast_ms = 250.0;
    double h_reset_on_vision_loss_ms = 500.0;
    std::string cooldown_source = "host_steps";
  } state_machine;

  struct BlackboxLog {
    bool enabled = true;
    std::string output_dir = "logs/blackbox";
    int flush_interval_steps = 100;
  } blackbox_log;
};

struct CalibConfig {
  std::string config_file;
  std::string real_root;

  MetaConfig meta;
  ModelContractConfig model_contract;
  VisionConfig vision;
  ExtrinsicsConfig extrinsics;
  TimingExtrasConfig timing;
  BallisticsMeasuredConfig ballistics_measured;
  TunablesConfig tunables;
  SafetyConfig safety;
  RuntimeConfig runtime;

  std::string resolve_path(const std::string& path) const;
  const ModelEntryConfig* active_model() const;
};

CalibConfig load_calib_config(const std::string& yaml_path);
VisionConfig load_vision_config(const std::string& yaml_path);

}  // namespace real_aim
