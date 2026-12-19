#include "common/calib_config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace real_aim {
namespace {

std::string lower_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

std::string yaml_scalar_to_string(const YAML::Node& node) {
  if (!node) {
    return "";
  }
  try {
    return node.as<std::string>();
  } catch (const YAML::Exception&) {
    return "";
  }
}

bool finite3(const std::array<float, 3>& v) {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

Eigen::Vector3d read_vec3(const YAML::Node& node, const std::string& name) {
  if (!node || !node.IsSequence() || node.size() != 3) {
    throw std::runtime_error("robot_calib.yaml: '" + name + "' must be a 3-element sequence");
  }
  Eigen::Vector3d out;
  for (int i = 0; i < 3; ++i) {
    out[i] = node[static_cast<std::size_t>(i)].as<double>();
    if (!std::isfinite(out[i])) {
      throw std::runtime_error("robot_calib.yaml: non-finite value in '" + name + "'");
    }
  }
  return out;
}

Eigen::Vector3d read_vec3_opt(const YAML::Node& parent, const char* key, const Eigen::Vector3d& def,
                              const std::string& name) {
  if (!parent || !parent.IsMap() || !parent[key]) {
    return def;
  }
  return read_vec3(parent[key], name);
}

std::array<double, 3> read_arr3d_opt(const YAML::Node& parent, const char* key,
                                     const std::array<double, 3>& def, const std::string& name) {
  if (!parent || !parent.IsMap() || !parent[key]) {
    return def;
  }
  const YAML::Node n = parent[key];
  if (!n.IsSequence() || n.size() != 3) {
    throw std::runtime_error("robot_calib.yaml: '" + name + "' must have 3 elements");
  }
  std::array<double, 3> out{};
  for (int i = 0; i < 3; ++i) {
    out[static_cast<std::size_t>(i)] = n[static_cast<std::size_t>(i)].as<double>();
  }
  return out;
}

std::array<double, 2> read_arr2d_opt(const YAML::Node& parent, const char* key,
                                     const std::array<double, 2>& def, const std::string& name) {
  if (!parent || !parent.IsMap() || !parent[key]) {
    return def;
  }
  const YAML::Node n = parent[key];
  if (!n.IsSequence() || n.size() != 2) {
    throw std::runtime_error("robot_calib.yaml: '" + name + "' must have 2 elements");
  }
  std::array<double, 2> out{};
  for (int i = 0; i < 2; ++i) {
    out[static_cast<std::size_t>(i)] = n[static_cast<std::size_t>(i)].as<double>();
  }
  return out;
}

Eigen::Matrix3d read_mat3(const YAML::Node& node, const std::string& name) {
  if (!node || !node.IsSequence() || node.size() != 3) {
    throw std::runtime_error("robot_calib.yaml: '" + name + "' must be a 3x3 sequence");
  }
  Eigen::Matrix3d out;
  for (int r = 0; r < 3; ++r) {
    const YAML::Node row = node[static_cast<std::size_t>(r)];
    if (!row || !row.IsSequence() || row.size() != 3) {
      throw std::runtime_error("robot_calib.yaml: '" + name + "' rows must have 3 elements");
    }
    for (int c = 0; c < 3; ++c) {
      out(r, c) = row[static_cast<std::size_t>(c)].as<double>();
      if (!std::isfinite(out(r, c))) {
        throw std::runtime_error("robot_calib.yaml: non-finite value in '" + name + "'");
      }
    }
  }
  return out;
}

Eigen::Matrix3d read_mat3_opt(const YAML::Node& parent, const char* key, const Eigen::Matrix3d& def,
                              const std::string& name) {
  if (!parent || !parent.IsMap() || !parent[key]) {
    return def;
  }
  return read_mat3(parent[key], name);
}

int read_int_or_string(const YAML::Node& node) {
  if (!node) {
    throw std::runtime_error("robot_calib.yaml: expected integer field");
  }
  try {
    return node.as<int>();
  } catch (const YAML::Exception&) {
    const std::string s = yaml_scalar_to_string(node);
    try {
      return std::stoi(s);
    } catch (const std::exception&) {
      throw std::runtime_error("robot_calib.yaml: cannot parse integer from '" + s + "'");
    }
  }
}

Color parse_color(const YAML::Node& node) {
  if (!node) {
    throw std::runtime_error("robot_calib.yaml: missing color value");
  }
  try {
    const int v = node.as<int>();
    if (v < 0 || v > 3) {
      throw std::runtime_error("robot_calib.yaml: color enum value out of range");
    }
    return static_cast<Color>(v);
  } catch (const YAML::Exception&) {
    const std::string s = lower_copy(yaml_scalar_to_string(node));
    if (s == "red") return Color::RED;
    if (s == "blue") return Color::BLUE;
    if (s == "extinguish") return Color::EXTINGUISH;
    if (s == "purple") return Color::PURPLE;
    throw std::runtime_error("robot_calib.yaml: unknown color '" + s + "'");
  }
}

ArmorName parse_armor_name(const YAML::Node& node) {
  if (!node) {
    throw std::runtime_error("robot_calib.yaml: missing armor name value");
  }
  try {
    const int v = node.as<int>();
    if (v < 0 || v > 9) {
      throw std::runtime_error("robot_calib.yaml: armor name enum value out of range");
    }
    return static_cast<ArmorName>(v);
  } catch (const YAML::Exception&) {
    const std::string s = lower_copy(yaml_scalar_to_string(node));
    if (s == "not_armor" || s == "none") return ArmorName::NOT_ARMOR;
    if (s == "one" || s == "hero") return ArmorName::ONE;
    if (s == "two") return ArmorName::TWO;
    if (s == "three" || s == "infantry") return ArmorName::THREE;
    if (s == "four") return ArmorName::FOUR;
    if (s == "five") return ArmorName::FIVE;
    if (s == "sentry") return ArmorName::SENTRY;
    if (s == "outpost") return ArmorName::OUTPOST;
    if (s == "base") return ArmorName::BASE;
    try {
      const int v = std::stoi(s);
      return static_cast<ArmorName>(v);
    } catch (const std::exception&) {
      throw std::runtime_error("robot_calib.yaml: unknown armor name '" + s + "'");
    }
  }
}

ArmorType parse_armor_type(const YAML::Node& node) {
  if (!node) {
    return ArmorType::SMALL;
  }
  try {
    const int v = node.as<int>();
    return (v == 1) ? ArmorType::BIG : ArmorType::SMALL;
  } catch (const YAML::Exception&) {
    const std::string s = lower_copy(yaml_scalar_to_string(node));
    if (s == "big" || s == "large" || s == "1") return ArmorType::BIG;
    return ArmorType::SMALL;
  }
}

TargetClassInfo parse_target_class_info(const YAML::Node& node, const std::string& name) {
  if (!node || !node.IsMap()) {
    throw std::runtime_error("robot_calib.yaml: target class entry '" + name + "' must be a map");
  }
  TargetClassInfo info;
  if (node["armor_size"]) {
    info.armor_size = node["armor_size"].as<float>();
  }
  if (node["cls_onehot"]) {
    const YAML::Node cls = node["cls_onehot"];
    if (!cls.IsSequence() || cls.size() != 3) {
      throw std::runtime_error("robot_calib.yaml: cls_onehot for '" + name + "' must have 3 elements");
    }
    for (int i = 0; i < 3; ++i) {
      info.cls_onehot[static_cast<std::size_t>(i)] = cls[static_cast<std::size_t>(i)].as<float>();
    }
  }
  return info;
}

template <typename T>
T get_opt(const YAML::Node& node, const char* key, const T& def) {
  if (!node || !node.IsMap() || !node[key]) {
    return def;
  }
  try {
    return node[key].as<T>();
  } catch (const YAML::Exception&) {
    return def;
  }
}

int tensor_shape_last_dim(const YAML::Node& shape_node, int def) {
  if (!shape_node || !shape_node.IsSequence() || shape_node.size() == 0) {
    return def;
  }
  try {
    return shape_node[shape_node.size() - 1].as<int>();
  } catch (const YAML::Exception&) {
    return def;
  }
}

std::string root_path_from_yaml(const std::string& yaml_path) {
  std::error_code ec;
  std::filesystem::path abs_path = std::filesystem::absolute(yaml_path, ec);
  if (ec) {
    abs_path = std::filesystem::path(yaml_path);
  }
  abs_path = abs_path.lexically_normal();
  std::filesystem::path dir = abs_path.parent_path();
  if (dir.filename() == "configs") {
    dir = dir.parent_path();
  }
  return dir.string();
}

void parse_baked_scalars(const YAML::Node& baked, ModelBakedScalarsConfig& out) {
  if (!baked || !baked.IsMap()) {
    return;
  }
  out.cam_off_pivot_m =
      read_vec3_opt(baked, "cam_off_pivot_m", out.cam_off_pivot_m, "baked_scalars.cam_off_pivot_m");
  out.r_imu_pitch_m =
      read_vec3_opt(baked, "r_imu_pitch_m", out.r_imu_pitch_m, "baked_scalars.r_imu_pitch_m");
  out.dt_aim_ff_ms = get_opt<double>(baked, "dt_aim_ff_ms", out.dt_aim_ff_ms);
  const YAML::Node tau = baked["fire_tau"];
  if (tau && tau.IsMap()) {
    out.fire_tau.tau_near = get_opt<double>(tau, "tau_near", out.fire_tau.tau_near);
    out.fire_tau.d0_m = get_opt<double>(tau, "d0_m", out.fire_tau.d0_m);
    out.fire_tau.slope = get_opt<double>(tau, "slope", out.fire_tau.slope);
    out.fire_tau.tau_min = get_opt<double>(tau, "tau_min", out.fire_tau.tau_min);
    out.fire_tau.spin_boost = get_opt<double>(tau, "spin_boost", out.fire_tau.spin_boost);
  }
  const YAML::Node bal = baked["ballistics"];
  if (bal && bal.IsMap()) {
    out.ballistics.muzzle_fwd_m = get_opt<double>(bal, "muzzle_fwd_m", out.ballistics.muzzle_fwd_m);
    out.ballistics.v_nom_ms = get_opt<double>(bal, "v_nom_ms", out.ballistics.v_nom_ms);
    out.ballistics.air_drag_k = get_opt<double>(bal, "air_drag_k", out.ballistics.air_drag_k);
    out.ballistics.g_ms2 = get_opt<double>(bal, "g_ms2", out.ballistics.g_ms2);
    out.ballistics.pitch_hard_deg =
        read_arr2d_opt(bal, "pitch_hard_deg", out.ballistics.pitch_hard_deg, "baked_scalars.ballistics.pitch_hard_deg");
  }
  const YAML::Node res = baked["residual_limits_rad"];
  if (res && res.IsMap()) {
    out.residual_limits_rad.yaw = get_opt<double>(res, "yaw", out.residual_limits_rad.yaw);
    out.residual_limits_rad.pitch = get_opt<double>(res, "pitch", out.residual_limits_rad.pitch);
  }
}

void parse_vision_config(const YAML::Node& root, VisionConfig& cfg) {
  // Camera
  const YAML::Node cam_node = root["camera"];
  if (!cam_node) {
    throw std::runtime_error("robot_calib.yaml: missing 'camera'");
  }
  cfg.camera.calibrated = get_opt<bool>(cam_node, "calibrated", false);
  if (cam_node["resolution_px"]) {
    const YAML::Node res = cam_node["resolution_px"];
    if (!res.IsSequence() || res.size() != 2) {
      throw std::runtime_error("robot_calib.yaml: camera.resolution_px must have 2 elements");
    }
    cfg.camera.width_px = res[0].as<int>();
    cfg.camera.height_px = res[1].as<int>();
  }
  const YAML::Node intr = cam_node["intrinsics"];
  if (!intr) {
    throw std::runtime_error("robot_calib.yaml: missing camera.intrinsics");
  }
  cfg.camera.intrinsics.fx = intr["fx"] ? intr["fx"].as<double>() : cfg.camera.intrinsics.fx;
  cfg.camera.intrinsics.fy = intr["fy"] ? intr["fy"].as<double>() : cfg.camera.intrinsics.fy;
  cfg.camera.intrinsics.cx = intr["cx"] ? intr["cx"].as<double>() : cfg.camera.intrinsics.cx;
  cfg.camera.intrinsics.cy = intr["cy"] ? intr["cy"].as<double>() : cfg.camera.intrinsics.cy;
  if (!(cfg.camera.intrinsics.fx > 0.0) || !(cfg.camera.intrinsics.fy > 0.0)) {
    throw std::runtime_error("robot_calib.yaml: camera intrinsics fx/fy must be positive");
  }
  const YAML::Node dist = cam_node["distortion"];
  if (dist) {
    cfg.camera.distortion.k1 = get_opt<double>(dist, "k1", 0.0);
    cfg.camera.distortion.k2 = get_opt<double>(dist, "k2", 0.0);
    cfg.camera.distortion.p1 = get_opt<double>(dist, "p1", 0.0);
    cfg.camera.distortion.p2 = get_opt<double>(dist, "p2", 0.0);
    cfg.camera.distortion.k3 = get_opt<double>(dist, "k3", 0.0);
  }
  cfg.camera.undistort_before_obs = get_opt<bool>(cam_node, "undistort_before_obs", true);
  cfg.camera.extrapolate_lightbar_to_full_armor =
      get_opt<bool>(cam_node, "extrapolate_lightbar_to_full_armor", true);
  cfg.camera.corner_order = get_opt<std::string>(cam_node, "corner_order", "TL,TR,BR,BL");
  if (cam_node["capture"]) {
    const YAML::Node cap = cam_node["capture"];
    cfg.camera.exposure_us = get_opt<double>(cap, "exposure_us", 2000.0);
    cfg.camera.gain_db = get_opt<double>(cap, "gain_db", 12.0);
    cfg.camera.auto_exposure = get_opt<bool>(cap, "auto_exposure", false);
    cfg.camera.trigger_mode = get_opt<std::string>(cap, "trigger_mode", "continuous");
  }

  // Detector backend
  const YAML::Node det_node = root["vision_detector"];
  if (det_node) {
    cfg.detector.backend = get_opt<std::string>(det_node, "backend", "yolo");
    const YAML::Node ynode = det_node["yolo"];
    if (ynode) {
      cfg.detector.yolo.yolo_name = get_opt<std::string>(ynode, "yolo_name", "yolov5");
      cfg.detector.yolo.model_path = get_opt<std::string>(ynode, "model_path", "model/vision/yolov5.xml");
      cfg.detector.yolo.device = get_opt<std::string>(ynode, "device", "CPU");
      if (ynode["input_size_px"]) {
        const YAML::Node sz = ynode["input_size_px"];
        if (!sz.IsSequence() || sz.size() != 2) {
          throw std::runtime_error("robot_calib.yaml: yolo.input_size_px must have 2 elements");
        }
        cfg.detector.yolo.input_width = sz[0].as<int>();
        cfg.detector.yolo.input_height = sz[1].as<int>();
      }
      cfg.detector.yolo.score_threshold = get_opt<double>(ynode, "score_threshold", 0.65);
      cfg.detector.yolo.nms_threshold = get_opt<double>(ynode, "nms_threshold", 0.45);
      cfg.detector.yolo.use_traditional_refine = get_opt<bool>(ynode, "use_traditional_refine", false);
      if (ynode["class_map"] && ynode["class_map"].IsSequence()) {
        for (const auto& item : ynode["class_map"]) {
          if (!item.IsMap() || !item["id"]) {
            continue;
          }
          YoloClassMapping m;
          m.class_id = read_int_or_string(item["id"]);
          m.color = parse_color(item["color"]);
          m.name = parse_armor_name(item["name"]);
          m.type = parse_armor_type(item["armor_type"]);
          cfg.detector.yolo.class_map.push_back(m);
        }
      }
    }
    const YAML::Node tnode = det_node["traditional"];
    if (tnode) {
      cfg.detector.traditional.binary_threshold = get_opt<int>(tnode, "binary_threshold", 150);
      cfg.detector.traditional.lightbar_min_ratio = get_opt<double>(tnode, "lightbar_min_ratio", 1.5);
      cfg.detector.traditional.lightbar_max_ratio = get_opt<double>(tnode, "lightbar_max_ratio", 15.0);
      cfg.detector.traditional.lightbar_max_tilt_deg = get_opt<double>(tnode, "lightbar_max_tilt_deg", 35.0);
      cfg.detector.traditional.classifier_model_path =
          get_opt<std::string>(tnode, "classifier_model_path", "model/vision/tiny_resnet.onnx");
      cfg.detector.traditional.classifier_confidence_min =
          get_opt<double>(tnode, "classifier_confidence_min", 0.70);
      if (tnode["classifier_labels"] && tnode["classifier_labels"].IsSequence()) {
        for (const auto& item : tnode["classifier_labels"]) {
          cfg.detector.traditional.classifier_labels.push_back(parse_armor_name(item));
        }
      }
    }
  }

  // Armor geometry and RL class mapping
  const YAML::Node geom = root["armor_geometry"];
  if (geom) {
    const YAML::Node small = geom["small_armor_m"];
    if (small) {
      cfg.armor_geometry.small_width = get_opt<double>(small, "width", cfg.armor_geometry.small_width);
      cfg.armor_geometry.small_height = get_opt<double>(small, "height", cfg.armor_geometry.small_height);
      cfg.armor_geometry.small_lightbar_height =
          get_opt<double>(small, "lightbar_height", cfg.armor_geometry.small_lightbar_height);
    }
    const YAML::Node large = geom["large_armor_m"];
    if (large) {
      cfg.armor_geometry.large_width = get_opt<double>(large, "width", cfg.armor_geometry.large_width);
      cfg.armor_geometry.large_height = get_opt<double>(large, "height", cfg.armor_geometry.large_height);
      cfg.armor_geometry.large_lightbar_height =
          get_opt<double>(large, "lightbar_height", cfg.armor_geometry.large_lightbar_height);
    }
    cfg.armor_geometry.visibility_cos_inc_min =
        get_opt<double>(geom, "visibility_cos_inc_min", cfg.armor_geometry.visibility_cos_inc_min);
    const YAML::Node map_node = geom["id_to_target_class"];
    if (map_node && map_node.IsMap()) {
      for (const auto& kv : map_node) {
        const std::string key = kv.first.as<std::string>();
        if (key == "default") {
          cfg.armor_geometry.default_class = parse_target_class_info(kv.second, key);
        } else {
          try {
            const int id = std::stoi(key);
            cfg.armor_geometry.id_to_target_class[id] = parse_target_class_info(kv.second, key);
          } catch (const std::exception&) {
            throw std::runtime_error("robot_calib.yaml: invalid id_to_target_class key '" + key + "'");
          }
        }
      }
    }
  }
  if (!(cfg.armor_geometry.small_width > 0.0) || !(cfg.armor_geometry.small_height > 0.0) ||
      !(cfg.armor_geometry.small_lightbar_height > 0.0) || !(cfg.armor_geometry.large_width > 0.0) ||
      !(cfg.armor_geometry.large_height > 0.0) || !(cfg.armor_geometry.large_lightbar_height > 0.0)) {
    throw std::runtime_error("robot_calib.yaml: armor geometry dimensions must be positive");
  }

  // Target selection
  const YAML::Node sel = root["target_selection"];
  if (sel) {
    cfg.target_selection.enemy_color = get_opt<std::string>(sel, "enemy_color", "auto_from_referee");
    cfg.target_selection.priority_mode = get_opt<std::string>(sel, "priority_mode", "nearest_center");
    cfg.target_selection.lock_hold_ms = get_opt<double>(sel, "lock_hold_ms", 300.0);
    cfg.target_selection.switch_after_missing_ms =
        get_opt<double>(sel, "switch_after_missing_ms", 150.0);
    cfg.target_selection.switch_confirm_frames =
        get_opt<int>(sel, "switch_confirm_frames", 2);
    cfg.target_selection.max_plates_per_target = get_opt<int>(sel, "max_plates_per_target", 3);
  }
  cfg.target_selection.max_plates_per_target =
      std::max(1, std::min(3, cfg.target_selection.max_plates_per_target));
  if (cfg.target_selection.lock_hold_ms < 0.0) {
    cfg.target_selection.lock_hold_ms = 0.0;
  }
  if (cfg.target_selection.switch_after_missing_ms < 0.0) {
    cfg.target_selection.switch_after_missing_ms = 0.0;
  }
  cfg.target_selection.switch_confirm_frames =
      std::max(1, cfg.target_selection.switch_confirm_frames);

  // Camera extrinsics
  const YAML::Node ext = root["extrinsics"];
  if (!ext || !ext["camera_to_pitch_link"]) {
    throw std::runtime_error("robot_calib.yaml: missing extrinsics.camera_to_pitch_link");
  }
  const YAML::Node cext = ext["camera_to_pitch_link"];
  cfg.camera_extrinsic.R_pitch_from_camera =
      read_mat3(cext["R_pitch_from_camera"], "extrinsics.camera_to_pitch_link.R_pitch_from_camera");
  cfg.camera_extrinsic.cam_off_true_m =
      read_vec3(cext["cam_off_true_m"], "extrinsics.camera_to_pitch_link.cam_off_true_m");
  cfg.camera_extrinsic.apply_model_cam_off_compensation =
      get_opt<bool>(cext, "apply_model_cam_off_compensation", true);

  // Timing (vision)
  const YAML::Node timing = root["timing"];
  if (timing && timing["vision"]) {
    const YAML::Node tv = timing["vision"];
    cfg.timing_vision.calibrated = get_opt<bool>(tv, "calibrated", false);
    cfg.timing_vision.timestamp_source = get_opt<std::string>(tv, "timestamp_source", "exposure_center");
    cfg.timing_vision.fallback_exposure_half_ms = get_opt<double>(tv, "fallback_exposure_half_ms", 1.5);
    cfg.timing_vision.fallback_total_delay_ms = get_opt<double>(tv, "fallback_total_delay_ms", 21.5);
    cfg.timing_vision.new_frame_max_age_ms = get_opt<double>(tv, "new_frame_max_age_ms", 50.0);
    cfg.timing_vision.stale_timeout_ms = get_opt<double>(tv, "stale_timeout_ms", 500.0);
  }

  // Latency trim (vision-age bias mirrored into VisionConfig)
  const YAML::Node tun = root["tunables"];
  if (tun && tun["latency_trim"]) {
    cfg.vision_age_bias_ms = get_opt<double>(tun["latency_trim"], "vision_age_bias_ms", 0.0);
  }
}

}  // namespace

std::string VisionConfig::resolve_path(const std::string& path) const {
  if (path.empty()) {
    return path;
  }
  const std::filesystem::path p(path);
  if (p.is_absolute()) {
    return p.lexically_normal().string();
  }
  return (std::filesystem::path(real_root) / p).lexically_normal().string();
}

double VisionConfig::armor_width(ArmorType type) const {
  return (type == ArmorType::BIG) ? armor_geometry.large_width : armor_geometry.small_width;
}

double VisionConfig::armor_height(ArmorType type) const {
  return (type == ArmorType::BIG) ? armor_geometry.large_height : armor_geometry.small_height;
}

double VisionConfig::lightbar_height(ArmorType type) const {
  return (type == ArmorType::BIG) ? armor_geometry.large_lightbar_height : armor_geometry.small_lightbar_height;
}

TargetClassInfo VisionConfig::class_info_for(ArmorName name) const {
  const auto it = armor_geometry.id_to_target_class.find(static_cast<int>(name));
  if (it != armor_geometry.id_to_target_class.end()) {
    return it->second;
  }
  return armor_geometry.default_class;
}

std::string CalibConfig::resolve_path(const std::string& path) const {
  if (path.empty()) {
    return path;
  }
  const std::filesystem::path p(path);
  if (p.is_absolute()) {
    return p.lexically_normal().string();
  }
  return (std::filesystem::path(real_root) / p).lexically_normal().string();
}

const ModelEntryConfig* CalibConfig::active_model() const {
  const auto it = meta.models.find(meta.active_model);
  return (it == meta.models.end()) ? nullptr : &it->second;
}

CalibConfig load_calib_config(const std::string& yaml_path) {
  YAML::Node root;
  try {
    root = YAML::LoadFile(yaml_path);
  } catch (const YAML::Exception& e) {
    throw std::runtime_error("failed to load robot calib yaml '" + yaml_path + "': " + e.what());
  }
  if (!root || !root.IsMap()) {
    throw std::runtime_error("robot_calib.yaml root must be a map");
  }

  CalibConfig cfg;
  cfg.config_file = yaml_path;
  cfg.real_root = root_path_from_yaml(yaml_path);
  cfg.vision.config_file = yaml_path;
  cfg.vision.real_root = cfg.real_root;

  // ---- meta ----
  const YAML::Node meta_node = root["meta"];
  if (!meta_node) {
    throw std::runtime_error("robot_calib.yaml: missing 'meta'");
  }
  cfg.meta.schema_version = get_opt<int>(meta_node, "schema_version", 2);
  cfg.meta.updated = get_opt<std::string>(meta_node, "updated", "");
  cfg.meta.robot_name = get_opt<std::string>(meta_node, "robot_name", "");
  cfg.meta.active_model = get_opt<std::string>(meta_node, "active_model", "ff12_tuned");

  const YAML::Node models_node = meta_node["models"];
  if (!models_node || !models_node.IsMap()) {
    throw std::runtime_error("robot_calib.yaml: missing meta.models");
  }
  for (const auto& kv : models_node) {
    const std::string model_name = kv.first.as<std::string>();
    const YAML::Node mnode = kv.second;
    if (!mnode || !mnode.IsMap()) {
      continue;
    }
    ModelEntryConfig entry;
    entry.name = model_name;
    entry.onnx_path = get_opt<std::string>(mnode, "onnx_path", "");
    entry.pt_path = get_opt<std::string>(mnode, "pt_path", "");
    parse_baked_scalars(mnode["baked_scalars"], entry.baked_scalars);
    cfg.meta.models[model_name] = entry;
  }
  const auto active_it = cfg.meta.models.find(cfg.meta.active_model);
  if (active_it == cfg.meta.models.end()) {
    throw std::runtime_error("robot_calib.yaml: meta.models['" + cfg.meta.active_model + "'] not found");
  }
  if (active_it->second.onnx_path.empty()) {
    throw std::runtime_error("robot_calib.yaml: active model onnx_path is empty");
  }
  cfg.vision.active_model_name = cfg.meta.active_model;
  cfg.vision.active_model_onnx_path = active_it->second.onnx_path;
  cfg.vision.cam_off_pivot_m = active_it->second.baked_scalars.cam_off_pivot_m;

  if (meta_node["calibration_status"] && meta_node["calibration_status"].IsMap()) {
    const YAML::Node cs = meta_node["calibration_status"];
    cfg.meta.calibration_status.camera = get_opt<bool>(cs, "camera", false);
    cfg.meta.calibration_status.extrinsics_camera = get_opt<bool>(cs, "extrinsics_camera", false);
    cfg.meta.calibration_status.extrinsics_imu = get_opt<bool>(cs, "extrinsics_imu", false);
    cfg.meta.calibration_status.extrinsics_muzzle = get_opt<bool>(cs, "extrinsics_muzzle", false);
    cfg.meta.calibration_status.encoders = get_opt<bool>(cs, "encoders", false);
    cfg.meta.calibration_status.timing_vision = get_opt<bool>(cs, "timing_vision", false);
    cfg.meta.calibration_status.timing_action_fire = get_opt<bool>(cs, "timing_action_fire", false);
    cfg.meta.calibration_status.ballistics = get_opt<bool>(cs, "ballistics", false);
    cfg.meta.calibration_status.fire_threshold = get_opt<bool>(cs, "fire_threshold", false);
    cfg.meta.calibration_status.aim_trim = get_opt<bool>(cs, "aim_trim", false);
  }

  // ---- model_contract ----
  const YAML::Node contract = root["model_contract"];
  if (contract) {
    const YAML::Node onnx = contract["onnx"];
    if (onnx) {
      cfg.model_contract.opset = get_opt<int>(onnx, "opset", cfg.model_contract.opset);
      cfg.model_contract.obs_normalizer_in_graph =
          get_opt<bool>(onnx, "obs_normalizer_in_graph", true);
      const YAML::Node inputs = onnx["inputs"];
      if (inputs) {
        if (inputs["obs"] && inputs["obs"]["shape"]) {
          cfg.model_contract.obs_dim = tensor_shape_last_dim(inputs["obs"]["shape"], cfg.model_contract.obs_dim);
        }
        if (inputs["h_in"] && inputs["h_in"]["shape"]) {
          cfg.model_contract.hidden_dim =
              tensor_shape_last_dim(inputs["h_in"]["shape"], cfg.model_contract.hidden_dim);
        }
      }
      const YAML::Node outputs = onnx["outputs"];
      if (outputs) {
        if (outputs["action_mean"] && outputs["action_mean"]["shape"]) {
          cfg.model_contract.action_dim =
              tensor_shape_last_dim(outputs["action_mean"]["shape"], cfg.model_contract.action_dim);
        }
        if (outputs["est_pred"] && outputs["est_pred"]["shape"]) {
          cfg.model_contract.est_pred_dim =
              tensor_shape_last_dim(outputs["est_pred"]["shape"], cfg.model_contract.est_pred_dim);
        }
      }
    }
    const YAML::Node hidden = contract["hidden_state"];
    if (hidden && hidden.IsMap() && hidden["flat_hidden"]) {
      try {
        cfg.model_contract.hidden_dim = hidden["flat_hidden"].as<int>();
      } catch (const YAML::Exception&) {
      }
    }
    const YAML::Node scaling = contract["obs_scaling"];
    if (scaling) {
      auto& s = cfg.model_contract.obs_scaling;
      s.corners_norm_def = get_opt<std::string>(scaling, "corners_norm_def", s.corners_norm_def);
      s.pnp_pos_div_m = get_opt<double>(scaling, "pnp_pos_div_m", s.pnp_pos_div_m);
      s.vision_age_norm_s = get_opt<double>(scaling, "vision_age_norm_s", s.vision_age_norm_s);
      s.gyro_obs_scale = get_opt<double>(scaling, "gyro_obs_scale", s.gyro_obs_scale);
      s.accel_obs_scale = get_opt<double>(scaling, "accel_obs_scale", s.accel_obs_scale);
      s.v_prev_center_ms = get_opt<double>(scaling, "v_prev_center_ms", s.v_prev_center_ms);
      s.v_prev_span_ms = get_opt<double>(scaling, "v_prev_span_ms", s.v_prev_span_ms);
      s.fire_cooldown_steps = get_opt<int>(scaling, "fire_cooldown_steps", s.fire_cooldown_steps);
    }
    const YAML::Node ad = contract["action_decode"];
    if (ad) {
      auto& a = cfg.model_contract.action_decode;
      a.reference_frame = get_opt<std::string>(ad, "reference_frame", a.reference_frame);
      a.yaw_scale_rad = get_opt<double>(ad, "yaw_scale_rad", a.yaw_scale_rad);
      a.pitch_scale_rad = get_opt<double>(ad, "pitch_scale_rad", a.pitch_scale_rad);
    }
  }
  cfg.vision.pnp_pos_div_m = cfg.model_contract.obs_scaling.pnp_pos_div_m;
  if (!(cfg.vision.pnp_pos_div_m > 0.0) || !std::isfinite(cfg.vision.pnp_pos_div_m)) {
    throw std::runtime_error("robot_calib.yaml: pnp_pos_div_m must be positive");
  }

  // ---- vision section ----
  parse_vision_config(root, cfg.vision);

  // ---- extrinsics (shared with vision camera extrinsics) ----
  cfg.extrinsics.camera_to_pitch_link = cfg.vision.camera_extrinsic;
  const YAML::Node ext = root["extrinsics"];
  if (ext) {
    const YAML::Node imu = ext["imu_to_pitch_link"];
    if (imu && imu.IsMap()) {
      auto& out = cfg.extrinsics.imu_to_pitch_link;
      out.calibrated = get_opt<bool>(imu, "calibrated", false);
      out.R_pitch_from_imu = read_mat3_opt(imu, "R_pitch_from_imu", out.R_pitch_from_imu,
                                           "extrinsics.imu_to_pitch_link.R_pitch_from_imu");
      out.r_imu_true_m = read_vec3_opt(imu, "r_imu_true_m", out.r_imu_true_m,
                                       "extrinsics.imu_to_pitch_link.r_imu_true_m");
      out.gyro_bias_rads =
          read_arr3d_opt(imu, "gyro_bias_rads", out.gyro_bias_rads, "extrinsics.imu.gyro_bias_rads");
      out.accel_bias_ms2 =
          read_arr3d_opt(imu, "accel_bias_ms2", out.accel_bias_ms2, "extrinsics.imu.accel_bias_ms2");
      out.gyro_scale = read_arr3d_opt(imu, "gyro_scale", out.gyro_scale, "extrinsics.imu.gyro_scale");
      out.accel_scale = read_arr3d_opt(imu, "accel_scale", out.accel_scale, "extrinsics.imu.accel_scale");
      out.apply_model_r_imu_compensation =
          get_opt<bool>(imu, "apply_model_r_imu_compensation", true);
      out.g_body_source = get_opt<std::string>(imu, "g_body_source", out.g_body_source);
    }
    const YAML::Node muzzle = ext["muzzle_to_pitch_link"];
    if (muzzle && muzzle.IsMap()) {
      auto& out = cfg.extrinsics.muzzle_to_pitch_link;
      out.calibrated = get_opt<bool>(muzzle, "calibrated", false);
      out.muzzle_fwd_true_m = get_opt<double>(muzzle, "muzzle_fwd_true_m", out.muzzle_fwd_true_m);
    }
    const YAML::Node enc = ext["encoders"];
    if (enc && enc.IsMap()) {
      auto& out = cfg.extrinsics.encoders;
      out.calibrated = get_opt<bool>(enc, "calibrated", false);
      out.yaw_sign_to_std_ccw = get_opt<double>(enc, "yaw_sign_to_std_ccw", out.yaw_sign_to_std_ccw);
      out.pitch_sign_to_std_elev_up =
          get_opt<double>(enc, "pitch_sign_to_std_elev_up", out.pitch_sign_to_std_elev_up);
      out.yaw_zero_offset_rad = get_opt<double>(enc, "yaw_zero_offset_rad", out.yaw_zero_offset_rad);
      out.pitch_zero_offset_rad =
          get_opt<double>(enc, "pitch_zero_offset_rad", out.pitch_zero_offset_rad);
      out.pitch_enc_relative_to_chassis =
          get_opt<bool>(enc, "pitch_enc_relative_to_chassis", out.pitch_enc_relative_to_chassis);
      out.chassis_pitch_tilt_source =
          get_opt<std::string>(enc, "chassis_pitch_tilt_source", out.chassis_pitch_tilt_source);
    }
  }

  // ---- timing (non-vision subsections) ----
  const YAML::Node timing = root["timing"];
  if (timing) {
    cfg.timing.policy_period_ms = get_opt<double>(timing, "policy_period_ms", cfg.timing.policy_period_ms);
    if (timing["imu"] && timing["imu"].IsMap()) {
      const YAML::Node n = timing["imu"];
      cfg.timing.imu.calibrated = get_opt<bool>(n, "calibrated", false);
      cfg.timing.imu.packet_rate_hz = get_opt<double>(n, "packet_rate_hz", cfg.timing.imu.packet_rate_hz);
      cfg.timing.imu.stale_timeout_ms = get_opt<double>(n, "stale_timeout_ms", cfg.timing.imu.stale_timeout_ms);
    }
    if (timing["action_and_fire"] && timing["action_and_fire"].IsMap()) {
      const YAML::Node n = timing["action_and_fire"];
      cfg.timing.action_and_fire.calibrated = get_opt<bool>(n, "calibrated", false);
      cfg.timing.action_and_fire.host_to_mcu_ms =
          get_opt<double>(n, "host_to_mcu_ms", cfg.timing.action_and_fire.host_to_mcu_ms);
      cfg.timing.action_and_fire.trigger_to_exit_delay_ms =
          get_opt<double>(n, "trigger_to_exit_delay_ms", cfg.timing.action_and_fire.trigger_to_exit_delay_ms);
    }
    if (timing["referee"] && timing["referee"].IsMap()) {
      const YAML::Node n = timing["referee"];
      cfg.timing.referee.v_prev_init_ms = get_opt<double>(n, "v_prev_init_ms", cfg.timing.referee.v_prev_init_ms);
      cfg.timing.referee.v_prev_valid_range_ms =
          read_arr2d_opt(n, "v_prev_valid_range_ms", cfg.timing.referee.v_prev_valid_range_ms,
                         "timing.referee.v_prev_valid_range_ms");
      if (n["heat_protection"] && n["heat_protection"].IsMap()) {
        const YAML::Node hp = n["heat_protection"];
        cfg.timing.referee.heat_protection_enabled =
            get_opt<bool>(hp, "enabled", cfg.timing.referee.heat_protection_enabled);
        cfg.timing.referee.heat_margin = get_opt<int>(hp, "margin", cfg.timing.referee.heat_margin);
      }
    }
  }

  // ---- ballistics_measured ----
  const YAML::Node ball = root["ballistics_measured"];
  if (ball && ball.IsMap()) {
    cfg.ballistics_measured.calibrated = get_opt<bool>(ball, "calibrated", false);
    cfg.ballistics_measured.bullet_speed_range_ms =
        read_arr2d_opt(ball, "bullet_speed_range_ms", cfg.ballistics_measured.bullet_speed_range_ms,
                       "ballistics_measured.bullet_speed_range_ms");
    cfg.ballistics_measured.air_drag_k_1_per_m =
        get_opt<double>(ball, "air_drag_k_1_per_m", cfg.ballistics_measured.air_drag_k_1_per_m);
  }

  // ---- tunables ----
  const YAML::Node tun = root["tunables"];
  if (tun) {
    if (tun["fire_control"] && tun["fire_control"].IsMap()) {
      const YAML::Node n = tun["fire_control"];
      auto& fc = cfg.tunables.fire_control;
      fc.calibrated = get_opt<bool>(n, "calibrated", false);
      fc.enabled = get_opt<bool>(n, "enabled", fc.enabled);
      fc.fire_logit_threshold = get_opt<double>(n, "fire_logit_threshold", fc.fire_logit_threshold);
      fc.threshold_bounds = read_arr2d_opt(n, "threshold_bounds", fc.threshold_bounds,
                                           "tunables.fire_control.threshold_bounds");
    }
    if (tun["aim_trim"] && tun["aim_trim"].IsMap()) {
      const YAML::Node n = tun["aim_trim"];
      auto& at = cfg.tunables.aim_trim;
      at.calibrated = get_opt<bool>(n, "calibrated", false);
      at.yaw_bias_rad = get_opt<double>(n, "yaw_bias_rad", at.yaw_bias_rad);
      at.pitch_bias_rad = get_opt<double>(n, "pitch_bias_rad", at.pitch_bias_rad);
      at.max_abs_bias_deg = get_opt<double>(n, "max_abs_bias_deg", at.max_abs_bias_deg);
    }
    if (tun["latency_trim"] && tun["latency_trim"].IsMap()) {
      const YAML::Node n = tun["latency_trim"];
      auto& lt = cfg.tunables.latency_trim;
      lt.calibrated = get_opt<bool>(n, "calibrated", false);
      lt.vision_age_bias_ms = get_opt<double>(n, "vision_age_bias_ms", lt.vision_age_bias_ms);
    }
  }
  cfg.vision.vision_age_bias_ms = cfg.tunables.latency_trim.vision_age_bias_ms;

  // ---- safety ----
  // Backward-compatible default: when safety.watchdog.vision_loss_release_ms is
  // omitted in legacy YAML, inherit timing.vision.stale_timeout_ms.
  cfg.safety.watchdog.vision_loss_release_ms =
      cfg.vision.timing_vision.stale_timeout_ms;
  const YAML::Node safety = root["safety"];
  if (safety) {
    if (safety["pitch"] && safety["pitch"].IsMap()) {
      const YAML::Node n = safety["pitch"];
      auto& p = cfg.safety.pitch;
      p.soft_min_deg = get_opt<double>(n, "soft_min_deg", p.soft_min_deg);
      p.soft_max_deg = get_opt<double>(n, "soft_max_deg", p.soft_max_deg);
      p.hard_min_deg = get_opt<double>(n, "hard_min_deg", p.hard_min_deg);
      p.hard_max_deg = get_opt<double>(n, "hard_max_deg", p.hard_max_deg);
      p.relative_to = get_opt<std::string>(n, "relative_to", p.relative_to);
    }
    if (safety["fire"] && safety["fire"].IsMap()) {
      const YAML::Node n = safety["fire"];
      auto& f = cfg.safety.fire;
      f.max_hz = get_opt<double>(n, "max_hz", f.max_hz);
      f.min_interval_ms = get_opt<double>(n, "min_interval_ms", f.min_interval_ms);
      f.max_vision_age_ms = get_opt<double>(n, "max_vision_age_ms", f.max_vision_age_ms);
    }
    if (safety["action"] && safety["action"].IsMap()) {
      const YAML::Node n = safety["action"];
      auto& a = cfg.safety.action;
      a.clip_abs = get_opt<double>(n, "clip_abs", a.clip_abs);
      a.reject_on_nan = get_opt<bool>(n, "reject_on_nan", a.reject_on_nan);
      if (n["max_cmd_step_deg"] && n["max_cmd_step_deg"].IsMap()) {
        const YAML::Node m = n["max_cmd_step_deg"];
        a.max_cmd_step_deg.yaw = get_opt<double>(m, "yaw", a.max_cmd_step_deg.yaw);
        a.max_cmd_step_deg.pitch = get_opt<double>(m, "pitch", a.max_cmd_step_deg.pitch);
      }
    }
    if (safety["yaw"] && safety["yaw"].IsMap()) {
      const YAML::Node n = safety["yaw"];
      auto& y = cfg.safety.yaw;
      y.continuous = get_opt<bool>(n, "continuous", y.continuous);
      y.wrap_unit = get_opt<std::string>(n, "wrap_unit", y.wrap_unit);
    }
    if (safety["watchdog"] && safety["watchdog"].IsMap()) {
      const YAML::Node n = safety["watchdog"];
      auto& w = cfg.safety.watchdog;
      w.timeout_ms = get_opt<double>(n, "timeout_ms", w.timeout_ms);
      if (n["vision_loss_release_ms"] && !n["vision_loss_release_ms"].IsNull()) {
        w.vision_loss_release_ms =
            get_opt<double>(n, "vision_loss_release_ms", w.vision_loss_release_ms);
      }
      w.on_vision_loss = get_opt<std::string>(n, "on_vision_loss", w.on_vision_loss);
      w.on_imu_stale = get_opt<std::string>(n, "on_imu_stale", w.on_imu_stale);
      w.on_nan_or_timeout = get_opt<std::string>(n, "on_nan_or_timeout", w.on_nan_or_timeout);
    }
  }

  // ---- runtime ----
  const YAML::Node runtime = root["runtime"];
  if (runtime) {
    if (runtime["inference"] && runtime["inference"].IsMap()) {
      const YAML::Node n = runtime["inference"];
      auto& inf = cfg.runtime.inference;
      inf.backend = get_opt<std::string>(n, "backend", inf.backend);
      inf.device = get_opt<std::string>(n, "device", inf.device);
      inf.intra_op_threads = get_opt<int>(n, "intra_op_threads", inf.intra_op_threads);
    }
    if (runtime["comms"] && runtime["comms"].IsMap()) {
      const YAML::Node n = runtime["comms"];
      auto& c = cfg.runtime.comms;
      c.transport = get_opt<std::string>(n, "transport", c.transport);
      c.device = get_opt<std::string>(n, "device", c.device);
      c.baudrate = get_opt<int>(n, "baudrate", c.baudrate);
      c.rx_timeout_ms = get_opt<double>(n, "rx_timeout_ms", c.rx_timeout_ms);
      c.protocol_version = get_opt<int>(n, "protocol_version", c.protocol_version);
      c.tx_yaw_sign = get_opt<double>(n, "tx_yaw_sign", c.tx_yaw_sign);
      c.tx_yaw_offset_rad = get_opt<double>(n, "tx_yaw_offset_rad", c.tx_yaw_offset_rad);
      c.tx_pitch_sign = get_opt<double>(n, "tx_pitch_sign", c.tx_pitch_sign);
      c.tx_pitch_offset_rad = get_opt<double>(n, "tx_pitch_offset_rad", c.tx_pitch_offset_rad);
    }
    if (runtime["state_machine"] && runtime["state_machine"].IsMap()) {
      const YAML::Node n = runtime["state_machine"];
      auto& s = cfg.runtime.state_machine;
      s.h_reset_on_target_switch = get_opt<bool>(n, "h_reset_on_target_switch", s.h_reset_on_target_switch);
      s.occlusion_hold_ms = get_opt<double>(n, "occlusion_hold_ms", s.occlusion_hold_ms);
      s.occlusion_coast_ms = get_opt<double>(n, "occlusion_coast_ms", s.occlusion_coast_ms);
      s.h_reset_on_vision_loss_ms =
          get_opt<double>(n, "h_reset_on_vision_loss_ms", s.h_reset_on_vision_loss_ms);
      if (!std::isfinite(s.h_reset_on_vision_loss_ms) || s.h_reset_on_vision_loss_ms < 0.0) {
        s.h_reset_on_vision_loss_ms = 0.0;
      }
      if (!std::isfinite(s.occlusion_hold_ms) || s.occlusion_hold_ms < 0.0) {
        s.occlusion_hold_ms = 0.0;
      }
      if (!std::isfinite(s.occlusion_coast_ms) ||
          s.occlusion_coast_ms < s.occlusion_hold_ms) {
        s.occlusion_coast_ms = s.occlusion_hold_ms;
      }
      if (s.occlusion_coast_ms > s.h_reset_on_vision_loss_ms) {
        s.occlusion_coast_ms = s.h_reset_on_vision_loss_ms;
      }
      if (s.occlusion_hold_ms > s.h_reset_on_vision_loss_ms) {
        s.occlusion_hold_ms = s.h_reset_on_vision_loss_ms;
      }
      s.cooldown_source = get_opt<std::string>(n, "cooldown_source", s.cooldown_source);
    }
    if (runtime["blackbox_log"] && runtime["blackbox_log"].IsMap()) {
      const YAML::Node n = runtime["blackbox_log"];
      auto& b = cfg.runtime.blackbox_log;
      b.enabled = get_opt<bool>(n, "enabled", b.enabled);
      b.output_dir = get_opt<std::string>(n, "output_dir", b.output_dir);
      b.flush_interval_steps = get_opt<int>(n, "flush_interval_steps", b.flush_interval_steps);
    }
  }

  if (!finite3({static_cast<float>(cfg.vision.cam_off_pivot_m[0]),
                static_cast<float>(cfg.vision.cam_off_pivot_m[1]),
                static_cast<float>(cfg.vision.cam_off_pivot_m[2])}) ||
      !finite3({static_cast<float>(cfg.vision.camera_extrinsic.cam_off_true_m[0]),
                static_cast<float>(cfg.vision.camera_extrinsic.cam_off_true_m[1]),
                static_cast<float>(cfg.vision.camera_extrinsic.cam_off_true_m[2])})) {
    throw std::runtime_error("robot_calib.yaml: non-finite camera offset");
  }

  return cfg;
}

VisionConfig load_vision_config(const std::string& yaml_path) {
  return load_calib_config(yaml_path).vision;
}

}  // namespace real_aim
