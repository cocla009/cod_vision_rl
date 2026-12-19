#include "vision/vision_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <utility>

namespace real_vision {
namespace {

using real_aim::Color;
using real_aim::PlateObs18;
using real_aim::VisionConfig;
using real_aim::VisionPacket;

bool finite_plate(const PlateObs18& p) {
  for (float v : p.corners_norm) {
    if (!std::isfinite(v)) return false;
  }
  for (float v : p.pnp_pos_norm) {
    if (!std::isfinite(v)) return false;
  }
  for (float v : p.pnp_rot6d) {
    if (!std::isfinite(v)) return false;
  }
  return std::isfinite(p.valid);
}

}  // namespace

VisionPipeline::VisionPipeline(const std::string& calib_yaml_path)
    : VisionPipeline(real_aim::load_vision_config(calib_yaml_path)) {}

VisionPipeline::VisionPipeline(const VisionConfig& config)
    : config_(config), solver_(config_), selector_(config_) {
  real_aim::Color initial_color = real_aim::Color::RED;
  if (config_.target_selection.enemy_color == "blue") {
    initial_color = real_aim::Color::BLUE;
  }
  desired_enemy_color_.store(static_cast<uint8_t>(initial_color), std::memory_order_relaxed);
  applied_enemy_color_ = initial_color;

  yolo_ = std::make_unique<YoloDetector>();
  traditional_ = std::make_unique<TraditionalDetector>(config_);

  if (config_.detector.backend == "yolo") {
    std::string err;
    if (!yolo_->load(config_, &err)) {
      std::cerr << "[VisionPipeline] YOLO backend unavailable (" << err
                << "); falling back to traditional detector\n";
    }
  }
}

VisionPipeline::~VisionPipeline() {
  stop();
}

void VisionPipeline::update_g_body(const Eigen::Vector3f& g_body) {
  if (!std::isfinite(g_body.x()) || !std::isfinite(g_body.y()) || !std::isfinite(g_body.z())) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_mutex_);
  g_body_ = g_body;
}

void VisionPipeline::set_g_body_query(GBodyQueryFn fn) {
  std::lock_guard<std::mutex> lock(g_mutex_);
  g_body_query_ = std::move(fn);
}

void VisionPipeline::set_enemy_color(Color enemy_color) {
  desired_enemy_color_.store(static_cast<uint8_t>(enemy_color), std::memory_order_relaxed);
}

void VisionPipeline::reset_lock() {
  reset_lock_requested_.store(true, std::memory_order_release);
}

VisionPacket VisionPipeline::get_latest_packet() const {
  std::lock_guard<std::mutex> lock(packet_mutex_);
  return latest_packet_;
}

void VisionPipeline::set_debug_capture_enabled(bool enabled) {
  debug_capture_enabled_.store(enabled, std::memory_order_relaxed);
}

void VisionPipeline::set_debug_capture_hz(double hz) {
  if (!std::isfinite(hz)) {
    hz = 10.0;
  }
  debug_capture_hz_.store(hz, std::memory_order_relaxed);
}

bool VisionPipeline::get_latest_debug_snapshot(VisionDebugSnapshot& out) const {
  std::lock_guard<std::mutex> lock(debug_mutex_);
  if (!has_debug_snapshot_) return false;
  out = latest_debug_snapshot_;
  if (!latest_debug_snapshot_.raw_bgr.empty()) {
    out.raw_bgr = latest_debug_snapshot_.raw_bgr.clone();
  }
  return true;
}

void VisionPipeline::store_debug_snapshot(const cv::Mat& bgr,
                                          const VisionFrameDebug& debug) {
  if (!debug_capture_enabled_.load(std::memory_order_relaxed)) return;
  const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
  const double hz = debug_capture_hz_.load(std::memory_order_relaxed);
  if (hz > 0.0) {
    const int64_t last_ns =
        last_debug_capture_ns_.load(std::memory_order_relaxed);
    if (last_ns != 0 && now_ns >= last_ns &&
        static_cast<double>(now_ns - last_ns) * 1e-9 < 1.0 / hz) {
      // Still within the capture interval: skip the expensive full-res clone.
      return;
    }
  }
  VisionDebugSnapshot snapshot;
  snapshot.frame_seq = debug.packet.frame_seq;
  snapshot.exposure_ts_ns = debug.packet.exposure_ts_ns;
  if (!bgr.empty()) snapshot.raw_bgr = bgr.clone();
  snapshot.debug = debug;
  {
    std::lock_guard<std::mutex> lock(debug_mutex_);
    latest_debug_snapshot_ = std::move(snapshot);
    has_debug_snapshot_ = true;
  }
  last_debug_capture_ns_.store(now_ns, std::memory_order_relaxed);
}

bool VisionPipeline::start() {
  if (running_.load()) {
    return true;
  }
  if (!camera_.open(config_)) {
    return false;
  }
  running_.store(true);
  capture_thread_ = std::thread([this]() { capture_loop(); });
  return true;
}

void VisionPipeline::stop() {
  running_.store(false);
  if (capture_thread_.joinable()) {
    capture_thread_.join();
  }
  camera_.close();
}

void VisionPipeline::capture_loop() {
  while (running_.load()) {
    cv::Mat frame;
    int64_t ts_ns = 0;
    if (!camera_.grab(frame, ts_ns)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }
    Eigen::Vector3f g(0.0f, 0.0f, -1.0f);
    GBodyQueryFn query;
    {
      std::lock_guard<std::mutex> lock(g_mutex_);
      g = g_body_;
      query = g_body_query_;
    }
    if (query) {
      Eigen::Vector3f g_at_exposure;
      if (query(ts_ns, g_at_exposure) && std::isfinite(g_at_exposure.x()) &&
          std::isfinite(g_at_exposure.y()) && std::isfinite(g_at_exposure.z())) {
        g = g_at_exposure;
      }
    }
    try {
      if (debug_capture_enabled_.load(std::memory_order_relaxed)) {
        const VisionFrameDebug dbg = process_frame_debug(frame, ts_ns, g);
        store_debug_snapshot(frame, dbg);
      } else {
        process_frame(frame, ts_ns, g);
      }
    } catch (...) {
      // Keep the capture thread alive on unexpected vision errors.
    }
  }
}

VisionFrameDebug VisionPipeline::run_pipeline(std::vector<Armor> detections, int64_t exposure_ts_ns,
                                              const Eigen::Vector3f& g_body,
                                              bool used_traditional_backend) {
  std::lock_guard<std::mutex> lock(process_mutex_);
  if (reset_lock_requested_.exchange(false, std::memory_order_acq_rel)) {
    selector_.reset();
    has_prev_main_normal_ = false;
    prev_main_locked_id_ = real_aim::ArmorName::NOT_ARMOR;
    prev_main_target_epoch_ = 0;
    prev_main_normal_ts_ns_ = 0;
    prev_main_normal_body_.setZero();
  }
  const Color desired_color =
      static_cast<Color>(desired_enemy_color_.load(std::memory_order_relaxed));
  if (desired_color != applied_enemy_color_) {
    applied_enemy_color_ = desired_color;
    selector_.set_enemy_color(desired_color);
  }
  for (auto& armor : detections) {
    solver_.solve(armor, g_body);
  }
  const TargetSelectionResult sel = selector_.select(detections, exposure_ts_ns);

  Eigen::Vector3d g_vec = g_body.cast<double>();
  if (!std::isfinite(g_vec.x()) || !std::isfinite(g_vec.y()) ||
      !std::isfinite(g_vec.z()) || g_vec.norm() < 1e-6) {
    g_vec = Eigen::Vector3d(0.0, 0.0, -1.0);
  }
  const Eigen::Vector3d up_body = (-g_vec).normalized();
  auto horizontal_normal = [&up_body](const Eigen::Vector3f& n_body,
                                      Eigen::Vector3d& out_n) -> bool {
    const Eigen::Vector3d n = n_body.cast<double>();
    if (!std::isfinite(n.x()) || !std::isfinite(n.y()) || !std::isfinite(n.z())) {
      return false;
    }
    const Eigen::Vector3d h = n - n.dot(up_body) * up_body;
    const double norm = h.norm();
    if (!std::isfinite(norm) || norm < 1e-4) {
      return false;
    }
    out_n = h / norm;
    return true;
  };

  // Previous-frame main-plate horizontal normal is only a hint for the same
  // locked target and frame interval < 60 ms; never smooth across plates or
  // across target changes. Re-solve only the selected main plate (slot 0).
  constexpr int64_t kPrevNormalMaxDtNs = 60'000'000LL;
  const bool can_use_prev_hint =
      has_prev_main_normal_ &&
      sel.locked_id == prev_main_locked_id_ &&
      sel.target_epoch == prev_main_target_epoch_ &&
      exposure_ts_ns >= prev_main_normal_ts_ns_ &&
      (exposure_ts_ns - prev_main_normal_ts_ns_) < kPrevNormalMaxDtNs;
  if (can_use_prev_hint && sel.has_valid_target && !sel.selected_indices.empty()) {
    const std::size_t idx0 = sel.selected_indices[0];
    if (idx0 < detections.size() && detections[idx0].pnp_valid) {
      const Armor backup = detections[idx0];
      if (!solver_.solve(detections[idx0], g_body, &prev_main_normal_body_) ||
          !detections[idx0].pnp_valid) {
        detections[idx0] = backup;
      }
    }
  }

  // Same-ID two-plate 90-degree geometric joint constraint: when the most
  // frontal plate A is unreliable (near front-facing) and a side plate B is
  // well observed and roughly orthogonal, fuse A's horizontal normal toward
  // the +/-90-degree reference from B while keeping A's 3D center unchanged.
  if (sel.has_valid_target && sel.selected_indices.size() >= 2) {
    const std::size_t idx_a = sel.selected_indices[0];
    if (idx_a < detections.size()) {
      Armor& a = detections[idx_a];
      if (a.pnp_valid && a.cos_inc > 0.90f) {
        Eigen::Vector3d nA_h;
        if (horizontal_normal(a.n_body, nA_h)) {
          for (std::size_t k = 1; k < sel.selected_indices.size(); ++k) {
            const std::size_t idx_b = sel.selected_indices[k];
            if (idx_b >= detections.size()) {
              continue;
            }
            const Armor& b = detections[idx_b];
            if (!b.pnp_valid) {
              continue;
            }
            if (!(b.cos_inc > 0.35f && b.cos_inc < 0.85f)) {
              continue;
            }
            Eigen::Vector3d nB_h;
            if (!horizontal_normal(b.n_body, nB_h)) {
              continue;
            }
            const double dot_ab = nA_h.dot(nB_h);
            if (!std::isfinite(dot_ab) || std::abs(dot_ab) >= 0.40) {
              continue;
            }
            Eigen::Vector3d rot = up_body.cross(nB_h);
            const double rot_norm = rot.norm();
            if (!std::isfinite(rot_norm) || rot_norm < 1e-4) {
              continue;
            }
            rot /= rot_norm;
            if (nA_h.dot(rot) < 0.0) {
              rot = -rot;
            }
            const Eigen::Vector3d nA_ref = rot;
            const double alpha = std::clamp(
                (static_cast<double>(a.cos_inc) - 0.90) / 0.08, 0.0, 0.7);
            Eigen::Vector3d n_new = (1.0 - alpha) * nA_h + alpha * nA_ref;
            const double n_new_norm = n_new.norm();
            if (!std::isfinite(n_new_norm) || n_new_norm < 1e-6) {
              break;
            }
            n_new /= n_new_norm;
            // Strictly preserve a.p_body_m; only normal and tangent change.
            a.n_body = n_new.cast<float>();
            const Eigen::Vector3d t_new = up_body.cross(n_new);
            const double t_norm = t_new.norm();
            if (std::isfinite(t_norm) && t_norm > 1e-6) {
              a.t_body = (t_new / t_norm).cast<float>();
            }
            break;
          }
        }
      }
    }
  }

  // Maintain the previous frame's main-plate horizontal normal.
  bool updated_prev_hint = false;
  if (sel.has_valid_target && !sel.selected_indices.empty()) {
    const std::size_t idx_a = sel.selected_indices[0];
    if (idx_a < detections.size() && detections[idx_a].pnp_valid) {
      Eigen::Vector3d n_hint;
      if (horizontal_normal(detections[idx_a].n_body, n_hint)) {
        has_prev_main_normal_ = true;
        prev_main_locked_id_ = sel.locked_id;
        prev_main_target_epoch_ = sel.target_epoch;
        prev_main_normal_ts_ns_ = exposure_ts_ns;
        prev_main_normal_body_ = n_hint;
        updated_prev_hint = true;
      }
    }
  }
  if (!updated_prev_hint) {
    has_prev_main_normal_ = false;
    prev_main_locked_id_ = real_aim::ArmorName::NOT_ARMOR;
    prev_main_target_epoch_ = 0;
    prev_main_normal_ts_ns_ = 0;
    prev_main_normal_body_.setZero();
  }

  VisionPacket pkt{};
  pkt.frame_seq = ++next_frame_seq_;
  pkt.exposure_ts_ns = exposure_ts_ns;
  pkt.armor_size = sel.armor_size;
  pkt.cls_onehot = sel.cls_onehot;
  pkt.locked_id = sel.locked_id;
  pkt.target_epoch = sel.target_epoch;

  const float div = static_cast<float>(config_.pnp_pos_div_m);
  const std::size_t n_slots = std::min<std::size_t>(3, sel.selected_indices.size());
  for (std::size_t slot = 0; slot < n_slots; ++slot) {
    const std::size_t idx = sel.selected_indices[slot];
    if (idx >= detections.size()) {
      continue;
    }
    const Armor& a = detections[idx];
    PlateObs18 po;
    po.corners_norm = a.corners_norm;
    po.pnp_pos_norm = {a.p_body_m.x() / div, a.p_body_m.y() / div, a.p_body_m.z() / div};
    po.pnp_rot6d = {a.n_body.x(), a.n_body.y(), a.n_body.z(),
                    a.t_body.x(), a.t_body.y(), a.t_body.z()};
    po.valid = 1.0f;
    if (finite_plate(po) && a.pnp_valid) {
      pkt.plates[slot] = po;
    }
  }
  pkt.has_valid_target = sel.has_valid_target && pkt.plates[0].is_valid();

  {
    std::lock_guard<std::mutex> plock(packet_mutex_);
    latest_packet_ = pkt;
  }

  VisionFrameDebug dbg;
  dbg.packet = pkt;
  dbg.slot_indices.assign(detections.size(), -1);
  for (std::size_t slot = 0; slot < n_slots; ++slot) {
    const std::size_t idx = sel.selected_indices[slot];
    if (idx < dbg.slot_indices.size()) {
      dbg.slot_indices[idx] = static_cast<int>(slot);
    }
  }
  dbg.armors = std::move(detections);
  dbg.used_traditional_backend = used_traditional_backend;
  return dbg;
}

VisionFrameDebug VisionPipeline::process_frame_debug(const cv::Mat& bgr, int64_t exposure_ts_ns,
                                                     const Eigen::Vector3f& g_body) {
  std::vector<Armor> detections;
  bool used_traditional = false;
  if (config_.detector.backend == "yolo" && yolo_ && yolo_->is_loaded()) {
    detections = yolo_->detect(bgr);
    if (config_.detector.yolo.use_traditional_refine && traditional_) {
      for (auto& armor : detections) {
        traditional_->refine_armor_corners(armor, bgr);
      }
    }
  } else {
    if (traditional_) {
      detections = traditional_->detect(bgr);
    }
    used_traditional = true;
  }
  return run_pipeline(std::move(detections), exposure_ts_ns, g_body, used_traditional);
}

VisionPacket VisionPipeline::process_frame(const cv::Mat& bgr, int64_t exposure_ts_ns,
                                           const Eigen::Vector3f& g_body) {
  const VisionFrameDebug dbg = process_frame_debug(bgr, exposure_ts_ns, g_body);
  if (debug_capture_enabled_.load(std::memory_order_relaxed)) {
    store_debug_snapshot(bgr, dbg);
  }
  return dbg.packet;
}

VisionPacket VisionPipeline::process_detections(std::vector<Armor> detections, int64_t exposure_ts_ns,
                                                const Eigen::Vector3f& g_body) {
  return run_pipeline(std::move(detections), exposure_ts_ns, g_body, false).packet;
}

}  // namespace real_vision
