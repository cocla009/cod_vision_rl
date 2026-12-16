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

void VisionPipeline::set_enemy_color(Color enemy_color) {
  std::lock_guard<std::mutex> lock(process_mutex_);
  selector_.set_enemy_color(enemy_color);
}

VisionPacket VisionPipeline::get_latest_packet() const {
  std::lock_guard<std::mutex> lock(packet_mutex_);
  return latest_packet_;
}

void VisionPipeline::set_debug_capture_enabled(bool enabled) {
  debug_capture_enabled_.store(enabled, std::memory_order_relaxed);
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
  VisionDebugSnapshot snapshot;
  snapshot.frame_seq = debug.packet.frame_seq;
  snapshot.exposure_ts_ns = debug.packet.exposure_ts_ns;
  if (!bgr.empty()) snapshot.raw_bgr = bgr.clone();
  snapshot.debug = debug;
  std::lock_guard<std::mutex> lock(debug_mutex_);
  latest_debug_snapshot_ = std::move(snapshot);
  has_debug_snapshot_ = true;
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
    {
      std::lock_guard<std::mutex> lock(g_mutex_);
      g = g_body_;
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
  for (auto& armor : detections) {
    solver_.solve(armor, g_body);
  }
  const TargetSelectionResult sel = selector_.select(detections, exposure_ts_ns);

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
