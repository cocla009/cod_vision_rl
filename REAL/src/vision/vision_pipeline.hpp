#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "vision/armor_solver.hpp"
#include "vision/camera_driver.hpp"
#include "vision/target_selector.hpp"
#include "vision/traditional_detector.hpp"
#include "vision/vision_types.hpp"
#include "vision/yolo_detector.hpp"

namespace real_vision {

// Extra debug information for the offline viewer / diagnostics; VisionPacket
// itself remains the only control-path output.
struct VisionFrameDebug {
  real_aim::VisionPacket packet;
  std::vector<Armor> armors;   // all detections after ArmorSolver (solved in place)
  std::vector<int> slot_indices;  // candidate index -> selected slot (0..2) or -1
  bool used_traditional_backend = false;
};

struct VisionDebugSnapshot {
  uint64_t frame_seq = 0;
  int64_t exposure_ts_ns = 0;
  cv::Mat raw_bgr;
  VisionFrameDebug debug;
};

class VisionPipeline {
 public:
  explicit VisionPipeline(const std::string& calib_yaml_path);
  explicit VisionPipeline(const real_aim::VisionConfig& config);
  ~VisionPipeline();

  VisionPipeline(const VisionPipeline&) = delete;
  VisionPipeline& operator=(const VisionPipeline&) = delete;

  // Real camera async thread lifecycle. Returns false when compiled without
  // ENABLE_HIK_CAMERA or when the camera cannot be opened.
  bool start();
  void stop();

  // 100 Hz strategy thread injects latest IMU gravity vector (body frame).
  void update_g_body(const Eigen::Vector3f& g_body);
  void set_enemy_color(real_aim::Color enemy_color);

  // Non-blocking latest packet read (never waits for camera/detector).
  real_aim::VisionPacket get_latest_packet() const;

  // Optional debug snapshot capture for Rerun/debug visualization. Disabled
  // by default so normal control operation pays zero clone/allocation cost.
  void set_debug_capture_enabled(bool enabled);
  bool get_latest_debug_snapshot(VisionDebugSnapshot& out) const;

  // Synchronous single-frame entry (offline tests / video replay / viewer).
  real_aim::VisionPacket process_frame(const cv::Mat& bgr, int64_t exposure_ts_ns,
                             const Eigen::Vector3f& g_body = Eigen::Vector3f(0.0f, 0.0f, -1.0f));

  // Same geometry pipeline but bypasses image detection (unit tests and tools).
  real_aim::VisionPacket process_detections(std::vector<Armor> detections, int64_t exposure_ts_ns,
                                  const Eigen::Vector3f& g_body = Eigen::Vector3f(0.0f, 0.0f, -1.0f));

  VisionFrameDebug process_frame_debug(const cv::Mat& bgr, int64_t exposure_ts_ns,
                                       const Eigen::Vector3f& g_body = Eigen::Vector3f(0.0f, 0.0f, -1.0f));

  const real_aim::VisionConfig& config() const { return config_; }

 private:
  VisionFrameDebug run_pipeline(std::vector<Armor> detections, int64_t exposure_ts_ns,
                                const Eigen::Vector3f& g_body, bool used_traditional_backend);
  void capture_loop();
  void store_debug_snapshot(const cv::Mat& bgr, const VisionFrameDebug& debug);

  real_aim::VisionConfig config_;
  ArmorSolver solver_;
  TargetSelector selector_;
  std::unique_ptr<YoloDetector> yolo_;
  std::unique_ptr<TraditionalDetector> traditional_;
  CameraDriver camera_;

  mutable std::mutex packet_mutex_;
  real_aim::VisionPacket latest_packet_{};

  std::atomic<bool> debug_capture_enabled_{false};
  mutable std::mutex debug_mutex_;
  VisionDebugSnapshot latest_debug_snapshot_{};
  bool has_debug_snapshot_ = false;

  std::mutex process_mutex_;
  std::mutex g_mutex_;
  Eigen::Vector3f g_body_ = Eigen::Vector3f(0.0f, 0.0f, -1.0f);

  uint64_t next_frame_seq_ = 0;
  std::thread capture_thread_;
  std::atomic<bool> running_{false};
};

}  // namespace real_vision
