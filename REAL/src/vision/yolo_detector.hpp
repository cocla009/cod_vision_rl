#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "common/calib_config.hpp"
#include "vision/vision_types.hpp"

namespace real_vision {

using real_aim::VisionConfig;

// Primary detector backend: OpenVINO YOLO 4-keypoint detector (sp_vision_25
// compatible assets). When built without OpenVINO this class compiles to a stub
// returning no detections so the library and unit tests still build.
class YoloDetector {
 public:
  YoloDetector();
  ~YoloDetector();
  YoloDetector(const YoloDetector&) = delete;
  YoloDetector& operator=(const YoloDetector&) = delete;

  bool load(const VisionConfig& config, std::string* error_msg = nullptr);
  bool is_loaded() const;
  std::vector<Armor> detect(const cv::Mat& bgr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace real_vision
