#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "common/calib_config.hpp"
#include "vision/classifier.hpp"
#include "vision/vision_types.hpp"

namespace real_vision {

using real_aim::VisionConfig;

// Traditional lightbar detector + optional classifier, also used to optionally
// refine YOLO-predicted keypoints. Follows the classic sp_vision_25 pipeline
// (threshold -> contours -> minAreaRect -> pairing -> classifier ROI).
class TraditionalDetector {
 public:
  explicit TraditionalDetector(const VisionConfig& config);

  std::vector<Armor> detect(const cv::Mat& bgr) const;
  bool refine_armor_corners(Armor& armor, const cv::Mat& bgr) const;

 private:
  bool extract_lightbars(const cv::Mat& bgr3, std::vector<Lightbar>& bars) const;

  VisionConfig config_;
  Classifier classifier_;
};

}  // namespace real_vision
