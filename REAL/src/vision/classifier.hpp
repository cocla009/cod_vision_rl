#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include "common/types.hpp"

namespace real_vision {

using real_aim::ArmorName;

// Lightweight armor-number classifier for the traditional backend.
// Reuses sp_vision_25 assets/tiny_resnet.onnx: 32x32 top-left-padded grayscale
// input normalized by 1/255, 9-class softmax. When classifier_labels is empty
// the built-in mapping verified from sp_vision_25 classifier.cpp is used
// (one,two,three,four,five,sentry,outpost,base,not_armor).
class Classifier {
 public:
  bool load(const std::string& model_path, const std::vector<ArmorName>& labels);
  bool is_loaded() const { return loaded_; }
  bool classify(const cv::Mat& roi_bgr, ArmorName& name, float& confidence) const;

 private:
  bool loaded_ = false;
  std::vector<ArmorName> labels_;
  mutable cv::dnn::Net net_;
};

}  // namespace real_vision
