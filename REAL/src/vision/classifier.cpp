#include "vision/classifier.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>

#include <opencv2/imgproc.hpp>

namespace real_vision {
namespace {

// Verified from sp_vision_25 tasks/auto_aim/classifier.cpp:
// label_id = argmax(softmax(output[0..8])) and
// armor.name = static_cast<ArmorName>(label_id) with sp_vision_25 enum
// order: one, two, three, four, five, sentry, outpost, base, not_armor.
const std::array<ArmorName, 9>& builtin_labels() {
  static const std::array<ArmorName, 9> labels = {
      ArmorName::ONE,    ArmorName::TWO,     ArmorName::THREE,
      ArmorName::FOUR,   ArmorName::FIVE,    ArmorName::SENTRY,
      ArmorName::OUTPOST, ArmorName::BASE,   ArmorName::NOT_ARMOR,
  };
  return labels;
}

}  // namespace

bool Classifier::load(const std::string& model_path, const std::vector<ArmorName>& labels) {
  loaded_ = false;
  labels_ = labels;
  if (model_path.empty()) {
    return false;
  }
  std::error_code ec;
  if (!std::filesystem::exists(model_path, ec)) {
    return false;
  }
  if (!std::filesystem::is_regular_file(model_path, ec)) {
    return false;
  }
  try {
    net_ = cv::dnn::readNetFromONNX(model_path);
    if (net_.empty()) {
      return false;
    }
    loaded_ = true;
    return true;
  } catch (const cv::Exception&) {
    loaded_ = false;
    return false;
  }
}

bool Classifier::classify(const cv::Mat& roi_bgr, ArmorName& name, float& confidence) const {
  if (!loaded_ || roi_bgr.empty()) {
    return false;
  }
  try {
    cv::Mat gray;
    if (roi_bgr.channels() == 3) {
      cv::cvtColor(roi_bgr, gray, cv::COLOR_BGR2GRAY);
    } else if (roi_bgr.channels() == 4) {
      cv::cvtColor(roi_bgr, gray, cv::COLOR_BGRA2GRAY);
    } else if (roi_bgr.channels() == 1) {
      gray = roi_bgr;
    } else {
      return false;
    }
    if (gray.depth() != CV_8U) {
      cv::Mat converted;
      gray.convertTo(converted, CV_8U);
      gray = converted;
    }
    if (gray.cols <= 0 || gray.rows <= 0) {
      return false;
    }

    // Verified from sp_vision_25 tasks/auto_aim/classifier.cpp:
    // 32x32 single-channel canvas, top-left aligned resize, black padding.
    cv::Mat input(32, 32, CV_8UC1, cv::Scalar(0));
    const double x_scale = 32.0 / static_cast<double>(gray.cols);
    const double y_scale = 32.0 / static_cast<double>(gray.rows);
    const double scale = std::min(x_scale, y_scale);
    const int h = static_cast<int>(static_cast<double>(gray.rows) * scale);
    const int w = static_cast<int>(static_cast<double>(gray.cols) * scale);
    if (h <= 0 || w <= 0) {
      return false;
    }
    const cv::Rect roi(0, 0, w, h);
    cv::resize(gray, input(roi), cv::Size(w, h));

    // source: cv::dnn::blobFromImage(input, 1.0 / 255.0, cv::Size(), cv::Scalar())
    cv::Mat blob = cv::dnn::blobFromImage(input, 1.0 / 255.0, cv::Size(), cv::Scalar());
    net_.setInput(blob);
    cv::Mat out = net_.forward();
    if (out.empty() || out.total() < 1) {
      return false;
    }
    cv::Mat flat = out.reshape(1, 1);
    if (flat.depth() != CV_32F) {
      flat.convertTo(flat, CV_32F);
    }
    const int n = flat.cols;
    if (n <= 0) {
      return false;
    }
    float max_val = -std::numeric_limits<float>::infinity();
    int max_idx = -1;
    for (int i = 0; i < n; ++i) {
      const float v = flat.at<float>(0, i);
      if (!std::isfinite(v)) {
        return false;
      }
      if (v > max_val) {
        max_val = v;
        max_idx = i;
      }
    }
    if (max_idx < 0) {
      return false;
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
      sum += std::exp(static_cast<double>(flat.at<float>(0, i)) - static_cast<double>(max_val));
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
      return false;
    }
    const double prob = 1.0 / sum;

    ArmorName mapped = ArmorName::NOT_ARMOR;
    if (!labels_.empty()) {
      if (static_cast<std::size_t>(max_idx) >= labels_.size()) {
        return false;
      }
      mapped = labels_[static_cast<std::size_t>(max_idx)];
    } else {
      const auto& labels = builtin_labels();
      if (static_cast<std::size_t>(max_idx) >= labels.size()) {
        return false;
      }
      mapped = labels[static_cast<std::size_t>(max_idx)];
    }
    name = mapped;
    confidence = static_cast<float>(prob);
    return std::isfinite(confidence);
  } catch (const cv::Exception&) {
    return false;
  }
}

}  // namespace real_vision
