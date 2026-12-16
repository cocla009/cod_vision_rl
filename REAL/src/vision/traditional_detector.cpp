#include "vision/traditional_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace real_vision {
namespace {

constexpr double kPi = 3.14159265358979323846;

cv::Mat ensure_bgr3(const cv::Mat& img) {
  if (img.empty()) {
    return {};
  }
  cv::Mat out;
  if (img.channels() == 3 && img.depth() == CV_8U) {
    return img;
  }
  if (img.channels() == 4) {
    cv::cvtColor(img, out, cv::COLOR_BGRA2BGR);
  } else if (img.channels() == 1) {
    cv::cvtColor(img, out, cv::COLOR_GRAY2BGR);
  }
  return out;
}

bool endpoints_from_rect(const cv::RotatedRect& rect, cv::Point2f& top, cv::Point2f& bottom,
                         float& length_out, float& width_out) {
  cv::Point2f box[4];
  rect.points(box);
  double best_len = 0.0;
  cv::Point2f best_vec(0.0f, 0.0f);
  for (int i = 0; i < 4; ++i) {
    cv::Point2f v = box[(i + 1) % 4] - box[i];
    const double len = std::hypot(static_cast<double>(v.x), static_cast<double>(v.y));
    if (len > best_len) {
      best_len = len;
      best_vec = v;
    }
  }
  if (best_len < 1e-3) {
    return false;
  }
  if (best_vec.y < 0.0f) {
    best_vec = -best_vec;
  }
  const cv::Point2f unit(best_vec.x / static_cast<float>(best_len),
                         best_vec.y / static_cast<float>(best_len));
  const cv::Point2f center = rect.center;
  top = center - unit * static_cast<float>(best_len * 0.5);
  bottom = center + unit * static_cast<float>(best_len * 0.5);
  length_out = static_cast<float>(best_len);
  width_out = static_cast<float>(std::max(1e-3f, std::min(rect.size.width, rect.size.height)));
  return true;
}

}  // namespace

TraditionalDetector::TraditionalDetector(const VisionConfig& config) : config_(config) {
  classifier_.load(config_.resolve_path(config_.detector.traditional.classifier_model_path),
                   config_.detector.traditional.classifier_labels);
}

bool TraditionalDetector::extract_lightbars(const cv::Mat& bgr3, std::vector<Lightbar>& bars) const {
  bars.clear();
  if (bgr3.empty() || bgr3.type() != CV_8UC3) {
    return false;
  }
  // Red/blue RM lightbars often have low luminance; threshold on max(B, R) so
  // saturated lightbars remain detectable (color is decided per contour below).
  std::array<cv::Mat, 3> channels;
  cv::split(bgr3, channels.data());
  cv::Mat brightness;
  cv::max(channels[0], channels[2], brightness);
  cv::Mat binary;
  cv::threshold(brightness, binary, static_cast<double>(config_.detector.traditional.binary_threshold), 255.0,
                cv::THRESH_BINARY);

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(binary, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

  const double max_tilt_rad = config_.detector.traditional.lightbar_max_tilt_deg * kPi / 180.0;
  for (std::size_t idx = 0; idx < contours.size(); ++idx) {
    const auto& contour = contours[idx];
    if (contour.size() < 4 || cv::contourArea(contour) < 4.0) {
      continue;
    }
    const cv::RotatedRect rect = cv::minAreaRect(contour);
    const float side_a = rect.size.width;
    const float side_b = rect.size.height;
    const float length = std::max(side_a, side_b);
    const float width = std::min(side_a, side_b);
    if (length <= 1.0f || width <= 1e-3f) {
      continue;
    }
    const float ratio = length / width;
    if (ratio < static_cast<float>(config_.detector.traditional.lightbar_min_ratio) ||
        ratio > static_cast<float>(config_.detector.traditional.lightbar_max_ratio)) {
      continue;
    }

    cv::Point2f top;
    cv::Point2f bottom;
    float measured_len = 0.0f;
    float measured_width = 0.0f;
    if (!endpoints_from_rect(rect, top, bottom, measured_len, measured_width)) {
      continue;
    }
    const float dx = bottom.x - top.x;
    const float dy = bottom.y - top.y;
    if (dy <= 1e-3f) {
      continue;
    }
    const float tilt = std::atan2(dx, dy);  // signed angle from image vertical (0 = vertical)
    if (std::abs(tilt) > max_tilt_rad) {
      continue;
    }

    // Color estimate from mean BGR inside the contour
    cv::Mat mask = cv::Mat::zeros(bgr3.size(), CV_8U);
    cv::drawContours(mask, contours, static_cast<int>(idx), cv::Scalar(255), cv::FILLED);
    const cv::Scalar mean_bgr = cv::mean(bgr3, mask);
    const float mean_b = static_cast<float>(mean_bgr[0]);
    const float mean_r = static_cast<float>(mean_bgr[2]);
    Color color = Color::EXTINGUISH;
    if (std::max(mean_b, mean_r) >= 35.0f) {
      color = (mean_r >= mean_b) ? Color::RED : Color::BLUE;
    }

    Lightbar bar;
    bar.color = color;
    bar.center = rect.center;
    bar.top = top;
    bar.bottom = bottom;
    bar.length = measured_len;
    bar.width = measured_width;
    bar.ratio = measured_len / measured_width;
    bar.tilt_angle_rad = tilt;
    bar.rect = rect;
    bars.push_back(bar);
  }
  return !bars.empty();
}

std::vector<Armor> TraditionalDetector::detect(const cv::Mat& bgr) const {
  std::vector<Armor> armors;
  const cv::Mat bgr3 = ensure_bgr3(bgr);
  if (bgr3.empty()) {
    return armors;
  }
  std::vector<Lightbar> bars;
  if (!extract_lightbars(bgr3, bars)) {
    return armors;
  }

  struct PairCand {
    std::size_t i = 0;
    std::size_t j = 0;
    double cost = 0.0;
  };
  std::vector<PairCand> cands;
  const double max_angle_diff = 20.0 * kPi / 180.0;
  for (std::size_t i = 0; i < bars.size(); ++i) {
    for (std::size_t j = i + 1; j < bars.size(); ++j) {
      const Lightbar& a = bars[i];
      const Lightbar& b = bars[j];
      if (a.color == Color::EXTINGUISH || b.color == Color::EXTINGUISH || a.color != b.color) {
        continue;
      }
      const float len_min = std::min(a.length, b.length);
      const float len_max = std::max(a.length, b.length);
      if (len_min / std::max(len_max, 1e-3f) < 0.60f) {
        continue;
      }
      if (std::abs(a.tilt_angle_rad - b.tilt_angle_rad) > max_angle_diff) {
        continue;
      }
      const Lightbar* left = &a;
      const Lightbar* right = &b;
      if (left->center.x > right->center.x) {
        std::swap(left, right);
      }
      const float dx = right->center.x - left->center.x;
      if (dx <= 1e-3f) {
        continue;
      }
      const float avg_len = 0.5f * (left->length + right->length);
      const float armor_ratio = dx / std::max(avg_len, 1e-3f);
      if (armor_ratio < 1.2f || armor_ratio > 6.0f) {
        continue;
      }
      const float dy = std::abs(right->center.y - left->center.y);
      if (dy > 1.5f * avg_len) {
        continue;
      }
      // Occlusion check: reject if a third same-color lightbar lies between the pair.
      bool occluded = false;
      const float mid_y = 0.5f * (left->center.y + right->center.y);
      for (std::size_t k = 0; k < bars.size(); ++k) {
        if (k == i || k == j) {
          continue;
        }
        const Lightbar& c = bars[k];
        if (c.color != a.color || c.color == Color::EXTINGUISH) {
          continue;
        }
        if (c.center.x > left->center.x + 1.0f && c.center.x < right->center.x - 1.0f &&
            std::abs(c.center.y - mid_y) < 1.5f * avg_len) {
          occluded = true;
          break;
        }
      }
      if (occluded) {
        continue;
      }
      PairCand cand;
      cand.i = i;
      cand.j = j;
      cand.cost = static_cast<double>(std::abs(a.tilt_angle_rad - b.tilt_angle_rad)) +
                  0.1 * std::abs(static_cast<double>(armor_ratio) - 2.45);
      cands.push_back(cand);
    }
  }
  std::sort(cands.begin(), cands.end(), [](const PairCand& lhs, const PairCand& rhs) {
    return lhs.cost < rhs.cost;
  });

  std::vector<bool> used(bars.size(), false);
  for (const auto& cand : cands) {
    if (used[cand.i] || used[cand.j]) {
      continue;
    }
    used[cand.i] = true;
    used[cand.j] = true;
    const Lightbar& a = bars[cand.i];
    const Lightbar& b = bars[cand.j];
    const Lightbar* left = &a;
    const Lightbar* right = &b;
    if (left->center.x > right->center.x) {
      std::swap(left, right);
    }
    Armor armor;
    armor.color = left->color;
    armor.confidence = 0.5f;
    armor.lightbar_pts_px = {left->top, right->top, right->bottom, left->bottom};
    const float dx = right->center.x - left->center.x;
    const float avg_len = 0.5f * (left->length + right->length);
    const float armor_ratio = dx / std::max(avg_len, 1e-3f);
    armor.type = (armor_ratio > 3.2f) ? ArmorType::BIG : ArmorType::SMALL;
    armor.name = ArmorName::NOT_ARMOR;

    if (classifier_.is_loaded()) {
      std::vector<cv::Point2f> pts(armor.lightbar_pts_px.begin(), armor.lightbar_pts_px.end());
      cv::Rect bbox = cv::boundingRect(pts);
      bbox &= cv::Rect(0, 0, bgr3.cols, bgr3.rows);
      if (bbox.width > 4 && bbox.height > 4) {
        ArmorName name = ArmorName::NOT_ARMOR;
        float conf = 0.0f;
        if (classifier_.classify(bgr3(bbox), name, conf) &&
            conf >= static_cast<float>(config_.detector.traditional.classifier_confidence_min)) {
          armor.name = name;
          armor.confidence = conf;
          if (name == ArmorName::ONE) {
            armor.type = ArmorType::BIG;
          }
        }
      }
    }
    armors.push_back(armor);
  }
  return armors;
}

bool TraditionalDetector::refine_armor_corners(Armor& armor, const cv::Mat& bgr) const {
  const cv::Mat bgr3 = ensure_bgr3(bgr);
  if (bgr3.empty()) {
    return false;
  }
  auto refine_pair = [&](const cv::Point2f& top_in, const cv::Point2f& bottom_in,
                         cv::Point2f& top_out, cv::Point2f& bottom_out) -> bool {
    std::vector<cv::Point2f> pts = {top_in, bottom_in};
    cv::Rect roi = cv::boundingRect(pts);
    const int margin = 6;
    roi.x -= margin;
    roi.y -= margin;
    roi.width += 2 * margin;
    roi.height += 2 * margin;
    roi &= cv::Rect(0, 0, bgr3.cols, bgr3.rows);
    if (roi.width < 4 || roi.height < 4) {
      return false;
    }
    const cv::Mat roi_bgr = bgr3(roi);
    std::array<cv::Mat, 3> ch;
    cv::split(roi_bgr, ch.data());
    cv::Mat brightness;
    cv::max(ch[0], ch[2], brightness);
    cv::Mat binary;
    cv::threshold(brightness, binary, static_cast<double>(config_.detector.traditional.binary_threshold), 255.0,
                  cv::THRESH_BINARY);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
      return false;
    }
    auto best_it = std::max_element(contours.begin(), contours.end(), [](const auto& lhs, const auto& rhs) {
      return cv::contourArea(lhs) < cv::contourArea(rhs);
    });
    if (best_it->size() < 4 || cv::contourArea(*best_it) < 4.0) {
      return false;
    }
    const cv::RotatedRect rect = cv::minAreaRect(*best_it);
    cv::Point2f top;
    cv::Point2f bottom;
    float length = 0.0f;
    float width = 0.0f;
    if (!endpoints_from_rect(rect, top, bottom, length, width)) {
      return false;
    }
    if (length <= width) {
      return false;
    }
    const cv::Point2f offset(static_cast<float>(roi.x), static_cast<float>(roi.y));
    top_out = top + offset;
    bottom_out = bottom + offset;
    return std::isfinite(top_out.x) && std::isfinite(top_out.y) && std::isfinite(bottom_out.x) &&
           std::isfinite(bottom_out.y);
  };

  cv::Point2f tl;
  cv::Point2f bl;
  cv::Point2f tr;
  cv::Point2f br;
  if (!refine_pair(armor.lightbar_pts_px[0], armor.lightbar_pts_px[3], tl, bl)) {
    return false;
  }
  if (!refine_pair(armor.lightbar_pts_px[1], armor.lightbar_pts_px[2], tr, br)) {
    return false;
  }
  armor.lightbar_pts_px = {tl, tr, br, bl};
  return true;
}

}  // namespace real_vision
