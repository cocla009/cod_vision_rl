#include "vision/traditional_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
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

// Intensity-weighted sub-pixel PCA on a 1-px dilated local mask of the contour.
// Eliminates the 1-px integer quantization of cv::minAreaRect(contour) that
// causes +/-10..20 deg PnP yaw flips on near-frontal armors at 2-4 m.
bool refine_lightbar_subpixel_pca(const cv::Mat& gray_img,
                                  const std::vector<cv::Point>& contour,
                                  double binary_threshold,
                                  cv::Point2f& center_out,
                                  cv::Point2f& top_out,
                                  cv::Point2f& bottom_out) {
  if (gray_img.empty() || gray_img.type() != CV_8UC1 || contour.size() < 3) {
    return false;
  }
  const cv::Rect bbox = cv::boundingRect(contour);
  const int x0 = std::max(0, bbox.x - 1);
  const int y0 = std::max(0, bbox.y - 1);
  const int x1 = std::min(gray_img.cols, bbox.x + bbox.width + 1);
  const int y1 = std::min(gray_img.rows, bbox.y + bbox.height + 1);
  const int pw = x1 - x0;
  const int ph = y1 - y0;
  if (pw <= 0 || ph <= 0) {
    return false;
  }

  cv::Mat local_mask(ph, pw, CV_8UC1, cv::Scalar(0));
  std::vector<cv::Point> shifted;
  shifted.reserve(contour.size());
  for (const auto& pt : contour) {
    shifted.emplace_back(pt.x - x0, pt.y - y0);
  }
  const std::vector<std::vector<cv::Point>> polys = {shifted};
  cv::drawContours(local_mask, polys, 0, cv::Scalar(255), cv::FILLED);
  cv::dilate(local_mask, local_mask, cv::Mat());  // 3x3 1-px dilation

  const double w_floor = 0.5 * binary_threshold;
  double w_sum = 0.0;
  double mx = 0.0;
  double my = 0.0;
  for (int r = 0; r < ph; ++r) {
    const uint8_t* mrow = local_mask.ptr<uint8_t>(r);
    const uint8_t* grow = gray_img.ptr<uint8_t>(y0 + r);
    const double py = static_cast<double>(y0 + r);
    for (int c = 0; c < pw; ++c) {
      if (mrow[c] == 0) continue;
      const double w = static_cast<double>(grow[x0 + c]) - w_floor;
      if (w <= 0.0) continue;
      const double px = static_cast<double>(x0 + c);
      w_sum += w;
      mx += w * px;
      my += w * py;
    }
  }
  if (!(w_sum > 1e-6)) {
    return false;
  }
  const double cx = mx / w_sum;
  const double cy = my / w_sum;

  double cxx = 0.0;
  double cyy = 0.0;
  double cxy = 0.0;
  for (int r = 0; r < ph; ++r) {
    const uint8_t* mrow = local_mask.ptr<uint8_t>(r);
    const uint8_t* grow = gray_img.ptr<uint8_t>(y0 + r);
    const double dy = static_cast<double>(y0 + r) - cy;
    for (int c = 0; c < pw; ++c) {
      if (mrow[c] == 0) continue;
      const double w = static_cast<double>(grow[x0 + c]) - w_floor;
      if (w <= 0.0) continue;
      const double dx = static_cast<double>(x0 + c) - cx;
      cxx += w * dx * dx;
      cyy += w * dy * dy;
      cxy += w * dx * dy;
    }
  }
  cxx /= w_sum;
  cyy /= w_sum;
  cxy /= w_sum;

  const double tr = cxx + cyy;
  const double disc = std::sqrt(std::max(0.0, (cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy));
  const double lam_max = 0.5 * (tr + disc);
  if (!(lam_max > 1e-6) || !std::isfinite(lam_max)) {
    return false;
  }
  const double ang = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
  double vx = std::cos(ang);
  double vy = std::sin(ang);
  if (vy < 0.0) {
    vx = -vx;
    vy = -vy;
  }
  const double half_len = 0.5 * std::sqrt(12.0 * lam_max);
  if (!std::isfinite(half_len) || !(half_len > 1.0)) {
    return false;
  }

  center_out = cv::Point2f(static_cast<float>(cx), static_cast<float>(cy));
  top_out = cv::Point2f(static_cast<float>(cx - half_len * vx),
                        static_cast<float>(cy - half_len * vy));
  bottom_out = cv::Point2f(static_cast<float>(cx + half_len * vx),
                           static_cast<float>(cy + half_len * vy));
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
  const auto& tl = armor.lightbar_pts_px[0];
  const auto& tr = armor.lightbar_pts_px[1];
  const auto& br = armor.lightbar_pts_px[2];
  const auto& bl = armor.lightbar_pts_px[3];
  for (const auto& p : {tl, tr, br, bl}) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      return false;
    }
  }

  // Expand the YOLO armor corners into a full-armor ROI, matching
  // sp_vision Detector::detect(Armor&, const cv::Mat&).
  const cv::Point2f lt2b = bl - tl;
  const cv::Point2f rt2b = br - tr;
  const cv::Point2f tl1 = (tl + bl) * 0.5f - lt2b;
  const cv::Point2f bl1 = (tl + bl) * 0.5f + lt2b;
  const cv::Point2f br1 = (tr + br) * 0.5f + rt2b;
  const cv::Point2f tr1 = (tr + br) * 0.5f - rt2b;
  const cv::Point2f tl2tr = tr1 - tl1;
  const cv::Point2f bl2br = br1 - bl1;
  const cv::Point2f tl2 = (tl1 + tr) * 0.5f - 0.75f * tl2tr;
  const cv::Point2f tr2 = (tl1 + tr) * 0.5f + 0.75f * tl2tr;
  const cv::Point2f bl2 = (bl1 + br) * 0.5f - 0.75f * bl2br;
  const cv::Point2f br2 = (bl1 + br) * 0.5f + 0.75f * bl2br;
  std::vector<cv::Point> points = {tl2, tr2, br2, bl2};
  const cv::RotatedRect armor_rotaterect = cv::minAreaRect(points);
  const cv::Rect boundingBox = armor_rotaterect.boundingRect();
  if (boundingBox.x < 0 || boundingBox.y < 0 ||
      boundingBox.x + boundingBox.width > bgr3.cols ||
      boundingBox.y + boundingBox.height > bgr3.rows) {
    return false;
  }
  const cv::Mat armor_roi = bgr3(boundingBox);
  if (armor_roi.empty()) {
    return false;
  }

  // BGR2GRAY + threshold rejects the red/blue halo around RM lightbars and
  // keeps only the bright white core (aligned with sp_vision).
  cv::Mat gray_img;
  cv::cvtColor(armor_roi, gray_img, cv::COLOR_BGR2GRAY);
  cv::Mat binary_img;
  cv::threshold(gray_img, binary_img,
                static_cast<double>(config_.detector.traditional.binary_threshold),
                255.0, cv::THRESH_BINARY);
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(binary_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

  struct RefinedLightbar {
    cv::Point2f center{0.0f, 0.0f};
    cv::Point2f top{0.0f, 0.0f};
    cv::Point2f bottom{0.0f, 0.0f};
    std::size_t id = 0;
  };

  const cv::Point2f offset(static_cast<float>(boundingBox.x),
                           static_cast<float>(boundingBox.y));
  const double max_tilt_rad =
      config_.detector.traditional.lightbar_max_tilt_deg * kPi / 180.0;
  const double min_ratio = config_.detector.traditional.lightbar_min_ratio;
  const double max_ratio = config_.detector.traditional.lightbar_max_ratio;

  RefinedLightbar closest_left;
  RefinedLightbar closest_right;
  bool have_left = false;
  bool have_right = false;
  double left_distance = std::numeric_limits<double>::infinity();
  double right_distance = std::numeric_limits<double>::infinity();
  std::size_t valid_count = 0;

  for (const auto& contour : contours) {
    const cv::RotatedRect rect = cv::minAreaRect(contour);
    std::array<cv::Point2f, 4> corners;
    rect.points(corners.data());
    std::sort(corners.begin(), corners.end(),
              [](const cv::Point2f& a, const cv::Point2f& b) { return a.y < b.y; });

    cv::Point2f center = rect.center;
    cv::Point2f top = (corners[0] + corners[1]) * 0.5f;
    cv::Point2f bottom = (corners[2] + corners[3]) * 0.5f;
    cv::Point2f pca_center{};
    cv::Point2f pca_top{};
    cv::Point2f pca_bottom{};
    if (refine_lightbar_subpixel_pca(gray_img, contour,
                                     static_cast<double>(config_.detector.traditional.binary_threshold),
                                     pca_center, pca_top, pca_bottom)) {
      center = pca_center;
      top = pca_top;
      bottom = pca_bottom;
    }
    const cv::Point2f top2bottom = bottom - top;
    const float width = static_cast<float>(cv::norm(corners[0] - corners[1]));
    const float length = static_cast<float>(cv::norm(top2bottom));
    if (!(width > 1e-6f) || !(length > 4.0f) || !std::isfinite(width) ||
        !std::isfinite(length)) {
      continue;
    }
    const float ratio = length / width;
    const float angle = std::atan2(top2bottom.y, top2bottom.x);
    const float angle_error = std::abs(angle - static_cast<float>(kPi / 2.0));
    if (!(ratio > min_ratio) || !(ratio < max_ratio)) {
      continue;
    }
    if (!(static_cast<double>(angle_error) < max_tilt_rad)) {
      continue;
    }

    RefinedLightbar lightbar;
    lightbar.center = center;
    lightbar.top = top;
    lightbar.bottom = bottom;
    lightbar.id = valid_count;
    ++valid_count;

    const double left =
        static_cast<double>(cv::norm(tl - (lightbar.top + offset))) +
        static_cast<double>(cv::norm(bl - (lightbar.bottom + offset)));
    const double right =
        static_cast<double>(cv::norm(tr - (lightbar.top + offset))) +
        static_cast<double>(cv::norm(br - (lightbar.bottom + offset)));
    if (left < left_distance ||
        (left == left_distance && have_left &&
         lightbar.center.x < closest_left.center.x)) {
      left_distance = left;
      closest_left = lightbar;
      have_left = true;
    }
    if (right < right_distance ||
        (right == right_distance && have_right &&
         lightbar.center.x < closest_right.center.x)) {
      right_distance = right;
      closest_right = lightbar;
      have_right = true;
    }
  }

  if (valid_count >= 2 && have_left && have_right &&
      closest_left.id != closest_right.id &&
      left_distance + right_distance < 15.0) {
    armor.lightbar_pts_px = {closest_left.top + offset,
                             closest_right.top + offset,
                             closest_right.bottom + offset,
                             closest_left.bottom + offset};
    return true;
  }
  return false;
}

}  // namespace real_vision
