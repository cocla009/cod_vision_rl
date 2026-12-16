#pragma once

#include <array>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

#include "common/types.hpp"

namespace real_vision {

using real_aim::ArmorName;
using real_aim::ArmorType;
using real_aim::Color;

struct Lightbar {
  Color color = Color::EXTINGUISH;
  cv::Point2f center{0.0f, 0.0f};
  cv::Point2f top{0.0f, 0.0f};
  cv::Point2f bottom{0.0f, 0.0f};
  float length = 0.0f;
  float width = 0.0f;
  float ratio = 0.0f;
  float tilt_angle_rad = 0.0f;  // signed angle of long axis from image vertical
  cv::RotatedRect rect{};
};

struct Armor {
  Color color = Color::EXTINGUISH;
  ArmorType type = ArmorType::SMALL;
  ArmorName name = ArmorName::NOT_ARMOR;
  float confidence = 0.0f;

  // Four lightbar endpoints in clockwise order: 0=TL, 1=TR, 2=BR, 3=BL
  std::array<cv::Point2f, 4> lightbar_pts_px{};

  // Filled by ArmorSolver (pitch_link body frame: +X fwd, +Y left, +Z up)
  std::array<float, 8> corners_norm{};
  Eigen::Vector3f p_body_m = Eigen::Vector3f::Zero();
  Eigen::Vector3f n_body = Eigen::Vector3f::Zero();
  Eigen::Vector3f t_body = Eigen::Vector3f::Zero();
  float cos_inc = -1.0f;
  float center_dist_sq_px = 0.0f;
  bool pnp_valid = false;
};

}  // namespace real_vision
