#include "vision/armor_solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

namespace real_vision {
namespace {

using real_aim::CameraDistortion;
using real_aim::CameraIntrinsics;
using real_aim::VisionConfig;

constexpr double kMinCameraDepthM = 0.20;
constexpr double kMinPositiveDepthM = 0.25;
constexpr double kMinNormalProjectionNorm = 1e-4;
constexpr double kMinLightbarHalfVectorNorm = 1e-5;

bool all_finite(const std::array<cv::Point2f, 4>& pts) {
  for (const auto& p : pts) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      return false;
    }
  }
  return true;
}

bool finite_vec(const Eigen::Vector3d& v) {
  return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

bool finite_mat(const Eigen::Matrix3d& m) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(m(r, c))) {
        return false;
      }
    }
  }
  return true;
}

void clear_solution(Armor& armor) {
  armor.corners_norm.fill(0.0f);
  armor.p_body_m.setZero();
  armor.n_body.setZero();
  armor.t_body.setZero();
  armor.cos_inc = -1.0f;
  armor.center_dist_sq_px = 0.0f;
  armor.pnp_valid = false;
}

}  // namespace

ArmorSolver::ArmorSolver(const VisionConfig& config) : config_(config) {}

bool ArmorSolver::solve(Armor& armor, const Eigen::Vector3f& g_body) const {
  if (!all_finite(armor.lightbar_pts_px)) {
    clear_solution(armor);
    return false;
  }

  const CameraIntrinsics& intr = config_.camera.intrinsics;
  const CameraDistortion& dist = config_.camera.distortion;

  // 1. Single undistortion: pixels -> normalized image coordinates (OpenCV convention)
  std::array<Eigen::Vector2d, 4> pts_norm{};
  if (config_.camera.undistort_before_obs) {
    try {
      std::vector<cv::Point2f> src;
      src.reserve(4);
      for (const auto& p : armor.lightbar_pts_px) {
        src.emplace_back(p.x, p.y);
      }
      const cv::Mat K = (cv::Mat_<double>(3, 3) << intr.fx, 0.0, intr.cx,
                         0.0, intr.fy, intr.cy,
                         0.0, 0.0, 1.0);
      const cv::Mat D = (cv::Mat_<double>(1, 5) << dist.k1, dist.k2, dist.p1, dist.p2, dist.k3);
      std::vector<cv::Point2f> dst;
      cv::undistortPoints(src, dst, K, D);
      if (dst.size() != 4) {
        clear_solution(armor);
        return false;
      }
      for (int i = 0; i < 4; ++i) {
        pts_norm[static_cast<std::size_t>(i)] =
            Eigen::Vector2d(static_cast<double>(dst[static_cast<std::size_t>(i)].x),
                            static_cast<double>(dst[static_cast<std::size_t>(i)].y));
      }
    } catch (const cv::Exception&) {
      clear_solution(armor);
      return false;
    }
  } else {
    for (std::size_t i = 0; i < 4; ++i) {
      const auto& p = armor.lightbar_pts_px[i];
      pts_norm[i] = Eigen::Vector2d((static_cast<double>(p.x) - intr.cx) / intr.fx,
                                    (static_cast<double>(p.y) - intr.cy) / intr.fy);
    }
  }
  for (const auto& p : pts_norm) {
    if (!std::isfinite(p.x()) || !std::isfinite(p.y())) {
      clear_solution(armor);
      return false;
    }
  }

  // 2. Extrapolate lightbar endpoints (height ~55 mm) to full armor corners
  const double full_height = config_.armor_height(armor.type);
  const double lightbar_height = config_.lightbar_height(armor.type);
  std::array<Eigen::Vector2d, 4> corners_norm{};
  if (config_.camera.extrapolate_lightbar_to_full_armor) {
    if (!(lightbar_height > 0.0)) {
      clear_solution(armor);
      return false;
    }
    const double scale = full_height / lightbar_height;
    const Eigen::Vector2d p_tl = pts_norm[0];
    const Eigen::Vector2d p_tr = pts_norm[1];
    const Eigen::Vector2d p_br = pts_norm[2];
    const Eigen::Vector2d p_bl = pts_norm[3];
    const Eigen::Vector2d mL = 0.5 * (p_tl + p_bl);
    const Eigen::Vector2d dL = 0.5 * (p_tl - p_bl);
    const Eigen::Vector2d mR = 0.5 * (p_tr + p_br);
    const Eigen::Vector2d dR = 0.5 * (p_tr - p_br);
    if (dL.norm() < kMinLightbarHalfVectorNorm || dR.norm() < kMinLightbarHalfVectorNorm) {
      clear_solution(armor);
      return false;
    }
    corners_norm[0] = mL + scale * dL;
    corners_norm[1] = mR + scale * dR;
    corners_norm[2] = mR - scale * dR;
    corners_norm[3] = mL - scale * dL;
  } else {
    corners_norm = pts_norm;
  }
  for (std::size_t i = 0; i < 4; ++i) {
    if (!std::isfinite(corners_norm[i].x()) || !std::isfinite(corners_norm[i].y())) {
      clear_solution(armor);
      return false;
    }
    armor.corners_norm[2 * i] = static_cast<float>(corners_norm[i].x());
    armor.corners_norm[2 * i + 1] = static_cast<float>(corners_norm[i].y());
  }

  // 3. IPPE PnP on the UN-EXTRAPOLATED lightbar points with K = I (already normalized)
  const double half_w = config_.armor_width(armor.type) * 0.5;
  const double half_h = lightbar_height * 0.5;
  const std::array<Eigen::Vector3d, 4> obj_pts = {
      Eigen::Vector3d(-half_w, half_h, 0.0),   // TL
      Eigen::Vector3d(half_w, half_h, 0.0),    // TR
      Eigen::Vector3d(half_w, -half_h, 0.0),   // BR
      Eigen::Vector3d(-half_w, -half_h, 0.0),  // BL
  };
  std::vector<cv::Point3d> obj_cv;
  obj_cv.reserve(4);
  for (const auto& p : obj_pts) {
    obj_cv.emplace_back(p.x(), p.y(), p.z());
  }
  std::vector<cv::Point2d> img_cv;
  img_cv.reserve(4);
  for (const auto& p : pts_norm) {
    img_cv.emplace_back(p.x(), p.y());
  }

  std::vector<cv::Mat> rvecs;
  std::vector<cv::Mat> tvecs;
  {
    const cv::Mat K_eye = cv::Mat::eye(3, 3, CV_64F);
    const cv::Mat empty_dist;
    auto collect_solutions = [&](cv::SolvePnPMethod flags) {
      try {
        std::vector<cv::Mat> rv;
        std::vector<cv::Mat> tv;
        const int n_sol = cv::solvePnPGeneric(obj_cv, img_cv, K_eye, empty_dist, rv, tv, false, flags);
        if (n_sol > 0) {
          for (std::size_t k = 0; k < rv.size() && k < tv.size(); ++k) {
            rvecs.push_back(rv[k]);
            tvecs.push_back(tv[k]);
          }
        }
      } catch (const cv::Exception&) {
        // Solver unavailable / failed on this geometry; other candidates remain.
      }
    };
    // Primary planar solver required by the design doc (returns 2 IPPE solutions),
    // supplemented with SQPnP (accurate global optimum) to robustly resolve the
    // planar twin-pose ambiguity / numerical bias of IPPE on off-axis targets.
    collect_solutions(cv::SOLVEPNP_IPPE);
    collect_solutions(cv::SOLVEPNP_SQPNP);
    if (rvecs.empty() || tvecs.empty()) {
      clear_solution(armor);
      return false;
    }
  }

  const Eigen::Matrix3d R_pb = config_.camera_extrinsic.R_pitch_from_camera;
  if (!finite_mat(R_pb)) {
    clear_solution(armor);
    return false;
  }

  Eigen::Vector3d g = g_body.cast<double>();
  if (!finite_vec(g)) {
    clear_solution(armor);
    return false;
  }
  if (g.norm() < 1e-6) {
    g = Eigen::Vector3d(0.0, 0.0, -1.0);
  }
  const Eigen::Vector3d up_body = (-g).normalized();

  struct Candidate {
    Eigen::Matrix3d R_body_armor = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_body = Eigen::Vector3d::Zero();
    double reproj_err = std::numeric_limits<double>::infinity();
    double score = std::numeric_limits<double>::infinity();
    bool valid = false;
  };

  Candidate best;
  const std::size_t n_cand = std::min(rvecs.size(), tvecs.size());
  for (std::size_t i = 0; i < n_cand; ++i) {
    if (rvecs[i].empty() || tvecs[i].empty()) {
      continue;
    }
    cv::Mat Rcv_mat;
    try {
      cv::Rodrigues(rvecs[i], Rcv_mat);
    } catch (const cv::Exception&) {
      continue;
    }
    if (Rcv_mat.rows != 3 || Rcv_mat.cols != 3 || tvecs[i].total() < 3) {
      continue;
    }
    Eigen::Matrix3d R_cv_armor;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        R_cv_armor(r, c) = Rcv_mat.at<double>(r, c);
      }
    }
    Eigen::Vector3d t_cv;
    const cv::Mat t_flat = tvecs[i].reshape(1, 1);
    for (int k = 0; k < 3; ++k) {
      t_cv[k] = t_flat.at<double>(0, k);
    }
    if (!finite_mat(R_cv_armor) || !finite_vec(t_cv)) {
      continue;
    }
    if (t_cv.z() <= kMinCameraDepthM) {
      continue;
    }
    const Eigen::Matrix3d R_body_armor = R_pb * R_cv_armor;
    const Eigen::Vector3d p_body = R_pb * t_cv;
    if (!finite_vec(p_body)) {
      continue;
    }

    // Reprojection error in normalized image coordinates
    double err = 0.0;
    bool reproj_ok = true;
    for (int k = 0; k < 4; ++k) {
      const Eigen::Vector3d P_cv = R_cv_armor * obj_pts[static_cast<std::size_t>(k)] + t_cv;
      if (P_cv.z() <= 1e-6) {
        reproj_ok = false;
        break;
      }
      const double u = P_cv.x() / P_cv.z();
      const double v = P_cv.y() / P_cv.z();
      const double du = u - pts_norm[static_cast<std::size_t>(k)].x();
      const double dv = v - pts_norm[static_cast<std::size_t>(k)].y();
      err += du * du + dv * dv;
    }
    if (!reproj_ok || !std::isfinite(err)) {
      continue;
    }

    // Prefer solutions with outward normal facing the camera and plate-up
    // axis consistent with world-up (breaks planar PnP twin-pose ambiguity).
    Eigen::Vector3d n_raw = R_body_armor.col(2);
    Eigen::Vector3d up_plate = R_body_armor.col(1);
    if (!finite_vec(n_raw) || n_raw.norm() < 1e-6 || !finite_vec(up_plate) ||
        up_plate.norm() < 1e-6) {
      continue;
    }
    n_raw.normalize();
    up_plate.normalize();
    const Eigen::Vector3d p_dir = p_body.normalized();
    if (n_raw.dot(-p_dir) < 0.0) {
      n_raw = -n_raw;
    }
    const double cos_raw = (-p_dir).dot(n_raw);
    const double up_align = up_plate.dot(up_body);

    Candidate cand;
    cand.R_body_armor = R_body_armor;
    cand.p_body = p_body;
    cand.reproj_err = err;
    cand.score = err + 0.02 * (1.0 - up_align);
    cand.valid = (cos_raw > 0.0);
    if (!cand.valid) {
      continue;
    }
    if (!best.valid || cand.score < best.score) {
      best = cand;
    }
  }

  if (!best.valid) {
    clear_solution(armor);
    return false;
  }

  // 4. Transform to pitch_link body frame, remove armor 15-deg tilt by horizontal projection
  Eigen::Vector3d n_raw = best.R_body_armor.col(2);
  if (!finite_vec(n_raw) || n_raw.norm() < 1e-6) {
    clear_solution(armor);
    return false;
  }
  n_raw.normalize();
  const Eigen::Vector3d p_body = best.p_body;
  if (n_raw.dot(-p_body) < 0.0) {
    n_raw = -n_raw;
  }

  Eigen::Vector3d n_proj = n_raw - n_raw.dot(up_body) * up_body;
  if (n_proj.norm() < kMinNormalProjectionNorm) {
    clear_solution(armor);
    return false;
  }
  const Eigen::Vector3d n_body = n_proj.normalized();
  Eigen::Vector3d t_body_vec = up_body.cross(n_body);
  if (t_body_vec.norm() < kMinNormalProjectionNorm) {
    clear_solution(armor);
    return false;
  }
  t_body_vec.normalize();

  // 5. Optional cam_off difference pre-compensation + visibility gate
  Eigen::Vector3d p_fed = p_body;
  if (config_.camera_extrinsic.apply_model_cam_off_compensation) {
    p_fed += (config_.camera_extrinsic.cam_off_true_m - config_.cam_off_pivot_m);
  }
  if (!finite_vec(p_fed) || p_fed.norm() < 1e-6) {
    clear_solution(armor);
    return false;
  }
  if (p_fed.x() < kMinPositiveDepthM) {
    clear_solution(armor);
    return false;
  }
  const double cos_inc = (-p_fed.normalized()).dot(n_body);
  if (!std::isfinite(cos_inc) || cos_inc < config_.armor_geometry.visibility_cos_inc_min) {
    clear_solution(armor);
    return false;
  }

  // 6. Center distance to principal point (tie-break for cos_inc ordering)
  double mean_x = 0.0;
  double mean_y = 0.0;
  for (const auto& p : armor.lightbar_pts_px) {
    mean_x += static_cast<double>(p.x);
    mean_y += static_cast<double>(p.y);
  }
  mean_x *= 0.25;
  mean_y *= 0.25;
  const double dx = mean_x - intr.cx;
  const double dy = mean_y - intr.cy;
  const double center_dist_sq = dx * dx + dy * dy;
  if (!std::isfinite(center_dist_sq)) {
    clear_solution(armor);
    return false;
  }

  armor.p_body_m = p_fed.cast<float>();
  armor.n_body = n_body.cast<float>();
  armor.t_body = t_body_vec.cast<float>();
  armor.cos_inc = static_cast<float>(cos_inc);
  armor.center_dist_sq_px = static_cast<float>(center_dist_sq);
  armor.pnp_valid = true;
  return true;
}

}  // namespace real_vision
