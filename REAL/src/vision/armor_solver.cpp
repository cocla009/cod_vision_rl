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

constexpr double kPi = 3.14159265358979323846;
constexpr double kArmorTiltRad = 15.0 * kPi / 180.0;
constexpr double kMinCameraDepthM = 0.20;
constexpr double kMinPositiveDepthM = 0.25;
constexpr double kMinNormalProjectionNorm = 1e-4;
constexpr double kMinLightbarHalfVectorNorm = 1e-5;
constexpr double kFrontalCosIncGate = 0.85;
constexpr double kTemporalPriorWeight = 0.35;
constexpr double kReprojTieTolPx = 0.8;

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

bool ArmorSolver::solve(Armor& armor, const Eigen::Vector3f& g_body,
                        const Eigen::Vector3d* prev_normal_hint) const {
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

  // Optional temporal-continuity hint (previous main plate horizontal normal).
  bool has_prev_normal_hint = false;
  Eigen::Vector3d prev_n_h = Eigen::Vector3d::Zero();
  if (prev_normal_hint != nullptr && finite_vec(*prev_normal_hint)) {
    const double hint_norm = prev_normal_hint->norm();
    if (std::isfinite(hint_norm) && hint_norm > 1e-6) {
      const Eigen::Vector3d hint = *prev_normal_hint / hint_norm;
      const Eigen::Vector3d hint_h = hint - hint.dot(up_body) * up_body;
      if (hint_h.norm() >= kMinNormalProjectionNorm) {
        prev_n_h = hint_h.normalized();
        has_prev_normal_hint = true;
      }
    }
  }
  Eigen::Vector3d cam_comp = Eigen::Vector3d::Zero();
  if (config_.camera_extrinsic.apply_model_cam_off_compensation) {
    cam_comp = config_.camera_extrinsic.cam_off_true_m - config_.cam_off_pivot_m;
  }
  auto cos_inc_for = [&cam_comp](const Eigen::Vector3d& p_body_candidate,
                                 const Eigen::Vector3d& n_h_candidate) -> double {
    const Eigen::Vector3d p_fed = p_body_candidate + cam_comp;
    const double p_norm = p_fed.norm();
    if (!std::isfinite(p_norm) || p_norm < 1e-6) {
      return -1.0;
    }
    return (-p_fed / p_norm).dot(n_h_candidate);
  };
  auto temporal_prior_cost = [&](const Eigen::Vector3d& n_h_candidate) -> double {
    if (!has_prev_normal_hint) {
      return 0.0;
    }
    const double dot = std::clamp(n_h_candidate.dot(prev_n_h), -1.0, 1.0);
    return kTemporalPriorWeight * (1.0 - dot);
  };

  struct Candidate {
    Eigen::Matrix3d R_body_armor = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_body = Eigen::Vector3d::Zero();
    Eigen::Vector3d n_cand_h = Eigen::Vector3d::Zero();
    double reproj_err = std::numeric_limits<double>::infinity();
    double score = std::numeric_limits<double>::infinity();
    double up_align = -1.0;
    double t_cv_z = 0.0;
    bool valid = false;
    bool n_h_valid = false;
  };

  std::vector<Candidate> candidates;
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

    // Reprojection error: sum of pixel-space L2 corner distances (same
    // metric and units as the fixed-translation yaw cost below).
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
      const double dx = static_cast<double>(intr.fx) *
                        (u - pts_norm[static_cast<std::size_t>(k)].x());
      const double dy = static_cast<double>(intr.fy) *
                        (v - pts_norm[static_cast<std::size_t>(k)].y());
      err += std::hypot(dx, dy);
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
    cand.up_align = up_align;
    cand.t_cv_z = t_cv.z();
    cand.valid = (cos_raw > 0.0);
    const Eigen::Vector3d n_h_raw = n_raw - n_raw.dot(up_body) * up_body;
    cand.n_h_valid = (n_h_raw.norm() >= kMinNormalProjectionNorm);
    if (cand.n_h_valid) {
      cand.n_cand_h = n_h_raw.normalized();
    }
    if (!cand.valid) {
      continue;
    }
    candidates.push_back(cand);
  }

  Candidate best;
  if (!candidates.empty()) {
    double min_cand_err = std::numeric_limits<double>::infinity();
    for (const auto& cand : candidates) {
      if (cand.reproj_err < min_cand_err) {
        min_cand_err = cand.reproj_err;
      }
    }
    for (auto& cand : candidates) {
      double score = cand.reproj_err + 0.02 * (1.0 - cand.up_align);
      if (has_prev_normal_hint && cand.n_h_valid &&
          (cand.reproj_err - min_cand_err) < kReprojTieTolPx) {
        const double cos_inc_c = cos_inc_for(cand.p_body, cand.n_cand_h);
        if (std::isfinite(cos_inc_c) && cos_inc_c > kFrontalCosIncGate) {
          score += temporal_prior_cost(cand.n_cand_h);
        }
      }
      cand.score = score;
      if (!best.valid || cand.score < best.score) {
        best = cand;
      }
    }
  }

  if (!best.valid) {
    clear_solution(armor);
    return false;
  }

  // 3b. Fixed-translation IMU-gravity-constrained 1-DoF yaw optimization.
  // The camera-frame translation from the best IPPE/SQPnP candidate is fixed
  // for the whole yaw scan so depth cannot trade against yaw near phi=0
  // (aligned with sp_vision Solver::optimize_yaw).
  const Eigen::Vector3d t_cv_fixed = R_pb.transpose() * best.p_body;
  if (!finite_vec(t_cv_fixed) || t_cv_fixed.z() <= kMinCameraDepthM) {
    clear_solution(armor);
    return false;
  }

  // Horizontal basis is fixed by up_body = -g; 15-degree armor tilt is kept.
  const Eigen::Vector3d ex_seed(1.0, 0.0, 0.0);
  Eigen::Vector3d e_x = ex_seed - ex_seed.dot(up_body) * up_body;
  if (e_x.norm() < 1e-6) {
    const Eigen::Vector3d ey_seed(0.0, 1.0, 0.0);
    e_x = ey_seed - ey_seed.dot(up_body) * up_body;
  }
  if (e_x.norm() < 1e-6) {
    clear_solution(armor);
    return false;
  }
  e_x.normalize();
  Eigen::Vector3d e_y = up_body.cross(e_x);
  if (e_y.norm() < 1e-6) {
    clear_solution(armor);
    return false;
  }
  e_y.normalize();

  const double cos_tilt = std::cos(kArmorTiltRad);
  const double sin_tilt = std::sin(kArmorTiltRad);
  auto eval_phi_l2 = [&](double phi) -> double {
    const Eigen::Vector3d n_h = std::cos(phi) * e_x + std::sin(phi) * e_y;
    const Eigen::Vector3d t_h_raw = up_body.cross(n_h);
    if (t_h_raw.norm() < kMinNormalProjectionNorm) {
      return std::numeric_limits<double>::infinity();
    }
    const Eigen::Vector3d right_3d = t_h_raw.normalized();
    const Eigen::Vector3d n_3d = cos_tilt * n_h + sin_tilt * up_body;
    const Eigen::Vector3d up_3d_raw = n_3d.cross(right_3d);
    if (up_3d_raw.norm() < kMinNormalProjectionNorm) {
      return std::numeric_limits<double>::infinity();
    }
    const Eigen::Vector3d up_3d = up_3d_raw.normalized();
    Eigen::Matrix3d R_body;
    R_body.col(0) = right_3d;
    R_body.col(1) = up_3d;
    R_body.col(2) = n_3d;
    const Eigen::Matrix3d R_cv = R_pb.transpose() * R_body;
    if (!finite_mat(R_body) || !finite_mat(R_cv)) {
      return std::numeric_limits<double>::infinity();
    }

    double err = 0.0;
    std::array<Eigen::Vector2d, 4> proj_px{};
    std::array<Eigen::Vector2d, 4> det_px{};
    for (std::size_t k = 0; k < 4; ++k) {
      const Eigen::Vector3d P_cv = R_cv * obj_pts[k] + t_cv_fixed;
      if (P_cv.z() <= 1e-6) {
        return std::numeric_limits<double>::infinity();
      }
      const double pu = static_cast<double>(intr.fx) * (P_cv.x() / P_cv.z());
      const double pv = static_cast<double>(intr.fy) * (P_cv.y() / P_cv.z());
      const double du = static_cast<double>(intr.fx) * pts_norm[k].x();
      const double dv = static_cast<double>(intr.fy) * pts_norm[k].y();
      proj_px[k] = Eigen::Vector2d(pu, pv);
      det_px[k] = Eigen::Vector2d(du, dv);
      err += std::hypot(pu - du, pv - dv);
    }
    // P1 SJTU-style hybrid reprojection cost: add smooth quadratic edge-orientation
    // residual 2*(1 - cos_a) ~= dtheta^2 (C-infinity at 0 so sub-degree parabolic
    // refinement stays exact) scaled by edge length.
    constexpr double kEdgeAngleWeight = 0.25;
    for (std::size_t k = 0; k < 4; ++k) {
      const std::size_t kn = (k + 1) & 3;
      const Eigen::Vector2d ep = proj_px[kn] - proj_px[k];
      const Eigen::Vector2d ed = det_px[kn] - det_px[k];
      const double np = ep.norm();
      const double nd = ed.norm();
      if (np > 1e-4 && nd > 1e-4) {
        const double cos_a = std::clamp(ep.dot(ed) / (np * nd), -1.0, 1.0);
        err += kEdgeAngleWeight * nd * (2.0 * (1.0 - cos_a));
      }
    }
    if (!std::isfinite(err)) {
      return std::numeric_limits<double>::infinity();
    }
    return err;
  };

  const Eigen::Vector3d p_init = best.p_body;
  const double phi_los = std::atan2((-p_init).dot(e_y), (-p_init).dot(e_x));
  constexpr int kScanCount = 141;
  const double scan_half = 70.0 * kPi / 180.0;
  const double scan_step = 1.0 * kPi / 180.0;
  const double phi_start = phi_los - scan_half;
  std::array<double, kScanCount> errors{};
  std::array<double, kScanCount> costs{};
  double min_error = std::numeric_limits<double>::infinity();
  for (int i = 0; i < kScanCount; ++i) {
    const double phi = phi_start + static_cast<double>(i) * scan_step;
    const double e = eval_phi_l2(phi);
    errors[static_cast<std::size_t>(i)] = e;
    if (e < min_error) {
      min_error = e;
    }
  }
  if (!std::isfinite(min_error)) {
    clear_solution(armor);
    return false;
  }
  // Temporal-continuity prior is applied only near the frontal low-
  // observability zone and only to solutions whose reprojection error is
  // within kReprojTieTolPx of the geometry-only minimum.
  const Eigen::Vector3d p_fed_scan = best.p_body + cam_comp;
  const double p_fed_scan_norm = p_fed_scan.norm();
  auto scan_cost = [&](double phi, double raw_err) -> double {
    if (!std::isfinite(raw_err)) {
      return raw_err;
    }
    if (!has_prev_normal_hint) {
      return raw_err;
    }
    if (!((raw_err - min_error) < kReprojTieTolPx)) {
      return raw_err;
    }
    if (!std::isfinite(p_fed_scan_norm) || p_fed_scan_norm < 1e-6) {
      return raw_err;
    }
    const Eigen::Vector3d n_h = std::cos(phi) * e_x + std::sin(phi) * e_y;
    const double cos_inc_phi = (-p_fed_scan / p_fed_scan_norm).dot(n_h);
    if (!std::isfinite(cos_inc_phi) || cos_inc_phi <= kFrontalCosIncGate) {
      return raw_err;
    }
    const double dot = std::clamp(n_h.dot(prev_n_h), -1.0, 1.0);
    return raw_err + kTemporalPriorWeight * (1.0 - dot);
  };
  int best_i = -1;
  double min_cost = std::numeric_limits<double>::infinity();
  for (int i = 0; i < kScanCount; ++i) {
    const double phi = phi_start + static_cast<double>(i) * scan_step;
    const double c = scan_cost(phi, errors[static_cast<std::size_t>(i)]);
    costs[static_cast<std::size_t>(i)] = c;
    if (c < min_cost) {
      min_cost = c;
      best_i = i;
    }
  }
  if (best_i < 0 || !std::isfinite(min_cost)) {
    clear_solution(armor);
    return false;
  }

  double phi_opt = phi_start + static_cast<double>(best_i) * scan_step;
  if (best_i > 0 && best_i < kScanCount - 1) {
    const double em = costs[static_cast<std::size_t>(best_i - 1)];
    const double e0 = costs[static_cast<std::size_t>(best_i)];
    const double ep = costs[static_cast<std::size_t>(best_i + 1)];
    const double denom = 2.0 * (em - 2.0 * e0 + ep);
    if (std::isfinite(em) && std::isfinite(e0) && std::isfinite(ep) &&
        std::isfinite(denom) && denom > 1e-12) {
      const double delta = std::clamp((em - ep) / denom, -0.5, 0.5);
      const double phi_sub =
          phi_start + (static_cast<double>(best_i) + delta) * scan_step;
      const double e_sub = scan_cost(phi_sub, eval_phi_l2(phi_sub));
      if (std::isfinite(e_sub) && e_sub < e0) {
        phi_opt = phi_sub;
      }
    }
  }

  Eigen::Vector3d n_body_opt =
      std::cos(phi_opt) * e_x + std::sin(phi_opt) * e_y;
  if (!finite_vec(n_body_opt) || n_body_opt.norm() < kMinNormalProjectionNorm) {
    clear_solution(armor);
    return false;
  }
  n_body_opt.normalize();
  Eigen::Vector3d t_body_vec = up_body.cross(n_body_opt);
  if (t_body_vec.norm() < kMinNormalProjectionNorm) {
    clear_solution(armor);
    return false;
  }
  t_body_vec.normalize();

  // 3c. Default to the translation of the best candidate; if another valid
  // IPPE/SQPnP candidate has a horizontal normal closer to n_body with close
  // reprojection error and depth, prefer its p_body.
  const double max_mirror_angle = 20.0 * kPi / 180.0;
  const double depth_tol = 0.20 * std::max(t_cv_fixed.z(), 1.0);
  std::vector<const Candidate*> eligible_candidates;
  double min_eligible_err = std::numeric_limits<double>::infinity();
  for (const auto& cand : candidates) {
    if (!cand.valid || !cand.n_h_valid || cand.up_align <= 0.0) {
      continue;
    }
    const double dot = std::clamp(cand.n_cand_h.dot(n_body_opt), -1.0, 1.0);
    const double angle = std::acos(dot);
    if (!std::isfinite(angle) || angle > max_mirror_angle) {
      continue;
    }
    if (std::abs(cand.t_cv_z - t_cv_fixed.z()) > depth_tol) {
      continue;
    }
    eligible_candidates.push_back(&cand);
    if (cand.reproj_err < min_eligible_err) {
      min_eligible_err = cand.reproj_err;
    }
  }
  const Candidate* chosen = nullptr;
  double chosen_score = std::numeric_limits<double>::infinity();
  for (const Candidate* cp : eligible_candidates) {
    const Candidate& cand = *cp;
    const double dot = std::clamp(cand.n_cand_h.dot(n_body_opt), -1.0, 1.0);
    double score = cand.reproj_err + 0.02 * (1.0 - dot);
    if (has_prev_normal_hint &&
        (cand.reproj_err - min_eligible_err) < kReprojTieTolPx) {
      const double cos_inc_c = cos_inc_for(cand.p_body, cand.n_cand_h);
      if (std::isfinite(cos_inc_c) && cos_inc_c > kFrontalCosIncGate) {
        score += temporal_prior_cost(cand.n_cand_h);
      }
    }
    if (score < chosen_score) {
      chosen_score = score;
      chosen = &cand;
    }
  }
  Eigen::Vector3d p_body = best.p_body;
  if (chosen != nullptr) {
    p_body = chosen->p_body;
  }
  if (!finite_vec(p_body)) {
    clear_solution(armor);
    return false;
  }
  const Eigen::Vector3d n_body = n_body_opt;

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
