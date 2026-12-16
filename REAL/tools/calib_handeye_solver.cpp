#include "calib_handeye_solver.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/SVD>

namespace real_tools {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d s;
  s << 0.0, -v.z(), v.y(),
       v.z(), 0.0, -v.x(),
       -v.y(), v.x(), 0.0;
  return s;
}

Eigen::Matrix3d exp_so3(const Eigen::Vector3d& w) {
  const double theta = w.norm();
  if (theta < 1e-12) {
    return (Eigen::Matrix3d::Identity() + skew(w)).eval();
  }
  const Eigen::Matrix3d K = skew(w / theta);
  return Eigen::Matrix3d::Identity() + std::sin(theta) * K +
         (1.0 - std::cos(theta)) * (K * K);
}

Eigen::Vector3d log_so3(const Eigen::Matrix3d& R) {
  const double cos_theta =
      std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
  const double theta = std::acos(cos_theta);
  const Eigen::Vector3d vee(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0),
                            R(1, 0) - R(0, 1));
  if (theta < 1e-8) {
    return 0.5 * vee;
  }
  if (theta < 1e-5) {
    const double k = 0.5 * (1.0 + theta * theta / 6.0);
    return k * vee;
  }
  if (kPi - theta < 1e-4) {
    Eigen::AngleAxisd aa(R);
    return aa.angle() * aa.axis();
  }
  const double k = theta / (2.0 * std::sin(theta));
  return k * vee;
}

Eigen::Matrix3d project_so3(const Eigen::Matrix3d& R) {
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::Matrix3d U = svd.matrixU();
  const Eigen::Matrix3d V = svd.matrixV();
  Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
  D(2, 2) = ((U * V.transpose()).determinant() < 0.0) ? -1.0 : 1.0;
  return U * D * V.transpose();
}

Eigen::Matrix3d karcher_mean(const std::vector<Eigen::Matrix3d>& rotations,
                             const Eigen::Matrix3d& initial) {
  if (rotations.empty()) return project_so3(initial);
  Eigen::Matrix3d mean = project_so3(initial);
  const double inv_n = 1.0 / static_cast<double>(rotations.size());
  for (int iter = 0; iter < 50; ++iter) {
    Eigen::Vector3d delta = Eigen::Vector3d::Zero();
    for (const auto& R : rotations) {
      delta += log_so3(mean.transpose() * R);
    }
    delta *= inv_n;
    if (delta.norm() < 1e-12) break;
    mean = project_so3(mean * exp_so3(delta));
  }
  return mean;
}

struct EvalResult {
  Eigen::Matrix3d Wbar = Eigen::Matrix3d::Identity();
  std::vector<double> err_deg;
  double rms_deg = 0.0;
  double max_deg = 0.0;
};

EvalResult evaluate(const std::vector<HandEyeSample>& samples,
                    const Eigen::Matrix3d& X) {
  const std::size_t n = samples.size();
  std::vector<Eigen::Matrix3d> W(n);
  for (std::size_t i = 0; i < n; ++i) {
    W[i] = samples[i].R_world_from_pitch * X * samples[i].R_cam_from_board;
  }
  EvalResult out;
  out.Wbar = karcher_mean(W, W.empty() ? Eigen::Matrix3d::Identity() : W[0]);
  out.err_deg.resize(n);
  double sum_sq = 0.0;
  double max_deg = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double err_rad = log_so3(out.Wbar.transpose() * W[i]).norm();
    const double err_deg = err_rad * kRadToDeg;
    out.err_deg[i] = err_deg;
    sum_sq += err_deg * err_deg;
    if (err_deg > max_deg) max_deg = err_deg;
  }
  out.rms_deg = (n > 0) ? std::sqrt(sum_sq / static_cast<double>(n)) : 0.0;
  out.max_deg = max_deg;
  return out;
}

bool all_finite_matrix(const Eigen::Matrix3d& R) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(R(r, c))) return false;
    }
  }
  return true;
}

}  // namespace

HandEyeResult solve_handeye_rotation(const std::vector<HandEyeSample>& samples,
                                     double min_pair_angle_deg) {
  HandEyeResult result;
  const std::size_t n = samples.size();
  if (n < 4) {
    result.error_msg = "need at least 4 samples (got " + std::to_string(n) + ")";
    return result;
  }
  for (const auto& sample : samples) {
    if (!all_finite_matrix(sample.R_world_from_pitch) ||
        !all_finite_matrix(sample.R_cam_from_board)) {
      result.error_msg = "non-finite sample rotation matrix";
      return result;
    }
  }

  const double min_angle_rad = std::max(0.0, min_pair_angle_deg) * kDegToRad;
  Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
  int used_pairs = 0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; ++j) {
      const Eigen::Matrix3d A =
          samples[j].R_world_from_pitch.transpose() * samples[i].R_world_from_pitch;
      const Eigen::Matrix3d B =
          samples[j].R_cam_from_board * samples[i].R_cam_from_board.transpose();
      const Eigen::Vector3d alpha = log_so3(A);
      const Eigen::Vector3d beta = log_so3(B);
      if (alpha.norm() < min_angle_rad || beta.norm() < min_angle_rad) continue;
      M += alpha * beta.transpose();
      ++used_pairs;
    }
  }
  result.used_pairs = used_pairs;
  if (used_pairs < 3) {
    result.error_msg = "insufficient valid sample pairs (need >= 3, got " +
                       std::to_string(used_pairs) + ")";
    return result;
  }

  Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const Eigen::Vector3d singular = svd.singularValues();
  if (!(singular(0) > 1e-12) || singular(1) <= 1e-6 * singular(0)) {
    result.error_msg = "insufficient rotation excitation across >= 2 axes";
    return result;
  }
  const Eigen::Matrix3d U = svd.matrixU();
  const Eigen::Matrix3d V = svd.matrixV();
  Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
  D(2, 2) = ((U * V.transpose()).determinant() < 0.0) ? -1.0 : 1.0;
  Eigen::Matrix3d X = project_so3(U * D * V.transpose());

  EvalResult current = evaluate(samples, X);
  for (int iter = 0; iter < 10; ++iter) {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < n; ++i) {
      const Eigen::Matrix3d W_i =
          samples[i].R_world_from_pitch * X * samples[i].R_cam_from_board;
      const Eigen::Vector3d e_i = log_so3(current.Wbar.transpose() * W_i);
      sum += samples[i].R_cam_from_board * e_i;
    }
    const Eigen::Vector3d delta =
        -(1.0 / static_cast<double>(n)) * sum;
    if (!delta.allFinite() || delta.norm() < 1e-15) break;
    const Eigen::Matrix3d X_cand = project_so3(X * exp_so3(delta));
    EvalResult cand = evaluate(samples, X_cand);
    if (cand.rms_deg < current.rms_deg) {
      X = X_cand;
      current = cand;
    } else {
      break;
    }
  }

  result.ok = true;
  result.R_pitch_from_camera = project_so3(X);
  result.R_world_from_board_mean = current.Wbar;
  result.per_sample_rot_err_deg = current.err_deg;
  result.rot_rms_deg = current.rms_deg;
  result.rot_max_deg = current.max_deg;

  Eigen::Matrix3d R_nom;
  R_nom << 0.0, 0.0, 1.0,
           -1.0, 0.0, 0.0,
           0.0, -1.0, 0.0;
  const Eigen::Matrix3d R_delta = result.R_pitch_from_camera * R_nom.transpose();
  const double sp = std::clamp(-R_delta(2, 0), -1.0, 1.0);
  const double pitch = std::asin(sp);
  double yaw = 0.0;
  double roll = 0.0;
  if (std::fabs(std::cos(pitch)) > 1e-8) {
    yaw = std::atan2(R_delta(1, 0), R_delta(0, 0));
    roll = std::atan2(R_delta(2, 1), R_delta(2, 2));
  } else {
    yaw = 0.0;
    roll = std::atan2(-R_delta(1, 2), R_delta(1, 1));
  }
  result.mount_roll_deg = roll * kRadToDeg;
  result.mount_pitch_deg = pitch * kRadToDeg;
  result.mount_yaw_deg = yaw * kRadToDeg;
  return result;
}

}  // namespace real_tools
