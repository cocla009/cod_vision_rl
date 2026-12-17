#pragma once

#include <string>
#include <vector>

#include <Eigen/Dense>

namespace real_tools {

struct HandEyeSample {
  Eigen::Matrix3d R_world_from_pitch = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R_cam_from_board = Eigen::Matrix3d::Identity();
};

struct HandEyeResult {
  bool ok = false;
  std::string error_msg;
  Eigen::Matrix3d R_pitch_from_camera = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R_world_from_board_mean = Eigen::Matrix3d::Identity();
  std::vector<double> per_sample_rot_err_deg;
  double rot_rms_deg = 0.0;
  double rot_max_deg = 0.0;
  int used_pairs = 0;
  // Relative to nominal forward-looking extrinsic [[0,0,1],[-1,0,0],[0,-1,0]]
  // installation Euler angles (deg).
  double mount_roll_deg = 0.0;
  double mount_pitch_deg = 0.0;
  double mount_yaw_deg = 0.0;
};

HandEyeResult solve_handeye_rotation(const std::vector<HandEyeSample>& samples,
                                     double min_pair_angle_deg = 3.0);

}  // namespace real_tools
