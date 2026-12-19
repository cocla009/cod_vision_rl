#pragma once

#include <Eigen/Dense>

#include "common/calib_config.hpp"
#include "vision/vision_types.hpp"

namespace real_vision {

using real_aim::VisionConfig;

// Converts detected lightbar endpoints into the RL observation contract:
//   - undistort (once) -> extrapolated full-armor corners_norm (TL,TR,BR,BL)
//   - SOLVEPNP_IPPE on the raw lightbar points -> body-frame position/normal
//   - 15-degree armor tilt removal via horizontal projection using g_body
//   - optional cam_off difference pre-compensation and visibility filtering
class ArmorSolver {
 public:
  explicit ArmorSolver(const VisionConfig& config);

  // Solves one armor in-place. Returns false and clears all solved fields on
  // any degeneracy / non-finite input / visibility failure.
  // Optional prev_normal_hint: previous frame's horizontal board normal for
  // the same locked target's main plate (used only near front-facing ambiguity).
  bool solve(Armor& armor, const Eigen::Vector3f& g_body,
             const Eigen::Vector3d* prev_normal_hint = nullptr) const;

  const VisionConfig& config() const { return config_; }

 private:
  VisionConfig config_;
};

}  // namespace real_vision
