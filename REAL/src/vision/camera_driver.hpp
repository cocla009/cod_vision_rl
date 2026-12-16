#pragma once

#include <cstdint>
#include <memory>

#include <opencv2/core.hpp>

#include "common/calib_config.hpp"

namespace real_vision {

using real_aim::TimingVisionConfig;
using real_aim::VisionConfig;

// Hikrobot MV-CS016-10UC capture wrapper with monotonic exposure timestamping.
// When built with ENABLE_HIK_CAMERA=OFF a compile-time stub is provided so the
// rest of the module and unit tests build without the MVS SDK.
class CameraDriver {
 public:
  CameraDriver();
  ~CameraDriver();
  CameraDriver(const CameraDriver&) = delete;
  CameraDriver& operator=(const CameraDriver&) = delete;

  bool open(const VisionConfig& config);
  void close();
  bool is_open() const;

  // Returns BGR frame; exposure_ts_ns is on the steady_clock timeline.
  bool grab(cv::Mat& bgr, int64_t& exposure_ts_ns);

  static int64_t steady_now_ns();
  static int64_t compute_exposure_ts_ns(int64_t raw_ts_ns, const TimingVisionConfig& timing);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace real_vision
