#include "vision/camera_driver.hpp"

#include <chrono>
#include <cmath>

#include <opencv2/imgproc.hpp>

#ifdef REAL_ENABLE_HIK_CAMERA
#include "MvCameraControl.h"
#endif

namespace real_vision {

int64_t CameraDriver::steady_now_ns() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

int64_t CameraDriver::compute_exposure_ts_ns(int64_t raw_ts_ns, const TimingVisionConfig& timing) {
  // Unified output: exposure-center time on the host monotonic clock. Consumers
  // (ObsAssembler / PnP / safety / blackbox) all treat exposure_ts_ns the same
  // way and must NOT re-apply fallback offsets.
  //   exposure_center: raw_ts_ns already represents exposure-center time.
  //   capture_start:   raw_ts_ns is capture/callback time; shift back by half exposure.
  //   host_recv:       raw_ts_ns is host receive time; shift back by total estimated delay.
  if (timing.timestamp_source == "capture_start") {
    const double shift_ns = timing.fallback_exposure_half_ms * 1e6;
    return raw_ts_ns - static_cast<int64_t>(std::llround(shift_ns));
  }
  if (timing.timestamp_source == "host_recv") {
    const double shift_ns = timing.fallback_total_delay_ms * 1e6;
    return raw_ts_ns - static_cast<int64_t>(std::llround(shift_ns));
  }
  return raw_ts_ns;
}

struct CameraDriver::Impl {
  bool opened = false;
  TimingVisionConfig timing;
#ifdef REAL_ENABLE_HIK_CAMERA
  void* handle = nullptr;
#endif
};

CameraDriver::CameraDriver() : impl_(new Impl()) {}

CameraDriver::~CameraDriver() {
  close();
}

bool CameraDriver::is_open() const {
  return impl_ && impl_->opened;
}

bool CameraDriver::open(const VisionConfig& config) {
  close();
  impl_->timing = config.timing_vision;
#ifdef REAL_ENABLE_HIK_CAMERA
#ifdef REAL_MVS_HAS_INITIALIZE
  MV_CC_Initialize();
#endif
  MV_CC_DEVICE_INFO_LIST device_list{};
  const unsigned int transport = MV_GIGE_DEVICE | MV_USB_DEVICE;
  if (MV_CC_EnumDevices(transport, &device_list) != MV_OK || device_list.nDeviceNum == 0) {
    return false;
  }
  MV_CC_DEVICE_INFO* dev_info = device_list.pDeviceInfo[0];
  if (dev_info == nullptr) {
    return false;
  }
  void* handle = nullptr;
  if (MV_CC_CreateHandle(&handle, dev_info) != MV_OK || handle == nullptr) {
    return false;
  }
  if (MV_CC_OpenDevice(handle) != MV_OK) {
    MV_CC_DestroyHandle(handle);
    return false;
  }
  // Continuous trigger vs hardware line0 trigger
  const bool hardware_trigger = (config.camera.trigger_mode == "hardware_line0");
  MV_CC_SetEnumValue(handle, "TriggerMode", hardware_trigger ? 1u : 0u);
  if (hardware_trigger) {
    MV_CC_SetEnumValue(handle, "TriggerSource", 0u);  // Line0
  }
  // GenICam enum node: 0=Off, 1=Once, 2=Continuous.
  MV_CC_SetEnumValue(handle, "ExposureAuto", config.camera.auto_exposure ? 2u : 0u);
  MV_CC_SetFloatValue(handle, "ExposureTime", static_cast<float>(config.camera.exposure_us));
  MV_CC_SetFloatValue(handle, "Gain", static_cast<float>(config.camera.gain_db));
  MV_CC_SetEnumValue(handle, "PixelFormat", PixelType_Gvsp_RGB8_Packed);
  if (MV_CC_StartGrabbing(handle) != MV_OK) {
    MV_CC_CloseDevice(handle);
    MV_CC_DestroyHandle(handle);
    return false;
  }
  impl_->handle = handle;
  impl_->opened = true;
  return true;
#else
  (void)config;
  return false;
#endif
}

void CameraDriver::close() {
  if (!impl_ || !impl_->opened) {
    return;
  }
#ifdef REAL_ENABLE_HIK_CAMERA
  if (impl_->handle != nullptr) {
    MV_CC_StopGrabbing(impl_->handle);
    MV_CC_CloseDevice(impl_->handle);
    MV_CC_DestroyHandle(impl_->handle);
    impl_->handle = nullptr;
  }
#endif
  impl_->opened = false;
}

bool CameraDriver::grab(cv::Mat& bgr, int64_t& exposure_ts_ns) {
  if (!impl_ || !impl_->opened) {
    return false;
  }
#ifdef REAL_ENABLE_HIK_CAMERA
  MV_FRAME_OUT frame_out{};
  if (MV_CC_GetImageBuffer(impl_->handle, &frame_out, 1000) != MV_OK) {
    return false;
  }
  // Timestamp immediately after the frame leaves the driver, before any pixel
  // format conversion / cvtColor work, so the raw stamp is not polluted by
  // host-side processing latency.
  const int64_t grab_ts_ns = steady_now_ns();
  const MV_FRAME_OUT_INFO_EX& info = frame_out.stFrameInfo;
  const int width = static_cast<int>(info.nWidth);
  const int height = static_cast<int>(info.nHeight);
  if (width <= 0 || height <= 0 || frame_out.pBufAddr == nullptr) {
    MV_CC_FreeImageBuffer(impl_->handle, &frame_out);
    return false;
  }
  if (info.enPixelType == PixelType_Gvsp_RGB8_Packed) {
    cv::Mat rgb(height, width, CV_8UC3, frame_out.pBufAddr);
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
  } else if (info.enPixelType == PixelType_Gvsp_BGR8_Packed) {
    cv::Mat tmp(height, width, CV_8UC3, frame_out.pBufAddr);
    bgr = tmp.clone();
  } else if (info.enPixelType == PixelType_Gvsp_BayerRG8) {
    // MV-CS016-10UC streams BayerRG8 only; demosaic on host with OpenCV.
    // Avoids MVS libMediaProcess.so, whose dlopen can fail when the process
    // also loads a system libswscale.so.7 (symbol version LIBSWSCALE_6/7 clash).
    const cv::Mat raw(height, width, CV_8UC1, frame_out.pBufAddr);
    // GenICam BayerRG8 = RGGB; OpenCV names Bayer constants from row 2, cols 2-3,
    // so RGGB maps to COLOR_BayerBG2BGR (COLOR_BayerRG2BGR would swap R/B).
    cv::cvtColor(raw, bgr, cv::COLOR_BayerBG2BGR);
  } else {
    // Convert via MVS to RGB8_Packed, then RGB->BGR via OpenCV to avoid MVS
    // BGR8 channel-order quirks across Hikrobot camera models/SDK versions.
    cv::Mat rgb(height, width, CV_8UC3);
    MV_CC_PIXEL_CONVERT_PARAM convert{};
    convert.nWidth = info.nWidth;
    convert.nHeight = info.nHeight;
    convert.pSrcData = frame_out.pBufAddr;
    convert.nSrcDataLen = info.nFrameLen;
    convert.enSrcPixelType = info.enPixelType;
    convert.enDstPixelType = PixelType_Gvsp_RGB8_Packed;
    convert.pDstBuffer = rgb.data;
    convert.nDstBufferSize = static_cast<unsigned int>(rgb.total() * rgb.elemSize());
    if (MV_CC_ConvertPixelType(impl_->handle, &convert) != MV_OK) {
      MV_CC_FreeImageBuffer(impl_->handle, &frame_out);
      return false;
    }
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
  }
  MV_CC_FreeImageBuffer(impl_->handle, &frame_out);
  exposure_ts_ns = compute_exposure_ts_ns(grab_ts_ns, impl_->timing);
  return true;
#else
  (void)bgr;
  (void)exposure_ts_ns;
  return false;
#endif
}

}  // namespace real_vision
