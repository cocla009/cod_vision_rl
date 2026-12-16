#include "vision/camera_driver.hpp"

#include <chrono>
#include <cmath>

#ifdef REAL_ENABLE_HIK_CAMERA
#include "MvCameraControl.h"
#endif

namespace real_vision {

int64_t CameraDriver::steady_now_ns() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
}

int64_t CameraDriver::compute_exposure_ts_ns(int64_t raw_ts_ns, const TimingVisionConfig& timing) {
  // raw_ts_ns is the caller-provided timestamp on the same monotonic clock.
  //   exposure_center: raw_ts_ns already represents exposure-center time (reduces
  //                    to now - exposure_ts with no extra offset).
  //   capture_start:   raw_ts_ns is frame capture/callback time; shift back by half exposure.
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
  MV_CC_Initialize();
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
  MV_CC_SetBoolValue(handle, "AcquisitionAutoExposure", config.camera.auto_exposure);
  MV_CC_SetFloatValue(handle, "ExposureTime", static_cast<float>(config.camera.exposure_us));
  MV_CC_SetFloatValue(handle, "Gain", static_cast<float>(config.camera.gain_db));
  MV_CC_SetEnumValue(handle, "PixelFormat", PixelType_Gvsp_BGR8_Packed);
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
  const MV_FRAME_OUT_INFO_EX& info = frame_out.stFrameInfo;
  const int width = static_cast<int>(info.nWidth);
  const int height = static_cast<int>(info.nHeight);
  if (width <= 0 || height <= 0 || frame_out.pBufAddr == nullptr) {
    MV_CC_FreeImageBuffer(impl_->handle, &frame_out);
    return false;
  }
  if (info.enPixelType == PixelType_Gvsp_BGR8_Packed) {
    cv::Mat tmp(height, width, CV_8UC3, frame_out.pBufAddr);
    bgr = tmp.clone();
  } else {
    // Request RGB->BGR conversion through MVS helper when camera outputs another format.
    bgr.create(height, width, CV_8UC3);
    MV_CC_PIXEL_CONVERT_PARAM convert{};
    convert.nWidth = info.nWidth;
    convert.nHeight = info.nHeight;
    convert.pSrcData = frame_out.pBufAddr;
    convert.nSrcDataLen = info.nFrameLen;
    convert.enSrcPixelType = info.enPixelType;
    convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
    convert.pDstBuffer = bgr.data;
    convert.nDstBufferSize = static_cast<unsigned int>(bgr.total() * bgr.elemSize());
    if (MV_CC_ConvertPixelType(impl_->handle, &convert) != MV_OK) {
      MV_CC_FreeImageBuffer(impl_->handle, &frame_out);
      return false;
    }
  }
  const int64_t callback_ts_ns = steady_now_ns();
  MV_CC_FreeImageBuffer(impl_->handle, &frame_out);
  exposure_ts_ns = compute_exposure_ts_ns(callback_ts_ns, impl_->timing);
  return true;
#else
  (void)bgr;
  (void)exposure_ts_ns;
  return false;
#endif
}

}  // namespace real_vision
