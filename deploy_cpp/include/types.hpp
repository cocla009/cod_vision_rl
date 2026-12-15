#pragma once
#include <array>
#include <cstdint>

namespace rlaim {

constexpr int kActorObsDim = 78;
constexpr int kEstPredDim  = 15;
constexpr int kActionDim   = 3;
constexpr int kGruHidden   = 128;

// Hikrobot MV-CS016-10UC + 6mm nominal intrinsics (replace with chessboard calibration before competition!)
struct CameraIntrinsics {
    float fx = 1739.13f;
    float fy = 1739.13f;
    float cx = 720.0f;
    float cy = 540.0f;
};

// Telemetry received from MCU (1000 Hz) via USB-CDC / high-speed UART
struct ImuMcuPacket {
    int64_t timestamp_ns = 0;         // CLOCK_MONOTONIC_RAW on NUC receive
    float quat_wxyz[4]   = {1, 0, 0, 0};
    float gyro_rads[3]   = {0, 0, 0}; // Gimbal body frame (rad/s)
    float accel_ms2[3]   = {0, 0, 0}; // Gimbal body frame (m/s^2)
    float yaw_enc_rad    = 0.0f;      // DM4310 Yaw relative to chassis (rad)
    float pitch_enc_rad  = 0.0f;      // DM4310 Pitch relative to chassis (+UP, rad)
    float prev_bullet_v  = 24.5f;     // Referee system last-shot speed (m/s)
    uint8_t valid        = 0;
};

// Latest tri-plate detection packet published by Vision + PnP thread (60~200+ Hz async)
// Plate 1 = most frontal visible same-ID armor (max cos_inc, closest to camera normal)
// Plate 2 = 2nd most frontal visible same-ID armor (valid2 = 0 if not visible)
// Plate 3 = 3rd most frontal visible same-ID armor (valid3 = 0 if not visible)
struct VisionPacket {
    int64_t capture_ts_ns = 0;        // Monotonic timestamp at image capture
    uint64_t frame_seq    = 0;        // Incremented every new camera frame
    float corners_px[8]   = {0};      // Plate 1: 4 corners (u0,v0..u3,v3) TL,TR,BR,BL
    float pnp_pos_cam[3]  = {0};      // Plate 1: relative position in camera frame (+X fwd, +Y left, +Z up)
    float pnp_rot6d[6]    = {0};      // Plate 1: continuous 6D rotation (first 2 cols of R_armor_cam)
    uint8_t valid         = 0;        // Plate 1 valid flag (0 or 1)
    float corners2_px[8]  = {0};      // Plate 2: 4 corners (u0,v0..u3,v3) TL,TR,BR,BL
    float pnp2_pos_cam[3] = {0};      // Plate 2: relative position in camera frame
    float pnp2_rot6d[6]   = {0};      // Plate 2: continuous 6D rotation
    uint8_t valid2        = 0;        // Plate 2 valid flag (0 or 1)
    float corners3_px[8]  = {0};      // Plate 3: 4 corners (u0,v0..u3,v3) TL,TR,BR,BL
    float pnp3_pos_cam[3] = {0};      // Plate 3: relative position in camera frame
    float pnp3_rot6d[6]   = {0};      // Plate 3: continuous 6D rotation
    uint8_t valid3        = 0;        // Plate 3 valid flag (0 or 1)
    uint8_t armor_size    = 0;        // 0 = small (135x125mm), 1 = large (230x127mm)
    uint8_t target_class  = 0;        // 0 = Infantry, 1 = Sentry, 2 = Hero
};

// Command sent to MCU 1 kHz inertial cascade PID + dial fire controller
struct GimbalCmdPacket {
    int64_t timestamp_ns  = 0;
    float yaw_des_rad     = 0.0f;     // Inertial-frame target yaw (+CCW)
    float pitch_des_rad   = 0.0f;     // Inertial-frame target pitch (+UP, clamped to Option A [-9.5, +40] deg)
    float delta_yaw_rad   = 0.0f;     // Raw incremental yaw offset
    float delta_pitch_rad = 0.0f;     // Raw incremental pitch offset
    uint8_t fire          = 0;        // Strictly <= 20 Hz (min 50 ms interval)
    uint8_t fallback_mode = 0;        // 1 = watchdog/safety fallback triggered
};

// Compact fixed-size binary record for zero-blocking E-core black-box logging (.rlaim)
#pragma pack(push, 1)
struct BlackBoxRecord {
    uint32_t magic        = 0x524C4149; // "RLAI"
    int64_t  timestamp_ns = 0;
    float    infer_us     = 0.0f;
    float    obs[kActorObsDim] = {0};
    float    action[kActionDim] = {0};
    float    est_pred[kEstPredDim] = {0};
    float    yaw_des_rad   = 0.0f;
    float    pitch_des_rad = 0.0f;
    uint8_t  fire_cmd      = 0;
    uint8_t  fallback      = 0;
};
#pragma pack(pop)

} // namespace rlaim
