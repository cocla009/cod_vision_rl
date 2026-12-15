#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "types.hpp"

namespace rlaim {

// Hardware Safety Guard:
//  - Option A Pitch Soft Limits: [-9.5 deg, +40.0 deg]
//  - Hard Fire Frequency Cap: <= 20.0 Hz (minimum 50,000,000 ns interval!)
//  - NaN / Inf sanitization & IMU staleness watchdog (> 25 ms -> fallback)
class SafetyGuard {
public:
    static constexpr float kDeg2Rad       = 3.14159265358979323846f / 180.0f;
    static constexpr float kPitchMinRad   = -9.5f * kDeg2Rad;  // Option A safe lower limit
    static constexpr float kPitchMaxRad   = 40.0f * kDeg2Rad;  // Option A safe upper limit
    static constexpr float kYawScaleRad   = 0.20f;
    static constexpr float kPitchScaleRad = 0.15f;
    static constexpr int64_t kMinFireIntervalNs = 50'000'000LL; // 50 ms -> strict <= 20.0 Hz!
    static constexpr int64_t kImuTimeoutNs      = 25'000'000LL; // 25 ms watchdog

    static float wrap_angle(float a) noexcept {
        constexpr float kPi = 3.14159265358979323846f;
        constexpr float kTwoPi = 2.0f * kPi;
        a = std::fmod(a + kPi, kTwoPi);
        if (a < 0.0f) a += kTwoPi;
        return a - kPi;
    }

    float cooldown_remaining_frac(int64_t now_ns) const noexcept {
        if (last_fire_ns_ <= 0) return 0.0f;
        const int64_t elapsed = now_ns - last_fire_ns_;
        if (elapsed >= kMinFireIntervalNs) return 0.0f;
        return static_cast<float>(kMinFireIntervalNs - elapsed) / static_cast<float>(kMinFireIntervalNs);
    }

    bool fire_ready(int64_t now_ns) const noexcept {
        return (last_fire_ns_ <= 0) || ((now_ns - last_fire_ns_) >= kMinFireIntervalNs);
    }

    GimbalCmdPacket filter_and_build_cmd(
        int64_t now_ns,
        const ImuMcuPacket& imu,
        float cur_yaw_rad,
        float cur_pitch_rad,
        const std::array<float, kActionDim>& raw_action,
        bool target_visible_recently
    ) noexcept {
        GimbalCmdPacket cmd{};
        cmd.timestamp_ns = now_ns;

        // 1. Watchdog & NaN checks
        const bool imu_stale = (!imu.valid) || ((now_ns - imu.timestamp_ns) > kImuTimeoutNs);
        const bool bad_num = !std::isfinite(raw_action[0]) || !std::isfinite(raw_action[1]) || !std::isfinite(raw_action[2]);
        if (imu_stale || bad_num) {
            cmd.yaw_des_rad = cur_yaw_rad;
            cmd.pitch_des_rad = std::clamp(cur_pitch_rad, kPitchMinRad, kPitchMaxRad);
            cmd.fire = 0;
            cmd.fallback_mode = 1;
            return cmd;
        }

        // 2. Clamp normalized actions & apply inertial target angle delta (Option A chassis-relative pitch limits!)
        const float ay = std::clamp(raw_action[0], -1.0f, 1.0f);
        const float ap = std::clamp(raw_action[1], -1.0f, 1.0f);
        const float dy = kYawScaleRad * ay;
        const float dp = kPitchScaleRad * ap;

        const float chassis_pitch_rad = cur_pitch_rad - imu.pitch_enc_rad;
        cmd.delta_yaw_rad = dy;
        cmd.delta_pitch_rad = dp;
        cmd.yaw_des_rad = wrap_angle(cur_yaw_rad + dy);
        cmd.pitch_des_rad = std::clamp(
            cur_pitch_rad + dp,
            chassis_pitch_rad + kPitchMinRad,
            chassis_pitch_rad + kPitchMaxRad
        );

        // 3. Hard <= 20 Hz fire gate (plus forbid firing if target lost for too long)
        if (target_visible_recently && (raw_action[2] > 0.0f) && fire_ready(now_ns)) {
            cmd.fire = 1;
            last_fire_ns_ = now_ns;
        } else {
            cmd.fire = 0;
        }
        cmd.fallback_mode = 0;
        return cmd;
    }

private:
    int64_t last_fire_ns_ = 0;
};

} // namespace rlaim
