// =============================================================================
// RoboMaster RL Auto-Aim — Pure C++20 Ultra-Low-Latency Runtime (i7-13620H)
//
// 5-Thread Architecture:
//   - Thread 1 (P-Core #0, SCHED_FIFO 90): MCU/IMU 1kHz receiver -> LatestSlot
//   - Thread 2 (P-Core #1, SCHED_FIFO 95): Strict 100 Hz (clock_nanosleep) RL Policy + SafetyGuard
//   - Thread 3 (P-Core #2, SCHED_FIFO 80): Hikrobot CS016 capture (buffer depth=1)
//   - Thread 4 (P-Core #3~5 + iGPU)      : Armor detection + nearest-to-center + PnP -> LatestSlot
//   - Thread 5 (E-Core, SCHED_OTHER)     : Lock-free SPSC binary black-box logger (.rlaim)
// =============================================================================
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <time.h>

#include "rl_policy.hpp"
#include "safety_guard.hpp"
#include "spsc_ring_buffer.hpp"
#include "types.hpp"

namespace {

std::atomic<bool> g_running{true};

void signal_handler(int) {
    g_running.store(false, std::memory_order_relaxed);
}

int64_t monotonic_raw_ns() noexcept {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + ts.tv_nsec;
}

void pin_thread_and_set_rt(int cpu_core, int fifo_prio) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_core, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    if (fifo_prio > 0) {
        sched_param sp{};
        sp.sched_priority = fifo_prio;
        // Requires CAP_SYS_NICE or root on competition NUC; harmlessly ignored in unprivileged dev shell
        pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    }
}

// Extract (yaw CCW, pitch UP) and unit gravity vector in gimbal body frame from IMU quaternion [w,x,y,z]
void quat_to_attitude_and_gbody(
    const float q[4],
    float& yaw_out,
    float& pitch_out,
    float g_body_out[3]
) noexcept {
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    // Rotation matrix R_wb columns: col0 (fwd +X), row2 (world +Z in body frame)
    const float r00 = 1.0f - 2.0f * (y * y + z * z);
    const float r10 = 2.0f * (x * y + w * z);
    const float r20 = 2.0f * (x * z - w * y);
    const float r21 = 2.0f * (y * z + w * x);
    const float r22 = 1.0f - 2.0f * (x * x + y * y);

    yaw_out = std::atan2(r10, r00);
    pitch_out = std::atan2(r20, std::max(std::hypot(r00, r10), 1e-6f));

    // g_body = R_wb^T @ [0, 0, -1] = -row2(R_wb)
    g_body_out[0] = -r20;
    g_body_out[1] = -r21;
    g_body_out[2] = -r22;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    std::string model_path = "actor_policy.onnx";
    std::string log_path   = "flight_log.rlaim";
    int benchmark_steps    = 0; // >0 runs deterministic self-test & exits cleanly

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (std::strcmp(argv[i], "--log") == 0 && i + 1 < argc) log_path = argv[++i];
        else if (std::strcmp(argv[i], "--bench") == 0 && i + 1 < argc) benchmark_steps = std::atoi(argv[++i]);
    }

    rlaim::RLPolicyRunner policy;
    if (!policy.load_model(model_path, "CPU")) {
        return 1;
    }

    rlaim::LatestSlot<rlaim::ImuMcuPacket> imu_slot;
    rlaim::LatestSlot<rlaim::VisionPacket> vis_slot;
    rlaim::SpscRingBuffer<rlaim::BlackBoxRecord, 4096> log_queue;

    // Seed initial synthetic packets so dry-run / benchmark mode runs immediately
    {
        rlaim::ImuMcuPacket init_imu{};
        init_imu.timestamp_ns = monotonic_raw_ns();
        init_imu.valid = 1;
        imu_slot.write(init_imu);
    }

    // --- Thread 5: Low-priority E-Core Async Binary Black-Box Logger ---
    std::thread logger_thread([&]() {
        pin_thread_and_set_rt(6, 0); // E-core on i7-13620H
        std::ofstream ofs(log_path, std::ios::binary | std::ios::trunc);
        rlaim::BlackBoxRecord rec{};
        while (g_running.load(std::memory_order_relaxed)) {
            bool drained = false;
            while (log_queue.try_pop(rec)) {
                ofs.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
                drained = true;
            }
            if (!drained) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        while (log_queue.try_pop(rec)) {
            ofs.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
        }
        ofs.flush();
    });

    // --- Thread 1: MCU Serial/USB Receiver Stub (replace body with USB-CDC / UART driver) ---
    std::thread mcu_rx_thread([&]() {
        pin_thread_and_set_rt(0, 90); // P-core #0
        while (g_running.load(std::memory_order_relaxed)) {
            // TODO: Read real 1kHz MCU frame via USB-CDC/termios/libserialport here
            rlaim::ImuMcuPacket pkt{};
            pkt.timestamp_ns = monotonic_raw_ns();
            pkt.quat_wxyz[0] = 1.0f;
            pkt.prev_bullet_v = 24.5f;
            pkt.valid = 1;
            imu_slot.write(pkt);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    // --- Thread 2 (Main Thread, P-Core #1, SCHED_FIFO 95): Strict 100 Hz RL Control Loop ---
    pin_thread_and_set_rt(1, 95);
    rlaim::CameraIntrinsics cam{};
    rlaim::SafetyGuard safety{};
    std::array<float, rlaim::kActorObsDim> obs{};
    std::array<float, rlaim::kActionDim> action{};
    std::array<float, rlaim::kActionDim> prev_action{0.0f, 0.0f, 0.0f};
    std::array<float, rlaim::kEstPredDim> est_pred{};

    uint64_t last_frame_seq = 0;
    int lost_target_steps = 0;

    timespec next_tick{};
    clock_gettime(CLOCK_MONOTONIC, &next_tick);
    constexpr int64_t kPeriodNs = 10'000'000LL; // 100.0 Hz (10.0 ms)

    int step_count = 0;
    double max_jitter_us = 0.0;
    double sum_infer_us = 0.0;
    int64_t prev_tick_ns = monotonic_raw_ns();

    while (g_running.load(std::memory_order_relaxed)) {
        // Absolute-time sleep eliminates cumulative drift!
        next_tick.tv_nsec += kPeriodNs;
        if (next_tick.tv_nsec >= 1'000'000'000LL) {
            next_tick.tv_sec += 1;
            next_tick.tv_nsec -= 1'000'000'000LL;
        }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_tick, nullptr);

        const int64_t t_now = monotonic_raw_ns();
        if (step_count > 0) {
            const double jitter_us = std::abs(static_cast<double>(t_now - prev_tick_ns - kPeriodNs)) * 1e-3;
            max_jitter_us = std::max(max_jitter_us, jitter_us);
        }
        prev_tick_ns = t_now;

        const auto imu = imu_slot.read();
        const auto vis = vis_slot.read();

        float cur_yaw = 0.0f, cur_pitch = 0.0f, g_body[3] = {0, 0, -1};
        quat_to_attitude_and_gbody(imu.quat_wxyz, cur_yaw, cur_pitch, g_body);

        const bool is_new = (vis.frame_seq != last_frame_seq) && (vis.valid != 0);
        if (is_new) last_frame_seq = vis.frame_seq;
        const float vision_age_s = vis.valid ? std::clamp(static_cast<float>(t_now - vis.capture_ts_ns) * 1e-9f, 0.0f, 0.2f) : 0.2f;

        // Reset persistent GRU hidden state if target lost > 0.5s (50 steps)
        if (vis.valid) {
            lost_target_steps = 0;
        } else if (++lost_target_steps == 50) {
            policy.reset_hidden();
        }

        // Pack exact 78-dim Tri-Plate Actor observation matching sim/auto_aim_env.py
        obs.fill(0.0f);
        // Plate 1 [0:18] (most frontal visible same-ID armor, max cos_inc)
        if (vis.valid) {
            for (int c = 0; c < 4; ++c) {
                obs[2 * c]     = (vis.corners_px[2 * c]     - cam.cx) / cam.fx;
                obs[2 * c + 1] = (vis.corners_px[2 * c + 1] - cam.cy) / cam.fy;
            }
            obs[8]  = vis.pnp_pos_cam[0] / 8.0f;
            obs[9]  = vis.pnp_pos_cam[1] / 8.0f;
            obs[10] = vis.pnp_pos_cam[2] / 8.0f;
            for (int i = 0; i < 6; ++i) obs[11 + i] = vis.pnp_rot6d[i];
            obs[17] = 1.0f;
        }
        // Plate 2 [18:36] (2nd most frontal visible same-ID armor; zeroed when valid2 == 0)
        if (vis.valid2) {
            for (int c = 0; c < 4; ++c) {
                obs[18 + 2 * c]     = (vis.corners2_px[2 * c]     - cam.cx) / cam.fx;
                obs[18 + 2 * c + 1] = (vis.corners2_px[2 * c + 1] - cam.cy) / cam.fy;
            }
            obs[26] = vis.pnp2_pos_cam[0] / 8.0f;
            obs[27] = vis.pnp2_pos_cam[1] / 8.0f;
            obs[28] = vis.pnp2_pos_cam[2] / 8.0f;
            for (int i = 0; i < 6; ++i) obs[29 + i] = vis.pnp2_rot6d[i];
            obs[35] = 1.0f;
        }
        // Plate 3 [36:54] (3rd most frontal visible same-ID armor; zeroed when valid3 == 0)
        if (vis.valid3) {
            for (int c = 0; c < 4; ++c) {
                obs[36 + 2 * c]     = (vis.corners3_px[2 * c]     - cam.cx) / cam.fx;
                obs[36 + 2 * c + 1] = (vis.corners3_px[2 * c + 1] - cam.cy) / cam.fy;
            }
            obs[44] = vis.pnp3_pos_cam[0] / 8.0f;
            obs[45] = vis.pnp3_pos_cam[1] / 8.0f;
            obs[46] = vis.pnp3_pos_cam[2] / 8.0f;
            for (int i = 0; i < 6; ++i) obs[47 + i] = vis.pnp3_rot6d[i];
            obs[53] = 1.0f;
        }
        obs[54] = is_new ? 1.0f : 0.0f;
        obs[55] = vision_age_s / 0.20f;
        obs[56] = static_cast<float>(vis.armor_size);
        if (vis.target_class < 3) obs[57 + vis.target_class] = 1.0f;

        obs[60] = g_body[0]; obs[61] = g_body[1]; obs[62] = g_body[2];
        obs[63] = imu.gyro_rads[0] * 0.2f; obs[64] = imu.gyro_rads[1] * 0.2f; obs[65] = imu.gyro_rads[2] * 0.2f;
        obs[66] = imu.accel_ms2[0] * 0.1f; obs[67] = imu.accel_ms2[1] * 0.1f; obs[68] = imu.accel_ms2[2] * 0.1f;
        obs[69] = imu.pitch_enc_rad;
        obs[70] = std::sin(imu.yaw_enc_rad);
        obs[71] = std::cos(imu.yaw_enc_rad);
        obs[72] = (imu.prev_bullet_v - 24.5f);
        obs[73] = safety.fire_ready(t_now) ? 1.0f : 0.0f;
        obs[74] = safety.cooldown_remaining_frac(t_now);
        obs[75] = prev_action[0]; obs[76] = prev_action[1]; obs[77] = prev_action[2];

        const int64_t t_inf0 = monotonic_raw_ns();
        policy.infer(obs, action, est_pred);
        const float infer_us = static_cast<float>(monotonic_raw_ns() - t_inf0) * 1e-3f;
        sum_infer_us += infer_us;

        const auto cmd = safety.filter_and_build_cmd(
            t_now, imu, cur_yaw, cur_pitch, action, lost_target_steps < 15
        );
        prev_action = {
            std::clamp(action[0], -1.0f, 1.0f),
            std::clamp(action[1], -1.0f, 1.0f),
            std::clamp(action[2], -1.0f, 1.0f),
        };

        // TODO: Transmit `cmd` immediately over USB-CDC / UART to MCU 1kHz PID loop

        // Push to non-blocking E-core black-box logger
        rlaim::BlackBoxRecord rec{};
        rec.timestamp_ns = t_now;
        rec.infer_us = infer_us;
        std::memcpy(rec.obs, obs.data(), sizeof(rec.obs));
        std::memcpy(rec.action, action.data(), sizeof(rec.action));
        std::memcpy(rec.est_pred, est_pred.data(), sizeof(rec.est_pred));
        rec.yaw_des_rad = cmd.yaw_des_rad;
        rec.pitch_des_rad = cmd.pitch_des_rad;
        rec.fire_cmd = cmd.fire;
        rec.fallback = cmd.fallback_mode;
        (void)log_queue.try_push(rec);

        ++step_count;
        if (benchmark_steps > 0 && step_count >= benchmark_steps) {
            g_running.store(false, std::memory_order_relaxed);
        }
    }

    mcu_rx_thread.join();
    logger_thread.join();

    std::printf(
        "[RLAim C++20] Completed %d steps @ 100 Hz | mean_infer=%.2f us | max_period_jitter=%.1f us | log=%s\n",
        step_count,
        sum_infer_us / std::max(step_count, 1),
        max_jitter_us,
        log_path.c_str()
    );
    return 0;
}
