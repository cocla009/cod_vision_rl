#pragma once

#include <cstdint>
#include <memory>

#include <Eigen/Dense>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "comms/transport.hpp"

namespace real_comms {

struct CommsStats {
  uint64_t rx_frames_ok = 0;
  uint64_t rx_eof_errors = 0;
  uint64_t rx_crc_errors = 0;
  uint64_t tx_frames_sent = 0;
  uint64_t tx_errors = 0;
  uint64_t reconnect_count = 0;
};

// Latest v2-only telemetry fields reported by the MCU (populated when
// protocol_version == 2 and at least one valid v2 RX frame has arrived).
struct McuV2Status {
  bool valid = false;
  uint32_t mcu_ts_us = 0;
  uint16_t status_flags = 0;
  uint16_t last_fire_ack_id = 0;
  uint16_t shots_fired_count = 0;
  uint16_t error_code = 0;
};

// Owns the transport, background RX/reconnect thread, stream parser and
// sensor calibration. get_latest_state() and send_command() never wait for
// hardware reconnect or bulk I/O on the 100 Hz main loop.
class CommsManager {
 public:
  explicit CommsManager(const real_aim::CalibConfig& config);
  CommsManager(const real_aim::CalibConfig& config,
               std::unique_ptr<ByteTransport> transport);
  ~CommsManager();

  CommsManager(const CommsManager&) = delete;
  CommsManager& operator=(const CommsManager&) = delete;

  bool start();
  void stop();

  real_aim::RobotState get_latest_state() const;
  McuV2Status get_latest_v2_status() const;
  bool send_command(const real_aim::GimbalCommand& cmd);
  // v2 protocol extension: sends the gimbal command plus per-axis rate
  // feedforward and a single-shot request id. On v1 it degrades to
  // send_command() and ignores the v2-only fields.
  // Feedforward rates receive tx_yaw_sign / tx_pitch_sign only (no angle
  // offset, no wrap); angles keep the existing sign + offset transform.
  bool send_command_with_ff(const real_aim::GimbalCommand& cmd,
                            float yaw_rate_ff_rads,
                            float pitch_rate_ff_rads,
                            bool ff_valid,
                            uint16_t fire_req_id);

  // Interpolated body-frame gravity at an exposure timestamp from the 1 kHz
  // IMU history. Rejects cross-reconnect / cross-gap / stale (>50 ms) queries
  // and normalizes the returned vector.
  bool query_g_body_at(int64_t ts_ns, Eigen::Vector3f& out_g_body) const;

  CommsStats get_stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace real_comms
