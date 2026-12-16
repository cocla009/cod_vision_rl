#pragma once

#include <cstdint>
#include <memory>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "comms/transport.hpp"

namespace real_comms {

struct CommsStats {
  uint64_t rx_frames_ok = 0;
  uint64_t rx_crc_errors = 0;
  uint64_t rx_eof_errors = 0;
  uint64_t tx_frames_sent = 0;
  uint64_t tx_errors = 0;
  uint64_t reconnect_count = 0;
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
  bool send_command(const real_aim::GimbalCommand& cmd);
  CommsStats get_stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace real_comms
