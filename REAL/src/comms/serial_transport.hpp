#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "common/calib_config.hpp"
#include "comms/transport.hpp"

namespace real_comms {

// Linux POSIX termios serial / USB-CDC transport (8N1 raw mode, poll timeout).
class SerialTransport final : public ByteTransport {
 public:
  explicit SerialTransport(const real_aim::CalibConfig& config);
  SerialTransport(std::string device, int baudrate);
  ~SerialTransport() override;

  SerialTransport(const SerialTransport&) = delete;
  SerialTransport& operator=(const SerialTransport&) = delete;

  bool open() override;
  void close() override;
  bool is_open() const override;
  int read_some(uint8_t* buffer, std::size_t max_len, int timeout_ms) override;
  bool write_all(const uint8_t* data, std::size_t len) override;

 private:
  std::string device_;
  int baudrate_ = 921600;
  int fd_ = -1;
};

}  // namespace real_comms
