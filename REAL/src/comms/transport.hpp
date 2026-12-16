#pragma once

#include <cstddef>
#include <cstdint>

namespace real_comms {

// Abstract byte-stream transport. read_some returns:
//   > 0 : number of bytes read
//   == 0: timeout with no data
//   < 0 : error / disconnected
class ByteTransport {
 public:
  virtual ~ByteTransport() = default;

  virtual bool open() = 0;
  virtual void close() = 0;
  virtual bool is_open() const = 0;
  virtual int read_some(uint8_t* buffer, std::size_t max_len, int timeout_ms) = 0;
  virtual bool write_all(const uint8_t* data, std::size_t len) = 0;
};

}  // namespace real_comms
