#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

#include "common/types.hpp"

namespace real_telemetry {

inline constexpr char kBlackBoxMagic[8] = {'R', 'L', 'A', 'I', 'M', 'B', 'B', '1'};
inline constexpr uint32_t kBlackBoxVersion = 1;

// 64-byte, fixed-layout file header written once at the start of each session.
struct BlackBoxFileHeader {
  char magic[8];
  uint32_t version;
  uint32_t record_size;
  int64_t start_steady_ns;
  uint8_t reserved[40];
};

static_assert(sizeof(BlackBoxFileHeader) == 64, "BlackBoxFileHeader must be exactly 64 bytes");
static_assert(sizeof(real_aim::PolicyOutput) == 84, "PolicyOutput must be exactly 84 bytes");
static_assert(sizeof(real_aim::BlackBoxFrame) == 464, "BlackBoxFrame must be exactly 464 bytes");
static_assert(std::is_trivially_copyable_v<real_aim::BlackBoxFrame>,
              "BlackBoxFrame must be trivially copyable for raw binary logging");

inline BlackBoxFileHeader make_blackbox_header(int64_t start_steady_ns) {
  BlackBoxFileHeader header{};
  std::memcpy(header.magic, kBlackBoxMagic, sizeof(header.magic));
  header.version = kBlackBoxVersion;
  header.record_size = static_cast<uint32_t>(sizeof(real_aim::BlackBoxFrame));
  header.start_steady_ns = start_steady_ns;
  return header;
}

}  // namespace real_telemetry
