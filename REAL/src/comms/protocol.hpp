#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace real_comms {

constexpr uint8_t kSof0 = 0xA5;
constexpr uint8_t kSof1 = 0x5A;
constexpr uint8_t kEof0 = 0x0D;
constexpr uint8_t kEof1 = 0x0A;

constexpr uint8_t kMsgIdMcuToHost = 0x01;
constexpr uint8_t kMsgIdHostToMcu = 0x02;

constexpr uint8_t kFlagAimEnabled = 0x01;
constexpr uint8_t kFlagImuValid = 0x02;
constexpr uint8_t kFlagQuatValid = 0x04;

constexpr std::size_t kFrameOverhead = 8;  // sof(2)+msg_id(1)+len(1)+crc(2)+eof(2)

#pragma pack(push, 1)
struct McuToHostPayload {
  uint16_t seq;
  uint8_t enemy_color;  // 0=RED, 1=BLUE
  uint8_t flags;        // bit0 aim_enabled, bit1 imu_valid, bit2 quat_valid

  float quat_wxyz[4];  // R_world_from_imu, [w, x, y, z]
  float yaw_imu_rad;
  float pitch_imu_rad;
  float chassis_pitch_tilt_rad;

  float gyro_raw_rads[3];
  float accel_raw_ms2[3];

  float yaw_enc_raw_rad;
  float pitch_enc_raw_rad;

  float v_prev_ms;
  float heat_remaining;
};
#pragma pack(pop)

#pragma pack(push, 1)
struct HostToMcuPayload {
  uint16_t seq;
  uint8_t control_active;
  uint8_t fire;
  float yaw_cmd_rad;
  float pitch_cmd_rad;
  uint32_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(float) == 4, "protocol assumes IEEE-754 32-bit float");
static_assert(sizeof(uint16_t) == 2 && sizeof(uint32_t) == 4, "fixed-width integer sizes");
// The payload fields listed in COMMS_MODULE_DESIGN.md occupy 72 bytes
// (4 packed bytes + 17 floats); the design text's "60 bytes / 68-byte frame"
// predates the final field set. Frame sizes are derived from sizeof() so the
// header length field and parser can never disagree.
static_assert(sizeof(McuToHostPayload) == 72, "McuToHostPayload must be tightly packed");
static_assert(sizeof(HostToMcuPayload) == 16, "HostToMcuPayload must be tightly packed");

constexpr std::size_t kMcuToHostPayloadSize = sizeof(McuToHostPayload);
constexpr std::size_t kHostToMcuPayloadSize = sizeof(HostToMcuPayload);
constexpr std::size_t kMcuToHostFrameSize = kFrameOverhead + kMcuToHostPayloadSize;
constexpr std::size_t kHostToMcuFrameSize = kFrameOverhead + kHostToMcuPayloadSize;

// CRC16-CCITT: poly 0x1021, init 0xFFFF, refin=false, refout=false, xorout=0.
uint16_t crc16_ccitt(const uint8_t* data, std::size_t len);

std::vector<uint8_t> encode_rx_frame(const McuToHostPayload& payload);
std::vector<uint8_t> encode_tx_frame(const HostToMcuPayload& payload);

bool decode_rx_frame(const uint8_t* data, std::size_t len, McuToHostPayload& out);
bool decode_tx_frame(const uint8_t* data, std::size_t len, HostToMcuPayload& out);

struct ParserStats {
  uint64_t rx_frames_ok = 0;
  uint64_t rx_crc_errors = 0;
  uint64_t rx_eof_errors = 0;
};

// Streaming byte parser for MCU_TO_HOST frames. Tolerates arbitrary byte
// fragmentation, coalesced frames, leading/between-frame noise and fake header
// bytes; resynchronizes on the next valid header.
class StreamParser {
 public:
  void reset();

  void feed(const uint8_t* data, std::size_t len);
  void feed(const std::vector<uint8_t>& data);
  void feed(uint8_t byte);

  bool pop_payload(McuToHostPayload& out);
  std::vector<McuToHostPayload> take_payloads();
  std::size_t pending_frames() const;

  const ParserStats& stats() const;
  uint64_t rx_frames_ok() const;
  uint64_t rx_crc_errors() const;
  uint64_t rx_eof_errors() const;

 private:
  void process_buffer();

  std::vector<uint8_t> buffer_;
  std::deque<McuToHostPayload> payloads_;
  ParserStats stats_{};
};

}  // namespace real_comms
