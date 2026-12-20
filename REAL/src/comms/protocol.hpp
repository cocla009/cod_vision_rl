#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace real_comms {

constexpr uint8_t kSof = 0xA5;
constexpr uint8_t kEof = 0x5A;

constexpr uint8_t kFlagAimEnabled = 0x01;
constexpr uint8_t kFlagImuValid = 0x02;
constexpr uint8_t kFlagQuatValid = 0x04;

constexpr uint8_t kProtocolVersionV2 = 0x02;
constexpr uint8_t kHostFlagFfValid = 0x01;
constexpr uint8_t kHostFlagFireEdge = 0x02;
constexpr uint16_t kMcuStatusFrictionReady = 0x0001;
constexpr uint16_t kMcuStatusFeederReady = 0x0002;
constexpr uint16_t kMcuStatusFfActive = 0x0004;

constexpr std::size_t kFrameOverhead = 2;  // sof(1) + eof(1)
// v2 frame: sof(1) + version(1) + payload_len(1) + payload(N) + crc16(2) + eof(1)
constexpr std::size_t kFrameV2HeaderSize = 3;
constexpr std::size_t kFrameV2TrailerSize = 3;
constexpr std::size_t kFrameV2Overhead = kFrameV2HeaderSize + kFrameV2TrailerSize;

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

#pragma pack(push, 1)
struct HostToMcuPayloadV2 {
  uint16_t seq;
  uint8_t control_active;
  uint8_t fire;
  uint8_t flags;  // bit0 ff_valid, bit1 fire_edge
  uint8_t reserved;
  uint16_t fire_req_id;
  float yaw_cmd_rad;
  float pitch_cmd_rad;
  float yaw_rate_ff_rads;
  float pitch_rate_ff_rads;
  uint32_t host_ts_us;
};
#pragma pack(pop)

#pragma pack(push, 1)
struct McuToHostPayloadV2 {
  // First 72 bytes are byte-for-byte identical to McuToHostPayload (v1).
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

  uint32_t mcu_ts_us;
  uint16_t status_flags;  // bit0 friction_ready, bit1 feeder_ready, bit2 ff_active
  uint16_t last_fire_ack_id;
  uint16_t shots_fired_count;
  uint16_t error_code;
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
static_assert(sizeof(HostToMcuPayloadV2) == 28, "HostToMcuPayloadV2 must be 28 bytes");
static_assert(sizeof(McuToHostPayloadV2) == 84, "McuToHostPayloadV2 must be 84 bytes");
static_assert(offsetof(McuToHostPayloadV2, mcu_ts_us) == sizeof(McuToHostPayload),
              "McuToHostPayloadV2 prefix must match v1 layout exactly");

constexpr std::size_t kMcuToHostPayloadSize = sizeof(McuToHostPayload);
constexpr std::size_t kHostToMcuPayloadSize = sizeof(HostToMcuPayload);
constexpr std::size_t kMcuToHostFrameSize = kFrameOverhead + kMcuToHostPayloadSize;
constexpr std::size_t kHostToMcuFrameSize = kFrameOverhead + kHostToMcuPayloadSize;

constexpr std::size_t kMcuToHostPayloadV2Size = sizeof(McuToHostPayloadV2);
constexpr std::size_t kHostToMcuPayloadV2Size = sizeof(HostToMcuPayloadV2);
constexpr std::size_t kMcuToHostFrameV2Size = kFrameV2Overhead + kMcuToHostPayloadV2Size;
constexpr std::size_t kHostToMcuFrameV2Size = kFrameV2Overhead + kHostToMcuPayloadV2Size;

// CRC16-CCITT (poly 0x1021, init 0xFFFF, no reflection, xorout 0x0000).
uint16_t crc16_ccitt(const uint8_t* data, std::size_t len);

// Losslessly projects the v1-compatible 72-byte prefix of a v2 payload
// (offsets 0..71) into McuToHostPayload.
McuToHostPayload to_v1_payload(const McuToHostPayloadV2& v2);

std::vector<uint8_t> encode_rx_frame(const McuToHostPayload& payload);
std::vector<uint8_t> encode_tx_frame(const HostToMcuPayload& payload);
std::vector<uint8_t> encode_rx_frame_v2(const McuToHostPayloadV2& payload);
std::vector<uint8_t> encode_tx_frame_v2(const HostToMcuPayloadV2& payload);

bool decode_rx_frame(const uint8_t* data, std::size_t len, McuToHostPayload& out);
bool decode_tx_frame(const uint8_t* data, std::size_t len, HostToMcuPayload& out);
bool decode_rx_frame_v2(const uint8_t* data, std::size_t len, McuToHostPayloadV2& out);
bool decode_tx_frame_v2(const uint8_t* data, std::size_t len, HostToMcuPayloadV2& out);

struct ParserStats {
  uint64_t rx_frames_ok = 0;
  uint64_t rx_eof_errors = 0;
  uint64_t rx_crc_errors = 0;
};

// Streaming byte parser for MCU_TO_HOST frames. Tolerates arbitrary byte
// fragmentation, coalesced frames, leading/between-frame noise and fake header
// bytes; resynchronizes on the next valid header. Defaults to the legacy v1
// framing; call set_protocol_version(2) to parse CRC16-framed v2 payloads.
class StreamParser {
 public:
  void reset();
  void set_protocol_version(int ver);
  int protocol_version() const;

  void feed(const uint8_t* data, std::size_t len);
  void feed(const std::vector<uint8_t>& data);
  void feed(uint8_t byte);

  bool pop_payload(McuToHostPayload& out);
  std::vector<McuToHostPayload> take_payloads();
  bool pop_payload_v2(McuToHostPayloadV2& out);
  std::vector<McuToHostPayloadV2> take_payloads_v2();
  std::size_t pending_frames() const;

  const ParserStats& stats() const;
  uint64_t rx_frames_ok() const;
  uint64_t rx_eof_errors() const;
  uint64_t rx_crc_errors() const;

 private:
  void process_buffer();
  void process_buffer_v1();
  void process_buffer_v2();

  int protocol_version_ = 1;
  std::vector<uint8_t> buffer_;
  std::deque<McuToHostPayload> payloads_;
  std::deque<McuToHostPayloadV2> payloads_v2_;
  ParserStats stats_{};
};

// Version-agnostic pop helper: dispatches on parser.protocol_version().
// In v1 mode pops directly into out_v1 (and zero-fills *out_v2 if provided).
// In v2 mode pops the full v2 payload, projects it into out_v1 and optionally
// copies the complete v2 payload into *out_v2.
bool pop_payload_compat(StreamParser& parser, McuToHostPayload& out_v1,
                        McuToHostPayloadV2* out_v2 = nullptr);

}  // namespace real_comms
