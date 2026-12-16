#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/types.hpp"

namespace real_telemetry {

inline constexpr char kRerunMagic[4] = {'R', 'L', 'R', 'R'};
inline constexpr uint8_t kRerunMsgBlackBoxFrame = 1;
inline constexpr uint8_t kRerunMsgJpegImage = 2;
inline constexpr uint8_t kRerunChanRawImage = 0;
inline constexpr uint8_t kRerunChanDetectedImage = 1;
inline constexpr std::size_t kRerunMaxChunkPayload = 1200;

#pragma pack(push, 1)
struct RerunPacketHeader {
  char magic[4];          // "RLRR"
  uint8_t msg_type;       // 1=BlackBoxFrame, 2=JpegImage
  uint8_t channel;        // 0=raw, 1=detected (telemetry=0)
  uint16_t chunk_idx;     // 0..total_chunks-1
  uint16_t total_chunks;  // >= 1
  uint16_t payload_len;   // <= 1200
  uint32_t seq_id;        // monotonic message id
  int64_t ts_ns;          // steady_clock ns
};
#pragma pack(pop)

static_assert(sizeof(RerunPacketHeader) == 24,
              "RerunPacketHeader must be exactly 24 bytes");
static_assert(kRerunMaxChunkPayload == 1200, "UDP chunk payload cap is 1200 B");

struct RerunBridgeStats {
  uint64_t frames_sent = 0;
  uint64_t images_sent = 0;
  uint64_t udp_packets_sent = 0;
  uint64_t dropped_packets = 0;
  uint64_t send_errors = 0;
};

// Lightweight asynchronous UDP pusher for BlackBoxFrame and JPEG images.
// GUI-free module: images are passed in already JPEG-encoded.
class RerunBridge {
 public:
  RerunBridge();
  ~RerunBridge();

  RerunBridge(const RerunBridge&) = delete;
  RerunBridge& operator=(const RerunBridge&) = delete;

  bool start(const std::string& host, uint16_t port);
  void stop();
  bool is_running() const;

  void push_frame(const real_aim::BlackBoxFrame& frame);
  void push_image_jpeg(uint8_t channel, int64_t ts_ns,
                       std::vector<uint8_t> jpeg_bytes);

  RerunBridgeStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace real_telemetry
