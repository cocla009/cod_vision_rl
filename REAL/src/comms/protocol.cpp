#include "comms/protocol.hpp"

#include <cstring>

namespace real_comms {
namespace {

std::vector<uint8_t> encode_frame(const void* payload, std::size_t payload_len) {
  std::vector<uint8_t> frame;
  frame.reserve(kFrameOverhead + payload_len);
  frame.push_back(kSof);
  if (payload_len > 0 && payload != nullptr) {
    const auto* bytes = static_cast<const uint8_t*>(payload);
    frame.insert(frame.end(), bytes, bytes + payload_len);
  }
  frame.push_back(kEof);
  return frame;
}

bool decode_frame(const uint8_t* data, std::size_t len, std::size_t expected_payload_len,
                  void* out_payload) {
  if (data == nullptr || out_payload == nullptr) return false;
  if (len != expected_payload_len + kFrameOverhead) return false;
  if (data[0] != kSof || data[len - 1] != kEof) return false;
  std::memcpy(out_payload, data + 1, expected_payload_len);
  return true;
}

std::vector<uint8_t> encode_frame_v2(const void* payload, std::size_t payload_len) {
  std::vector<uint8_t> frame;
  frame.reserve(kFrameV2Overhead + payload_len);
  frame.push_back(kSof);
  frame.push_back(kProtocolVersionV2);
  frame.push_back(static_cast<uint8_t>(payload_len));
  if (payload_len > 0 && payload != nullptr) {
    const auto* bytes = static_cast<const uint8_t*>(payload);
    frame.insert(frame.end(), bytes, bytes + payload_len);
  }
  // CRC covers version + payload_len + payload (everything between SOF and CRC).
  const uint16_t crc = crc16_ccitt(frame.data() + 1, 2 + payload_len);
  frame.push_back(static_cast<uint8_t>(crc & 0xFFu));
  frame.push_back(static_cast<uint8_t>((crc >> 8) & 0xFFu));
  frame.push_back(kEof);
  return frame;
}

bool decode_frame_v2(const uint8_t* data, std::size_t len, std::size_t expected_payload_len,
                     void* out_payload) {
  if (data == nullptr || out_payload == nullptr) return false;
  if (len != expected_payload_len + kFrameV2Overhead) return false;
  if (data[0] != kSof || data[1] != kProtocolVersionV2) return false;
  if (data[2] != static_cast<uint8_t>(expected_payload_len)) return false;
  if (data[len - 1] != kEof) return false;
  const std::size_t crc_offset = 3 + expected_payload_len;
  const uint16_t crc_frame = static_cast<uint16_t>(data[crc_offset]) |
                             (static_cast<uint16_t>(data[crc_offset + 1]) << 8);
  const uint16_t crc_calc = crc16_ccitt(data + 1, 2 + expected_payload_len);
  if (crc_frame != crc_calc) return false;
  std::memcpy(out_payload, data + 3, expected_payload_len);
  return true;
}

}  // namespace

uint16_t crc16_ccitt(const uint8_t* data, std::size_t len) {
  uint16_t crc = 0xFFFFu;
  if (data == nullptr) return crc;
  for (std::size_t i = 0; i < len; ++i) {
    crc ^= static_cast<uint16_t>(data[i]) << 8;
    for (int bit = 0; bit < 8; ++bit) {
      if ((crc & 0x8000u) != 0u) {
        crc = static_cast<uint16_t>((crc << 1) ^ 0x1021u);
      } else {
        crc = static_cast<uint16_t>(crc << 1);
      }
    }
  }
  return crc;
}

McuToHostPayload to_v1_payload(const McuToHostPayloadV2& v2) {
  // The first 72 bytes of McuToHostPayloadV2 are byte-for-byte identical to
  // McuToHostPayload (enforced by static_assert on offsetof(mcu_ts_us)).
  McuToHostPayload out{};
  std::memcpy(&out, &v2, sizeof(McuToHostPayload));
  return out;
}

std::vector<uint8_t> encode_rx_frame(const McuToHostPayload& payload) {
  return encode_frame(&payload, sizeof(payload));
}

std::vector<uint8_t> encode_tx_frame(const HostToMcuPayload& payload) {
  return encode_frame(&payload, sizeof(payload));
}

std::vector<uint8_t> encode_rx_frame_v2(const McuToHostPayloadV2& payload) {
  return encode_frame_v2(&payload, sizeof(payload));
}

std::vector<uint8_t> encode_tx_frame_v2(const HostToMcuPayloadV2& payload) {
  return encode_frame_v2(&payload, sizeof(payload));
}

bool decode_rx_frame(const uint8_t* data, std::size_t len, McuToHostPayload& out) {
  return decode_frame(data, len, kMcuToHostPayloadSize, &out);
}

bool decode_tx_frame(const uint8_t* data, std::size_t len, HostToMcuPayload& out) {
  return decode_frame(data, len, kHostToMcuPayloadSize, &out);
}

bool decode_rx_frame_v2(const uint8_t* data, std::size_t len, McuToHostPayloadV2& out) {
  return decode_frame_v2(data, len, kMcuToHostPayloadV2Size, &out);
}

bool decode_tx_frame_v2(const uint8_t* data, std::size_t len, HostToMcuPayloadV2& out) {
  return decode_frame_v2(data, len, kHostToMcuPayloadV2Size, &out);
}

void StreamParser::reset() {
  buffer_.clear();
  payloads_.clear();
  payloads_v2_.clear();
  stats_ = ParserStats{};
}

void StreamParser::set_protocol_version(int ver) {
  protocol_version_ = (ver == 2) ? 2 : 1;
}

int StreamParser::protocol_version() const {
  return protocol_version_;
}

void StreamParser::feed(const uint8_t* data, std::size_t len) {
  if (data == nullptr || len == 0) return;
  buffer_.insert(buffer_.end(), data, data + len);
  process_buffer();
}

void StreamParser::feed(const std::vector<uint8_t>& data) {
  feed(data.data(), data.size());
}

void StreamParser::feed(uint8_t byte) {
  feed(&byte, 1);
}

bool StreamParser::pop_payload(McuToHostPayload& out) {
  if (payloads_.empty()) return false;
  out = payloads_.front();
  payloads_.pop_front();
  return true;
}

std::vector<McuToHostPayload> StreamParser::take_payloads() {
  std::vector<McuToHostPayload> out(payloads_.begin(), payloads_.end());
  payloads_.clear();
  return out;
}

bool StreamParser::pop_payload_v2(McuToHostPayloadV2& out) {
  if (payloads_v2_.empty()) return false;
  out = payloads_v2_.front();
  payloads_v2_.pop_front();
  return true;
}

std::vector<McuToHostPayloadV2> StreamParser::take_payloads_v2() {
  std::vector<McuToHostPayloadV2> out(payloads_v2_.begin(), payloads_v2_.end());
  payloads_v2_.clear();
  return out;
}

std::size_t StreamParser::pending_frames() const {
  return payloads_.size() + payloads_v2_.size();
}

const ParserStats& StreamParser::stats() const {
  return stats_;
}

uint64_t StreamParser::rx_frames_ok() const {
  return stats_.rx_frames_ok;
}

uint64_t StreamParser::rx_eof_errors() const {
  return stats_.rx_eof_errors;
}

uint64_t StreamParser::rx_crc_errors() const {
  return stats_.rx_crc_errors;
}

void StreamParser::process_buffer() {
  if (protocol_version_ == 2) {
    process_buffer_v2();
    return;
  }
  process_buffer_v1();
}

void StreamParser::process_buffer_v1() {
  for (;;) {
    // Locate the first SOF byte and discard any leading noise.
    std::size_t sof_pos = 0;
    while (sof_pos < buffer_.size() && buffer_[sof_pos] != kSof) {
      ++sof_pos;
    }
    if (sof_pos == buffer_.size()) {
      buffer_.clear();
      return;
    }
    if (sof_pos > 0) {
      buffer_.erase(buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(sof_pos));
    }
    if (buffer_.size() < kMcuToHostFrameSize) return;

    if (buffer_[kMcuToHostFrameSize - 1] != kEof) {
      ++stats_.rx_eof_errors;
      // Drop only the fake SOF byte and resynchronize on the next candidate.
      buffer_.erase(buffer_.begin());
      continue;
    }

    McuToHostPayload payload{};
    std::memcpy(&payload, buffer_.data() + 1, kMcuToHostPayloadSize);
    payloads_.push_back(payload);
    ++stats_.rx_frames_ok;
    buffer_.erase(buffer_.begin(),
                  buffer_.begin() + static_cast<std::ptrdiff_t>(kMcuToHostFrameSize));
  }
}

void StreamParser::process_buffer_v2() {
  for (;;) {
    // Locate the first SOF byte and discard any leading noise.
    std::size_t sof_pos = 0;
    while (sof_pos < buffer_.size() && buffer_[sof_pos] != kSof) {
      ++sof_pos;
    }
    if (sof_pos == buffer_.size()) {
      buffer_.clear();
      return;
    }
    if (sof_pos > 0) {
      buffer_.erase(buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(sof_pos));
    }
    if (buffer_.size() < kFrameV2HeaderSize) return;

    if (buffer_[1] != kProtocolVersionV2) {
      // Corrupted version byte of an otherwise v2-sized frame counts as a CRC
      // failure; plain noise after a fake SOF is silently discarded.
      if (buffer_[2] == static_cast<uint8_t>(kMcuToHostPayloadV2Size)) {
        ++stats_.rx_crc_errors;
      }
      buffer_.erase(buffer_.begin());
      continue;
    }
    if (buffer_[2] != static_cast<uint8_t>(kMcuToHostPayloadV2Size)) {
      ++stats_.rx_crc_errors;
      buffer_.erase(buffer_.begin());
      continue;
    }

    const std::size_t frame_size = kMcuToHostFrameV2Size;
    if (buffer_.size() < frame_size) return;

    if (buffer_[frame_size - 1] != kEof) {
      ++stats_.rx_eof_errors;
      buffer_.erase(buffer_.begin());
      continue;
    }

    const std::size_t crc_offset = 3 + kMcuToHostPayloadV2Size;
    const uint16_t crc_frame = static_cast<uint16_t>(buffer_[crc_offset]) |
                               (static_cast<uint16_t>(buffer_[crc_offset + 1]) << 8);
    const uint16_t crc_calc =
        crc16_ccitt(buffer_.data() + 1, 2 + kMcuToHostPayloadV2Size);
    if (crc_frame != crc_calc) {
      ++stats_.rx_crc_errors;
      // Header length is fixed/validated, so drop the whole corrupted frame
      // to avoid scanning its payload for fake SOF bytes.
      buffer_.erase(buffer_.begin(),
                    buffer_.begin() + static_cast<std::ptrdiff_t>(frame_size));
      continue;
    }

    McuToHostPayloadV2 payload{};
    std::memcpy(&payload, buffer_.data() + 3, kMcuToHostPayloadV2Size);
    payloads_v2_.push_back(payload);
    ++stats_.rx_frames_ok;
    buffer_.erase(buffer_.begin(),
                  buffer_.begin() + static_cast<std::ptrdiff_t>(frame_size));
  }
}

bool pop_payload_compat(StreamParser& parser, McuToHostPayload& out_v1,
                        McuToHostPayloadV2* out_v2) {
  if (parser.protocol_version() == 2) {
    McuToHostPayloadV2 v2{};
    if (!parser.pop_payload_v2(v2)) return false;
    out_v1 = to_v1_payload(v2);
    if (out_v2 != nullptr) *out_v2 = v2;
    return true;
  }
  if (!parser.pop_payload(out_v1)) return false;
  if (out_v2 != nullptr) *out_v2 = McuToHostPayloadV2{};
  return true;
}

}  // namespace real_comms
