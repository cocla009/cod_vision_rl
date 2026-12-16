#include "comms/protocol.hpp"

#include <cstring>
#include <limits>

namespace real_comms {
namespace {

std::vector<uint8_t> encode_frame(uint8_t msg_id, const void* payload, std::size_t payload_len) {
  std::vector<uint8_t> frame;
  frame.reserve(kFrameOverhead + payload_len);
  frame.push_back(kSof0);
  frame.push_back(kSof1);
  frame.push_back(msg_id);
  frame.push_back(static_cast<uint8_t>(payload_len));
  if (payload_len > 0 && payload != nullptr) {
    const auto* bytes = static_cast<const uint8_t*>(payload);
    frame.insert(frame.end(), bytes, bytes + payload_len);
  }
  const uint16_t crc = crc16_ccitt(frame.data(), frame.size());
  frame.push_back(static_cast<uint8_t>(crc & 0xFFu));
  frame.push_back(static_cast<uint8_t>((crc >> 8) & 0xFFu));
  frame.push_back(kEof0);
  frame.push_back(kEof1);
  return frame;
}

bool decode_frame(const uint8_t* data, std::size_t len, uint8_t expected_msg_id,
                  uint8_t expected_payload_len, void* out_payload, std::size_t out_size) {
  if (data == nullptr || out_payload == nullptr) return false;
  const std::size_t total = kFrameOverhead + expected_payload_len;
  if (len != total || out_size != expected_payload_len) return false;
  if (data[0] != kSof0 || data[1] != kSof1) return false;
  if (data[2] != expected_msg_id || data[3] != expected_payload_len) return false;
  const std::size_t crc_offset = 4 + expected_payload_len;
  const uint16_t crc_calc = crc16_ccitt(data, crc_offset);
  const uint16_t crc_recv = static_cast<uint16_t>(data[crc_offset]) |
                            static_cast<uint16_t>(static_cast<uint16_t>(data[crc_offset + 1]) << 8);
  if (crc_calc != crc_recv) return false;
  if (data[crc_offset + 2] != kEof0 || data[crc_offset + 3] != kEof1) return false;
  std::memcpy(out_payload, data + 4, expected_payload_len);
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

std::vector<uint8_t> encode_rx_frame(const McuToHostPayload& payload) {
  return encode_frame(kMsgIdMcuToHost, &payload, sizeof(payload));
}

std::vector<uint8_t> encode_tx_frame(const HostToMcuPayload& payload) {
  return encode_frame(kMsgIdHostToMcu, &payload, sizeof(payload));
}

bool decode_rx_frame(const uint8_t* data, std::size_t len, McuToHostPayload& out) {
  return decode_frame(data, len, kMsgIdMcuToHost, static_cast<uint8_t>(sizeof(McuToHostPayload)),
                      &out, sizeof(out));
}

bool decode_tx_frame(const uint8_t* data, std::size_t len, HostToMcuPayload& out) {
  return decode_frame(data, len, kMsgIdHostToMcu, static_cast<uint8_t>(sizeof(HostToMcuPayload)),
                      &out, sizeof(out));
}

void StreamParser::reset() {
  buffer_.clear();
  payloads_.clear();
  stats_ = ParserStats{};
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

std::size_t StreamParser::pending_frames() const {
  return payloads_.size();
}

const ParserStats& StreamParser::stats() const {
  return stats_;
}

uint64_t StreamParser::rx_frames_ok() const {
  return stats_.rx_frames_ok;
}

uint64_t StreamParser::rx_crc_errors() const {
  return stats_.rx_crc_errors;
}

uint64_t StreamParser::rx_eof_errors() const {
  return stats_.rx_eof_errors;
}

void StreamParser::process_buffer() {
  for (;;) {
    // Locate SOF pair; discard unrecoverable noise but retain a trailing SOF0.
    std::size_t header_pos = std::numeric_limits<std::size_t>::max();
    for (std::size_t i = 0; i + 1 < buffer_.size(); ++i) {
      if (buffer_[i] == kSof0 && buffer_[i + 1] == kSof1) {
        header_pos = i;
        break;
      }
    }
    if (header_pos == std::numeric_limits<std::size_t>::max()) {
      if (!buffer_.empty() && buffer_.back() == kSof0) {
        buffer_.erase(buffer_.begin(), buffer_.end() - 1);
      } else {
        buffer_.clear();
      }
      return;
    }
    if (header_pos > 0) {
      buffer_.erase(buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(header_pos));
    }
    if (buffer_.size() < 4) return;

    const uint8_t msg_id = buffer_[2];
    const uint8_t payload_len = buffer_[3];
    if (msg_id != kMsgIdMcuToHost ||
        payload_len != static_cast<uint8_t>(sizeof(McuToHostPayload))) {
      // Not a valid MCU_TO_HOST header; drop one byte and resync.
      buffer_.erase(buffer_.begin());
      continue;
    }

    const std::size_t total = kFrameOverhead + kMcuToHostPayloadSize;
    if (buffer_.size() < total) return;

    const std::size_t crc_offset = 4 + kMcuToHostPayloadSize;
    const uint16_t crc_calc = crc16_ccitt(buffer_.data(), crc_offset);
    const uint16_t crc_recv = static_cast<uint16_t>(buffer_[crc_offset]) |
                              static_cast<uint16_t>(
                                  static_cast<uint16_t>(buffer_[crc_offset + 1]) << 8);
    const bool crc_ok = (crc_calc == crc_recv);
    const bool eof_ok = (buffer_[crc_offset + 2] == kEof0 &&
                         buffer_[crc_offset + 3] == kEof1);
    if (!crc_ok || !eof_ok) {
      if (!crc_ok) ++stats_.rx_crc_errors;
      if (!eof_ok) ++stats_.rx_eof_errors;
      // Drop only the first byte so a valid frame embedded in corrupted bytes
      // can still be recovered.
      buffer_.erase(buffer_.begin());
      continue;
    }

    McuToHostPayload payload{};
    std::memcpy(&payload, buffer_.data() + 4, kMcuToHostPayloadSize);
    payloads_.push_back(payload);
    ++stats_.rx_frames_ok;
    buffer_.erase(buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(total));
  }
}

}  // namespace real_comms
