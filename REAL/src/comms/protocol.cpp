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

}  // namespace

std::vector<uint8_t> encode_rx_frame(const McuToHostPayload& payload) {
  return encode_frame(&payload, sizeof(payload));
}

std::vector<uint8_t> encode_tx_frame(const HostToMcuPayload& payload) {
  return encode_frame(&payload, sizeof(payload));
}

bool decode_rx_frame(const uint8_t* data, std::size_t len, McuToHostPayload& out) {
  return decode_frame(data, len, kMcuToHostPayloadSize, &out);
}

bool decode_tx_frame(const uint8_t* data, std::size_t len, HostToMcuPayload& out) {
  return decode_frame(data, len, kHostToMcuPayloadSize, &out);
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

uint64_t StreamParser::rx_eof_errors() const {
  return stats_.rx_eof_errors;
}

void StreamParser::process_buffer() {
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

}  // namespace real_comms
