#include "telemetry/rerun_bridge.hpp"

#include <arpa/inet.h>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <optional>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace real_telemetry {
namespace {

constexpr std::size_t kFrameQueueCapacity = 2;
constexpr std::size_t kImageChannelCount = 2;

struct ImageMessage {
  uint8_t channel = kRerunChanRawImage;
  int64_t ts_ns = 0;
  std::vector<uint8_t> bytes;
};

}  // namespace

struct RerunBridge::Impl {
  mutable std::mutex mutex;
  std::condition_variable cv;
  std::deque<real_aim::BlackBoxFrame> frames;
  // Per-channel latest-image overwrite slots: raw=0, detected=1.  Each channel
  // keeps at most one latest image so one channel cannot evict the other.
  std::array<std::optional<ImageMessage>, kImageChannelCount> images{};

  bool stop_requested = false;
  std::atomic<bool> running{false};
  int fd = -1;
  sockaddr_in target_addr{};

  std::thread worker;
  mutable std::mutex lifecycle_mutex;

  std::atomic<uint64_t> frames_sent{0};
  std::atomic<uint64_t> images_sent{0};
  std::atomic<uint64_t> udp_packets_sent{0};
  std::atomic<uint64_t> dropped_packets{0};
  std::atomic<uint64_t> send_errors{0};
  uint32_t next_seq_id = 0;

  bool send_message(uint8_t msg_type, uint8_t channel, int64_t ts_ns,
                    const uint8_t* payload, std::size_t payload_len) {
    if (fd < 0) return false;
    const std::size_t total_chunks =
        (payload_len == 0) ? 1 : ((payload_len + kRerunMaxChunkPayload - 1) /
                                  kRerunMaxChunkPayload);
    if (total_chunks > 65535) return false;
    const uint32_t seq_id = next_seq_id++;
    std::vector<uint8_t> packet(sizeof(RerunPacketHeader) + kRerunMaxChunkPayload);
    bool all_ok = true;
    for (std::size_t chunk = 0; chunk < total_chunks; ++chunk) {
      const std::size_t offset = chunk * kRerunMaxChunkPayload;
      const std::size_t remaining =
          (payload_len > offset) ? (payload_len - offset) : 0;
      const std::size_t chunk_len =
          (remaining > kRerunMaxChunkPayload) ? kRerunMaxChunkPayload : remaining;
      RerunPacketHeader header{};
      std::memcpy(header.magic, kRerunMagic, sizeof(header.magic));
      header.msg_type = msg_type;
      header.channel = channel;
      header.chunk_idx = static_cast<uint16_t>(chunk);
      header.total_chunks = static_cast<uint16_t>(total_chunks);
      header.payload_len = static_cast<uint16_t>(chunk_len);
      header.seq_id = seq_id;
      header.ts_ns = ts_ns;
      std::memcpy(packet.data(), &header, sizeof(header));
      if (chunk_len > 0 && payload != nullptr) {
        std::memcpy(packet.data() + sizeof(RerunPacketHeader), payload + offset,
                    chunk_len);
      }
      const std::size_t packet_len = sizeof(RerunPacketHeader) + chunk_len;
      const ssize_t sent = ::sendto(
          fd, packet.data(), packet_len, 0,
          reinterpret_cast<const sockaddr*>(&target_addr), sizeof(target_addr));
      if (sent < 0) {
        send_errors.fetch_add(1, std::memory_order_relaxed);
        all_ok = false;
        break;
      }
      if (static_cast<std::size_t>(sent) != packet_len) {
        send_errors.fetch_add(1, std::memory_order_relaxed);
        all_ok = false;
        break;
      }
      udp_packets_sent.fetch_add(1, std::memory_order_relaxed);
      if (total_chunks > 1) {
        std::this_thread::sleep_for(std::chrono::microseconds(150));
      }
    }
    return all_ok;
  }

  void worker_loop() {
    // Round-robin: after sending a frame prefer an image, and vice versa, so
    // neither large multi-chunk images nor status frames can starve the other.
    bool prefer_image = false;
    int next_image_channel = 0;
    for (;;) {
      real_aim::BlackBoxFrame frame{};
      bool has_frame = false;
      ImageMessage image;
      bool has_image = false;
      {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait_for(lock, std::chrono::milliseconds(5), [this] {
          if (stop_requested || !frames.empty()) return true;
          for (const auto& slot : images) {
            if (slot.has_value()) return true;
          }
          return false;
        });
        auto take_frame = [this, &frame]() -> bool {
          if (frames.empty()) return false;
          frame = frames.front();
          frames.pop_front();
          return true;
        };
        auto take_image = [this, &image, &next_image_channel]() -> bool {
          const std::size_t start =
              static_cast<std::size_t>(next_image_channel) % kImageChannelCount;
          for (std::size_t j = 0; j < kImageChannelCount; ++j) {
            const std::size_t ch = (start + j) % kImageChannelCount;
            if (images[ch].has_value()) {
              image = std::move(*images[ch]);
              images[ch].reset();
              next_image_channel =
                  static_cast<int>((ch + 1) % kImageChannelCount);
              return true;
            }
          }
          return false;
        };
        if (prefer_image) {
          has_image = take_image();
          if (!has_image) has_frame = take_frame();
        } else {
          has_frame = take_frame();
          if (!has_frame) has_image = take_image();
        }
        if (!has_frame && !has_image) {
          if (stop_requested) break;
          continue;
        }
      }
      if (has_frame) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&frame);
        if (send_message(kRerunMsgBlackBoxFrame, 0, frame.now_ns, bytes,
                         sizeof(frame))) {
          frames_sent.fetch_add(1, std::memory_order_relaxed);
        }
      } else if (has_image) {
        if (send_message(kRerunMsgJpegImage, image.channel, image.ts_ns,
                         image.bytes.data(), image.bytes.size())) {
          images_sent.fetch_add(1, std::memory_order_relaxed);
        }
      }
      // Strict alternation whenever both kinds are available.
      prefer_image = has_frame;
    }
  }
};

RerunBridge::RerunBridge() : impl_(std::make_unique<Impl>()) {}

RerunBridge::~RerunBridge() {
  stop();
}

bool RerunBridge::start(const std::string& host, uint16_t port) {
  std::lock_guard<std::mutex> life_lock(impl_->lifecycle_mutex);
  if (impl_->running.load(std::memory_order_acquire)) {
    return true;
  }
  if (host.empty() || port == 0) {
    return false;
  }

  addrinfo hints{};
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_DGRAM;
  addrinfo* resolved = nullptr;
  const std::string port_str = std::to_string(port);
  if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &resolved) != 0 ||
      resolved == nullptr) {
    return false;
  }
  sockaddr_in target{};
  std::memcpy(&target, resolved->ai_addr, sizeof(target));
  ::freeaddrinfo(resolved);

  const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  if (fd < 0) {
    return false;
  }
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags >= 0) {
    (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  }

  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->frames.clear();
    for (auto& slot : impl_->images) slot.reset();
    impl_->stop_requested = false;
  }
  impl_->target_addr = target;
  impl_->fd = fd;
  impl_->running.store(true, std::memory_order_release);
  impl_->worker = std::thread([this]() { impl_->worker_loop(); });
  return true;
}

void RerunBridge::stop() {
  std::lock_guard<std::mutex> life_lock(impl_->lifecycle_mutex);
  if (!impl_->running.load(std::memory_order_acquire)) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->stop_requested = true;
  }
  impl_->cv.notify_all();
  if (impl_->worker.joinable()) {
    impl_->worker.join();
  }
  if (impl_->fd >= 0) {
    ::close(impl_->fd);
    impl_->fd = -1;
  }
  impl_->running.store(false, std::memory_order_release);
}

bool RerunBridge::is_running() const {
  return impl_->running.load(std::memory_order_acquire);
}

void RerunBridge::push_frame(const real_aim::BlackBoxFrame& frame) {
  if (!impl_->running.load(std::memory_order_acquire)) return;
  {
    // Never block the 100 Hz main loop: if the worker holds the mutex, drop
    // this frame immediately and account for it.
    std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
      impl_->dropped_packets.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (impl_->stop_requested) return;
    while (impl_->frames.size() >= kFrameQueueCapacity) {
      impl_->frames.pop_front();
      impl_->dropped_packets.fetch_add(1, std::memory_order_relaxed);
    }
    impl_->frames.push_back(frame);
  }
  impl_->cv.notify_one();
}

void RerunBridge::push_image_jpeg(uint8_t channel, int64_t ts_ns,
                                  std::vector<uint8_t> jpeg_bytes) {
  if (!impl_->running.load(std::memory_order_acquire)) return;
  if (channel >= kImageChannelCount) {
    impl_->dropped_packets.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  {
    // Non-blocking latest-frame overwrite slot per channel.
    std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
      impl_->dropped_packets.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    if (impl_->stop_requested) return;
    auto& slot = impl_->images[channel];
    if (slot.has_value()) {
      impl_->dropped_packets.fetch_add(1, std::memory_order_relaxed);
    }
    ImageMessage msg;
    msg.channel = channel;
    msg.ts_ns = ts_ns;
    msg.bytes = std::move(jpeg_bytes);
    slot = std::move(msg);
  }
  impl_->cv.notify_one();
}

RerunBridgeStats RerunBridge::stats() const {
  RerunBridgeStats out;
  out.frames_sent = impl_->frames_sent.load(std::memory_order_relaxed);
  out.images_sent = impl_->images_sent.load(std::memory_order_relaxed);
  out.udp_packets_sent = impl_->udp_packets_sent.load(std::memory_order_relaxed);
  out.dropped_packets = impl_->dropped_packets.load(std::memory_order_relaxed);
  out.send_errors = impl_->send_errors.load(std::memory_order_relaxed);
  return out;
}

}  // namespace real_telemetry
