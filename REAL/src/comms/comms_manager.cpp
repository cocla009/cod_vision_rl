#include "comms/comms_manager.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "comms/protocol.hpp"
#include "comms/sensor_calibrator.hpp"
#include "comms/serial_transport.hpp"

namespace real_comms {
namespace {

constexpr int kReconnectBackoffMs = 200;

int64_t monotonic_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

}  // namespace

struct CommsManager::Impl {
  Impl(const real_aim::CalibConfig& cfg, std::unique_ptr<ByteTransport> tr)
      : config(cfg), transport(std::move(tr)), calibrator(cfg) {
    rx_timeout_ms = static_cast<int>(std::llround(config.runtime.comms.rx_timeout_ms));
    if (rx_timeout_ms < 1) rx_timeout_ms = 1;
    latest_state = real_aim::RobotState{};
    latest_state.valid = false;
    latest_state.rx_ts_ns = 0;
    latest_state.v_prev_ms = static_cast<float>(config.timing.referee.v_prev_init_ms);
  }

  real_aim::CalibConfig config;
  std::unique_ptr<ByteTransport> transport;
  SensorCalibrator calibrator;
  StreamParser parser;
  int rx_timeout_ms = 20;

  std::mutex lifecycle_mutex;
  std::mutex transport_mutex;
  std::mutex wait_mutex;
  std::condition_variable wait_cv;

  std::atomic<bool> running{false};
  std::thread worker;

  mutable std::mutex state_mutex;
  real_aim::RobotState latest_state;

  std::atomic<uint16_t> tx_seq{0};
  std::atomic<uint64_t> rx_frames_ok{0};
  std::atomic<uint64_t> rx_crc_errors{0};
  std::atomic<uint64_t> rx_eof_errors{0};
  std::atomic<uint64_t> tx_frames_sent{0};
  std::atomic<uint64_t> tx_errors{0};
  std::atomic<uint64_t> reconnect_count{0};

  void wait_backoff() {
    std::unique_lock<std::mutex> lock(wait_mutex);
    wait_cv.wait_for(lock, std::chrono::milliseconds(kReconnectBackoffMs),
                     [this] { return !running.load(std::memory_order_acquire); });
  }

  void sync_rx_stats() {
    rx_frames_ok.store(parser.rx_frames_ok(), std::memory_order_relaxed);
    rx_crc_errors.store(parser.rx_crc_errors(), std::memory_order_relaxed);
    rx_eof_errors.store(parser.rx_eof_errors(), std::memory_order_relaxed);
  }

  void rx_loop() {
    std::array<uint8_t, 1024> buffer{};
    while (running.load(std::memory_order_acquire)) {
      bool is_open = false;
      {
        std::lock_guard<std::mutex> tlock(transport_mutex);
        if (transport) {
          is_open = transport->is_open();
          if (!is_open) {
            if (transport->open()) {
              is_open = true;
            } else {
              reconnect_count.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
      }
      if (!is_open) {
        wait_backoff();
        continue;
      }

      ByteTransport* tr = transport.get();
      const int n = tr->read_some(buffer.data(), buffer.size(), rx_timeout_ms);
      if (n > 0) {
        parser.feed(buffer.data(), static_cast<std::size_t>(n));
        sync_rx_stats();
        McuToHostPayload payload{};
        while (parser.pop_payload(payload)) {
          const int64_t rx_ts_ns = monotonic_now_ns();
          const real_aim::RobotState state = calibrator.calibrate(payload, rx_ts_ns);
          {
            std::lock_guard<std::mutex> slock(state_mutex);
            latest_state = state;
          }
        }
      } else if (n < 0) {
        {
          std::lock_guard<std::mutex> tlock(transport_mutex);
          if (transport) transport->close();
        }
        reconnect_count.fetch_add(1, std::memory_order_relaxed);
        wait_backoff();
      }
    }
  }
};

CommsManager::CommsManager(const real_aim::CalibConfig& config)
    : impl_(std::make_unique<Impl>(config, std::make_unique<SerialTransport>(config))) {}

CommsManager::CommsManager(const real_aim::CalibConfig& config,
                           std::unique_ptr<ByteTransport> transport)
    : impl_(std::make_unique<Impl>(config, std::move(transport))) {}

CommsManager::~CommsManager() {
  stop();
}

bool CommsManager::start() {
  std::lock_guard<std::mutex> life_lock(impl_->lifecycle_mutex);
  if (impl_->running.load(std::memory_order_acquire)) {
    return true;
  }
  if (!impl_->transport) {
    return false;
  }

  impl_->parser.reset();
  impl_->calibrator.reset();
  impl_->sync_rx_stats();
  impl_->rx_frames_ok.store(0, std::memory_order_relaxed);
  impl_->rx_crc_errors.store(0, std::memory_order_relaxed);
  impl_->rx_eof_errors.store(0, std::memory_order_relaxed);

  {
    std::lock_guard<std::mutex> tlock(impl_->transport_mutex);
    (void)impl_->transport->open();
  }
  impl_->running.store(true, std::memory_order_release);
  impl_->worker = std::thread([this]() { impl_->rx_loop(); });
  return true;
}

void CommsManager::stop() {
  std::lock_guard<std::mutex> life_lock(impl_->lifecycle_mutex);
  if (!impl_->running.load(std::memory_order_acquire)) {
    return;
  }
  {
    std::lock_guard<std::mutex> wlock(impl_->wait_mutex);
    impl_->running.store(false, std::memory_order_release);
  }
  impl_->wait_cv.notify_all();
  if (impl_->worker.joinable()) {
    impl_->worker.join();
  }
  {
    std::lock_guard<std::mutex> tlock(impl_->transport_mutex);
    if (impl_->transport) {
      impl_->transport->close();
    }
  }
}

real_aim::RobotState CommsManager::get_latest_state() const {
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  return impl_->latest_state;
}

bool CommsManager::send_command(const real_aim::GimbalCommand& cmd) {
  HostToMcuPayload payload{};
  payload.seq = impl_->tx_seq.fetch_add(1, std::memory_order_relaxed);
  payload.control_active = cmd.control_active ? 1u : 0u;
  payload.fire = cmd.fire ? 1u : 0u;
  payload.yaw_cmd_rad = cmd.yaw_cmd_rad;
  payload.pitch_cmd_rad = cmd.pitch_cmd_rad;
  payload.reserved = 0;

  const std::vector<uint8_t> frame = encode_tx_frame(payload);
  std::lock_guard<std::mutex> tlock(impl_->transport_mutex);
  if (!impl_->transport || !impl_->transport->is_open()) {
    impl_->tx_errors.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  if (!impl_->transport->write_all(frame.data(), frame.size())) {
    impl_->tx_errors.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  impl_->tx_frames_sent.fetch_add(1, std::memory_order_relaxed);
  return true;
}

CommsStats CommsManager::get_stats() const {
  CommsStats stats{};
  stats.rx_frames_ok = impl_->rx_frames_ok.load(std::memory_order_relaxed);
  stats.rx_crc_errors = impl_->rx_crc_errors.load(std::memory_order_relaxed);
  stats.rx_eof_errors = impl_->rx_eof_errors.load(std::memory_order_relaxed);
  stats.tx_frames_sent = impl_->tx_frames_sent.load(std::memory_order_relaxed);
  stats.tx_errors = impl_->tx_errors.load(std::memory_order_relaxed);
  stats.reconnect_count = impl_->reconnect_count.load(std::memory_order_relaxed);
  return stats;
}

}  // namespace real_comms
