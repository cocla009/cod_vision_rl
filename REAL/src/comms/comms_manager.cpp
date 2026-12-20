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
constexpr double kPi = 3.14159265358979323846;
// First-order LPF on calibrated accel_sf_body_ms2 (fc = 15 Hz) to reject
// high-frequency motor/friction-wheel vibration before feeding RL obs.
constexpr double kAccelLpfCutoffHz = 15.0;
constexpr double kAccelLpfTauS = 1.0 / (2.0 * kPi * kAccelLpfCutoffHz);

double wrap_pi_double(double angle) {
  const double two_pi = 2.0 * kPi;
  double wrapped = std::fmod(angle + kPi, two_pi);
  if (wrapped < 0.0) wrapped += two_pi;
  return wrapped - kPi;
}

int64_t monotonic_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

bool finite_vec3(const std::array<float, 3>& v) {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

bool normalize_g_body(const std::array<float, 3>& in, Eigen::Vector3f& out) {
  if (!finite_vec3(in)) return false;
  const double x = static_cast<double>(in[0]);
  const double y = static_cast<double>(in[1]);
  const double z = static_cast<double>(in[2]);
  const double norm_sq = x * x + y * y + z * z;
  if (!std::isfinite(norm_sq) || norm_sq < 1e-12) return false;
  const double inv = 1.0 / std::sqrt(norm_sq);
  out = Eigen::Vector3f(static_cast<float>(x * inv), static_cast<float>(y * inv),
                        static_cast<float>(z * inv));
  return std::isfinite(out.x()) && std::isfinite(out.y()) && std::isfinite(out.z());
}

}  // namespace

struct CommsManager::Impl {
  static constexpr std::size_t kImuHistoryCapacity = 256;
  static constexpr int kMaxSeqJump = 20;
  static constexpr int64_t kMaxInterpGapNs = 25'000'000;  // 25 ms
  static constexpr int64_t kMaxFutureSampleNs = 15'000'000;  // 15 ms
  static constexpr int64_t kMaxQueryStaleNs = 50'000'000;  // 50 ms

  struct ImuSample {
    int64_t sample_ts_ns = 0;
    std::array<float, 3> g_body{{0.0f, 0.0f, -1.0f}};
    uint64_t session_epoch = 0;
  };

  Impl(const real_aim::CalibConfig& cfg, std::unique_ptr<ByteTransport> tr)
      : config(cfg), transport(std::move(tr)), calibrator(cfg) {
    rx_timeout_ms = static_cast<int>(std::llround(config.runtime.comms.rx_timeout_ms));
    if (rx_timeout_ms < 1) rx_timeout_ms = 1;
    protocol_version = (config.runtime.comms.protocol_version == 2) ? 2 : 1;
    const double rate = config.timing.imu.packet_rate_hz;
    if (std::isfinite(rate) && rate > 0.0) {
      const double period_ns = 1e9 / rate;
      if (std::isfinite(period_ns) && period_ns >= 1.0 && period_ns <= 1e9) {
        imu_period_ns = static_cast<int64_t>(std::llround(period_ns));
      }
    }
    if (imu_period_ns <= 0) imu_period_ns = 1'000'000;
    latest_state = real_aim::RobotState{};
    latest_state.valid = false;
    latest_state.rx_ts_ns = 0;
    latest_state.v_prev_ms = static_cast<float>(config.timing.referee.v_prev_init_ms);
  }

  real_aim::CalibConfig config;
  std::unique_ptr<ByteTransport> transport;
  SensorCalibrator calibrator;
  StreamParser parser;
  int protocol_version = 1;
  int rx_timeout_ms = 20;
  int64_t imu_period_ns = 1'000'000;

  std::mutex lifecycle_mutex;
  std::mutex transport_mutex;
  std::mutex wait_mutex;
  std::condition_variable wait_cv;

  std::atomic<bool> running{false};
  std::thread worker;

  mutable std::mutex state_mutex;
  real_aim::RobotState latest_state;
  McuV2Status latest_v2_status{};
  bool has_accel_lpf = false;
  int64_t last_accel_lpf_ts_ns = 0;
  std::array<double, 3> accel_lpf{{0.0, 0.0, 9.81}};

  // 1 kHz IMU gravity history ring (covers ~250 ms at 1 kHz).
  mutable std::mutex imu_mutex;
  std::array<ImuSample, kImuHistoryCapacity> imu_history{};
  std::size_t imu_history_count = 0;
  std::size_t imu_history_next = 0;
  uint64_t imu_session_epoch = 0;
  bool has_last_rx_seq = false;
  uint16_t last_rx_seq = 0;

  std::atomic<uint16_t> tx_seq{0};
  std::atomic<bool> prev_fire{false};
  std::atomic<uint64_t> rx_frames_ok{0};
  std::atomic<uint64_t> rx_eof_errors{0};
  std::atomic<uint64_t> rx_crc_errors{0};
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
    rx_eof_errors.store(parser.rx_eof_errors(), std::memory_order_relaxed);
    rx_crc_errors.store(parser.rx_crc_errors(), std::memory_order_relaxed);
  }

  bool write_frame(const std::vector<uint8_t>& frame) {
    std::lock_guard<std::mutex> tlock(transport_mutex);
    if (!transport || !transport->is_open()) {
      tx_errors.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (!transport->write_all(frame.data(), frame.size())) {
      tx_errors.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    tx_frames_sent.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  bool send_v1(const real_aim::GimbalCommand& cmd) {
    HostToMcuPayload payload{};
    payload.seq = tx_seq.fetch_add(1, std::memory_order_relaxed);
    payload.control_active = cmd.control_active ? 1u : 0u;
    payload.fire = cmd.fire ? 1u : 0u;
    const auto& c = config.runtime.comms;
    const double yaw_tx = wrap_pi_double(
        c.tx_yaw_sign * static_cast<double>(cmd.yaw_cmd_rad) + c.tx_yaw_offset_rad);
    const double pitch_tx =
        c.tx_pitch_sign * static_cast<double>(cmd.pitch_cmd_rad) + c.tx_pitch_offset_rad;
    payload.yaw_cmd_rad = static_cast<float>(yaw_tx);
    payload.pitch_cmd_rad = static_cast<float>(pitch_tx);
    payload.reserved = 0;
    return write_frame(encode_tx_frame(payload));
  }

  bool send_v2(const real_aim::GimbalCommand& cmd, float yaw_rate_ff_rads,
               float pitch_rate_ff_rads, bool ff_valid, uint16_t fire_req_id) {
    HostToMcuPayloadV2 payload{};
    payload.seq = tx_seq.fetch_add(1, std::memory_order_relaxed);
    payload.control_active = cmd.control_active ? 1u : 0u;
    payload.fire = cmd.fire ? 1u : 0u;
    const bool prev_active = prev_fire.exchange(cmd.fire, std::memory_order_relaxed);
    const bool fire_edge = cmd.fire && !prev_active;
    uint8_t flags = 0;
    if (ff_valid) flags |= kHostFlagFfValid;
    if (fire_edge) flags |= kHostFlagFireEdge;
    payload.flags = flags;
    payload.reserved = 0;
    payload.fire_req_id = fire_req_id;
    const auto& c = config.runtime.comms;
    const double yaw_tx = wrap_pi_double(
        c.tx_yaw_sign * static_cast<double>(cmd.yaw_cmd_rad) + c.tx_yaw_offset_rad);
    const double pitch_tx =
        c.tx_pitch_sign * static_cast<double>(cmd.pitch_cmd_rad) + c.tx_pitch_offset_rad;
    payload.yaw_cmd_rad = static_cast<float>(yaw_tx);
    payload.pitch_cmd_rad = static_cast<float>(pitch_tx);
    // Feedforward rates get sign transforms only, never angle offsets.
    payload.yaw_rate_ff_rads =
        static_cast<float>(c.tx_yaw_sign * static_cast<double>(yaw_rate_ff_rads));
    payload.pitch_rate_ff_rads =
        static_cast<float>(c.tx_pitch_sign * static_cast<double>(pitch_rate_ff_rads));
    payload.host_ts_us = static_cast<uint32_t>(
        static_cast<uint64_t>(monotonic_now_ns()) / 1000ull);
    return write_frame(encode_tx_frame_v2(payload));
  }

  void process_rx_batch(const std::vector<McuToHostPayload>& payloads, int64_t rx_ts_ns) {
    const std::size_t n = payloads.size();
    if (n == 0) return;

    // Serial drivers often coalesce several 1 kHz frames into one read_some();
    // stamping them all with the same rx time would compress their spacing to
    // zero and break exposure-time interpolation. Reconstruct their sample
    // times evenly backwards from the newest frame using seq deltas and the
    // nominal packet period.
    std::vector<int64_t> sample_ts(n, rx_ts_ns);
    sample_ts[n - 1] = rx_ts_ns;
    for (std::size_t i = n - 1; i > 0; --i) {
      const uint16_t gap =
          static_cast<uint16_t>(payloads[i].seq - payloads[i - 1].seq);
      if (gap == 0 || gap > kMaxSeqJump) {
        // Discontinuity inside a batch: no reliable spacing to back-extrapolate.
        sample_ts[i - 1] = sample_ts[i];
      } else {
        sample_ts[i - 1] =
            sample_ts[i] - static_cast<int64_t>(gap) * imu_period_ns;
      }
    }

    for (std::size_t i = 0; i < n; ++i) {
      const McuToHostPayload& payload = payloads[i];
      real_aim::RobotState state = calibrator.calibrate(payload, rx_ts_ns);
      const bool acc_finite = std::isfinite(state.accel_sf_body_ms2[0]) &&
                              std::isfinite(state.accel_sf_body_ms2[1]) &&
                              std::isfinite(state.accel_sf_body_ms2[2]);
      if (state.valid && acc_finite) {
        const double dt_s =
            has_accel_lpf ? static_cast<double>(rx_ts_ns - last_accel_lpf_ts_ns) * 1e-9 : 0.0;
        if (!has_accel_lpf || dt_s <= 0.0 || dt_s > 0.1) {
          for (std::size_t k = 0; k < 3; ++k) {
            accel_lpf[k] = static_cast<double>(state.accel_sf_body_ms2[k]);
          }
          has_accel_lpf = true;
        } else {
          const double alpha = 1.0 - std::exp(-dt_s / kAccelLpfTauS);
          for (std::size_t k = 0; k < 3; ++k) {
            accel_lpf[k] +=
                alpha * (static_cast<double>(state.accel_sf_body_ms2[k]) - accel_lpf[k]);
          }
        }
        last_accel_lpf_ts_ns = rx_ts_ns;
        for (std::size_t k = 0; k < 3; ++k) {
          state.accel_sf_body_ms2[k] = static_cast<float>(accel_lpf[k]);
        }
      }
      {
        std::lock_guard<std::mutex> slock(state_mutex);
        latest_state = state;
      }

      const bool g_finite = finite_vec3(state.g_body);
      std::lock_guard<std::mutex> ilock(imu_mutex);
      if (!has_last_rx_seq) {
        has_last_rx_seq = true;
        last_rx_seq = payload.seq;
      } else {
        const uint16_t gap = static_cast<uint16_t>(payload.seq - last_rx_seq);
        if (gap > kMaxSeqJump) {
          // Large seq jump: start a new session epoch so queries never
          // interpolate across the hole.
          ++imu_session_epoch;
        }
        last_rx_seq = payload.seq;
      }
      if (state.valid && g_finite) {
        ImuSample sample;
        sample.sample_ts_ns = sample_ts[i];
        sample.g_body = state.g_body;
        sample.session_epoch = imu_session_epoch;
        imu_history[imu_history_next] = sample;
        imu_history_next = (imu_history_next + 1) % kImuHistoryCapacity;
        if (imu_history_count < kImuHistoryCapacity) {
          ++imu_history_count;
        }
      }
    }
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
        const int64_t rx_ts_ns = monotonic_now_ns();
        std::vector<McuToHostPayload> batch;
        if (protocol_version == 2) {
          McuToHostPayloadV2 payload_v2{};
          bool got_v2 = false;
          McuV2Status last_v2{};
          while (parser.pop_payload_v2(payload_v2)) {
            batch.push_back(to_v1_payload(payload_v2));
            last_v2.valid = true;
            last_v2.mcu_ts_us = payload_v2.mcu_ts_us;
            last_v2.status_flags = payload_v2.status_flags;
            last_v2.last_fire_ack_id = payload_v2.last_fire_ack_id;
            last_v2.shots_fired_count = payload_v2.shots_fired_count;
            last_v2.error_code = payload_v2.error_code;
            got_v2 = true;
          }
          if (got_v2) {
            std::lock_guard<std::mutex> slock(state_mutex);
            latest_v2_status = last_v2;
          }
        } else {
          McuToHostPayload payload{};
          while (parser.pop_payload(payload)) {
            batch.push_back(payload);
          }
        }
        process_rx_batch(batch, rx_ts_ns);
      } else if (n < 0) {
        has_accel_lpf = false;
        {
          std::lock_guard<std::mutex> ilock(imu_mutex);
          ++imu_session_epoch;
          has_last_rx_seq = false;
        }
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

  impl_->parser.set_protocol_version(impl_->protocol_version);
  impl_->parser.reset();
  impl_->calibrator.reset();
  impl_->has_accel_lpf = false;
  impl_->last_accel_lpf_ts_ns = 0;
  impl_->sync_rx_stats();
  impl_->rx_frames_ok.store(0, std::memory_order_relaxed);
  impl_->rx_eof_errors.store(0, std::memory_order_relaxed);
  impl_->rx_crc_errors.store(0, std::memory_order_relaxed);
  impl_->prev_fire.store(false, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> slock(impl_->state_mutex);
    impl_->latest_v2_status = McuV2Status{};
  }
  {
    std::lock_guard<std::mutex> ilock(impl_->imu_mutex);
    impl_->imu_history_count = 0;
    impl_->imu_history_next = 0;
    impl_->has_last_rx_seq = false;
    impl_->last_rx_seq = 0;
    ++impl_->imu_session_epoch;
  }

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

McuV2Status CommsManager::get_latest_v2_status() const {
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  return impl_->latest_v2_status;
}

bool CommsManager::send_command(const real_aim::GimbalCommand& cmd) {
  if (impl_->protocol_version == 2) {
    return impl_->send_v2(cmd, 0.0f, 0.0f, false, 0);
  }
  return impl_->send_v1(cmd);
}

bool CommsManager::send_command_with_ff(const real_aim::GimbalCommand& cmd,
                                        float yaw_rate_ff_rads,
                                        float pitch_rate_ff_rads,
                                        bool ff_valid,
                                        uint16_t fire_req_id) {
  if (impl_->protocol_version == 2) {
    return impl_->send_v2(cmd, yaw_rate_ff_rads, pitch_rate_ff_rads, ff_valid,
                          fire_req_id);
  }
  return impl_->send_v1(cmd);
}

bool CommsManager::query_g_body_at(int64_t ts_ns, Eigen::Vector3f& out_g_body) const {
  using ImplType = CommsManager::Impl;
  ImplType::ImuSample left{};
  ImplType::ImuSample right{};
  ImplType::ImuSample latest{};
  bool have_left = false;
  bool have_right = false;
  bool have_latest = false;
  {
    std::lock_guard<std::mutex> ilock(impl_->imu_mutex);
    const uint64_t current_epoch = impl_->imu_session_epoch;
    const std::size_t count = impl_->imu_history_count;
    const std::size_t cap = ImplType::kImuHistoryCapacity;
    for (std::size_t k = 0; k < count; ++k) {
      const std::size_t idx =
          (impl_->imu_history_next + cap - count + k) % cap;
      const auto& s = impl_->imu_history[idx];
      if (s.session_epoch != current_epoch) continue;
      if (!have_latest || s.sample_ts_ns >= latest.sample_ts_ns) {
        latest = s;
        have_latest = true;
      }
      if (s.sample_ts_ns <= ts_ns) {
        if (!have_left || s.sample_ts_ns >= left.sample_ts_ns) {
          left = s;
          have_left = true;
        }
      }
      if (s.sample_ts_ns >= ts_ns) {
        if (!have_right || s.sample_ts_ns <= right.sample_ts_ns) {
          right = s;
          have_right = true;
        }
      }
    }
  }
  if (!have_latest) return false;

  Eigen::Vector3f latest_g;
  if (!normalize_g_body(latest.g_body, latest_g)) return false;

  if (ts_ns > latest.sample_ts_ns) {
    // Small tolerance for timestamps slightly newer than the newest sample.
    if (ts_ns - latest.sample_ts_ns > ImplType::kMaxFutureSampleNs) return false;
    out_g_body = latest_g;
    return true;
  }
  if (latest.sample_ts_ns - ts_ns > ImplType::kMaxQueryStaleNs) return false;
  if (!have_left || !have_right) return false;
  if (left.session_epoch != right.session_epoch) return false;

  const int64_t gap_ns = right.sample_ts_ns - left.sample_ts_ns;
  if (gap_ns < 0 || gap_ns > ImplType::kMaxInterpGapNs) return false;
  if (gap_ns == 0) {
    return normalize_g_body(left.g_body, out_g_body);
  }

  const double alpha = static_cast<double>(ts_ns - left.sample_ts_ns) /
                       static_cast<double>(gap_ns);
  std::array<float, 3> interp{};
  for (std::size_t k = 0; k < 3; ++k) {
    interp[k] = static_cast<float>((1.0 - alpha) * static_cast<double>(left.g_body[k]) +
                                   alpha * static_cast<double>(right.g_body[k]));
  }
  return normalize_g_body(interp, out_g_body);
}

CommsStats CommsManager::get_stats() const {
  CommsStats stats{};
  stats.rx_frames_ok = impl_->rx_frames_ok.load(std::memory_order_relaxed);
  stats.rx_eof_errors = impl_->rx_eof_errors.load(std::memory_order_relaxed);
  stats.rx_crc_errors = impl_->rx_crc_errors.load(std::memory_order_relaxed);
  stats.tx_frames_sent = impl_->tx_frames_sent.load(std::memory_order_relaxed);
  stats.tx_errors = impl_->tx_errors.load(std::memory_order_relaxed);
  stats.reconnect_count = impl_->reconnect_count.load(std::memory_order_relaxed);
  return stats;
}

}  // namespace real_comms
