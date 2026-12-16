#include "telemetry/blackbox_logger.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "telemetry/blackbox_format.hpp"

namespace real_telemetry {
namespace {

constexpr std::size_t kLatencyWindowSize = 1000;

float percentile_linear(const std::vector<float>& sorted, double pct) {
  if (sorted.empty()) return 0.0f;
  if (sorted.size() == 1) return sorted[0];
  const double rank = (pct / 100.0) * static_cast<double>(sorted.size() - 1);
  const std::size_t low = static_cast<std::size_t>(std::floor(rank));
  const std::size_t high = std::min(static_cast<std::size_t>(std::ceil(rank)), sorted.size() - 1);
  const double frac = rank - static_cast<double>(low);
  return static_cast<float>(static_cast<double>(sorted[low]) * (1.0 - frac) +
                            static_cast<double>(sorted[high]) * frac);
}

std::string sanitize_tag(const std::string& tag) {
  std::string out;
  out.reserve(tag.size());
  for (char c : tag) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-';
    out.push_back(ok ? c : '_');
  }
  return out;
}

}  // namespace

struct BlackBoxLogger::Impl {
  explicit Impl(const real_aim::CalibConfig& cfg, std::size_t ring_cap)
      : config(cfg),
        enabled(cfg.runtime.blackbox_log.enabled),
        flush_interval_steps(std::max(cfg.runtime.blackbox_log.flush_interval_steps, 1)),
        capacity(std::max<std::size_t>(ring_cap, 2)),
        ring(capacity) {}

  real_aim::CalibConfig config;
  bool enabled = true;
  int flush_interval_steps = 100;
  std::size_t capacity = 2048;
  std::vector<real_aim::BlackBoxFrame> ring;

  std::atomic<std::size_t> head{0};
  std::atomic<std::size_t> tail{0};

  std::atomic<bool> running{false};
  std::atomic<bool> started{false};
  std::atomic<bool> stop_requested{false};

  mutable std::mutex lifecycle_mutex;
  std::mutex cv_mutex;
  std::condition_variable cv;
  std::thread worker;

  std::ofstream file;
  std::string file_path;

  std::atomic<uint64_t> frames_recorded{0};
  std::atomic<uint64_t> frames_written{0};
  std::atomic<uint64_t> frames_dropped{0};

  mutable std::mutex stats_mutex;
  std::array<float, kLatencyWindowSize> latency_window{};
  std::size_t latency_count = 0;
  std::size_t latency_pos = 0;

  bool queue_empty() const {
    return head.load(std::memory_order_acquire) == tail.load(std::memory_order_relaxed);
  }

  void writer_loop() {
    std::size_t pending_flush = 0;
    for (;;) {
      real_aim::BlackBoxFrame frame{};
      bool got = false;
      {
        std::unique_lock<std::mutex> lock(cv_mutex);
        cv.wait_for(lock, std::chrono::milliseconds(1), [&] {
          return stop_requested.load(std::memory_order_acquire) || !queue_empty();
        });
        if (!queue_empty()) {
          const std::size_t t = tail.load(std::memory_order_relaxed);
          frame = ring[t];
          tail.store((t + 1) % capacity, std::memory_order_release);
          got = true;
        } else if (stop_requested.load(std::memory_order_acquire)) {
          break;
        }
      }
      if (!got) continue;
      file.write(reinterpret_cast<const char*>(&frame),
                 static_cast<std::streamsize>(sizeof(frame)));
      frames_written.fetch_add(1, std::memory_order_relaxed);
      ++pending_flush;
      if (pending_flush >= static_cast<std::size_t>(flush_interval_steps)) {
        file.flush();
        pending_flush = 0;
      }
    }
    file.flush();
    file.close();
  }
};

BlackBoxLogger::BlackBoxLogger(const real_aim::CalibConfig& config, std::size_t ring_capacity)
    : impl_(std::make_unique<Impl>(config, ring_capacity)) {}

BlackBoxLogger::~BlackBoxLogger() {
  stop();
}

bool BlackBoxLogger::start(const std::string& session_tag) {
  if (!impl_->enabled) {
    // Silent mode: no file, no writer thread.
    return true;
  }
  std::lock_guard<std::mutex> life_lock(impl_->lifecycle_mutex);
  if (impl_->started.load(std::memory_order_acquire)) {
    return true;
  }

  std::string dir_str = impl_->config.resolve_path(impl_->config.runtime.blackbox_log.output_dir);
  if (dir_str.empty()) {
    dir_str = "logs/blackbox";
  }
  std::filesystem::path dir(dir_str);
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    return false;
  }

  const int64_t start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
  const std::string tag = sanitize_tag(session_tag);
  const std::string filename =
      tag.empty() ? ("blackbox_" + std::to_string(start_ns) + ".bbx")
                  : ("blackbox_" + tag + "_" + std::to_string(start_ns) + ".bbx");
  const std::filesystem::path out_path = dir / filename;

  impl_->file.clear();
  impl_->file.open(out_path, std::ios::binary | std::ios::trunc);
  if (!impl_->file.is_open()) {
    return false;
  }
  const BlackBoxFileHeader header = make_blackbox_header(start_ns);
  impl_->file.write(reinterpret_cast<const char*>(&header),
                    static_cast<std::streamsize>(sizeof(header)));
  if (!impl_->file.good()) {
    impl_->file.close();
    return false;
  }
  impl_->file.flush();
  impl_->file_path = out_path.string();

  impl_->head.store(0, std::memory_order_relaxed);
  impl_->tail.store(0, std::memory_order_relaxed);
  impl_->stop_requested.store(false, std::memory_order_release);
  impl_->running.store(true, std::memory_order_release);
  impl_->started.store(true, std::memory_order_release);
  impl_->worker = std::thread(&Impl::writer_loop, impl_.get());
  return true;
}

void BlackBoxLogger::stop() {
  if (!impl_->enabled) {
    return;
  }
  std::lock_guard<std::mutex> life_lock(impl_->lifecycle_mutex);
  if (!impl_->started.load(std::memory_order_acquire)) {
    return;
  }
  impl_->stop_requested.store(true, std::memory_order_release);
  impl_->cv.notify_all();
  if (impl_->worker.joinable()) {
    impl_->worker.join();
  }
  impl_->running.store(false, std::memory_order_release);
  impl_->started.store(false, std::memory_order_release);
}

bool BlackBoxLogger::record(const real_aim::BlackBoxFrame& frame) {
  impl_->frames_recorded.fetch_add(1, std::memory_order_relaxed);

  {
    std::lock_guard<std::mutex> stats_lock(impl_->stats_mutex);
    float v = frame.policy_output.infer_ms;
    if (!std::isfinite(v)) v = 0.0f;
    impl_->latency_window[impl_->latency_pos] = v;
    impl_->latency_pos = (impl_->latency_pos + 1) % kLatencyWindowSize;
    if (impl_->latency_count < kLatencyWindowSize) {
      ++impl_->latency_count;
    }
  }

  if (!impl_->enabled) {
    return true;
  }
  if (!impl_->running.load(std::memory_order_acquire)) {
    return false;
  }

  const std::size_t h = impl_->head.load(std::memory_order_relaxed);
  const std::size_t next = (h + 1) % impl_->capacity;
  if (next == impl_->tail.load(std::memory_order_acquire)) {
    impl_->frames_dropped.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  impl_->ring[h] = frame;
  impl_->head.store(next, std::memory_order_release);
  impl_->cv.notify_one();
  return true;
}

TelemetryStats BlackBoxLogger::get_stats() const {
  TelemetryStats stats{};
  stats.frames_recorded = impl_->frames_recorded.load(std::memory_order_relaxed);
  stats.frames_written = impl_->frames_written.load(std::memory_order_relaxed);
  stats.frames_dropped = impl_->frames_dropped.load(std::memory_order_relaxed);

  std::vector<float> values;
  {
    std::lock_guard<std::mutex> stats_lock(impl_->stats_mutex);
    values.assign(impl_->latency_window.begin(),
                  impl_->latency_window.begin() + static_cast<std::ptrdiff_t>(impl_->latency_count));
  }
  if (!values.empty()) {
    std::sort(values.begin(), values.end());
    stats.infer_ms_p50 = percentile_linear(values, 50.0);
    stats.infer_ms_p95 = percentile_linear(values, 95.0);
    stats.infer_ms_p99 = percentile_linear(values, 99.0);
    stats.infer_ms_max = values.back();
  }
  return stats;
}

std::string BlackBoxLogger::active_file_path() const {
  std::lock_guard<std::mutex> life_lock(impl_->lifecycle_mutex);
  return impl_->file_path;
}

}  // namespace real_telemetry
