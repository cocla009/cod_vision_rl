#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "common/calib_config.hpp"
#include "common/types.hpp"

namespace real_telemetry {

struct TelemetryStats {
  uint64_t frames_recorded = 0;
  uint64_t frames_written = 0;
  uint64_t frames_dropped = 0;
  float infer_ms_p50 = 0.0f;
  float infer_ms_p95 = 0.0f;
  float infer_ms_p99 = 0.0f;
  float infer_ms_max = 0.0f;
};

// Non-blocking binary black-box logger. record() only enqueues into a bounded
// ring buffer; a background writer thread owns all disk I/O.
class BlackBoxLogger {
 public:
  explicit BlackBoxLogger(const real_aim::CalibConfig& config,
                          std::size_t ring_capacity = 2048);
  ~BlackBoxLogger();

  BlackBoxLogger(const BlackBoxLogger&) = delete;
  BlackBoxLogger& operator=(const BlackBoxLogger&) = delete;

  bool start(const std::string& session_tag = "");
  void stop();
  bool record(const real_aim::BlackBoxFrame& frame);
  TelemetryStats get_stats() const;
  std::string active_file_path() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace real_telemetry
