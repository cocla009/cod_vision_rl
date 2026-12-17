#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "telemetry/blackbox_format.hpp"

namespace {

struct Options {
  std::string input_path;
  std::string config_path;
  std::string export_csv;
  bool help = false;
};

bool parse_args(int argc, char** argv, Options& opts) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](std::string& out) -> bool {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << arg << "\n";
        return false;
      }
      out = argv[++i];
      return true;
    };
    if (arg == "--input") {
      if (!need_value(opts.input_path)) return false;
    } else if (arg == "--config") {
      if (!need_value(opts.config_path)) return false;
    } else if (arg == "--export-csv") {
      if (!need_value(opts.export_csv)) return false;
    } else if (arg == "--help" || arg == "-h") {
      opts.help = true;
      return true;
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return false;
    }
  }
  return true;
}

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog
            << " --input <file.bbx> [--config <path>] [--export-csv <out.csv>]\n";
}

double percentile(std::vector<double> values, double pct) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  if (values.size() == 1) return values.front();
  const double rank = (pct / 100.0) * static_cast<double>(values.size() - 1);
  const std::size_t low = static_cast<std::size_t>(std::floor(rank));
  const std::size_t high =
      std::min(static_cast<std::size_t>(std::ceil(rank)), values.size() - 1);
  const double frac = rank - static_cast<double>(low);
  return values[low] * (1.0 - frac) + values[high] * frac;
}

double vision_age_ms(const real_aim::BlackBoxFrame& f) {
  if (f.vision.exposure_ts_ns <= 0) return 0.0;
  const double age = static_cast<double>(f.now_ns - f.vision.exposure_ts_ns) * 1e-6;
  return std::max(0.0, age);
}

struct PercentileReport {
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double max_v = 0.0;
};

PercentileReport summarize(const std::vector<double>& values) {
  PercentileReport r{};
  if (values.empty()) return r;
  r.p50 = percentile(values, 50.0);
  r.p95 = percentile(values, 95.0);
  r.p99 = percentile(values, 99.0);
  r.max_v = *std::max_element(values.begin(), values.end());
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  Options opts;
  if (!parse_args(argc, argv, opts)) {
    print_usage(argv[0]);
    return 2;
  }
  if (opts.help) {
    print_usage(argv[0]);
    return 0;
  }
  if (opts.input_path.empty()) {
    std::cerr << "--input <file.bbx> is required\n";
    print_usage(argv[0]);
    return 2;
  }

  real_aim::CalibConfig cfg;
  if (!opts.config_path.empty()) {
    try {
      cfg = real_aim::load_calib_config(opts.config_path);
    } catch (const std::exception& e) {
      std::cerr << "Failed to load config " << opts.config_path << ": " << e.what() << "\n";
      return 1;
    }
  }
  const double new_frame_max_age_ms = cfg.vision.timing_vision.new_frame_max_age_ms;
  const double stale_timeout_ms = cfg.vision.timing_vision.stale_timeout_ms;

  std::ifstream in(opts.input_path, std::ios::binary);
  if (!in.is_open()) {
    std::cerr << "Failed to open blackbox file: " << opts.input_path << "\n";
    return 1;
  }
  real_telemetry::BlackBoxFileHeader header{};
  in.read(reinterpret_cast<char*>(&header), static_cast<std::streamsize>(sizeof(header)));
  if (in.gcount() != static_cast<std::streamsize>(sizeof(header))) {
    std::cerr << "[ERROR] file too short for BlackBoxFileHeader\n";
    return 1;
  }
  if (std::memcmp(header.magic, "RLAIMBB1", 8) != 0) {
    std::cerr << "[ERROR] invalid magic (expected RLAIMBB1)\n";
    return 1;
  }
  if (header.version != real_telemetry::kBlackBoxVersion) {
    std::cerr << "[ERROR] unsupported version: " << header.version << "\n";
    return 1;
  }
  if (header.record_size != sizeof(real_aim::BlackBoxFrame)) {
    std::cerr << "[ERROR] record_size mismatch: header=" << header.record_size
              << " local=" << sizeof(real_aim::BlackBoxFrame) << "\n";
    return 1;
  }

  std::vector<real_aim::BlackBoxFrame> frames;
  for (;;) {
    real_aim::BlackBoxFrame f{};
    in.read(reinterpret_cast<char*>(&f), static_cast<std::streamsize>(sizeof(f)));
    if (in.gcount() == static_cast<std::streamsize>(sizeof(f))) {
      frames.push_back(f);
      continue;
    }
    if (in.gcount() != 0) {
      std::cerr << "[ERROR] truncated record at end of file\n";
      return 1;
    }
    break;
  }
  if (in.bad()) {
    std::cerr << "[ERROR] read failure\n";
    return 1;
  }
  in.close();

  const std::size_t n = frames.size();
  std::vector<double> dt_ms_values;
  std::vector<double> infer_ms_values;
  std::vector<double> age_ms_values;
  dt_ms_values.reserve(n > 0 ? n - 1 : 0);
  infer_ms_values.reserve(n);
  age_ms_values.reserve(n);

  uint64_t valid_target_count = 0;
  uint64_t new_frame_over_count = 0;
  uint64_t stale_over_count = 0;
  uint64_t epoch_switches = 0;
  uint64_t control_active_count = 0;
  uint64_t fire_count = 0;
  std::vector<int64_t> fire_ts_ns;
  double v_prev_min = std::numeric_limits<double>::infinity();
  double v_prev_max = -std::numeric_limits<double>::infinity();
  double v_prev_sum = 0.0;
  double heat_min = std::numeric_limits<double>::infinity();

  uint64_t prev_frame_seq = 0;
  bool has_prev_seq = false;
  uint64_t prev_epoch = 0;
  bool has_prev_epoch = false;

  for (std::size_t i = 0; i < n; ++i) {
    const real_aim::BlackBoxFrame& f = frames[i];
    if (i > 0) {
      dt_ms_values.push_back(static_cast<double>(f.now_ns - frames[i - 1].now_ns) * 1e-6);
    }
    if (std::isfinite(f.policy_output.infer_ms)) {
      infer_ms_values.push_back(static_cast<double>(f.policy_output.infer_ms));
    }
    const double age = vision_age_ms(f);
    age_ms_values.push_back(age);

    if (f.vision.has_valid_target) ++valid_target_count;
    if (age > stale_timeout_ms) ++stale_over_count;
    const bool is_new_frame =
        f.vision.frame_seq != 0 && (!has_prev_seq || f.vision.frame_seq != prev_frame_seq);
    if (is_new_frame && age > new_frame_max_age_ms) ++new_frame_over_count;
    if (f.vision.frame_seq != 0) {
      prev_frame_seq = f.vision.frame_seq;
      has_prev_seq = true;
    }
    if (has_prev_epoch && f.vision.target_epoch != prev_epoch) ++epoch_switches;
    prev_epoch = f.vision.target_epoch;
    has_prev_epoch = true;

    if (f.gimbal_command.control_active) ++control_active_count;
    if (f.gimbal_command.fire) {
      ++fire_count;
      fire_ts_ns.push_back(f.now_ns);
    }
    const double v = static_cast<double>(f.robot_state.v_prev_ms);
    v_prev_min = std::min(v_prev_min, v);
    v_prev_max = std::max(v_prev_max, v);
    v_prev_sum += v;
    heat_min = std::min(heat_min, static_cast<double>(f.robot_state.heat_remaining));
  }

  double duration_s = 0.0;
  double effective_hz = 0.0;
  if (n >= 2) {
    const int64_t span_ns = frames.back().now_ns - frames.front().now_ns;
    duration_s = static_cast<double>(span_ns) * 1e-9;
    if (span_ns > 0) {
      effective_hz = static_cast<double>(n - 1) / duration_s;
    }
  }
  double fire_avg_hz = 0.0;
  double min_fire_interval_ms = 0.0;
  if (fire_ts_ns.size() >= 2) {
    const int64_t fire_span = fire_ts_ns.back() - fire_ts_ns.front();
    if (fire_span > 0) {
      fire_avg_hz = static_cast<double>(fire_ts_ns.size() - 1) /
                    (static_cast<double>(fire_span) * 1e-9);
    }
    min_fire_interval_ms = std::numeric_limits<double>::infinity();
    for (std::size_t i = 1; i < fire_ts_ns.size(); ++i) {
      const double dt = static_cast<double>(fire_ts_ns[i] - fire_ts_ns[i - 1]) * 1e-6;
      min_fire_interval_ms = std::min(min_fire_interval_ms, dt);
    }
    if (!std::isfinite(min_fire_interval_ms)) min_fire_interval_ms = 0.0;
  }

  const PercentileReport dt_rep = summarize(dt_ms_values);
  const PercentileReport infer_rep = summarize(infer_ms_values);
  const PercentileReport age_rep = summarize(age_ms_values);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "=== blackbox_inspect report ===\n";
  std::cout << "file: " << opts.input_path << "\n";
  std::cout << "header: magic=RLAIMBB1 version=" << header.version
            << " record_size=" << header.record_size
            << " start_steady_ns=" << header.start_steady_ns << "\n";
  std::cout << "frames: " << n << "\n";
  std::cout << "duration_s: " << duration_s << "\n";
  std::cout << "effective_hz: " << effective_hz << "\n";
  std::cout << "dt_ms: P50=" << dt_rep.p50 << " P95=" << dt_rep.p95 << " P99=" << dt_rep.p99
            << " Max=" << dt_rep.max_v << "\n";
  std::cout << "infer_ms: P50=" << infer_rep.p50 << " P95=" << infer_rep.p95
            << " P99=" << infer_rep.p99 << " Max=" << infer_rep.max_v << "\n";
  std::cout << "vision_valid_ratio: "
            << (n > 0 ? static_cast<double>(valid_target_count) / static_cast<double>(n) : 0.0)
            << " (" << valid_target_count << "/" << n << ")\n";
  std::cout << "vision_age_ms: P50=" << age_rep.p50 << " P95=" << age_rep.p95
            << " P99=" << age_rep.p99 << " Max=" << age_rep.max_v << "\n";
  std::cout << "vision_new_frame_over_max_age_frames: " << new_frame_over_count
            << " (threshold " << new_frame_max_age_ms << " ms)\n";
  std::cout << "vision_stale_over_timeout_frames: " << stale_over_count << " (threshold "
            << stale_timeout_ms << " ms)\n";
  std::cout << "target_epoch_switches: " << epoch_switches << "\n";
  std::cout << "control_active_ratio: "
            << (n > 0 ? static_cast<double>(control_active_count) / static_cast<double>(n)
                      : 0.0)
            << " (" << control_active_count << "/" << n << ")\n";
  std::cout << "fire_count: " << fire_count << "\n";
  std::cout << "fire_avg_hz: " << fire_avg_hz << "\n";
  std::cout << "fire_min_interval_ms: " << min_fire_interval_ms << "\n";
  if (n > 0) {
    std::cout << "v_prev_ms: min=" << v_prev_min << " mean="
              << (v_prev_sum / static_cast<double>(n)) << " max=" << v_prev_max << "\n";
    std::cout << "heat_remaining_min: " << heat_min << "\n";
  } else {
    std::cout << "v_prev_ms: min=0 mean=0 max=0\n";
    std::cout << "heat_remaining_min: 0\n";
  }

  if (!opts.export_csv.empty()) {
    std::ofstream out(opts.export_csv, std::ios::trunc);
    if (!out.is_open()) {
      std::cerr << "[ERROR] cannot open CSV output: " << opts.export_csv << "\n";
      return 1;
    }
    out << "tick,now_ns,frame_seq,vis_valid,vis_age_ms,p0_x,p0_y,p0_z,yaw_imu,pitch_imu,"
           "chassis_pitch,g_x,g_y,g_z,act0,act1,act2,infer_ms,fire_ready,control_active,"
           "yaw_cmd,pitch_cmd,fire,v_prev_ms,heat_remaining\n";
    out << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < n; ++i) {
      const real_aim::BlackBoxFrame& f = frames[i];
      const auto& vis = f.vision;
      const auto& r = f.robot_state;
      const auto& p = f.policy_output;
      const auto& c = f.gimbal_command;
      out << i << ',' << f.now_ns << ',' << vis.frame_seq << ','
          << (vis.has_valid_target ? 1 : 0) << ',' << vision_age_ms(f) << ','
          << vis.plates[0].pnp_pos_norm[0] << ',' << vis.plates[0].pnp_pos_norm[1] << ','
          << vis.plates[0].pnp_pos_norm[2] << ',' << r.yaw_imu_rad << ',' << r.pitch_imu_rad
          << ',' << r.chassis_pitch_tilt_rad << ',' << r.g_body[0] << ',' << r.g_body[1] << ','
          << r.g_body[2] << ',' << p.action_mean[0] << ',' << p.action_mean[1] << ','
          << p.action_mean[2] << ',' << p.infer_ms << ',' << (p.fire_ready ? 1 : 0) << ','
          << (c.control_active ? 1 : 0) << ',' << c.yaw_cmd_rad << ',' << c.pitch_cmd_rad
          << ',' << (c.fire ? 1 : 0) << ',' << r.v_prev_ms << ',' << r.heat_remaining << '\n';
    }
    if (!out.good()) {
      std::cerr << "[ERROR] failed while writing CSV output\n";
      return 1;
    }
    out.close();
    std::cout << "csv_export: " << opts.export_csv << " rows=" << n << "\n";
  }
  return 0;
}
