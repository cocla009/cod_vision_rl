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

constexpr double kPi = 3.14159265358979323846;
constexpr int64_t kNsPerMs = 1'000'000LL;

struct Options {
  std::string input_path;
  std::string config_path;
  std::string mode = "all";
  double max_lag_ms = 150.0;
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
    std::string value;
    try {
      if (arg == "--input") {
        if (!need_value(opts.input_path)) return false;
      } else if (arg == "--config") {
        if (!need_value(opts.config_path)) return false;
      } else if (arg == "--mode") {
        if (!need_value(opts.mode)) return false;
      } else if (arg == "--max-lag-ms") {
        if (!need_value(value)) return false;
        opts.max_lag_ms = std::stod(value);
      } else if (arg == "--help" || arg == "-h") {
        opts.help = true;
        return true;
      } else {
        std::cerr << "Unknown argument: " << arg << "\n";
        return false;
      }
    } catch (const std::exception&) {
      std::cerr << "Invalid numeric value for " << arg << "\n";
      return false;
    }
  }
  return true;
}

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog
            << " --input <file.bbx> [--config <robot_calib.yaml>]"
               " [--mode <all|code|vision-imu|gimbal-cmd|fire>]"
               " [--max-lag-ms 150]\n";
}

double wrap_pi(double angle) {
  const double two_pi = 2.0 * kPi;
  double wrapped = std::fmod(angle + kPi, two_pi);
  if (wrapped < 0.0) wrapped += two_pi;
  return wrapped - kPi;
}

std::vector<double> unwrap_series(const std::vector<double>& angles) {
  std::vector<double> out;
  out.reserve(angles.size());
  if (angles.empty()) return out;
  out.push_back(angles.front());
  for (std::size_t i = 1; i < angles.size(); ++i) {
    const double delta = wrap_pi(angles[i] - angles[i - 1]);
    out.push_back(out.back() + delta);
  }
  return out;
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

struct Stats {
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double max_v = 0.0;
};

Stats summarize(const std::vector<double>& v) {
  Stats s{};
  if (v.empty()) return s;
  s.p50 = percentile(v, 50.0);
  s.p95 = percentile(v, 95.0);
  s.p99 = percentile(v, 99.0);
  s.max_v = *std::max_element(v.begin(), v.end());
  return s;
}

double mean_of(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  double sum = 0.0;
  for (double x : v) sum += x;
  return sum / static_cast<double>(v.size());
}

double std_of(const std::vector<double>& v) {
  if (v.size() < 2) return 0.0;
  const double m = mean_of(v);
  double ss = 0.0;
  for (double x : v) {
    const double d = x - m;
    ss += d * d;
  }
  return std::sqrt(ss / static_cast<double>(v.size()));
}

bool interp_linear(const std::vector<int64_t>& times, const std::vector<double>& values,
                   double t_query, double& out) {
  if (times.empty() || times.size() != values.size()) return false;
  const double first = static_cast<double>(times.front());
  const double last = static_cast<double>(times.back());
  if (t_query < first || t_query > last) return false;
  auto it = std::lower_bound(
      times.begin(), times.end(), t_query,
      [](int64_t a, double b) { return static_cast<double>(a) < b; });
  const std::size_t idx = static_cast<std::size_t>(it - times.begin());
  if (idx == 0) {
    out = values.front();
    return true;
  }
  if (idx >= times.size()) {
    out = values.back();
    return true;
  }
  const double t0 = static_cast<double>(times[idx - 1]);
  const double t1 = static_cast<double>(times[idx]);
  if (!(t1 > t0)) {
    out = values[idx];
    return true;
  }
  const double frac = (t_query - t0) / (t1 - t0);
  out = values[idx - 1] + frac * (values[idx] - values[idx - 1]);
  return true;
}

bool pearson(const std::vector<double>& a, const std::vector<double>& b, double& r) {
  if (a.size() != b.size() || a.size() < 3) return false;
  const double ma = mean_of(a);
  const double mb = mean_of(b);
  double cov = 0.0;
  double va = 0.0;
  double vb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double da = a[i] - ma;
    const double db = b[i] - mb;
    cov += da * db;
    va += da * da;
    vb += db * db;
  }
  if (va <= 1e-18 || vb <= 1e-18) return false;
  r = cov / std::sqrt(va * vb);
  return std::isfinite(r);
}

double parabolic_peak(const std::vector<double>& grid, const std::vector<double>& corr,
                      std::size_t idx) {
  if (grid.empty() || corr.size() != grid.size()) return 0.0;
  if (idx == 0 || idx + 1 >= corr.size()) return grid[idx];
  const double denom = corr[idx - 1] - 2.0 * corr[idx] + corr[idx + 1];
  if (std::abs(denom) < 1e-12) return grid[idx];
  double offset = 0.5 * (corr[idx - 1] - corr[idx + 1]) / denom;
  offset = std::clamp(offset, -1.0, 1.0);
  const double step = grid[idx + 1] - grid[idx];
  return grid[idx] + offset * step;
}

std::string yaw_color_tag(bool ok) {
  return ok ? "[OK]" : "[WARN]";
}

// ------------------------- code mode -------------------------
void analyze_code(const std::vector<real_aim::BlackBoxFrame>& frames,
                  const real_aim::CalibConfig& cfg) {
  std::vector<double> loop_dt_ms;
  std::vector<double> infer_ms;
  std::vector<double> imu_age_ms;
  std::vector<double> vision_new_age_ms;
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const auto& f = frames[i];
    if (i > 0) {
      loop_dt_ms.push_back(
          static_cast<double>(f.now_ns - frames[i - 1].now_ns) * 1e-6);
    }
    if (std::isfinite(f.policy_output.infer_ms)) {
      infer_ms.push_back(static_cast<double>(f.policy_output.infer_ms));
    }
    if (f.robot_state.valid && f.robot_state.rx_ts_ns > 0) {
      imu_age_ms.push_back(
          static_cast<double>(f.now_ns - f.robot_state.rx_ts_ns) * 1e-6);
    }
  }
  uint64_t prev_seq = 0;
  for (const auto& f : frames) {
    if (f.vision.frame_seq != 0 && f.vision.frame_seq != prev_seq) {
      if (f.vision.has_valid_target && f.vision.exposure_ts_ns > 0) {
        vision_new_age_ms.push_back(
            static_cast<double>(f.now_ns - f.vision.exposure_ts_ns) * 1e-6);
      }
      prev_seq = f.vision.frame_seq;
    }
  }

  const Stats dt = summarize(loop_dt_ms);
  const Stats infer = summarize(infer_ms);
  const Stats imu = summarize(imu_age_ms);
  const Stats vis = summarize(vision_new_age_ms);
  std::cout << "--- code ---\n";
  std::cout << "code.loop_dt_ms: P50=" << dt.p50 << " P95=" << dt.p95 << " P99=" << dt.p99
            << " Max=" << dt.max_v << " samples=" << loop_dt_ms.size()
            << " (target policy_period_ms=" << cfg.timing.policy_period_ms << " ms)\n";
  std::cout << "code.infer_ms: P50=" << infer.p50 << " P95=" << infer.p95
            << " P99=" << infer.p99 << " Max=" << infer.max_v
            << " samples=" << infer_ms.size() << "\n";
  std::cout << "code.imu_age_ms: P50=" << imu.p50 << " P95=" << imu.p95 << " P99=" << imu.p99
            << " Max=" << imu.max_v << " samples=" << imu_age_ms.size() << "\n";
  std::cout << "code.vision_new_frame_age_ms: P50=" << vis.p50 << " P95=" << vis.p95
            << " P99=" << vis.p99 << " Max=" << vis.max_v
            << " samples=" << vision_new_age_ms.size() << "\n";
  const bool infer_ok = !infer_ms.empty() && infer.p99 < 1.5;
  const bool vis_ok = !vision_new_age_ms.empty() && vis.p99 <= 50.0;
  const bool imu_ok = !imu_age_ms.empty() && imu.p99 < 50.0;
  std::cout << "code.budget: infer_ms_P99<1.5=" << (infer_ok ? "PASS" : "WARN")
            << " vision_age_P99<=50=" << (vis_ok ? "PASS" : "WARN")
            << " imu_age_P99<50=" << (imu_ok ? "PASS" : "WARN") << "\n";
}

// ------------------------- vision-imu mode -------------------------
void analyze_vision_imu(const std::vector<real_aim::BlackBoxFrame>& frames,
                        const real_aim::CalibConfig& cfg, double max_lag_ms) {
  std::vector<int64_t> x_times;
  std::vector<double> x_raw;
  for (const auto& f : frames) {
    if (!f.robot_state.valid || !std::isfinite(f.robot_state.yaw_imu_rad)) continue;
    // Prefer the IMU packet receive timestamp so the main-loop mailbox age
    // (now_ns - rx_ts_ns) does not bias the vision-IMU timestamp estimate.
    const int64_t ts = f.robot_state.rx_ts_ns > 0 ? f.robot_state.rx_ts_ns : f.now_ns;
    if (!x_times.empty() && ts <= x_times.back()) continue;  // enforce strict monotonicity
    x_times.push_back(ts);
    x_raw.push_back(static_cast<double>(f.robot_state.yaw_imu_rad));
  }
  const std::vector<double> x_unwrapped = unwrap_series(x_raw);

  const double div = cfg.vision.pnp_pos_div_m;
  std::vector<int64_t> t_vis;
  std::vector<double> y_vis;
  uint64_t prev_seq = 0;
  for (const auto& f : frames) {
    if (f.vision.frame_seq == 0 || f.vision.frame_seq == prev_seq) continue;
    prev_seq = f.vision.frame_seq;
    if (!f.vision.plates[0].is_valid() || f.vision.exposure_ts_ns <= 0) continue;
    const double px = static_cast<double>(f.vision.plates[0].pnp_pos_norm[0]) * div;
    const double py = static_cast<double>(f.vision.plates[0].pnp_pos_norm[1]) * div;
    if (!std::isfinite(px) || !std::isfinite(py) || (px * px + py * py) < 1e-12) continue;
    t_vis.push_back(f.vision.exposure_ts_ns);
    y_vis.push_back(-std::atan2(py, px));
  }

  std::cout << "--- vision-imu ---\n";
  if (x_unwrapped.size() < 2 || t_vis.size() < 20) {
    std::cout << "[WARN] insufficient excitation or samples: imu_samples=" << x_unwrapped.size()
              << " vision_samples=" << t_vis.size() << " (need >=20 vision samples)\n";
    return;
  }
  const double std_x = std_of(x_unwrapped);
  const double std_y = std_of(y_vis);
  if (std_x < 0.03 || std_y < 0.03) {
    std::cout << "[WARN] insufficient excitation: std(x)=" << std_x << " std(y)=" << std_y
              << " rad (need >=0.03 rad)\n";
    return;
  }

  const int max_lag_int = static_cast<int>(std::floor(max_lag_ms + 1e-9));
  if (max_lag_int < 0) {
    std::cout << "[WARN] invalid max_lag_ms\n";
    return;
  }
  std::vector<double> dy;
  dy.reserve(t_vis.size() - 1);
  for (std::size_t k = 1; k < t_vis.size(); ++k) {
    dy.push_back(wrap_pi(y_vis[k] - y_vis[k - 1]));
  }

  std::vector<double> grid;
  std::vector<double> corr;
  for (int d = -max_lag_int; d <= max_lag_int; ++d) {
    const double delta_ms = static_cast<double>(d);
    const int64_t delta_ns = static_cast<int64_t>(std::llround(delta_ms * 1e6));
    std::vector<double> dx;
    std::vector<double> dy_used;
    dx.reserve(dy.size());
    dy_used.reserve(dy.size());
    for (std::size_t k = 1; k < t_vis.size(); ++k) {
      const double t1 = static_cast<double>(t_vis[k] - delta_ns);
      const double t0 = static_cast<double>(t_vis[k - 1] - delta_ns);
      double x1 = 0.0;
      double x0 = 0.0;
      if (!interp_linear(x_times, x_unwrapped, t1, x1)) continue;
      if (!interp_linear(x_times, x_unwrapped, t0, x0)) continue;
      dx.push_back(x1 - x0);
      dy_used.push_back(dy[k - 1]);
    }
    double r = 0.0;
    if (pearson(dx, dy_used, r)) {
      grid.push_back(delta_ms);
      corr.push_back(r);
    }
  }
  if (corr.empty()) {
    std::cout << "[WARN] insufficient excitation: no valid correlation samples within lag "
                 "range\n";
    return;
  }
  std::size_t peak_idx = 0;
  for (std::size_t i = 1; i < corr.size(); ++i) {
    if (corr[i] > corr[peak_idx]) peak_idx = i;
  }
  const double bias_ms = parabolic_peak(grid, corr, peak_idx);
  std::cout << "vision_imu.samples=" << y_vis.size() << " std_x=" << std_x
            << " std_y=" << std_y << "\n";
  std::cout << "vision_imu.correlation_peak=" << corr[peak_idx] << " at_delta_ms="
            << grid[peak_idx] << " parabolic_bias_ms=" << bias_ms << "\n";
  std::cout << "--- robot_calib.yaml latency_trim suggestion ---\n";
  std::cout << "tunables:\n";
  std::cout << "  latency_trim:\n";
  std::cout << "    vision_age_bias_ms: " << bias_ms << "\n";
}

// ------------------------- gimbal-cmd mode -------------------------
struct Segment {
  std::vector<int64_t> t;
  std::vector<double> u;
  std::vector<double> m;
};

std::vector<Segment> build_active_segments(
    const std::vector<real_aim::BlackBoxFrame>& frames) {
  std::vector<Segment> segments;
  Segment cur;
  bool in_segment = false;
  auto finalize = [&]() {
    if (in_segment && cur.t.size() >= 2) {
      cur.u = unwrap_series(cur.u);
      cur.m = unwrap_series(cur.m);
      segments.push_back(cur);
    }
    cur = Segment{};
    in_segment = false;
  };
  for (const auto& f : frames) {
    const bool ok = f.gimbal_command.control_active && f.robot_state.valid &&
                    std::isfinite(f.gimbal_command.yaw_cmd_rad) &&
                    std::isfinite(f.robot_state.yaw_imu_rad);
    if (ok) {
      if (!in_segment) {
        cur = Segment{};
        in_segment = true;
      }
      cur.t.push_back(f.now_ns);
      cur.u.push_back(static_cast<double>(f.gimbal_command.yaw_cmd_rad));
      cur.m.push_back(static_cast<double>(f.robot_state.yaw_imu_rad));
    } else if (in_segment) {
      finalize();
    }
  }
  if (in_segment) finalize();
  return segments;
}

void analyze_gimbal_cmd(const std::vector<real_aim::BlackBoxFrame>& frames,
                        const real_aim::CalibConfig& cfg, double max_lag_ms) {
  std::cout << "--- gimbal-cmd ---\n";
  const std::vector<Segment> segments = build_active_segments(frames);
  std::size_t total_samples = 0;
  std::vector<double> all_u;
  std::vector<double> all_dt_ms;
  for (const auto& seg : segments) {
    total_samples += seg.t.size();
    all_u.insert(all_u.end(), seg.u.begin(), seg.u.end());
    for (std::size_t k = 1; k < seg.t.size(); ++k) {
      all_dt_ms.push_back(static_cast<double>(seg.t[k] - seg.t[k - 1]) * 1e-6);
    }
  }
  if (total_samples < 30) {
    std::cout << "[WARN] insufficient excitation or active samples: active_samples="
              << total_samples << " (need >=30 with control_active && state.valid)\n";
    return;
  }
  const double std_u = std_of(all_u);
  if (std_u < 0.02) {
    std::cout << "[WARN] insufficient excitation: std(u)=" << std_u
              << " rad (need >=0.02 rad)\n";
    return;
  }
  std::cout << "gimbal.active_samples=" << total_samples << " segments=" << segments.size()
            << " std_u=" << std_u << " median_dt_ms=" << percentile(all_dt_ms, 50.0) << "\n";

  // 1) Total tracking lag: corr(du(t), dm(t + lag)).
  // du[k] and dm[k] are increments over (t_{k-1} -> t_k], stamped at t_k.
  // Only non-negative lag is searched: a positive peak means the gimbal
  // response dm lags the command increment du (causal direction).
  struct DerivSeries {
    std::vector<int64_t> t;
    std::vector<double> du;
    std::vector<double> dm;
  };
  std::vector<DerivSeries> derivs;
  derivs.reserve(segments.size());
  for (const auto& seg : segments) {
    if (seg.t.size() < 2) continue;
    DerivSeries ds;
    for (std::size_t k = 1; k < seg.t.size(); ++k) {
      ds.t.push_back(seg.t[k]);
      ds.du.push_back(seg.u[k] - seg.u[k - 1]);
      ds.dm.push_back(seg.m[k] - seg.m[k - 1]);
    }
    derivs.push_back(ds);
  }

  const int max_lag_int = static_cast<int>(std::floor(max_lag_ms + 1e-9));
  std::vector<double> lag_grid;
  std::vector<double> lag_corr;
  for (int lag = 0; lag <= max_lag_int; ++lag) {
    const int64_t lag_ns = static_cast<int64_t>(lag) * kNsPerMs;
    std::vector<double> du_vals;
    std::vector<double> dm_vals;
    for (const auto& ds : derivs) {
      for (std::size_t k = 0; k < ds.t.size(); ++k) {
        double dm_shifted = 0.0;
        if (!interp_linear(ds.t, ds.dm, static_cast<double>(ds.t[k] + lag_ns),
                           dm_shifted)) {
          continue;
        }
        du_vals.push_back(ds.du[k]);
        dm_vals.push_back(dm_shifted);
      }
    }
    double r = 0.0;
    if (pearson(du_vals, dm_vals, r)) {
      lag_grid.push_back(static_cast<double>(lag));
      lag_corr.push_back(r);
    }
  }
  if (!lag_corr.empty()) {
    std::size_t peak_idx = 0;
    for (std::size_t i = 1; i < lag_corr.size(); ++i) {
      if (lag_corr[i] > lag_corr[peak_idx]) peak_idx = i;
    }
    const double total_lag = parabolic_peak(lag_grid, lag_corr, peak_idx);
    const double baked_ff = cfg.active_model() != nullptr
                                ? cfg.active_model()->baked_scalars.dt_aim_ff_ms
                                : real_aim::ModelBakedScalarsConfig{}.dt_aim_ff_ms;
    const bool closer_ff12 = std::abs(total_lag - 12.0) <= std::abs(total_lag - 25.0);
    std::cout << "gimbal.total_lag_ms=" << total_lag
              << " correlation_peak=" << lag_corr[peak_idx] << " baked_dt_aim_ff_ms="
              << baked_ff << " suggested_model="
              << (closer_ff12 ? "ff12_tuned (12 ms)" : "raw_ff25 (25 ms)") << "\n";
  } else {
    std::cout << "[WARN] insufficient excitation: total tracking lag correlation unavailable\n";
  }

  // 2) Closed-form first-order servo + pure transport delay fit.
  double best_mse = std::numeric_limits<double>::infinity();
  int best_tau_d = 0;
  double best_alpha = 0.0;
  int best_count = 0;
  for (int tau_d = 0; tau_d <= 30; ++tau_d) {
    const int64_t tau_ns = static_cast<int64_t>(tau_d) * kNsPerMs;
    double sxx = 0.0;
    double sxy = 0.0;
    double syy = 0.0;
    int count = 0;
    for (const auto& seg : segments) {
      for (std::size_t k = 1; k < seg.t.size(); ++k) {
        // Main loop order: at tick k it first reads m[k], then sends u[k].
        // Thus the control input driving m[k-1] -> m[k] is the command sent
        // at t_{k-1} - tau_d (not t_k - tau_d).
        double u_delayed = 0.0;
        if (!interp_linear(seg.t, seg.u,
                           static_cast<double>(seg.t[k - 1] - tau_ns), u_delayed)) {
          continue;
        }
        const double dm = seg.m[k] - seg.m[k - 1];
        const double x = u_delayed - seg.m[k - 1];
        if (!std::isfinite(dm) || !std::isfinite(x)) continue;
        sxx += x * x;
        sxy += x * dm;
        syy += dm * dm;
        ++count;
      }
    }
    if (count < 10 || sxx <= 1e-12) continue;
    const double alpha_raw = sxy / sxx;
    const double alpha = std::clamp(alpha_raw, 1e-6, 1.0);
    double sse = syy - 2.0 * alpha * sxy + alpha * alpha * sxx;
    if (sse < 0.0 && sse > -1e-9) sse = 0.0;
    const double mse = sse / static_cast<double>(count);
    if (mse < best_mse) {
      best_mse = mse;
      best_tau_d = tau_d;
      best_alpha = alpha;
      best_count = count;
    }
  }
  if (!std::isfinite(best_mse)) {
    std::cout << "[WARN] insufficient excitation: servo fit failed\n";
    return;
  }
  const double dt_ms = percentile(all_dt_ms, 50.0);
  double tau_motor_ms = 0.0;
  if (best_alpha > 0.0 && best_alpha < 0.999 && dt_ms > 0.0) {
    tau_motor_ms = -dt_ms / std::log(1.0 - best_alpha);
  }
  std::cout << "gimbal.servo_fit: tau_d_ms=" << best_tau_d << " alpha=" << best_alpha
            << " mse=" << best_mse << " samples=" << best_count
            << " servo_dt_ms=" << dt_ms << " tau_motor_ms=" << tau_motor_ms << "\n";
  const bool dr_ok = best_tau_d >= 3 && best_tau_d <= 9;
  std::cout << yaw_color_tag(dr_ok) << " host_to_mcu_ms estimate "
            << (dr_ok ? "is within" : "is outside") << " training DR [3, 9] ms\n";
  std::cout << "--- robot_calib.yaml timing action_and_fire suggestion ---\n";
  std::cout << "timing:\n";
  std::cout << "  action_and_fire:\n";
  std::cout << "    host_to_mcu_ms: " << best_tau_d << "\n";
}

// ------------------------- fire mode -------------------------
void analyze_fire(const std::vector<real_aim::BlackBoxFrame>& frames) {
  std::vector<double> intervals_ms;
  for (std::size_t i = 0; i < frames.size(); ++i) {
    if (!frames[i].gimbal_command.fire) continue;
    const int64_t t_fire = frames[i].now_ns;
    for (std::size_t j = i + 1; j < frames.size(); ++j) {
      const int64_t dt_ns = frames[j].now_ns - t_fire;
      if (dt_ns > 500LL * kNsPerMs) break;
      const float prev_v = frames[j - 1].robot_state.v_prev_ms;
      const float cur_v = frames[j].robot_state.v_prev_ms;
      if (!std::isfinite(prev_v) || !std::isfinite(cur_v)) continue;
      if (std::fabs(static_cast<double>(cur_v - prev_v)) > 1e-4) {
        intervals_ms.push_back(static_cast<double>(dt_ns) * 1e-6);
        break;
      }
    }
  }
  std::cout << "--- fire ---\n";
  if (intervals_ms.empty()) {
    std::cout << "[WARN] fire: no cmd.fire -> v_prev_ms change interval found within 500 ms\n";
  } else {
    const double min_v = *std::min_element(intervals_ms.begin(), intervals_ms.end());
    const double max_v = *std::max_element(intervals_ms.begin(), intervals_ms.end());
    const double median_v = percentile(intervals_ms, 50.0);
    std::cout << "fire.samples=" << intervals_ms.size() << " min_ms=" << min_v
              << " median_ms=" << median_v << " max_ms=" << max_v << "\n";
  }
  std::cout << "fire.note: trigger_to_exit_delay_ms training DR is [28, 42] ms; precise "
               "exit delay must be calibrated with 240 fps slow-motion video.\n";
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
  if (opts.mode != "all" && opts.mode != "code" && opts.mode != "vision-imu" &&
      opts.mode != "gimbal-cmd" && opts.mode != "fire") {
    std::cerr << "Invalid --mode: " << opts.mode
              << " (expected all|code|vision-imu|gimbal-cmd|fire)\n";
    return 2;
  }
  if (!(opts.max_lag_ms > 0.0)) {
    std::cerr << "--max-lag-ms must be > 0\n";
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

  std::ifstream in(opts.input_path, std::ios::binary);
  if (!in.is_open()) {
    std::cerr << "Failed to open blackbox file: " << opts.input_path << "\n";
    return 1;
  }
  real_telemetry::BlackBoxFileHeader header{};
  in.read(reinterpret_cast<char*>(&header), static_cast<std::streamsize>(sizeof(header)));
  if (in.gcount() != static_cast<std::streamsize>(sizeof(header))) {
    std::cerr << "[ERROR] empty or truncated file (missing BlackBoxFileHeader)\n";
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
  if (frames.empty()) {
    std::cerr << "[ERROR] file contains no frames\n";
    return 1;
  }

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "=== calib_latency ===\n";
  std::cout << "file: " << opts.input_path << " frames=" << frames.size()
            << " mode=" << opts.mode << " max_lag_ms=" << opts.max_lag_ms << "\n";

  const bool run_code = (opts.mode == "all" || opts.mode == "code");
  const bool run_vi = (opts.mode == "all" || opts.mode == "vision-imu");
  const bool run_gim = (opts.mode == "all" || opts.mode == "gimbal-cmd");
  const bool run_fire = (opts.mode == "all" || opts.mode == "fire");

  if (run_code) analyze_code(frames, cfg);
  if (run_vi) analyze_vision_imu(frames, cfg, opts.max_lag_ms);
  if (run_gim) analyze_gimbal_cmd(frames, cfg, opts.max_lag_ms);
  if (run_fire) analyze_fire(frames);
  return 0;
}
