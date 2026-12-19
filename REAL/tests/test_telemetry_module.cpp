#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "telemetry/blackbox_format.hpp"
#include "telemetry/blackbox_logger.hpp"
#include "telemetry/rerun_bridge.hpp"

namespace {

using real_aim::BlackBoxFrame;
using real_aim::CalibConfig;
using real_telemetry::BlackBoxFileHeader;
using real_telemetry::BlackBoxLogger;
using real_telemetry::TelemetryStats;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";     \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

bool nearf(float a, float b, float tol = 1e-3f) {
  return std::fabs(a - b) <= tol;
}

std::filesystem::path make_temp_dir(const std::string& tag) {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("real_telemetry_test_" + tag + "_" + std::to_string(ns));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  ec.clear();
  std::filesystem::create_directories(dir, ec);
  return dir;
}

bool test_async_write_and_readback(const CalibConfig& base) {
  CalibConfig cfg = base;
  const std::filesystem::path tmp = make_temp_dir("normal");
  cfg.runtime.blackbox_log.enabled = true;
  cfg.runtime.blackbox_log.output_dir = tmp.string();
  cfg.runtime.blackbox_log.flush_interval_steps = 10;

  BlackBoxLogger logger(cfg, 2048);
  CHECK(logger.start("unit"));
  const std::string path = logger.active_file_path();
  CHECK(!path.empty());

  std::vector<BlackBoxFrame> frames(250);
  for (int i = 0; i < 250; ++i) {
    BlackBoxFrame& f = frames[static_cast<std::size_t>(i)];
    f = BlackBoxFrame{};
    f.now_ns = 1'000'000LL + static_cast<int64_t>(i) * 10'000'000LL;
    f.vision.frame_seq = static_cast<uint64_t>(i + 1);
    f.vision.exposure_ts_ns = f.now_ns - 20'000'000LL;
    f.vision.plates[0].valid = 1.0f;
    f.vision.plates[0].corners_norm[0] = 0.01f * static_cast<float>(i);
    f.vision.armor_size = 0.135f;
    f.vision.cls_onehot = {{1.0f, 0.0f, 0.0f}};
    f.vision.target_epoch = static_cast<uint64_t>(i / 50 + 1);
    f.vision.has_valid_target = (i % 3) != 0;
    f.robot_state.rx_ts_ns = f.now_ns - 5'000'000LL;
    f.robot_state.valid = true;
    f.robot_state.yaw_imu_rad = 0.001f * static_cast<float>(i);
    f.robot_state.pitch_imu_rad = 0.02f;
    f.policy_output.action_mean = {{0.1f, -0.2f, 0.3f}};
    f.policy_output.infer_ms = 0.5f + 0.01f * static_cast<float>(i);
    f.policy_output.fire_ready = (i % 5) == 0;
    f.policy_output.cooldown_steps = i % 6;
    f.gimbal_command.control_active = true;
    f.gimbal_command.yaw_cmd_rad = 0.002f * static_cast<float>(i);
    f.gimbal_command.pitch_cmd_rad = 0.03f;
    f.gimbal_command.fire = (i % 5) == 0;
    CHECK(logger.record(f));
  }
  logger.stop();
  logger.stop();  // idempotent

  const TelemetryStats stats = logger.get_stats();
  CHECK(stats.frames_recorded == 250);
  CHECK(stats.frames_written == 250);
  CHECK(stats.frames_dropped == 0);

  std::ifstream in(path, std::ios::binary);
  CHECK(in.is_open());
  BlackBoxFileHeader hdr{};
  in.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
  CHECK(in.gcount() == static_cast<std::streamsize>(sizeof(hdr)));
  CHECK(std::memcmp(hdr.magic, "RLAIMBB1", 8) == 0);
  CHECK(hdr.version == real_telemetry::kBlackBoxVersion);
  CHECK(hdr.record_size == sizeof(BlackBoxFrame));
  CHECK(hdr.start_steady_ns > 0);
  for (uint8_t b : hdr.reserved) CHECK(b == 0);

  for (int i = 0; i < 250; ++i) {
    BlackBoxFrame got{};
    in.read(reinterpret_cast<char*>(&got), static_cast<std::streamsize>(sizeof(got)));
    CHECK(in.gcount() == static_cast<std::streamsize>(sizeof(got)));
    const BlackBoxFrame& exp = frames[static_cast<std::size_t>(i)];
    CHECK(got.now_ns == exp.now_ns);
    CHECK(got.vision.frame_seq == exp.vision.frame_seq);
    CHECK(got.vision.exposure_ts_ns == exp.vision.exposure_ts_ns);
    CHECK(got.vision.plates[0].valid == exp.vision.plates[0].valid);
    CHECK(got.vision.plates[0].corners_norm[0] == exp.vision.plates[0].corners_norm[0]);
    CHECK(got.vision.armor_size == exp.vision.armor_size);
    CHECK(got.vision.cls_onehot == exp.vision.cls_onehot);
    CHECK(got.vision.target_epoch == exp.vision.target_epoch);
    CHECK(got.vision.has_valid_target == exp.vision.has_valid_target);
    CHECK(got.robot_state.rx_ts_ns == exp.robot_state.rx_ts_ns);
    CHECK(got.robot_state.valid == exp.robot_state.valid);
    CHECK(got.robot_state.yaw_imu_rad == exp.robot_state.yaw_imu_rad);
    CHECK(got.robot_state.pitch_imu_rad == exp.robot_state.pitch_imu_rad);
    CHECK(got.policy_output.action_mean == exp.policy_output.action_mean);
    CHECK(got.policy_output.infer_ms == exp.policy_output.infer_ms);
    CHECK(got.policy_output.fire_ready == exp.policy_output.fire_ready);
    CHECK(got.policy_output.cooldown_steps == exp.policy_output.cooldown_steps);
    CHECK(got.gimbal_command.control_active == exp.gimbal_command.control_active);
    CHECK(got.gimbal_command.yaw_cmd_rad == exp.gimbal_command.yaw_cmd_rad);
    CHECK(got.gimbal_command.pitch_cmd_rad == exp.gimbal_command.pitch_cmd_rad);
    CHECK(got.gimbal_command.fire == exp.gimbal_command.fire);
  }
  char extra = 0;
  in.read(&extra, 1);
  CHECK(in.gcount() == 0);
  in.close();

  CHECK(std::filesystem::file_size(path) ==
        sizeof(BlackBoxFileHeader) + 250 * sizeof(BlackBoxFrame));

  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  return true;
}

bool test_ring_overflow_and_stats(const CalibConfig& base) {
  CalibConfig cfg = base;
  const std::filesystem::path tmp = make_temp_dir("ring");
  cfg.runtime.blackbox_log.enabled = true;
  cfg.runtime.blackbox_log.output_dir = tmp.string();
  cfg.runtime.blackbox_log.flush_interval_steps = 1000;

  BlackBoxLogger logger(cfg, 8);
  CHECK(logger.start("ring"));
  const int kFrames = 200;
  int false_returns = 0;

  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kFrames; ++i) {
    BlackBoxFrame f{};
    f.now_ns = i;
    f.policy_output.infer_ms = static_cast<float>(i + 1);
    if (!logger.record(f)) {
      ++false_returns;
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  logger.stop();

  const TelemetryStats stats = logger.get_stats();
  CHECK(stats.frames_recorded == static_cast<uint64_t>(kFrames));
  CHECK(stats.frames_written + stats.frames_dropped == stats.frames_recorded);
  CHECK(stats.frames_written <= static_cast<uint64_t>(kFrames));
  CHECK(false_returns == static_cast<int>(stats.frames_dropped));
  CHECK(elapsed_ms < 100.0);  // record() never blocks on disk I/O

  // Latency stats over all recorded frames (values 1..200), linear percentile.
  CHECK(nearf(stats.infer_ms_p50, 100.5f, 0.05f));
  CHECK(nearf(stats.infer_ms_p95, 190.05f, 0.05f));
  CHECK(nearf(stats.infer_ms_p99, 198.01f, 0.05f));
  CHECK(nearf(stats.infer_ms_max, 200.0f, 1e-3f));

  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  return true;
}

bool test_disabled_silent_mode(const CalibConfig& base) {
  CalibConfig cfg = base;
  const std::filesystem::path tmp_parent = std::filesystem::temp_directory_path();
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count();
  const std::filesystem::path tmp =
      tmp_parent / ("real_telemetry_disabled_" + std::to_string(ns));
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  ec.clear();

  cfg.runtime.blackbox_log.enabled = false;
  cfg.runtime.blackbox_log.output_dir = tmp.string();

  BlackBoxLogger logger(cfg, 8);
  CHECK(logger.start("disabled"));
  CHECK(logger.active_file_path().empty());

  BlackBoxFrame f{};
  f.now_ns = 42;
  f.policy_output.infer_ms = 0.25f;
  for (int i = 0; i < 10; ++i) {
    CHECK(logger.record(f));
  }
  logger.stop();
  logger.stop();

  CHECK(!std::filesystem::exists(tmp));
  const TelemetryStats stats = logger.get_stats();
  CHECK(stats.frames_recorded == 10);
  CHECK(stats.frames_written == 0);
  CHECK(stats.frames_dropped == 0);
  std::filesystem::remove_all(tmp, ec);
  return true;
}

// push_frame/push_image_jpeg are intentionally non-blocking: if the worker
// briefly holds the mutex, the push is dropped and counted.  Tests that need
// exact delivery retry until a push is accepted while verifying that every
// rejected attempt was counted in dropped_packets.
template <typename PushFn>
bool push_until_accepted(real_telemetry::RerunBridge& bridge, PushFn push,
                         int* retry_count = nullptr) {
  for (int attempt = 0; attempt < 1000; ++attempt) {
    const uint64_t before = bridge.stats().dropped_packets;
    push();
    if (bridge.stats().dropped_packets == before) return true;
    if (retry_count != nullptr) ++(*retry_count);
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return false;
}

bool test_rerun_bridge_udp_loopback(const CalibConfig&) {
  const int recv_fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  CHECK(recv_fd >= 0);
  sockaddr_in bind_addr{};
  bind_addr.sin_family = AF_INET;
  bind_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bind_addr.sin_port = 0;
  CHECK(::bind(recv_fd, reinterpret_cast<sockaddr*>(&bind_addr), sizeof(bind_addr)) == 0);
  socklen_t addr_len = sizeof(bind_addr);
  CHECK(::getsockname(recv_fd, reinterpret_cast<sockaddr*>(&bind_addr), &addr_len) == 0);
  const uint16_t port = ntohs(bind_addr.sin_port);
  CHECK(port != 0);
  timeval tv{};
  tv.tv_sec = 2;
  tv.tv_usec = 0;
  CHECK(::setsockopt(recv_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0);

  real_telemetry::RerunBridge bridge;
  CHECK(bridge.start("127.0.0.1", port));
  CHECK(bridge.is_running());

  real_aim::BlackBoxFrame frame{};
  frame.now_ns = 123456789LL;
  frame.vision.frame_seq = 7;
  frame.vision.exposure_ts_ns = 123000000LL;
  frame.vision.plates[0].valid = 1.0f;
  frame.vision.plates[0].pnp_pos_norm[0] = 0.25f;
  frame.vision.has_valid_target = true;
  frame.robot_state.valid = true;
  frame.robot_state.yaw_imu_rad = 0.25f;
  frame.robot_state.pitch_imu_rad = -0.1f;
  frame.policy_output.action_mean = {{0.1f, -0.2f, 0.3f}};
  frame.policy_output.est_pred[0] = 0.25f;
  frame.policy_output.infer_ms = 1.5f;
  frame.gimbal_command.control_active = true;
  frame.gimbal_command.yaw_cmd_rad = 0.2f;
  frame.gimbal_command.fire = true;

  std::vector<uint8_t> jpeg(3000);
  for (std::size_t i = 0; i < jpeg.size(); ++i) {
    jpeg[i] = static_cast<uint8_t>((i * 7 + 3) & 0xFF);
  }
  const int64_t img_ts = 987654321LL;
  int push_retries = 0;
  CHECK(push_until_accepted(bridge, [&]() { bridge.push_frame(frame); },
                            &push_retries));
  CHECK(push_until_accepted(
      bridge,
      [&]() {
        bridge.push_image_jpeg(real_telemetry::kRerunChanDetectedImage, img_ts,
                               jpeg);
      },
      &push_retries));

  bool got_frame = false;
  real_aim::BlackBoxFrame got{};
  std::array<std::vector<uint8_t>, 3> img_chunks{};
  int img_chunks_received = 0;
  uint32_t img_seq = 0;
  uint32_t frame_seq_id = 0;
  int packets = 0;
  while (packets < 4) {
    std::array<uint8_t, 2048> buf{};
    const ssize_t n = ::recvfrom(recv_fd, buf.data(), buf.size(), 0, nullptr, nullptr);
    if (n < 0) break;
    CHECK(n >= static_cast<ssize_t>(sizeof(real_telemetry::RerunPacketHeader)));
    real_telemetry::RerunPacketHeader hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    CHECK(std::memcmp(hdr.magic, "RLRR", 4) == 0);
    CHECK(hdr.payload_len <= real_telemetry::kRerunMaxChunkPayload);
    CHECK(static_cast<std::size_t>(n) == sizeof(hdr) + hdr.payload_len);
    CHECK(hdr.total_chunks >= 1 && hdr.chunk_idx < hdr.total_chunks);
    ++packets;
    if (hdr.msg_type == real_telemetry::kRerunMsgBlackBoxFrame) {
      CHECK(hdr.channel == 0);
      CHECK(hdr.total_chunks == 1 && hdr.chunk_idx == 0);
      CHECK(hdr.payload_len == sizeof(real_aim::BlackBoxFrame));
      CHECK(hdr.ts_ns == frame.now_ns);
      std::memcpy(&got, buf.data() + sizeof(hdr), sizeof(got));
      frame_seq_id = hdr.seq_id;
      got_frame = true;
    } else if (hdr.msg_type == real_telemetry::kRerunMsgJpegImage) {
      CHECK(hdr.channel == real_telemetry::kRerunChanDetectedImage);
      CHECK(hdr.ts_ns == img_ts);
      CHECK(hdr.total_chunks == 3);
      if (img_chunks_received == 0) {
        img_seq = hdr.seq_id;
      } else {
        CHECK(hdr.seq_id == img_seq);
      }
      CHECK(hdr.chunk_idx < img_chunks.size());
      img_chunks[hdr.chunk_idx].assign(buf.begin() + sizeof(hdr),
                                       buf.begin() + sizeof(hdr) + hdr.payload_len);
      ++img_chunks_received;
    } else {
      CHECK(false);
    }
  }
  bridge.stop();
  ::close(recv_fd);
  CHECK(!bridge.is_running());
  CHECK(got_frame);
  CHECK(packets == 4);
  CHECK(img_chunks_received == 3);
  CHECK(frame_seq_id != img_seq);
  CHECK(std::memcmp(&got, &frame, sizeof(frame)) == 0);
  std::vector<uint8_t> reassembled;
  reassembled.reserve(3000);
  for (const auto& chunk : img_chunks) {
    reassembled.insert(reassembled.end(), chunk.begin(), chunk.end());
  }
  CHECK(reassembled.size() == 3000);
  CHECK(reassembled == jpeg);

  const real_telemetry::RerunBridgeStats stats = bridge.stats();
  CHECK(stats.frames_sent == 1);
  CHECK(stats.images_sent == 1);
  CHECK(stats.udp_packets_sent == 4);
  CHECK(stats.dropped_packets == static_cast<uint64_t>(push_retries));
  CHECK(stats.send_errors == 0);
  return true;
}

int bind_loopback_udp(uint16_t& port) {
  const int recv_fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  if (recv_fd < 0) return -1;
  int rcvbuf = 4 * 1024 * 1024;
  (void)::setsockopt(recv_fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
  sockaddr_in bind_addr{};
  bind_addr.sin_family = AF_INET;
  bind_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bind_addr.sin_port = 0;
  if (::bind(recv_fd, reinterpret_cast<sockaddr*>(&bind_addr), sizeof(bind_addr)) != 0) {
    ::close(recv_fd);
    return -1;
  }
  socklen_t addr_len = sizeof(bind_addr);
  if (::getsockname(recv_fd, reinterpret_cast<sockaddr*>(&bind_addr), &addr_len) != 0) {
    ::close(recv_fd);
    return -1;
  }
  port = ntohs(bind_addr.sin_port);
  if (port == 0) {
    ::close(recv_fd);
    return -1;
  }
  timeval tv{};
  tv.tv_sec = 2;
  tv.tv_usec = 0;
  if (::setsockopt(recv_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) {
    ::close(recv_fd);
    return -1;
  }
  return recv_fd;
}

bool test_rerun_bridge_overwrite_queue(const CalibConfig&) {
  uint16_t port = 0;
  const int recv_fd = bind_loopback_udp(port);
  CHECK(recv_fd >= 0);

  real_telemetry::RerunBridge bridge;
  CHECK(bridge.start("127.0.0.1", port));

  // Occupy the worker with a multi-chunk image so that the burst of frames
  // below deterministically hits the overwrite slots (capacity 2).
  std::vector<uint8_t> blocker(100 * real_telemetry::kRerunMaxChunkPayload, 0x5A);
  CHECK(push_until_accepted(bridge, [&]() {
    bridge.push_image_jpeg(real_telemetry::kRerunChanRawImage, 1, blocker);
  }));
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  const uint64_t dropped_before_burst = bridge.stats().dropped_packets;

  constexpr int kFrames = 1000;
  for (int i = 0; i < kFrames; ++i) {
    real_aim::BlackBoxFrame f{};
    f.now_ns = static_cast<int64_t>(i);
    f.vision.frame_seq = static_cast<uint64_t>(i + 1);
    bridge.push_frame(f);
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (std::chrono::steady_clock::now() < deadline) {
    const real_telemetry::RerunBridgeStats st = bridge.stats();
    const uint64_t burst_drops = st.dropped_packets - dropped_before_burst;
    if (st.frames_sent + burst_drops >= static_cast<uint64_t>(kFrames)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  bridge.stop();
  ::close(recv_fd);

  const real_telemetry::RerunBridgeStats stats = bridge.stats();
  const uint64_t burst_drops = stats.dropped_packets - dropped_before_burst;
  // Latest-frame overwrite keeps only the newest 2 slots; the burst of 1000
  // must not accumulate a deep FIFO backlog.
  CHECK(stats.frames_sent <= 8);
  CHECK(burst_drops >= static_cast<uint64_t>(kFrames - 8));
  CHECK(stats.frames_sent + burst_drops <= static_cast<uint64_t>(kFrames));
  return true;
}

bool test_rerun_bridge_image_channel_slots(const CalibConfig&) {
  uint16_t port = 0;
  const int recv_fd = bind_loopback_udp(port);
  CHECK(recv_fd >= 0);

  real_telemetry::RerunBridge bridge;
  CHECK(bridge.start("127.0.0.1", port));

  // Blocker on raw channel: occupy the worker across several chunks.
  std::vector<uint8_t> blocker(40 * real_telemetry::kRerunMaxChunkPayload, 0x11);
  const int64_t blocker_ts = 100;
  CHECK(push_until_accepted(bridge, [&]() {
    bridge.push_image_jpeg(real_telemetry::kRerunChanRawImage, blocker_ts, blocker);
  }));
  // Wait for the first chunk of the blocker before enqueuing overwrite tests.
  {
    std::array<uint8_t, 2048> buf{};
    const ssize_t n = ::recvfrom(recv_fd, buf.data(), buf.size(), 0, nullptr, nullptr);
    CHECK(n >= static_cast<ssize_t>(sizeof(real_telemetry::RerunPacketHeader)));
    real_telemetry::RerunPacketHeader hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    CHECK(std::memcmp(hdr.magic, "RLRR", 4) == 0);
    CHECK(hdr.msg_type == real_telemetry::kRerunMsgJpegImage);
    CHECK(hdr.channel == real_telemetry::kRerunChanRawImage);
    CHECK(hdr.ts_ns == blocker_ts);
  }

  auto make_img = [](uint8_t seed) {
    std::vector<uint8_t> bytes(900);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = static_cast<uint8_t>((i + seed * 31) & 0xFF);
    }
    return bytes;
  };
  const int64_t det_ts = 301;
  const int64_t raw1_ts = 201;
  const int64_t raw2_ts = 202;
  CHECK(push_until_accepted(bridge, [&]() {
    bridge.push_image_jpeg(real_telemetry::kRerunChanDetectedImage, det_ts,
                           make_img(3));
  }));
  CHECK(push_until_accepted(bridge, [&]() {
    bridge.push_image_jpeg(real_telemetry::kRerunChanRawImage, raw1_ts,
                           make_img(1));
  }));
  const uint64_t dropped_before_overwrite = bridge.stats().dropped_packets;
  bridge.push_image_jpeg(real_telemetry::kRerunChanRawImage, raw2_ts, make_img(2));

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (std::chrono::steady_clock::now() < deadline) {
    if (bridge.stats().images_sent >= 3) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  bridge.stop();

  int total_packets = 1;  // blocker first chunk already consumed above
  bool saw_det = false;
  bool saw_raw2 = false;
  bool saw_raw1 = false;
  for (;;) {
    std::array<uint8_t, 2048> buf{};
    const ssize_t n =
        ::recvfrom(recv_fd, buf.data(), buf.size(), MSG_DONTWAIT, nullptr, nullptr);
    if (n < 0) break;
    ++total_packets;
    CHECK(n >= static_cast<ssize_t>(sizeof(real_telemetry::RerunPacketHeader)));
    real_telemetry::RerunPacketHeader hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    CHECK(std::memcmp(hdr.magic, "RLRR", 4) == 0);
    if (hdr.msg_type != real_telemetry::kRerunMsgJpegImage) continue;
    if (hdr.chunk_idx != 0) continue;
    if (hdr.ts_ns == det_ts && hdr.channel == real_telemetry::kRerunChanDetectedImage) {
      saw_det = true;
    }
    if (hdr.ts_ns == raw2_ts && hdr.channel == real_telemetry::kRerunChanRawImage) {
      saw_raw2 = true;
    }
    if (hdr.ts_ns == raw1_ts && hdr.channel == real_telemetry::kRerunChanRawImage) {
      saw_raw1 = true;
    }
  }
  ::close(recv_fd);

  const real_telemetry::RerunBridgeStats stats = bridge.stats();
  CHECK(stats.images_sent == 3);   // blocker + latest raw + detected
  CHECK(stats.dropped_packets == dropped_before_overwrite + 1);  // raw1 overwritten
  CHECK(saw_det);
  CHECK(saw_raw2);
  CHECK(!saw_raw1);  // detected slot must not evict raw, raw must not evict detected
  CHECK(total_packets == 40 + 2);  // blocker 40 chunks + 2 sent single-chunk images
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cfg_path = (argc > 1) ? argv[1] : "configs/robot_calib.yaml";
  CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(cfg_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config " << cfg_path << ": " << e.what() << "\n";
    return 2;
  }

  struct Case {
    const char* name;
    bool (*fn)(const CalibConfig&);
  };
  const Case cases[] = {
      {"async_write_readback", test_async_write_and_readback},
      {"ring_overflow_stats", test_ring_overflow_and_stats},
      {"disabled_silent", test_disabled_silent_mode},
      {"rerun_bridge_loopback", test_rerun_bridge_udp_loopback},
      {"rerun_bridge_overwrite_queue", test_rerun_bridge_overwrite_queue},
      {"rerun_bridge_image_channel_slots", test_rerun_bridge_image_channel_slots},
  };
  int passed = 0;
  int total = 0;
  for (const auto& c : cases) {
    ++total;
    const bool ok = c.fn(cfg);
    if (ok) {
      ++passed;
      std::cout << "[PASS] telemetry/" << c.name << "\n";
    } else {
      std::cerr << "[FAIL] telemetry/" << c.name << "\n";
    }
  }
  std::cout << "telemetry_module: " << passed << "/" << total << " passed\n";
  return (passed == total) ? 0 : 1;
}
