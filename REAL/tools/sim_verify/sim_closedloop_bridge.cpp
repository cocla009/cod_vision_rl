// Lightweight stdin/stdout binary bridge for SIM closed-loop equivalence tests.
// Links only real_common + real_policy + real_control (no OpenCV/camera/serial).
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <type_traits>

#include <unistd.h>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "control/safety_guard.hpp"
#include "policy/obs_assembler.hpp"
#include "policy/policy_runner.hpp"

namespace {

constexpr uint32_t kMagicReset = 0x52535431u;  // "RST1"
constexpr uint32_t kMagicStep = 0x53545031u;   // "STP1"
constexpr uint32_t kMagicQuit = 0x51554954u;   // "QUIT"
constexpr uint32_t kReplyOk = 0x4F4B3030u;     // "OK00"

static_assert(sizeof(real_aim::PlateObs18) == 72, "PlateObs18 layout must be 72 bytes");
static_assert(sizeof(real_aim::VisionPacket) == 272, "VisionPacket layout must be 272 bytes");
static_assert(sizeof(real_aim::RobotState) == 80, "RobotState layout must be 80 bytes");
static_assert(sizeof(real_aim::GimbalCommand) == 16, "GimbalCommand layout must be 16 bytes");
static_assert(sizeof(real_aim::PolicyOutput) == 84, "PolicyOutput layout must be 84 bytes");
static_assert(std::is_trivially_copyable<real_aim::VisionPacket>::value,
              "VisionPacket must be trivially copyable for raw binary IPC");
static_assert(std::is_trivially_copyable<real_aim::RobotState>::value,
              "RobotState must be trivially copyable for raw binary IPC");
static_assert(std::is_trivially_copyable<real_aim::GimbalCommand>::value,
              "GimbalCommand must be trivially copyable for raw binary IPC");
static_assert(std::is_trivially_copyable<real_aim::PolicyOutput>::value,
              "PolicyOutput must be trivially copyable for raw binary IPC");
static_assert(real_policy::kObsDim == 78, "Obs dimension must be 78");
static_assert(real_policy::kActionDim == 3, "Action dimension must be 3");
static_assert(real_policy::kEstPredDim == 15, "EstPred dimension must be 15");

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog
            << " [--config <path>] [--help]\n"
               "Binary stdin/stdout protocol (little-endian, x86_64 struct layout):\n"
               "  uint32 RST1 -> uint32 ok\n"
               "  uint32 STP1 + int64 now_ns + VisionPacket(272B) + RobotState(80B)"
               " -> uint32 ok + GimbalCommand(16B) + PolicyOutput(84B) + float last_obs[78](312B)\n"
               "  uint32 QUIT -> clean exit 0\n";
}

// Returns true when all n bytes were read. On EOF before any byte, sets
// *clean_eof=true (when non-null) so an idle request boundary can exit cleanly.
bool read_exact(void* dst, std::size_t n, bool* clean_eof) {
  unsigned char* out = static_cast<unsigned char*>(dst);
  std::size_t got = 0;
  while (got < n) {
    const ssize_t r = ::read(STDIN_FILENO, out + got, n - got);
    if (r > 0) {
      got += static_cast<std::size_t>(r);
      continue;
    }
    if (r == 0) {
      if (got == 0 && clean_eof != nullptr) {
        *clean_eof = true;
      }
      return false;
    }
    if (errno == EINTR) {
      continue;
    }
    std::cerr << "[sim_closedloop_bridge] stdin read error: " << std::strerror(errno)
              << "\n";
    return false;
  }
  return true;
}

bool write_exact(const void* src, std::size_t n) {
  const unsigned char* in = static_cast<const unsigned char*>(src);
  std::size_t sent = 0;
  while (sent < n) {
    const ssize_t w = ::write(STDOUT_FILENO, in + sent, n - sent);
    if (w > 0) {
      sent += static_cast<std::size_t>(w);
      continue;
    }
    if (w < 0 && errno == EINTR) {
      continue;
    }
    std::cerr << "[sim_closedloop_bridge] stdout write error: "
              << (w < 0 ? std::strerror(errno) : "zero write") << "\n";
    return false;
  }
  return true;
}

bool write_ok() {
  const uint32_t ok = kReplyOk;
  return write_exact(&ok, sizeof(ok));
}

}  // namespace

int main(int argc, char** argv) {
  std::string config_path = "configs/robot_calib.yaml";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--config") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --config\n";
        return 2;
      }
      config_path = argv[++i];
      continue;
    }
    if (arg.rfind("--config=", 0) == 0) {
      config_path = arg.substr(std::string("--config=").size());
      continue;
    }
    std::cerr << "Unknown argument: " << arg << "\n";
    print_usage(argv[0]);
    return 2;
  }

  real_aim::CalibConfig cfg;
  try {
    cfg = real_aim::load_calib_config(config_path);
  } catch (const std::exception& e) {
    std::cerr << "Failed to load config " << config_path << ": " << e.what() << "\n";
    return 1;
  }

  real_policy::PolicyRunner policy(cfg);
  std::string policy_error;
  if (!policy.is_ready() && !policy.initialize(&policy_error)) {
    std::cerr << "Policy initialization failed: " << policy_error << "\n";
    return 1;
  }
  real_control::SafetyGuard guard(cfg);

  for (;;) {
    uint32_t magic = 0;
    bool clean_eof = false;
    if (!read_exact(&magic, sizeof(magic), &clean_eof)) {
      if (clean_eof) {
        return 0;
      }
      std::cerr << "[sim_closedloop_bridge] truncated request magic\n";
      return 1;
    }

    if (magic == kMagicQuit) {
      return 0;
    }

    if (magic == kMagicReset) {
      policy.reset();
      guard.reset();
      if (!write_ok()) return 1;
      continue;
    }

    if (magic == kMagicStep) {
      int64_t now_ns = 0;
      real_aim::VisionPacket vis{};
      real_aim::RobotState state{};
      if (!read_exact(&now_ns, sizeof(now_ns), nullptr) ||
          !read_exact(&vis, sizeof(vis), nullptr) ||
          !read_exact(&state, sizeof(state), nullptr)) {
        std::cerr << "[sim_closedloop_bridge] truncated STP1 payload\n";
        return 1;
      }

      const real_aim::PolicyOutput po = policy.step(vis, state, now_ns);
      const real_aim::GimbalCommand cmd =
          guard.compute_command(po, state, vis, now_ns);
      if (cmd.fire) {
        policy.notify_fire_executed();
      }
      const std::array<float, real_policy::kObsDim> obs = policy.last_obs();

      if (!write_ok() ||
          !write_exact(&cmd, sizeof(cmd)) ||
          !write_exact(&po, sizeof(po)) ||
          !write_exact(obs.data(), obs.size() * sizeof(float))) {
        return 1;
      }
      continue;
    }

    std::cerr << "[sim_closedloop_bridge] unknown request magic: 0x" << std::hex
              << magic << std::dec << "\n";
    return 2;
  }
}
