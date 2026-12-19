#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "vision/armor_solver.hpp"
#include "vision/classifier.hpp"
#include "vision/vision_pipeline.hpp"
#include "vision/vision_types.hpp"
#include "vision/yolo_detector.hpp"

using namespace real_aim;      // NOLINT
using namespace real_vision;   // NOLINT

namespace {

constexpr double kPi = 3.14159265358979323846;

#define CHECK(cond, msg)                                                         \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::cerr << "  [FAIL] " << (msg) << " (" << __FILE__ << ":" << __LINE__   \
                << ")\n";                                                        \
      return false;                                                              \
    }                                                                            \
  } while (0)

struct SyntheticArmorSpec {
  Eigen::Vector3d p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
  Eigen::Matrix3d R_body_armor = Eigen::Matrix3d::Identity();
  ArmorType type = ArmorType::SMALL;
  Color color = Color::RED;
  ArmorName name = ArmorName::THREE;
};

Eigen::Matrix3d frontal_orientation() {
  Eigen::Matrix3d R;
  R.col(0) = Eigen::Vector3d(0.0, -1.0, 0.0);  // plate right
  R.col(1) = Eigen::Vector3d(0.0, 0.0, 1.0);   // plate up
  R.col(2) = Eigen::Vector3d(-1.0, 0.0, 0.0);  // outward normal toward camera
  return R;
}

Eigen::Matrix3d radial_orientation(double theta_rad) {
  const Eigen::Vector3d normal(std::cos(theta_rad), std::sin(theta_rad), 0.0);
  const Eigen::Vector3d right = Eigen::Vector3d(0.0, 0.0, 1.0).cross(normal).normalized();
  const Eigen::Vector3d up = Eigen::Vector3d(0.0, 0.0, 1.0);
  Eigen::Matrix3d R;
  R.col(0) = right;
  R.col(1) = up;
  R.col(2) = normal;
  return R;
}

Eigen::Matrix3d tilted_orientation(double tilt_deg) {
  const double a = tilt_deg * kPi / 180.0;
  const Eigen::Vector3d normal(-std::cos(a), 0.0, std::sin(a));
  const Eigen::Vector3d right = Eigen::Vector3d(0.0, 0.0, 1.0).cross(normal).normalized();
  const Eigen::Vector3d up = normal.cross(right).normalized();
  Eigen::Matrix3d R;
  R.col(0) = right;
  R.col(1) = up;
  R.col(2) = normal;
  return R;
}

// Builds the same 15-degree-tilt armor orientation model used by ArmorSolver
// for an arbitrary horizontal normal.
Eigen::Matrix3d armor_orientation_from_nh(const Eigen::Vector3d& n_h,
                                          double tilt_deg = 15.0) {
  const Eigen::Vector3d nh = n_h.normalized();
  const Eigen::Vector3d up(0.0, 0.0, 1.0);
  const Eigen::Vector3d right = up.cross(nh).normalized();
  const double a = tilt_deg * kPi / 180.0;
  const Eigen::Vector3d n3d = std::cos(a) * nh + std::sin(a) * up;
  const Eigen::Vector3d up3d = n3d.cross(right).normalized();
  Eigen::Matrix3d R;
  R.col(0) = right;
  R.col(1) = up3d;
  R.col(2) = n3d;
  return R;
}

double horizontal_normal_yaw_deg(const Eigen::Vector3f& n_body) {
  return std::atan2(static_cast<double>(n_body.y()),
                    -static_cast<double>(n_body.x())) *
         180.0 / kPi;
}

Armor make_synthetic_armor(const VisionConfig& cfg, const SyntheticArmorSpec& spec) {
  const CameraIntrinsics& intr = cfg.camera.intrinsics;
  const double half_w = cfg.armor_width(spec.type) * 0.5;
  const double half_h = cfg.lightbar_height(spec.type) * 0.5;
  const std::array<Eigen::Vector3d, 4> obj_pts = {
      Eigen::Vector3d(-half_w, half_h, 0.0),
      Eigen::Vector3d(half_w, half_h, 0.0),
      Eigen::Vector3d(half_w, -half_h, 0.0),
      Eigen::Vector3d(-half_w, -half_h, 0.0),
  };
  const Eigen::Matrix3d R_pb = cfg.camera_extrinsic.R_pitch_from_camera;

  Armor armor;
  armor.color = spec.color;
  armor.type = spec.type;
  armor.name = spec.name;
  armor.confidence = 1.0f;
  for (std::size_t i = 0; i < 4; ++i) {
    const Eigen::Vector3d p_body = spec.p_body_m + spec.R_body_armor * obj_pts[i];
    const Eigen::Vector3d p_cv = R_pb.transpose() * p_body;
    const double z = p_cv.z();
    const double u = intr.fx * (p_cv.x() / z) + intr.cx;
    const double v = intr.fy * (p_cv.y() / z) + intr.cy;
    armor.lightbar_pts_px[i] = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
  }
  return armor;
}

double plate_cos_from_packet(const VisionPacket& pkt, std::size_t slot, double pnp_pos_div) {
  const PlateObs18& p = pkt.plates[slot];
  const Eigen::Vector3d pos(p.pnp_pos_norm[0] * pnp_pos_div, p.pnp_pos_norm[1] * pnp_pos_div,
                            p.pnp_pos_norm[2] * pnp_pos_div);
  const Eigen::Vector3d normal(p.pnp_rot6d[0], p.pnp_rot6d[1], p.pnp_rot6d[2]);
  return (-pos.normalized()).dot(normal);
}

bool plate_all_zero(const PlateObs18& p) {
  if (p.valid != 0.0f) {
    return false;
  }
  for (float v : p.corners_norm) {
    if (v != 0.0f) return false;
  }
  for (float v : p.pnp_pos_norm) {
    if (v != 0.0f) return false;
  }
  for (float v : p.pnp_rot6d) {
    if (v != 0.0f) return false;
  }
  return true;
}

bool packet_finite(const VisionPacket& pkt) {
  for (const auto& p : pkt.plates) {
    if (!std::isfinite(p.valid)) return false;
    for (float v : p.corners_norm) {
      if (!std::isfinite(v)) return false;
    }
    for (float v : p.pnp_pos_norm) {
      if (!std::isfinite(v)) return false;
    }
    for (float v : p.pnp_rot6d) {
      if (!std::isfinite(v)) return false;
    }
  }
  if (!std::isfinite(pkt.armor_size)) return false;
  for (float v : pkt.cls_onehot) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

bool test_corner_order_and_extrapolation(const VisionConfig& cfg) {
  ArmorSolver solver(cfg);
  SyntheticArmorSpec spec;
  spec.R_body_armor = frontal_orientation();
  Armor armor = make_synthetic_armor(cfg, spec);
  CHECK(solver.solve(armor, Eigen::Vector3f(0.0f, 0.0f, -1.0f)), "solver failed on frontal synthetic armor");
  CHECK(armor.pnp_valid, "pnp_valid should be true");
  const auto& c = armor.corners_norm;
  const float tl_x = c[0], tl_y = c[1];
  const float tr_x = c[2];
  const float br_y = c[5];
  const float bl_y = c[7];
  CHECK(tl_x < tr_x, "TL.x must be < TR.x");
  CHECK(tl_y < bl_y, "TL.y must be < BL.y (image y down)");
  const double top_y = 0.5 * (static_cast<double>(tl_y) + static_cast<double>(c[3]));
  const double bottom_y = 0.5 * (static_cast<double>(br_y) + static_cast<double>(bl_y));
  const double span = bottom_y - top_y;
  const double expected = cfg.armor_geometry.small_height / spec.p_body_m.x();
  const double rel_err = std::abs(span - expected) / expected;
  CHECK(span > 0.0, "vertical corner span must be positive");
  CHECK(rel_err < 0.03, "extrapolated full-armor vertical span error must be < 3%");
  std::cout << "[PASS] Test 1 corner order & extrapolation | span=" << span
            << " expected=" << expected << " rel_err=" << (rel_err * 100.0) << "%\n";
  return true;
}

bool test_pnp_coordinates_and_signs(const VisionConfig& cfg) {
  ArmorSolver solver(cfg);
  const Eigen::Vector3f g_body(0.0f, 0.0f, -1.0f);

  // Centered frontal target at d = 2.0 m
  SyntheticArmorSpec spec;
  spec.R_body_armor = frontal_orientation();
  spec.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
  Armor armor = make_synthetic_armor(cfg, spec);
  CHECK(solver.solve(armor, g_body), "solver failed centered target");
  CHECK((armor.p_body_m - Eigen::Vector3f(2.0f, 0.0f, 0.0f)).norm() < 2e-3f,
        "p_body_m must be ~[+2,0,0]");
  CHECK((armor.n_body - Eigen::Vector3f(-1.0f, 0.0f, 0.0f)).norm() < 2e-3f,
        "n_body must be ~[-1,0,0]");
  CHECK((armor.t_body - Eigen::Vector3f(0.0f, -1.0f, 0.0f)).norm() < 2e-3f,
        "t_body must be ~[0,-1,0]");
  CHECK(armor.cos_inc > 0.98f, "cos_inc must be > 0.98 for centered frontal target");

  // Left shift +0.5 m => body +Y
  spec.p_body_m = Eigen::Vector3d(2.0, 0.5, 0.0);
  Armor left = make_synthetic_armor(cfg, spec);
  CHECK(solver.solve(left, g_body), "solver failed left-shifted target");
  CHECK(left.p_body_m.y() > 0.45f && left.p_body_m.y() < 0.55f, "left target must have p_body.y > 0");

  // Up shift +0.3 m => body +Z
  spec.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.3);
  Armor up = make_synthetic_armor(cfg, spec);
  CHECK(solver.solve(up, g_body), "solver failed up-shifted target");
  CHECK(up.p_body_m.z() > 0.25f && up.p_body_m.z() < 0.35f, "up target must have p_body.z > 0");

  std::cout << "[PASS] Test 2 PnP coordinates & signs | p=" << armor.p_body_m.transpose()
            << " n=" << armor.n_body.transpose() << " t=" << armor.t_body.transpose()
            << " cos=" << armor.cos_inc << "\n";
  return true;
}

bool test_tilt_elimination(const VisionConfig& cfg) {
  ArmorSolver solver(cfg);
  SyntheticArmorSpec spec;
  spec.R_body_armor = tilted_orientation(15.0);
  spec.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
  Armor armor = make_synthetic_armor(cfg, spec);
  const Eigen::Vector3f g_body(0.0f, 0.0f, -1.0f);
  CHECK(solver.solve(armor, g_body), "solver failed 15-deg tilted armor");
  const Eigen::Vector3f up_body = -g_body;
  const float dot_up = std::abs(armor.n_body.dot(up_body));
  CHECK(dot_up < 1e-4f, "tilt removal must make |dot(n_body, up_body)| < 1e-4");
  CHECK((armor.n_body - Eigen::Vector3f(-1.0f, 0.0f, 0.0f)).norm() < 2e-3f,
        "horizontal projection normal should be ~[-1,0,0]");
  std::cout << "[PASS] Test 3 15-deg tilt elimination | |dot(n,up)|=" << dot_up
            << " n=" << armor.n_body.transpose() << "\n";
  return true;
}

bool test_top3_sorting(const VisionConfig& cfg, const std::string& cfg_path) {
  VisionPipeline pipeline(cfg_path);
  const Eigen::Vector3d center(2.0, 0.1, 0.0);
  const double radius = 0.25;
  const double theta_a = 135.0 * kPi / 180.0;
  const double theta_b = 225.0 * kPi / 180.0;

  SyntheticArmorSpec spec_a;
  spec_a.p_body_m = center + radius * Eigen::Vector3d(std::cos(theta_a), std::sin(theta_a), 0.0);
  spec_a.R_body_armor = radial_orientation(theta_a);
  spec_a.name = ArmorName::THREE;

  SyntheticArmorSpec spec_b;
  spec_b.p_body_m = center + radius * Eigen::Vector3d(std::cos(theta_b), std::sin(theta_b), 0.0);
  spec_b.R_body_armor = radial_orientation(theta_b);
  spec_b.name = ArmorName::THREE;

  const Armor a = make_synthetic_armor(cfg, spec_a);
  const Armor b = make_synthetic_armor(cfg, spec_b);

  const VisionPacket pkt = pipeline.process_detections({a, b}, 1000000);
  CHECK(packet_finite(pkt), "packet must be finite");
  CHECK(pkt.has_valid_target, "two-plate frame should lock a target");
  CHECK(pkt.plates[0].valid > 0.5f && pkt.plates[1].valid > 0.5f, "slots 0 and 1 must be valid");
  CHECK(plate_all_zero(pkt.plates[2]), "slot 2 must be strictly zero when only two plates visible");
  const double cos0 = plate_cos_from_packet(pkt, 0, cfg.pnp_pos_div_m);
  const double cos1 = plate_cos_from_packet(pkt, 1, cfg.pnp_pos_div_m);
  CHECK(cos0 >= cos1 - 1e-6, "plates must be sorted by cos_inc descending");

  // Swap input order: selected order must remain slot-independent
  const VisionPacket pkt_swapped = pipeline.process_detections({b, a}, 1010000);
  const double cos0s = plate_cos_from_packet(pkt_swapped, 0, cfg.pnp_pos_div_m);
  const double cos1s = plate_cos_from_packet(pkt_swapped, 1, cfg.pnp_pos_div_m);
  CHECK(cos0s >= cos1s - 1e-6, "cos_inc sorting must be independent of input slot order");
  CHECK(std::abs(cos0 - cos0s) < 1e-4 && std::abs(cos1 - cos1s) < 1e-4,
        "sorted plate cos_inc must match across input orders");

  std::cout << "[PASS] Test 4 Top-3 sorting | cos0=" << cos0 << " cos1=" << cos1
            << " slot2_zero=1\n";
  return true;
}

bool test_timestamps_and_latency(const VisionConfig& cfg, const std::string& cfg_path) {
  VisionPipeline pipeline(cfg_path);
  cv::Mat black(48, 64, CV_8UC3, cv::Scalar(0, 0, 0));
  auto now_ns = []() {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
  };
  const int n_frames = 120;
  std::vector<double> ages_ms;
  ages_ms.reserve(static_cast<std::size_t>(n_frames));
  int64_t prev_ts = -1;
  uint64_t prev_seq = 0;
  for (int i = 0; i < n_frames; ++i) {
    // Simulated exposure age 12..24 ms (covers the model's best 10-40 ms window)
    const int64_t delay_ns = static_cast<int64_t>(12 + (i % 13)) * 1000000LL;
    int64_t ts_ns = now_ns() - delay_ns;
    if (ts_ns <= prev_ts) {
      ts_ns = prev_ts + 1;
    }
    CHECK(ts_ns > prev_ts, "exposure timestamp must be strictly monotonic");
    prev_ts = ts_ns;
    const VisionPacket pkt = pipeline.process_frame(black, ts_ns);
    CHECK(pkt.exposure_ts_ns == ts_ns, "packet must preserve exposure_ts_ns");
    CHECK(pkt.frame_seq > prev_seq, "frame_seq must strictly increase");
    prev_seq = pkt.frame_seq;
    const double age_ms = static_cast<double>(now_ns() - pkt.exposure_ts_ns) * 1e-6;
    CHECK(age_ms >= -1e-6, "vision age must not be negative");
    CHECK(age_ms <= cfg.timing_vision.new_frame_max_age_ms, "vision age must be <= 50 ms");
    ages_ms.push_back(age_ms);
  }
  std::sort(ages_ms.begin(), ages_ms.end());
  const auto pct = [&ages_ms](double p) {
    const std::size_t idx = static_cast<std::size_t>(p * static_cast<double>(ages_ms.size() - 1));
    return ages_ms[idx];
  };
  const double p50 = pct(0.50);
  const double p95 = pct(0.95);
  const double p99 = pct(0.99);
  const double max_age = ages_ms.back();
  CHECK(p99 < cfg.timing_vision.new_frame_max_age_ms, "new-frame P99 age must be < 50 ms");
  std::cout << "[PASS] Test 5 timestamps & latency | P50=" << p50 << "ms P95=" << p95
            << "ms P99=" << p99 << "ms Max=" << max_age << "ms (n=" << n_frames << ")\n";
  return true;
}

bool test_target_switch(const VisionConfig& cfg, const std::string& cfg_path) {
  VisionPipeline pipeline(cfg_path);
  SyntheticArmorSpec infantry;
  infantry.type = ArmorType::SMALL;
  infantry.name = ArmorName::THREE;
  infantry.R_body_armor = frontal_orientation();
  infantry.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
  const Armor inf_armor = make_synthetic_armor(cfg, infantry);

  const int64_t t0 = 1000000000LL;
  const VisionPacket pkt1 = pipeline.process_detections({inf_armor}, t0);
  CHECK(pkt1.has_valid_target, "frame 1 should lock infantry");
  CHECK(pkt1.locked_id == ArmorName::THREE, "locked_id should be THREE (infantry)");
  CHECK(pkt1.target_epoch == 1, "first lock should create target_epoch == 1");
  CHECK(pkt1.armor_size == 0.0f, "infantry armor_size must be 0.0");
  CHECK(pkt1.cls_onehot[0] == 1.0f && pkt1.cls_onehot[1] == 0.0f && pkt1.cls_onehot[2] == 0.0f,
        "infantry one-hot must be [1,0,0]");

  // Hero appears within lock_hold_ms (100 ms < 300 ms): hold lock, no valid target
  SyntheticArmorSpec hero;
  hero.type = ArmorType::BIG;
  hero.name = ArmorName::ONE;
  hero.R_body_armor = frontal_orientation();
  hero.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
  const Armor hero_armor = make_synthetic_armor(cfg, hero);
  const VisionPacket pkt_hold = pipeline.process_detections({hero_armor}, t0 + 100000000LL);
  CHECK(!pkt_hold.has_valid_target, "lock_hold window should output valid=0 while target absent");
  CHECK(pkt_hold.locked_id == ArmorName::THREE, "locked_id should remain THREE during hold");
  CHECK(pkt_hold.target_epoch == 1, "target_epoch must not change during hold");
  CHECK(!pkt_hold.plates[0].is_valid(), "plates must be invalid during hold");

  // After lock_hold_ms timeout (400 ms > 300 ms): switch to hero, epoch increments
  const VisionPacket pkt_switch = pipeline.process_detections({hero_armor}, t0 + 400000000LL);
  CHECK(pkt_switch.has_valid_target, "frame after timeout should lock hero");
  CHECK(pkt_switch.locked_id == ArmorName::ONE, "locked_id should switch to ONE (hero)");
  CHECK(pkt_switch.target_epoch == 2, "target_epoch must increment on target switch");
  CHECK(pkt_switch.armor_size == 1.0f, "hero armor_size must be 1.0");
  CHECK(pkt_switch.cls_onehot[0] == 0.0f && pkt_switch.cls_onehot[1] == 0.0f &&
            pkt_switch.cls_onehot[2] == 1.0f,
        "hero one-hot must be [0,0,1]");
  CHECK(pkt_switch.plates[0].is_valid(), "hero plate 0 must be valid");
  std::cout << "[PASS] Test 6 target switch pulse | epoch 1->hold->2 | armor_size 0->1 | "
               "cls [1,0,0]->[0,0,1]\n";
  return true;
}

bool test_color_switch_clears_lock_and_epoch(const VisionConfig& cfg, const std::string& cfg_path) {
  VisionPipeline pipeline(cfg_path);
  SyntheticArmorSpec spec;
  spec.type = ArmorType::SMALL;
  spec.name = ArmorName::THREE;
  spec.R_body_armor = frontal_orientation();
  spec.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);

  spec.color = Color::RED;
  const Armor red_armor = make_synthetic_armor(cfg, spec);
  spec.color = Color::BLUE;
  const Armor blue_armor = make_synthetic_armor(cfg, spec);

  const int64_t t0 = 1500000000LL;
  const VisionPacket pkt_red = pipeline.process_detections({red_armor}, t0);
  CHECK(pkt_red.has_valid_target, "red frame should lock red infantry");
  CHECK(pkt_red.locked_id == ArmorName::THREE, "locked_id should be THREE");
  CHECK(pkt_red.target_epoch == 1, "initial lock epoch should be 1");

  // Switching enemy color atomically on the next pipeline run must clear the
  // old lock and bump target_epoch even if the old-color target is still seen.
  pipeline.set_enemy_color(Color::BLUE);
  const VisionPacket pkt_after_switch =
      pipeline.process_detections({red_armor}, t0 + 10000000LL);
  CHECK(!pkt_after_switch.has_valid_target,
        "old-color target must not be locked after color switch");
  CHECK(pkt_after_switch.locked_id == ArmorName::NOT_ARMOR,
        "lock must be cleared on enemy color change");
  CHECK(pkt_after_switch.target_epoch == pkt_red.target_epoch + 1,
        "target_epoch must increment on enemy color change");

  const VisionPacket pkt_blue = pipeline.process_detections({blue_armor}, t0 + 20000000LL);
  CHECK(pkt_blue.has_valid_target, "new-color frame should lock");
  CHECK(pkt_blue.target_epoch > pkt_after_switch.target_epoch,
        "locking new-color target must advance target_epoch");
  std::cout << "[PASS] Test 6b color switch clears lock & increments target_epoch | "
             "epoch " << pkt_red.target_epoch << "->" << pkt_after_switch.target_epoch
             << "->" << pkt_blue.target_epoch << "\n";
  return true;
}

bool test_early_target_switch(const VisionConfig& cfg, const std::string& cfg_path) {
  VisionPipeline pipeline(cfg_path);
  SyntheticArmorSpec infantry;
  infantry.type = ArmorType::SMALL;
  infantry.name = ArmorName::THREE;
  infantry.R_body_armor = frontal_orientation();
  infantry.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
  const Armor inf_armor = make_synthetic_armor(cfg, infantry);

  SyntheticArmorSpec hero;
  hero.type = ArmorType::BIG;
  hero.name = ArmorName::ONE;
  hero.R_body_armor = frontal_orientation();
  hero.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
  const Armor hero_armor = make_synthetic_armor(cfg, hero);

  const int64_t t0 = 1600000000LL;
  const VisionPacket pkt1 = pipeline.process_detections({inf_armor}, t0);
  CHECK(pkt1.has_valid_target && pkt1.locked_id == ArmorName::THREE &&
            pkt1.target_epoch == 1,
        "initial lock should be infantry epoch 1");

  // Original target missing > switch_after_missing_ms (160 ms > 150 ms) and a
  // new candidate appears once: confirmation frames (2) not reached yet.
  const VisionPacket pkt_first =
      pipeline.process_detections({hero_armor}, t0 + 160000000LL);
  CHECK(!pkt_first.has_valid_target, "single candidate frame must still hold lock");
  CHECK(pkt_first.locked_id == ArmorName::THREE, "locked_id must stay THREE on first frame");
  CHECK(pkt_first.target_epoch == 1, "target_epoch must not change on first frame");

  // Second consecutive frame of the same candidate: early switch occurs well
  // before lock_hold_ms (170 ms < 300 ms).
  const VisionPacket pkt_second =
      pipeline.process_detections({hero_armor}, t0 + 170000000LL);
  CHECK(pkt_second.has_valid_target, "second consecutive candidate frame must switch early");
  CHECK(pkt_second.locked_id == ArmorName::ONE, "locked_id must switch to hero");
  CHECK(pkt_second.target_epoch == 2, "target_epoch must increment on early switch");
  CHECK(pkt_second.armor_size == 1.0f, "hero armor_size must be 1.0");
  std::cout << "[PASS] Test 6c early target switch | missing 160/170 ms, confirm=2, "
             "epoch 1->2\n";
  return true;
}

bool test_degenerate_and_abnormal(const VisionConfig& cfg, const std::string& cfg_path) {
  VisionPipeline pipeline(cfg_path);

  // All-black image
  cv::Mat black(240, 320, CV_8UC3, cv::Scalar(0, 0, 0));
  const VisionPacket pkt_black = pipeline.process_frame(black, 2000000000LL);
  CHECK(packet_finite(pkt_black), "black image packet must be finite");
  CHECK(!pkt_black.has_valid_target, "black image must have no valid target");
  CHECK(!pkt_black.plates[0].is_valid(), "black image plate 0 valid must be 0");

  // Degenerate coincident lightbar points
  Armor degenerate;
  degenerate.color = Color::RED;
  degenerate.name = ArmorName::THREE;
  degenerate.lightbar_pts_px = {cv::Point2f(100.0f, 100.0f), cv::Point2f(100.0f, 100.0f),
                                cv::Point2f(100.0f, 100.0f), cv::Point2f(100.0f, 100.0f)};
  const VisionPacket pkt_deg = pipeline.process_detections({degenerate}, 2001000000LL);
  CHECK(packet_finite(pkt_deg), "degenerate image packet must be finite");
  CHECK(!pkt_deg.has_valid_target, "degenerate points must produce no valid target");
  CHECK(plate_all_zero(pkt_deg.plates[0]), "degenerate output plate must be zeroed");

  // NaN points
  Armor nan_armor;
  nan_armor.color = Color::RED;
  nan_armor.name = ArmorName::THREE;
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  nan_armor.lightbar_pts_px = {cv::Point2f(nan_v, 100.0f), cv::Point2f(200.0f, 100.0f),
                               cv::Point2f(200.0f, 200.0f), cv::Point2f(100.0f, 200.0f)};
  const VisionPacket pkt_nan = pipeline.process_detections({nan_armor}, 2002000000LL);
  CHECK(packet_finite(pkt_nan), "NaN input packet must remain finite");
  CHECK(!pkt_nan.has_valid_target, "NaN points must produce no valid target");
  CHECK(plate_all_zero(pkt_nan.plates[0]), "NaN output plate must be zeroed");

  (void)cfg;
  std::cout << "[PASS] Test 7 degenerate & abnormal inputs | finite=1 valid=0\n";
  return true;
}

Eigen::Matrix3d tilted_yaw_orientation(double yaw_deg, double tilt_deg) {
  const double yaw = yaw_deg * kPi / 180.0;
  const Eigen::Matrix3d Rz =
      Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return Rz * tilted_orientation(tilt_deg);
}

bool test_pnp_1dof_yaw_no_mirror_flip(const VisionConfig& cfg) {
  ArmorSolver solver(cfg);
  const Eigen::Vector3f g_body(0.0f, 0.0f, -1.0f);
  for (double yaw_deg : {0.0, 25.0}) {
    SyntheticArmorSpec spec;
    spec.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
    spec.R_body_armor = tilted_yaw_orientation(yaw_deg, 15.0);
    const Armor base = make_synthetic_armor(cfg, spec);
    Eigen::Vector3d expected_n = spec.R_body_armor.col(2);
    expected_n -= expected_n.dot(Eigen::Vector3d::UnitZ()) * Eigen::Vector3d::UnitZ();
    expected_n.normalize();

    uint32_t rng = (yaw_deg == 0.0) ? 0xA1B2C3D4u : 0x5EED1234u;
    auto next_uniform = [&]() {
      rng = rng * 1664525u + 1013904223u;
      return static_cast<double>((rng >> 8) & 0xFFFFFFu) / 16777216.0;
    };
    constexpr int kSamples = 100;
    int solved = 0;
    std::vector<double> normal_errs_deg;
    std::vector<double> depths_m;
    for (int sample = 0; sample < kSamples; ++sample) {
      Armor armor = base;
      for (std::size_t k = 0; k < 4; ++k) {
        const double angle = next_uniform() * 2.0 * kPi;
        const double radius = 1.5 * std::sqrt(next_uniform());
        armor.lightbar_pts_px[k].x += static_cast<float>(radius * std::cos(angle));
        armor.lightbar_pts_px[k].y += static_cast<float>(radius * std::sin(angle));
      }
      if (!solver.solve(armor, g_body) || !armor.pnp_valid) {
        continue;
      }
      ++solved;
      const Eigen::Vector3d n(armor.n_body.x(), armor.n_body.y(), armor.n_body.z());
      const double dot = std::clamp(n.dot(expected_n), -1.0, 1.0);
      normal_errs_deg.push_back(std::acos(dot) * 180.0 / kPi);
      depths_m.push_back(static_cast<double>(armor.p_body_m.x()));
    }
    CHECK(solved == kSamples, "all 100 noisy 1-DoF samples must solve successfully");
    double max_err = 0.0;
    double sum_err = 0.0;
    for (double e : normal_errs_deg) {
      max_err = std::max(max_err, e);
      sum_err += e;
    }
    const double mean_err = sum_err / static_cast<double>(normal_errs_deg.size());
    double var_err = 0.0;
    for (double e : normal_errs_deg) {
      const double d = e - mean_err;
      var_err += d * d;
    }
    const double std_err = std::sqrt(var_err / static_cast<double>(normal_errs_deg.size()));
    double sum_d = 0.0;
    for (double d : depths_m) sum_d += d;
    const double mean_depth = sum_d / static_cast<double>(depths_m.size());
    double var_depth = 0.0;
    for (double d : depths_m) {
      const double dd = d - mean_depth;
      var_depth += dd * dd;
    }
    const double std_depth = std::sqrt(var_depth / static_cast<double>(depths_m.size()));
    std::cout << "[INFO] PnP 1-DoF yaw=" << yaw_deg
              << "deg: max_norm_err=" << max_err << "deg norm_std=" << std_err
              << "deg depth_std=" << std_depth << "m mean_depth=" << mean_depth << "m\n";
    CHECK(max_err < 10.0, "max horizontal normal error must be < 10 deg (no mirror flip)");
    CHECK(std_err < 5.0, "horizontal normal std must be < 5 deg");
    CHECK(std_depth < 0.04, "depth std must be < 0.04 m");
  }
  std::cout << "[PASS] test_pnp_1dof_yaw_no_mirror_flip | 2 yaw cases x 100 samples\n";
  return true;
}

bool test_traditional_refine_subpixel_and_outlier_rejection(const VisionConfig& cfg) {
  TraditionalDetector detector(cfg);
  cv::Mat img(200, 260, CV_8UC3, cv::Scalar(0, 0, 0));
  // Realistic lightbars: bright white core (7 px wide, 70 px tall) surrounded
  // by a 4 px red/blue halo. BGR2GRAY puts the halo far below threshold 150.
  cv::rectangle(img, cv::Rect(93, 56, 15, 78), cv::Scalar(0, 0, 200), cv::FILLED);
  cv::rectangle(img, cv::Rect(153, 56, 15, 78), cv::Scalar(200, 0, 0), cv::FILLED);
  cv::rectangle(img, cv::Rect(97, 60, 7, 70), cv::Scalar(220, 220, 255), cv::FILLED);
  cv::rectangle(img, cv::Rect(157, 60, 7, 70), cv::Scalar(220, 220, 255), cv::FILLED);
  // Bright nuisance reflection point close to the left lightbar.
  cv::circle(img, cv::Point(112, 95), 3, cv::Scalar(255, 255, 255), cv::FILLED);

  Armor armor;
  armor.color = Color::RED;
  armor.type = ArmorType::SMALL;
  armor.name = ArmorName::THREE;
  // YOLO coarse corners shifted by +2 px in x relative to true white-core centers.
  const std::array<cv::Point2f, 4> coarse = {
      cv::Point2f(102.0f, 60.0f), cv::Point2f(162.0f, 60.0f),
      cv::Point2f(162.0f, 129.0f), cv::Point2f(102.0f, 129.0f)};
  const std::array<cv::Point2f, 4> truth = {
      cv::Point2f(100.0f, 60.0f), cv::Point2f(160.0f, 60.0f),
      cv::Point2f(160.0f, 129.0f), cv::Point2f(100.0f, 129.0f)};
  armor.lightbar_pts_px = coarse;

  double init_sum = 0.0;
  for (std::size_t k = 0; k < 4; ++k) {
    init_sum += std::hypot(static_cast<double>(coarse[k].x - truth[k].x),
                           static_cast<double>(coarse[k].y - truth[k].y));
  }
  const double init_avg = init_sum / 4.0;
  CHECK(detector.refine_armor_corners(armor, img), "refine_armor_corners failed");
  double refined_sum = 0.0;
  double refined_max = 0.0;
  for (std::size_t k = 0; k < 4; ++k) {
    const double e = std::hypot(
        static_cast<double>(armor.lightbar_pts_px[k].x - truth[k].x),
        static_cast<double>(armor.lightbar_pts_px[k].y - truth[k].y));
    refined_sum += e;
    refined_max = std::max(refined_max, e);
    CHECK(std::isfinite(e), "refined corner must be finite");
  }
  const double refined_avg = refined_sum / 4.0;
  const double truth_height = std::hypot(
      static_cast<double>(truth[3].x - truth[0].x),
      static_cast<double>(truth[3].y - truth[0].y));
  const double left_height = std::hypot(
      static_cast<double>(armor.lightbar_pts_px[3].x - armor.lightbar_pts_px[0].x),
      static_cast<double>(armor.lightbar_pts_px[3].y - armor.lightbar_pts_px[0].y));
  const double right_height = std::hypot(
      static_cast<double>(armor.lightbar_pts_px[2].x - armor.lightbar_pts_px[1].x),
      static_cast<double>(armor.lightbar_pts_px[2].y - armor.lightbar_pts_px[1].y));
  const double height_err_left = std::abs(left_height - truth_height);
  const double height_err_right = std::abs(right_height - truth_height);
  // The refined corners must stay on the white core, not snap to the halo or spot.
  CHECK(std::abs(armor.lightbar_pts_px[0].x - 100.0f) < 1.5f,
        "left top corner must not snap to distractor spot");
  CHECK(std::abs(armor.lightbar_pts_px[3].x - 100.0f) < 1.5f,
        "left bottom corner must not snap to distractor spot");
  CHECK(std::abs(armor.lightbar_pts_px[1].x - 160.0f) < 1.5f,
        "right top corner must be refined to blue lightbar");
  CHECK(std::abs(armor.lightbar_pts_px[2].x - 160.0f) < 1.5f,
        "right bottom corner must be refined to blue lightbar");
  CHECK(refined_avg < 1.0, "refined corner average error must be < 1.0 px");
  CHECK(height_err_left < 2.0, "left refined lightbar height must match white core within 2 px");
  CHECK(height_err_right < 2.0, "right refined lightbar height must match white core within 2 px");
  CHECK(refined_avg < init_avg * 0.5, "refined corner error must be significantly smaller than 2 px offset");
  std::cout << "[INFO] traditional refine: init_avg=" << init_avg
            << "px refined_avg=" << refined_avg << "px refined_max=" << refined_max
            << "px truth_h=" << truth_height << "px left_h=" << left_height
            << "px right_h=" << right_height << "px height_err_max="
            << std::max(height_err_left, height_err_right) << "px\n";
  std::cout << "[PASS] test_traditional_refine_subpixel_and_outlier_rejection | "
               "refined_avg=" << refined_avg << "px\n";
  return true;
}

bool test_pnp_prev_normal_hint_stability(const VisionConfig& cfg) {
  ArmorSolver solver(cfg);
  const Eigen::Vector3f g_body(0.0f, 0.0f, -1.0f);
  auto make_pose_armor = [&](double yaw_deg) {
    SyntheticArmorSpec spec;
    spec.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
    const double yaw = yaw_deg * kPi / 180.0;
    const Eigen::Vector3d n_h(-std::cos(yaw), std::sin(yaw), 0.0);
    spec.R_body_armor = armor_orientation_from_nh(n_h, 15.0);
    spec.name = ArmorName::THREE;
    return make_synthetic_armor(cfg, spec);
  };

  // Symmetric front-facing twin ambiguity: average the pixel projections of
  // two model-consistent poses at +/-20 deg horizontal yaw.
  const Armor plus = make_pose_armor(20.0);
  const Armor minus = make_pose_armor(-20.0);
  Armor ambiguous = plus;
  for (std::size_t k = 0; k < 4; ++k) {
    ambiguous.lightbar_pts_px[k] = cv::Point2f(
        0.5f * (plus.lightbar_pts_px[k].x + minus.lightbar_pts_px[k].x),
        0.5f * (plus.lightbar_pts_px[k].y + minus.lightbar_pts_px[k].y));
  }

  Armor a_no = ambiguous;
  CHECK(solver.solve(a_no, g_body), "solver failed on ambiguous frontal armor");
  CHECK(a_no.pnp_valid && a_no.cos_inc > 0.85f,
        "ambiguous frontal target must be in the frontal cos_inc gate");

  const double hint_ang = 20.0 * kPi / 180.0;
  const Eigen::Vector3d hint_plus(-std::cos(hint_ang), std::sin(hint_ang), 0.0);
  const Eigen::Vector3d hint_minus(-std::cos(hint_ang), -std::sin(hint_ang), 0.0);
  Armor a_plus = ambiguous;
  Armor a_minus = ambiguous;
  CHECK(solver.solve(a_plus, g_body, &hint_plus),
        "solver failed with +hint on frontal armor");
  CHECK(solver.solve(a_minus, g_body, &hint_minus),
        "solver failed with -hint on frontal armor");
  const double yaw_no = horizontal_normal_yaw_deg(a_no.n_body);
  const double yaw_plus = horizontal_normal_yaw_deg(a_plus.n_body);
  const double yaw_minus = horizontal_normal_yaw_deg(a_minus.n_body);
  CHECK(yaw_plus > 0.0, "positive hint must keep the same-side (+yaw) twin solution");
  CHECK(yaw_minus < 0.0, "negative hint must keep the same-side (-yaw) twin solution");
  CHECK(a_plus.n_body.cast<double>().normalized().dot(hint_plus) > 0.9,
        "hinted positive solution must stay close to the hint");
  CHECK(a_minus.n_body.cast<double>().normalized().dot(hint_minus) > 0.9,
        "hinted negative solution must stay close to the hint");

  // Invalid (zero) hint must be ignored.
  const Eigen::Vector3d zero_hint = Eigen::Vector3d::Zero();
  Armor a_zero = ambiguous;
  CHECK(solver.solve(a_zero, g_body, &zero_hint), "solver failed with zero hint");
  CHECK((a_zero.n_body - a_no.n_body).norm() < 1e-5f,
        "zero hint must be ignored");

  // Large off-axis angle (cos_inc <= 0.85): prior must stay inactive.
  SyntheticArmorSpec off;
  off.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
  const double off_yaw = 45.0 * kPi / 180.0;
  off.R_body_armor = armor_orientation_from_nh(
      Eigen::Vector3d(-std::cos(off_yaw), std::sin(off_yaw), 0.0), 15.0);
  off.name = ArmorName::THREE;
  Armor off_base = make_synthetic_armor(cfg, off);
  Armor off_no = off_base;
  Armor off_hint = off_base;
  CHECK(solver.solve(off_no, g_body), "solver failed on 45-deg armor");
  CHECK(off_no.cos_inc <= 0.85f, "45-deg target must be outside frontal gate");
  CHECK(solver.solve(off_hint, g_body, &hint_minus),
        "solver failed on 45-deg armor with hint");
  CHECK((off_hint.n_body - off_no.n_body).norm() < 1e-5f,
        "temporal prior must be inactive outside the frontal zone");

  std::cout << "[PASS] test_pnp_prev_normal_hint_stability | no_hint=" << yaw_no
            << "deg hint+=" << yaw_plus << "deg hint-=" << yaw_minus
            << "deg off_axis_diff=" << (off_hint.n_body - off_no.n_body).norm()
            << "\n";
  return true;
}

bool test_reset_lock_clears_lock_and_hint(const VisionConfig& cfg,
                                          const std::string& cfg_path) {
  VisionPipeline pipeline(cfg_path);
  SyntheticArmorSpec spec;
  spec.type = ArmorType::SMALL;
  spec.name = ArmorName::THREE;
  spec.R_body_armor = frontal_orientation();
  spec.p_body_m = Eigen::Vector3d(2.0, 0.0, 0.0);
  const Armor armor = make_synthetic_armor(cfg, spec);

  const int64_t t0 = 2'500'000'000LL;
  const VisionPacket pkt_lock = pipeline.process_detections({armor}, t0);
  CHECK(pkt_lock.has_valid_target, "initial frame must lock target");
  CHECK(pkt_lock.locked_id == ArmorName::THREE, "locked_id must be THREE");
  CHECK(pkt_lock.target_epoch >= 1, "initial lock must have a valid target_epoch");

  // Second same-target frame populates the prev_main_normal hint cache.
  const VisionPacket pkt_hint =
      pipeline.process_detections({armor}, t0 + 5'000'000LL);
  CHECK(pkt_hint.has_valid_target, "second frame must keep the target lock");
  CHECK(pkt_hint.target_epoch == pkt_lock.target_epoch,
        "target_epoch must stay stable across same-target frames");

  // reset_lock() only latches an atomic flag and must return immediately.
  const auto call_start = std::chrono::steady_clock::now();
  pipeline.reset_lock();
  const auto call_end = std::chrono::steady_clock::now();
  const double call_us =
      std::chrono::duration<double, std::micro>(call_end - call_start).count();
  CHECK(call_us < 5000.0, "reset_lock must be non-blocking (no process_mutex wait)");

  // An empty frame after reset_lock must not hold the old lock and must carry
  // a strictly newer target_epoch.
  const VisionPacket pkt_empty =
      pipeline.process_detections({}, t0 + 10'000'000LL);
  CHECK(!pkt_empty.has_valid_target, "old lock must be cleared after reset_lock");
  CHECK(pkt_empty.locked_id == ArmorName::NOT_ARMOR,
        "locked_id must be NOT_ARMOR after reset_lock");
  CHECK(pkt_empty.target_epoch > pkt_hint.target_epoch,
        "reset_lock must advance target_epoch monotonically");
  CHECK(plate_all_zero(pkt_empty.plates[0]),
        "empty frame after reset_lock must zero plate slots");

  // Re-locking the same target produces a fresh epoch for the new session.
  const VisionPacket pkt_relock =
      pipeline.process_detections({armor}, t0 + 20'000'000LL);
  CHECK(pkt_relock.has_valid_target, "same target must re-lock after reset_lock");
  CHECK(pkt_relock.locked_id == ArmorName::THREE,
        "re-locked id must be THREE");
  CHECK(pkt_relock.target_epoch > pkt_empty.target_epoch &&
            pkt_relock.target_epoch > pkt_hint.target_epoch,
        "re-lock after reset_lock must create a new target_epoch");

  std::cout << "[PASS] test_reset_lock_clears_lock_and_hint | call_us=" << call_us
            << " epoch " << pkt_lock.target_epoch << "->" << pkt_empty.target_epoch
            << "->" << pkt_relock.target_epoch << "\n";
  return true;
}

bool test_dual_plate_joint_constraint(const VisionConfig& cfg,
                                      const std::string& cfg_path) {
  const Eigen::Vector3f g_body(0.0f, 0.0f, -1.0f);
  const Eigen::Vector3d n_intended(-1.0, 0.0, 0.0);
  const Eigen::Vector3d nB_h(0.0, 1.0, 0.0);
  ArmorSolver solver(cfg);

  auto make_pose_armor = [&](const Eigen::Vector3d& p,
                             const Eigen::Vector3d& n_h) {
    SyntheticArmorSpec spec;
    spec.p_body_m = p;
    spec.R_body_armor = armor_orientation_from_nh(n_h, 15.0);
    spec.type = ArmorType::SMALL;
    spec.color = Color::RED;
    spec.name = ArmorName::THREE;
    return make_synthetic_armor(cfg, spec);
  };

  // Side plate B: accurate, cos_inc ~= 0.6, horizontal normal orthogonal to A.
  Armor rawB = make_pose_armor(Eigen::Vector3d(1.6, -1.2, 0.0), nB_h);
  Armor beforeB = rawB;
  CHECK(solver.solve(beforeB, g_body), "solver failed on side plate B");
  CHECK(beforeB.cos_inc > 0.5f && beforeB.cos_inc < 0.7f,
        "side plate B cos_inc must be ~0.6");
  CHECK(beforeB.n_body.cast<double>().normalized().dot(nB_h) > 0.999,
        "side plate B normal must be solved accurately");

  for (double pert_deg : {15.0, -15.0}) {
    const double a = pert_deg * kPi / 180.0;
    const Eigen::Vector3d nA_h(-std::cos(a), std::sin(a), 0.0);
    Armor rawA = make_pose_armor(Eigen::Vector3d(2.0, 0.0, 0.0), nA_h);
    Armor beforeA = rawA;
    CHECK(solver.solve(beforeA, g_body), "solver failed on frontal plate A");
    CHECK(beforeA.cos_inc > 0.95f, "frontal plate A cos_inc must be > 0.95");
    const Eigen::Vector3d n_before =
        beforeA.n_body.cast<double>().normalized();
    const double err_before =
        std::acos(std::clamp(n_before.dot(n_intended), -1.0, 1.0)) * 180.0 / kPi;
    CHECK(err_before > 10.0 && err_before < 20.0,
          "perturbed frontal plate A normal error must be ~15 deg");

    VisionPipeline pipeline(cfg_path);
    const VisionPacket pkt =
        pipeline.process_detections({rawA, rawB}, 5'000'000'000LL);
    CHECK(pkt.has_valid_target, "two-plate frame must lock a target");
    CHECK(pkt.plates[0].is_valid() && pkt.plates[1].is_valid(),
          "both same-ID top plates must be packed");
    const Eigen::Vector3d n_after(
        pkt.plates[0].pnp_rot6d[0], pkt.plates[0].pnp_rot6d[1],
        pkt.plates[0].pnp_rot6d[2]);
    const Eigen::Vector3d t_after(
        pkt.plates[0].pnp_rot6d[3], pkt.plates[0].pnp_rot6d[4],
        pkt.plates[0].pnp_rot6d[5]);
    const double div = cfg.pnp_pos_div_m;
    const Eigen::Vector3d p_after(
        pkt.plates[0].pnp_pos_norm[0] * div,
        pkt.plates[0].pnp_pos_norm[1] * div,
        pkt.plates[0].pnp_pos_norm[2] * div);
    const double err_after =
        std::acos(std::clamp(n_after.normalized().dot(n_intended), -1.0, 1.0)) *
        180.0 / kPi;
    CHECK(err_after < err_before * 0.6,
          "joint 90-deg constraint must significantly reduce A normal error");
    CHECK(err_after < 6.0, "joint-constrained A normal error must be < 6 deg");
    CHECK((p_after - beforeA.p_body_m.cast<double>()).norm() < 1e-4,
          "joint constraint must keep A.p_body_m unchanged");
    CHECK(std::abs(n_after.norm() - 1.0) < 1e-3,
          "updated A normal must be unit length");
    CHECK(std::abs(t_after.norm() - 1.0) < 1e-3,
          "updated A tangent must be unit length");
    CHECK(std::abs(n_after.normalized().dot(t_after.normalized())) < 1e-3,
          "updated A normal and tangent must be orthogonal");
    std::cout << "[INFO] joint constraint pert=" << pert_deg
              << "deg err_before=" << err_before
              << "deg err_after=" << err_after << "deg p_diff="
              << (p_after - beforeA.p_body_m.cast<double>()).norm() << "m\n";
  }
  std::cout << "[PASS] test_dual_plate_joint_constraint | +/-15deg fused with "
               "90-deg side plate, p_body preserved\n";
  return true;
}

#ifdef REAL_HAVE_OPENVINO
bool test_openvino_yolo_real_model(const VisionConfig& cfg) {
  YoloDetector detector;
  std::string err;
  CHECK(detector.load(cfg, &err), ("YoloDetector load failed: " + err).c_str());
  CHECK(detector.is_loaded(), "YoloDetector is_loaded() must be true");

  std::filesystem::path image_path =
      std::filesystem::path(cfg.real_root) / "tests/data/sp_vision25_demo_frame100.jpg";
  if (!std::filesystem::exists(image_path)) {
    image_path = "tests/data/sp_vision25_demo_frame100.jpg";
  }
  cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
  CHECK(!image.empty(), "failed to read sp_vision25 demo test frame");
  CHECK(image.cols == cfg.camera.width_px && image.rows == cfg.camera.height_px,
        "test frame must match configured 1440x1080 resolution");

  const std::vector<Armor> armors = detector.detect(image);
  std::cout << "[INFO] Test 8 YOLOv5 real demo frame detections=" << armors.size() << "\n";
  for (const Armor& armor : armors) {
    std::cout << "       det color=" << static_cast<int>(armor.color)
              << " name=" << static_cast<int>(armor.name)
              << " type=" << static_cast<int>(armor.type)
              << " conf=" << armor.confidence << " TL=(" << armor.lightbar_pts_px[0].x << ","
              << armor.lightbar_pts_px[0].y << ")\n";
    for (const auto& p : armor.lightbar_pts_px) {
      if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
        std::cerr << "  [FAIL] non-finite YOLO keypoint\n";
        return false;
      }
    }
    CHECK(armor.lightbar_pts_px[0].x < armor.lightbar_pts_px[1].x,
          "YOLO corner ordering must satisfy TL.x < TR.x");
    CHECK(armor.lightbar_pts_px[0].y < armor.lightbar_pts_px[3].y,
          "YOLO corner ordering must satisfy TL.y < BL.y");
    CHECK(std::isfinite(armor.confidence), "YOLO confidence must be finite");
  }
  CHECK(!armors.empty(), "expected at least one armor detection on demo frame");

  // VisionPipeline must use the YOLO primary backend (not traditional fallback).
  VisionPipeline pipeline(cfg);
  const int64_t ts_ns = 1'234'567'890LL;
  const VisionFrameDebug dbg = pipeline.process_frame_debug(image, ts_ns);
  CHECK(!dbg.used_traditional_backend, "VisionPipeline must use YOLO backend");
  CHECK(packet_finite(dbg.packet), "process_frame_debug packet must be finite");
  const VisionPacket pkt = pipeline.process_frame(image, ts_ns + 1);
  CHECK(packet_finite(pkt), "process_frame packet must be finite");

  // Empty black image: no crash, finite outputs.
  cv::Mat black(cfg.camera.height_px, cfg.camera.width_px, CV_8UC3, cv::Scalar(0, 0, 0));
  const std::vector<Armor> black_armors = detector.detect(black);
  for (const Armor& armor : black_armors) {
    for (const auto& p : armor.lightbar_pts_px) {
      CHECK(std::isfinite(p.x) && std::isfinite(p.y), "black image keypoint must be finite");
    }
  }
  const VisionPacket black_pkt = pipeline.process_frame(black, ts_ns + 2);
  CHECK(packet_finite(black_pkt), "black frame packet must be finite");

  // Latency benchmark: 10 warmup + 50 measured 1440x1080 frames.
  for (int i = 0; i < 10; ++i) {
    (void)detector.detect(image);
  }
  constexpr int kIters = 50;
  std::vector<double> lat_ms;
  lat_ms.reserve(kIters);
  for (int i = 0; i < kIters; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<Armor> dets = detector.detect(image);
    const auto t1 = std::chrono::steady_clock::now();
    if (dets.size() != armors.size()) {
      std::cerr << "  [FAIL] YOLO detection count changed during benchmark\n";
      return false;
    }
    lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(lat_ms.begin(), lat_ms.end());
  double sum = 0.0;
  for (double v : lat_ms) sum += v;
  const double avg = sum / static_cast<double>(lat_ms.size());
  const double p50 = lat_ms[lat_ms.size() / 2];
  const double p95 = lat_ms[(lat_ms.size() * 95) / 100];
  const double max_v = lat_ms.back();
  CHECK(std::isfinite(avg) && avg > 0.0, "latency average must be finite positive");
  std::cout << "[INFO] Test 8 OpenVINO yolov5 50-frame latency ms: avg=" << avg
            << " P50=" << p50 << " P95=" << p95 << " Max=" << max_v
            << " (device=" << cfg.detector.yolo.device
            << ", performance_mode=LATENCY, target<=12ms)\n";
  if (avg > 12.0) {
    std::cout << "[WARN] Test 8 average latency exceeds 12 ms design target on this CPU\n";
  }

  // Optional yolo11 backend smoke check on the copied sp_vision_25 weights.
  VisionConfig cfg_y11 = cfg;
  cfg_y11.detector.yolo.yolo_name = "yolo11";
  cfg_y11.detector.yolo.model_path = "model/vision/yolo11.xml";
  YoloDetector yolo11;
  std::string y11_err;
  CHECK(yolo11.load(cfg_y11, &y11_err), ("yolo11 load failed: " + y11_err).c_str());
  CHECK(yolo11.is_loaded(), "yolo11 is_loaded() must be true");
  const std::vector<Armor> y11_dets = yolo11.detect(image);
  std::cout << "[INFO] Test 8 optional yolo11 demo frame detections=" << y11_dets.size() << "\n";
  for (const Armor& armor : y11_dets) {
    for (const auto& p : armor.lightbar_pts_px) {
      CHECK(std::isfinite(p.x) && std::isfinite(p.y), "yolo11 keypoint finite");
    }
    CHECK(armor.lightbar_pts_px[0].x < armor.lightbar_pts_px[1].x,
          "yolo11 TL.x < TR.x");
    CHECK(armor.lightbar_pts_px[0].y < armor.lightbar_pts_px[3].y,
          "yolo11 TL.y < BL.y");
  }
  const std::vector<Armor> y11_black = yolo11.detect(black);
  for (const Armor& armor : y11_black) {
    for (const auto& p : armor.lightbar_pts_px) {
      CHECK(std::isfinite(p.x) && std::isfinite(p.y), "yolo11 black keypoint finite");
    }
  }

  std::cout << "[PASS] Test 8 OpenVINO YOLO real-model load/infer/latency\n";
  return true;
}

bool test_classifier_tiny_resnet(const VisionConfig& cfg) {
  const std::string model_path =
      cfg.resolve_path(cfg.detector.traditional.classifier_model_path);
  Classifier classifier;
  CHECK(classifier.load(model_path, {}), ("tiny_resnet classifier load failed: " + model_path).c_str());
  CHECK(classifier.is_loaded(), "Classifier is_loaded() must be true");

  cv::Mat roi(48, 96, CV_8UC3, cv::Scalar(30, 30, 30));
  cv::rectangle(roi, cv::Rect(20, 8, 22, 32), cv::Scalar(220, 220, 220), cv::FILLED);
  ArmorName name = ArmorName::NOT_ARMOR;
  float confidence = -1.0f;
  CHECK(classifier.classify(roi, name, confidence), "tiny_resnet classify failed");
  CHECK(std::isfinite(confidence) && confidence >= 0.0f && confidence <= 1.0001f,
        "tiny_resnet confidence must be a finite probability");

  cv::Mat gray_roi(32, 32, CV_8UC1, cv::Scalar(0));
  cv::rectangle(gray_roi, cv::Rect(8, 4, 16, 24), cv::Scalar(255), cv::FILLED);
  ArmorName name2 = ArmorName::NOT_ARMOR;
  float conf2 = -1.0f;
  CHECK(classifier.classify(gray_roi, name2, conf2), "tiny_resnet grayscale classify failed");
  CHECK(std::isfinite(conf2) && conf2 >= 0.0f && conf2 <= 1.0001f,
        "tiny_resnet grayscale confidence finite");
  std::cout << "[PASS] Test 9 tiny_resnet classifier load + inference | conf=" << confidence
            << " gray_conf=" << conf2 << "\n";
  return true;
}
#endif  // REAL_HAVE_OPENVINO

}  // namespace

int main(int argc, char** argv) {
  const std::string cfg_path = (argc > 1) ? std::string(argv[1]) : std::string("configs/robot_calib.yaml");
  try {
    const VisionConfig cfg = load_vision_config(cfg_path);
    std::cout << "[INFO] Config loaded: " << cfg_path << "\n"
              << "       active_model=" << cfg.active_model_name << " onnx=" << cfg.active_model_onnx_path
              << "\n"
              << "       backend=" << cfg.detector.backend
              << " cam=" << cfg.camera.width_px << "x" << cfg.camera.height_px
              << " fx=" << cfg.camera.intrinsics.fx << " lock_hold_ms=" << cfg.target_selection.lock_hold_ms
              << "\n";

    bool ok = true;
    ok = ok && test_corner_order_and_extrapolation(cfg);
    ok = ok && test_pnp_coordinates_and_signs(cfg);
    ok = ok && test_tilt_elimination(cfg);
    ok = ok && test_top3_sorting(cfg, cfg_path);
    ok = ok && test_timestamps_and_latency(cfg, cfg_path);
    ok = ok && test_target_switch(cfg, cfg_path);
    ok = ok && test_color_switch_clears_lock_and_epoch(cfg, cfg_path);
    ok = ok && test_early_target_switch(cfg, cfg_path);
    ok = ok && test_degenerate_and_abnormal(cfg, cfg_path);
    ok = ok && test_pnp_1dof_yaw_no_mirror_flip(cfg);
    ok = ok && test_traditional_refine_subpixel_and_outlier_rejection(cfg);
    ok = ok && test_pnp_prev_normal_hint_stability(cfg);
    ok = ok && test_reset_lock_clears_lock_and_hint(cfg, cfg_path);
    ok = ok && test_dual_plate_joint_constraint(cfg, cfg_path);
#ifdef REAL_HAVE_OPENVINO
    ok = ok && test_openvino_yolo_real_model(cfg);
    ok = ok && test_classifier_tiny_resnet(cfg);
#else
    std::cout << "[SKIP] Test 8/9 OpenVINO YOLO/classifier real-model tests "
                 "(REAL_HAVE_OPENVINO not defined)\n";
#endif
    if (!ok) {
      std::cerr << "\n[SOME VISION MODULE TESTS FAILED]\n";
      return 1;
    }
    std::cout << "\n[ALL VISION MODULE TESTS PASSED]\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FATAL] " << e.what() << "\n";
    return 1;
  }
}
