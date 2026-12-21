#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "common/calib_config.hpp"
#include "common/types.hpp"
#include "policy/obs_assembler.hpp"
#include "policy/ort_backend.hpp"
#include "policy/policy_backend.hpp"
#include "policy/policy_runner.hpp"

namespace {

using real_aim::CalibConfig;
using real_aim::PolicyOutput;
using real_aim::RobotState;
using real_aim::VisionPacket;
using real_policy::ObsAssembler;
using real_policy::PolicyBackend;
using real_policy::PolicyRunner;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #cond << "\n";     \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

bool nearf(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) <= tol;
}

RobotState make_state(int64_t now_ns) {
  RobotState s{};
  s.rx_ts_ns = now_ns - 5'000'000LL;
  s.valid = true;
  s.yaw_imu_rad = 0.3f;
  s.pitch_imu_rad = 0.1f;
  s.chassis_pitch_tilt_rad = 0.0f;
  s.g_body = {{0.0f, 0.0f, -1.0f}};
  s.gyro_body_rads = {{0.0f, 0.0f, 0.0f}};
  s.accel_sf_body_ms2 = {{0.0f, 0.0f, 9.81f}};
  s.yaw_enc_rad = 0.0f;
  s.pitch_enc_rad = 0.0f;
  s.v_prev_ms = 24.5f;
  s.heat_remaining = 100.0f;
  s.enemy_color = real_aim::Color::RED;
  s.aim_enabled = true;
  return s;
}

VisionPacket make_fresh_vision(int64_t now_ns, uint64_t frame_seq) {
  VisionPacket v{};
  v.frame_seq = frame_seq;
  v.exposure_ts_ns = now_ns - 20'000'000LL;
  v.armor_size = 0.135f;
  v.cls_onehot = {{1.0f, 0.0f, 0.0f}};
  v.locked_id = real_aim::ArmorName::ONE;
  v.target_epoch = 1;
  v.has_valid_target = true;
  v.plates[0].valid = 1.0f;
  return v;
}

class MockPolicyBackend : public PolicyBackend {
 public:
  MockPolicyBackend() { next_est_pred.fill(0.1f); }

  bool load(const CalibConfig&, std::string* error_msg) override {
    ++load_calls;
    if (error_msg) error_msg->clear();
    loaded = true;
    return true;
  }

  bool is_loaded() const override { return loaded; }

  bool infer(const std::array<float, 78>& obs,
             const std::array<float, real_policy::kHiddenDim>& h_in,
             std::array<float, 3>& action_mean,
             std::array<float, 15>& est_pred,
             std::array<float, real_policy::kHiddenDim>& h_out) override {
    ++infer_calls;
    last_obs = obs;
    last_h_in = h_in;
    action_mean = next_action;
    est_pred = next_est_pred;
    h_out.fill(1.0f);
    if (nan_h_out) {
      h_out[3] = std::numeric_limits<float>::quiet_NaN();
    }
    if (inf_h_out) {
      h_out[4] = std::numeric_limits<float>::infinity();
    }
    return true;
  }

  bool loaded = false;
  bool nan_h_out = false;
  bool inf_h_out = false;
  int load_calls = 0;
  int infer_calls = 0;
  std::array<float, 3> next_action{{0.0f, 0.0f, 0.0f}};
  std::array<float, 15> next_est_pred{};
  bool has_aux_ff() const override { return provide_aux; }

  bool infer_with_aux(const std::array<float, 78>& obs,
                      const std::array<float, real_policy::kHiddenDim>& h_in,
                      std::array<float, 3>& action_mean,
                      std::array<float, 15>& est_pred,
                      std::array<float, real_policy::kHiddenDim>& h_out,
                      std::array<float, 4>& aux_ff,
                      bool& aux_valid) override {
    const bool ok = infer(obs, h_in, action_mean, est_pred, h_out);
    if (!ok || !provide_aux) {
      aux_ff.fill(0.0f);
      aux_valid = false;
      return ok;
    }
    aux_ff = next_aux_ff;
    aux_valid = true;
    return true;
  }

  bool provide_aux = false;
  std::array<float, 4> next_aux_ff{{0.0f, 0.0f, 0.0f, 0.0f}};
  std::array<float, 78> last_obs{};
  std::array<float, real_policy::kHiddenDim> last_h_in{};
};

bool test_obs_assembly(const CalibConfig& base) {
  CalibConfig cfg = base;
  cfg.tunables.latency_trim.vision_age_bias_ms = 0.0;
  auto mock = std::make_unique<MockPolicyBackend>();
  MockPolicyBackend* raw = mock.get();
  raw->next_action = {{0.5f, -0.25f, 1.5f}};
  PolicyRunner runner(cfg, std::move(mock));
  CHECK(runner.is_ready());
  CHECK(raw->load_calls == 1);

  int64_t now = 1'000'000'000LL;
  VisionPacket vis = make_fresh_vision(now, 5);
  vis.armor_size = 0.135f;
  vis.cls_onehot = {{0.0f, 1.0f, 0.0f}};
  auto& p0 = vis.plates[0];
  for (int i = 0; i < 8; ++i) p0.corners_norm[i] = 0.1f * static_cast<float>(i + 1);
  p0.pnp_pos_norm = {{0.125f, 0.25f, 0.5f}};
  p0.pnp_rot6d = {{-1.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f}};
  p0.valid = 1.0f;
  auto& p1 = vis.plates[1];
  for (int i = 0; i < 8; ++i) p1.corners_norm[i] = 0.2f + 0.05f * static_cast<float>(i);
  p1.pnp_pos_norm = {{-0.1f, 0.2f, 0.3f}};
  p1.pnp_rot6d = {{0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}};
  p1.valid = 1.0f;
  vis.plates[2].clear();

  RobotState st = make_state(now);
  st.g_body = {{0.1f, 0.2f, -0.97f}};
  st.gyro_body_rads = {{1.0f, 2.0f, 3.0f}};
  st.accel_sf_body_ms2 = {{1.0f, 2.0f, 3.0f}};
  st.pitch_enc_rad = 0.2f;
  st.yaw_enc_rad = 0.5f;
  st.v_prev_ms = 24.8f;

  PolicyOutput out = runner.step(vis, st, now);
  CHECK(raw->infer_calls == 1);
  CHECK(out.inference_valid);
  CHECK(out.fire_ready);
  CHECK(out.cooldown_steps == 0);
  CHECK(nearf(out.action_mean[0], 0.5f));
  CHECK(nearf(out.action_mean[1], -0.25f));
  CHECK(nearf(out.action_mean[2], 1.5f));
  CHECK(nearf(out.est_pred[0], 0.1f));

  const auto& obs = runner.last_obs();
  for (int i = 0; i < 8; ++i) CHECK(nearf(obs[i], p0.corners_norm[i]));
  for (int i = 0; i < 3; ++i) CHECK(nearf(obs[8 + i], p0.pnp_pos_norm[i]));
  for (int i = 0; i < 6; ++i) CHECK(nearf(obs[11 + i], p0.pnp_rot6d[i]));
  CHECK(nearf(obs[17], 1.0f));
  for (int i = 0; i < 8; ++i) CHECK(nearf(obs[18 + i], p1.corners_norm[i]));
  for (int i = 0; i < 3; ++i) CHECK(nearf(obs[26 + i], p1.pnp_pos_norm[i]));
  for (int i = 0; i < 6; ++i) CHECK(nearf(obs[29 + i], p1.pnp_rot6d[i]));
  CHECK(nearf(obs[35], 1.0f));
  for (int i = 36; i < 54; ++i) CHECK(nearf(obs[i], 0.0f));

  CHECK(nearf(obs[54], 1.0f));
  const auto& sc = cfg.model_contract.obs_scaling;
  const float expected_age = std::clamp(
      0.020f / static_cast<float>(sc.vision_age_norm_s), 0.0f, 1.0f);
  CHECK(nearf(obs[55], expected_age));
  CHECK(nearf(obs[56], 0.135f));
  CHECK(nearf(obs[57], 0.0f));
  CHECK(nearf(obs[58], 1.0f));
  CHECK(nearf(obs[59], 0.0f));
  for (int i = 0; i < 3; ++i) CHECK(nearf(obs[60 + i], st.g_body[i]));
  for (int i = 0; i < 3; ++i) {
    CHECK(nearf(obs[63 + i], st.gyro_body_rads[i] * static_cast<float>(sc.gyro_obs_scale)));
    CHECK(nearf(obs[66 + i], st.accel_sf_body_ms2[i] * static_cast<float>(sc.accel_obs_scale)));
  }
  CHECK(nearf(obs[69], 0.2f));
  CHECK(nearf(obs[70], std::sin(0.5f)));
  CHECK(nearf(obs[71], std::cos(0.5f)));
  CHECK(nearf(obs[72], static_cast<float>((24.8 - sc.v_prev_center_ms) / sc.v_prev_span_ms)));
  CHECK(nearf(obs[73], 1.0f));
  CHECK(nearf(obs[74], 0.0f));
  CHECK(nearf(obs[75], 0.0f));
  CHECK(nearf(obs[76], 0.0f));
  CHECK(nearf(obs[77], 0.0f));

  // Same frame_seq -> is_new_frame 0, prev_action clipped to [-1,1].
  int64_t now2 = now + 10'000'000LL;
  st = make_state(now2);
  out = runner.step(vis, st, now2);
  const auto& obs2 = runner.last_obs();
  CHECK(nearf(obs2[54], 0.0f));
  CHECK(nearf(obs2[75], 0.5f));
  CHECK(nearf(obs2[76], -0.25f));
  CHECK(nearf(obs2[77], 1.0f));  // 1.5 clipped to 1.0

  // New frame_seq -> is_new_frame 1.
  int64_t now3 = now2 + 10'000'000LL;
  VisionPacket vis3 = vis;
  vis3.frame_seq = 6;
  vis3.exposure_ts_ns = now3 - 20'000'000LL;
  st = make_state(now3);
  runner.step(vis3, st, now3);
  CHECK(nearf(runner.last_obs()[54], 1.0f));

  // Invalid plate with non-zero payload must occupy an all-zero slot.
  ObsAssembler assembler(cfg);
  VisionPacket bad_plate = vis;
  bad_plate.plates[1].valid = 0.0f;
  auto obs_bad = assembler.assemble(bad_plate, st, now3, 0, 0, {{0.0f, 0.0f, 0.0f}});
  for (int i = 18; i < 36; ++i) CHECK(nearf(obs_bad[i], 0.0f));
  return true;
}

bool test_vision_age_and_stale(const CalibConfig& base) {
  int64_t now = 2'000'000'000LL;
  VisionPacket vis = make_fresh_vision(now, 1);
  vis.exposure_ts_ns = now - 40'000'000LL;
  RobotState st = make_state(now);
  const float age_norm = static_cast<float>(base.model_contract.obs_scaling.vision_age_norm_s);

  // exposure_center
  CalibConfig cfg = base;
  cfg.vision.timing_vision.timestamp_source = "exposure_center";
  cfg.tunables.latency_trim.vision_age_bias_ms = 0.0;
  ObsAssembler a_ec(cfg);
  auto obs = a_ec.assemble(vis, st, now, 0, 0, {{0.0f, 0.0f, 0.0f}});
  CHECK(nearf(obs[55], std::clamp(0.040f / age_norm, 0.0f, 1.0f)));

  // exposure_center + 10 ms bias
  cfg.tunables.latency_trim.vision_age_bias_ms = 10.0;
  ObsAssembler a_bias(cfg);
  obs = a_bias.assemble(vis, st, now, 0, 0, {{0.0f, 0.0f, 0.0f}});
  CHECK(nearf(obs[55], std::clamp((0.040f + 0.010f) / age_norm, 0.0f, 1.0f)));

  // Unified exposure-center semantics: exposure_ts_ns is already aligned by
  // CameraDriver for every timestamp_source; ObsAssembler must not re-apply
  // fallback offsets (no double half-exposure, no constant host_recv age).
  for (const char* source : {"exposure_center", "capture_start", "host_recv"}) {
    CalibConfig cfg_src = base;
    cfg_src.vision.timing_vision.timestamp_source = source;
    cfg_src.vision.timing_vision.fallback_exposure_half_ms = 1.5;
    cfg_src.vision.timing_vision.fallback_total_delay_ms = 21.5;
    cfg_src.tunables.latency_trim.vision_age_bias_ms = 10.0;
    ObsAssembler a_src(cfg_src);
    VisionPacket v = vis;
    v.exposure_ts_ns = now - 40'000'000LL;  // 40 ms age + 10 ms bias
    CHECK(nearf(a_src.compute_vision_age_s(v, now), 0.050f, 1e-5f));
    obs = a_src.assemble(v, st, now, 0, 0, {{0.0f, 0.0f, 0.0f}});
    CHECK(nearf(obs[55], std::clamp((0.040f + 0.010f) / age_norm, 0.0f, 1.0f)));

    // Holding the same frame: age grows naturally, including host_recv.
    const float age_at_now = a_src.compute_vision_age_s(v, now);
    const float age_held = a_src.compute_vision_age_s(v, now + 10'000'000LL);
    CHECK(nearf(age_held, 0.060f, 1e-5f));
    CHECK(age_held > age_at_now);

    // Older exposure at the same now_ns -> larger age (not a fixed constant).
    VisionPacket older = v;
    older.exposure_ts_ns = now - 100'000'000LL;
    CHECK(nearf(a_src.compute_vision_age_s(older, now), 0.110f, 1e-5f));
  }

  // Age clamp at 1.0 without stale (300 ms < 500 ms)
  CalibConfig cfg_clamp = base;
  cfg_clamp.vision.timing_vision.timestamp_source = "exposure_center";
  cfg_clamp.tunables.latency_trim.vision_age_bias_ms = 0.0;
  ObsAssembler a_clamp(cfg_clamp);
  VisionPacket vis_300 = vis;
  vis_300.exposure_ts_ns = now - 300'000'000LL;
  obs = a_clamp.assemble(vis_300, st, now, 0, 0, {{0.0f, 0.0f, 0.0f}});
  CHECK(nearf(obs[55], 1.0f));
  CHECK(a_clamp.is_vision_stale(vis_300, now) == false);

  auto check_stale = [&](const VisionPacket& stale_vis) {
    auto o = a_clamp.assemble(stale_vis, st, now, 0, 0, {{0.0f, 0.0f, 0.0f}});
    for (int i = 0; i < 54; ++i) {
      if (!nearf(o[i], 0.0f)) return false;
    }
    if (!nearf(o[54], 0.0f) || !nearf(o[55], 1.0f) || !nearf(o[56], 0.0f)) return false;
    for (int i = 57; i < 60; ++i) {
      if (!nearf(o[i], 0.0f)) return false;
    }
    return true;
  };

  VisionPacket v_seq0 = vis;
  v_seq0.frame_seq = 0;
  CHECK(check_stale(v_seq0));

  VisionPacket v_exposure0 = vis;
  v_exposure0.exposure_ts_ns = 0;
  CHECK(check_stale(v_exposure0));

  VisionPacket v_old = vis;
  v_old.exposure_ts_ns = now - 501'000'000LL;
  CHECK(a_clamp.is_vision_stale(v_old, now));
  CHECK(check_stale(v_old));
  return true;
}

bool test_hidden_reset(const CalibConfig& base) {
  CalibConfig cfg = base;
  cfg.runtime.state_machine.h_reset_on_target_switch = true;
  cfg.runtime.state_machine.h_reset_on_vision_loss_ms = 500.0;
  auto mock = std::make_unique<MockPolicyBackend>();
  MockPolicyBackend* raw = mock.get();
  raw->next_action = {{0.0f, 0.0f, 0.0f}};
  PolicyRunner runner(cfg, std::move(mock));
  CHECK(runner.is_ready());

  int64_t t = 3'000'000'000LL;
  // Before any valid target is seen, inference is skipped and output stays zero.
  VisionPacket empty_vis{};
  empty_vis.frame_seq = 0;
  empty_vis.exposure_ts_ns = 0;
  empty_vis.has_valid_target = false;
  RobotState st = make_state(t);
  PolicyOutput idle_out = runner.step(empty_vis, st, t);
  CHECK(raw->infer_calls == 0);
  CHECK(!idle_out.inference_valid);
  CHECK(nearf(idle_out.est_pred[0], 0.0f));
  CHECK(nearf(idle_out.action_mean[0], 0.0f));

  t += 10'000'000LL;
  VisionPacket vis = make_fresh_vision(t, 1);
  vis.target_epoch = 1;
  vis.has_valid_target = true;
  st = make_state(t);
  runner.step(vis, st, t);
  CHECK(raw->infer_calls == 1);
  CHECK(nearf(raw->last_h_in[0], 0.0f));  // initial h_state zero

  // Next call observes previous h_out (all ones).
  t += 10'000'000LL;
  st = make_state(t);
  vis.frame_seq = 2;
  vis.exposure_ts_ns = t - 20'000'000LL;
  runner.step(vis, st, t);
  CHECK(nearf(raw->last_h_in[0], 1.0f));
  CHECK(nearf(raw->last_h_in[684], 1.0f));

  uint64_t count = runner.hidden_reset_count();
  // Target epoch change -> immediate reset before inference.
  t += 10'000'000LL;
  st = make_state(t);
  vis.frame_seq = 3;
  vis.exposure_ts_ns = t - 20'000'000LL;
  vis.target_epoch = 2;
  runner.step(vis, st, t);
  CHECK(nearf(raw->last_h_in[0], 0.0f));
  CHECK(runner.hidden_reset_count() == count + 1);
  count = runner.hidden_reset_count();

  // Sustained vision loss timer starts at first loss observation.
  int64_t t_loss = t + 10'000'000LL;
  st = make_state(t_loss);
  vis.frame_seq = 4;
  vis.exposure_ts_ns = t_loss;  // fresh timestamp but no valid target
  vis.has_valid_target = false;
  vis.plates[0].clear();
  vis.target_epoch = 2;
  runner.step(vis, st, t_loss);
  CHECK(nearf(raw->last_h_in[0], 1.0f));  // h_state from previous h_out (ones)
  CHECK(nearf(raw->last_obs[17], 1.0f));  // brief occlusion holds last valid plate
  CHECK(nearf(raw->last_obs[54], 0.0f));  // is_new_frame=0 while holding
  CHECK(runner.hidden_reset_count() == count);

  const int64_t loss_offsets_ms[] = {50, 100, 150, 200, 250, 300, 350, 400, 450};
  for (int offset_ms : loss_offsets_ms) {
    int64_t ts = t_loss + static_cast<int64_t>(offset_ms) * 1'000'000LL;
    st = make_state(ts);
    runner.step(vis, st, ts);
    CHECK(nearf(raw->last_h_in[0], 1.0f));  // no reset yet
    // Beyond the 50 ms hold window: coast/frozen stages no longer feed the
    // last valid plate into the observation and skip ONNX inference.
    CHECK(nearf(runner.last_obs()[17], 0.0f));
    CHECK(runner.hidden_reset_count() == count);
  }

  // At exactly 500 ms -> reset once and skip inference (zero output, no drift).
  const int calls_before_500 = raw->infer_calls;
  int64_t ts500 = t_loss + 500'000'000LL;
  st = make_state(ts500);
  PolicyOutput out500 = runner.step(vis, st, ts500);
  CHECK(raw->infer_calls == calls_before_500);
  CHECK(!out500.inference_valid);
  CHECK(nearf(out500.est_pred[0], 0.0f));
  CHECK(runner.hidden_reset_count() == count + 1);
  count = runner.hidden_reset_count();

  // Further loss ticks keep skipping inference and do not reset again.
  int64_t ts600 = t_loss + 600'000'000LL;
  st = make_state(ts600);
  PolicyOutput out600 = runner.step(vis, st, ts600);
  CHECK(raw->infer_calls == calls_before_500);
  CHECK(!out600.inference_valid);
  CHECK(nearf(out600.est_pred[0], 0.0f));
  CHECK(runner.hidden_reset_count() == count);

  // Fresh valid target resumes inference with clean zeroed hidden state.
  int64_t t_fresh = t_loss + 610'000'000LL;
  VisionPacket fresh = make_fresh_vision(t_fresh, 5);
  fresh.target_epoch = 2;
  st = make_state(t_fresh);
  runner.step(fresh, st, t_fresh);
  CHECK(raw->infer_calls == calls_before_500 + 1);
  CHECK(nearf(raw->last_h_in[0], 0.0f));
  CHECK(runner.hidden_reset_count() == count);

  int64_t t_loss2 = t_fresh + 10'000'000LL;
  VisionPacket lost2 = fresh;
  lost2.frame_seq = 6;
  lost2.exposure_ts_ns = t_loss2;
  lost2.has_valid_target = false;
  st = make_state(t_loss2);
  runner.step(lost2, st, t_loss2);
  const int calls_before_loss2_500 = raw->infer_calls;
  int64_t ts2 = t_loss2 + 500'000'000LL;
  st = make_state(ts2);
  runner.step(lost2, st, ts2);
  CHECK(raw->infer_calls == calls_before_loss2_500);
  CHECK(runner.hidden_reset_count() == count + 1);
  return true;
}

bool test_occlusion_relay(const CalibConfig& base) {
  constexpr double kPi = 3.14159265358979323846;
  CalibConfig cfg = base;
  cfg.tunables.latency_trim.vision_age_bias_ms = 0.0;
  CHECK(std::abs(cfg.runtime.state_machine.occlusion_hold_ms - 50.0) < 1e-9);
  CHECK(std::abs(cfg.runtime.state_machine.occlusion_coast_ms - 250.0) < 1e-9);
  CHECK(std::abs(cfg.runtime.state_machine.h_reset_on_vision_loss_ms - 300.0) < 1e-9);

  auto mock = std::make_unique<MockPolicyBackend>();
  MockPolicyBackend* raw = mock.get();
  raw->next_action = {{0.0f, 0.0f, 0.0f}};
  raw->next_est_pred.fill(0.0f);
  const double p_cx = 2.0;
  const double p_cy = 0.0;
  const double p_cz = 0.0;
  const double v_x = 0.0;
  const double v_y = 1.0;
  const double v_z = 0.0;
  raw->next_est_pred[0] = static_cast<float>(p_cx / 8.0);
  raw->next_est_pred[1] = static_cast<float>(p_cy / 8.0);
  raw->next_est_pred[2] = static_cast<float>(p_cz / 8.0);
  raw->next_est_pred[3] = static_cast<float>(v_x / 4.0);
  raw->next_est_pred[4] = static_cast<float>(v_y / 4.0);
  raw->next_est_pred[5] = static_cast<float>(v_z / 4.0);
  raw->next_est_pred[6] = 0.0f;
  PolicyRunner runner(cfg, std::move(mock));
  CHECK(runner.is_ready());

  const double yaw_latched = 0.3;
  const double pitch_latched = 0.1;
  const int64_t t0 = 10'000'000'000LL;
  RobotState st = make_state(t0);
  VisionPacket vis = make_fresh_vision(t0, 1);
  vis.exposure_ts_ns = t0;
  vis.target_epoch = 1;
  PolicyOutput out = runner.step(vis, st, t0);
  CHECK(raw->infer_calls == 1);
  CHECK(out.inference_valid);
  CHECK(out.fire_ready);
  CHECK(nearf(out.action_mean[0], 0.0f));
  CHECK(nearf(out.action_mean[1], 0.0f));

  VisionPacket lost = vis;
  lost.frame_seq = 2;
  lost.has_valid_target = false;
  lost.plates[0].clear();
  lost.exposure_ts_ns = t0 + 10'000'000LL;

  // 0~50 ms: hold last valid vision frame, run ONNX hold_latched path.
  int expected_infer_calls = 1;
  float prev_age_norm = -1.0f;
  for (int ms : {10, 30, 50}) {
    const int64_t now = t0 + static_cast<int64_t>(ms) * 1'000'000LL;
    st = make_state(now);
    out = runner.step(lost, st, now);
    ++expected_infer_calls;
    CHECK(raw->infer_calls == expected_infer_calls);
    CHECK(out.inference_valid);
    CHECK(out.fire_ready);
    CHECK(nearf(raw->last_obs[54], 0.0f));
    const float age_norm = raw->last_obs[55];
    CHECK(age_norm > prev_age_norm);
    prev_age_norm = age_norm;
  }
  const int calls_after_hold = raw->infer_calls;

  auto expected_coast_action = [&](double elapsed_ms, double cur_yaw,
                                   double cur_pitch) {
    const double tau = 0.15;
    const double dt_coast = elapsed_ms * 1e-3;
    const double dt_eff = tau * (1.0 - std::exp(-dt_coast / tau));
    const Eigen::AngleAxisd yaw_rot(yaw_latched, Eigen::Vector3d::UnitZ());
    const Eigen::AngleAxisd pitch_rot(-pitch_latched, Eigen::Vector3d::UnitY());
    const Eigen::Matrix3d R = (yaw_rot * pitch_rot).toRotationMatrix();
    const Eigen::Vector3d p0 = R * Eigen::Vector3d(p_cx, p_cy, p_cz);
    const Eigen::Vector3d v0 = R * Eigen::Vector3d(v_x, v_y, v_z);
    const double v_norm = v0.norm();
    const double ratio = v_norm / 0.20;
    const double w_v = std::clamp(ratio * ratio, 0.0, 1.0);
    const Eigen::Vector3d p_pred = p0 + (w_v * v0) * dt_eff;
    const double yaw_c = std::atan2(p_pred.y(), p_pred.x());
    const double pitch_c =
        std::atan2(p_pred.z(), std::hypot(p_pred.x(), p_pred.y()));
    const double blend = std::clamp((elapsed_ms - 50.0) / 50.0, 0.0, 1.0);
    const double w = 0.5 * (1.0 - std::cos(kPi * blend));
    const double yaw_aim = yaw_latched + w * (yaw_c - yaw_latched);
    const double pitch_aim = pitch_latched + w * (pitch_c - pitch_latched);
    std::array<float, 2> res{};
    res[0] = static_cast<float>(std::clamp((yaw_aim - cur_yaw) / 0.20, -1.0, 1.0));
    res[1] =
        static_cast<float>(std::clamp((pitch_aim - cur_pitch) / 0.15, -1.0, 1.0));
    return res;
  };

  // 50~250 ms: bounded relative-decay blind coast, forced fire disable.
  int64_t now = t0 + 60'000'000LL;
  st = make_state(now);
  out = runner.step(lost, st, now);
  CHECK(raw->infer_calls == calls_after_hold);
  CHECK(out.inference_valid);
  CHECK(!out.fire_ready);
  CHECK(out.action_mean[2] <= -0.9f);
  CHECK(nearf(out.action_mean[2], -1.0f, 1e-6f));
  auto exp60 = expected_coast_action(60.0, 0.3, 0.1);
  CHECK(std::abs(out.action_mean[0] - exp60[0]) < 2e-3f);
  CHECK(std::abs(out.action_mean[1] - exp60[1]) < 2e-3f);
  // First coast tick is smoothly blended from the latched aim: no command step.
  CHECK(std::abs(out.action_mean[0]) < 0.05f);
  CHECK(std::abs(out.action_mean[1]) < 0.05f);
  CHECK(runner.hidden_reset_count() == 0);

  now = t0 + 140'000'000LL;
  st = make_state(now);
  out = runner.step(lost, st, now);
  const float coast_act0_140 = out.action_mean[0];
  CHECK(raw->infer_calls == calls_after_hold);
  CHECK(out.inference_valid);
  CHECK(!out.fire_ready);
  CHECK(out.action_mean[2] <= -0.9f);

  now = t0 + 150'000'000LL;
  st = make_state(now);
  out = runner.step(lost, st, now);
  CHECK(raw->infer_calls == calls_after_hold);
  CHECK(out.inference_valid);
  CHECK(!out.fire_ready);
  CHECK(out.action_mean[2] <= -0.9f);
  auto exp150 = expected_coast_action(150.0, 0.3, 0.1);
  CHECK(std::abs(out.action_mean[0] - exp150[0]) < 2e-3f);
  CHECK(std::abs(out.action_mean[1] - exp150[1]) < 2e-3f);
  CHECK(std::abs(out.action_mean[0]) > 0.1f);
  CHECK(std::abs(out.action_mean[0] - coast_act0_140) < 0.05f);

  // Coast upper bound 250 ms remains active; beyond it (still < reset) frozen.
  now = t0 + 250'000'000LL;
  st = make_state(now);
  out = runner.step(lost, st, now);
  CHECK(raw->infer_calls == calls_after_hold);
  CHECK(out.inference_valid);
  CHECK(!out.fire_ready);
  CHECK(out.action_mean[2] <= -0.9f);
  auto exp250 = expected_coast_action(250.0, 0.3, 0.1);
  CHECK(std::abs(out.action_mean[0] - exp250[0]) < 2e-3f);
  CHECK(std::abs(out.action_mean[1] - exp250[1]) < 2e-3f);

  now = t0 + 290'000'000LL;
  st = make_state(now);
  out = runner.step(lost, st, now);
  CHECK(raw->infer_calls == calls_after_hold);
  CHECK(out.inference_valid);
  CHECK(!out.fire_ready);
  CHECK(out.action_mean[2] <= -0.9f);
  CHECK(nearf(out.action_mean[0], 0.0f, 1e-4f));
  CHECK(nearf(out.action_mean[1], 0.0f, 1e-4f));

  // Re-acquire before reset: hidden state was not advanced during coast.
  const int64_t t_fresh = t0 + 295'000'000LL;
  VisionPacket fresh = make_fresh_vision(t_fresh, 3);
  fresh.exposure_ts_ns = t_fresh;
  fresh.target_epoch = 1;
  st = make_state(t_fresh);
  out = runner.step(fresh, st, t_fresh);
  CHECK(raw->infer_calls == calls_after_hold + 1);
  CHECK(out.inference_valid);
  CHECK(nearf(raw->last_h_in[0], 1.0f));
  CHECK(runner.hidden_reset_count() == 0);

  // > h_reset_on_vision_loss_ms: clear hidden state + latches, skip inference.
  VisionPacket lost2 = fresh;
  lost2.frame_seq = 4;
  lost2.has_valid_target = false;
  lost2.plates[0].clear();
  lost2.exposure_ts_ns = t_fresh;
  const int64_t t_coast2 = t_fresh + 100'000'000LL;
  out = runner.step(lost2, make_state(t_coast2), t_coast2);
  CHECK(raw->infer_calls == calls_after_hold + 1);
  CHECK(out.inference_valid);
  CHECK(!out.fire_ready);
  const int calls_before_reset = raw->infer_calls;
  const int64_t t_reset = t_fresh + 310'000'000LL;
  out = runner.step(lost2, make_state(t_reset), t_reset);
  CHECK(raw->infer_calls == calls_before_reset);
  CHECK(!out.inference_valid);
  CHECK(runner.hidden_reset_count() == 1);
  CHECK(nearf(out.action_mean[0], 0.0f));
  CHECK(nearf(out.action_mean[1], 0.0f));
  CHECK(nearf(out.action_mean[2], 0.0f));
  CHECK(nearf(out.est_pred[0], 0.0f));

  const int64_t t_reset2 = t_fresh + 320'000'000LL;
  out = runner.step(lost2, make_state(t_reset2), t_reset2);
  CHECK(!out.inference_valid);
  CHECK(runner.hidden_reset_count() == 1);

  const int64_t t_rec = t_fresh + 330'000'000LL;
  VisionPacket fresh2 = make_fresh_vision(t_rec, 5);
  fresh2.exposure_ts_ns = t_rec;
  fresh2.target_epoch = 1;
  out = runner.step(fresh2, make_state(t_rec), t_rec);
  CHECK(raw->infer_calls == calls_before_reset + 1);
  CHECK(out.inference_valid);
  CHECK(nearf(raw->last_h_in[0], 0.0f));
  CHECK(runner.hidden_reset_count() == 1);

  // Rotating target (|omega| > 0.8 rad/s): freeze at latched inertial aim.
  auto mock_rot = std::make_unique<MockPolicyBackend>();
  MockPolicyBackend* raw_rot = mock_rot.get();
  raw_rot->next_action = {{0.0f, 0.0f, 0.0f}};
  raw_rot->next_est_pred.fill(0.0f);
  raw_rot->next_est_pred[0] = static_cast<float>(p_cx / 8.0);
  raw_rot->next_est_pred[4] = static_cast<float>(v_y / 4.0);
  raw_rot->next_est_pred[6] = static_cast<float>(2.0 / 12.0);
  PolicyRunner runner_rot(cfg, std::move(mock_rot));
  CHECK(runner_rot.is_ready());
  const int64_t t1 = 20'000'000'000LL;
  st = make_state(t1);
  VisionPacket vis1 = make_fresh_vision(t1, 1);
  vis1.exposure_ts_ns = t1;
  vis1.target_epoch = 1;
  out = runner_rot.step(vis1, st, t1);
  CHECK(out.inference_valid);
  CHECK(raw_rot->infer_calls == 1);
  VisionPacket lost_rot = vis1;
  lost_rot.frame_seq = 2;
  lost_rot.has_valid_target = false;
  lost_rot.plates[0].clear();
  lost_rot.exposure_ts_ns = t1;
  const int calls_rot = raw_rot->infer_calls;
  const int64_t now_rot = t1 + 150'000'000LL;
  st = make_state(now_rot);
  st.yaw_imu_rad = 0.34f;
  st.pitch_imu_rad = 0.13f;
  out = runner_rot.step(lost_rot, st, now_rot);
  CHECK(raw_rot->infer_calls == calls_rot);
  CHECK(out.inference_valid);
  CHECK(!out.fire_ready);
  CHECK(out.action_mean[2] <= -0.9f);
  CHECK(nearf(out.action_mean[0], (0.3f - 0.34f) / 0.20f, 2e-3f));
  CHECK(nearf(out.action_mean[1], (0.1f - 0.13f) / 0.15f, 2e-3f));
  return true;
}

bool test_cooldown_and_prev_action(const CalibConfig& base) {
  CalibConfig cfg = base;
  const int total = cfg.model_contract.obs_scaling.fire_cooldown_steps;
  CHECK(total == 5);

  auto mock = std::make_unique<MockPolicyBackend>();
  MockPolicyBackend* raw = mock.get();
  PolicyRunner runner(cfg, std::move(mock));
  CHECK(runner.is_ready());

  int64_t t = 4'000'000'000LL;
  VisionPacket vis = make_fresh_vision(t, 1);
  vis.target_epoch = 1;
  RobotState st = make_state(t);

  const int expected_ready[6] = {1, 0, 0, 0, 0, 1};
  const float expected_rem[6] = {0.0f, 0.8f, 0.6f, 0.4f, 0.2f, 0.0f};

  for (int i = 0; i < 6; ++i) {
    vis.frame_seq = static_cast<uint64_t>(i + 1);
    vis.exposure_ts_ns = t - 10'000'000LL;
    st = make_state(t);
    const bool even = (i % 2 == 0);
    raw->next_action = {{0.5f, -0.25f, even ? 1.5f : -1.5f}};
    PolicyOutput out = runner.step(vis, st, t);
    CHECK(out.inference_valid);
    const auto& obs = runner.last_obs();
    CHECK(nearf(obs[73], static_cast<float>(expected_ready[i])));
    CHECK(nearf(obs[74], expected_rem[i]));
    CHECK(out.fire_ready == (expected_ready[i] == 1));
    const int expected_cooldown = (i == 0) ? 0 : std::max(total - i, 0);
    CHECK(out.cooldown_steps == expected_cooldown);
    if (i == 0) {
      runner.notify_fire_executed();
    } else {
      const bool prev_even = ((i - 1) % 2 == 0);
      CHECK(nearf(obs[75], 0.5f));
      CHECK(nearf(obs[76], -0.25f));
      CHECK(nearf(obs[77], prev_even ? 1.0f : -1.0f));
    }
    t += 10'000'000LL;
  }
  return true;
}

bool test_nonfinite_protection(const CalibConfig& base) {
  CalibConfig cfg = base;
  ObsAssembler assembler(cfg);
  int64_t now = 5'000'000'000LL;

  RobotState bad = make_state(now);
  bad.g_body = {{std::numeric_limits<float>::quiet_NaN(), 0.0f, -1.0f}};
  bad.gyro_body_rads = {{std::numeric_limits<float>::infinity(), 1.0f, 2.0f}};
  bad.accel_sf_body_ms2 = {{std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::quiet_NaN()}};
  bad.pitch_enc_rad = std::numeric_limits<float>::quiet_NaN();
  bad.yaw_enc_rad = 0.5f;
  bad.v_prev_ms = 5.0f;  // outside [15,30] -> fallback 24.5

  VisionPacket vis = make_fresh_vision(now, 1);
  vis.plates[0].valid = 1.0f;
  vis.plates[0].corners_norm[3] = std::numeric_limits<float>::quiet_NaN();
  vis.armor_size = std::numeric_limits<float>::quiet_NaN();
  vis.cls_onehot = {{std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f}};

  auto obs = assembler.assemble(vis, bad, now, 0, 0,
                                {{std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(), 2.0f}});
  for (float v : obs) CHECK(std::isfinite(v));
  for (int i = 0; i < 18; ++i) CHECK(nearf(obs[i], 0.0f));
  CHECK(nearf(obs[60], 0.0f));
  CHECK(nearf(obs[61], 0.0f));
  CHECK(nearf(obs[62], -1.0f));
  CHECK(nearf(obs[63], 0.0f));
  CHECK(nearf(obs[64], 0.0f));
  CHECK(nearf(obs[65], 0.0f));
  CHECK(nearf(obs[66], 0.0f));
  CHECK(nearf(obs[67], 0.0f));
  CHECK(nearf(obs[68],
              9.81f * static_cast<float>(cfg.model_contract.obs_scaling.accel_obs_scale)));
  CHECK(nearf(obs[69], 0.0f));
  CHECK(nearf(obs[70], 0.0f));
  CHECK(nearf(obs[71], 1.0f));
  CHECK(nearf(obs[72], 0.0f));
  CHECK(nearf(obs[56], 0.0f));
  CHECK(nearf(obs[57], 0.0f));
  CHECK(nearf(obs[58], 1.0f));
  CHECK(nearf(obs[59], 0.0f));
  CHECK(nearf(obs[75], 0.0f));
  CHECK(nearf(obs[76], 0.0f));
  CHECK(nearf(obs[77], 1.0f));

  // Backend outputs with NaN hidden state: h_state must be cleared, tick output
  // discarded (no corrupted action passthrough) and inference_valid=false.
  auto mock = std::make_unique<MockPolicyBackend>();
  MockPolicyBackend* raw = mock.get();
  raw->next_action = {{0.2f, 0.1f, 0.0f}};
  raw->nan_h_out = true;
  PolicyRunner runner(cfg, std::move(mock));
  CHECK(runner.is_ready());

  RobotState ok_state = make_state(now);
  VisionPacket ok_vis = make_fresh_vision(now, 1);
  ok_vis.target_epoch = 1;
  PolicyOutput out = runner.step(ok_vis, ok_state, now);
  CHECK(!out.inference_valid);
  CHECK(runner.hidden_reset_count() == 1);
  CHECK(std::isfinite(out.action_mean[0]));
  CHECK(std::isfinite(out.action_mean[1]));
  CHECK(std::isfinite(out.action_mean[2]));
  CHECK(nearf(out.action_mean[0], 0.0f));
  CHECK(nearf(out.action_mean[1], 0.0f));
  CHECK(nearf(out.action_mean[2], 0.0f));
  const float finite_dummy = out.infer_ms;
  CHECK(std::isfinite(finite_dummy));

  // Next step must see zero h_in (not poisoned by NaN h_out).
  raw->nan_h_out = false;
  raw->next_action = {{std::numeric_limits<float>::quiet_NaN(), 0.1f, 0.2f}};
  raw->inf_h_out = true;
  int64_t now2 = now + 10'000'000LL;
  ok_state = make_state(now2);
  ok_vis.frame_seq = 2;
  ok_vis.exposure_ts_ns = now2 - 10'000'000LL;
  out = runner.step(ok_vis, ok_state, now2);
  CHECK(!out.inference_valid);
  CHECK(runner.hidden_reset_count() == 2);
  CHECK(std::isfinite(raw->last_h_in[0]));
  CHECK(std::isnan(raw->last_h_in[0]) == false);
  CHECK(nearf(raw->last_h_in[0], 0.0f));
  CHECK(nearf(raw->last_h_in[684], 0.0f));
  // Non-finite action must be discarded rather than passed through.
  for (float a : out.action_mean) CHECK(std::isfinite(a));
  for (float e : out.est_pred) CHECK(std::isfinite(e));
  for (float v : runner.last_obs()) CHECK(std::isfinite(v));
  return true;
}

bool test_aux_ff_propagation_and_safety(const CalibConfig& base) {
  auto mock = std::make_unique<MockPolicyBackend>();
  MockPolicyBackend* raw = mock.get();
  raw->provide_aux = true;
  raw->next_action = {{0.1f, -0.05f, 0.0f}};
  // Exceeds +/-3.0 yaw and +/-2.0 pitch bounds -> must be clamped.
  raw->next_aux_ff = {{4.5f, -3.2f, 2.0f, 1.0f}};

  PolicyRunner runner(base, std::move(mock));
  CHECK(runner.is_ready());
  CHECK(runner.has_aux_ff());

  int64_t now = 5'000'000'000LL;
  VisionPacket vis = make_fresh_vision(now, 10);
  RobotState st = make_state(now);
  PolicyOutput out = runner.step(vis, st, now);
  CHECK(out.inference_valid);
  CHECK(runner.last_aux_ff().valid);
  CHECK(runner.last_aux_ff().has_valid_face);
  CHECK(runner.last_aux_ff().best_plate_idx == 2);
  CHECK(nearf(runner.last_aux_ff().yaw_rate_ff_rads, 3.0f));
  CHECK(nearf(runner.last_aux_ff().pitch_rate_ff_rads, -2.0f));

  // has_valid_face == 0 -> aux_ff must be invalidated.
  raw->next_aux_ff = {{1.2f, 0.3f, 0.0f, 0.0f}};
  now += 10'000'000LL;
  vis.frame_seq = 11;
  vis.exposure_ts_ns = now - 10'000'000LL;
  st = make_state(now);
  out = runner.step(vis, st, now);
  CHECK(out.inference_valid);
  CHECK(!runner.last_aux_ff().valid);

  // NaN in aux_ff -> must be rejected while keeping inference_valid intact.
  raw->next_aux_ff = {{std::numeric_limits<float>::quiet_NaN(), 0.2f, 1.0f, 1.0f}};
  now += 10'000'000LL;
  vis.frame_seq = 12;
  vis.exposure_ts_ns = now - 10'000'000LL;
  st = make_state(now);
  out = runner.step(vis, st, now);
  CHECK(out.inference_valid);
  CHECK(!runner.last_aux_ff().valid);

  // Re-establish valid aux_ff, then lose target past hold window -> must clear.
  raw->next_aux_ff = {{-1.25f, 0.45f, 1.0f, 1.0f}};
  now += 10'000'000LL;
  vis.frame_seq = 13;
  vis.exposure_ts_ns = now - 10'000'000LL;
  st = make_state(now);
  out = runner.step(vis, st, now);
  CHECK(runner.last_aux_ff().valid);
  CHECK(nearf(runner.last_aux_ff().yaw_rate_ff_rads, -1.25f));
  CHECK(nearf(runner.last_aux_ff().pitch_rate_ff_rads, 0.45f));

  // Occlusion past hold window: first loss tick starts timer, +60ms enters blind_stage -> clears aux_ff.
  VisionPacket empty_vis{};
  empty_vis.frame_seq = 14;
  empty_vis.target_epoch = vis.target_epoch;
  empty_vis.exposure_ts_ns = now;
  empty_vis.has_valid_target = false;
  now += 10'000'000LL;
  st = make_state(now);
  (void)runner.step(empty_vis, st, now);
  now += 60'000'000LL;
  empty_vis.frame_seq = 15;
  empty_vis.exposure_ts_ns = now;
  st = make_state(now);
  (void)runner.step(empty_vis, st, now);
  CHECK(!runner.last_aux_ff().valid);
  return true;
}

#ifdef REAL_HAVE_ONNXRUNTIME
bool test_real_onnx(const CalibConfig& base) {
  CalibConfig cfg = base;
  real_policy::OnnxRuntimeBackend backend;
  std::string err;
  if (!backend.load(cfg, &err)) {
    std::cerr << "FAIL real ONNX load: " << err << "\n";
    return false;
  }
  CHECK(backend.is_loaded());

  std::array<float, 78> obs{};
  obs.fill(0.0f);
  obs[62] = -1.0f;   // g_body fallback
  obs[73] = 1.0f;    // fire_ready
  obs[71] = 1.0f;    // cos(yaw_enc)
  obs[68] = 0.981f;  // accel z
  std::array<float, real_policy::kHiddenDim> h{};
  h.fill(0.0f);
  std::array<float, 3> action{};
  std::array<float, 15> est{};
  std::array<float, real_policy::kHiddenDim> h_out{};
  std::array<float, real_policy::kHiddenDim> prev_h{};
  prev_h.fill(0.0f);

  constexpr int kIters = 200;
  std::vector<double> lat_ms;
  lat_ms.reserve(kIters);
  bool h_nonzero = false;
  bool h_changed = false;

  for (int i = 0; i < kIters; ++i) {
    obs[55] = static_cast<float>((i % 20) * 0.01);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = backend.infer(obs, h, action, est, h_out);
    const auto t1 = std::chrono::steady_clock::now();
    CHECK(ok);
    for (float v : action) CHECK(std::isfinite(v));
    for (float v : est) CHECK(std::isfinite(v));
    for (std::size_t k = 0; k < h_out.size(); ++k) {
      CHECK(std::isfinite(h_out[k]));
      if (std::fabs(h_out[k]) > 1e-6f) h_nonzero = true;
      if (std::fabs(h_out[k] - prev_h[k]) > 1e-9f) h_changed = true;
    }
    lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    prev_h = h_out;
    h = h_out;
  }
  CHECK(h_nonzero);
  CHECK(h_changed);

  std::sort(lat_ms.begin(), lat_ms.end());
  double sum = 0.0;
  for (double v : lat_ms) sum += v;
  const double avg = sum / static_cast<double>(lat_ms.size());
  const double p50 = lat_ms[lat_ms.size() / 2];
  const double p95 = lat_ms[(lat_ms.size() * 95) / 100];
  const double p99 = lat_ms[(lat_ms.size() * 99) / 100];
  const double max_v = lat_ms.back();
  std::cout << "[policy_module] real ONNX 200-step latency ms: avg=" << avg
            << " P50=" << p50 << " P95=" << p95 << " P99=" << p99
            << " Max=" << max_v << "\n";
  CHECK(avg < 1.5);

  // Also verify 4-output aux_ff ONNX loading and 3-out vs 4-out parity.
  if (base.meta.models.count("real2sim_ff65_15_aux") > 0) {
    CalibConfig aux_cfg = base;
    aux_cfg.meta.active_model = "real2sim_ff65_15_aux";
    real_policy::OnnxRuntimeBackend aux_backend;
    std::string aux_err;
    if (!aux_backend.load(aux_cfg, &aux_err)) {
      std::cerr << "FAIL real aux ONNX load: " << aux_err << "\n";
      return false;
    }
    CHECK(aux_backend.is_loaded());
    CHECK(aux_backend.has_aux_ff());
    CHECK(!backend.has_aux_ff());

    std::array<float, 78> obs0{};
    obs0.fill(0.0f);
    obs0[17] = 1.0f;   // plate 0 valid
    obs0[10] = 0.4f;   // pnp z_norm
    obs0[54] = 1.0f;   // is_new_frame
    obs0[62] = -1.0f;  // g_body
    obs0[68] = 0.981f;
    obs0[71] = 1.0f;
    obs0[73] = 1.0f;
    std::array<float, real_policy::kHiddenDim> h0{};
    h0.fill(0.0f);
    std::array<float, 3> a3{}, a4{};
    std::array<float, 15> e3{}, e4{};
    std::array<float, real_policy::kHiddenDim> ho3{}, ho4{};
    std::array<float, 4> aux_ff{};
    bool aux_valid = false;
    CHECK(backend.infer(obs0, h0, a3, e3, ho3));
    CHECK(aux_backend.infer_with_aux(obs0, h0, a4, e4, ho4, aux_ff, aux_valid));
    CHECK(aux_valid);
    for (float v : aux_ff) CHECK(std::isfinite(v));
    for (std::size_t i = 0; i < a3.size(); ++i) CHECK(nearf(a3[i], a4[i], 1e-5f));
    for (std::size_t i = 0; i < e3.size(); ++i) CHECK(nearf(e3[i], e4[i], 1e-5f));
  }
  return true;
}
#else
bool test_real_onnx(const CalibConfig&) {
  std::cout << "[policy_module] SKIP real ONNX inference test: REAL_HAVE_ONNXRUNTIME not defined\n";
  return true;
}
#endif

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
      {"obs_assembly", test_obs_assembly},
      {"vision_age_and_stale", test_vision_age_and_stale},
      {"hidden_reset", test_hidden_reset},
      {"occlusion_relay", test_occlusion_relay},
      {"cooldown_and_prev_action", test_cooldown_and_prev_action},
      {"nonfinite_protection", test_nonfinite_protection},
      {"aux_ff_propagation_and_safety", test_aux_ff_propagation_and_safety},
      {"real_onnx", test_real_onnx},
  };
  int passed = 0;
  int total = 0;
  for (const auto& c : cases) {
    ++total;
    const bool ok = c.fn(cfg);
    if (ok) {
      ++passed;
      std::cout << "[PASS] policy/" << c.name << "\n";
    } else {
      std::cerr << "[FAIL] policy/" << c.name << "\n";
    }
  }
  std::cout << "policy_module: " << passed << "/" << total << " passed\n";
  return (passed == total) ? 0 : 1;
}
