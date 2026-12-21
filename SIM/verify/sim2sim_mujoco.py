"""
Independent MuJoCo Sim2Sim Verification Benchmark across all 4x4 (16) Ego x Target Modes.

Runs real 1000 Hz MuJoCo rigid-body physics (using URDF-verified MJCF model + real MuJoCo
gyro/accelerometer/framequat sensors + DM4310 24V torque-speed saturation) while stepping
the exported ONNX (or PyTorch .pt) persistent-GRU policy at strictly 100 Hz (<= 20 Hz fire cap).
"""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import numpy as np
import mujoco
import torch
import yaml

from sim.math_utils import wrap_angle, dir_to_yaw_elev, rotmat_to_6d
from sim.target_arena import TargetAndEgoArena
from sim.ballistics import BallisticsEngine
from sim.auto_aim_env import ACTOR_OBS_DIM, CRITIC_OBS_DIM, ESTIMATOR_TARGET_DIM, ACTION_DIM
from train.networks import AsymmetricGRUActorCritic, ONNXDeployActor
from .build_clean_mjcf import build_clean_mjcf


class PolicyRunner:
    """Unified wrapper to run either ONNX Runtime or PyTorch checkpoint policy."""

    def __init__(self, model_path: str) -> None:
        self.use_onnx = model_path.endswith(".onnx")
        if self.use_onnx:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            self.obs_dim = int(self.sess.get_inputs()[0].shape[-1])
            self.h_dim = int(self.sess.get_inputs()[1].shape[-1])
        else:
            ckpt = torch.load(model_path, map_location="cpu")
            ppo_cfg = ckpt["train_cfg"]["ppo"]
            self.obs_dim = ACTOR_OBS_DIM
            ac = AsymmetricGRUActorCritic(
                actor_obs_dim=ACTOR_OBS_DIM,
                critic_obs_dim=CRITIC_OBS_DIM,
                est_dim=ESTIMATOR_TARGET_DIM,
                action_dim=ACTION_DIM,
                gru_hidden=int(ppo_cfg["gru_hidden_size"]),
                actor_mlp_dims=list(ppo_cfg["actor_mlp_dims"]),
                critic_mlp_dims=list(ppo_cfg["critic_mlp_dims"]),
            )
            ac.load_state_dict(ckpt["policy_state_dict"])
            ac.eval()
            self.net = ONNXDeployActor(ac).eval()
            self.h_dim = ac.gru_hidden
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, self.h_dim), dtype=np.float32)

    def step(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obs_in = obs.astype(np.float32).reshape(1, self.obs_dim)
        if self.use_onnx:
            outs = self.sess.run(None, {"obs": obs_in, "h_in": self.h})
            act, est, h_out = outs[0], outs[1], outs[2]
            self.h = h_out
            return act[0], est[0]
        with torch.no_grad():
            act, est, h_out = self.net(torch.from_numpy(obs_in), torch.from_numpy(self.h))
            self.h = h_out.numpy()
            return act[0].numpy(), est[0].numpy()


def dm4310_clamp(tau_cmd: float, rel_omega: float, tau_peak: float = 7.0) -> float:
    w_rated = 12.5664
    w_noload = 20.9440
    speed_along = math.copysign(1.0, tau_cmd) * rel_omega if abs(tau_cmd) > 1e-6 else 0.0
    frac = max(0.0, min(1.0, (w_noload - speed_along) / (w_noload - w_rated)))
    t_max = tau_peak * frac
    return max(-t_max, min(t_max, tau_cmd))


def run_sim2sim_episode(
    mj_model: mujoco.MjModel,
    runner: PolicyRunner,
    robot_cfg: dict,
    ego_mode: int,
    tgt_mode: int,
    ep_sec: float = 4.0,
    seed: int = 0,
) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cpu")

    data = mujoco.MjData(mj_model)
    arena = TargetAndEgoArena(1, robot_cfg, dev)
    ballistics = BallisticsEngine(robot_cfg, dev)

    arena.reset(
        torch.tensor([0]),
        ego_modes=torch.tensor([ego_mode]),
        tgt_modes=torch.tensor([tgt_mode]),
        dist_range=(0.8, 7.5),
        ego_v_max=2.5,
        ego_w_max=12.0,
        tgt_v_max=3.0,
        tgt_w_max=12.0,
    )

    # Set initial chassis & gimbal pose in MuJoCo pointing near target
    pivot = arena.get_ego_pitch_pivot_world()[0].numpy()
    tgt_c = arena.tgt_pos[0].numpy().copy()
    tgt_c[2] += 0.5 * float(arena.tgt_z1[0] + arena.tgt_z2[0])
    d_vec = tgt_c - pivot
    yaw0 = math.atan2(d_vec[1], d_vec[0]) + np.random.uniform(-0.12, 0.12)
    elev0 = max(math.radians(-9.5), min(math.radians(40.0), math.atan2(d_vec[2], max(math.hypot(d_vec[0], d_vec[1]), 0.1))))

    ego_yaw0 = float(arena.ego_yaw[0])
    data.qpos[0:3] = arena.ego_pos[0].numpy()
    data.qpos[3] = ego_yaw0
    data.qpos[4] = float(wrap_angle(torch.tensor(yaw0 - ego_yaw0)))
    data.qpos[5] = elev0
    data.ctrl[0:3] = arena.ego_pos[0].numpy()
    data.ctrl[3] = ego_yaw0
    data.ctrl[4] = 0.0
    data.ctrl[5] = 0.0
    # Warm-start 5 substeps so chassis support forces & IMU accelerometer settle to exact +9.81!
    for _ in range(5):
        mujoco.mj_step(mj_model, data)
    # Track continuous unwrapped ego yaw so stiff position servo never wraps by 2*pi!
    ego_yaw_unwrapped = ego_yaw0

    runner.reset()

    cam_cfg = robot_cfg["camera_intrinsics"]
    fx, fy, cx, cy = cam_cfg["fx_nominal_px"], cam_cfg["fy_nominal_px"], cam_cfg["cx_nominal_px"], cam_cfg["cy_nominal_px"]
    W, H = cam_cfg["width_px"], cam_cfg["height_px"]
    pitch_soft_min = math.radians(float(robot_cfg["joints"]["pitch"]["limits_std_elev_deg"]["soft_min_deg"]))
    pitch_soft_max = math.radians(float(robot_cfg["joints"]["pitch"]["limits_std_elev_deg"]["soft_max_deg"]))
    grav_ff_nom = float(robot_cfg["joints"]["pitch"]["static_gravity_torque_at_zero_nm"])

    cam_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "camera_site")
    imu_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "imu_site")

    n_steps = int(ep_sec / 0.01)
    prev_act = np.zeros(3, dtype=np.float32)
    cooldown = 0
    v_prev = float(np.random.uniform(24.0, 25.0))
    fire_delay = 0.035
    k_drag = torch.tensor([ballistics.k_drag_nom])

    shots = 0
    hits = 0
    ang_errs = []
    min_pitch_deg = 90.0
    max_pitch_deg = -90.0
    fire_times = []

    yaw_des = yaw0
    pitch_des = elev0
    prev_yaw_des = yaw0
    prev_pitch_des = elev0
    yaw_vel_ff = 0.0
    pitch_vel_ff = 0.0

    # Simple 2-step (20ms) vision latency queue (54 floats = Top-3 plates x 18 floats)
    vis_queue = [np.zeros(54, dtype=np.float32) for _ in range(2)]

    for step in range(n_steps):
        # 1. Read MuJoCo exact sensor states
        R_imu = data.site_xmat[imu_site_id].reshape(3, 3)
        p_cam = data.site_xpos[cam_site_id]
        R_cam = data.site_xmat[cam_site_id].reshape(3, 3)

        g_body = -R_imu[2, :]  # unit gravity in IMU body frame
        gyro = data.sensordata[0:3] + np.random.normal(0, 0.015, 3)
        accel = data.sensordata[3:6] + np.random.normal(0, 0.5, 3)
        yaw_enc = float(data.qpos[4])
        pitch_enc = float(data.qpos[5])
        min_pitch_deg = min(min_pitch_deg, math.degrees(pitch_enc))
        max_pitch_deg = max(max_pitch_deg, math.degrees(pitch_enc))

        # Current inertial gimbal yaw & pitch from IMU orientation
        fwd = R_imu[:, 0]
        cur_yaw = math.atan2(fwd[1], fwd[0])
        cur_pitch = math.atan2(fwd[2], max(math.hypot(fwd[0], fwd[1]), 1e-6))

        # 2. Virtual CS016+6mm projection with nearest-to-center selection
        armor_pos_w, armor_norm_w, _ = arena.predict_armors_at(torch.tensor([0.0]))
        ap_w = armor_pos_w[0].numpy()   # [4, 3]
        an_w = armor_norm_w[0].numpy()  # [4, 3]
        ap_c = (ap_w - p_cam) @ R_cam
        an_c = an_w @ R_cam

        # Select Top-3 visible armor plates by frontal incidence (max cos_inc),
        # matching sim/virtual_vision.py; center distance only breaks ties.
        vis_candidates = []
        for k in range(4):
            if ap_c[k, 0] < 0.25:
                continue
            vdir = ap_c[k] / max(np.linalg.norm(ap_c[k]), 1e-6)
            cos_inc_k = float(np.dot(-vdir, an_c[k]))
            if cos_inc_k < math.cos(math.radians(70.0)):
                continue
            uk = cx - fx * (ap_c[k, 1] / ap_c[k, 0])
            vk = cy - fy * (ap_c[k, 2] / ap_c[k, 0])
            if 10 <= uk <= W - 10 and 10 <= vk <= H - 10:
                d2 = (uk - cx) ** 2 + (vk - cy) ** 2
                vis_candidates.append((-cos_inc_k, d2, k))
        vis_candidates.sort(key=lambda x: (x[0], x[1]))

        pkt = np.zeros(54, dtype=np.float32)
        for slot_idx, (_, _, bk) in enumerate(vis_candidates[:3]):
            off = slot_idx * 18
            pc = ap_c[bk]
            nc = an_c[bk]
            up_c = R_cam[2, :]
            tc = np.cross(up_c, nc)
            tc /= max(np.linalg.norm(tc), 1e-6)
            uc = np.cross(nc, tc)
            hw = 0.5 * float(arena.tgt_armor_w[0])
            hh = 0.5 * float(arena.tgt_armor_h[0])
            c_idx = off
            for sw, sh in [(-1, 1), (1, 1), (1, -1), (-1, -1)]:
                c3 = pc + sw * hw * tc + sh * hh * uc
                u = cx - fx * (c3[1] / max(c3[0], 0.1)) + np.random.normal(0, 1.0)
                v = cy - fy * (c3[2] / max(c3[0], 0.1)) + np.random.normal(0, 1.0)
                pkt[c_idx] = (u - cx) / fx
                pkt[c_idx + 1] = (v - cy) / fy
                c_idx += 2
            pnp_p = pc.copy()
            pnp_p[0] += np.random.normal(0, 0.0038 * pc[0] * pc[0])
            pkt[off + 8 : off + 11] = pnp_p / 8.0
            pkt[off + 11 : off + 14] = nc
            pkt[off + 14 : off + 17] = tc
            pkt[off + 17] = 1.0

        if step == 0:
            vis_queue = [pkt.copy(), pkt.copy()]
            vis_pkt = pkt
        else:
            vis_queue.append(pkt)
            vis_pkt = vis_queue.pop(0)

        # 3. Assemble 78-dim Tri-Plate Actor observation (exact match with sim/auto_aim_env.py!)
        cls_oh = np.zeros(3, dtype=np.float32)
        cls_oh[int(arena.tgt_class[0])] = 1.0
        if runner.obs_dim >= 78:
            vis_slice = vis_pkt[0:54]
        elif runner.obs_dim == 60:
            vis_slice = vis_pkt[0:36]
        else:
            vis_slice = vis_pkt[0:18]
        obs = np.concatenate([
            vis_slice,                                                  # 54 (or 36/18 for legacy)
            np.array([1.0, 0.02 / 0.20, float(arena.tgt_armor_size[0])], dtype=np.float32),  # 3
            cls_oh,                                                     # 3
            g_body.astype(np.float32),                                  # 3
            (gyro * 0.2).astype(np.float32),                            # 3
            (accel * 0.1).astype(np.float32),                           # 3
            np.array([pitch_enc, math.sin(yaw_enc), math.cos(yaw_enc)], dtype=np.float32),   # 3
            np.array([(v_prev - 24.5), float(cooldown == 0), cooldown / 5.0], dtype=np.float32),  # 3
            prev_act,                                                   # 3
        ])  # Total 78 (or 60/42 for legacy)

        act, _ = runner.step(obs)
        act = np.clip(act, -1.0, 1.0)
        prev_act = act.astype(np.float32)

        yaw_des = float(wrap_angle(torch.tensor(cur_yaw + 0.20 * act[0])))
        pitch_des = max(pitch_soft_min, min(pitch_soft_max, cur_pitch + 0.15 * act[1]))

        # Fire control with strict <= 20 Hz (5-step / 50ms) cap
        if cooldown == 0 and act[2] > 0.0:
            shots += 1
            fire_times.append(step * 0.01)
            v_shot = float(np.random.uniform(24.0, 25.0))
            v_prev = v_shot
            R_t = torch.from_numpy(R_imu.astype(np.float32)).unsqueeze(0)
            yw_v = torch.tensor([float(data.qvel[3] + data.qvel[4])])
            pt_v = torch.tensor([float(data.qvel[5])])
            is_hit, _, _ = ballistics.evaluate_shot_hit(
                arena, R_t, yw_v, pt_v, torch.tensor([fire_delay]),
                torch.tensor([v_shot]), k_drag, spread_std_rad=torch.tensor([math.radians(0.14)]),
            )
            if bool(is_hit[0]):
                hits += 1
            cooldown = 5
        cooldown = max(0, cooldown - 1)

        # Log instantaneous aiming error against privileged lead target (matches auto_aim_env.py)
        lead = ballistics.compute_optimal_lead_target(
            arena, torch.tensor([cur_yaw]), torch.tensor([cur_pitch]), torch.tensor([0.0]), k_drag
        )
        ang_errs.append(math.degrees(float(lead["ang_err"][0])))

        # 4. Step 10 x 1ms MuJoCo physics (1000 Hz MCU cascade PID + DM4310 envelope!)
        ego_pos_prev = arena.ego_pos[0].numpy().copy()
        ego_yaw_prev = ego_yaw_unwrapped
        arena.step(0.01)
        ego_pos_next = arena.ego_pos[0].numpy().copy()
        ego_yaw_next = ego_yaw_unwrapped + float(arena.ego_yaw_vel[0]) * 0.01
        ego_yaw_unwrapped = ego_yaw_next

        # MCU-side velocity feedforward from consecutive target angles (matches DM4310GimbalSim 40ms LPF)
        raw_y_ff = max(-6.0, min(6.0, float(wrap_angle(torch.tensor(yaw_des - prev_yaw_des))) / 0.01))
        raw_p_ff = max(-3.0, min(3.0, (pitch_des - prev_pitch_des) / 0.01))
        yaw_vel_ff = 0.75 * yaw_vel_ff + 0.25 * raw_y_ff
        pitch_vel_ff = 0.75 * pitch_vel_ff + 0.25 * raw_p_ff
        if pitch_des <= pitch_soft_min + 0.02:
            pitch_vel_ff = max(0.0, pitch_vel_ff)
        if pitch_des >= pitch_soft_max - 0.02:
            pitch_vel_ff = min(0.0, pitch_vel_ff)
        prev_yaw_des = yaw_des
        prev_pitch_des = pitch_des

        for sub in range(10):
            frac = (sub + 1) / 10.0
            # Smoothly drive stiff chassis actuators (preserves real gravity + acceleration on IMU!)
            data.ctrl[0:3] = ego_pos_prev + frac * (ego_pos_next - ego_pos_prev)
            data.ctrl[3] = ego_yaw_prev + frac * (ego_yaw_next - ego_yaw_prev)

            R_cur = data.site_xmat[imu_site_id].reshape(3, 3)
            fwd_c = R_cur[:, 0]
            y_cur = math.atan2(fwd_c[1], fwd_c[0])
            p_cur = math.atan2(fwd_c[2], max(math.hypot(fwd_c[0], fwd_c[1]), 1e-6))

            y_err = float(wrap_angle(torch.tensor(yaw_des - y_cur)))
            p_err = pitch_des - p_cur
            y_vel_world = float(data.qvel[3] + data.qvel[4])
            p_vel_world = float(data.qvel[5])

            tau_y = dm4310_clamp(120.0 * y_err + 6.6 * (yaw_vel_ff - y_vel_world), float(data.qvel[4]))
            tau_p = dm4310_clamp(62.0 * p_err + 2.0 * (pitch_vel_ff - p_vel_world) + grav_ff_nom * math.cos(p_cur), float(data.qvel[5]))

            data.ctrl[4] = tau_y
            data.ctrl[5] = tau_p
            mujoco.mj_step(mj_model, data)

    max_hz = 0.0
    if len(fire_times) >= 2:
        min_dt = min(fire_times[i + 1] - fire_times[i] for i in range(len(fire_times) - 1))
        max_hz = 1.0 / max(min_dt, 1e-6)

    return {
        "shots": float(shots),
        "hits": float(hits),
        "hit_rate": hits / max(shots, 1),
        "hps": hits / ep_sec,
        "sps": shots / ep_sec,
        "max_fire_hz": max_hz,
        "mean_ang_err_deg": float(np.mean(ang_errs)),
        "min_pitch_deg": min_pitch_deg,
        "max_pitch_deg": max_pitch_deg,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="MuJoCo Independent 4x4 Sim2Sim Verification")
    p.add_argument("--model", required=True, help="Path to actor_policy.onnx or best_policy.pt")
    p.add_argument("--robot_cfg", default="configs/robot_config.yaml")
    p.add_argument("--episodes_per_cell", type=int, default=2)
    p.add_argument("--ep_sec", type=float, default=3.0)
    args = p.parse_args()

    with open(args.robot_cfg, "r", encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)

    xml_path = build_clean_mjcf(args.robot_cfg, "verify/rm_gimbal_clean.xml")
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    runner = PolicyRunner(args.model)

    mode_names = ["Static", "Spin", "Move", "Spin+Move"]
    print(f"\n=== MuJoCo Sim2Sim 4x4 Matrix Verification ({args.model}) ===")
    print(f"{'Ego x Target':24s} | {'HitRate':>7s} | {'HPS':>6s} | {'SPS':>6s} | {'MaxHz':>6s} | {'Err(deg)':>8s} | {'PitchRange(deg)':>15s}")
    print("-" * 88)

    for em in range(4):
        for tm in range(4):
            res_list = [
                run_sim2sim_episode(mj_model, runner, robot_cfg, em, tm, ep_sec=args.ep_sec, seed=100 * em + 10 * tm + k)
                for k in range(args.episodes_per_cell)
            ]
            tot_hits = sum(r["hits"] for r in res_list)
            tot_shots = sum(r["shots"] for r in res_list)
            hr = tot_hits / max(tot_shots, 1.0)
            hps = tot_hits / (args.ep_sec * args.episodes_per_cell)
            sps = tot_shots / (args.ep_sec * args.episodes_per_cell)
            max_hz = max(r["max_fire_hz"] for r in res_list)
            err = np.mean([r["mean_ang_err_deg"] for r in res_list])
            pmin = min(r["min_pitch_deg"] for r in res_list)
            pmax = max(r["max_pitch_deg"] for r in res_list)
            label = f"E:{mode_names[em]:9s} T:{mode_names[tm]:9s}"
            print(f"{label:24s} | {hr*100:6.1f}% | {hps:6.1f} | {sps:6.1f} | {max_hz:6.1f} | {err:8.2f} | [{pmin:+5.1f}, {pmax:+5.1f}]")


if __name__ == "__main__":
    main()
