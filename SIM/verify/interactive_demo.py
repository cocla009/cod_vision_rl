"""
Real-Time Interactive Dual-View RoboMaster RL Auto-Aim Playground & Visualizer.

Left Panel  : Top-down tactical arena with Ego omni-wheel chassis, gimbal turret, 45° CS016 FOV,
              Enemy square/rectangular (r1,r2) 4-armor robot, and REAL 3D air-drag flying bullets!
Right Panel : First-person Hikrobot CS016 (6mm) camera sight HUD showing detected 4 corners,
              EstimatorNet predicted center/velocity, fire flash, Option A pitch gauge, & live DPS/HitRate!

Interactive Controls (Default: DRIVE YOUR OWN CAR [EGO] while Enemy AI moves/spins!):
  W/A/S/D   : Drive your omni-wheel robot (gimbal-relative: W=fwd, S=back, A=left, D=right!)
  Q / E     : Decrease / Increase your chassis spin speed (-12 ~ +12 rad/s)
  V         : Toggle sinusoidal variable-speed spin on your robot
  X         : Instant brake (stop translation & spin)
  Space     : FIRE TRIGGER (Hold/Tap Space to allow shooting; release to hold fire!)
  G         : Toggle Space mode (RL Fire-Window Gate vs Manual Force-Fire on Space)
  M         : Toggle Auto-Fire mode (fire automatically without holding Space)
  F         : Toggle RL Auto-Aim ON/OFF
  7 / 8 / 9 / 0 : Switch Enemy AI mode (7=Static, 8=Spin, 9=Strafe, 0=SinSpin+Strafe!)
  1 / 2 / 3 : Switch Enemy class (1=Infantry, 2=Sentry, 3=Hero large armor)
  R         : Toggle Enemy Square vs Rectangular (r1 != r2) chassis
  H         : Cycle Terrain (Flat-Flat -> High-to-Low 350mm -> Low-to-High 350mm -> High-High)
  Tab       : Switch manual control between [EGO] (your car) and [ENEMY] car
  N         : Reset stats & episode
  Esc       : Quit

Headless Video Recording (for cloud L40S without GUI):
  python -m verify.interactive_demo --model runs/l40s_full/actor_policy.onnx --headless --save_video demo.mp4 --seconds 12
"""
from __future__ import annotations
import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml

from sim.math_utils import wrap_angle, euler_yaw_elev_roll_to_rotmat, gravity_in_body, rotmat_to_6d
from sim.dm4310_gimbal import DM4310GimbalSim
from sim.ballistics import BallisticsEngine
from sim.target_arena import TargetAndEgoArena
from sim.virtual_vision import VirtualVisionPipeline
from verify.sim2sim_mujoco import PolicyRunner


@dataclass
class FlyingBullet:
    pos: np.ndarray      # [3] world position
    vel: np.ndarray      # [3] world velocity
    trail: list          # recent world XY points
    age: float = 0.0
    alive: bool = True
    hit: bool = False


class InteractivePlayground:
    def __init__(
        self,
        model_path: str,
        robot_cfg_path: str = "configs/robot_config.yaml",
        train_cfg_path: str = "configs/train_config.yaml",
        use_dr: bool = False,
        log_path: str | None = None,
        min_dist: float = 0.8,
        max_dist: float = 5.0,
    ) -> None:
        self.model_path = str(model_path)
        self.min_dist = float(max(0.6, min_dist))
        self.max_dist = float(max(self.min_dist + 1.0, max_dist))
        self.log_path = log_path
        self._log_fp = None
        self._log_frames = 0
        if self.log_path:
            lp = Path(self.log_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = open(lp, "w", encoding="utf-8")
            self._log_fp.write(json.dumps({
                "type": "header",
                "model": self.model_path,
                "use_dr": bool(use_dr),
                "min_dist": self.min_dist,
                "max_dist": self.max_dist,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, ensure_ascii=False) + "\n")
            self._log_fp.flush()
        with open(robot_cfg_path, "r", encoding="utf-8") as f:
            self.robot_cfg = yaml.safe_load(f)
        with open(train_cfg_path, "r", encoding="utf-8") as f:
            self.train_cfg = yaml.safe_load(f)

        self.dev = torch.device("cpu")
        self.dt = 0.01  # 100 Hz control tick
        self.dr_scale = 0.6 if use_dr else 0.0

        self.runner = PolicyRunner(model_path)
        self.gimbal = DM4310GimbalSim(1, self.robot_cfg, self.train_cfg["domain_randomization"], self.dev)
        self.arena = TargetAndEgoArena(1, self.robot_cfg, self.dev)
        self.ballistics = BallisticsEngine(self.robot_cfg, self.dev)
        self.vision = VirtualVisionPipeline(1, self.robot_cfg, self.train_cfg["domain_randomization"], self.dt, self.dev)

        # Manual control state (Default: drive YOUR OWN CAR [EGO] shooting AI-driven Enemy!)
        self.control_who = "EGO"    # "EGO" (your car) or "ENEMY"
        self.auto_aim_on = True     # Default ON; press 'F' to toggle Auto-Aim ON/OFF!
        self.require_space_fire = True   # Default: bullets ONLY fire while SPACE or Left-Mouse is held!
        self.space_force_fire = False    # False = Space arms RL fire-window; True = Space forces fire immediately
        self.space_trigger_timer = 0.0   # Latch timer for smooth Space/Mouse hold
        self.enemy_ai_mode = 2      # Default 2=Strafe (press 7=Static, 8=Spin, 9=Strafe, 0=SinSpin+Strafe)
        self.enemy_ai_v_cmd = np.zeros(2, dtype=np.float32)
        self.enemy_ai_next_t = 0.0
        self.terrain_idx = 0        # 0=Flat, 1=High->Low, 2=Low->High, 3=High-High
        self.is_rect_enemy = True
        self.enemy_cls = 0          # 0=Infantry, 1=Sentry, 2=Hero
        self.ego_auto_spin = False
        self.ego_auto_move = False
        self.sin_spin_enemy = False
        self.sin_spin_ego = False
        self.hit_marker_timer = 0.0
        self.miss_marker_timer = 0.0

        # Manual velocity/spin targets (ego velocity in gimbal-heading frame: [fwd, left])
        self.man_tgt_v = np.zeros(2, dtype=np.float32)
        self.man_tgt_w0 = 7.0
        self.man_ego_v_body = np.zeros(2, dtype=np.float32)
        self.man_ego_w0 = 0.0

        # Bullet pool & hit flashes
        self.bullets: list[FlyingBullet] = []
        self.impact_flashes: list[tuple[np.ndarray, bool, float]] = []  # (xy, is_hit, ttl)
        self.reset_scene()

    def reset_scene(self) -> None:
        init_d = min(3.2, 0.5 * (self.min_dist + self.max_dist))
        self.arena.reset(
            torch.tensor([0]),
            ego_modes=torch.tensor([0]),
            tgt_modes=torch.tensor([0]),
            dist_range=(init_d, init_d + 0.1),
        )
        # Clean initial placement: ego at (0,0), target at (+init_d, 0)
        self.arena.ego_pos[0] = torch.tensor([0.0, 0.0, 0.0])
        self.arena.ego_vel[0] = 0.0
        self.arena.ego_acc[0] = 0.0
        self.arena.ego_yaw[0] = 0.0
        self.arena.ego_yaw_vel[0] = 0.0

        self.arena.tgt_pos[0] = torch.tensor([init_d, 0.0, 0.0])
        self.arena.tgt_vel[0] = 0.0
        self.arena.tgt_yaw[0] = 0.0
        self.arena.tgt_yaw_vel[0] = 0.0
        self.apply_geometry_and_terrain()

        self.gimbal.reset(torch.tensor([0]), torch.tensor([0.0]), torch.tensor([0.0]), dr_scale=self.dr_scale)
        self.vision.reset(torch.tensor([0]), dr_scale=self.dr_scale)
        self.runner.reset()

        self.prev_act = np.zeros(3, dtype=np.float32)
        self.cooldown = 0
        self.space_trigger_timer = 0.0
        self.v_prev = float(0.5 * (self.ballistics.v_min + self.ballistics.v_max))
        dr = self.train_cfg.get("domain_randomization", {})
        if "fire_delay_cold_ms" in dr or "fire_delay_burst_ms" in dr:
            self._dual_fire_delay = True
            c_rng = dr.get("fire_delay_cold_ms", [70.0, 70.0])
            b_rng = dr.get("fire_delay_burst_ms", [32.0, 32.0])
            w_rng = dr.get("fire_warm_window_ms", [120.0, 120.0])
            self.fire_delay_cold = 0.5 * (float(c_rng[0]) + float(c_rng[1])) * 1e-3
            self.fire_delay_burst = 0.5 * (float(b_rng[0]) + float(b_rng[1])) * 1e-3
            self.fire_warm_window = 0.5 * (float(w_rng[0]) + float(w_rng[1])) * 1e-3
            self.fire_delay = self.fire_delay_burst
        else:
            self._dual_fire_delay = False
            fd_rng = dr.get("fire_delay_ms", [35.0, 35.0])
            self.fire_delay = 0.5 * (float(fd_rng[0]) + float(fd_rng[1])) * 1e-3
            self.fire_delay_cold = self.fire_delay
            self.fire_delay_burst = self.fire_delay
            self.fire_warm_window = 0.12
        self.time_since_last_fire_s = 10.0

        # Real2Sim split-axis 1 ms action delay ring buffer (matches auto_aim_env.py)
        self.act_buf_sub_len = 96
        self.act_delay_sub_buf = np.zeros((self.act_buf_sub_len, 2), dtype=np.float32)
        self.act_sub_ptr = 0
        if "action_delay_yaw_ms" in dr or "action_delay_pitch_ms" in dr:
            y_rng = dr.get("action_delay_yaw_ms", [0.0, 0.0])
            p_rng = dr.get("action_delay_pitch_ms", [0.0, 0.0])
            self.act_delay_yaw_sub = int(round(0.5 * (float(y_rng[0]) + float(y_rng[1]))))
            self.act_delay_pitch_sub = int(round(0.5 * (float(p_rng[0]) + float(p_rng[1]))))
        elif "action_delay_ms" in dr:
            a_rng = dr.get("action_delay_ms", [0.0, 0.0])
            d_sub = int(round(0.5 * (float(a_rng[0]) + float(a_rng[1]))))
            self.act_delay_yaw_sub = d_sub
            self.act_delay_pitch_sub = d_sub
        else:
            self.act_delay_yaw_sub = 0
            self.act_delay_pitch_sub = 0
        self.act_delay_yaw_sub = max(0, min(self.act_delay_yaw_sub, 80))
        self.act_delay_pitch_sub = max(0, min(self.act_delay_pitch_sub, 80))

        self.k_drag = torch.tensor([self.ballistics.k_drag_nom])
        self.fire_flash_timer = 0.0
        self.hit_marker_timer = 0.0
        self.miss_marker_timer = 0.0
        self.last_est = np.zeros(15, dtype=np.float32)
        self.last_vis = None
        self.last_lead = None
        self.last_ang_err_deg = 0.0

        # Pending mechanical fire queue: list of (remaining_delay_s, v_shot)
        self.pending_shots: list[list[float]] = []
        self.bullets.clear()
        self.impact_flashes.clear()
        self.sim_t = 0.0
        self.total_shots = 0
        self.total_hits = 0
        self.hit_events_t: list[float] = []
        self.shot_events_t: list[float] = []

    def apply_geometry_and_terrain(self) -> None:
        # Terrain
        terr = [(0.0, 0.0), (0.35, 0.0), (0.0, 0.35), (0.35, 0.25)][self.terrain_idx]
        self.arena.ego_ground_z[0] = terr[0]
        self.arena.tgt_ground_z[0] = terr[1]
        self.arena.ego_pos[0, 2] = terr[0]
        self.arena.tgt_pos[0, 2] = terr[1]

        # Enemy class & square/rectangular (r1, r2)
        self.arena.tgt_class[0] = self.enemy_cls
        is_hero = (self.enemy_cls == 2)
        self.arena.tgt_armor_size[0] = 1.0 if is_hero else 0.0
        self.arena.tgt_armor_w[0] = 0.230 if is_hero else 0.135
        self.arena.tgt_armor_h[0] = 0.127 if is_hero else 0.125
        if is_hero:
            r1, r2 = (0.36, 0.26) if self.is_rect_enemy else (0.31, 0.31)
            z1, z2 = (0.21, 0.17) if self.is_rect_enemy else (0.19, 0.19)
        else:
            r1, r2 = (0.29, 0.20) if self.is_rect_enemy else (0.24, 0.24)
            z1, z2 = (0.16, 0.12) if self.is_rect_enemy else (0.14, 0.14)
        self.arena.tgt_r1[0] = r1
        self.arena.tgt_r2[0] = r2
        self.arena.tgt_z1[0] = z1
        self.arena.tgt_z2[0] = z2

    def step_100hz(self) -> None:
        dt = self.dt
        self.sim_t += dt
        self.arena.sim_time[0] = self.sim_t

        # 1. Apply manual / auto motion to Ego & Enemy
        if self.ego_auto_spin:
            ego_w = 8.0 + 3.5 * math.sin(2.0 * math.pi * 0.6 * self.sim_t)
        elif self.sin_spin_ego and abs(self.man_ego_w0) > 0.1:
            ego_w = float(np.clip(self.man_ego_w0 + 3.5 * math.sin(2.0 * math.pi * 0.7 * self.sim_t), -12.0, 12.0))
        else:
            ego_w = self.man_ego_w0

        if self.ego_auto_move:
            ego_v_cmd = np.array([1.2 * math.sin(0.9 * self.sim_t), 2.0 * math.cos(0.7 * self.sim_t)], dtype=np.float32)
        else:
            # Convert gimbal-relative [fwd, left] driving command to world XY (real RM driver feel!)
            gy = float(self.gimbal.yaw[0])
            cg, sg = math.cos(gy), math.sin(gy)
            vf, vl = float(self.man_ego_v_body[0]), float(self.man_ego_v_body[1])
            ego_v_cmd = np.array([vf * cg - vl * sg, vf * sg + vl * cg], dtype=np.float32)

        # Ramp ego spin with alpha_max = 24 rad/s^2 and accel a_max = 2.0 m/s^2
        cur_ew = float(self.arena.ego_yaw_vel[0])
        self.arena.ego_yaw_vel[0] = cur_ew + float(np.clip(ego_w - cur_ew, -24.0 * dt, 24.0 * dt))
        self.arena.ego_yaw[0] = float(wrap_angle(self.arena.ego_yaw[0] + self.arena.ego_yaw_vel[0] * dt))

        cur_ev = self.arena.ego_vel[0, :2].numpy()
        dv_e = ego_v_cmd - cur_ev
        n_dve = float(np.linalg.norm(dv_e))
        if n_dve > 1e-6:
            dv_e = dv_e * min(1.0, (2.0 * dt) / n_dve)
        self.arena.ego_acc[0, :2] = torch.from_numpy(dv_e / dt)
        self.arena.ego_vel[0, :2] = torch.from_numpy(cur_ev + dv_e)
        self.arena.ego_pos[0, :2] += self.arena.ego_vel[0, :2] * dt

        # Enemy motion: Automatic RM AI when driving EGO, or manual when control_who == "ENEMY"
        if self.control_who == "EGO":
            # AI Spin
            if self.enemy_ai_mode in (1, 3):
                w0 = 7.5
                amp = 4.0 if self.enemy_ai_mode == 3 else 0.0
                tgt_w = float(np.clip(w0 + amp * math.sin(2.0 * math.pi * 0.65 * self.sim_t), -12.0, 12.0))
                self.arena.tgt_spin_w0[0] = w0
                self.arena.tgt_spin_amp[0] = amp
                self.sin_spin_enemy = (self.enemy_ai_mode == 3)
            else:
                tgt_w = 0.0
                self.arena.tgt_spin_w0[0] = 0.0
                self.arena.tgt_spin_amp[0] = 0.0
                self.sin_spin_enemy = False
            # AI Strafe / Dodge (strictly stays inside [min_dist, max_dist], default 0.8~5.0m)
            if self.enemy_ai_mode in (2, 3):
                rel_xy = (self.arena.tgt_pos[0, :2] - self.arena.ego_pos[0, :2]).numpy()
                d_now = max(float(np.linalg.norm(rel_xy)), 0.1)
                rad_u = rel_xy / d_now
                v_rad_cur = float(np.dot(self.arena.tgt_vel[0, :2].numpy(), rad_u))
                hit_outer = (d_now > self.max_dist - 0.35) and (v_rad_cur > -0.2)
                hit_inner = (d_now < self.min_dist + 0.35) and (v_rad_cur < 0.2)
                if self.sim_t >= self.enemy_ai_next_t or hit_outer or hit_inner:
                    tan_u = np.array([-rad_u[1], rad_u[0]], dtype=np.float32)
                    side_sign = 1.0 if np.random.rand() < 0.5 else -1.0
                    tan_v = side_sign * np.random.uniform(1.2, 2.7)
                    if d_now < self.min_dist + 0.7:
                        rad_v = np.random.uniform(1.0, 1.8)
                    elif d_now > self.max_dist - 0.8:
                        rad_v = -np.random.uniform(1.2, 2.0)
                    else:
                        # Compensate chord drift during tangential strafe so enemy stays centered in band
                        drift_comp = -0.35 if d_now > 0.65 * self.max_dist else 0.0
                        rad_v = np.random.uniform(-0.9, 0.9) + drift_comp
                    v_cmd = rad_v * rad_u + tan_v * tan_u
                    vm = float(np.linalg.norm(v_cmd))
                    if vm > 3.0:
                        v_cmd = v_cmd * (3.0 / vm)
                    self.enemy_ai_v_cmd = v_cmd.astype(np.float32)
                    self.enemy_ai_next_t = self.sim_t + float(np.random.uniform(0.9, 1.9))
                tgt_v_cmd = self.enemy_ai_v_cmd
            else:
                tgt_v_cmd = np.zeros(2, dtype=np.float32)
        else:
            if self.sin_spin_enemy and abs(self.man_tgt_w0) > 0.1:
                tgt_w = float(np.clip(self.man_tgt_w0 + 4.0 * math.sin(2.0 * math.pi * 0.65 * self.sim_t), -12.0, 12.0))
            else:
                tgt_w = self.man_tgt_w0
            self.arena.tgt_spin_w0[0] = self.man_tgt_w0
            self.arena.tgt_spin_amp[0] = 4.0 if (self.sin_spin_enemy and abs(self.man_tgt_w0) > 0.1) else 0.0
            tgt_v_cmd = self.man_tgt_v

        self.arena.tgt_mode[0] = 1 if abs(tgt_w) > 0.05 else 0
        self.arena.tgt_spin_freq[0] = 0.65
        self.arena.tgt_spin_phase[0] = 0.0
        self.arena.tgt_yaw_vel[0] = tgt_w
        self.arena.tgt_yaw[0] = float(wrap_angle(self.arena.tgt_yaw[0] + tgt_w * dt))

        cur_tv = self.arena.tgt_vel[0, :2].numpy()
        dv_t = tgt_v_cmd - cur_tv
        n_dvt = float(np.linalg.norm(dv_t))
        if n_dvt > 1e-6:
            dv_t = dv_t * min(1.0, (3.5 * dt) / n_dvt)
        self.arena.tgt_vel[0, :2] = torch.from_numpy(cur_tv + dv_t)
        self.arena.tgt_pos[0, :2] += self.arena.tgt_vel[0, :2] * dt

        # Keep relative distance within [min_dist, max_dist] (default [0.8, 5.0] m)
        rel = self.arena.tgt_pos[0, :2] - self.arena.ego_pos[0, :2]
        d = float(torch.linalg.norm(rel))
        if d < self.min_dist or d > self.max_dist:
            dc = max(self.min_dist, min(self.max_dist, d))
            self.arena.tgt_pos[0, :2] = self.arena.ego_pos[0, :2] + rel * (dc / max(d, 1e-4))

        # 2. Build exact 78-dim Tri-Plate observation (legacy 60/42 supported if loading older ONNX)
        imu = self.gimbal.get_imu_and_encoders(
            self.arena.ego_yaw, self.arena.ego_pitch_tilt, self.arena.ego_roll_tilt, self.arena.ego_acc
        )
        vis = self.vision.observe(self.arena, imu["R_wb"], imu["omega_body_true"])
        self.last_vis = vis

        cls_oh = np.zeros(3, dtype=np.float32)
        cls_oh[int(self.arena.tgt_class[0])] = 1.0
        obs_parts = [
            vis["corners_norm"][0].numpy(),
            vis["pnp_pos_norm"][0].numpy(),
            vis["pnp_rot6d"][0].numpy(),
            vis["valid"][0].numpy(),
        ]
        od = getattr(self.runner, "obs_dim", 78)
        if od >= 60:
            obs_parts.extend([
                vis["corners2_norm"][0].numpy(),
                vis["pnp2_pos_norm"][0].numpy(),
                vis["pnp2_rot6d"][0].numpy(),
                vis["valid2"][0].numpy(),
            ])
        if od >= 78:
            obs_parts.extend([
                vis["corners3_norm"][0].numpy(),
                vis["pnp3_pos_norm"][0].numpy(),
                vis["pnp3_rot6d"][0].numpy(),
                vis["valid3"][0].numpy(),
            ])
        obs_parts.extend([
            vis["is_new_frame"][0].numpy(),
            vis["vision_age_norm"][0].numpy(),
            np.array([float(self.arena.tgt_armor_size[0])], dtype=np.float32),
            cls_oh,
            imu["g_body"][0].numpy(),
            (imu["gyro"][0] * 0.2).numpy(),
            (imu["accel"][0] * 0.1).numpy(),
            np.array([float(imu["pitch_enc"][0]), math.sin(float(imu["yaw_enc"][0])), math.cos(float(imu["yaw_enc"][0]))], dtype=np.float32),
            np.array([(self.v_prev - 24.5), float(self.cooldown == 0), self.cooldown / 5.0], dtype=np.float32),
            self.prev_act,
        ])
        obs = np.concatenate(obs_parts)

        act, est = self.runner.step(obs)
        act = np.clip(act, -1.0, 1.0)
        if not self.auto_aim_on:
            act = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.prev_act = act.astype(np.float32)
        self.last_est = est

        # 3. Apply Gimbal Control (Option A soft limits) + <= 20 Hz Fire Trigger
        yaw_des = wrap_angle(self.gimbal.yaw + 0.20 * act[0])
        pitch_des = torch.clamp(self.gimbal.pitch + 0.15 * act[1], self.gimbal.pitch_soft_min, self.gimbal.pitch_soft_max)

        self.space_trigger_timer = max(0.0, self.space_trigger_timer - dt)
        trigger_armed = (not self.require_space_fire) or (self.space_trigger_timer > 0.0)
        if self.require_space_fire:
            wants_fire = trigger_armed and (True if self.space_force_fire else (act[2] > 0.0))
        else:
            wants_fire = (act[2] > 0.0)

        shot_queued = False
        self.time_since_last_fire_s = min(self.time_since_last_fire_s + dt, 10.0)
        if self.cooldown == 0 and wants_fire:
            v_shot = float(np.random.uniform(self.ballistics.v_min, self.ballistics.v_max))
            if self._dual_fire_delay:
                fd_eff = (
                    self.fire_delay_burst
                    if self.time_since_last_fire_s <= self.fire_warm_window
                    else self.fire_delay_cold
                )
            else:
                fd_eff = self.fire_delay
            self.pending_shots.append([fd_eff, v_shot])
            self.time_since_last_fire_s = 0.0
            self.cooldown = 5  # 50ms -> hard <= 20 Hz!
            self.fire_flash_timer = 0.04
            shot_queued = True
        self.cooldown = max(0, self.cooldown - 1)
        self.fire_flash_timer = max(0.0, self.fire_flash_timer - dt)
        self.hit_marker_timer = max(0.0, self.hit_marker_timer - dt)
        self.miss_marker_timer = max(0.0, self.miss_marker_timer - dt)

        # Spawn bullets after mechanical fire delay
        still_pending = []
        for item in self.pending_shots:
            item[0] -= dt
            if item[0] <= 0.0:
                v_shot = item[1]
                self.v_prev = v_shot
                R_wb = self.gimbal.get_rotmat_world(self.arena.ego_roll_tilt)[0].numpy()
                d_muz = R_wb[:, 0].copy()
                # Match calibrated three-friction-wheel spread (0.14 deg)
                spread = math.radians(0.14)
                d_muz += np.random.normal(0, spread, 3)
                d_muz /= np.linalg.norm(d_muz)
                p0 = self.arena.get_ego_pitch_pivot_world()[0].numpy() + d_muz * self.ballistics.muzzle_fwd_m
                v0 = d_muz * v_shot + self.arena.ego_vel[0].numpy()
                self.bullets.append(FlyingBullet(pos=p0, vel=v0, trail=[p0.copy()]))
                self.total_shots += 1
                self.shot_events_t.append(self.sim_t)
                self.fire_flash_timer = 0.06
            else:
                still_pending.append(item)
        self.pending_shots = still_pending

        # 4. Step 1000 Hz DM4310 gimbal dynamics with split-axis 1 ms action delay buffer
        cur_y_cmd = float(yaw_des[0])
        cur_p_cmd = float(pitch_des[0])
        for _ in range(10):
            self.act_delay_sub_buf[self.act_sub_ptr, 0] = cur_y_cmd
            self.act_delay_sub_buf[self.act_sub_ptr, 1] = cur_p_cmd
            idx_y = (self.act_sub_ptr - self.act_delay_yaw_sub) % self.act_buf_sub_len
            idx_p = (self.act_sub_ptr - self.act_delay_pitch_sub) % self.act_buf_sub_len
            y_delayed = torch.tensor([self.act_delay_sub_buf[idx_y, 0]], dtype=torch.float32, device=self.dev)
            p_delayed = torch.tensor([self.act_delay_sub_buf[idx_p, 1]], dtype=torch.float32, device=self.dev)
            self.act_sub_ptr = (self.act_sub_ptr + 1) % self.act_buf_sub_len
            self.gimbal.step_substeps(
                y_delayed, p_delayed,
                self.arena.ego_yaw, self.arena.ego_yaw_vel,
                self.arena.ego_pitch_tilt, self.arena.ego_pitch_tilt_vel,
                dt_sub=0.001, num_substeps=1,
            )

        # 5. Advance real 3D flying bullets (4 substeps per 10ms) and check collisions with 4 enemy armor plates!
        ap_w, an_w, _ = self.arena.predict_armors_at(torch.tensor([0.0]))
        ap = ap_w[0].numpy()  # [4, 3]
        an = an_w[0].numpy()  # [4, 3]
        hw = 0.5 * float(self.arena.tgt_armor_w[0]) + 0.0085
        hh = 0.5 * float(self.arena.tgt_armor_h[0]) + 0.0085
        kd = float(self.k_drag[0])

        dt_b = dt / 4.0
        step_impacts: list[dict] = []
        for b in self.bullets:
            if not b.alive:
                continue
            for _ in range(4):
                p_prev = b.pos.copy()
                sp = float(np.linalg.norm(b.vel))
                acc = np.array([0.0, 0.0, -9.81]) - kd * sp * b.vel
                b.vel = b.vel + acc * dt_b
                b.pos = b.pos + b.vel * dt_b
                b.age += dt_b

                # Check intersection with all 4 enemy armor plates
                best_plane_miss = None
                for k in range(4):
                    s0 = float(np.dot(p_prev - ap[k], an[k]))
                    s1 = float(np.dot(b.pos - ap[k], an[k]))
                    if s0 >= -0.005 and s1 <= 0.005 and (s0 - s1) > 1e-5:
                        alpha = max(0.0, min(1.0, s0 / (s0 - s1)))
                        pint = p_prev + alpha * (b.pos - p_prev)
                        rel_i = pint - ap[k]
                        tx, ty = -an[k, 1], an[k, 0]
                        lu = rel_i[0] * tx + rel_i[1] * ty
                        lv = rel_i[2]
                        seg = b.pos - p_prev
                        seg_n = seg / max(np.linalg.norm(seg), 1e-6)
                        cos_i = float(np.dot(-seg_n, an[k]))
                        if abs(lu) <= hw and abs(lv) <= hh and cos_i > math.cos(math.radians(65.0)):
                            b.alive = False
                            b.hit = True
                            self.total_hits += 1
                            self.hit_events_t.append(self.sim_t)
                            self.hit_marker_timer = 0.16
                            self.impact_flashes.append((pint.copy(), True, 0.30))
                            step_impacts.append({
                                "res": "HIT", "plate": k, "u_cm": round(lu * 100.0, 1),
                                "v_cm": round(lv * 100.0, 1), "tof_ms": round(b.age * 1000.0, 1),
                            })
                            break
                        elif cos_i > 0.2:
                            err_d = math.hypot(lu, lv)
                            if best_plane_miss is None or err_d < best_plane_miss[0]:
                                best_plane_miss = (err_d, k, lu, lv)
                if not b.alive:
                    break
                if best_plane_miss is not None and best_plane_miss[0] < 1.2:
                    _, mk, mlu, mlv = best_plane_miss
                    step_impacts.append({
                        "res": "PLANE_PASS", "plate": mk, "u_cm": round(mlu * 100.0, 1),
                        "v_cm": round(mlv * 100.0, 1), "tof_ms": round(b.age * 1000.0, 1),
                    })
                # Expire bullet if it hits ground or passes well past enemy
                if b.pos[2] < -0.1 or b.age > 0.55:
                    b.alive = False
                    self.miss_marker_timer = 0.12
                    self.impact_flashes.append((b.pos.copy(), False, 0.22))
                    step_impacts.append({"res": "MISS_EXPIRE", "tof_ms": round(b.age * 1000.0, 1)})
                    break
            b.trail.append(b.pos.copy())
            if len(b.trail) > 14:
                b.trail.pop(0)

        self.bullets = [b for b in self.bullets if b.alive]
        self.impact_flashes = [(xy, h, ttl - dt) for xy, h, ttl in self.impact_flashes if ttl - dt > 0]

        # Privileged instantaneous lead info for continuously tracking gimbal (matches auto_aim_env.py)
        self.last_lead = self.ballistics.compute_optimal_lead_target(
            self.arena, self.gimbal.yaw, self.gimbal.pitch, torch.tensor([0.0]), self.k_drag
        )
        self.last_ang_err_deg = math.degrees(float(self.last_lead["ang_err"][0]))

        # Write 100 Hz diagnostic session log (for frame-by-frame post-mortem!)
        if self._log_fp is not None:
            pivot = self.arena.get_ego_pitch_pivot_world()[0].numpy()
            sel_k = int(self.vision.selected_plate_idx[0])
            rel_cur = ap[sel_k] - pivot
            cur_yaw = math.atan2(float(rel_cur[1]), float(rel_cur[0]))
            cur_pitch = math.atan2(float(rel_cur[2]), max(math.hypot(float(rel_cur[0]), float(rel_cur[1])), 1e-4))
            g_yaw = float(self.gimbal.yaw[0])
            g_pitch = float(self.gimbal.pitch[0])
            cur_dyaw = math.degrees(float(wrap_angle(torch.tensor(cur_yaw - g_yaw))))
            cur_dpitch = math.degrees(cur_pitch - g_pitch)
            est_lead_dyaw = math.degrees(float(self.last_est[13]) * 0.20) if len(self.last_est) >= 15 else None
            est_lead_dpitch = math.degrees(float(self.last_est[14]) * 0.15) if len(self.last_est) >= 15 else None
            rec = {
                "t": round(self.sim_t, 3),
                "aim_on": bool(self.auto_aim_on),
                "ctrl": self.control_who,
                "ai": int(self.enemy_ai_mode),
                "cls": int(self.enemy_cls),
                "dist": round(float(torch.linalg.norm(self.arena.tgt_pos[0, :2] - self.arena.ego_pos[0, :2])), 3),
                "ego_v": [round(float(self.arena.ego_vel[0, 0]), 2), round(float(self.arena.ego_vel[0, 1]), 2)],
                "ego_w": round(float(self.arena.ego_yaw_vel[0]), 2),
                "tgt_v": [round(float(self.arena.tgt_vel[0, 0]), 2), round(float(self.arena.tgt_vel[0, 1]), 2)],
                "tgt_w": round(float(self.arena.tgt_yaw_vel[0]), 2),
                "g_yp": [round(math.degrees(g_yaw), 2), round(math.degrees(g_pitch), 2)],
                "g_vel": [round(float(self.gimbal.yaw_vel[0]), 2), round(float(self.gimbal.pitch_vel[0]), 2)],
                "vis_ok": int(float(vis["valid"][0, 0]) > 0.5),
                "vis_new": int(float(vis["is_new_frame"][0, 0]) > 0.5),
                "vis_age_ms": round(float(vis["vision_age_norm"][0, 0]) * 100.0, 1),
                "vis_plate": sel_k,
                "ideal_plate": int(self.last_lead["best_plate_idx"][0]),
                "ideal_dyaw": round(math.degrees(float(self.last_lead["dyaw"][0])), 2),
                "ideal_dpitch": round(math.degrees(float(self.last_lead["dpitch"][0])), 2),
                "ideal_err": round(self.last_ang_err_deg, 2),
                "cur_plate_dyaw": round(cur_dyaw, 2),
                "cur_plate_dpitch": round(cur_dpitch, 2),
                "est_w": round(float(self.last_est[6]) * 12.0, 2),
                "est_lead_dyaw": round(est_lead_dyaw, 2) if est_lead_dyaw is not None else None,
                "est_lead_dpitch": round(est_lead_dpitch, 2) if est_lead_dpitch is not None else None,
                "act": [round(float(act[0]), 3), round(float(act[1]), 3), round(float(act[2]), 3)],
                "trig": int(trigger_armed),
                "fire_q": int(shot_queued),
                "hits": int(self.total_hits),
                "shots": int(self.total_shots),
            }
            if step_impacts:
                rec["impacts"] = step_impacts
            self._log_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._log_frames += 1
            if self._log_frames % 50 == 0:
                self._log_fp.flush()

    def close_log(self) -> None:
        if self._log_fp is not None:
            hr = self.total_hits / max(self.total_shots, 1) * 100.0
            self._log_fp.write(json.dumps({
                "type": "summary",
                "sim_t": round(self.sim_t, 2),
                "frames": self._log_frames,
                "hits": int(self.total_hits),
                "shots": int(self.total_shots),
                "hit_rate_pct": round(hr, 2),
            }, ensure_ascii=False) + "\n")
            self._log_fp.flush()
            self._log_fp.close()
            self._log_fp = None
            print(f"[Demo Log] Saved {self._log_frames} frames ({self.sim_t:.1f}s | Hits={self.total_hits}/{self.total_shots} = {hr:.1f}%) -> {self.log_path}")

    def render_frame(self) -> np.ndarray:
        canvas = np.full((720, 1440, 3), 24, dtype=np.uint8)

        # ===================== LEFT PANEL: TOP-DOWN ARENA (720x720) =====================
        left = canvas[:, :720]
        # Center view on midpoint between Ego and Target so both stay crisp
        ego_xy = self.arena.ego_pos[0, :2].numpy()
        tgt_xy = self.arena.tgt_pos[0, :2].numpy()
        mid_xy = 0.5 * (ego_xy + tgt_xy)
        dist = float(np.linalg.norm(tgt_xy - ego_xy))
        scale = min(130.0, 560.0 / max(dist + 2.0, 3.0))  # px per meter

        def w2p(xy):
            u = int(360 + (xy[0] - mid_xy[0]) * scale)
            v = int(360 - (xy[1] - mid_xy[1]) * scale)
            return (u, v)

        # Draw 1m grid
        gx0 = math.floor(mid_xy[0] - 360 / scale)
        gx1 = math.ceil(mid_xy[0] + 360 / scale)
        gy0 = math.floor(mid_xy[1] - 360 / scale)
        gy1 = math.ceil(mid_xy[1] + 360 / scale)
        for gx in range(gx0, gx1 + 1):
            p1, p2 = w2p([gx, gy0]), w2p([gx, gy1])
            cv2.line(left, p1, p2, (40, 44, 52), 1)
        for gy in range(gy0, gy1 + 1):
            p1, p2 = w2p([gx0, gy]), w2p([gx1, gy])
            cv2.line(left, p1, p2, (40, 44, 52), 1)

        # Draw Ego FOV cone (45 deg HFOV)
        g_yaw = float(self.gimbal.yaw[0])
        fov_len = max(dist + 1.5, 4.0)
        for sign in [-1, 1]:
            ang = g_yaw + sign * math.radians(22.5)
            p_end = ego_xy + np.array([math.cos(ang), math.sin(ang)]) * fov_len
            cv2.line(left, w2p(ego_xy), w2p(p_end), (55, 75, 55), 1, cv2.LINE_AA)

        # Draw Privileged Optimal Lead Ray (cyan dashed-like) & Actual Gimbal Ray (red)
        if self.last_lead is not None:
            ly = float(self.last_lead["lead_yaw"][0])
            p_lead = ego_xy + np.array([math.cos(ly), math.sin(ly)]) * (dist + 0.6)
            cv2.line(left, w2p(ego_xy), w2p(p_lead), (200, 180, 40), 1, cv2.LINE_AA)
        p_aim = ego_xy + np.array([math.cos(g_yaw), math.sin(g_yaw)]) * (dist + 0.6)
        cv2.line(left, w2p(ego_xy), w2p(p_aim), (80, 90, 230), 2, cv2.LINE_AA)

        # Draw Ego Omni-Wheel Chassis (rotating square + barrel)
        ey = float(self.arena.ego_yaw[0])
        c_e, s_e = math.cos(ey), math.sin(ey)
        R_e = np.array([[c_e, -s_e], [s_e, c_e]])
        sq = np.array([[-0.24, -0.24], [0.24, -0.24], [0.24, 0.24], [-0.24, 0.24]])
        pts_e = np.array([w2p(ego_xy + R_e @ p) for p in sq], dtype=np.int32)
        ego_col = (255, 200, 80) if self.control_who == "EGO" else (180, 140, 60)
        cv2.polylines(left, [pts_e], True, ego_col, 2, cv2.LINE_AA)
        # Orange main controller dome corner
        dome_xy = ego_xy + R_e @ np.array([0.187, 0.188])
        cv2.circle(left, w2p(dome_xy), max(3, int(0.045 * scale)), (0, 140, 255), -1)
        # Turret & barrel
        cv2.circle(left, w2p(ego_xy), max(5, int(0.10 * scale)), (220, 130, 50), -1)
        p_muz = ego_xy + np.array([math.cos(g_yaw), math.sin(g_yaw)]) * 0.32
        cv2.line(left, w2p(ego_xy), w2p(p_muz), (60, 80, 255), 4, cv2.LINE_AA)

        # Draw Enemy Robot (Square or Rectangular r1/r2 + 4 armor plates)
        ty = float(self.arena.tgt_yaw[0])
        r1, r2 = float(self.arena.tgt_r1[0]), float(self.arena.tgt_r2[0])
        c_t, s_t = math.cos(ty), math.sin(ty)
        R_t = np.array([[c_t, -s_t], [s_t, c_t]])
        rect = np.array([[-r1, -r2], [r1, -r2], [r1, r2], [-r1, r2]])
        pts_t = np.array([w2p(tgt_xy + R_t @ p) for p in rect], dtype=np.int32)
        tgt_col = (80, 255, 255) if self.control_who == "ENEMY" else (160, 160, 170)
        cv2.polylines(left, [pts_t], True, tgt_col, 2, cv2.LINE_AA)

        ap_w, an_w, _ = self.arena.predict_armors_at(torch.tensor([0.0]))
        ap = ap_w[0].numpy(); an = an_w[0].numpy()
        hw = 0.5 * float(self.arena.tgt_armor_w[0])
        sel_k = int(self.vision.selected_plate_idx[0])
        for k in range(4):
            tang = np.array([-an[k, 1], an[k, 0]])
            p_a = w2p(ap[k, :2] - hw * tang)
            p_b = w2p(ap[k, :2] + hw * tang)
            col = (60, 255, 80) if k == sel_k else (60, 80, 230)
            cv2.line(left, p_a, p_b, col, 4, cv2.LINE_AA)

        # Draw Flying Bullets & Impact Flashes (Left Top-Down Panel)
        for b in self.bullets:
            if len(b.trail) >= 2:
                tpts = np.array([w2p(p[:2]) for p in b.trail], dtype=np.int32)
                cv2.polylines(left, [tpts], False, (60, 220, 255), 3, cv2.LINE_AA)
            cv2.circle(left, w2p(b.pos[:2]), 5, (0, 255, 255), -1)

        for p3, is_hit, ttl in self.impact_flashes:
            col = (60, 255, 60) if is_hit else (60, 60, 255)
            rad = int(16 * (ttl / 0.30)) + 4
            cv2.circle(left, w2p(p3[:2]), rad, col, 3)

        ai_names = ["Static", "Spin", "Strafe", "SinSpin+Strafe"]
        hdr = f"DRIVE: [MY ROBOT] | Enemy AI: {ai_names[self.enemy_ai_mode]} (7/8/9/0)" if self.control_who == "EGO" else "DRIVE: [ENEMY CAR] (Tab=Switch to My Robot)"
        cv2.putText(left, hdr, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 235, 240), 2)
        cv2.putText(left, "WASD=Drive | Q/E=Spin | SPACE=Fire | F=Aim | M=AutoFire | 7/8/9/0=EnemyAI | N=Reset",
                    (14, 704), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (165, 175, 185), 1)

        # ===================== RIGHT TOP: CS016 FIRST-PERSON CAMERA HUD (720x540) =====================
        cam_hud = canvas[:540, 720:]
        cam_hud[:] = (16, 18, 22)
        cv2.rectangle(cam_hud, (0, 0), (719, 539), (70, 80, 95), 2)

        # Project all 4 armor plates into CS016 1440x1080 -> scaled 0.5x to 720x540
        R_wb = self.gimbal.get_rotmat_world(self.arena.ego_roll_tilt)[0].numpy()
        p_cam = self.arena.get_ego_pitch_pivot_world()[0].numpy() + R_wb @ self.vision.cam_offset_nom.numpy()
        fx, fy, cx, cy = self.vision.fx_nom, self.vision.fy_nom, self.vision.cx_nom, self.vision.cy_nom
        hh = 0.5 * float(self.arena.tgt_armor_h[0])
        for k in range(4):
            pc = R_wb.T @ (ap[k] - p_cam)
            nc = R_wb.T @ an[k]
            if pc[0] < 0.25:
                continue
            vdir = pc / max(np.linalg.norm(pc), 1e-6)
            if float(np.dot(-vdir, nc)) < 0.15:
                continue
            up_c = R_wb[2, :]
            tc = np.cross(up_c, nc); tc /= max(np.linalg.norm(tc), 1e-6)
            uc = np.cross(nc, tc)
            poly = []
            for sw, sh in [(-1, 1), (1, 1), (1, -1), (-1, -1)]:
                c3 = pc + sw * hw * tc + sh * hh * uc
                u = int(0.5 * (cx - fx * (c3[1] / max(c3[0], 0.1))))
                v = int(0.5 * (cy - fy * (c3[2] / max(c3[0], 0.1))))
                poly.append([u, v])
            poly_np = np.array(poly, dtype=np.int32)
            sel2_k = int(self.vision.selected_plate2_idx[0]) if bool(self.vision.has_plate2[0]) else -1
            col = (60, 255, 80) if k == sel_k else ((255, 220, 60) if k == sel2_k else (70, 90, 190))
            cv2.polylines(cam_hud, [poly_np], True, col, 2, cv2.LINE_AA)

        # Draw noisy detected 4 corners fed to RL Actor (Plate 1 = yellow dots, Plate 2 = cyan dots)
        if self.last_vis is not None and float(self.last_vis["valid"][0, 0]) > 0.5:
            cn = self.last_vis["corners_norm"][0].numpy().reshape(4, 2)
            for i in range(4):
                u = int(0.5 * (cn[i, 0] * fx + cx))
                v = int(0.5 * (cn[i, 1] * fy + cy))
                if 0 <= u < 720 and 0 <= v < 540:
                    cv2.circle(cam_hud, (u, v), 4, (0, 255, 255), -1)
        if self.last_vis is not None and float(self.last_vis["valid2"][0, 0]) > 0.5:
            cn2 = self.last_vis["corners2_norm"][0].numpy().reshape(4, 2)
            for i in range(4):
                u = int(0.5 * (cn2[i, 0] * fx + cx))
                v = int(0.5 * (cn2[i, 1] * fy + cy))
                if 0 <= u < 720 and 0 <= v < 540:
                    cv2.circle(cam_hud, (u, v), 4, (255, 220, 60), -1)

        # Draw EstimatorNet predicted enemy center (magenta diamond)
        est_c = self.last_est[0:3] * 8.0
        if est_c[0] > 0.25:
            eu = int(0.5 * (cx - fx * (est_c[1] / est_c[0])))
            ev = int(0.5 * (cy - fy * (est_c[2] / est_c[0])))
            if 0 <= eu < 720 and 0 <= ev < 540:
                cv2.drawMarker(cam_hud, (eu, ev), (255, 80, 255), cv2.MARKER_DIAMOND, 14, 2)

        # Project REAL 3D Flying Bullet Tracers & Hit/Miss Explosions onto CS016 First-Person Sight!
        def proj_fpv(p_world):
            pc = R_wb.T @ (p_world - p_cam)
            if pc[0] < 0.08:
                return None, 0.0
            u = int(0.5 * (cx - fx * (pc[1] / pc[0])))
            v = int(0.5 * (cy - fy * (pc[2] / pc[0])))
            return (u, v), float(pc[0])

        for b in self.bullets:
            pts_2d = []
            for p3 in b.trail:
                uv, _ = proj_fpv(p3)
                if uv is not None and -100 <= uv[0] <= 820 and -100 <= uv[1] <= 640:
                    pts_2d.append(uv)
            if len(pts_2d) >= 2:
                cv2.polylines(cam_hud, [np.array(pts_2d, dtype=np.int32)], False, (0, 200, 255), 3, cv2.LINE_AA)
            uv_b, d_b = proj_fpv(b.pos)
            if uv_b is not None and 0 <= uv_b[0] < 720 and 0 <= uv_b[1] < 540:
                rad = max(3, min(14, int(18.0 / max(d_b, 0.5))))
                cv2.circle(cam_hud, uv_b, rad, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(cam_hud, uv_b, rad + 2, (255, 255, 255), 1, cv2.LINE_AA)

        for p3, is_hit, ttl in self.impact_flashes:
            uv_i, _ = proj_fpv(p3)
            if uv_i is not None and 0 <= uv_i[0] < 720 and 0 <= uv_i[1] < 540:
                col = (50, 255, 80) if is_hit else (60, 60, 255)
                rad = int(22 * (1.0 - ttl / 0.32)) + 6
                cv2.circle(cam_hud, uv_i, rad, col, 2, cv2.LINE_AA)
                cv2.putText(cam_hud, "HIT!" if is_hit else "MISS", (uv_i[0] + 10, uv_i[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

        # Muzzle flash glow at bottom-center of FPV sight when firing!
        if self.fire_flash_timer > 0:
            cv2.circle(cam_hud, (360, 520), 46, (0, 140, 255), -1)
            cv2.circle(cam_hud, (360, 520), 26, (100, 240, 255), -1)
            cv2.rectangle(cam_hud, (2, 2), (717, 537), (0, 220, 255), 3)

        # Draw Center Optical Reticle + FPS-style Green Hit-Marker X
        ret_col = (0, 255, 255) if self.fire_flash_timer > 0 else (190, 210, 230)
        cv2.line(cam_hud, (342, 270), (354, 270), ret_col, 2)
        cv2.line(cam_hud, (366, 270), (378, 270), ret_col, 2)
        cv2.line(cam_hud, (360, 252), (360, 264), ret_col, 2)
        cv2.line(cam_hud, (360, 276), (360, 288), ret_col, 2)
        if self.hit_marker_timer > 0:
            cv2.line(cam_hud, (346, 256), (355, 265), (50, 255, 80), 3, cv2.LINE_AA)
            cv2.line(cam_hud, (374, 256), (365, 265), (50, 255, 80), 3, cv2.LINE_AA)
            cv2.line(cam_hud, (346, 284), (355, 275), (50, 255, 80), 3, cv2.LINE_AA)
            cv2.line(cam_hud, (374, 284), (365, 275), (50, 255, 80), 3, cv2.LINE_AA)
            cv2.putText(cam_hud, "HIT!", (335, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (50, 255, 80), 2, cv2.LINE_AA)
        elif self.fire_flash_timer > 0:
            cv2.putText(cam_hud, "FIRING", (322, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2, cv2.LINE_AA)

        # Live Trigger + RL Fire Logit Status Bar at bottom of FPV HUD (crystal clear feedback!)
        rl_logit = float(self.prev_act[2])
        trig_on = (not self.require_space_fire) or (self.space_trigger_timer > 0.0)
        trig_txt = "TRIGGER: AUTO(M)" if not self.require_space_fire else ("TRIGGER: SPACE/LMB HELD" if trig_on else "TRIGGER: SAFE (Hold SPACE / Left-Click)")
        rl_txt = f"RL FIRE: {'SHOOT' if rl_logit > 0 else 'WAIT '} ({rl_logit:+.2f}) | Mode(G): {'FORCE' if self.space_force_fire else 'RL-GATE'}"
        cv2.rectangle(cam_hud, (8, 492), (712, 534), (24, 28, 36), -1)
        cv2.putText(cam_hud, trig_txt, (16, 510), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255) if trig_on else (160, 170, 180), 1, cv2.LINE_AA)
        cv2.putText(cam_hud, rl_txt, (16, 529), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 255, 100) if rl_logit > 0 else (80, 180, 255), 1, cv2.LINE_AA)

        # Option A Pitch Gauge Bar on right edge
        p_deg = math.degrees(float(self.gimbal.pitch[0]))
        bar_y = int(460 - ((p_deg + 10.0) / 55.0) * 380)
        cv2.rectangle(cam_hud, (685, 80), (702, 460), (60, 65, 75), 1)
        cv2.circle(cam_hud, (693, max(80, min(460, bar_y))), 6, (80, 220, 255), -1)
        cv2.putText(cam_hud, f"{p_deg:+.1f}d", (630, max(95, min(465, bar_y))), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1)
        cv2.putText(cam_hud, "+40", (680, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 140, 150), 1)
        cv2.putText(cam_hud, "-10", (680, 478), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (130, 140, 150), 1)

        aim_tag = "AIM:ON(F)" if self.auto_aim_on else "AIM:OFF(F)"
        if not self.require_space_fire:
            fire_tag = "FIRE:AUTO(M)"
            fire_col = (80, 255, 120)
        elif self.space_trigger_timer > 0.0:
            fire_tag = "FIRE:FORCE-ON" if self.space_force_fire else "FIRE:ARMED(RL)"
            fire_col = (0, 255, 255)
        else:
            fire_tag = "FIRE:SAFE [Hold SPACE]"
            fire_col = (150, 160, 175)
        cv2.putText(cam_hud, f"CS016 FPV | {aim_tag} | {fire_tag}", (14, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, fire_col if self.auto_aim_on else (120, 120, 255), 2)

        # ===================== RIGHT BOTTOM: TELEMETRY DASHBOARD (720x180) =====================
        dash = canvas[540:, 720:]
        dash[:] = (28, 32, 40)
        # Rolling 3-second HPS / SPS
        recent_hits = [t for t in self.hit_events_t if self.sim_t - t <= 3.0]
        recent_shots = [t for t in self.shot_events_t if self.sim_t - t <= 3.0]
        win_t = min(max(self.sim_t, 0.5), 3.0)
        hps = len(recent_hits) / win_t
        sps = len(recent_shots) / win_t
        hr = (self.total_hits / max(self.total_shots, 1)) * 100.0

        cls_names = ["Infantry (Small)", "Sentry (Small)", "Hero (Large)"]
        terr_names = ["Flat-Flat (0mm)", "High->Low (+350mm)", "Low->High (+350mm)", "High-High (350/250)"]
        shape_str = f"Rect(r1={r1:.2f},r2={r2:.2f})" if self.is_rect_enemy else f"Square(r={r1:.2f})"

        lines = [
            f"HitRate: {hr:5.1f}% ({self.total_hits}/{self.total_shots}) | HPS: {hps:4.1f}/s | SPS: {sps:4.1f}/s (Cap<=20Hz)",
            f"Dist: {dist:4.2f}m (Band<={self.max_dist:.1f}m [B]) | AimErr: {self.last_ang_err_deg:4.2f} deg | v_prev: {self.v_prev:4.2f} m/s",
            f"Enemy: {cls_names[self.enemy_cls]} | {shape_str} | w={float(self.arena.tgt_yaw_vel[0]):+5.1f} rad/s {'[SIN]' if self.sin_spin_enemy else ''}",
            f"Ego  : v={float(torch.linalg.norm(self.arena.ego_vel[0,:2])):4.2f} m/s | w={float(self.arena.ego_yaw_vel[0]):+5.1f} rad/s | Terrain: {terr_names[self.terrain_idx]}",
            f"GRU Est: r_cur={self.last_est[10]*0.4:.2f}m r_oth={self.last_est[11]*0.4:.2f}m | w_tgt={self.last_est[6]*12.0:+5.1f} rad/s",
        ]
        for i, txt in enumerate(lines):
            col = (100, 255, 140) if i == 0 else (215, 225, 235)
            cv2.putText(dash, txt, (16, 30 + i * 32), cv2.FONT_HERSHEY_SIMPLEX, 0.53, col, 1, cv2.LINE_AA)

        return canvas

    def handle_key(self, key: int) -> bool:
        if key == 27:  # Esc
            return False
        if key == 9:  # Tab
            self.control_who = "EGO" if self.control_who == "ENEMY" else "ENEMY"
        elif key == ord("f"):
            self.auto_aim_on = not self.auto_aim_on
            if self.auto_aim_on:
                self.runner.reset()
        elif key == ord(" "):  # Space = Fire Trigger!
            self.space_trigger_timer = 0.45
        elif key == ord("g"):
            self.space_force_fire = not self.space_force_fire
        elif key == ord("m"):
            self.require_space_fire = not self.require_space_fire
        elif key == ord("n"):
            self.reset_scene()
        elif key == ord("1"):
            self.enemy_cls = 0; self.apply_geometry_and_terrain()
        elif key == ord("2"):
            self.enemy_cls = 1; self.apply_geometry_and_terrain()
        elif key == ord("3"):
            self.enemy_cls = 2; self.apply_geometry_and_terrain()
        elif key == ord("7"):
            self.enemy_ai_mode = 0; self.enemy_ai_next_t = 0.0
        elif key == ord("8"):
            self.enemy_ai_mode = 1; self.enemy_ai_next_t = 0.0
        elif key == ord("9"):
            self.enemy_ai_mode = 2; self.enemy_ai_next_t = 0.0
        elif key == ord("0"):
            self.enemy_ai_mode = 3; self.enemy_ai_next_t = 0.0
        elif key == ord("r"):
            self.is_rect_enemy = not self.is_rect_enemy; self.apply_geometry_and_terrain()
        elif key == ord("h"):
            self.terrain_idx = (self.terrain_idx + 1) % 4; self.apply_geometry_and_terrain()
        elif key == ord("b"):
            self.max_dist = 8.0 if self.max_dist <= 5.5 else 5.0
            self.enemy_ai_next_t = 0.0
        elif key == ord("j"):
            self.ego_auto_spin = not self.ego_auto_spin
        elif key == ord("k"):
            self.ego_auto_move = not self.ego_auto_move
        elif key == ord("v"):
            if self.control_who == "ENEMY":
                self.sin_spin_enemy = not self.sin_spin_enemy
            else:
                self.sin_spin_ego = not self.sin_spin_ego
        elif key == ord("q"):
            if self.control_who == "ENEMY":
                self.man_tgt_w0 = max(-12.0, self.man_tgt_w0 - 2.0)
            else:
                self.man_ego_w0 = max(-12.0, self.man_ego_w0 - 2.0)
        elif key == ord("e"):
            if self.control_who == "ENEMY":
                self.man_tgt_w0 = min(12.0, self.man_tgt_w0 + 2.0)
            else:
                self.man_ego_w0 = min(12.0, self.man_ego_w0 + 2.0)
        elif key == ord("x"):
            if self.control_who == "ENEMY":
                self.man_tgt_w0 = 0.0; self.man_tgt_v[:] = 0.0
            else:
                self.man_ego_w0 = 0.0; self.man_ego_v_body[:] = 0.0

        # Driving controls (WASD)
        if self.control_who == "EGO":
            # Gimbal-relative driving: W=forward (+0), S=back (-0), A=left (+1), D=right (-1)
            if key == ord("w"):
                self.man_ego_v_body[0] = min(2.5, self.man_ego_v_body[0] + 0.8)
            elif key == ord("s"):
                self.man_ego_v_body[0] = max(-2.5, self.man_ego_v_body[0] - 0.8)
            elif key == ord("a"):
                self.man_ego_v_body[1] = min(2.5, self.man_ego_v_body[1] + 0.8)
            elif key == ord("d"):
                self.man_ego_v_body[1] = max(-2.5, self.man_ego_v_body[1] - 0.8)
        else:
            if key == ord("w"):
                self.man_tgt_v[1] = min(3.0, self.man_tgt_v[1] + 1.0)
            elif key == ord("s"):
                self.man_tgt_v[1] = max(-3.0, self.man_tgt_v[1] - 1.0)
            elif key == ord("d"):
                self.man_tgt_v[0] = min(3.0, self.man_tgt_v[0] + 1.0)
            elif key == ord("a"):
                self.man_tgt_v[0] = max(-3.0, self.man_tgt_v[0] - 1.0)
        return True


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive Dual-View RoboMaster RL Auto-Aim Demo")
    p.add_argument("--model", required=True, help="Path to actor_policy.onnx or best_policy.pt")
    p.add_argument("--robot_cfg", default="configs/robot_config.yaml")
    p.add_argument("--train_cfg", default="configs/train_config.yaml")
    p.add_argument("--use_dr", action="store_true", help="Enable realistic sensor/delay DR in demo")
    p.add_argument("--min_dist", type=float, default=0.8, help="Minimum ego-target distance (m)")
    p.add_argument("--max_dist", type=float, default=5.0, help="Maximum ego-target distance (m, default 5.0m; press B to toggle 5m/8m)")
    p.add_argument("--headless", action="store_true", help="No GUI window (use with --save_video on cloud)")
    p.add_argument("--save_video", type=str, default=None, help="Output .mp4 path to record 50 FPS video")
    p.add_argument("--seconds", type=float, default=12.0, help="Duration in headless video mode")
    p.add_argument("--log_out", type=str, default="runs/demo_logs/session_latest.jsonl", help="100Hz JSONL telemetry log path")
    p.add_argument("--no_log", action="store_true", help="Disable JSONL session logging")
    args = p.parse_args()

    log_path = None if args.no_log else args.log_out
    pg = InteractivePlayground(
        args.model,
        args.robot_cfg,
        args.train_cfg,
        use_dr=args.use_dr,
        log_path=log_path,
        min_dist=args.min_dist,
        max_dist=args.max_dist,
    )
    if log_path:
        print(f"[Demo Log] Recording 100Hz session telemetry to: {log_path}")

    writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_video, fourcc, 50.0, (1440, 720))

    if args.headless:
        pg.require_space_fire = False  # Headless demo auto-fires to showcase full RL fire control
        total_steps = int(args.seconds / 0.01)
        for s in range(total_steps):
            # Script a showcase sequence in headless mode (Static -> Spin -> Rect SinSpin+Move -> EgoSpin+Move)
            t = s * 0.01
            if t < 3.0:
                pg.man_tgt_w0 = 0.0; pg.man_tgt_v[:] = 0.0
            elif t < 6.0:
                pg.man_tgt_w0 = 8.0; pg.sin_spin_enemy = True
            elif t < 9.0:
                pg.man_tgt_w0 = 10.0; pg.man_tgt_v[:] = [1.0 * math.sin(t), 2.2 * math.cos(t)]
            else:
                pg.ego_auto_spin = True; pg.ego_auto_move = True; pg.terrain_idx = 2; pg.apply_geometry_and_terrain()

            pg.step_100hz()
            if writer is not None and (s % 2 == 0):  # 50 FPS video
                writer.write(pg.render_frame())
        if writer is not None:
            writer.release()
        pg.close_log()
        hr = pg.total_hits / max(pg.total_shots, 1) * 100.0
        print(f"[Headless Demo Done] {args.seconds:.1f}s | Hits={pg.total_hits}/{pg.total_shots} ({hr:.1f}%) | Video={args.save_video}")
        return

    # Use tkinter + PIL.ImageTk GUI (works with opencv-python-headless AND supports true KeyPress/KeyRelease!)
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("RoboMaster RL Auto-Aim Interactive Playground")
    root.geometry("1440x720")
    root.resizable(True, True)
    label = tk.Label(root, bg="black")
    label.pack(fill=tk.BOTH, expand=True)

    # Track physically held keys cleanly on Linux X11 (immune to X11 single-key auto-repeat!):
    # X11 only auto-repeats the LAST pressed key, so holding Space + pressing WASD previously caused
    # Space to expire after 0.50s. Using pressed_keys + 35ms debounced KeyRelease fixes multi-key holds!
    pressed_keys: set[str] = set()
    release_jobs: dict[str, str] = {}
    HOLD_KEYS = {"w", "a", "s", "d", "space"}

    def _finish_release(ks: str) -> None:
        release_jobs.pop(ks, None)
        pressed_keys.discard(ks)

    def on_key_press(event):
        ks = event.keysym.lower()
        if ks in HOLD_KEYS:
            job = release_jobs.pop(ks, None)
            if job is not None:
                root.after_cancel(job)
            pressed_keys.add(ks)
            if ks == "space":
                pg.space_trigger_timer = 0.08
            return
        if ks == "escape":
            root.destroy()
            return
        if ks == "tab":
            pg.handle_key(9)
            return "break"
        if len(ks) == 1:
            pg.handle_key(ord(ks))

    def on_key_release(event):
        ks = event.keysym.lower()
        if ks in HOLD_KEYS:
            job = release_jobs.pop(ks, None)
            if job is not None:
                root.after_cancel(job)
            # 35ms debounce ignores X11 synthetic auto-repeat release+press pairs while releasing cleanly
            release_jobs[ks] = root.after(35, lambda k=ks: _finish_release(k))

    def on_focus_out(_event):
        for job in list(release_jobs.values()):
            root.after_cancel(job)
        release_jobs.clear()
        pressed_keys.clear()

    root.bind("<KeyPress>", on_key_press)
    root.bind("<KeyRelease>", on_key_release)
    root.bind("<FocusOut>", on_focus_out)

    # Also support Left Mouse Button as Fire Trigger (real RoboMaster feel!) + force focus!
    mouse_fire = [False]

    def on_mouse_down(_event):
        mouse_fire[0] = True
        root.focus_force()

    def on_mouse_up(_event):
        mouse_fire[0] = False

    label.bind("<ButtonPress-1>", on_mouse_down)
    label.bind("<ButtonRelease-1>", on_mouse_up)
    root.after(50, root.focus_force)

    tk_img_ref = [None]

    def tick():
        t0 = time.perf_counter()
        # Apply continuous held WASD & Space / Left-Mouse states!
        active = set(pressed_keys)
        if "space" in active or mouse_fire[0]:
            pg.space_trigger_timer = 0.06

        if pg.control_who == "EGO":
            vf = (2.5 if "w" in active else 0.0) - (2.5 if "s" in active else 0.0)
            vl = (2.5 if "a" in active else 0.0) - (2.5 if "d" in active else 0.0)
            n = math.hypot(vf, vl)
            if n > 2.5:
                vf *= 2.5 / n; vl *= 2.5 / n
            pg.man_ego_v_body[0] = vf
            pg.man_ego_v_body[1] = vl
        else:
            vx = (3.0 if "d" in active else 0.0) - (3.0 if "a" in active else 0.0)
            vy = (3.0 if "w" in active else 0.0) - (3.0 if "s" in active else 0.0)
            n = math.hypot(vx, vy)
            if n > 3.0:
                vx *= 3.0 / n; vy *= 3.0 / n
            pg.man_tgt_v[0] = vx
            pg.man_tgt_v[1] = vy

        # 2 x 100Hz RL steps per 50 FPS display tick (real-time 1.0x speed!)
        pg.step_100hz()
        pg.step_100hz()
        frame_bgr = pg.render_frame()
        if writer is not None:
            writer.write(frame_bgr)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        w_win, h_win = label.winfo_width(), label.winfo_height()
        if w_win > 100 and h_win > 100 and (w_win != 1440 or h_win != 720):
            frame_rgb = cv2.resize(frame_rgb, (w_win, h_win), interpolation=cv2.INTER_LINEAR)
        img = ImageTk.PhotoImage(Image.fromarray(frame_rgb))
        tk_img_ref[0] = img
        label.configure(image=img)

        elapsed_ms = int((time.perf_counter() - t0) * 1000.0)
        root.after(max(1, 20 - elapsed_ms), tick)

    root.after(10, tick)
    try:
        root.mainloop()
    finally:
        if writer is not None:
            writer.release()
        pg.close_log()


if __name__ == "__main__":
    main()
