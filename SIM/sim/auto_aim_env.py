"""
Vectorized PyTorch GPU Environment for RoboMaster RL Auto-Aim & Fire Control.

Spec compliance (V1.7, Option A Pitch Limits):
  - Fixed 100 Hz policy loop (dt = 0.01s) with 1000 Hz MCU cascade PID + DM4310 v1.1 substeps
  - Actor Obs: 42 dims (NO absolute world yaw; includes CS016 4 corners, PnP pos/6D rot,
    armor size & 3-class target one-hot, IMU g_body/gyro/accel, DM4310 yaw/pitch encoders,
    v_prev, fire_ready, cooldown_rem, prev_action)
  - Estimator Privileged Target: 13 dims (target center/vel/spin, ego vel, rectangular r_curr/r_other/z_diff)
  - Critic Privileged Obs: 72 dims
  - Action: 3 dims [Δyaw, Δpitch, fire_logit], with STRICT <= 20 Hz (50ms / 5-step) fire cooldown!
  - Anti-turtle fire reward: additive net-hit (+6.0 hit / -0.5->-3.5 annealed miss) + hesitation penalty (-1.0)
  - Per-shot bullet speed independently randomized in [24.0, 25.0] m/s, v_prev updates only after barrel exit!
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

from .math_utils import wrap_angle, dir_to_yaw_elev
from .dm4310_gimbal import DM4310GimbalSim
from .target_arena import TargetAndEgoArena
from .ballistics import BallisticsEngine
from .virtual_vision import VirtualVisionPipeline
from .curriculum import AdaptiveCurriculum


ACTOR_OBS_DIM = 78
ESTIMATOR_TARGET_DIM = 15
CRITIC_OBS_DIM = 110
ACTION_DIM = 3


class RMAutoAimEnv:
    def __init__(
        self,
        robot_cfg: dict,
        train_cfg: dict,
        num_envs: int | None = None,
        device: str | torch.device = "cuda",
        force_stage: int | None = None,
    ) -> None:
        self.robot_cfg = robot_cfg
        self.train_cfg = train_cfg
        self.device = torch.device(device if (torch.cuda.is_available() or str(device) == "cpu") else "cpu")

        env_cfg = train_cfg["env"]
        self.N = int(num_envs if num_envs is not None else env_cfg["num_envs"])
        self.dt = float(env_cfg["control_dt"])                    # 0.01 s (100 Hz)
        self.substeps = int(env_cfg["physics_substeps"])          # 10 (1000 Hz)
        self.dt_sub = self.dt / float(self.substeps)
        self.max_ep_steps = int(round(float(env_cfg["episode_length_s"]) / self.dt))
        self.act_scale_yaw = float(env_cfg["action_scale_yaw_rad"])
        self.act_scale_pitch = float(env_cfg["action_scale_pitch_rad"])
        self.fire_thresh = float(env_cfg["fire_logit_threshold"])
        self.min_fire_steps = int(env_cfg["min_fire_interval_steps"])  # 5 steps = 50ms -> 20 Hz hard cap!

        self.dr_cfg = train_cfg["domain_randomization"]
        self.rew_cfg = train_cfg["rewards"]

        # Sub-modules
        self.gimbal = DM4310GimbalSim(self.N, robot_cfg, self.dr_cfg, self.device, dt=self.dt)
        self.arena = TargetAndEgoArena(self.N, robot_cfg, self.device)
        self.ballistics = BallisticsEngine(robot_cfg, self.device)
        self.vision = VirtualVisionPipeline(self.N, robot_cfg, self.dr_cfg, self.dt, self.device)
        self.curriculum = AdaptiveCurriculum(train_cfg["curriculum"], self.device)
        if force_stage is not None:
            self.curriculum.stage_idx = int(force_stage)
            self.curriculum.enabled = False

        # Episode & action buffers
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.env_stage = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.fov_lost_steps = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.max_fov_lost_steps = 100  # Early reset if target lost from FOV for > 1.0s (denser on-target samples!)
        self.prev_action = torch.zeros((self.N, ACTION_DIM), device=self.device)
        self.prev2_action = torch.zeros((self.N, ACTION_DIM), device=self.device)

        # Action latency 1 ms sub-step ring buffer (supports split-axis Yaw/Pitch
        # delays up to 80 ms, e.g. real robot Yaw ~45 ms / Pitch ~18 ms).
        # Ring length 96 >= max delay (80) + one control step (10) so slots read
        # at delay never alias the slots being written in the current step.
        self.act_buf_sub_len = 96
        self.act_delay_sub_buf = torch.zeros((self.N, self.act_buf_sub_len, 2), device=self.device)
        self.act_sub_ptr = 0
        self.act_delay_substeps = torch.full((self.N,), self.substeps, dtype=torch.long, device=self.device)
        self.act_delay_yaw_substeps = torch.full((self.N,), self.substeps, dtype=torch.long, device=self.device)
        self.act_delay_pitch_substeps = torch.full((self.N,), self.substeps, dtype=torch.long, device=self.device)
        self._split_action_delay = (
            "action_delay_yaw_ms" in self.dr_cfg or "action_delay_pitch_ms" in self.dr_cfg
        )
        # Backward-compatible coarse delay field (steps of 10 ms)
        self.act_delay_steps = self.act_delay_substeps // self.substeps

        # Fire control state (strict 20 Hz ceiling + mechanical fire delay + v_prev update queue)
        self.fire_cooldown = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.fire_delay_s = torch.full((self.N,), 0.040, device=self.device)
        # Optional Real2Sim dual-state fire delay (cold first shot vs warm continuous burst).
        # When neither key is present in dr_cfg, legacy single fire_delay_s is used verbatim.
        self._dual_fire_delay = (
            "fire_delay_cold_ms" in self.dr_cfg or "fire_delay_burst_ms" in self.dr_cfg
        )
        self.fire_delay_cold_s = torch.full((self.N,), 0.076, device=self.device)
        self.fire_delay_burst_s = torch.full((self.N,), 0.030, device=self.device)
        self.fire_warm_window_s = torch.full((self.N,), 0.120, device=self.device)
        self.time_since_last_fire_s = torch.full((self.N,), 10.0, device=self.device)
        self.k_drag = torch.full((self.N,), self.ballistics.k_drag_nom, device=self.device)
        self.spread_std_rad = torch.full((self.N,), math.radians(0.4), device=self.device)

        # Referee system previous bullet speed (initialized in [24.0, 25.0] and updated on each shot)
        self.v_prev = torch.full((self.N,), 24.5, device=self.device)
        self.pending_v_speed = torch.full((self.N,), 24.5, device=self.device)
        self.pending_v_timer = torch.full((self.N,), -1.0, device=self.device)

        # Dynamic annealed miss penalty (starts low to prevent exploration collapse!)
        self.current_miss_penalty = float(self.rew_cfg["fire_miss_penalty_init"])

        # Per-episode stats
        self.ep_shots = torch.zeros(self.N, device=self.device)
        self.ep_hits = torch.zeros(self.N, device=self.device)
        self.ep_shots_would_hit = torch.zeros(self.N, device=self.device)
        self.ep_ang_err_sum = torch.zeros(self.N, device=self.device)

        # Cached observations
        self.actor_obs = torch.zeros((self.N, ACTOR_OBS_DIM), device=self.device)
        self.critic_obs = torch.zeros((self.N, CRITIC_OBS_DIM), device=self.device)
        self.est_target = torch.zeros((self.N, ESTIMATOR_TARGET_DIM), device=self.device)
        self.last_would_hit = torch.zeros(self.N, dtype=torch.bool, device=self.device)

        self.reset_all()

    def get_effective_fire_delay_s(self) -> torch.Tensor:
        """Return per-env instantaneous trigger-to-muzzle fire delay (seconds).

        In dual-state Real2Sim mode, shots fired within ``fire_warm_window_s`` of the
        previous shot use ``fire_delay_burst_s`` (~30 ms), whereas shots after a pause
        longer than ``fire_warm_window_s`` (~120 ms) use ``fire_delay_cold_s`` (~76 ms).
        """
        if not self._dual_fire_delay:
            return self.fire_delay_s
        is_warm = self.time_since_last_fire_s <= self.fire_warm_window_s
        return torch.where(is_warm, self.fire_delay_burst_s, self.fire_delay_cold_s)

    def set_training_iteration(self, iteration: int) -> None:
        """Smoothly anneal miss penalty from init (0.5) to final (3.5) to avoid fire collapse."""
        r = self.rew_cfg
        lo = float(r["fire_miss_penalty_init"])
        hi = float(r["fire_miss_penalty_final"])
        iters = max(int(r["fire_miss_anneal_iters"]), 1)
        frac = min(max(float(iteration) / float(iters), 0.0), 1.0)
        self.current_miss_penalty = lo + (hi - lo) * frac

    def reset_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        all_ids = torch.arange(self.N, device=self.device)
        self.reset_idx(all_ids)
        return self.actor_obs, self.critic_obs

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        n = env_ids.numel()
        if n == 0:
            return
        dev = self.device
        params = self.curriculum.sample_reset_params(n)
        dr_scale = params["dr_scale"]

        self.arena.reset(
            env_ids,
            ego_modes=params["ego_modes"],
            tgt_modes=params["tgt_modes"],
            dist_range=params["dist_range"],
            dist_far_frac=params.get("dist_far_frac", 0.0),
            dist_far_range=params.get("dist_far_range", (5.5, 8.0)),
            ego_v_max=params["ego_v_max"],
            ego_w_max=params["ego_w_max"],
            tgt_v_max=params["tgt_v_max"],
            tgt_w_max=params["tgt_w_max"],
        )

        # Initialize gimbal pointing roughly toward enemy with random initial offset (±12 deg yaw, ±6 deg pitch)
        pivot = self.arena.get_ego_pitch_pivot_world()[env_ids]
        tgt_c = self.arena.tgt_pos[env_ids].clone()
        tgt_c[:, 2] = tgt_c[:, 2] + 0.5 * (self.arena.tgt_z1[env_ids] + self.arena.tgt_z2[env_ids])
        yaw_to_tgt, elev_to_tgt = dir_to_yaw_elev(tgt_c - pivot)

        init_yaw = wrap_angle(yaw_to_tgt + (2.0 * torch.rand(n, device=dev) - 1.0) * math.radians(12.0))
        init_pitch = torch.clamp(
            elev_to_tgt + (2.0 * torch.rand(n, device=dev) - 1.0) * math.radians(6.0),
            self.gimbal.pitch_soft_min,
            self.gimbal.pitch_soft_max,
        )

        self.gimbal.reset(env_ids, init_yaw, init_pitch, dr_scale=dr_scale)
        self.vision.reset(env_ids, dr_scale=dr_scale)

        # Randomize delays & ballistics DR
        dr = self.dr_cfg
        if dr.get("enabled", True) and dr_scale > 0.0:
            ad_lo, ad_hi = dr["action_delay_ms"]
            ad_ms = 0.5 * (ad_lo + ad_hi) + (torch.rand(n, device=dev) - 0.5) * (ad_hi - ad_lo) * dr_scale
            # 1 ms resolution (0..80 ms), preserving sub-10ms communication delay exactly
            self.act_delay_substeps[env_ids] = torch.clamp(torch.round(ad_ms).long(), 0, 80)
            if self._split_action_delay:
                ay_lo, ay_hi = dr.get("action_delay_yaw_ms", dr["action_delay_ms"])
                ap_lo, ap_hi = dr.get("action_delay_pitch_ms", dr["action_delay_ms"])
                ay_ms = 0.5 * (ay_lo + ay_hi) + (torch.rand(n, device=dev) - 0.5) * (ay_hi - ay_lo) * dr_scale
                ap_ms = 0.5 * (ap_lo + ap_hi) + (torch.rand(n, device=dev) - 0.5) * (ap_hi - ap_lo) * dr_scale
                self.act_delay_yaw_substeps[env_ids] = torch.clamp(torch.round(ay_ms).long(), 0, 80)
                self.act_delay_pitch_substeps[env_ids] = torch.clamp(torch.round(ap_ms).long(), 0, 80)
                self.act_delay_substeps[env_ids] = self.act_delay_yaw_substeps[env_ids]
            else:
                self.act_delay_yaw_substeps[env_ids] = self.act_delay_substeps[env_ids]
                self.act_delay_pitch_substeps[env_ids] = self.act_delay_substeps[env_ids]
            self.act_delay_steps[env_ids] = self.act_delay_substeps[env_ids] // self.substeps

            fd_lo, fd_hi = dr["fire_delay_ms"]
            fd_ms = 0.5 * (fd_lo + fd_hi) + (torch.rand(n, device=dev) - 0.5) * (fd_hi - fd_lo) * dr_scale
            self.fire_delay_s[env_ids] = fd_ms * 0.001

            if self._dual_fire_delay:
                c_lo, c_hi = dr.get("fire_delay_cold_ms", [76.0, 76.0])
                b_lo, b_hi = dr.get("fire_delay_burst_ms", [30.0, 30.0])
                w_lo, w_hi = dr.get("fire_warm_window_ms", [100.0, 140.0])
                c_ms = 0.5 * (c_lo + c_hi) + (torch.rand(n, device=dev) - 0.5) * (c_hi - c_lo) * dr_scale
                b_ms = 0.5 * (b_lo + b_hi) + (torch.rand(n, device=dev) - 0.5) * (b_hi - b_lo) * dr_scale
                w_ms = 0.5 * (w_lo + w_hi) + (torch.rand(n, device=dev) - 0.5) * (w_hi - w_lo) * dr_scale
                self.fire_delay_cold_s[env_ids] = c_ms * 0.001
                self.fire_delay_burst_s[env_ids] = b_ms * 0.001
                self.fire_warm_window_s[env_ids] = w_ms * 0.001
                self.fire_delay_s[env_ids] = self.fire_delay_cold_s[env_ids]

            kd_lo, kd_hi = dr["air_drag_scale"]
            kd_s = 1.0 + (torch.rand(n, device=dev) - 0.5) * (kd_hi - kd_lo) * dr_scale
            self.k_drag[env_ids] = self.ballistics.k_drag_nom * kd_s

            sp_lo, sp_hi = dr["muzzle_spread_deg"]
            sp_d = 0.5 * (sp_lo + sp_hi) + (torch.rand(n, device=dev) - 0.5) * (sp_hi - sp_lo) * dr_scale
            self.spread_std_rad[env_ids] = torch.deg2rad(sp_d)
        else:
            # Legacy no-DR fallback: 1 control step (10 ms) delay
            self.act_delay_substeps[env_ids] = self.substeps
            if self._split_action_delay:
                ay_lo, ay_hi = dr.get("action_delay_yaw_ms", dr["action_delay_ms"])
                ap_lo, ap_hi = dr.get("action_delay_pitch_ms", dr["action_delay_ms"])
                self.act_delay_yaw_substeps[env_ids] = int(round(0.5 * (ay_lo + ay_hi)))
                self.act_delay_pitch_substeps[env_ids] = int(round(0.5 * (ap_lo + ap_hi)))
                self.act_delay_substeps[env_ids] = self.act_delay_yaw_substeps[env_ids]
            else:
                self.act_delay_yaw_substeps[env_ids] = self.substeps
                self.act_delay_pitch_substeps[env_ids] = self.substeps
            self.act_delay_steps[env_ids] = self.act_delay_substeps[env_ids] // self.substeps
            self.fire_delay_s[env_ids] = 0.035
            if self._dual_fire_delay:
                c_lo, c_hi = dr.get("fire_delay_cold_ms", [76.0, 76.0])
                b_lo, b_hi = dr.get("fire_delay_burst_ms", [30.0, 30.0])
                w_lo, w_hi = dr.get("fire_warm_window_ms", [100.0, 140.0])
                self.fire_delay_cold_s[env_ids] = 0.5 * (c_lo + c_hi) * 0.001
                self.fire_delay_burst_s[env_ids] = 0.5 * (b_lo + b_hi) * 0.001
                self.fire_warm_window_s[env_ids] = 0.5 * (w_lo + w_hi) * 0.001
                self.fire_delay_s[env_ids] = self.fire_delay_cold_s[env_ids]
            self.k_drag[env_ids] = self.ballistics.k_drag_nom
            self.spread_std_rad[env_ids] = math.radians(0.14)

        self.ep_step[env_ids] = 0
        self.env_stage[env_ids] = self.curriculum.stage_idx
        self.fov_lost_steps[env_ids] = 0
        self.prev_action[env_ids] = 0.0
        self.prev2_action[env_ids] = 0.0
        self.act_delay_sub_buf[env_ids, :, 0] = self.gimbal.yaw[env_ids].unsqueeze(-1)
        self.act_delay_sub_buf[env_ids, :, 1] = self.gimbal.pitch[env_ids].unsqueeze(-1)
        self.fire_cooldown[env_ids] = 0
        self.time_since_last_fire_s[env_ids] = 10.0
        self.v_prev[env_ids] = self.ballistics.v_min + torch.rand(n, device=dev) * (self.ballistics.v_max - self.ballistics.v_min)
        self.pending_v_timer[env_ids] = -1.0
        self.ep_shots[env_ids] = 0.0
        self.ep_hits[env_ids] = 0.0
        self.ep_shots_would_hit[env_ids] = 0.0
        self.ep_ang_err_sum[env_ids] = 0.0

        # Refresh observations for reset environments
        flush_mask = torch.zeros(self.N, dtype=torch.bool, device=dev)
        flush_mask[env_ids] = True
        self._build_observations(force_flush=flush_mask)

    def _build_observations(self, force_flush: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        imu = self.gimbal.get_imu_and_encoders(
            self.arena.ego_yaw,
            self.arena.ego_pitch_tilt,
            self.arena.ego_roll_tilt,
            self.arena.ego_acc,
        )
        vis = self.vision.observe(self.arena, imu["R_wb"], imu["omega_body_true"], force_flush=force_flush)

        # Diagnostic-only oracle: put the ballistic-best visible plate in slot 1.
        # Disabled by default; enabled by verify/eval_deterministic.py --oracle_plate_reorder.
        if getattr(self, "oracle_plate_reorder", False):
            zero_fd = torch.zeros_like(self.fire_delay_s)
            oracle_lead = self.ballistics.compute_optimal_lead_target(
                self.arena, self.gimbal.yaw, self.gimbal.pitch, zero_fd, self.k_drag
            )
            best = oracle_lead["best_plate_idx"]
            s1 = self.vision.selected_plate_idx
            s2 = self.vision.selected_plate2_idx
            swap = (best == s2) & self.vision.has_plate2 & (best != s1)
            for a, b in (
                ("corners_norm", "corners2_norm"),
                ("pnp_pos_norm", "pnp2_pos_norm"),
                ("pnp_rot6d", "pnp2_rot6d"),
                ("valid", "valid2"),
            ):
                va, vb = vis[a], vis[b]
                vis[a] = torch.where(swap.unsqueeze(-1), vb, va)
                vis[b] = torch.where(swap.unsqueeze(-1), va, vb)
            self.vision.selected_plate_idx = torch.where(swap, s2, s1)
            self.vision.selected_plate2_idx = torch.where(swap, s1, s2)

        # Target 3-class one-hot: [infantry, sentry, hero]
        cls_onehot = F.one_hot(self.arena.tgt_class, num_classes=3).float()
        armor_size = self.arena.tgt_armor_size.unsqueeze(-1)

        fire_ready = (self.fire_cooldown == 0).float().unsqueeze(-1)
        cooldown_rem = (self.fire_cooldown.float() / float(self.min_fire_steps)).unsqueeze(-1)
        v_prev_norm = ((self.v_prev - 24.5) / 1.0).unsqueeze(-1)

        enc_vec = torch.stack([
            imu["pitch_enc"],
            torch.sin(imu["yaw_enc"]),
            torch.cos(imu["yaw_enc"]),
        ], dim=-1)

        self.actor_obs = torch.cat([
            vis["corners_norm"],       # 8  [0:8]   Plate 1 (most frontal)
            vis["pnp_pos_norm"],       # 3  [8:11]
            vis["pnp_rot6d"],          # 6  [11:17]
            vis["valid"],              # 1  [17]
            vis["corners2_norm"],      # 8  [18:26] Plate 2 (2nd closest same-ID plate)
            vis["pnp2_pos_norm"],      # 3  [26:29]
            vis["pnp2_rot6d"],         # 6  [29:35]
            vis["valid2"],              # 1  [35]
            vis["corners3_norm"],      # 8  [36:44] Plate 3 (3rd most frontal)
            vis["pnp3_pos_norm"],      # 3  [44:47]
            vis["pnp3_rot6d"],         # 6  [47:53]
            vis["valid3"],             # 1  [53]
            vis["is_new_frame"],       # 1  [54]
            vis["vision_age_norm"],    # 1  [55]
            armor_size,                # 1  [56]
            cls_onehot,                # 3  [57:60]
            imu["g_body"],             # 3  [60:63]
            imu["gyro"] * 0.2,         # 3  [63:66]
            imu["accel"] * 0.1,        # 3  [66:69]
            enc_vec,                   # 3  [69:72]
            v_prev_norm,               # 1  [72]
            fire_ready,                # 1  [73]
            cooldown_rem,              # 1  [74]
            self.prev_action,          # 3  [75:78]
        ], dim=-1)  # 78 dims

        # --- Privileged State & Estimator Ground-Truth Targets (13 dims) ---
        R_bw = imu["R_wb"].transpose(1, 2)
        pivot = self.arena.get_ego_pitch_pivot_world()
        tgt_c_w = self.arena.tgt_pos.clone()
        tgt_c_w[:, 2] = tgt_c_w[:, 2] + 0.5 * (self.arena.tgt_z1 + self.arena.tgt_z2)
        tgt_c_b = torch.bmm(R_bw, (tgt_c_w - pivot).unsqueeze(-1)).squeeze(-1)
        tgt_v_b = torch.bmm(R_bw, self.arena.tgt_vel.unsqueeze(-1)).squeeze(-1)
        ego_v_b = torch.bmm(R_bw, self.arena.ego_vel.unsqueeze(-1)).squeeze(-1)

        # Geometry fingerprint relative to currently observed plate pair (k%2 == 0 -> r1, k%2 == 1 -> r2)
        pair_id = (self.vision.selected_plate_idx % 2).float()
        r_curr = torch.where(pair_id < 0.5, self.arena.tgt_r1, self.arena.tgt_r2)
        r_other = torch.where(pair_id < 0.5, self.arena.tgt_r2, self.arena.tgt_r1)
        z_diff = torch.where(pair_id < 0.5, self.arena.tgt_z2 - self.arena.tgt_z1, self.arena.tgt_z1 - self.arena.tgt_z2)

        # Optimal instantaneous lead angle for continuously tracking gimbal (fire_delay is already carried by
        # gimbal velocity during trigger-to-muzzle exit; passing fire_delay here would double-count it!)
        zero_fd = torch.zeros_like(self.fire_delay_s)
        lead = self.ballistics.compute_optimal_lead_target(
            self.arena, self.gimbal.yaw, self.gimbal.pitch, zero_fd, self.k_drag
        )
        v_rel_b = tgt_v_b - ego_v_b  # 100% observable from camera + IMU gyro (unlike separate tgt_v/ego_v!)

        self.est_target = torch.cat([
            tgt_c_b / 8.0,                                                            # 3  [0:3]
            v_rel_b / 4.0,                                                            # 3  [3:6] observable relative vel!
            (self.arena.tgt_yaw_vel / 12.0).unsqueeze(-1),                            # 1  [6]
            ego_v_b / 2.5,                                                            # 3  [7:10]
            (r_curr / 0.4).unsqueeze(-1),                                             # 1  [10]
            (r_other / 0.4).unsqueeze(-1),                                            # 1  [11]
            (z_diff / 0.1).unsqueeze(-1),                                             # 1  [12]
            torch.clamp(lead["dyaw"] / self.act_scale_yaw, -1.5, 1.5).unsqueeze(-1),  # 1  [13] exact action-unit yaw lead!
            torch.clamp(lead["dpitch"] / self.act_scale_pitch, -1.5, 1.5).unsqueeze(-1),  # 1 [14] exact action-unit pitch lead!
        ], dim=-1)  # 15 dims

        # Noise-free "would a shot fired right now hit?" check (for hesitation penalty & Critic)
        if self._dual_fire_delay:
            self.fire_delay_s = self.get_effective_fire_delay_s()
        v_nom = torch.full((self.N,), 24.5, device=self.device)
        would_hit, _, _ = self.ballistics.evaluate_shot_hit(
            self.arena, imu["R_wb"], self.gimbal.yaw_vel, self.gimbal.pitch_vel,
            self.fire_delay_s, v_nom, self.k_drag, spread_std_rad=None, n_steps=16,
        )
        self.last_would_hit = would_hit

        extra_priv = torch.stack([
            lead["dyaw"],
            lead["dpitch"],
            lead["ang_err"],
            lead["best_tof"],
            would_hit.float(),
            self.arena.ego_yaw_vel / 12.0,
            self.gimbal.tau_yaw / 7.0,
            self.gimbal.tau_pitch / 7.0,
            self.vision.vis_delay_steps.float() * self.dt / 0.05,
            self.act_delay_steps.float() * self.dt / 0.02,
            self.fire_delay_s / 0.07,
            self.k_drag / 0.025,
            self.arena.tgt_r1 / 0.4,
            self.arena.tgt_r2 / 0.4,
            self.arena.tgt_z1 / 0.3,
            self.arena.tgt_z2 / 0.3,
            pair_id,
        ], dim=-1)  # 17 dims

        self.critic_obs = torch.cat([self.actor_obs, self.est_target, extra_priv], dim=-1)  # 78+15+17 = 110 dims
        return {"imu": imu, "lead": lead, "would_hit": would_hit}

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """
        Step environment by 10ms (100 Hz policy step, 10 x 1000 Hz physics substeps).
        actions: [N, 3] in [-1, 1] -> [delta_yaw, delta_pitch, fire_logit]
        """
        dev = self.device
        ar = torch.arange(self.N, device=dev)
        act = torch.clamp(actions, -1.0, 1.0)

        # Snapshot est_target for current obs_t BEFORE advancing physics to t+1!
        # (Fixes off-by-one bug where buf_obs[t] was supervised with t+1 post-movement lead!)
        est_target_t = self.est_target.clone()

        # --- 1. Decode Inertial Target Angles (Option A Chassis-Relative Soft Limits) & Action Latency Buffer ---
        yaw_cmd_now = wrap_angle(self.gimbal.yaw + self.act_scale_yaw * act[:, 0])
        pitch_cmd_now = torch.clamp(
            self.gimbal.pitch + self.act_scale_pitch * act[:, 1],
            self.arena.ego_pitch_tilt + self.gimbal.pitch_soft_min,
            self.arena.ego_pitch_tilt + self.gimbal.pitch_soft_max,
        )

        # Write the newly generated command into this step's 10 x 1 ms slots, then
        # read per-substep delayed commands: at substep s (time t+s ms) the command
        # generated at time (t+s - delay_ms) lives in slot (ptr + s - delay) mod L.
        sub_idx = self.act_sub_ptr + torch.arange(self.substeps, device=dev)
        write_idx = sub_idx % self.act_buf_sub_len
        self.act_delay_sub_buf[:, write_idx, 0] = yaw_cmd_now.unsqueeze(-1)
        self.act_delay_sub_buf[:, write_idx, 1] = pitch_cmd_now.unsqueeze(-1)
        read_idx_yaw = (
            sub_idx.unsqueeze(0) - self.act_delay_yaw_substeps.unsqueeze(1)
        ) % self.act_buf_sub_len  # [N, substeps]
        read_idx_pitch = (
            sub_idx.unsqueeze(0) - self.act_delay_pitch_substeps.unsqueeze(1)
        ) % self.act_buf_sub_len  # [N, substeps]
        env_rows = ar.unsqueeze(1).expand_as(read_idx_yaw)
        yaw_des = self.act_delay_sub_buf[env_rows, read_idx_yaw, 0]
        pitch_des = self.act_delay_sub_buf[env_rows, read_idx_pitch, 1]
        self.act_sub_ptr = (self.act_sub_ptr + self.substeps) % self.act_buf_sub_len

        # --- 2. Strict <= 20 Hz Fire Control Evaluation (before advancing arena, matching trigger instant) ---
        if self._dual_fire_delay:
            self.fire_delay_s = self.get_effective_fire_delay_s()
        fire_ready = (self.fire_cooldown == 0)
        wants_fire = act[:, 2] > self.fire_thresh
        do_fire = fire_ready & wants_fire

        r_fire = torch.zeros(self.N, device=dev)
        r_hesitate = torch.zeros(self.N, device=dev)

        if do_fire.any():
            # Independent per-shot random bullet speed in [24.0, 25.0] m/s!
            v_shot = self.ballistics.v_min + torch.rand(self.N, device=dev) * (self.ballistics.v_max - self.ballistics.v_min)
            R_wb_now = self.gimbal.get_rotmat_world(self.arena.ego_roll_tilt)
            shot_hit, _, _ = self.ballistics.evaluate_shot_hit(
                self.arena, R_wb_now, self.gimbal.yaw_vel, self.gimbal.pitch_vel,
                self.fire_delay_s, v_shot, self.k_drag, spread_std_rad=self.spread_std_rad, n_steps=20,
            )
            hit_bonus = float(self.rew_cfg["fire_hit_bonus"])
            miss_pen = self.current_miss_penalty

            r_fire = torch.where(do_fire & shot_hit, torch.full_like(r_fire, hit_bonus),
                     torch.where(do_fire & (~shot_hit), torch.full_like(r_fire, -miss_pen), r_fire))

            self.ep_shots += do_fire.float()
            self.ep_hits += (do_fire & shot_hit).float()
            self.ep_shots_would_hit += (do_fire & self.last_would_hit).float()

            # Reset 50ms (5-step) cooldown -> HARD <= 20 Hz CAP!
            self.fire_cooldown = torch.where(do_fire, torch.full_like(self.fire_cooldown, self.min_fire_steps), self.fire_cooldown)
            # Schedule referee v_prev update after fire_delay_s
            self.pending_v_speed = torch.where(do_fire, v_shot, self.pending_v_speed)
            self.pending_v_timer = torch.where(do_fire, self.fire_delay_s, self.pending_v_timer)

        # Hesitation penalty: fire_ready & privileged trajectory WOULD hit, yet policy refuses to fire!
        hesitated = fire_ready & (~wants_fire) & self.last_would_hit
        r_hesitate = torch.where(hesitated, -float(self.rew_cfg["hesitation_penalty"]), 0.0)

        # Decrement cooldowns & update referee v_prev when projectile exits barrel
        self.fire_cooldown = torch.clamp(self.fire_cooldown - 1, min=0)
        self.time_since_last_fire_s = torch.where(
            do_fire,
            torch.full_like(self.time_since_last_fire_s, self.dt),
            self.time_since_last_fire_s + self.dt,
        )
        has_pending = self.pending_v_timer >= 0.0
        self.pending_v_timer = torch.where(has_pending, self.pending_v_timer - self.dt, self.pending_v_timer)
        exited = has_pending & (self.pending_v_timer <= 0.0)
        self.v_prev = torch.where(exited, self.pending_v_speed, self.v_prev)
        self.pending_v_timer = torch.where(exited, torch.full_like(self.pending_v_timer, -1.0), self.pending_v_timer)

        # --- 3. Advance Arena Kinematics (10ms) & DM4310 Gimbal Physics (10 x 1ms) ---
        self.arena.step(self.dt)
        self.gimbal.step_substeps(
            yaw_des, pitch_des,
            self.arena.ego_yaw, self.arena.ego_yaw_vel,
            self.arena.ego_pitch_tilt, self.arena.ego_pitch_tilt_vel,
            dt_sub=self.dt_sub, num_substeps=self.substeps,
        )

        # Action smoothness (compute BEFORE updating prev_action so obs_{t+1} gets exact 1-step prev_action = act_t!)
        rc = self.rew_cfg
        da = act[:, :2] - self.prev_action[:, :2]
        dda = act[:, :2] - 2.0 * self.prev_action[:, :2] + self.prev2_action[:, :2]
        r_smooth = -float(rc["action_rate_penalty"]) * (da * da).sum(dim=-1) - float(rc["action_acc_penalty"]) * (dda * dda).sum(dim=-1)
        self.prev2_action = self.prev_action.clone()
        self.prev_action = act.clone()

        # --- 4. Compute Next Observations & Dense Aiming / Hardware Regularization Rewards ---
        obs_info = self._build_observations()
        lead = obs_info["lead"]
        ang_err = lead["ang_err"]
        self.ep_ang_err_sum += ang_err

        sig_c = float(rc["aim_coarse_sigma_rad"])
        sig_m = float(rc.get("aim_mid_sigma_rad", 0.045))
        sig_f = float(rc["aim_fine_sigma_rad"])
        r_aim = (
            float(rc["aim_coarse_weight"]) * torch.exp(-0.5 * (ang_err / sig_c) ** 2)
            + float(rc.get("aim_mid_weight", 1.2)) * torch.exp(-0.5 * (ang_err / sig_m) ** 2)
            + float(rc["aim_fine_weight"]) * torch.exp(-0.5 * (ang_err / sig_f) ** 2)
            - float(rc.get("aim_linear_penalty", 1.5)) * torch.clamp(ang_err, max=0.6)
        )

        r_fov = torch.where(self.vision.center_in_fov, 0.0, -float(rc["fov_out_penalty"]))

        # Hardware torque & Option A pitch soft-limit barrier
        r_torque = -float(rc["torque_penalty"]) * (self.gimbal.tau_yaw ** 2 + self.gimbal.tau_pitch ** 2)
        pitch_rel = self.gimbal.pitch - self.arena.ego_pitch_tilt
        over_lo = torch.clamp(self.gimbal.pitch_soft_min - pitch_rel, min=0.0)
        over_hi = torch.clamp(pitch_rel - self.gimbal.pitch_soft_max, min=0.0)
        r_limit = -float(rc["pitch_limit_penalty"]) * (over_lo ** 2 + over_hi ** 2)

        # Static stillness bonus/suppression (prevents micro-chatter when both vehicles static)
        both_static = (self.arena.ego_mode == 0) & (self.arena.tgt_mode == 0) & (ang_err < math.radians(1.0))
        r_still = torch.where(
            both_static,
            -float(rc["static_stillness_penalty"]) * (self.gimbal.yaw_vel ** 2 + self.gimbal.pitch_vel ** 2),
            0.0,
        )

        rewards = r_aim + r_fire + r_hesitate + r_fov + r_smooth + r_torque + r_limit + r_still

        self.ep_step += 1

        # Track consecutive FOV loss steps for early termination (prevents wasting rollout staring at empty wall)
        self.fov_lost_steps = torch.where(self.vision.center_in_fov, torch.zeros_like(self.fov_lost_steps), self.fov_lost_steps + 1)
        lost_timeout = self.fov_lost_steps >= self.max_fov_lost_steps
        rewards = torch.where(lost_timeout, rewards - 5.0, rewards)

        # --- 5. Episode Termination, Curriculum Update, & Auto-Reset ---
        dones = (self.ep_step >= self.max_ep_steps) | lost_timeout
        promoted = False
        info: dict[str, float | torch.Tensor] = {
            "est_target": est_target_t,
            "mean_ang_err_deg": float(torch.rad2deg(ang_err.mean()).item()),
            "r_aim": float(r_aim.mean().item()),
            "r_fire": float(r_fire.mean().item()),
            "r_hesitate": float(r_hesitate.mean().item()),
        }

        if dones.any():
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            # Only count episodes that actually ran under the CURRENT curriculum stage!
            # Prevents stale Stage k episodes from falsely chain-promoting Stage k+1 -> k+2.
            cur_stage_mask = self.env_stage[done_ids] == self.curriculum.stage_idx
            if cur_stage_mask.any():
                valid_ids = done_ids[cur_stage_mask]
                dur_s = self.ep_step[valid_ids].float() * self.dt
                promoted = self.curriculum.record_episodes(self.ep_hits[valid_ids], self.ep_shots[valid_ids], dur_s)
            info["promoted"] = float(promoted)
            self.reset_idx(done_ids)

        return self.actor_obs, self.critic_obs, rewards, dones, info
