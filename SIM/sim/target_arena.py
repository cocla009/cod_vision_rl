"""
Procedural Flat (0mm) & Highland (200~400mm) Arena, Ego Omni-Wheel Chassis,
and 3-Class Enemy Robot (Square/Rectangular Dual-Radius + Constant/Sinusoidal Spin).
"""
from __future__ import annotations
import math
import torch
from .math_utils import wrap_angle


class TargetAndEgoArena:
    """
    Modes:
      0 = Static
      1 = Spin (0~12 rad/s, constant or sinusoidal variable-speed)
      2 = Horizontal Translation (ego 0~2.5 m/s, target 0~3.0 m/s, with reversals)
      3 = Spin + Horizontal Translation
    Enemy classes:
      0 = Infantry (small armor 135x125mm, r in [0.18, 0.32]m)
      1 = Sentry   (small armor 135x125mm, r in [0.20, 0.34]m)
      2 = Hero     (large armor 230x127mm, r in [0.24, 0.40]m)
    """

    def __init__(self, num_envs: int, robot_cfg: dict, device: torch.device) -> None:
        self.N = num_envs
        self.device = device
        self.robot_cfg = robot_cfg

        # Pitch pivot height above ego ground from URDF: 0.2876 m
        self.ego_pitch_height = float(robot_cfg["joints"]["pitch"]["origin_height_above_ground_m"])
        p_lim = robot_cfg.get("joints", {}).get("pitch", {}).get("limits_std_elev_deg", {})
        pitch_hard_min_deg = float(p_lim.get("hard_min_deg", -10.0))
        # Keep 1 deg margin above hard_min_deg (legacy -10 -> 9.0 deg; Real2Sim -24 -> 22.0 deg)
        self.max_depress_sample_deg = min(max(abs(pitch_hard_min_deg) - 1.0, 5.0), 22.0)
        ch = robot_cfg["chassis_ego"]
        self.ego_v_max = float(ch["max_linear_vel_ms"])          # 2.5 m/s
        self.ego_a_max = float(ch["max_linear_acc_ms2"])         # 2.0 m/s^2
        self.ego_w_max = float(ch["max_spin_rads"])              # 12.0 rad/s
        self.ego_alpha_max = float(ch["max_spin_acc_rads2"])     # 24.0 rad/s^2

        # --- Terrain heights (0m flat vs 0.20~0.40m highland) ---
        self.ego_ground_z = torch.zeros(self.N, device=device)
        self.tgt_ground_z = torch.zeros(self.N, device=device)

        # --- Ego Omni-Wheel Chassis State ---
        self.ego_mode = torch.zeros(self.N, dtype=torch.long, device=device)
        self.ego_pos = torch.zeros((self.N, 3), device=device)   # XY + ground_z
        self.ego_vel = torch.zeros((self.N, 3), device=device)
        self.ego_acc = torch.zeros((self.N, 3), device=device)
        self.ego_vel_cmd = torch.zeros((self.N, 2), device=device)
        self.ego_vel_change_t = torch.zeros(self.N, device=device)

        self.ego_yaw = torch.zeros(self.N, device=device)
        self.ego_yaw_vel = torch.zeros(self.N, device=device)
        self.ego_spin_w0 = torch.zeros(self.N, device=device)
        self.ego_spin_amp = torch.zeros(self.N, device=device)
        self.ego_spin_freq = torch.zeros(self.N, device=device)
        self.ego_spin_phase = torch.zeros(self.N, device=device)

        # Self-fitted chassis tilt (squat under accel + road unevenness)
        self.ego_pitch_tilt = torch.zeros(self.N, device=device)
        self.ego_pitch_tilt_vel = torch.zeros(self.N, device=device)
        self.ego_roll_tilt = torch.zeros(self.N, device=device)
        self.ego_ramp_pitch = torch.zeros(self.N, device=device)
        self.ego_ramp_roll = torch.zeros(self.N, device=device)

        # --- Enemy Target State ---
        self.tgt_mode = torch.zeros(self.N, dtype=torch.long, device=device)
        self.tgt_class = torch.zeros(self.N, dtype=torch.long, device=device)  # 0=infantry, 1=sentry, 2=hero
        self.tgt_armor_size = torch.zeros(self.N, device=device)               # 0=small, 1=large
        self.tgt_armor_w = torch.full((self.N,), 0.135, device=device)
        self.tgt_armor_h = torch.full((self.N,), 0.125, device=device)

        # Square (40%) or Rectangular (60%) dual-radius symmetric pairs
        self.tgt_r1 = torch.full((self.N,), 0.25, device=device)
        self.tgt_r2 = torch.full((self.N,), 0.25, device=device)
        self.tgt_z1 = torch.full((self.N,), 0.14, device=device)  # armor center height above target ground
        self.tgt_z2 = torch.full((self.N,), 0.14, device=device)

        self.tgt_pos = torch.zeros((self.N, 3), device=device)    # chassis center XY + ground_z
        self.tgt_vel = torch.zeros((self.N, 3), device=device)
        self.tgt_vel_cmd = torch.zeros((self.N, 2), device=device)
        self.tgt_vel_change_t = torch.zeros(self.N, device=device)
        self.tgt_v_max = torch.full((self.N,), 3.0, device=device)
        self.tgt_a_max = torch.full((self.N,), 3.0, device=device)

        self.tgt_yaw = torch.zeros(self.N, device=device)
        self.tgt_yaw_vel = torch.zeros(self.N, device=device)
        self.tgt_spin_w0 = torch.zeros(self.N, device=device)
        self.tgt_spin_amp = torch.zeros(self.N, device=device)
        self.tgt_spin_freq = torch.zeros(self.N, device=device)
        self.tgt_spin_phase = torch.zeros(self.N, device=device)

        self.sim_time = torch.zeros(self.N, device=device)
        self.min_dist = 0.5
        self.max_dist = 8.0

    def reset(
        self,
        env_ids: torch.Tensor,
        ego_modes: torch.Tensor,
        tgt_modes: torch.Tensor,
        dist_range: tuple[float, float] = (0.5, 8.0),
        ego_v_max: float = 2.5,
        ego_w_max: float = 12.0,
        tgt_v_max: float = 3.0,
        tgt_w_max: float = 12.0,
        dist_far_frac: float = 0.0,
        dist_far_range: tuple[float, float] = (5.5, 8.0),
    ) -> None:
        n = env_ids.numel()
        dev = self.device
        self.sim_time[env_ids] = 0.0
        self.ego_mode[env_ids] = ego_modes
        self.tgt_mode[env_ids] = tgt_modes

        # --- 1. Procedural Flat (0mm) & Highland (200~400mm) Terrain ---
        u_terr = torch.rand(n, device=dev)
        h_ego = 0.20 + 0.20 * torch.rand(n, device=dev)
        h_tgt = 0.20 + 0.20 * torch.rand(n, device=dev)
        # 35% flat-flat, 25% high-low, 25% low-high, 15% high-high
        ego_z = torch.where((u_terr >= 0.35) & (u_terr < 0.60), h_ego,
                torch.where(u_terr >= 0.85, h_ego, torch.zeros(n, device=dev)))
        tgt_z = torch.where((u_terr >= 0.60) & (u_terr < 0.85), h_tgt,
                torch.where(u_terr >= 0.85, h_tgt, torch.zeros(n, device=dev)))
        self.ego_ground_z[env_ids] = ego_z
        self.tgt_ground_z[env_ids] = tgt_z

        # Occasional mild ramp/unevenness tilt (self-fitted)
        on_slope = (torch.rand(n, device=dev) < 0.15).float()
        self.ego_ramp_pitch[env_ids] = on_slope * (2.0 * torch.rand(n, device=dev) - 1.0) * math.radians(8.0)
        self.ego_ramp_roll[env_ids] = on_slope * (2.0 * torch.rand(n, device=dev) - 1.0) * math.radians(5.0)
        self.ego_pitch_tilt[env_ids] = self.ego_ramp_pitch[env_ids]
        self.ego_pitch_tilt_vel[env_ids] = 0.0
        self.ego_roll_tilt[env_ids] = self.ego_ramp_roll[env_ids]

        # --- 2. Enemy Vehicle Class & Square/Rectangular Dual-Radius Geometry ---
        u_cls = torch.rand(n, device=dev)
        # 50% Infantry (0), 30% Sentry (1), 20% Hero (2)
        cls = torch.where(u_cls < 0.50, torch.zeros(n, dtype=torch.long, device=dev),
              torch.where(u_cls < 0.80, torch.ones(n, dtype=torch.long, device=dev),
                          torch.full((n,), 2, dtype=torch.long, device=dev)))
        self.tgt_class[env_ids] = cls
        is_hero = (cls == 2)
        self.tgt_armor_size[env_ids] = is_hero.float()
        self.tgt_armor_w[env_ids] = torch.where(is_hero, 0.230, 0.135)
        self.tgt_armor_h[env_ids] = torch.where(is_hero, 0.127, 0.125)

        # Class-specific base radius ranges
        r_lo = torch.where(cls == 0, 0.18, torch.where(cls == 1, 0.20, 0.24))
        r_hi = torch.where(cls == 0, 0.32, torch.where(cls == 1, 0.34, 0.40))
        r1 = r_lo + (r_hi - r_lo) * torch.rand(n, device=dev)
        # 40% square (r1 == r2), 60% rectangular (r1 != r2, aspect ratio up to 1.55)
        is_rect = torch.rand(n, device=dev) < 0.60
        aspect = 1.0 + 0.55 * torch.rand(n, device=dev)
        flip_dir = (torch.rand(n, device=dev) < 0.5).float()
        r2_cand = torch.where(flip_dir > 0.5, r1 * aspect, r1 / aspect)
        r2 = torch.where(is_rect, torch.clamp(r2_cand, r_lo, r_hi), r1)
        self.tgt_r1[env_ids] = r1
        self.tgt_r2[env_ids] = r2

        # Armor center height above target ground (typical RM: infantry/sentry ~0.12-0.19m, hero ~0.17-0.24m)
        # Real2Sim v2.4: higher dual-height frequency (70%) and wider dz_max (up to 11cm) so GRU
        # learns to memorize alternating high/low plate heights even under ~10% dual-plate visibility.
        z_base = torch.where(is_hero, 0.18 + 0.06 * torch.rand(n, device=dev), 0.13 + 0.06 * torch.rand(n, device=dev))
        dz_max = torch.where(is_hero, 0.12, 0.11)
        has_dz = (torch.rand(n, device=dev) < 0.70).float()
        dz = has_dz * (2.0 * torch.rand(n, device=dev) - 1.0) * dz_max
        self.tgt_z1[env_ids] = z_base
        self.tgt_z2[env_ids] = torch.clamp(z_base + dz, min=0.09)

        # --- 3. Initial Positions (Distance 0.5m ~ 8.0m, random azimuth 360 deg) ---
        self.ego_pos[env_ids, 0] = 0.0
        self.ego_pos[env_ids, 1] = 0.0
        self.ego_pos[env_ids, 2] = ego_z
        self.ego_vel[env_ids] = 0.0
        self.ego_acc[env_ids] = 0.0
        self.ego_yaw[env_ids] = (2.0 * torch.rand(n, device=dev) - 1.0) * math.pi
        self.ego_yaw_vel[env_ids] = 0.0

        # Sample distance with log-uniform / uniform mixture so close-range (0.5-2m) gets ample coverage
        d_lo, d_hi = dist_range
        # Ensure high-to-low with Option A (-9.5 deg soft limit) doesn't spawn completely un-aimable targets below hard limit!
        # Wait: if ego_z - tgt_z is positive (high-to-low), vertical drop dz_rel = (ego_z + 0.2876) - (tgt_z + z_base)
        # At d=0.5m, dz_rel=0.55m -> -47 deg (physically outside -10 deg pitch limit).
        # Still sample full [d_lo, d_hi] when flat/low-to-high, and ensure feasible min distance for high-to-low
        # (or let curriculum train on feasible high-to-low distances >= ~1.8m when dz > 0.35m while still testing 0.5m flat!)
        dz_view = (ego_z + self.ego_pitch_height) - (tgt_z + z_base)
        # Minimum distance where target isn't hopelessly beyond the robot's pitch depression limit
        d_min_eff = torch.clamp(
            dz_view / math.tan(math.radians(self.max_depress_sample_deg)),
            min=d_lo,
            max=min(3.8, d_hi - 0.5),
        )
        u_d = torch.rand(n, device=dev)
        # 50% log-uniform (rich near-range), 50% uniform (rich far-range up to 8m)
        log_d = torch.exp(torch.log(d_min_eff) + u_d * (math.log(d_hi) - torch.log(d_min_eff)))
        lin_d = d_min_eff + u_d * (d_hi - d_min_eff)
        dist = torch.where(torch.rand(n, device=dev) < 0.5, log_d, lin_d)
        if dist_far_frac > 0.0:
            far_mask = torch.rand(n, device=dev) < float(dist_far_frac)
            far_lo, far_hi = float(dist_far_range[0]), float(dist_far_range[1])
            far_d = far_lo + torch.rand(n, device=dev) * (far_hi - far_lo)
            dist = torch.where(far_mask, far_d, dist)

        azim = (2.0 * torch.rand(n, device=dev) - 1.0) * math.pi
        self.tgt_pos[env_ids, 0] = dist * torch.cos(azim)
        self.tgt_pos[env_ids, 1] = dist * torch.sin(azim)
        self.tgt_pos[env_ids, 2] = tgt_z
        self.tgt_yaw[env_ids] = (2.0 * torch.rand(n, device=dev) - 1.0) * math.pi
        self.tgt_vel[env_ids] = 0.0

        # --- 4. Ego Spin & Translation Profiles ---
        ego_has_spin = (ego_modes == 1) | (ego_modes == 3)
        ego_has_move = (ego_modes == 2) | (ego_modes == 3)

        w_sign_e = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)
        # 50% sinusoidal variable-speed spin when spinning; keep |w0|+amp <= ego_w_max so no clipping distortion
        is_sin_e = ego_has_spin & (torch.rand(n, device=dev) < 0.50)
        amp_e = torch.where(is_sin_e, 1.0 + 3.5 * torch.rand(n, device=dev), torch.zeros(n, device=dev))
        w0_e_max = torch.clamp(ego_w_max - amp_e, min=0.0)
        w0_e = w_sign_e * (torch.rand(n, device=dev) * w0_e_max)
        freq_e = 0.3 + 1.1 * torch.rand(n, device=dev)
        self.ego_spin_w0[env_ids] = torch.where(ego_has_spin, w0_e, torch.zeros(n, device=dev))
        self.ego_spin_amp[env_ids] = amp_e
        self.ego_spin_freq[env_ids] = freq_e
        self.ego_spin_phase[env_ids] = 2.0 * math.pi * torch.rand(n, device=dev)
        # Start some episodes already spinning, some ramping up from 0 (0.5s ramp test!)
        start_at_speed = (torch.rand(n, device=dev) < 0.65).float()
        w_init_e = torch.clamp(self.ego_spin_w0[env_ids] + amp_e * torch.sin(self.ego_spin_phase[env_ids]), -ego_w_max, ego_w_max)
        self.ego_yaw_vel[env_ids] = torch.where(ego_has_spin, start_at_speed * w_init_e, torch.zeros(n, device=dev))

        v_dir_e = 2.0 * math.pi * torch.rand(n, device=dev)
        v_mag_e = torch.where(ego_has_move, torch.rand(n, device=dev) * ego_v_max, torch.zeros(n, device=dev))
        self.ego_vel_cmd[env_ids, 0] = v_mag_e * torch.cos(v_dir_e)
        self.ego_vel_cmd[env_ids, 1] = v_mag_e * torch.sin(v_dir_e)
        self.ego_vel[env_ids, :2] = self.ego_vel_cmd[env_ids] * (torch.rand(n, 1, device=dev) < 0.5).float()
        self.ego_vel_change_t[env_ids] = 0.8 + 1.8 * torch.rand(n, device=dev)

        # --- 5. Target Spin & Translation Profiles ---
        tgt_has_spin = (tgt_modes == 1) | (tgt_modes == 3)
        tgt_has_move = (tgt_modes == 2) | (tgt_modes == 3)

        # Hero slightly slower max spin/vel on average, but still covers full range
        w_sign_t = torch.where(torch.rand(n, device=dev) < 0.5, 1.0, -1.0)
        is_sin_t = tgt_has_spin & (torch.rand(n, device=dev) < 0.50)
        amp_t = torch.where(is_sin_t, 1.0 + 4.0 * torch.rand(n, device=dev), torch.zeros(n, device=dev))
        # Ensure |w0| + amp <= tgt_w_max so predict_armors_at() analytical sine integral matches step() 100%!
        w0_t_max = torch.clamp(tgt_w_max - amp_t, min=0.0)
        w0_t = w_sign_t * (torch.rand(n, device=dev) * w0_t_max)
        freq_t = 0.3 + 1.2 * torch.rand(n, device=dev)
        self.tgt_spin_w0[env_ids] = torch.where(tgt_has_spin, w0_t, torch.zeros(n, device=dev))
        self.tgt_spin_amp[env_ids] = amp_t
        self.tgt_spin_freq[env_ids] = freq_t
        self.tgt_spin_phase[env_ids] = 2.0 * math.pi * torch.rand(n, device=dev)
        self.tgt_yaw_vel[env_ids] = torch.where(
            tgt_has_spin,
            torch.clamp(w0_t + amp_t * torch.sin(self.tgt_spin_phase[env_ids]), -tgt_w_max, tgt_w_max),
            torch.zeros(n, device=dev),
        )

        self.tgt_v_max[env_ids] = tgt_v_max
        v_dir_t = 2.0 * math.pi * torch.rand(n, device=dev)
        v_mag_t = torch.where(tgt_has_move, torch.rand(n, device=dev) * tgt_v_max, torch.zeros(n, device=dev))
        self.tgt_vel_cmd[env_ids, 0] = v_mag_t * torch.cos(v_dir_t)
        self.tgt_vel_cmd[env_ids, 1] = v_mag_t * torch.sin(v_dir_t)
        self.tgt_vel[env_ids, :2] = self.tgt_vel_cmd[env_ids] * (torch.rand(n, 1, device=dev) < 0.7).float()
        self.tgt_vel_change_t[env_ids] = 0.8 + 2.0 * torch.rand(n, device=dev)

    def step(self, dt: float) -> None:
        """Advance ego and target kinematics by dt (0.01 s)."""
        self.sim_time += dt
        dev = self.device

        # --- 1. Ego Spin (with 0.5s ramp -> alpha_max = 24 rad/s^2 & sinusoidal variable spin) ---
        ego_has_spin = (self.ego_mode == 1) | (self.ego_mode == 3)
        w_cmd_e = torch.where(
            ego_has_spin,
            torch.clamp(
                self.ego_spin_w0 + self.ego_spin_amp * torch.sin(2.0 * math.pi * self.ego_spin_freq * self.sim_time + self.ego_spin_phase),
                -self.ego_w_max,
                self.ego_w_max,
            ),
            torch.zeros(self.N, device=dev),
        )
        dw_e = torch.clamp(w_cmd_e - self.ego_yaw_vel, -self.ego_alpha_max * dt, self.ego_alpha_max * dt)
        self.ego_yaw_vel = self.ego_yaw_vel + dw_e
        self.ego_yaw = wrap_angle(self.ego_yaw + self.ego_yaw_vel * dt)

        # --- 2. Ego Omni-Wheel Horizontal Translation (v_max=2.5 m/s, a_max=2.0 m/s^2) ---
        ego_has_move = (self.ego_mode == 2) | (self.ego_mode == 3)
        self.ego_vel_change_t -= dt
        need_new_e = ego_has_move & (self.ego_vel_change_t <= 0.0)
        if need_new_e.any():
            idx = need_new_e.nonzero(as_tuple=False).squeeze(-1)
            ang = 2.0 * math.pi * torch.rand(idx.numel(), device=dev)
            mag = torch.rand(idx.numel(), device=dev) * self.ego_v_max
            # Occasionally command a brief stop (20%) to test braking accel pulses
            mag = mag * (torch.rand(idx.numel(), device=dev) > 0.20).float()
            self.ego_vel_cmd[idx, 0] = mag * torch.cos(ang)
            self.ego_vel_cmd[idx, 1] = mag * torch.sin(ang)
            self.ego_vel_change_t[idx] = 0.8 + 1.8 * torch.rand(idx.numel(), device=dev)

        dv_e = self.ego_vel_cmd - self.ego_vel[:, :2]
        dv_norm_e = torch.clamp(torch.linalg.norm(dv_e, dim=-1, keepdim=True), min=1e-6)
        max_dv_e = self.ego_a_max * dt
        step_dv_e = dv_e * torch.clamp(max_dv_e / dv_norm_e, max=1.0)
        self.ego_acc[:, :2] = step_dv_e / dt
        self.ego_acc[:, 2] = 0.0
        self.ego_vel[:, :2] = self.ego_vel[:, :2] + step_dv_e
        self.ego_pos[:, :2] = self.ego_pos[:, :2] + self.ego_vel[:, :2] * dt

        # Self-fitted chassis tilt: acceleration squat (~2 deg at 2 m/s^2) + omni roller micro-bump
        # Project horizontal accel along current chassis yaw for squat
        cy, sy = torch.cos(self.ego_yaw), torch.sin(self.ego_yaw)
        a_fwd = self.ego_acc[:, 0] * cy + self.ego_acc[:, 1] * sy
        a_lat = -self.ego_acc[:, 0] * sy + self.ego_acc[:, 1] * cy
        target_pitch_tilt = self.ego_ramp_pitch + 0.018 * a_fwd  # ~2.0 deg at 2 m/s^2
        target_roll_tilt = self.ego_ramp_roll - 0.015 * a_lat
        prev_tilt = self.ego_pitch_tilt.clone()
        self.ego_pitch_tilt = self.ego_pitch_tilt + (target_pitch_tilt - self.ego_pitch_tilt) * min(1.0, 12.0 * dt)
        self.ego_pitch_tilt_vel = (self.ego_pitch_tilt - prev_tilt) / dt
        self.ego_roll_tilt = self.ego_roll_tilt + (target_roll_tilt - self.ego_roll_tilt) * min(1.0, 12.0 * dt)

        # --- 3. Target Spin (constant or sinusoidal variable-speed) ---
        tgt_has_spin = (self.tgt_mode == 1) | (self.tgt_mode == 3)
        self.tgt_yaw_vel = torch.where(
            tgt_has_spin,
            torch.clamp(
                self.tgt_spin_w0 + self.tgt_spin_amp * torch.sin(2.0 * math.pi * self.tgt_spin_freq * self.sim_time + self.tgt_spin_phase),
                -12.0,
                12.0,
            ),
            torch.zeros(self.N, device=dev),
        )
        self.tgt_yaw = wrap_angle(self.tgt_yaw + self.tgt_yaw_vel * dt)

        # --- 4. Target Horizontal Translation (keep distance within [0.5m, 8.0m]) ---
        tgt_has_move = (self.tgt_mode == 2) | (self.tgt_mode == 3)
        self.tgt_vel_change_t -= dt
        rel_xy = self.tgt_pos[:, :2] - self.ego_pos[:, :2]
        dist_xy = torch.clamp(torch.linalg.norm(rel_xy, dim=-1), min=1e-4)
        too_close = dist_xy < 0.65
        too_far = dist_xy > 7.75
        need_new_t = tgt_has_move & ((self.tgt_vel_change_t <= 0.0) | too_close | too_far)
        if need_new_t.any():
            idx = need_new_t.nonzero(as_tuple=False).squeeze(-1)
            ang = 2.0 * math.pi * torch.rand(idx.numel(), device=dev)
            mag = torch.rand(idx.numel(), device=dev) * self.tgt_v_max[idx]
            vx = mag * torch.cos(ang)
            vy = mag * torch.sin(ang)
            # Soft boundary reflection to stay inside 0.5m ~ 8.0m range
            dir_out = rel_xy[idx] / dist_xy[idx].unsqueeze(-1)
            close_m = too_close[idx]
            far_m = too_far[idx]
            vx = torch.where(close_m, dir_out[:, 0] * 1.5, torch.where(far_m, -dir_out[:, 0] * 1.5, vx))
            vy = torch.where(close_m, dir_out[:, 1] * 1.5, torch.where(far_m, -dir_out[:, 1] * 1.5, vy))
            self.tgt_vel_cmd[idx, 0] = vx
            self.tgt_vel_cmd[idx, 1] = vy
            self.tgt_vel_change_t[idx] = 0.8 + 2.0 * torch.rand(idx.numel(), device=dev)

        dv_t = self.tgt_vel_cmd - self.tgt_vel[:, :2]
        dv_norm_t = torch.clamp(torch.linalg.norm(dv_t, dim=-1, keepdim=True), min=1e-6)
        max_dv_t = self.tgt_a_max.unsqueeze(-1) * dt
        step_dv_t = dv_t * torch.clamp(max_dv_t / dv_norm_t, max=1.0)
        self.tgt_vel[:, :2] = self.tgt_vel[:, :2] + step_dv_t
        self.tgt_pos[:, :2] = self.tgt_pos[:, :2] + self.tgt_vel[:, :2] * dt

        # Hard clamp separation to [0.5, 8.0]m in case both cars charge straight at each other
        rel_xy_new = self.tgt_pos[:, :2] - self.ego_pos[:, :2]
        dist_new = torch.clamp(torch.linalg.norm(rel_xy_new, dim=-1, keepdim=True), min=1e-4)
        dist_clamped = torch.clamp(dist_new, min=self.min_dist, max=self.max_dist)
        self.tgt_pos[:, :2] = self.ego_pos[:, :2] + rel_xy_new * (dist_clamped / dist_new)

    def get_ego_pitch_pivot_world(self) -> torch.Tensor:
        """World 3D position of the gimbal pitch pivot [N, 3]."""
        p = self.ego_pos.clone()
        p[:, 2] = p[:, 2] + self.ego_pitch_height
        return p

    def predict_armors_at(self, dt_future: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute exact world positions [N, 4, 3], outward normals [N, 4, 3], and yaw angles [N, 4]
        of all 4 symmetric armor plates (r1, z1 for k=0,2; r2, z2 for k=1,3) at t + dt_future.
        dt_future: [N] or [N, 4] or scalar tensor.
        Uses exact analytical integral of sinusoidal variable-speed spin!
        """
        if dt_future.ndim == 1:
            dt_f = dt_future.unsqueeze(-1)  # [N, 1]
        else:
            dt_f = dt_future  # [N, 4]

        # Exact linear displacement over dt_f
        # center_future: [N, 4, 3] (or broadcastable)
        c_pos = self.tgt_pos.unsqueeze(1) + self.tgt_vel.unsqueeze(1) * dt_f.unsqueeze(-1)

        # Exact integral of w(tau) = w0 + A * sin(2*pi*f*tau + phi) from t to t + dt_f
        tgt_has_spin = ((self.tgt_mode == 1) | (self.tgt_mode == 3)).float().unsqueeze(-1)
        omega_f = 2.0 * math.pi * self.tgt_spin_freq.unsqueeze(-1)  # [N, 1]
        t0 = self.sim_time.unsqueeze(-1)
        phi = self.tgt_spin_phase.unsqueeze(-1)
        amp = self.tgt_spin_amp.unsqueeze(-1)
        w0 = self.tgt_spin_w0.unsqueeze(-1)

        sin_int = (amp / torch.clamp(omega_f, min=1e-4)) * (
            torch.cos(omega_f * t0 + phi) - torch.cos(omega_f * (t0 + dt_f) + phi)
        )
        d_yaw = tgt_has_spin * (w0 * dt_f + sin_int)
        base_yaw = self.tgt_yaw.unsqueeze(-1) + d_yaw  # [N, 1] or [N, 4]

        # 4 plates at phases k * pi/2
        offsets = torch.tensor([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], device=self.device).unsqueeze(0)
        plate_yaws = wrap_angle(base_yaw + offsets)  # [N, 4]

        r_vec = torch.stack([self.tgt_r1, self.tgt_r2, self.tgt_r1, self.tgt_r2], dim=-1)  # [N, 4]
        z_vec = torch.stack([self.tgt_z1, self.tgt_z2, self.tgt_z1, self.tgt_z2], dim=-1)  # [N, 4]

        cx, cy = torch.cos(plate_yaws), torch.sin(plate_yaws)
        px = c_pos[..., 0] + r_vec * cx
        py = c_pos[..., 1] + r_vec * cy
        pz = c_pos[..., 2] + z_vec

        armor_pos = torch.stack([px, py, pz], dim=-1)  # [N, 4, 3]
        armor_norm = torch.stack([cx, cy, torch.zeros_like(cx)], dim=-1)  # [N, 4, 3]
        return armor_pos, armor_norm, plate_yaws
