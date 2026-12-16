"""
3D Air-Drag Ballistic Solver & Instant Virtual Shot Hit Evaluator (PyTorch GPU).

Models:
  - 17mm projectile per-shot random speed in [24.0, 25.0] m/s
  - Gravity (g = 9.81 m/s^2) + quadratic air drag (a_drag = -k_d * ||v|| * v)
  - Shooter ego-velocity inheritance (v_bullet_world = v_curr * d_muzzle + v_ego)
  - Muzzle-to-pivot lever arm (x = +0.236 m along barrel from URDF SM01)
  - Exact 3D oriented armor-plate rectangle intersection (135x125mm small, 230x127mm large)
    across all 4 moving/spinning plates (supporting square & rectangular r1/r2 + z1/z2!)
"""
from __future__ import annotations
import math
import torch
from .math_utils import wrap_angle, dir_to_yaw_elev
from .target_arena import TargetAndEgoArena


class BallisticsEngine:
    def __init__(self, robot_cfg: dict, device: torch.device) -> None:
        self.device = device
        b = robot_cfg["ballistics"]
        self.v_min = float(b["bullet_speed_min_ms"])           # 24.0 m/s
        self.v_max = float(b["bullet_speed_max_ms"])           # 25.0 m/s
        self.k_drag_nom = float(b["air_drag_k_nominal"])       # 0.019 1/m
        self.muzzle_fwd_m = float(robot_cfg["frames_in_pitch_link"]["muzzle"]["exit_position_m"][0])  # 0.236 m
        self.g = 9.81
        lim = robot_cfg["joints"]["pitch"]["limits_std_elev_deg"]
        self.pitch_min = math.radians(float(lim["hard_min_deg"]))  # -10.0 deg
        self.pitch_max = math.radians(float(lim["hard_max_deg"]))  # +45.0 deg

    def _flight_time_and_drop(
        self,
        horiz_dist: torch.Tensor,
        v_horiz: torch.Tensor,
        k_drag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Analytical 1D air-drag flight time & vertical gravity drop approximation."""
        # Exact solution for dv/dt = -k v^2 => x(t) = (1/k) ln(1 + k v0 t) => t = (exp(k x) - 1) / (k v0)
        kx = torch.clamp(k_drag * horiz_dist, min=1e-5, max=2.0)
        tof = (torch.exp(kx) - 1.0) / torch.clamp(k_drag * torch.clamp(v_horiz, min=5.0), min=1e-4)
        drop = 0.5 * self.g * tof * tof
        return tof, drop

    def compute_optimal_lead_target(
        self,
        arena: TargetAndEgoArena,
        gimbal_yaw: torch.Tensor,
        gimbal_pitch: torch.Tensor,
        fire_delay: torch.Tensor,
        k_drag: torch.Tensor,
        v_nominal: float = 24.5,
    ) -> dict[str, torch.Tensor]:
        """
        Privileged solver (used for dense shaping reward & Critic observation).
        Evaluates all 4 enemy armor plates (with exact future sinusoidal spin & translation),
        solves iterative ballistic lead (accounting for fire_delay + ToF + drag + ego vel),
        and picks the best hittable plate (minimal angular cost + valid incidence angle).
        """
        N = gimbal_yaw.shape[0]
        pivot_now = arena.get_ego_pitch_pivot_world()  # [N, 3]
        ego_vel = arena.ego_vel                        # [N, 3]

        # Pivot position at projectile exit (t + fire_delay)
        pivot_exit = pivot_now + ego_vel * fire_delay.unsqueeze(-1)  # [N, 3]

        # Iterative fixed-point ToF solver for all 4 plates simultaneously
        tof = torch.full((N, 4), 0.12, device=self.device)
        k_d = k_drag.unsqueeze(-1)  # [N, 1]

        for _ in range(4):
            t_total = fire_delay.unsqueeze(-1) + tof  # [N, 4]
            armor_pos, armor_norm, _ = arena.predict_armors_at(t_total)  # [N, 4, 3]
            # Compensate for bullet inheriting ego_vel during flight:
            # p_armor(t+fd+tof) = p_pivot(t+fd) + L_muzzle * d_muzzle + v_muzzle_rel * tof + v_ego * tof - 0.5 g tof^2
            # Note: since the barrel starts at pivot + L * d_muzzle along the SAME ray d_muzzle,
            # the geometric elevation angle is atan2(rel_z + drop, horiz_raw), while the free-flight
            # horizontal distance after leaving the muzzle is (horiz_raw - L * cos(elev))!
            rel = armor_pos - pivot_exit.unsqueeze(1) - ego_vel.unsqueeze(1) * tof.unsqueeze(-1)
            horiz_raw = torch.clamp(torch.sqrt(rel[..., 0] ** 2 + rel[..., 1] ** 2), min=0.15)
            dz = rel[..., 2] + 0.5 * self.g * tof * tof
            elev_est = torch.atan2(dz, horiz_raw)
            horiz_flight = torch.clamp(horiz_raw - self.muzzle_fwd_m * torch.cos(elev_est), min=0.05)
            v_h = torch.clamp(v_nominal * torch.cos(elev_est), min=10.0)
            tof, drop = self._flight_time_and_drop(horiz_flight, v_h, k_d)

        # Final lead angles for all 4 plates (exact ray geometry from pivot!)
        t_total = fire_delay.unsqueeze(-1) + tof
        armor_pos, armor_norm, _ = arena.predict_armors_at(t_total)
        rel = armor_pos - pivot_exit.unsqueeze(1) - ego_vel.unsqueeze(1) * tof.unsqueeze(-1)
        horiz_raw = torch.clamp(torch.sqrt(rel[..., 0] ** 2 + rel[..., 1] ** 2), min=0.15)
        dz = rel[..., 2] + 0.5 * self.g * tof * tof

        lead_yaw = torch.atan2(rel[..., 1], rel[..., 0])       # [N, 4]
        lead_pitch = torch.atan2(dz, horiz_raw)                # [N, 4]

        # Incidence angle between incoming bullet direction and plate outward normal
        in_dir = armor_pos - pivot_exit.unsqueeze(1)
        in_dir = in_dir / torch.clamp(torch.linalg.norm(in_dir, dim=-1, keepdim=True), min=1e-6)
        # Bullet hits front of plate when dot(-in_dir, armor_norm) > cos(65 deg) ≈ 0.4226
        cos_inc = (-in_dir * armor_norm).sum(dim=-1)           # [N, 4]
        valid_face = cos_inc > math.cos(math.radians(65.0))

        # Angular error from current gimbal attitude to each plate's lead point
        dyaw = wrap_angle(lead_yaw - gimbal_yaw.unsqueeze(-1))
        dpitch = lead_pitch - gimbal_pitch.unsqueeze(-1)
        ang_err = torch.sqrt(dyaw * dyaw + dpitch * dpitch + 1e-10)

        # Score each plate: ALWAYS prefer the most face-on plate at impact time (largest cos_inc, i.e. inc <= 45 deg),
        # using only a tiny ang_err tie-breaker near the 45-deg symmetry boundary to prevent chattering!
        # (Fixes bug where large ang_err weight caused the gimbal to cling to grazing 60-deg side plates.)
        cost = -cos_inc + 0.04 * ang_err + torch.where(valid_face, 0.0, 10.0)
        best_idx = torch.argmin(cost, dim=-1)  # [N]
        ar = torch.arange(N, device=self.device)

        best_yaw = lead_yaw[ar, best_idx]
        best_pitch = torch.clamp(lead_pitch[ar, best_idx], self.pitch_min, self.pitch_max)
        best_dyaw = wrap_angle(best_yaw - gimbal_yaw)
        best_dpitch = best_pitch - gimbal_pitch
        best_ang_err = torch.sqrt(best_dyaw * best_dyaw + best_dpitch * best_dpitch + 1e-10)
        best_tof = tof[ar, best_idx]

        return {
            "lead_yaw": best_yaw,
            "lead_pitch": best_pitch,
            "dyaw": best_dyaw,
            "dpitch": best_dpitch,
            "ang_err": best_ang_err,
            "best_plate_idx": best_idx,
            "best_tof": best_tof,
            "best_cos_inc": cos_inc[ar, best_idx],
        }

    def evaluate_shot_hit(
        self,
        arena: TargetAndEgoArena,
        R_wb: torch.Tensor,
        gimbal_yaw_vel: torch.Tensor,
        gimbal_pitch_vel: torch.Tensor,
        fire_delay: torch.Tensor,
        bullet_speed: torch.Tensor,
        k_drag: torch.Tensor,
        spread_std_rad: torch.Tensor | None = None,
        n_steps: int = 24,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Exact 3D air-drag projectile simulation from current muzzle pose (with fire_delay
        extrapolation, ego velocity inheritance, and optional random barrel spread) checked
        against all 4 moving/spinning armor rectangles in 3D!

        Returns:
          is_hit: [N] bool tensor
          min_miss_m: [N] float tensor (meters)
          hit_tof: [N] float tensor (seconds from fire_delay exit to impact)
        """
        N = R_wb.shape[0]
        dev = self.device

        # Extrapolate gimbal firing direction over mechanical fire_delay (small angle approx)
        d_muzzle = R_wb[:, :, 0]  # +X axis of pitch_link [N, 3]
        yaw0, elev0 = dir_to_yaw_elev(d_muzzle)
        yaw_exit = wrap_angle(yaw0 + gimbal_yaw_vel * fire_delay)
        elev_exit = torch.clamp(elev0 + gimbal_pitch_vel * fire_delay, self.pitch_min, self.pitch_max)

        if spread_std_rad is not None:
            yaw_exit = wrap_angle(yaw_exit + torch.randn(N, device=dev) * spread_std_rad)
            elev_exit = elev_exit + torch.randn(N, device=dev) * spread_std_rad

        ce, se = torch.cos(elev_exit), torch.sin(elev_exit)
        cy, sy = torch.cos(yaw_exit), torch.sin(yaw_exit)
        dir_exit = torch.stack([cy * ce, sy * ce, se], dim=-1)  # [N, 3]

        # Muzzle world position at exit (t + fire_delay)
        pivot_exit = arena.get_ego_pitch_pivot_world() + arena.ego_vel * fire_delay.unsqueeze(-1)
        p_bullet = pivot_exit + dir_exit * self.muzzle_fwd_m  # [N, 3]
        v_bullet = dir_exit * bullet_speed.unsqueeze(-1) + arena.ego_vel  # [N, 3]

        # Estimate max flight time needed to pass enemy chassis (+ margin)
        dist_now = torch.linalg.norm(arena.tgt_pos[:, :2] - pivot_exit[:, :2], dim=-1)
        t_max = torch.clamp((dist_now + 1.2) / 20.0, min=0.05, max=0.55)  # [N]
        dt_b = t_max / float(n_steps)  # [N]

        half_w = 0.5 * arena.tgt_armor_w.unsqueeze(-1)  # [N, 1]
        half_h = 0.5 * arena.tgt_armor_h.unsqueeze(-1)  # [N, 1]
        # Account for 17mm bullet physical radius (8.5mm) grazing edge slightly
        r_bullet = 0.0085

        is_hit = torch.zeros(N, dtype=torch.bool, device=dev)
        min_miss = torch.full((N,), 10.0, device=dev)
        hit_tof = t_max.clone()
        t_cur = torch.zeros(N, device=dev)
        g_vec = torch.tensor([0.0, 0.0, -self.g], device=dev).unsqueeze(0)

        for _ in range(n_steps):
            p_prev = p_bullet
            t_prev = t_cur

            # RK2 midpoint integration for gravity + quadratic air drag
            speed1 = torch.linalg.norm(v_bullet, dim=-1, keepdim=True)
            a1 = g_vec - k_drag.unsqueeze(-1) * speed1 * v_bullet
            v_mid = v_bullet + 0.5 * a1 * dt_b.unsqueeze(-1)
            speed2 = torch.linalg.norm(v_mid, dim=-1, keepdim=True)
            a2 = g_vec - k_drag.unsqueeze(-1) * speed2 * v_mid

            p_next = p_prev + v_mid * dt_b.unsqueeze(-1)
            v_bullet = v_bullet + a2 * dt_b.unsqueeze(-1)
            t_next = t_prev + dt_b

            # Evaluate enemy 4 armor planes at midpoint time t_mid = fire_delay + 0.5*(t_prev + t_next)
            t_mid_total = fire_delay + 0.5 * (t_prev + t_next)
            armor_pos, armor_norm, _ = arena.predict_armors_at(t_mid_total)  # [N, 4, 3]

            # Plane signed distances at p_prev and p_next: s = dot(p - armor_pos, armor_norm)
            s_prev = ((p_prev.unsqueeze(1) - armor_pos) * armor_norm).sum(dim=-1)  # [N, 4]
            s_next = ((p_next.unsqueeze(1) - armor_pos) * armor_norm).sum(dim=-1)  # [N, 4]

            # Front-to-back crossing: s_prev >= 0 and s_next <= 0 (bullet enters front face!)
            crossed = (s_prev >= -0.005) & (s_next <= 0.005) & ((s_prev - s_next) > 1e-5)
            alpha = torch.clamp(s_prev / torch.clamp(s_prev - s_next, min=1e-6), 0.0, 1.0)
            p_int = p_prev.unsqueeze(1) + alpha.unsqueeze(-1) * (p_next - p_prev).unsqueeze(1)  # [N, 4, 3]

            # Local coordinates on armor plate rectangle:
            # Plate tangent (horizontal): t_hat = [-ny, nx, 0], vertical: z_hat = [0, 0, 1]
            rel_int = p_int - armor_pos  # [N, 4, 3]
            tx = -armor_norm[..., 1]
            ty = armor_norm[..., 0]
            local_u = rel_int[..., 0] * tx + rel_int[..., 1] * ty  # horizontal offset [N, 4]
            local_v = rel_int[..., 2]                              # vertical offset [N, 4]

            # Check valid incidence angle (< 65 deg)
            seg_dir = (p_next - p_prev) / torch.clamp(torch.linalg.norm(p_next - p_prev, dim=-1, keepdim=True), min=1e-6)
            cos_inc = (-seg_dir.unsqueeze(1) * armor_norm).sum(dim=-1)
            valid_inc = cos_inc > math.cos(math.radians(65.0))

            # Distance outside rectangle (0 if inside)
            du = torch.clamp(local_u.abs() - (half_w + r_bullet), min=0.0)
            dv = torch.clamp(local_v.abs() - (half_h + r_bullet), min=0.0)
            rect_miss = torch.sqrt(du * du + dv * dv + 1e-12)

            hit_now = crossed & valid_inc & (local_u.abs() <= half_w + r_bullet) & (local_v.abs() <= half_h + r_bullet)
            any_hit_now = hit_now.any(dim=-1) & (~is_hit)

            # Update hit & min miss distance
            t_hit_est = t_prev + alpha.mean(dim=-1) * dt_b
            hit_tof = torch.where(any_hit_now, t_hit_est, hit_tof)
            is_hit = is_hit | any_hit_now

            # Track closest approach to front-facing armor plates
            face_miss = torch.where(crossed & valid_inc, rect_miss, torch.full_like(rect_miss, 10.0))
            step_min_miss = face_miss.min(dim=-1).values
            min_miss = torch.minimum(min_miss, step_min_miss)

            p_bullet = p_next
            t_cur = t_next

        return is_hit, min_miss, hit_tof
