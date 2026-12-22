"""
Hikrobot MV-CS016-10UC + 6mm Lens Virtual Vision & PnP Degradation Pipeline.

Faithfully reproduces real RM perception Sim2Real artifacts:
  1. Exact URDF camera extrinsics relative to pitch pivot (+ DR extrinsic rotation/pos perturbation)
  2. CS016 + 6mm nominal intrinsics (fx=fy=1739.13 px, cx=720, cy=540, 1440x1080) + DR focal/principal
  3. Visibility culling (FOV + incidence angle < 65~74 deg)
  4. Strict "most frontal (max cos_inc) visible armor" Top-2 selection rule
  5. Distance & relative angular-velocity dependent corner pixel jitter (motion blur)
  6. Realistic PnP degradation: quadratic depth error (sigma_z ~ d^2) + large-angle PnP yaw mirror flip!
  7. Asynchronous un-synced variable camera FPS (45~120 Hz) + vision delay ring buffer (10~40 ms) + dropout (0~8%)
"""
from __future__ import annotations
import math
import torch
from .math_utils import rotmat_to_6d, small_angle_rotmat
from .target_arena import TargetAndEgoArena


class VirtualVisionPipeline:
    def __init__(
        self,
        num_envs: int,
        robot_cfg: dict,
        dr_cfg: dict,
        control_dt: float,
        device: torch.device,
    ) -> None:
        self.N = num_envs
        self.device = device
        self.dr_cfg = dr_cfg
        self.dt = control_dt

        cam = robot_cfg["camera_intrinsics"]
        self.W = float(cam["width_px"])           # 1440.0
        self.H = float(cam["height_px"])          # 1080.0
        self.fx_nom = float(cam["fx_nominal_px"]) # 1739.13
        self.fy_nom = float(cam["fy_nominal_px"]) # 1739.13
        self.cx_nom = float(cam["cx_nominal_px"]) # 720.0
        self.cy_nom = float(cam["cy_nominal_px"]) # 540.0

        # Camera optical center in pich_link frame (relative to yaw/pitch pivot y=0.035)
        cam_p = robot_cfg["frames_in_pitch_link"]["camera"]["optical_center_approx_m"]
        self.cam_offset_nom = torch.tensor(
            [cam_p[0], cam_p[1] - 0.0350, cam_p[2]], dtype=torch.float32, device=device
        )  # [+0.1650, -0.0524, -0.0097] m

        # Per-env DR optical & extrinsic parameters
        self.fx = torch.full((self.N,), self.fx_nom, device=device)
        self.fy = torch.full((self.N,), self.fy_nom, device=device)
        self.cx = torch.full((self.N,), self.cx_nom, device=device)
        self.cy = torch.full((self.N,), self.cy_nom, device=device)
        self.R_cam_err = torch.eye(3, device=device).unsqueeze(0).repeat(self.N, 1, 1)
        self.t_cam_err = torch.zeros((self.N, 3), device=device)
        self.corner_noise_base = torch.full((self.N,), 1.0, device=device)
        self.corner_omega_gain = float(dr_cfg.get("corner_noise_omega_gain", 0.45))
        self.pnp_flip_angle = math.radians(float(dr_cfg.get("pnp_flip_angle_deg", 48.0)))
        self.pnp_flip_prob_max = float(dr_cfg.get("pnp_flip_prob_max", 0.28))
        self.vis_cos_thresh = torch.full((self.N,), math.cos(math.radians(70.0)), device=device)
        self.dropout_prob = torch.full((self.N,), 0.03, device=device)
        # Real2Sim v2.3: oblique single-plate IPPE PnP normal distortion + low dual-plate visibility DR
        self.pnp_oblique_yaw_scale = torch.ones((self.N,), device=device)
        self.pnp_oblique_asym_rad = torch.zeros((self.N,), device=device)
        self.pnp_secondary_drop_prob = torch.zeros((self.N,), device=device)

        # Asynchronous camera FPS & delay ring buffer (max 6 steps = 60 ms)
        self.buf_len = 6
        # Tri-Plate Packet (Top-3 most frontal visible same-ID plates):
        #   Plate k: [corners(8), pnp_pos(3), pnp_rot6d(6), valid(1)] = 18 floats
        self.pkt_dim = 54
        self.delay_buf = torch.zeros((self.N, self.buf_len, self.pkt_dim), device=device)
        self.buf_ptr = 0

        self.vis_delay_steps = torch.full((self.N,), 2, dtype=torch.long, device=device)
        self.vis_age_subframe_jitter_s = float(dr_cfg.get("vision_age_subframe_jitter_ms", 0.0) or 0.0) * 0.001
        self.cam_period_s = torch.full((self.N,), 1.0 / 60.0, device=device)
        self.cam_accum_s = torch.zeros(self.N, device=device)

        # Latched latest received packet at RL 100Hz thread
        self.latched_pkt = torch.zeros((self.N, self.pkt_dim), device=device)
        self.vision_age_s = torch.zeros(self.N, device=device)
        self.is_new_frame = torch.zeros(self.N, device=device)

        # Privileged debug: whether enemy center is inside FOV + selected Top-3 plate indices
        self.center_in_fov = torch.ones(self.N, dtype=torch.bool, device=device)
        self.selected_plate_idx = torch.zeros(self.N, dtype=torch.long, device=device)
        self.selected_plate2_idx = torch.zeros(self.N, dtype=torch.long, device=device)
        self.selected_plate3_idx = torch.zeros(self.N, dtype=torch.long, device=device)
        self.has_plate2 = torch.zeros(self.N, dtype=torch.bool, device=device)
        self.has_plate3 = torch.zeros(self.N, dtype=torch.bool, device=device)

    def _rand_range(self, env_ids: torch.Tensor, lo_hi: list[float], dr_scale: float, mid: float | None = None) -> torch.Tensor:
        n = env_ids.numel()
        lo, hi = float(lo_hi[0]), float(lo_hi[1])
        center = 0.5 * (lo + hi) if mid is None else mid
        half = 0.5 * (hi - lo) * dr_scale
        return center + (2.0 * torch.rand(n, device=self.device) - 1.0) * half

    def reset(self, env_ids: torch.Tensor, dr_scale: float = 1.0) -> None:
        n = env_ids.numel()
        dev = self.device
        dr = self.dr_cfg

        self.delay_buf[env_ids] = 0.0
        self.latched_pkt[env_ids] = 0.0
        self.vision_age_s[env_ids] = 0.0
        self.is_new_frame[env_ids] = 0.0
        self.center_in_fov[env_ids] = True

        if dr.get("enabled", True) and dr_scale > 0.0:
            f_scale = self._rand_range(env_ids, dr["focal_scale"], dr_scale, mid=1.0)
            self.fx[env_ids] = self.fx_nom * f_scale
            self.fy[env_ids] = self.fy_nom * f_scale
            self.cx[env_ids] = self.cx_nom + self._rand_range(env_ids, dr["principal_offset_px"], dr_scale, mid=0.0)
            self.cy[env_ids] = self.cy_nom + self._rand_range(env_ids, dr["principal_offset_px"], dr_scale, mid=0.0)

            rot_deg = dr["extrinsic_rot_err_deg"]
            rx = torch.deg2rad(self._rand_range(env_ids, rot_deg, dr_scale, mid=0.0))
            ry = torch.deg2rad(self._rand_range(env_ids, rot_deg, dr_scale, mid=0.0))
            rz = torch.deg2rad(self._rand_range(env_ids, rot_deg, dr_scale, mid=0.0))
            self.R_cam_err[env_ids] = small_angle_rotmat(rx, ry, rz)

            pos_m = dr["extrinsic_pos_err_m"]
            self.t_cam_err[env_ids, 0] = self._rand_range(env_ids, pos_m, dr_scale, mid=0.0)
            self.t_cam_err[env_ids, 1] = self._rand_range(env_ids, pos_m, dr_scale, mid=0.0)
            self.t_cam_err[env_ids, 2] = self._rand_range(env_ids, pos_m, dr_scale, mid=0.0)

            self.corner_noise_base[env_ids] = self._rand_range(env_ids, dr["corner_noise_base_px"], dr_scale)
            vis_ang_deg = self._rand_range(env_ids, dr["visible_angle_limit_deg"], dr_scale)
            self.vis_cos_thresh[env_ids] = torch.cos(torch.deg2rad(vis_ang_deg))
            self.dropout_prob[env_ids] = self._rand_range(env_ids, dr["vision_dropout_prob"], dr_scale, mid=0.0).abs()
            if "pnp_oblique_yaw_scale" in dr:
                self.pnp_oblique_yaw_scale[env_ids] = self._rand_range(
                    env_ids, dr["pnp_oblique_yaw_scale"], dr_scale
                )
            else:
                self.pnp_oblique_yaw_scale[env_ids] = 1.0
            if "pnp_oblique_asym_rad" in dr:
                self.pnp_oblique_asym_rad[env_ids] = self._rand_range(
                    env_ids, dr["pnp_oblique_asym_rad"], dr_scale, mid=0.0
                )
            else:
                self.pnp_oblique_asym_rad[env_ids] = 0.0
            if "pnp_secondary_drop_prob" in dr:
                self.pnp_secondary_drop_prob[env_ids] = torch.clamp(
                    self._rand_range(env_ids, dr["pnp_secondary_drop_prob"], dr_scale),
                    min=0.0,
                    max=0.95,
                )
            else:
                self.pnp_secondary_drop_prob[env_ids] = 0.0

            fps = self._rand_range(env_ids, dr["vision_fps_range"], dr_scale)
            self.cam_period_s[env_ids] = 1.0 / torch.clamp(fps, min=30.0)
            # Random initial camera phase (un-synced!)
            self.cam_accum_s[env_ids] = torch.rand(n, device=dev) * self.cam_period_s[env_ids]

            delay_ms = self._rand_range(env_ids, dr["vision_delay_ms"], dr_scale)
            self.vis_delay_steps[env_ids] = torch.clamp(
                torch.round(delay_ms * 0.001 / self.dt).long(), min=1, max=self.buf_len - 1
            )
        else:
            self.fx[env_ids] = self.fx_nom
            self.fy[env_ids] = self.fy_nom
            self.cx[env_ids] = self.cx_nom
            self.cy[env_ids] = self.cy_nom
            self.R_cam_err[env_ids] = torch.eye(3, device=dev)
            self.t_cam_err[env_ids] = 0.0
            self.corner_noise_base[env_ids] = 0.5
            self.vis_cos_thresh[env_ids] = math.cos(math.radians(70.0))
            self.dropout_prob[env_ids] = 0.0
            self.pnp_oblique_yaw_scale[env_ids] = 1.0
            self.pnp_oblique_asym_rad[env_ids] = 0.0
            self.pnp_secondary_drop_prob[env_ids] = 0.0
            self.cam_period_s[env_ids] = 1.0 / 100.0
            self.cam_accum_s[env_ids] = 0.0
            self.vis_delay_steps[env_ids] = 1

    def observe(
        self,
        arena: TargetAndEgoArena,
        R_wb: torch.Tensor,
        omega_body: torch.Tensor,
        force_flush: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Render current optical observation (with nearest-to-center selection & PnP noise),
        push into asynchronous vision delay ring buffer, and return latched packet at 100Hz tick.
        """
        N = self.N
        dev = self.device
        ar = torch.arange(N, device=dev)

        # Camera pose in world Z-up frame (with extrinsic DR perturbation)
        R_wc = torch.bmm(R_wb, self.R_cam_err)  # [N, 3, 3], +X=optical fwd, +Y=left, +Z=up
        cam_off = self.cam_offset_nom.unsqueeze(0) + self.t_cam_err  # [N, 3]
        p_cam_w = arena.get_ego_pitch_pivot_world() + torch.bmm(R_wb, cam_off.unsqueeze(-1)).squeeze(-1)

        # Check whether enemy chassis center is inside camera FOV (for FOV shaping reward)
        c_rel_w = arena.tgt_pos - p_cam_w
        c_rel_w[:, 2] = c_rel_w[:, 2] + 0.5 * (arena.tgt_z1 + arena.tgt_z2)
        c_cam = torch.bmm(R_wc.transpose(1, 2), c_rel_w.unsqueeze(-1)).squeeze(-1)  # [N, 3]
        c_x = torch.clamp(c_cam[:, 0], min=0.05)
        # Optical image coordinates: u = cx - fx * (y_left / x_fwd), v = cy - fy * (z_up / x_fwd)
        u_c = self.cx - self.fx * (c_cam[:, 1] / c_x)
        v_c = self.cy - self.fy * (c_cam[:, 2] / c_x)
        self.center_in_fov = (c_cam[:, 0] > 0.2) & (u_c >= 0.0) & (u_c <= self.W) & (v_c >= 0.0) & (v_c <= self.H)

        # All 4 enemy armor centers & normals at current time
        zero_dt = torch.zeros(N, device=dev)
        armor_pos_w, armor_norm_w, _ = arena.predict_armors_at(zero_dt)  # [N, 4, 3]

        # Transform armor centers & normals to camera frame (+X fwd, +Y left, +Z up)
        R_cw = R_wc.transpose(1, 2)  # [N, 3, 3]
        rel_w = armor_pos_w - p_cam_w.unsqueeze(1)  # [N, 4, 3]
        armor_pos_c = torch.bmm(rel_w, R_wc)        # [N, 4, 3] (since (R_cw @ v^T)^T = v @ R_wc)
        armor_norm_c = torch.bmm(armor_norm_w, R_wc)

        # Incidence check: dot(-view_dir, armor_norm) > vis_cos_thresh
        view_dir_c = armor_pos_c / torch.clamp(torch.linalg.norm(armor_pos_c, dim=-1, keepdim=True), min=1e-6)
        cos_inc = (-view_dir_c * armor_norm_c).sum(dim=-1)  # [N, 4]

        # Project armor centers to pixels
        depth = torch.clamp(armor_pos_c[..., 0], min=0.05)
        u_a = self.cx.unsqueeze(-1) - self.fx.unsqueeze(-1) * (armor_pos_c[..., 1] / depth)
        v_a = self.cy.unsqueeze(-1) - self.fy.unsqueeze(-1) * (armor_pos_c[..., 2] / depth)

        in_fov = (
            (armor_pos_c[..., 0] > 0.25)
            & (u_a >= 10.0) & (u_a <= self.W - 10.0)
            & (v_a >= 10.0) & (v_a <= self.H - 10.0)
            & (cos_inc > self.vis_cos_thresh.unsqueeze(-1))
        )

        # Per-plate independent detection dropout (lighting/occlusion/detector miss)
        dropped_per_plate = torch.rand((N, 4), device=dev) < self.dropout_prob.unsqueeze(-1)
        det_valid = in_fov & (~dropped_per_plate)
        # Read-only diagnostics for Top-K coverage analysis (does not affect policy).
        self.last_det_valid = det_valid.detach()
        self.last_cos_inc = cos_inc.detach()

        # --- STRICT "TOP-2 MOST FRONTAL DETECTED PLATES" RULE ---
        # Slot 1 = most frontal plate (max cos_inc); Slot 2 = 2nd most frontal same-ID plate.
        # Image-center distance is only a tiny tie-breaker so the slot order stays stable
        # while the enemy spins and two plates are visible (ADR-012).
        dist_center_sq = (u_a - self.cx.unsqueeze(-1)) ** 2 + (v_a - self.cy.unsqueeze(-1)) ** 2
        score = torch.where(
            det_valid,
            -cos_inc + dist_center_sq * 1e-8,
            torch.full_like(cos_inc, 1e12),
        )
        top3_vals, top3_idx = torch.topk(score, k=3, dim=-1, largest=False, sorted=True)  # [N, 3]

        sel1_idx = top3_idx[:, 0]
        sel2_idx = top3_idx[:, 1]
        sel3_idx = top3_idx[:, 2]
        valid1_now = top3_vals[:, 0] < 1e11
        valid2_now = (top3_vals[:, 1] < 1e11) & (torch.rand(N, device=dev) >= self.pnp_secondary_drop_prob)
        valid3_now = (top3_vals[:, 2] < 1e11) & (torch.rand(N, device=dev) >= self.pnp_secondary_drop_prob)

        self.selected_plate_idx = sel1_idx
        self.selected_plate2_idx = sel2_idx
        self.selected_plate3_idx = sel3_idx
        self.has_plate2 = valid2_now
        self.has_plate3 = valid3_now

        # Helper to synthesize 18-dim [corners_norm(8), pnp_pos/8(3), pnp_rot6d(6), valid(1)] for a plate index tensor
        up_c = R_wc[:, 2, :]  # [N, 3]
        hw = 0.5 * arena.tgt_armor_w.unsqueeze(-1)  # [N, 1]
        hh = 0.5 * arena.tgt_armor_h.unsqueeze(-1)  # [N, 1]
        signs_w = torch.tensor([-1.0, +1.0, +1.0, -1.0], device=dev).view(1, 4, 1)
        signs_h = torch.tensor([+1.0, +1.0, -1.0, -1.0], device=dev).view(1, 4, 1)
        omega_mag = torch.linalg.norm(omega_body, dim=-1) + 0.15 * arena.tgt_yaw_vel.abs()

        def _encode_plate(sel_idx: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
            sel_pos_c = armor_pos_c[ar, sel_idx]    # [N, 3]
            sel_norm_c = armor_norm_c[ar, sel_idx]  # [N, 3]
            sel_cos = cos_inc[ar, sel_idx]          # [N]

            tan_c = torch.cross(up_c, sel_norm_c, dim=-1)
            tan_c = tan_c / torch.clamp(torch.linalg.norm(tan_c, dim=-1, keepdim=True), min=1e-6)
            up_ortho = torch.cross(sel_norm_c, tan_c, dim=-1)

            corners_3d = (
                sel_pos_c.unsqueeze(1)
                + (signs_w * hw.unsqueeze(-1)) * tan_c.unsqueeze(1)
                + (signs_h * hh.unsqueeze(-1)) * up_ortho.unsqueeze(1)
            )  # [N, 4, 3]

            c_depth = torch.clamp(corners_3d[..., 0], min=0.1)
            u_4 = self.cx.unsqueeze(-1) - self.fx.unsqueeze(-1) * (corners_3d[..., 1] / c_depth)
            v_4 = self.cy.unsqueeze(-1) - self.fy.unsqueeze(-1) * (corners_3d[..., 2] / c_depth)

            px_std = self.corner_noise_base + self.corner_omega_gain * omega_mag + 0.12 * sel_pos_c[:, 0]
            u_4_noisy = u_4 + torch.randn_like(u_4) * px_std.unsqueeze(-1)
            v_4_noisy = v_4 + torch.randn_like(v_4) * px_std.unsqueeze(-1)

            nx_4 = (u_4_noisy - self.cx_nom) / self.fx_nom
            ny_4 = (v_4_noisy - self.cy_nom) / self.fy_nom
            corners_norm = torch.stack([nx_4, ny_4], dim=-1).reshape(N, 8)  # [N, 8]

            # Quadratic PnP depth noise + large-angle mirror yaw flip
            d_true = torch.clamp(sel_pos_c[:, 0], min=0.3)
            sigma_d = (0.0038 * d_true * d_true) * (px_std / 1.0)
            sigma_lat = (d_true / self.fx_nom) * px_std * 1.5
            pnp_pos = sel_pos_c.clone()
            pnp_pos[:, 0] = pnp_pos[:, 0] + torch.randn(N, device=dev) * sigma_d
            pnp_pos[:, 1] = pnp_pos[:, 1] + torch.randn(N, device=dev) * sigma_lat
            pnp_pos[:, 2] = pnp_pos[:, 2] + torch.randn(N, device=dev) * sigma_lat

            inc_angle = torch.acos(torch.clamp(sel_cos, -1.0, 1.0))
            flip_excess = torch.clamp((inc_angle - self.pnp_flip_angle) / (math.radians(22.0)), min=0.0, max=1.0)
            do_flip = torch.rand(N, device=dev) < (flip_excess * self.pnp_flip_prob_max)

            norm_noisy = sel_norm_c.clone()
            # Real2Sim v2.3: oblique single-plate IPPE PnP nonlinear yaw compression + enter/leave asymmetry
            alpha_pnp = torch.atan2(norm_noisy[:, 1], torch.clamp(-norm_noisy[:, 0], min=1e-4))
            sin_a = torch.sin(alpha_pnp)
            alpha_dist = alpha_pnp * self.pnp_oblique_yaw_scale + self.pnp_oblique_asym_rad * (sin_a * sin_a)
            d_alpha = torch.clamp(alpha_dist - alpha_pnp, min=-0.55, max=0.55)
            cd_a = torch.cos(d_alpha)
            sd_a = torch.sin(d_alpha)
            nx_rot = norm_noisy[:, 0] * cd_a + norm_noisy[:, 1] * sd_a
            ny_rot = -norm_noisy[:, 0] * sd_a + norm_noisy[:, 1] * cd_a
            norm_noisy[:, 0] = nx_rot
            norm_noisy[:, 1] = ny_rot
            norm_noisy[:, 1] = torch.where(do_flip, -norm_noisy[:, 1], norm_noisy[:, 1])
            rot_jitter = 0.03 + 0.025 * (d_true / 4.0)
            norm_noisy = norm_noisy + torch.randn_like(norm_noisy) * rot_jitter.unsqueeze(-1)
            norm_noisy = norm_noisy / torch.clamp(torch.linalg.norm(norm_noisy, dim=-1, keepdim=True), min=1e-6)
            tan_noisy = torch.cross(up_c, norm_noisy, dim=-1)
            tan_noisy = tan_noisy / torch.clamp(torch.linalg.norm(tan_noisy, dim=-1, keepdim=True), min=1e-6)
            up_noisy = torch.cross(norm_noisy, tan_noisy, dim=-1)
            R_pnp = torch.stack([norm_noisy, tan_noisy, up_noisy], dim=-1)
            pnp_rot6d = rotmat_to_6d(R_pnp)  # [N, 6]

            vf = valid_mask.float().unsqueeze(-1)
            return torch.cat([
                corners_norm * vf,
                (pnp_pos / 8.0) * vf,
                pnp_rot6d * vf,
                vf,
            ], dim=-1)  # [N, 18]

        pkt1 = _encode_plate(sel1_idx, valid1_now)
        pkt2 = _encode_plate(sel2_idx, valid2_now)
        pkt3 = _encode_plate(sel3_idx, valid3_now)
        pkt_now = torch.cat([pkt1, pkt2, pkt3], dim=-1)  # [N, 54]

        # --- Push into Asynchronous Ring Buffer & Sample Variable Camera FPS ---
        self.buf_ptr = (self.buf_ptr + 1) % self.buf_len
        self.delay_buf[:, self.buf_ptr, :] = pkt_now

        if force_flush is not None and force_flush.any():
            f_idx = force_flush.nonzero(as_tuple=False).squeeze(-1)
            self.delay_buf[f_idx] = pkt_now[f_idx].unsqueeze(1).expand(-1, self.buf_len, -1)
            self.latched_pkt[f_idx] = pkt_now[f_idx]
            self.vision_age_s[f_idx] = 0.0
            self.is_new_frame[f_idx] = 1.0

        # Retrieve delayed frame (with ±1 step jitter 15% of time)
        jitter = (torch.rand(N, device=dev) < 0.15).long() * (torch.randint(0, 2, (N,), device=dev) * 2 - 1)
        d_steps = torch.clamp(self.vis_delay_steps + jitter, min=1, max=self.buf_len - 1)
        read_idx = (self.buf_ptr - d_steps) % self.buf_len
        delayed_pkt = self.delay_buf[ar, read_idx, :]

        # Advance asynchronous camera frame timer
        self.cam_accum_s += self.dt
        arrived = self.cam_accum_s >= self.cam_period_s
        if force_flush is not None:
            arrived = arrived | force_flush
        self.cam_accum_s = torch.where(arrived, self.cam_accum_s - self.cam_period_s, self.cam_accum_s)
        self.cam_accum_s = torch.clamp(self.cam_accum_s, min=0.0)

        self.latched_pkt = torch.where(arrived.unsqueeze(-1), delayed_pkt, self.latched_pkt)
        new_age_s = d_steps.float() * self.dt
        if self.vis_age_subframe_jitter_s > 0.0:
            sub_j = (2.0 * torch.rand(N, device=dev) - 1.0) * self.vis_age_subframe_jitter_s
            new_age_s = torch.clamp(new_age_s + sub_j, min=0.004, max=0.055)
        self.vision_age_s = torch.where(arrived, new_age_s, self.vision_age_s + self.dt)
        self.is_new_frame = arrived.float()

        return {
            "corners_norm": self.latched_pkt[:, 0:8],
            "pnp_pos_norm": self.latched_pkt[:, 8:11],
            "pnp_rot6d": self.latched_pkt[:, 11:17],
            "valid": self.latched_pkt[:, 17:18],
            "corners2_norm": self.latched_pkt[:, 18:26],
            "pnp2_pos_norm": self.latched_pkt[:, 26:29],
            "pnp2_rot6d": self.latched_pkt[:, 29:35],
            "valid2": self.latched_pkt[:, 35:36],
            "corners3_norm": self.latched_pkt[:, 36:44],
            "pnp3_pos_norm": self.latched_pkt[:, 44:47],
            "pnp3_rot6d": self.latched_pkt[:, 47:53],
            "valid3": self.latched_pkt[:, 53:54],
            "is_new_frame": self.is_new_frame.unsqueeze(-1),
            "vision_age_norm": torch.clamp(self.vision_age_s / 0.20, 0.0, 1.0).unsqueeze(-1),
        }
