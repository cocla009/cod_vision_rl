"""
Sequence-Consistent C4 Cyclic-Matching Losses & Ground-Truth Label Extractor for V3 Models.

Implements:
  - Exact level-frame L(t) ground-truth extraction from RMAutoAimEnv (100% training-only privileged labels).
  - Sequence-consistent C4 cyclic matching (s* in {0,1,2,3} per trajectory) solving square (C4) and
    rectangular (C2) armor symmetry without discontinuity near r1 ~= r2 or z1 ~= z2.
  - Multi-horizon 4-plate future trajectory loss (tau in {0.06, 0.14, 0.22} s) backpropagating
    directly into (p_c, v_rel, a_rel, phi, omega, omega_dot, omega_ddot, r_A, r_B, dz_half).
  - Angular-size normalized Huber aim loss + static/low-motion residual regularization.
  - Calibrated Soft-BCE loss on K=8 Monte Carlo P(hit) labels.
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F

from sim.math_utils import wrap_angle
from train.v3_ballistics_cfg import COS_INC_65, DEFAULT_BALLISTICS_CFG as _BALLISTICS_CFG
from train.v3_networks import (
    V3NeuralPhysicsPolicy,
    V3PureNeural4PlatePolicy,
    predict_4plates_in_level_frame,
    singer_disp_coeff,
)

FUT_HORIZONS = (0.06, 0.14, 0.22)


def rot_z_neg(yaw: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate world vectors [N, ..., 3] into level frame L(t) via R_z(-yaw)."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    while c.ndim < vec.ndim - 1:
        c = c.unsqueeze(-1)
        s = s.unsqueeze(-1)
    vx, vy, vz = vec[..., 0], vec[..., 1], vec[..., 2]
    lx = c * vx + s * vy
    ly = -s * vx + c * vy
    return torch.stack([lx, ly, vz], dim=-1)


@torch.no_grad()
def compute_mc_hit_prob(env, k_samples: int = 8, jitter_fire_delay_s: float = 0.004) -> torch.Tensor:
    """
    Unbiased Monte Carlo P(hit) at current trigger instant over random bullet speed, spread,
    and realistic mechanical/PID fire-delay jitter (M4: reduces optimistic bias on marginal shots).
    """
    R_wb = env.gimbal.get_rotmat_world(env.arena.ego_roll_tilt)
    hits = torch.zeros(env.N, device=env.device)
    spread_eff = torch.clamp(env.spread_std_rad, min=math.radians(0.14))
    for _ in range(k_samples):
        v_shot = env.ballistics.v_min + torch.rand(env.N, device=env.device) * (
            env.ballistics.v_max - env.ballistics.v_min
        )
        if jitter_fire_delay_s > 0.0:
            fd_j = torch.clamp(
                env.fire_delay_s + torch.randn(env.N, device=env.device) * jitter_fire_delay_s,
                min=0.015,
                max=0.150,
            )
        else:
            fd_j = env.fire_delay_s
        is_hit, _, _ = env.ballistics.evaluate_shot_hit(
            env.arena,
            R_wb,
            env.gimbal.yaw_vel,
            env.gimbal.pitch_vel,
            fd_j,
            v_shot,
            env.k_drag,
            spread_std_rad=spread_eff,
            n_steps=20,
        )
        hits += is_hit.float()
    return hits / float(k_samples)


@torch.no_grad()
def _interp_traj_time(arr: torch.Tensor, t_step: torch.Tensor) -> torch.Tensor:
    """
    Linearly interpolate trajectory tensor arr [T, N, ...] at fractional step indices t_step [C, N].
    """
    T, N = arr.shape[0], arr.shape[1]
    t_cl = torch.clamp(t_step, min=0.0, max=float(T - 1) - 1e-4)
    i0 = t_cl.floor().long()
    i1 = torch.clamp(i0 + 1, max=T - 1)
    frac = t_cl - i0.to(t_cl.dtype)
    while frac.ndim < arr.ndim:
        frac = frac.unsqueeze(-1)
    env_idx = torch.arange(N, device=arr.device).unsqueeze(0).expand_as(i0)
    return arr[i0, env_idx] * (1.0 - frac) + arr[i1, env_idx] * frac


@torch.no_grad()
def compute_replay_hit_prob(
    traj_d_muzzle: torch.Tensor,
    traj_pivot: torch.Tensor,
    traj_ego_vel: torch.Tensor,
    traj_armor_pos: torch.Tensor,
    traj_armor_norm: torch.Tensor,
    armor_w: torch.Tensor,
    armor_h: torch.Tensor,
    k_drag: torch.Tensor,
    fire_delay_s: torch.Tensor,
    dt: float = 0.01,
    k_samples: int = 8,
    jitter_fire_delay_s: float = 0.004,
    spread_std_rad: float = math.radians(0.14),
    v_min: float = 24.0,
    v_max: float = 25.0,
    muzzle_fwd_m: float = 0.236,
    g: float = 9.81,
    horizon_steps: int = 45,
    n_steps: int = 20,
    t_chunk: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    V3.5 M2: Vectorized closed-loop trajectory-replay Monte Carlo P(hit).
    Evaluates K random shots per step (t, n) using the ACTUAL recorded future muzzle pose
    at t + fire_delay (capturing real DM4310 braking/slew dynamics), ACTUAL ego velocity at exit,
    and ACTUAL recorded future 4-plate positions/normals (capturing real Strafe reversals & Spin).

    Returns:
      p_hit:       [T, N] in [0, 1] (0.0 on tail t >= T - horizon_steps)
      valid_horiz: [T, N] float mask (1.0 for t < T - horizon_steps, 0.0 on truncated tail)
    """
    T, N = traj_pivot.shape[0], traj_pivot.shape[1]
    dev = traj_pivot.device
    t_valid = max(0, T - int(horizon_steps))
    p_hit = torch.zeros((T, N), device=dev, dtype=torch.float32)
    valid_horiz = torch.zeros((T, N), device=dev, dtype=torch.float32)
    if t_valid <= 0:
        return p_hit, valid_horiz
    valid_horiz[:t_valid] = 1.0

    max_fd = float(fire_delay_s.max().item()) if fire_delay_s.numel() else 0.040
    max_flight_s = max(0.10, float(horizon_steps) * dt - max(0.055, max_fd + 0.015))
    cos_65 = math.cos(math.radians(65.0))
    r_bullet = 0.0085
    half_w = (0.5 * armor_w + r_bullet).view(1, N, 1)
    half_h = (0.5 * armor_h + r_bullet).view(1, N, 1)
    kd_b = k_drag.view(1, N, 1)
    fd_is_seq = fire_delay_s.dim() == 2
    fd_nom_all = fire_delay_s if fd_is_seq else fire_delay_s.view(1, N)
    g_vec = torch.tensor([0.0, 0.0, -g], device=dev).view(1, 1, 3)

    for t0 in range(0, t_valid, t_chunk):
        t1 = min(t_valid, t0 + t_chunk)
        C = t1 - t0
        t_base = torch.arange(t0, t1, device=dev, dtype=torch.float32).unsqueeze(1).expand(C, N)
        fd_nom = fd_nom_all[t0:t1] if fd_is_seq else fd_nom_all
        hits_acc = torch.zeros((C, N), device=dev, dtype=torch.float32)

        for _ in range(k_samples):
            v_shot = v_min + torch.rand((C, N), device=dev) * (v_max - v_min)
            if jitter_fire_delay_s > 0.0:
                fd_j = torch.clamp(fd_nom + torch.randn((C, N), device=dev) * jitter_fire_delay_s, min=0.015, max=0.150)
            else:
                fd_j = fd_nom.expand(C, N)

            t_exit_step = t_base + fd_j / dt  # [C, N]
            d_raw = _interp_traj_time(traj_d_muzzle, t_exit_step)  # [C, N, 3]
            d_raw = d_raw / torch.clamp(torch.linalg.norm(d_raw, dim=-1, keepdim=True), min=1e-6)
            yaw_e = torch.atan2(d_raw[..., 1], d_raw[..., 0])
            elev_e = torch.asin(torch.clamp(d_raw[..., 2], -0.9999, 0.9999))
            if spread_std_rad > 0.0:
                yaw_e = yaw_e + torch.randn((C, N), device=dev) * spread_std_rad
                elev_e = elev_e + torch.randn((C, N), device=dev) * spread_std_rad
            ce, se = torch.cos(elev_e), torch.sin(elev_e)
            cy, sy = torch.cos(yaw_e), torch.sin(yaw_e)
            dir_exit = torch.stack([cy * ce, sy * ce, se], dim=-1)  # [C, N, 3]

            pivot_exit = _interp_traj_time(traj_pivot, t_exit_step)  # [C, N, 3]
            ego_vel_exit = _interp_traj_time(traj_ego_vel, t_exit_step)  # [C, N, 3]
            p_bullet = pivot_exit + dir_exit * muzzle_fwd_m
            v_bullet = dir_exit * v_shot.unsqueeze(-1) + ego_vel_exit

            armor_exit = _interp_traj_time(traj_armor_pos, t_exit_step)  # [C, N, 4, 3]
            tgt_center_xy = armor_exit[..., :2].mean(dim=-2)
            dist_now = torch.linalg.norm(tgt_center_xy - pivot_exit[..., :2], dim=-1)
            t_max = torch.clamp((dist_now + 1.2) / 20.0, min=0.05, max=max_flight_s)
            dt_b = t_max / float(n_steps)  # [C, N]
            dt_b3 = dt_b.unsqueeze(-1)

            is_hit = torch.zeros((C, N), dtype=torch.bool, device=dev)
            t_cur = torch.zeros((C, N), device=dev)

            for _s in range(n_steps):
                p_prev = p_bullet
                t_prev = t_cur

                sp1 = torch.linalg.norm(v_bullet, dim=-1, keepdim=True)
                a1 = g_vec - kd_b * sp1 * v_bullet
                v_mid = v_bullet + 0.5 * a1 * dt_b3
                sp2 = torch.linalg.norm(v_mid, dim=-1, keepdim=True)
                a2 = g_vec - kd_b * sp2 * v_mid

                p_next = p_prev + v_mid * dt_b3
                v_bullet = v_bullet + a2 * dt_b3
                t_next = t_prev + dt_b

                t_mid_step = t_exit_step + 0.5 * (t_prev + t_next) / dt
                ap = _interp_traj_time(traj_armor_pos, t_mid_step)   # [C, N, 4, 3]
                an = _interp_traj_time(traj_armor_norm, t_mid_step)  # [C, N, 4, 3]
                an = an / torch.clamp(torch.linalg.norm(an, dim=-1, keepdim=True), min=1e-6)

                s_prev = ((p_prev.unsqueeze(-2) - ap) * an).sum(dim=-1)
                s_next = ((p_next.unsqueeze(-2) - ap) * an).sum(dim=-1)
                crossed = (s_prev >= -0.005) & (s_next <= 0.005) & ((s_prev - s_next) > 1e-5)
                alpha = torch.clamp(s_prev / torch.clamp(s_prev - s_next, min=1e-6), 0.0, 1.0)
                p_int = p_prev.unsqueeze(-2) + alpha.unsqueeze(-1) * (p_next - p_prev).unsqueeze(-2)

                rel_int = p_int - ap
                local_u = rel_int[..., 0] * (-an[..., 1]) + rel_int[..., 1] * an[..., 0]
                local_v = rel_int[..., 2]

                seg = p_next - p_prev
                seg_dir = seg / torch.clamp(torch.linalg.norm(seg, dim=-1, keepdim=True), min=1e-6)
                cos_inc = (-seg_dir.unsqueeze(-2) * an).sum(dim=-1)
                hit_now = crossed & (cos_inc > cos_65) & (local_u.abs() <= half_w) & (local_v.abs() <= half_h)
                is_hit = is_hit | hit_now.any(dim=-1)

                p_bullet = p_next
                t_cur = t_next

            hits_acc += is_hit.float()

        p_hit[t0:t1] = hits_acc / float(k_samples)

    return p_hit, valid_horiz


@torch.no_grad()
def extract_step_gt_labels(
    env,
    beta_lookahead: float = 0.0,
    dt_slew: float = 0.03,
    k_mc_fire: int = 8,
    use_plate_hyst: bool = False,
    use_front_gate: bool = False,
    use_tgt_acc_only: bool = False,
    dt_acc_max: float = 0.25,
    skip_mc_fire: bool = False,
    use_singer_acc: bool = False,
    tau_singer: float = 0.18,
    dt_aim_ff: float = 0.0,
    dt_aim_ff_yaw: float | None = None,
    dt_aim_ff_pitch: float | None = None,
    slow_w_max: float = _BALLISTICS_CFG.slow_w_max,
    hyst_gain: float = _BALLISTICS_CFG.hyst_gain,
    v_bullet_nom: float = _BALLISTICS_CFG.v_bullet_nom,
    center_lock_lo_rads: float = 0.0,
    center_lock_hi_rads: float = 0.0,
    leaving_angle_deg: float = 0.0,
) -> dict[str, torch.Tensor]:
    """
    Snapshot exact privileged ground-truth labels at current policy step t (BEFORE env.step).
    All spatial vectors are expressed in the exact level frame L(t) = R_z(-gimbal.yaw) * W.
    """
    arena = env.arena
    b = env.ballistics
    dev = env.device
    N = env.N
    yaw_g = env.gimbal.yaw
    pitch_g = env.gimbal.pitch

    pivot_w = arena.get_ego_pitch_pivot_world()  # [N, 3]
    ego_vel_w = arena.ego_vel  # [N, 3]
    tgt_c_w = arena.tgt_pos.clone()
    tgt_c_w[:, 2] = tgt_c_w[:, 2] + 0.5 * (arena.tgt_z1 + arena.tgt_z2)

    p_c_L = rot_z_neg(yaw_g, tgt_c_w - pivot_w)  # [N, 3]
    v_rel_L = rot_z_neg(yaw_g, arena.tgt_vel - ego_vel_w)  # [N, 3]

    # Exact instantaneous target acceleration matching target_arena.py:L352-L355
    dv_t = arena.tgt_vel_cmd - arena.tgt_vel[:, :2]
    dv_norm_t = torch.clamp(torch.linalg.norm(dv_t, dim=-1, keepdim=True), min=1e-6)
    max_dv_t = arena.tgt_a_max.unsqueeze(-1) * env.dt
    tgt_acc_xy_w = (dv_t * torch.clamp(max_dv_t / dv_norm_t, max=1.0)) / env.dt
    tgt_acc_w = torch.cat([tgt_acc_xy_w, torch.zeros((N, 1), device=dev)], dim=-1)
    # V3.5 M1: flying bullets inherit ego_vel but NOT ego_acc -> true ballistic quadratic term is pure tgt_acc!
    if use_tgt_acc_only:
        a_rel_L = rot_z_neg(yaw_g, tgt_acc_w)  # [N, 3]
    else:
        a_rel_L = rot_z_neg(yaw_g, tgt_acc_w - arena.ego_acc)  # [N, 3]

    # Exact sinusoidal spin derivatives matching target_arena.py:L317-L325
    tgt_has_spin = ((arena.tgt_mode == 1) | (arena.tgt_mode == 3)).float()
    Omega = 2.0 * math.pi * arena.tgt_spin_freq
    phase_t = Omega * arena.sim_time + arena.tgt_spin_phase
    omega_gt = arena.tgt_yaw_vel
    omega_dot_gt = tgt_has_spin * arena.tgt_spin_amp * Omega * torch.cos(phase_t)
    omega_ddot_gt = -tgt_has_spin * arena.tgt_spin_amp * (Omega * Omega) * torch.sin(phase_t)

    # Current 4 plates in L(t)
    zero_dt = torch.zeros(N, device=dev)
    p0_w, n0_w, _ = arena.predict_armors_at(zero_dt)
    pos_cur_4 = rot_z_neg(yaw_g, p0_w - pivot_w.unsqueeze(1))  # [N, 4, 3]
    norm_cur_4 = rot_z_neg(yaw_g, n0_w)  # [N, 4, 3]

    # Multi-horizon future 4 plates in L(t) (accounting for ego velocity inheritance + optional causal tgt_acc)
    fut_pos_list, fut_norm_list = [], []
    for tau in FUT_HORIZONS:
        dt_t = torch.full((N,), float(tau), device=dev)
        pf_w, nf_w, _ = arena.predict_armors_at(dt_t)
        if use_tgt_acc_only:
            if use_singer_acc:
                acc_k = singer_disp_coeff(dt_t, tau_singer=tau_singer).view(N, 1, 1)
                pf_w = pf_w + tgt_acc_w.unsqueeze(1) * acc_k
            else:
                tau_a = min(float(tau), float(dt_acc_max))
                pf_w = pf_w + 0.5 * tgt_acc_w.unsqueeze(1) * (tau_a * tau_a)
        rel_f = pf_w - (pivot_w + ego_vel_w * float(tau)).unsqueeze(1)
        fut_pos_list.append(rot_z_neg(yaw_g, rel_f))
        fut_norm_list.append(rot_z_neg(yaw_g, nf_w))
    pos_fut_4 = torch.stack(fut_pos_list, dim=1)  # [N, H, 4, 3]
    norm_fut_4 = torch.stack(fut_norm_list, dim=1)  # [N, H, 4, 3]

    # Exact 4-plate ballistic lead targets (with env's actual k_drag, optional lookahead beta,
    # and split-axis servo-lag feedforward dt_aim_ff_yaw / dt_aim_ff_pitch matching v3_networks.py)
    k_d = env.k_drag.unsqueeze(-1)
    tof = torch.full((N, 4), 0.12, device=dev)
    ff_yaw = float(max(0.0, dt_aim_ff if dt_aim_ff_yaw is None else dt_aim_ff_yaw))
    ff_pitch = float(max(0.0, dt_aim_ff if dt_aim_ff_pitch is None else dt_aim_ff_pitch))
    ff = ff_pitch

    def _pred_rel(t_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ap_w_i, an_w_i, _ = arena.predict_armors_at(t_p)
        if use_tgt_acc_only:
            if use_singer_acc:
                acc_k = singer_disp_coeff(torch.clamp(t_p, min=0.0, max=0.45), tau_singer=tau_singer).unsqueeze(-1)
                ap_w_i = ap_w_i + tgt_acc_w.unsqueeze(1) * acc_k
            else:
                ta = torch.clamp(t_p, min=0.0, max=float(dt_acc_max))
                ap_w_i = ap_w_i + 0.5 * tgt_acc_w.unsqueeze(1) * (ta * ta).unsqueeze(-1)
        rel_w_i = ap_w_i - pivot_w.unsqueeze(1) - ego_vel_w.unsqueeze(1) * t_p.unsqueeze(-1)
        return ap_w_i, an_w_i, rel_w_i

    for _ in range(4):
        if ff_yaw == ff_pitch:
            _, _, rel_w = _pred_rel(tof + ff_yaw)
            hr = torch.clamp(torch.sqrt(rel_w[..., 0] ** 2 + rel_w[..., 1] ** 2), min=0.15)
            dz = rel_w[..., 2] + 0.5 * b.g * tof * tof
        else:
            _, _, rel_y = _pred_rel(tof + ff_yaw)
            _, _, rel_p = _pred_rel(tof + ff_pitch)
            hr = torch.clamp(torch.sqrt(rel_y[..., 0] ** 2 + rel_y[..., 1] ** 2), min=0.15)
            dz = rel_p[..., 2] + 0.5 * b.g * tof * tof
        el = torch.atan2(dz, hr)
        hf = torch.clamp(hr - b.muzzle_fwd_m * torch.cos(el), min=0.05)
        vh = torch.clamp(v_bullet_nom * torch.cos(el), min=10.0)
        tof, _ = b._flight_time_and_drop(hf, vh, k_d)

    if ff_yaw == ff_pitch:
        ap_w, an_w, rel_w = _pred_rel(tof + ff_yaw)
        rel_y = rel_w
    else:
        _, _, rel_y = _pred_rel(tof + ff_yaw)
        ap_w, an_w, rel_w = _pred_rel(tof + ff_pitch)
    hr = torch.clamp(torch.sqrt(rel_w[..., 0] ** 2 + rel_w[..., 1] ** 2), min=0.15)
    dz = rel_w[..., 2] + 0.5 * b.g * tof * tof
    lead_yaw_4 = torch.atan2(rel_y[..., 1], rel_y[..., 0])
    lead_pitch_4 = torch.clamp(torch.atan2(dz, hr), b.pitch_min, b.pitch_max)
    gt_dyaw_4 = wrap_angle(lead_yaw_4 - yaw_g.unsqueeze(-1))
    gt_dpitch_4 = lead_pitch_4 - pitch_g.unsqueeze(-1)

    in_dir = ap_w - (pivot_w + ego_vel_w * ff).unsqueeze(1)
    in_dir = in_dir / torch.clamp(torch.linalg.norm(in_dir, dim=-1, keepdim=True), min=1e-6)
    gt_cos_4 = (-in_dir * an_w).sum(dim=-1)
    valid_face = gt_cos_4 > _BALLISTICS_CFG.cos_inc_65

    if beta_lookahead > 0.0:
        t_pred_f = tof + ff + dt_slew
        ap_f, an_f, _ = arena.predict_armors_at(t_pred_f)
        if use_tgt_acc_only:
            if use_singer_acc:
                acc_kf = singer_disp_coeff(
                    torch.clamp(t_pred_f, min=0.0, max=0.45), tau_singer=tau_singer
                ).unsqueeze(-1)
                ap_f = ap_f + tgt_acc_w.unsqueeze(1) * acc_kf
            else:
                ta_f = torch.clamp(t_pred_f, min=0.0, max=float(dt_acc_max))
                ap_f = ap_f + 0.5 * tgt_acc_w.unsqueeze(1) * (ta_f * ta_f).unsqueeze(-1)
        in_f = ap_f - (pivot_w + ego_vel_w * (ff + dt_slew)).unsqueeze(1)
        in_f = in_f / torch.clamp(torch.linalg.norm(in_f, dim=-1, keepdim=True), min=1e-6)
        cos_f = (-in_f * an_f).sum(dim=-1)
        cos_score = (1.0 - beta_lookahead) * gt_cos_4 + beta_lookahead * cos_f
    else:
        cos_score = gt_cos_4

    ang_err_4 = torch.sqrt(gt_dyaw_4 * gt_dyaw_4 + gt_dpitch_4 * gt_dpitch_4 + 1e-10)
    if leaving_angle_deg > 0.0:
        d_cos_dt_gt = omega_gt.unsqueeze(-1) * (
            in_dir[..., 0] * an_w[..., 1] - in_dir[..., 1] * an_w[..., 0]
        )
        spin_asym_gt = torch.clamp((omega_gt.abs() - 0.8) / 1.0, 0.0, 1.0).unsqueeze(-1)
        leaving_cos_min = math.cos(math.radians(float(leaving_angle_deg)))
        leaving_pen_gt = torch.where(
            (d_cos_dt_gt < 0.0) & (gt_cos_4 < leaving_cos_min),
            spin_asym_gt * (1.2 + 3.0 * (leaving_cos_min - gt_cos_4)),
            torch.zeros_like(cos_score),
        )
    else:
        leaving_pen_gt = torch.zeros_like(cos_score)
    if use_plate_hyst:
        slow_w = torch.clamp(1.0 - omega_gt.abs() / slow_w_max, 0.0, 1.0).unsqueeze(-1)
        if use_front_gate:
            front_gate = torch.clamp(
                (gt_cos_4 - _BALLISTICS_CFG.hyst_front_lo) / _BALLISTICS_CFG.hyst_front_span,
                0.0,
                1.0,
            )
            hyst_bonus = hyst_gain * slow_w * front_gate * torch.exp(
                -((ang_err_4 / _BALLISTICS_CFG.hyst_ang_sigma) ** 2)
            )
        else:
            hyst_bonus = 0.09 * slow_w * torch.exp(-((ang_err_4 / 0.045) ** 2))
        cost_4 = -cos_score + 0.04 * ang_err_4 - hyst_bonus + torch.where(valid_face, 0.0, 10.0) + leaving_pen_gt
    else:
        cost_4 = -cos_score + 0.04 * ang_err_4 + torch.where(valid_face, 0.0, 10.0) + leaving_pen_gt
    gt_best_idx = torch.argmin(cost_4, dim=-1)
    ar = torch.arange(N, device=dev)
    gt_best_dyaw = gt_dyaw_4[ar, gt_best_idx]
    gt_best_dpitch = gt_dpitch_4[ar, gt_best_idx]
    if center_lock_hi_rads > center_lock_lo_rads and center_lock_hi_rads > 0.0:
        w_cl = torch.clamp(
            (omega_gt.abs() - float(center_lock_lo_rads))
            / float(center_lock_hi_rads - center_lock_lo_rads),
            0.0,
            1.0,
        )
        t_c = tof[ar, gt_best_idx] + ff_yaw
        pc_pred = p_c_L + v_rel_L * t_c.unsqueeze(-1)
        if use_tgt_acc_only:
            if use_singer_acc:
                acc_kc = singer_disp_coeff(torch.clamp(t_c, min=0.0, max=0.45), tau_singer=tau_singer)
                pc_xy = pc_pred[..., :2] + a_rel_L[:, :2] * acc_kc.unsqueeze(-1)
            else:
                t_ca = torch.clamp(t_c, min=0.0, max=float(dt_acc_max))
                pc_xy = pc_pred[..., :2] + 0.5 * a_rel_L[:, :2] * (t_ca * t_ca).unsqueeze(-1)
        else:
            pc_xy = pc_pred[..., :2]
        gt_dyaw_center = torch.atan2(pc_xy[..., 1], torch.clamp(pc_xy[..., 0], min=0.15))
        gt_best_dyaw = (1.0 - w_cl) * gt_best_dyaw + w_cl * gt_dyaw_center

    dist = torch.clamp(torch.linalg.norm(p_c_L, dim=-1), min=0.4)
    theta_w = torch.clamp(arena.tgt_armor_w / dist, min=0.02)
    theta_h = torch.clamp(arena.tgt_armor_h / dist, min=0.02)

    p_hit_mc = (
        torch.zeros(N, device=dev)
        if skip_mc_fire
        else compute_mc_hit_prob(env, k_samples=k_mc_fire)
    )

    # Total motion speed indicator (for gentle static-only residual regularization)
    motion_mag = torch.maximum(omega_gt.abs() / 0.8, torch.linalg.norm(v_rel_L, dim=-1) / 0.3)
    is_static_rel = (motion_mag < 0.25).float()

    return {
        "p_c_L": p_c_L,                          # [N, 3]
        "v_rel_L": v_rel_L,                      # [N, 3]
        "a_rel_xy_L": a_rel_L[:, :2],            # [N, 2]
        "omega": omega_gt,                       # [N]
        "omega_dot": omega_dot_gt,               # [N]
        "omega_ddot": omega_ddot_gt,             # [N]
        "r1": arena.tgt_r1.clone(),              # [N]
        "r2": arena.tgt_r2.clone(),              # [N]
        "dz_half_12": 0.5 * (arena.tgt_z1 - arena.tgt_z2),  # [N]
        "pos_cur_4": pos_cur_4,                  # [N, 4, 3]
        "norm_cur_4": norm_cur_4,                # [N, 4, 3]
        "pos_fut_4": pos_fut_4,                  # [N, 3, 4, 3]
        "norm_fut_4": norm_fut_4,                # [N, 3, 4, 3]
        "dyaw_4": gt_dyaw_4,                     # [N, 4]
        "dpitch_4": gt_dpitch_4,                 # [N, 4]
        "cos_4": gt_cos_4,                       # [N, 4]
        "best_idx": gt_best_idx,                 # [N]
        "best_dyaw": gt_best_dyaw,               # [N]
        "best_dpitch": gt_best_dpitch,           # [N]
        "theta_w": theta_w,                      # [N]
        "theta_h": theta_h,                      # [N]
        "p_hit_mc": p_hit_mc,                    # [N]
        "is_static_rel": is_static_rel,          # [N]
        "est_target13": env.est_target[:, :13].clone(),  # [N, 13] (for Model B aux head)
    }


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)
    denom = torch.clamp(mask.sum() * (x.numel() / max(mask.numel(), 1)), min=1.0)
    return (x * mask).sum() / denom


def _gather_shifted_plates(tensor: torch.Tensor, s_star: torch.Tensor, plate_dim: int) -> torch.Tensor:
    """
    Roll plates by -s_star[b] per sequence b in batch.
    tensor: [T, B, ..., 4, ...], s_star: [B] in {0, 1, 2, 3}.
    """
    rolled = torch.stack([torch.roll(tensor, shifts=-s, dims=plate_dim) for s in range(4)], dim=0)  # [4, T, B, ...]
    B = s_star.shape[0]
    idx = s_star.view(1, 1, B, *([1] * (tensor.ndim - 2))).expand(1, *tensor.shape)
    return rolled.gather(0, idx).squeeze(0)


def _gather_shifted_plates_tb(tensor: torch.Tensor, s_tb: torch.Tensor, plate_dim: int) -> torch.Tensor:
    """
    Roll plates by -s_tb[t, b] per (t, b) step.
    tensor: [T, B, ..., 4, ...], s_tb: [T, B] in {0, 1, 2, 3}.
    """
    rolled = torch.stack([torch.roll(tensor, shifts=-s, dims=plate_dim) for s in range(4)], dim=0)  # [4, T, B, ...]
    T, B = s_tb.shape
    idx = s_tb.view(1, T, B, *([1] * (tensor.ndim - 2))).expand(1, *tensor.shape)
    return rolled.gather(0, idx).squeeze(0)


def quotient_c2_invariants(
    r_A: torch.Tensor,
    r_B: torch.Tensor,
    dz_half: torch.Tensor,
    cos2phi: torch.Tensor,
    sin2phi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    V4.0 P1d: Smooth branch-cut-free C2 quotient-space invariants (r, u^4, d*u^2, b*u^2).
    Strictly invariant under the exact rectangular pair relabeling:
      (phi -> phi + pi/2, r_A <-> r_B, dz_half -> -dz_half)
    because u^2 = (cos2phi, sin2phi) -> -u^2, d = (r_A - r_B)/2 -> -d, b = dz_half -> -b.
    """
    r = 0.5 * (r_A + r_B)
    d = 0.5 * (r_A - r_B)
    b = dz_half
    u2 = torch.stack([cos2phi, sin2phi], dim=-1)
    u4 = torch.stack([cos2phi * cos2phi - sin2phi * sin2phi, 2.0 * sin2phi * cos2phi], dim=-1)
    du2 = d.unsqueeze(-1) * u2
    bu2 = b.unsqueeze(-1) * u2
    return r, u4, du2, bu2


def compute_model_a_loss(
    policy: V3NeuralPhysicsPolicy,
    out: dict,
    gt: dict[str, torch.Tensor],
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute parity-consistent C4 loss (and V4.0 P1d joint-horizon C2 quotient loss) for Model A.

    CRITICAL: Because phi = 0.5 * atan2(sin2phi, cos2phi) wraps by pi at every half-turn,
    plates (0 <-> 2) and (1 <-> 3) swap indices every 180 deg while Pair A {0,2} vs Pair B {1,3}
    stays globally invariant! Therefore:
      - Pair parity p* in {0, 1} is selected at SEQUENCE level (locking r_A/r_B/dz_half across T).
      - The 180-deg flip s_t in {p*, p* + 2} is selected PER-STEP t (zero branch-cut penalty!).
      - With V4.0 P1d (use_quotient_loss=True), s_tb is selected jointly over cur + FUT_HORIZONS
        (strictly ONE shift applied to all horizons) and geometry is supervised via smooth
        C2 quotient-space invariants (r, u^4, d*u^2, b*u^2).
    """
    ctx = torch.amp.autocast("cuda", enabled=False) if valid_mask.is_cuda else contextlib.nullcontext()
    with ctx:
        return _compute_model_a_loss_fp32(policy, out, gt, valid_mask.float())


def _compute_model_a_loss_fp32(
    policy: V3NeuralPhysicsPolicy,
    out: dict,
    gt_in: dict[str, torch.Tensor],
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    state = out["state"]
    T, B = valid_mask.shape
    dev = valid_mask.device
    gt = {k: (v.float() if v.is_floating_point() else v) for k, v in gt_in.items()}

    dt_acc_max = getattr(policy, "dt_acc_max", 0.25)
    use_singer_acc = getattr(policy, "use_singer_acc", False)
    tau_singer = getattr(policy, "tau_singer", 0.18)
    use_quotient_loss = getattr(policy, "use_quotient_loss", False)

    # 1. Predicted current & future 4 plates in L(t)
    zero_dt = torch.zeros((T, B, 4), device=dev)
    pred_pos_cur, pred_norm_cur, _ = predict_4plates_in_level_frame(
        state, zero_dt, dt_acc_max=dt_acc_max, use_singer_acc=use_singer_acc, tau_singer=tau_singer
    )  # [T, B, 4, 3]
    pred_fut_pos_list: list[torch.Tensor] = []
    pred_fut_nrm_list: list[torch.Tensor] = []
    for tau in FUT_HORIZONS:
        dt_h = torch.full((T, B, 4), float(tau), device=dev)
        pp_f, pn_f, _ = predict_4plates_in_level_frame(
            state, dt_h, dt_acc_max=dt_acc_max, use_singer_acc=use_singer_acc, tau_singer=tau_singer
        )
        pred_fut_pos_list.append(pp_f)
        pred_fut_nrm_list.append(pn_f)

    # Parity-consistent matching: sequence-level parity p* in {0, 1}, per-step 180-deg flip s_t in {p*, p*+2}
    with torch.no_grad():
        step_costs = []
        for s in range(4):
            gp = torch.roll(gt["pos_cur_4"], shifts=-s, dims=-2)
            gn = torch.roll(gt["norm_cur_4"], shifts=-s, dims=-2)
            pos_err = F.huber_loss(pred_pos_cur, gp, delta=0.15, reduction="none").sum(dim=(-1, -2))  # [T, B]
            nrm_err = (1.0 - (pred_norm_cur * gn).sum(dim=-1)).sum(dim=-1)  # [T, B]
            c_s = pos_err + 0.25 * nrm_err
            if use_quotient_loss:
                # V4.0 P1d: jointly score cur + all FUT_HORIZONS under the SAME cyclic shift s
                fut_c = torch.zeros_like(c_s)
                for h_i in range(len(FUT_HORIZONS)):
                    gpf = torch.roll(gt["pos_fut_4"][:, :, h_i], shifts=-s, dims=-2)
                    gnf = torch.roll(gt["norm_fut_4"][:, :, h_i], shifts=-s, dims=-2)
                    pe_f = F.huber_loss(pred_fut_pos_list[h_i], gpf, delta=0.20, reduction="none").sum(dim=(-1, -2))
                    ne_f = (1.0 - (pred_fut_nrm_list[h_i] * gnf).sum(dim=-1)).sum(dim=-1)
                    fut_c = fut_c + pe_f + 0.25 * ne_f
                c_s = c_s + fut_c / float(len(FUT_HORIZONS))
            step_costs.append(c_s)  # [T, B]

        # For parity 0: min over s in {0, 2} per step; for parity 1: min over s in {1, 3} per step
        c_p0 = torch.minimum(step_costs[0], step_costs[2])  # [T, B]
        c_p1 = torch.minimum(step_costs[1], step_costs[3])  # [T, B]
        m_denom = torch.clamp(valid_mask.sum(dim=0), min=1.0)  # [B]
        seq_c0 = (c_p0 * valid_mask).sum(dim=0) / m_denom  # [B]
        seq_c1 = (c_p1 * valid_mask).sum(dim=0) / m_denom  # [B]
        parity = (seq_c1 < seq_c0).long()  # [B] in {0, 1}

        s_even = torch.where(step_costs[2] < step_costs[0], torch.full_like(step_costs[0], 2, dtype=torch.long), torch.zeros_like(step_costs[0], dtype=torch.long))
        s_odd = torch.where(step_costs[3] < step_costs[1], torch.full_like(step_costs[1], 3, dtype=torch.long), torch.ones_like(step_costs[1], dtype=torch.long))
        s_tb = torch.where(parity.unsqueeze(0) == 1, s_odd, s_even)  # [T, B] in {0, 1, 2, 3}

    # Align current & future GT 4 plates with per-step parity-locked s_tb
    gt_pos_cur_s = _gather_shifted_plates_tb(gt["pos_cur_4"], s_tb, plate_dim=2)    # [T, B, 4, 3]
    gt_norm_cur_s = _gather_shifted_plates_tb(gt["norm_cur_4"], s_tb, plate_dim=2)  # [T, B, 4, 3]
    gt_pos_fut_s = _gather_shifted_plates_tb(gt["pos_fut_4"], s_tb, plate_dim=3)    # [T, B, 3, 4, 3]
    gt_norm_fut_s = _gather_shifted_plates_tb(gt["norm_fut_4"], s_tb, plate_dim=3)  # [T, B, 3, 4, 3]

    # L_cur4: current 4-plate 3D position + normal loss
    l_cur_pos = _masked_mean(F.huber_loss(pred_pos_cur, gt_pos_cur_s, delta=0.15, reduction="none"), valid_mask)
    l_cur_nrm = _masked_mean(1.0 - (pred_norm_cur * gt_norm_cur_s).sum(dim=-1), valid_mask)
    loss_cur4 = 4.0 * l_cur_pos + 0.5 * l_cur_nrm

    # V3.3 hard-case acceleration weighting (2.5x on sharp reversals / braking ||a_rel_xy|| > 1.5 m/s^2)
    a_mag = torch.linalg.norm(gt["a_rel_xy_L"], dim=-1)  # [T, B]
    sw_m = gt["mode_sw_mask"] if "mode_sw_mask" in gt else torch.zeros_like(valid_mask)
    accel_mask = valid_mask * (1.0 + 1.5 * (a_mag > 1.5).to(valid_mask.dtype))
    # V3.4 M3: 2.0x weight during 0.5s post-mode-switch transient window on v_rel, omega, and fire_bce
    sw_weight = valid_mask * (1.0 + 1.0 * sw_m)
    vr_mask = valid_mask * (1.0 + 1.5 * (a_mag > 1.5).to(valid_mask.dtype) + 1.0 * sw_m)

    # L_fut4: multi-horizon future 4-plate trajectory loss (supervises v_rel, a_tgt, omega, omega_dot, omega_ddot!)
    l_fut_pos_acc = pred_pos_cur.new_tensor(0.0)
    l_fut_nrm_acc = pred_pos_cur.new_tensor(0.0)
    for h_i in range(len(FUT_HORIZONS)):
        pp_f = pred_fut_pos_list[h_i]
        pn_f = pred_fut_nrm_list[h_i]
        l_fut_pos_acc = l_fut_pos_acc + _masked_mean(
            F.huber_loss(pp_f, gt_pos_fut_s[:, :, h_i], delta=0.20, reduction="none"), accel_mask
        )
        l_fut_nrm_acc = l_fut_nrm_acc + _masked_mean(
            1.0 - (pn_f * gt_norm_fut_s[:, :, h_i]).sum(dim=-1), valid_mask
        )
    loss_fut4 = (4.0 * l_fut_pos_acc + 0.5 * l_fut_nrm_acc) / float(len(FUT_HORIZONS))

    # L_kin: direct physical scalar/vector supervision (aligned r_A/r_B/dz_half via sequence parity!)
    odd = (parity == 1).unsqueeze(0)  # [1, B]
    gt_r_A = torch.where(odd, gt["r2"], gt["r1"])
    gt_r_B = torch.where(odd, gt["r1"], gt["r2"])
    gt_dz_half = torch.where(odd, -gt["dz_half_12"], gt["dz_half_12"])

    l_pc = _masked_mean(F.huber_loss(state["p_c"], gt["p_c_L"], delta=0.2, reduction="none"), valid_mask)
    l_pc_free = (
        _masked_mean(F.huber_loss(state["p_c_free"], gt["p_c_L"], delta=0.25, reduction="none"), valid_mask)
        if "p_c_free" in state
        else pred_pos_cur.new_tensor(0.0)
    )
    l_vr = _masked_mean(F.huber_loss(state["v_rel"], gt["v_rel_L"], delta=0.3, reduction="none"), vr_mask)
    l_ar = _masked_mean(F.huber_loss(state["a_rel_xy"], gt["a_rel_xy_L"], delta=0.5, reduction="none"), accel_mask)
    l_w = _masked_mean(F.huber_loss(state["omega"] / 12.0, gt["omega"] / 12.0, delta=0.15, reduction="none"), sw_weight)
    l_wd = _masked_mean(F.huber_loss(state["omega_dot"] / 40.0, gt["omega_dot"] / 40.0, delta=0.15, reduction="none"), valid_mask)
    l_wdd = (
        _masked_mean(F.huber_loss(state["omega_ddot"] / 300.0, gt["omega_ddot"] / 300.0, delta=0.2, reduction="none"), valid_mask)
        if policy.use_third_order_spin
        else pred_pos_cur.new_tensor(0.0)
    )
    # V3.3/V3.4/V4.1 omega temporal dynamics consistency loss (properly normalized by 40 rad/s^2 & 12 rad/s
    # so it smoothly suppresses jitter without creating a 1200x gradient wall that traps omega near 0!)
    if T > 1:
        w_dyn_m = valid_mask[1:] * valid_mask[:-1] * (1.0 - sw_m[1:])
        dw_pred = state["omega"][1:] - state["omega"][:-1]
        dw_gt = gt["omega"][1:] - gt["omega"][:-1]
        l_w_dyn_kin = _masked_mean(
            F.huber_loss((dw_pred / 0.01 - state["omega_dot"][1:]) / 40.0, torch.zeros_like(dw_pred), delta=0.20, reduction="none"),
            w_dyn_m,
        )
        l_w_dyn_gt = _masked_mean(
            F.huber_loss((dw_pred - dw_gt) / 12.0, torch.zeros_like(dw_pred), delta=0.04, reduction="none"),
            w_dyn_m,
        )
        loss_w_dyn = 0.40 * l_w_dyn_kin + 2.0 * l_w_dyn_gt
    else:
        loss_w_dyn = pred_pos_cur.new_tensor(0.0)

    if use_quotient_loss:
        # V4.0 P1d: Smooth branch-cut-free C2 quotient-space geometry supervision (r, u^4, d*u^2, b*u^2)
        n0_gt_xy = gt["norm_cur_4"][..., 0, :2]
        n0_gt_norm = torch.clamp(torch.linalg.norm(n0_gt_xy, dim=-1, keepdim=True), min=1e-6)
        n0_u = n0_gt_xy / n0_gt_norm
        c0_gt, s0_gt = n0_u[..., 0], n0_u[..., 1]
        cos2_gt = c0_gt * c0_gt - s0_gt * s0_gt
        sin2_gt = 2.0 * c0_gt * s0_gt

        r_pred, u4_pred, du2_pred, bu2_pred = quotient_c2_invariants(
            state["r_A"], state["r_B"], state["dz_half"], state["cos2phi"], state["sin2phi"]
        )
        r_gt, u4_gt, du2_gt, bu2_gt = quotient_c2_invariants(
            gt["r1"], gt["r2"], gt["dz_half_12"], cos2_gt, sin2_gt
        )
        l_geom = (
            2.0 * _masked_mean(F.huber_loss(r_pred, r_gt, delta=0.02, reduction="none"), valid_mask)
            + 0.5 * _masked_mean(F.huber_loss(u4_pred, u4_gt, delta=0.20, reduction="none"), valid_mask)
            + 4.0 * _masked_mean(F.huber_loss(du2_pred, du2_gt, delta=0.02, reduction="none"), valid_mask)
            + 8.0 * _masked_mean(F.huber_loss(bu2_pred, bu2_gt, delta=0.01, reduction="none"), valid_mask)
        )
        geom_w = 3.0
    elif getattr(policy, "use_dual_geom", False):
        # V3.6 G1+G2: tight rectangular C2 geometry supervision (r_A, r_B, pair diff r_A-r_B, and dz_half)
        l_geom = (
            _masked_mean(F.huber_loss(state["r_A"], gt_r_A, delta=0.02, reduction="none"), valid_mask)
            + _masked_mean(F.huber_loss(state["r_B"], gt_r_B, delta=0.02, reduction="none"), valid_mask)
            + _masked_mean(
                F.huber_loss(state["r_A"] - state["r_B"], gt_r_A - gt_r_B, delta=0.02, reduction="none"),
                valid_mask,
            )
            + 2.0 * _masked_mean(F.huber_loss(state["dz_half"], gt_dz_half, delta=0.01, reduction="none"), valid_mask)
        )
        geom_w = 6.0
    else:
        l_geom = (
            _masked_mean(F.huber_loss(state["r_A"], gt_r_A, delta=0.05, reduction="none"), valid_mask)
            + _masked_mean(F.huber_loss(state["r_B"], gt_r_B, delta=0.05, reduction="none"), valid_mask)
            + _masked_mean(F.huber_loss(state["dz_half"], gt_dz_half, delta=0.03, reduction="none"), valid_mask)
        )
        geom_w = 2.0
    # Gentle L2 regularization on high-order spin derivatives to suppress noise amplification
    l_ho_reg = 0.02 * _masked_mean((state["omega_dot"] / 40.0) ** 2, valid_mask) + (
        0.04 * _masked_mean((state["omega_ddot"] / 300.0) ** 2, valid_mask) if policy.use_third_order_spin else 0.0
    )
    loss_kin = (
        2.0 * l_pc + 1.5 * l_pc_free + 1.8 * l_vr + 1.5 * l_ar
        + 5.0 * l_w + 1.2 * l_wd + 0.5 * l_wdd + loss_w_dyn + geom_w * l_geom + l_ho_reg
    )

    # L_aim_norm: angular-size normalized Huber loss on final aim (trains ResidualHead cleanly)
    aim_rad = out["final_aim_rad"]  # [T, B, 2]
    err_y_norm = wrap_angle(aim_rad[..., 0] - gt["best_dyaw"]) / gt["theta_w"]
    err_p_norm = (aim_rad[..., 1] - gt["best_dpitch"]) / gt["theta_h"]
    loss_aim = _masked_mean(
        F.huber_loss(err_y_norm, torch.zeros_like(err_y_norm), delta=1.0, reduction="none")
        + F.huber_loss(err_p_norm, torch.zeros_like(err_p_norm), delta=1.0, reduction="none"),
        accel_mask,
    )

    # V4.1 Pillar 3: End-to-end differentiable 4-plate ballistic lead & incidence supervision
    # Backpropagates exact 3D air-drag/ToF shooting angle error straight into state_head & GRU (zero argmin cut!)
    if getattr(policy, "use_ball_lead_loss", False) and "dyaw_4" in gt and "dyaw_4" in out["ball"]:
        gt_dy4_s = _gather_shifted_plates_tb(gt["dyaw_4"], s_tb, plate_dim=2)    # [T, B, 4]
        gt_dp4_s = _gather_shifted_plates_tb(gt["dpitch_4"], s_tb, plate_dim=2)  # [T, B, 4]
        gt_c4_s = _gather_shifted_plates_tb(gt["cos_4"], s_tb, plate_dim=2)      # [T, B, 4]
        front_w = (gt_c4_s > 0.25).to(valid_mask.dtype)
        b_dy_n = wrap_angle(out["ball"]["dyaw_4"] - gt_dy4_s) / gt["theta_w"].unsqueeze(-1)
        b_dp_n = (out["ball"]["dpitch_4"] - gt_dp4_s) / gt["theta_h"].unsqueeze(-1)
        l_ball_lead = _masked_mean(
            F.huber_loss(b_dy_n, torch.zeros_like(b_dy_n), delta=1.5, reduction="none")
            + F.huber_loss(b_dp_n, torch.zeros_like(b_dp_n), delta=1.5, reduction="none"),
            accel_mask.unsqueeze(-1) * front_w,
        )
        l_ball_cos = _masked_mean(
            F.huber_loss(out["ball"]["cos_inc_4"], gt_c4_s, delta=0.15, reduction="none"),
            valid_mask.unsqueeze(-1),
        )
        loss_ball_e2e = 0.35 * l_ball_lead + 0.50 * l_ball_cos
    else:
        loss_ball_e2e = pred_pos_cur.new_tensor(0.0)

    # Residual regularization: keep residual small overall, and extra calm on truly static targets
    res_rad = out["res_rad"]
    res_y_scale = max(float(getattr(policy, "res_max_yaw_rad", 0.05)), 0.02)
    res_p_scale = max(float(getattr(policy, "res_max_pitch_rad", 0.035)), 0.02)
    res_sq = (res_rad[..., 0] / res_y_scale) ** 2 + (res_rad[..., 1] / res_p_scale) ** 2
    res_w = 0.02 + 0.18 * gt["is_static_rel"]
    loss_res_reg = _masked_mean(res_w * res_sq, valid_mask)

    # L_fire: Soft-BCE (+ V4.1 Brier calibration) against Monte Carlo / Closed-Loop Replay P(hit)
    # 2.0x weighted on mode-switch transients, sharp reversals (|a| > 1.5), and opposing-slew Spin frames!
    base_fire_m = valid_mask * gt["fire_mask"] if "fire_mask" in gt else valid_mask
    hard_fire_extra = (a_mag > 1.5).to(valid_mask.dtype)
    if "gyro_z_L" in out:
        opp_slew = (
            (gt["omega"].abs() > 2.0) & ((out["gyro_z_L"].detach() * gt["omega"]) < -0.35 * gt["omega"].abs())
        ).to(valid_mask.dtype)
        hard_fire_extra = torch.clamp(hard_fire_extra + opp_slew, max=1.0)
    fire_mask = base_fire_m * (1.0 + 1.0 * sw_m + 1.0 * hard_fire_extra)
    fire_bce = F.binary_cross_entropy_with_logits(
        out["fire_prob_logit"], gt["p_hit_mc"], reduction="none"
    )
    if getattr(policy, "use_fire_v41", False):
        p_hat_f = torch.sigmoid(out["fire_prob_logit"])
        fire_bce = fire_bce + 0.35 * ((p_hat_f - gt["p_hit_mc"]) ** 2)
    loss_fire = _masked_mean(fire_bce, fire_mask)

    # Optional V3.5 M5 detached-mean heteroscedastic uncertainty NLL (zero gradient into state_head!)
    if "log_sigma" in out:
        log_sig = out["log_sigma"]  # [T, B, 4]
        var = torch.exp(2.0 * log_sig)
        e2_p = ((state["p_c"].detach() - gt["p_c_L"]) ** 2).mean(dim=-1)
        e2_v = ((state["v_rel"].detach() - gt["v_rel_L"]) ** 2).mean(dim=-1)
        e2_a = ((state["a_rel_xy"].detach() - gt["a_rel_xy_L"]) ** 2).mean(dim=-1)
        e2_w = (state["omega"].detach() - gt["omega"]) ** 2
        e2_all = torch.stack([e2_p, e2_v, e2_a, e2_w], dim=-1)
        nll = 0.5 * (e2_all / (var + 1e-6) + 2.0 * log_sig)
        loss_unc = _masked_mean(nll, valid_mask)
    else:
        loss_unc = pred_pos_cur.new_tensor(0.0)

    total = (
        1.0 * loss_cur4
        + 1.2 * loss_fut4
        + 1.0 * loss_kin
        + 0.6 * loss_aim
        + 1.0 * loss_ball_e2e
        + 1.0 * loss_res_reg
        + 0.8 * loss_fire
        + 0.15 * loss_unc
    )

    with torch.no_grad():
        phys_yaw_deg = torch.sqrt(
            _masked_mean(wrap_angle(out["ball"]["best_dyaw"] - gt["best_dyaw"]) ** 2, valid_mask)
        ).item() * (180.0 / math.pi)
        final_yaw_deg = torch.sqrt(
            _masked_mean(wrap_angle(aim_rad[..., 0] - gt["best_dyaw"]) ** 2, valid_mask)
        ).item() * (180.0 / math.pi)
        final_pitch_deg = torch.sqrt(
            _masked_mean((aim_rad[..., 1] - gt["best_dpitch"]) ** 2, valid_mask)
        ).item() * (180.0 / math.pi)
        p_hat = torch.sigmoid(out["fire_prob_logit"])
        fire_mae = _masked_mean((p_hat - gt["p_hit_mc"]).abs(), valid_mask).item()

    metrics = {
        "total": float(total.item()),
        "cur4": float(loss_cur4.item()),
        "fut4": float(loss_fut4.item()),
        "kin": float(loss_kin.item()),
        "aim": float(loss_aim.item()),
        "fire": float(loss_fire.item()),
        "phys_yaw_rmse_deg": phys_yaw_deg,
        "final_yaw_rmse_deg": final_yaw_deg,
        "final_pitch_rmse_deg": final_pitch_deg,
        "fire_prob_mae": fire_mae,
    }
    return total, metrics


def compute_model_b_loss(
    policy: V3PureNeural4PlatePolicy,
    out: dict,
    gt: dict[str, torch.Tensor],
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute sequence-consistent C4 loss for Model B (Pure-Neural 4-Plate Multi-Head + Selector).
    """
    leads_4 = out["leads_4_rad"]  # [T, B, 4, 2]
    cos_4 = out["cos_4"]          # [T, B, 4]
    sel_logits = out["sel_logits"]  # [T, B, 4]
    T, B = valid_mask.shape

    gt_leads_4 = torch.stack([gt["dyaw_4"], gt["dpitch_4"]], dim=-1)  # [T, B, 4, 2]

    with torch.no_grad():
        seq_costs = []
        m_denom = torch.clamp(valid_mask.sum(dim=0), min=1.0)
        for s in range(4):
            gl = torch.roll(gt_leads_4, shifts=-s, dims=2)
            gc = torch.roll(gt["cos_4"], shifts=-s, dims=2)
            l_err = F.huber_loss(leads_4, gl, delta=0.08, reduction="none").sum(dim=(-1, -2))
            c_err = ((cos_4 - gc) ** 2).sum(dim=-1)
            seq_costs.append(((l_err + 0.25 * c_err) * valid_mask).sum(dim=0) / m_denom)
        s_star = torch.argmin(torch.stack(seq_costs, dim=0), dim=0)  # [B]

    gt_leads_s = _gather_shifted_plates(gt_leads_4, s_star, plate_dim=2)
    gt_cos_s = _gather_shifted_plates(gt["cos_4"], s_star, plate_dim=2)
    gt_best_s = (gt["best_idx"] - s_star.unsqueeze(0)) % 4  # [T, B]

    # Normalized Huber on all 4 plates (heavier weight on face-on plates)
    face_w = torch.clamp(gt_cos_s, min=0.0) + 0.25  # [T, B, 4]
    ey = (leads_4[..., 0] - gt_leads_s[..., 0]) / gt["theta_w"].unsqueeze(-1)
    ep = (leads_4[..., 1] - gt_leads_s[..., 1]) / gt["theta_h"].unsqueeze(-1)
    loss_leads = _masked_mean(
        face_w * (
            F.huber_loss(ey, torch.zeros_like(ey), delta=1.0, reduction="none")
            + F.huber_loss(ep, torch.zeros_like(ep), delta=1.0, reduction="none")
        ),
        valid_mask,
    )
    loss_cos = _masked_mean(F.mse_loss(cos_4, gt_cos_s, reduction="none"), valid_mask)
    ce = F.cross_entropy(sel_logits.reshape(-1, 4), gt_best_s.reshape(-1), reduction="none").view(T, B)
    loss_sel = _masked_mean(ce, valid_mask)

    loss_aux = _masked_mean(F.huber_loss(out["est_pred"][..., :13], gt["est_target13"], delta=0.2, reduction="none"), valid_mask)
    fire_mask = valid_mask * gt["fire_mask"] if "fire_mask" in gt else valid_mask
    loss_fire = _masked_mean(
        F.binary_cross_entropy_with_logits(out["fire_prob_logit"], gt["p_hit_mc"], reduction="none"),
        fire_mask,
    )

    total = 1.5 * loss_leads + 0.5 * loss_cos + 0.8 * loss_sel + 0.5 * loss_aux + 0.8 * loss_fire

    with torch.no_grad():
        aim_rad = out["final_aim_rad"]
        final_yaw_deg = torch.sqrt(
            _masked_mean((aim_rad[..., 0] - gt["best_dyaw"]) ** 2, valid_mask)
        ).item() * (180.0 / math.pi)
        final_pitch_deg = torch.sqrt(
            _masked_mean((aim_rad[..., 1] - gt["best_dpitch"]) ** 2, valid_mask)
        ).item() * (180.0 / math.pi)
        sel_acc = _masked_mean((out["best_idx"] == gt_best_s).float(), valid_mask).item()
        fire_mae = _masked_mean((torch.sigmoid(out["fire_prob_logit"]) - gt["p_hit_mc"]).abs(), valid_mask).item()

    metrics = {
        "total": float(total.item()),
        "leads": float(loss_leads.item()),
        "sel": float(loss_sel.item()),
        "fire": float(loss_fire.item()),
        "sel_acc": sel_acc,
        "final_yaw_rmse_deg": final_yaw_deg,
        "final_pitch_rmse_deg": final_pitch_deg,
        "fire_prob_mae": fire_mae,
    }
    return total, metrics
