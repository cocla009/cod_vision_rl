"""
V3 Neural-Physics 4-Plate Hybrid (Model A) & Pure-Neural 4-Plate Multi-Head (Model B).

100% Sim2Real Legal:
  - Input: exact 78-dim real sensor observation (tri-plate Top-3 + IMU + encoders + fire state).
  - Zero world absolute yaw; constructs exact gravity-aligned level frame L(t) solely from
    IMU g_body (obs[60:63]) and nominal URDF camera-to-pivot offset.
  - Output contract (ONNX):
      (obs [1, 78], h_in [1, 1, num_layers * gru_hidden])
        -> (action_mean [1, 3], est_pred [1, 15], h_out [1, 1, num_layers * gru_hidden])
    Fully compatible with existing [1, B, H] evaluators (eval_deterministic, sim2sim_mujoco).
"""
from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.networks import RunningObsNormalizer
from train.v3_ballistics_cfg import (
    DT_AIM_FF_MAX_S,
    DEFAULT_BALLISTICS_CFG as _BALLISTICS_CFG,
)


# Nominal camera optical center in pitch_link frame (+X fwd, +Y left, +Z up), from configs/robot_config.yaml
CAM_OFFSET_NOM = (0.1650, -0.0174, -0.0097)  # Legacy V3.0-V3.6 default (kept for archived checkpoint compatibility)
# Exact pivot-relative camera optical center matching sim/virtual_vision.py:L45 (cam_p[1] - 0.0350)
CAM_OFFSET_PIVOT_NOM = (0.1650, -0.0524, -0.0097)
# Exact IMU lever arm in pitch_link frame matching sim/dm4310_gimbal.py:L268
R_IMU_PITCH = (-0.0455, 0.0, 0.0031)
# Shared ballistic / selection constants (single source of truth: v3_ballistics_cfg.py)
MUZZLE_FWD_M = _BALLISTICS_CFG.muzzle_fwd_m
GRAVITY_MS2 = _BALLISTICS_CFG.gravity_ms2
AIR_DRAG_K_NOM = _BALLISTICS_CFG.air_drag_k_nom
V_BULLET_NOM = _BALLISTICS_CFG.v_bullet_nom
PITCH_MIN_RAD = _BALLISTICS_CFG.pitch_min_rad
PITCH_MAX_RAD = _BALLISTICS_CFG.pitch_max_rad
COS_INC_65 = _BALLISTICS_CFG.cos_inc_65
SLOW_W_MAX = _BALLISTICS_CFG.slow_w_max
HYST_GAIN = _BALLISTICS_CFG.hyst_gain
HYST_FRONT_LO = _BALLISTICS_CFG.hyst_front_lo
HYST_FRONT_SPAN = _BALLISTICS_CFG.hyst_front_span
HYST_ANG_SIGMA = _BALLISTICS_CFG.hyst_ang_sigma


def singer_disp_coeff(dt: torch.Tensor, tau_singer: float = 0.18) -> torch.Tensor:
    """
    V4.0 P1c: Smooth Singer acceleration displacement kernel:
      B_tau(T) = tau^2 * (exp(-T/tau) + T/tau - 1)
    Uses 4th-order Taylor expansion for T/tau < 1e-3 to eliminate cancellation near T=0.
    ONNX opset 17 native, C-infinity smooth everywhere for T >= 0.
    """
    tau = max(float(tau_singer), 1e-3)
    dt_pos = torch.clamp(dt, min=0.0)
    u = dt_pos / tau
    exact = (tau * tau) * (torch.exp(-u) + u - 1.0)
    taylor = dt_pos * dt_pos * (0.5 - u / 6.0 + (u * u) / 24.0)
    return torch.where(u < 1e-3, taylor, exact)


def _rot_from_elev_roll_dpsi(
    elev: torch.Tensor,
    roll: torch.Tensor,
    dpsi: torch.Tensor,
) -> torch.Tensor:
    """
    Build exact rotation matrix R_Lnow_Bexp = R_z(-dpsi) @ R_y(-elev) @ R_x(roll)
    mapping vectors from exposure body frame B(t_exp) into current level frame L(t).
    Args:
      elev, roll, dpsi: [..., 1] or [...]
    Returns:
      R_vis: [..., 3, 3]
    """
    e = elev.squeeze(-1) if elev.ndim > 1 and elev.shape[-1] == 1 else elev
    r = roll.squeeze(-1) if roll.ndim > 1 and roll.shape[-1] == 1 else roll
    dp = dpsi.squeeze(-1) if dpsi.ndim > 1 and dpsi.shape[-1] == 1 else dpsi

    sp = torch.sin(e)
    cp = torch.cos(e)
    sr = torch.sin(r)
    cr = torch.cos(r)
    cd = torch.cos(dp)
    sd = torch.sin(dp)
    zeros = torch.zeros_like(cp)

    row0 = torch.stack([cp, -sp * sr, -sp * cr], dim=-1)
    row1 = torch.stack([zeros, cr, -sr], dim=-1)
    row2 = torch.stack([sp, cp * sr, cp * cr], dim=-1)

    cd_u = cd.unsqueeze(-1)
    sd_u = sd.unsqueeze(-1)
    r0_rot = cd_u * row0 + sd_u * row1
    r1_rot = -sd_u * row0 + cd_u * row1
    return torch.stack([r0_rot, r1_rot, row2], dim=-2)


def level_frame_from_gbody(g_body: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Recover current gimbal (elev, roll) and exact rotation matrix R_LB (body -> level frame L)
    solely from unit gravity vector g_body = -R_wb[..., 2, :] = [-sin(e), -cos(e)sin(r), -cos(e)cos(r)].

    In L(t):
      +Z_L = world +Z (up), gravity = [0, 0, -g]
      +X_L = horizontal projection of current barrel (gimbal yaw_L == 0)
      R_LB = Ry(-elev) @ Rx(roll) = Rz(-yaw) @ R_wb

    Args:
      g_body: [..., 3]
    Returns:
      R_LB: [..., 3, 3]
      elev: [...]
      roll: [...]
    """
    g_norm = torch.clamp(torch.linalg.norm(g_body, dim=-1, keepdim=True), min=1e-6)
    g = g_body / g_norm

    sp = torch.clamp(-g[..., 0], -0.999, 0.999)
    elev = torch.asin(sp)
    cp = torch.sqrt(torch.clamp(1.0 - sp * sp, min=1e-6))

    # Avoid exact (0, 0) in atan2
    ny = -g[..., 1]
    nz = -g[..., 2]
    roll = torch.atan2(ny, torch.where(nz.abs() < 1e-6, torch.full_like(nz, 1e-6), nz))
    cr = torch.cos(roll)
    sr = torch.sin(roll)

    zeros = torch.zeros_like(cp)
    row0 = torch.stack([cp, -sp * sr, -sp * cr], dim=-1)
    row1 = torch.stack([zeros, cr, -sr], dim=-1)
    row2 = torch.stack([sp, cp * sr, cp * cr], dim=-1)
    R_LB = torch.stack([row0, row1, row2], dim=-2)
    return R_LB, elev, roll


def compute_dual_plate_geometry(
    p1_L: torch.Tensor,
    n1_L: torch.Tensor,
    valid1: torch.Tensor,
    p2_L: torch.Tensor,
    n2_L: torch.Tensor,
    valid2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    V3.6 G1: Zero-parameter exact single-frame rectangular geometry observer in L(t) (100% Sim2Real legal).
    When two adjacent 90-deg plates (Plate 1 & Plate 2) are simultaneously visible:
      d12 = p1_L - p2_L = r1 * n1_xy - r2 * n2_xy + [0, 0, z1 - z2]
    Solves the exact 2x2 oblique-normal projection for (r1_vis, r2_vis) and height difference dz_vis = z1 - z2.
    Returns: (r1_vis, r2_vis, dz_vis, dual_ok_mask) each [..., 1].
    """
    n1_xy_raw = n1_L[..., 0:2]
    n2_xy_raw = n2_L[..., 0:2]
    n1_norm = torch.sqrt(n1_xy_raw[..., 0:1] ** 2 + n1_xy_raw[..., 1:2] ** 2 + 1e-8)
    n2_norm = torch.sqrt(n2_xy_raw[..., 0:1] ** 2 + n2_xy_raw[..., 1:2] ** 2 + 1e-8)
    n1_xy = n1_xy_raw / torch.clamp(n1_norm, min=1e-4)
    n2_xy = n2_xy_raw / torch.clamp(n2_norm, min=1e-4)

    c = (n1_xy * n2_xy).sum(dim=-1, keepdim=True)  # ~0 for adjacent 90-deg plates
    dual_ok = (valid1 > 0.5) & (valid2 > 0.5) & (c.abs() < 0.45) & (n1_norm > 0.25) & (n2_norm > 0.25)

    d12_xy = p1_L[..., 0:2] - p2_L[..., 0:2]
    b1 = (d12_xy * n1_xy).sum(dim=-1, keepdim=True)
    b2 = -(d12_xy * n2_xy).sum(dim=-1, keepdim=True)
    denom = torch.clamp(1.0 - c * c, min=0.5)
    r1_vis = torch.clamp((b1 + c * b2) / denom, min=0.14, max=0.45)
    r2_vis = torch.clamp((b2 + c * b1) / denom, min=0.14, max=0.45)
    dz_vis = torch.clamp(p1_L[..., 2:3] - p2_L[..., 2:3], min=-0.16, max=0.16)

    zeros = torch.zeros_like(r1_vis)
    return (
        torch.where(dual_ok, r1_vis, zeros),
        torch.where(dual_ok, r2_vis, zeros),
        torch.where(dual_ok, dz_vis, zeros),
        dual_ok.to(r1_vis.dtype),
    )


def build_level_geo_features(
    obs: torch.Tensor,
    R_LB: torch.Tensor,
    cam_off: torch.Tensor,
    include_imu_accel: bool = False,
    include_dual_geom: bool = False,
) -> torch.Tensor:
    """
    Zero-parameter Sim2Real-legal geometric pre-encoding (21, 24, or 28 dims):
      For each of the 3 visible plates:
        p_L / 8.0 (3) = R_LB @ (pnp_pos_cam + cam_off) / 8.0, masked by valid
        n_L       (3) = R_LB @ pnp_normal_cam, masked by valid
      Plus level-frame gyro * 0.2 (3) = R_LB @ (obs[63:66])
      Optional V3.5 M1: gravity-subtracted level-frame IMU accel / 5.0 (3)
      Optional V3.6 G1: dual-plate exact rectangular geometry [r1_vis/0.4, r2_vis/0.4, dz_vis/0.1, dual_ok] (4)
    """
    feats = []
    p_L_list, n_L_list, v_list = [], [], []
    for base in (0, 18, 36):
        p_c = obs[..., base + 8 : base + 11] * 8.0 + cam_off
        n_c = obs[..., base + 11 : base + 14]
        valid = obs[..., base + 17 : base + 18]
        p_L = torch.einsum("...ij,...j->...i", R_LB, p_c) * valid
        n_L = torch.einsum("...ij,...j->...i", R_LB, n_c) * valid
        p_L_list.append(p_L)
        n_L_list.append(n_L)
        v_list.append(valid)
        feats.append(p_L / 8.0)
        feats.append(n_L)
    gyro_L = torch.einsum("...ij,...j->...i", R_LB, obs[..., 63:66])
    feats.append(gyro_L)
    if include_imu_accel:
        accel_sf_L = torch.einsum("...ij,...j->...i", R_LB, obs[..., 66:69] * 10.0)
        g_up = accel_sf_L.new_tensor([0.0, 0.0, GRAVITY_MS2])
        a_imu_L = torch.clamp((accel_sf_L - g_up) / 5.0, min=-2.0, max=2.0)
        feats.append(a_imu_L)
    if include_dual_geom:
        r1_v, r2_v, dz_v, d_ok = compute_dual_plate_geometry(
            p_L_list[0], n_L_list[0], v_list[0], p_L_list[1], n_L_list[1], v_list[1]
        )
        feats.extend([r1_v / 0.4, r2_v / 0.4, dz_v / 0.1, d_ok])
    return torch.cat(feats, dim=-1)  # [..., 21, 24, or 28]


def decode_physical_state(
    raw: torch.Tensor,
    p_anchor_L: torch.Tensor | None = None,
    valid1: torch.Tensor | None = None,
    use_third_order_spin: bool = True,
    p1_L: torch.Tensor | None = None,
    n1_horiz: torch.Tensor | None = None,
    use_geom_anchor: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Decode 19-dim unconstrained state head output into smooth physical quantities in L(t).

    Layout of raw [..., 19]:
      0:3   p_c_delta (bounded +/-0.50m refinement around Plate 1 anchor p_anchor_L -> prevents
            OOD depth pull-back at 5.5-7.5m in MuJoCo while covering 100% of PnP flips & r1/r2!)
      3:6   v_rel (m/s, linear * 3.0)
      6:8   a_rel_xy (m/s^2, 5.0 * tanh)
      8:10  (sin2phi, cos2phi) unit vector -> phi in [-pi/2, pi/2)
      10    omega (rad/s, 13.0 * tanh)
      11    omega_dot (rad/s^2, 45.0 * tanh)
      12    omega_ddot (rad/s^3, 320.0 * tanh, masked if 2nd-order ablation)
      13:15 r_A, r_B (m, in [0.16, 0.42])
      15    dz_half = (z_A - z_B)/2 (m, in [-0.08, 0.08])
      16:19 p_c_free (dedicated GRU dead-reckoning center predictor for valid1==0 dropouts!)
    """
    v_rel = raw[..., 3:6] * 3.0
    a_rel_xy = 5.0 * torch.tanh(raw[..., 6:8])

    sc2 = raw[..., 8:10]
    sc2_norm = torch.clamp(torch.linalg.norm(sc2, dim=-1, keepdim=True), min=1e-6)
    sc2_u = sc2 / sc2_norm
    sin2phi = sc2_u[..., 0]
    cos2phi = sc2_u[..., 1]
    phi = 0.5 * torch.atan2(sin2phi, cos2phi)

    omega = 13.0 * torch.tanh(raw[..., 10])
    omega_dot = 45.0 * torch.tanh(raw[..., 11])
    if use_third_order_spin:
        omega_ddot = 320.0 * torch.tanh(raw[..., 12])
    else:
        omega_ddot = torch.zeros_like(omega)

    r_ab = 0.16 + 0.26 * torch.sigmoid(raw[..., 13:15])
    r_A = r_ab[..., 0]
    r_B = r_ab[..., 1]
    dz_half = 0.08 * torch.tanh(raw[..., 15])

    p_c_free = raw[..., 16:19] * 4.0 if raw.shape[-1] >= 19 else raw[..., 0:3] * 4.0
    if use_geom_anchor and p1_L is not None and n1_horiz is not None and valid1 is not None:
        # V3.6 G2: Branch-cut-free C2 self-consistent center anchor using predicted (r_A, r_B, dz_half)!
        # w_A = cos^2(angle(n1, phi)) is 1.0 on Pair A {0,2} and 0.0 on Pair B {1,3} (exact under 180-deg flip!).
        dot_a = n1_horiz[..., 0] * torch.cos(phi) + n1_horiz[..., 1] * torch.sin(phi)
        w_A = dot_a * dot_a
        r_cur = w_A * r_A + (1.0 - w_A) * r_B
        dz_cur = (2.0 * w_A - 1.0) * dz_half
        zeros_z = torch.zeros_like(dz_cur)
        dz_vec = torch.stack([zeros_z, zeros_z, dz_cur], dim=-1)
        p_anc_geom = (p1_L - r_cur.unsqueeze(-1) * n1_horiz - dz_vec) * valid1
        p_c_anchored = p_anc_geom + 0.50 * torch.tanh(raw[..., 0:3])
        p_c = valid1 * p_c_anchored + (1.0 - valid1) * p_c_free
    elif p_anchor_L is not None and valid1 is not None:
        p_c_anchored = p_anchor_L + 0.50 * torch.tanh(raw[..., 0:3])
        p_c = valid1 * p_c_anchored + (1.0 - valid1) * p_c_free
    else:
        p_c = p_c_free

    # Normalized compact vector for downstream heads (16 dims)
    state_vec = torch.cat(
        [
            p_c / 8.0,
            v_rel / 4.0,
            a_rel_xy / 5.0,
            sc2_u,
            (omega / 12.0).unsqueeze(-1),
            (omega_dot / 40.0).unsqueeze(-1),
            (omega_ddot / 300.0).unsqueeze(-1),
            r_ab / 0.4,
            (dz_half / 0.08).unsqueeze(-1),
        ],
        dim=-1,
    )

    return {
        "p_c": p_c,
        "p_c_free": p_c_free,
        "v_rel": v_rel,
        "a_rel_xy": a_rel_xy,
        "sin2phi": sin2phi,
        "cos2phi": cos2phi,
        "phi": phi,
        "omega": omega,
        "omega_dot": omega_dot,
        "omega_ddot": omega_ddot,
        "r_A": r_A,
        "r_B": r_B,
        "dz_half": dz_half,
        "state_vec": state_vec,
    }


def predict_4plates_in_level_frame(
    state: dict[str, torch.Tensor],
    dt: torch.Tensor,
    dt_acc_max: float = 0.25,
    use_singer_acc: bool = False,
    tau_singer: float = 0.18,
    no_spin_acc: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Differentiably extrapolate all 4 armor plates in L(t) at future time t + dt.
    Args:
      state:          decoded dict from decode_physical_state; leading shape [...]
      dt:             [..., 4] or [..., 1] seconds (>= 0)
      dt_acc_max:     horizon clamp for quadratic translational acceleration term (0.16s in V3.5/V3.6)
      use_singer_acc: V4.0 P1c smooth Singer translational acceleration kernel B_tau(dt)
      tau_singer:     Singer decorrelation time constant (s), default 0.18s
    Returns:
      pos_4:  [..., 4, 3]
      norm_4: [..., 4, 3]
      yaw_4:  [..., 4]
    """
    dt_eff = torch.clamp(dt, min=0.0, max=0.25)
    dt2 = 0.5 * dt_eff * dt_eff
    dt3 = (1.0 / 6.0) * dt_eff * dt_eff * dt_eff
    if use_singer_acc:
        acc_coeff = singer_disp_coeff(torch.clamp(dt, min=0.0, max=0.45), tau_singer=tau_singer)
    else:
        dt_acc = torch.clamp(dt, min=0.0, max=float(dt_acc_max))
        acc_coeff = 0.5 * dt_acc * dt_acc

    if no_spin_acc:
        dtheta = state["omega"].unsqueeze(-1) * dt
    else:
        dtheta = (
            state["omega"].unsqueeze(-1) * dt
            + state["omega_dot"].unsqueeze(-1) * dt2
            + state["omega_ddot"].unsqueeze(-1) * dt3
        )

    offsets = dt.new_tensor([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi])
    theta = state["phi"].unsqueeze(-1) + offsets + dtheta  # [..., 4]
    ct = torch.cos(theta)
    st = torch.sin(theta)

    r_A, r_B = state["r_A"], state["r_B"]
    r_4 = torch.stack([r_A, r_B, r_A, r_B], dim=-1)  # [..., 4]
    dz = state["dz_half"]
    dz_4 = torch.stack([dz, -dz, dz, -dz], dim=-1)  # [..., 4]

    a_3d = torch.cat([state["a_rel_xy"], torch.zeros_like(state["a_rel_xy"][..., :1])], dim=-1)
    c_pos = (
        state["p_c"].unsqueeze(-2)
        + state["v_rel"].unsqueeze(-2) * dt.unsqueeze(-1)
        + a_3d.unsqueeze(-2) * acc_coeff.unsqueeze(-1)
    )  # [..., 4, 3]

    px = c_pos[..., 0] + r_4 * ct
    py = c_pos[..., 1] + r_4 * st
    pz = c_pos[..., 2] + dz_4
    pos_4 = torch.stack([px, py, pz], dim=-1)
    norm_4 = torch.stack([ct, st, torch.zeros_like(ct)], dim=-1)
    return pos_4, norm_4, theta


def _solve_4plate_ballistics_single_ff(
    state: dict[str, torch.Tensor],
    elev_cur: torch.Tensor,
    ff: float,
    dt_acc_max: float,
    use_singer_acc: bool,
    tau_singer: float,
    v_bullet_nom: float,
    pitch_min_rad: float,
    pitch_max_rad: float,
) -> dict[str, torch.Tensor]:
    """
    Original single-feedforward 4-step iterative air-drag ballistic solver for all 4 plates.
    Kept operation-for-operation identical to the legacy implementation so that the
    equal-axis path (ff_yaw == ff_pitch) is bit-exact with older exported graphs.
    """
    lead_shape = elev_cur.shape
    tof = elev_cur.new_full(lead_shape + (4,), 0.12)

    for _ in range(4):
        pos_4, _norm_4, _ = predict_4plates_in_level_frame(
            state, tof + ff, dt_acc_max=dt_acc_max, use_singer_acc=use_singer_acc, tau_singer=tau_singer
        )
        horiz_raw = torch.clamp(
            torch.sqrt(pos_4[..., 0] * pos_4[..., 0] + pos_4[..., 1] * pos_4[..., 1] + 1e-10),
            min=0.15,
        )
        dz = pos_4[..., 2] + 0.5 * GRAVITY_MS2 * tof * tof
        elev_est = torch.atan2(dz, horiz_raw)
        horiz_flight = torch.clamp(horiz_raw - MUZZLE_FWD_M * torch.cos(elev_est), min=0.05)
        v_h = torch.clamp(v_bullet_nom * torch.cos(elev_est), min=10.0)
        kx = torch.clamp(AIR_DRAG_K_NOM * horiz_flight, min=1e-5, max=2.0)
        tof = (torch.exp(kx) - 1.0) / (AIR_DRAG_K_NOM * v_h)
        tof = torch.clamp(tof, min=0.01, max=0.45)

    pos_4, norm_4, _ = predict_4plates_in_level_frame(
        state, tof + ff, dt_acc_max=dt_acc_max, use_singer_acc=use_singer_acc, tau_singer=tau_singer
    )
    horiz_raw = torch.clamp(
        torch.sqrt(pos_4[..., 0] * pos_4[..., 0] + pos_4[..., 1] * pos_4[..., 1] + 1e-10),
        min=0.15,
    )
    dz = pos_4[..., 2] + 0.5 * GRAVITY_MS2 * tof * tof
    dyaw_4 = torch.atan2(pos_4[..., 1], pos_4[..., 0])
    elev_4 = torch.clamp(torch.atan2(dz, horiz_raw), pitch_min_rad, pitch_max_rad)
    dpitch_4 = elev_4 - elev_cur.unsqueeze(-1)

    p_norm = torch.clamp(torch.linalg.norm(pos_4, dim=-1, keepdim=True), min=1e-6)
    cos_inc_4 = (-(pos_4 / p_norm) * norm_4).sum(dim=-1)
    return {
        "dyaw_4": dyaw_4,
        "dpitch_4": dpitch_4,
        "tof": tof,
        "pos_4": pos_4,
        "norm_4": norm_4,
        "cos_inc_4": cos_inc_4,
    }


def compute_fire_warm_sequence(
    obs_seq: torch.Tensor,
    warm_rem_in: torch.Tensor,
    fire_warm_window_s: float = 0.120,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-parameter ONNX-native causal tracker for dual-state cold/warm fire delay.
    Tracks remaining warm window time (s) initialized to 0.0 (= COLD at episode start / reset).
    Detects executed shots identically in SIM and REAL via obs[..., 74] > 0.70 (cooldown >= 4).

    Args:
      obs_seq:     [T, B, 78]
      warm_rem_in: [1, B, 1] remaining warm window (s)
    Returns:
      is_warm_seq:  [T, B] float32 (1.0 = warm burst delay, 0.0 = cold first-shot delay)
      warm_rem_out: [1, B, 1] updated remaining warm window (s)
    """
    T = obs_seq.shape[0]
    w_rem = warm_rem_in[0]  # [B, 1]
    cd_all = obs_seq[..., 74:75]  # [T, B, 1]
    w_win = float(max(fire_warm_window_s, 0.01))
    w_reset = torch.full_like(w_rem, w_win)
    is_warm_list = []
    for t in range(T):
        just_fired = cd_all[t] > 0.70
        w_dec = torch.clamp(w_rem - 0.01, min=0.0)
        w_rem = torch.where(just_fired, w_reset, w_dec)
        is_warm_list.append((w_rem > 1e-4).to(obs_seq.dtype).squeeze(-1))
    is_warm_seq = torch.stack(is_warm_list, dim=0)  # [T, B]
    return is_warm_seq, w_rem.unsqueeze(0)


def differentiable_4plate_ballistics(
    state: dict[str, torch.Tensor],
    elev_cur: torch.Tensor,
    beta_lookahead: float = 0.0,
    dt_slew: float = 0.03,
    use_plate_hyst: bool = False,
    use_front_gate: bool = False,
    dt_acc_max: float = 0.25,
    use_singer_acc: bool = False,
    tau_singer: float = 0.18,
    dt_aim_ff: float = 0.0,
    dt_aim_ff_yaw: float | None = None,
    dt_aim_ff_pitch: float | None = None,
    slow_w_max: float = _BALLISTICS_CFG.slow_w_max,
    hyst_gain: float = _BALLISTICS_CFG.hyst_gain,
    v_bullet_nom: float = _BALLISTICS_CFG.v_bullet_nom,
    pitch_min_rad: float = _BALLISTICS_CFG.pitch_min_rad,
    pitch_max_rad: float = _BALLISTICS_CFG.pitch_max_rad,
    center_lock_lo_rads: float = 0.0,
    center_lock_hi_rads: float = 0.0,
    center_lock_v_deadband_ms: float = 0.0,
    center_lock_no_acc: bool = False,
    leaving_angle_deg: float = 0.0,
    dt_fire_est: torch.Tensor | None = None,
    gyro_z_L: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """
    Zero-parameter ONNX-native 4-step iterative air-drag ballistic solver for all 4 plates in L(t).
    Matches sim/ballistics.py physics identically under constant nominal bullet speed (24.5 m/s)
    and air drag (k = 0.019 1/m). Optional dt_aim_ff (e.g. 0.025s in V4.1) analytically compensates
    for actuator delay + DM4310 PD servo ramp-tracking lag + trigger-to-exit delay while keeping
    gravity drop strictly over projectile flight time tof.

    Split-axis feedforward:
      - dt_aim_ff_yaw / dt_aim_ff_pitch (None -> fallback to dt_aim_ff) allow asymmetric Yaw/Pitch
        servo-lag compensation (e.g. real robot ~60-90 ms Yaw vs ~30 ms Pitch).
      - When ff_yaw == ff_pitch the legacy single-extrapolation path is used verbatim (bit-exact).
      - Otherwise Yaw leads are evaluated at tof + ff_yaw and Pitch leads at tof + ff_pitch, while
        the gravity-drop compensation term still uses only the projectile flight time tof.
    """
    if slow_w_max is None:
        slow_w_max = _BALLISTICS_CFG.slow_w_max
    if hyst_gain is None:
        hyst_gain = _BALLISTICS_CFG.hyst_gain
    if v_bullet_nom is None:
        v_bullet_nom = _BALLISTICS_CFG.v_bullet_nom
    if pitch_min_rad is None:
        pitch_min_rad = _BALLISTICS_CFG.pitch_min_rad
    if pitch_max_rad is None:
        pitch_max_rad = _BALLISTICS_CFG.pitch_max_rad

    ff_yaw = float(max(0.0, dt_aim_ff if dt_aim_ff_yaw is None else dt_aim_ff_yaw))
    ff_pitch = float(max(0.0, dt_aim_ff if dt_aim_ff_pitch is None else dt_aim_ff_pitch))

    if ff_yaw == ff_pitch:
        # Legacy single-extrapolation path (bit-exact with pre-split implementation)
        ff = ff_yaw
        sol = _solve_4plate_ballistics_single_ff(
            state, elev_cur, ff, dt_acc_max, use_singer_acc, tau_singer,
            v_bullet_nom, pitch_min_rad, pitch_max_rad,
        )
        dyaw_4 = sol["dyaw_4"]
        dpitch_4 = sol["dpitch_4"]
        tof = sol["tof"]
        pos_4 = sol["pos_4"]
        norm_4 = sol["norm_4"]
        cos_inc_4 = sol["cos_inc_4"]
        ff_lookahead = ff
    else:
        # Split-axis path: shared projectile flight time tof, Yaw evaluated at tof + ff_yaw
        # while Pitch is evaluated at tof + ff_pitch (gravity drop still uses only tof).
        # During tof iteration horizontal range comes from the Yaw-time prediction and height
        # from the Pitch-time prediction so both axes contribute consistently.
        lead_shape = elev_cur.shape
        tof = elev_cur.new_full(lead_shape + (4,), 0.12)
        for _ in range(4):
            pos_y, _norm_y, _ = predict_4plates_in_level_frame(
                state, tof + ff_yaw, dt_acc_max=dt_acc_max, use_singer_acc=use_singer_acc, tau_singer=tau_singer
            )
            pos_p, _norm_p, _ = predict_4plates_in_level_frame(
                state, tof + ff_pitch, dt_acc_max=dt_acc_max, use_singer_acc=use_singer_acc, tau_singer=tau_singer
            )
            horiz_raw = torch.clamp(
                torch.sqrt(pos_y[..., 0] * pos_y[..., 0] + pos_y[..., 1] * pos_y[..., 1] + 1e-10),
                min=0.15,
            )
            dz = pos_p[..., 2] + 0.5 * GRAVITY_MS2 * tof * tof
            elev_est = torch.atan2(dz, horiz_raw)
            horiz_flight = torch.clamp(horiz_raw - MUZZLE_FWD_M * torch.cos(elev_est), min=0.05)
            v_h = torch.clamp(v_bullet_nom * torch.cos(elev_est), min=10.0)
            kx = torch.clamp(AIR_DRAG_K_NOM * horiz_flight, min=1e-5, max=2.0)
            tof = (torch.exp(kx) - 1.0) / (AIR_DRAG_K_NOM * v_h)
            tof = torch.clamp(tof, min=0.01, max=0.45)

        pos_y, _norm_y, _ = predict_4plates_in_level_frame(
            state, tof + ff_yaw, dt_acc_max=dt_acc_max, use_singer_acc=use_singer_acc, tau_singer=tau_singer
        )
        pos_4, norm_4, _ = predict_4plates_in_level_frame(
            state, tof + ff_pitch, dt_acc_max=dt_acc_max, use_singer_acc=use_singer_acc, tau_singer=tau_singer
        )
        horiz_raw = torch.clamp(
            torch.sqrt(pos_4[..., 0] * pos_4[..., 0] + pos_4[..., 1] * pos_4[..., 1] + 1e-10),
            min=0.15,
        )
        dz = pos_4[..., 2] + 0.5 * GRAVITY_MS2 * tof * tof
        dyaw_4 = torch.atan2(pos_y[..., 1], pos_y[..., 0])
        elev_4 = torch.clamp(torch.atan2(dz, horiz_raw), pitch_min_rad, pitch_max_rad)
        dpitch_4 = elev_4 - elev_cur.unsqueeze(-1)
        p_norm = torch.clamp(torch.linalg.norm(pos_4, dim=-1, keepdim=True), min=1e-6)
        cos_inc_4 = (-(pos_4 / p_norm) * norm_4).sum(dim=-1)
        ff_lookahead = ff_pitch

    valid_face = cos_inc_4 > _BALLISTICS_CFG.cos_inc_65

    if beta_lookahead > 0.0:
        pos_f, norm_f, _ = predict_4plates_in_level_frame(
            state,
            tof + ff_lookahead + dt_slew,
            dt_acc_max=dt_acc_max,
            use_singer_acc=use_singer_acc,
            tau_singer=tau_singer,
        )
        pf_norm = torch.clamp(torch.linalg.norm(pos_f, dim=-1, keepdim=True), min=1e-6)
        cos_inc_f = (-(pos_f / pf_norm) * norm_f).sum(dim=-1)
        cos_score = (1.0 - beta_lookahead) * cos_inc_4 + beta_lookahead * cos_inc_f
    else:
        cos_score = cos_inc_4

    ang_err_4 = torch.sqrt(dyaw_4 * dyaw_4 + dpitch_4 * dpitch_4 + 1e-10)
    invalid_pen = torch.where(valid_face, torch.zeros_like(cos_score), torch.full_like(cos_score, 10.0))
    # Optional asymmetric coming/leaving angle gate (inspired by sp_vision_25):
    # d(cos_inc)/dt = omega * (u_view_x * norm_y - u_view_y * norm_x);
    # < 0 means the plate is rotating AWAY from the barrel (leaving). Penalize leaving
    # plates once they pass leaving_angle_deg so slow/mid-spin switches cleanly to the
    # incoming plate instead of chasing the leaving edge into the inter-plate gap.
    if leaving_angle_deg > 0.0:
        u_view_4 = pos_4 / torch.clamp(torch.linalg.norm(pos_4, dim=-1, keepdim=True), min=1e-6)
        d_cos_dt = state["omega"].unsqueeze(-1) * (
            u_view_4[..., 0] * norm_4[..., 1] - u_view_4[..., 1] * norm_4[..., 0]
        )
        spin_asym_gate = torch.clamp((state["omega"].abs() - 0.8) / 1.0, 0.0, 1.0).unsqueeze(-1)
        leaving_cos_min = math.cos(math.radians(float(leaving_angle_deg)))
        is_leaving_past = (d_cos_dt < 0.0) & (cos_inc_4 < leaving_cos_min)
        leaving_pen = torch.where(
            is_leaving_past,
            spin_asym_gate * (1.2 + 3.0 * (leaving_cos_min - cos_inc_4)),
            torch.zeros_like(cos_score),
        )
    else:
        leaving_pen = torch.zeros_like(cos_score)
    if use_plate_hyst:
        # V3.4 M1 + V3.5 M3: low-speed & frontality-gated hysteresis (defaults: 0.26 lock, releases >=61.3 deg)
        slow_w = torch.clamp(1.0 - state["omega"].abs() / slow_w_max, 0.0, 1.0).unsqueeze(-1)
        if use_front_gate:
            front_gate = torch.clamp(
                (cos_inc_4 - _BALLISTICS_CFG.hyst_front_lo) / _BALLISTICS_CFG.hyst_front_span,
                0.0,
                1.0,
            )
        else:
            front_gate = torch.ones_like(cos_inc_4)
        hyst_bonus = hyst_gain * slow_w * front_gate * torch.exp(
            -((ang_err_4 / _BALLISTICS_CFG.hyst_ang_sigma) ** 2)
        )
        cost_4 = -cos_score + 0.04 * ang_err_4 - hyst_bonus + invalid_pen + leaving_pen
    else:
        cost_4 = -cos_score + 0.04 * ang_err_4 + invalid_pen + leaving_pen

    best_idx = torch.argmin(cost_4, dim=-1)  # [...]
    # ONNX-clean one-hot selection (avoids GatherND quirks on arbitrary leading dims)
    idx_grid = torch.arange(4, device=best_idx.device, dtype=best_idx.dtype)
    mask = (best_idx.unsqueeze(-1) == idx_grid).to(dyaw_4.dtype)  # [..., 4]

    best_dyaw = (mask * dyaw_4).sum(dim=-1)
    best_dpitch = (mask * dpitch_4).sum(dim=-1)
    best_cos = (mask * cos_inc_4).sum(dim=-1)
    best_tof = (mask * tof).sum(dim=-1)

    # Guardrail/diagnostic: 0.0 when all 4 plates have invalid faces
    has_valid_face = valid_face.any(dim=-1).to(dyaw_4.dtype)

    # Analytic in-graph selected-plate line-of-sight angular velocity (zero-retrain velocity FF).
    # Plate velocity at aim state: v_plate = v_rel + omega * r_4 * tangent(theta);
    # tangent(theta) is derived from the same normal vector produced by plate selection.
    r_4 = torch.stack([state["r_A"], state["r_B"], state["r_A"], state["r_B"]], dim=-1)  # [..., 4]
    zeros_t = torch.zeros_like(norm_4[..., 0])
    tangent_4 = torch.stack([-norm_4[..., 1], norm_4[..., 0], zeros_t], dim=-1)  # [..., 4, 3]
    v_plate = state["v_rel"].unsqueeze(-2) + (
        state["omega"].unsqueeze(-1) * r_4
    ).unsqueeze(-1) * tangent_4  # [..., 4, 3]

    px = pos_4[..., 0]
    py = pos_4[..., 1]
    pz = pos_4[..., 2]
    vx = v_plate[..., 0]
    vy = v_plate[..., 1]
    vz = v_plate[..., 2]

    den_yaw = torch.clamp(px * px + py * py, min=1e-4)
    yaw_rate_4 = (px * vy - py * vx) / den_yaw

    horiz_p = torch.clamp(torch.sqrt(px * px + py * py + 1e-10), min=0.15)
    dhoriz_p = (px * vx + py * vy) / horiz_p
    z_eff = pz + 0.5 * GRAVITY_MS2 * tof * tof
    den_pitch = torch.clamp(horiz_p * horiz_p + z_eff * z_eff, min=1e-4)
    pitch_rate_4 = (horiz_p * vz - z_eff * dhoriz_p) / den_pitch

    yaw_rate_ff = (mask * yaw_rate_4).sum(dim=-1)
    pitch_rate_ff = (mask * pitch_rate_4).sum(dim=-1)

    # Optional ONNX-native smooth high-spin center-lock (disabled when hi <= lo or hi <= 0).
    # Blends best_dyaw toward predicted robot spin center and switches yaw_rate_ff to
    # center angular velocity so the gimbal stays rock-solid on high-speed spin without
    # external C++ overrides, allowing FireProbHead to learn optimal center-crossing fire.
    best_plate_dyaw = best_dyaw
    if center_lock_hi_rads > center_lock_lo_rads and center_lock_hi_rads > 0.0:
        w_cl = torch.clamp(
            (state["omega"].abs() - float(center_lock_lo_rads))
            / float(center_lock_hi_rads - center_lock_lo_rads),
            0.0,
            1.0,
        )
        t_c = best_tof + ff_yaw
        v_cl = state["v_rel"]
        if center_lock_v_deadband_ms > 0.0:
            v_xy_mag = torch.sqrt(v_cl[..., 0] * v_cl[..., 0] + v_cl[..., 1] * v_cl[..., 1] + 1e-8)
            # Smooth soft deadband: suppresses spurious center-drift velocity (< deadband)
            # from PnP/dual-radius noise while preserving full lead on real Spin+Move (>1.4 m/s).
            v_gate = torch.clamp((v_xy_mag - float(center_lock_v_deadband_ms)) / 0.65, 0.0, 1.0)
            v_cl = v_cl * v_gate.unsqueeze(-1)
        pc_pred = state["p_c"] + v_cl * t_c.unsqueeze(-1)
        if not center_lock_no_acc:
            if use_singer_acc:
                acc_kc = singer_disp_coeff(torch.clamp(t_c, min=0.0, max=0.45), tau_singer=tau_singer)
                pc_pred_xy = pc_pred[..., :2] + state["a_rel_xy"] * acc_kc.unsqueeze(-1)
            else:
                t_ca = torch.clamp(t_c, min=0.0, max=float(dt_acc_max))
                pc_pred_xy = pc_pred[..., :2] + 0.5 * state["a_rel_xy"] * (t_ca * t_ca).unsqueeze(-1)
        else:
            pc_pred_xy = pc_pred[..., :2]
        pc_x = torch.clamp(pc_pred_xy[..., 0], min=0.15)
        pc_y = pc_pred_xy[..., 1]
        dyaw_center = torch.atan2(pc_y, pc_x)
        best_dyaw = (1.0 - w_cl) * best_dyaw + w_cl * dyaw_center

        den_c = torch.clamp(pc_x * pc_x + pc_y * pc_y, min=1e-4)
        yaw_rate_center = (pc_x * v_cl[..., 1] - pc_y * v_cl[..., 0]) / den_c
        yaw_rate_ff = (1.0 - w_cl) * yaw_rate_ff + w_cl * yaw_rate_center

    # Optional decoupled fire-timing evaluation at true projectile impact time (tof + dt_fire_est).
    # Decouples gimbal-slew feedforward (ff_yaw, e.g. 72ms for Move) from actual bullet exit delay
    # (dt_fire_est: 32ms warm / 70ms cold), giving FireProbHead exact zero-crossing plate alignment
    # under high-speed center-lock spin AND cold-start first shots.
    if dt_fire_est is not None:
        if center_lock_hi_rads > center_lock_lo_rads and center_lock_hi_rads > 0.0:
            # AI-TASK-9: during tracking (w_cl=0) the gimbal moves with the plate toward
            # (tof + ff_yaw), so align fire evaluation with ff_yaw; smoothly blend to
            # dt_fire_est only as center-lock engages (w_cl->1, stationary gimbal).
            dt_fire_eff = (1.0 - w_cl) * float(ff_yaw) + w_cl * dt_fire_est
        else:
            dt_fire_eff = dt_fire_est
        t_imp_4 = tof + dt_fire_eff.unsqueeze(-1)
        pos_f4, norm_f4, _ = predict_4plates_in_level_frame(
            state,
            t_imp_4,
            dt_acc_max=dt_acc_max,
            use_singer_acc=use_singer_acc,
            tau_singer=tau_singer,
            no_spin_acc=bool(center_lock_no_acc),
        )
        hf_4 = torch.clamp(torch.sqrt(pos_f4[..., 0] ** 2 + pos_f4[..., 1] ** 2 + 1e-10), min=0.15)
        dz_f4 = pos_f4[..., 2] + 0.5 * GRAVITY_MS2 * tof * tof
        raw_dy_f4 = torch.atan2(pos_f4[..., 1], pos_f4[..., 0])
        if gyro_z_L is not None:
            raw_dy_f4 = raw_dy_f4 - (gyro_z_L * dt_fire_eff).unsqueeze(-1)
        dyaw_fire_4 = torch.atan2(torch.sin(raw_dy_f4), torch.cos(raw_dy_f4))
        dpitch_fire_4 = torch.clamp(torch.atan2(dz_f4, hf_4), pitch_min_rad, pitch_max_rad) - elev_cur.unsqueeze(-1)
        pf_norm = torch.clamp(torch.linalg.norm(pos_f4, dim=-1, keepdim=True), min=1e-6)
        cos_fire_4 = (-(pos_f4 / pf_norm) * norm_f4).sum(dim=-1)
        valid_f4 = cos_fire_4 > _BALLISTICS_CFG.cos_inc_65
        fire_ang_4 = torch.sqrt(dyaw_fire_4 * dyaw_fire_4 + dpitch_fire_4 * dpitch_fire_4 + 1e-10)
        fire_cost_4 = fire_ang_4 + torch.where(valid_f4, torch.zeros_like(fire_ang_4), torch.full_like(fire_ang_4, 10.0))
        fire_best_idx = torch.argmin(fire_cost_4, dim=-1)
        fire_mask = (fire_best_idx.unsqueeze(-1) == idx_grid).to(dyaw_4.dtype)
        fire_plate_dyaw = (fire_mask * dyaw_fire_4).sum(dim=-1)
        fire_plate_dpitch = (fire_mask * dpitch_fire_4).sum(dim=-1)
        fire_plate_cos = (fire_mask * cos_fire_4).sum(dim=-1)
        # During high-spin center-lock, align pitch aim to the incoming impact-time plate
        # (fixes high/low dual-height rectangular targets where current plate != impact plate).
        if center_lock_hi_rads > center_lock_lo_rads and center_lock_hi_rads > 0.0 and center_lock_no_acc:
            best_dpitch = (1.0 - w_cl) * best_dpitch + w_cl * fire_plate_dpitch
    else:
        fire_plate_dyaw = best_plate_dyaw
        fire_plate_dpitch = best_dpitch
        fire_plate_cos = best_cos

    return {
        "dyaw_4": dyaw_4,
        "dpitch_4": dpitch_4,
        "cos_inc_4": cos_inc_4,
        "tof_4": tof,
        "pos_4": pos_4,
        "norm_4": norm_4,
        "best_idx": best_idx,
        "best_dyaw": best_dyaw,
        "best_plate_dyaw": best_plate_dyaw,
        "fire_plate_dyaw": fire_plate_dyaw,
        "fire_plate_dpitch": fire_plate_dpitch,
        "fire_plate_cos": fire_plate_cos,
        "best_dpitch": best_dpitch,
        "best_cos": best_cos,
        "best_tof": best_tof,
        "has_valid_face": has_valid_face,
        "yaw_rate_ff": yaw_rate_ff,
        "pitch_rate_ff": pitch_rate_ff,
    }


class ExplicitMultiLayerGRU(nn.Module):
    """
    1-layer or 2-layer residual GRU built from explicit 1-layer nn.GRU cells.
    Exposes flat hidden tensor h of shape [1, B, num_layers * hidden_size] so exported ONNX
    stays 100% compatible with existing [1, B, H] evaluators and OpenVINO single-layer GRU kernels.
    """

    def __init__(self, input_size: int, hidden_size: int = 256, num_layers: int = 2) -> None:
        super().__init__()
        assert num_layers in (1, 2), f"num_layers must be 1 or 2, got {num_layers}"
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.flat_hidden = self.num_layers * self.hidden_size
        self.gru0 = nn.GRU(input_size, self.hidden_size, num_layers=1, batch_first=False)
        if self.num_layers == 2:
            self.ln1 = nn.LayerNorm(self.hidden_size)
            self.gru1 = nn.GRU(self.hidden_size, self.hidden_size, num_layers=1, batch_first=False)
        else:
            self.ln1 = None
            self.gru1 = None

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.flat_hidden), device=device)

    def forward(self, x: torch.Tensor, h_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
          x:      [T, B, input_size]
          h_flat: [1, B, num_layers * hidden_size]
        Returns:
          out:        [T, B, hidden_size]
          h_flat_out: [1, B, num_layers * hidden_size]
        """
        H = self.hidden_size
        h0 = h_flat[..., :H].contiguous()
        y0, h0_out = self.gru0(x, h0)
        if self.num_layers == 1:
            return y0, h0_out
        h1 = h_flat[..., H : 2 * H].contiguous()
        y1, h1_out = self.gru1(self.ln1(y0), h1)
        out = y0 + y1
        return out, torch.cat([h0_out, h1_out], dim=-1)


def compute_vis_diff_sequence(
    obs_seq: torch.Tensor,
    R_LB: torch.Tensor,
    cam_off: torch.Tensor,
    cache_in: torch.Tensor,
    include_omega_vis: bool = False,
    include_kin_prior: bool = False,
    include_dual_geom: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Gyro-compensated inter-frame visual velocity (V3.3), angular velocity omega_vis (V3.4),
    and optional zero-parameter level-frame kinematic predict-innovation tracker (V3.5 M5).

    cache layout:
      [0:8]   p1_L_prev(3), n1_L_prev(3), valid1_prev(1), dt_vis(1)
      [8:16]  (when include_kin_prior=True) p_filt(3), v_filt(3), w_filt(1), filt_init(1)

    At each step t, cached vectors are rotated from L(t-1) to L(t) by R_z(-gyro_z_L * dt)
    so gimbal slewing and ego spin do NOT contaminate linear/angular differences or prior tracking.
    """
    T = obs_seq.shape[0]
    p_prev = cache_in[0, :, 0:3]
    n_prev = cache_in[0, :, 3:6]
    v_prev = cache_in[0, :, 6:7]
    dt_prev = cache_in[0, :, 7:8]

    if include_kin_prior:
        p_filt = cache_in[0, :, 8:11]
        v_filt = cache_in[0, :, 11:14]
        w_filt = cache_in[0, :, 14:15]
        f_init = cache_in[0, :, 15:16]

    p1_c_all = obs_seq[..., 8:11] * 8.0 + cam_off
    n1_c_all = obs_seq[..., 11:14]
    p1_L_all = torch.einsum("...ij,...j->...i", R_LB, p1_c_all)
    n1_L_all = torch.einsum("...ij,...j->...i", R_LB, n1_c_all)
    gyro_L_all = torch.einsum("...ij,...j->...i", R_LB, obs_seq[..., 63:66] * 5.0)  # rad/s
    valid1_all = obs_seq[..., 17:18]
    is_new_all = obs_seq[..., 54:55]
    if include_kin_prior and include_dual_geom:
        p2_c_all = obs_seq[..., 26:29] * 8.0 + cam_off
        n2_c_all = obs_seq[..., 29:32]
        p2_L_all = torch.einsum("...ij,...j->...i", R_LB, p2_c_all)
        n2_L_all = torch.einsum("...ij,...j->...i", R_LB, n2_c_all)
        valid2_all = obs_seq[..., 35:36]
        r1_v_all, _r2_v_all, dz_v_all, d_ok_all = compute_dual_plate_geometry(
            p1_L_all, n1_L_all, valid1_all, p2_L_all, n2_L_all, valid2_all
        )

    feats = []
    for t in range(T):
        d_psi = gyro_L_all[t, :, 2:3] * 0.01  # gimbal yaw delta over dt=0.01s
        cy = torch.cos(d_psi)
        sy = torch.sin(d_psi)

        p_rot_x = cy * p_prev[:, 0:1] + sy * p_prev[:, 1:2]
        p_rot_y = -sy * p_prev[:, 0:1] + cy * p_prev[:, 1:2]
        p_rot = torch.cat([p_rot_x, p_rot_y, p_prev[:, 2:3]], dim=-1)

        n_rot_x = cy * n_prev[:, 0:1] + sy * n_prev[:, 1:2]
        n_rot_y = -sy * n_prev[:, 0:1] + cy * n_prev[:, 1:2]
        n_rot = torch.cat([n_rot_x, n_rot_y, n_prev[:, 2:3]], dim=-1)

        dt_now = torch.clamp(dt_prev + 0.01, min=0.01, max=0.25)

        p1_t = p1_L_all[t]
        n1_t = n1_L_all[t]
        val_t = valid1_all[t]
        new_t = is_new_all[t]

        n_dot = (n1_t * n_rot).sum(dim=-1, keepdim=True)
        diff_ok = (new_t > 0.5) & (val_t > 0.5) & (v_prev > 0.5) & (n_dot > 0.85) & (dt_now < 0.12)
        v_raw = torch.clamp((p1_t - p_rot) / dt_now, min=-4.5, max=4.5)
        v_feat = torch.where(diff_ok, v_raw / 4.0, torch.zeros_like(v_raw))

        step_parts = [v_feat]
        w_vis = torch.zeros_like(dt_now)
        w_ok = torch.zeros_like(diff_ok)
        if include_omega_vis or include_kin_prior:
            cross_z = n_rot[:, 0:1] * n1_t[:, 1:2] - n_rot[:, 1:2] * n1_t[:, 0:1]
            dot_xy = n_rot[:, 0:1] * n1_t[:, 0:1] + n_rot[:, 1:2] * n1_t[:, 1:2]
            n_horiz_ok = (
                (n1_t[:, 0:1] * n1_t[:, 0:1] + n1_t[:, 1:2] * n1_t[:, 1:2] > 0.0625)
                & (n_rot[:, 0:1] * n_rot[:, 0:1] + n_rot[:, 1:2] * n_rot[:, 1:2] > 0.0625)
            )
            w_ok = diff_ok & n_horiz_ok
            d_theta = torch.atan2(cross_z, dot_xy + torch.where(n_horiz_ok, torch.zeros_like(dot_xy), torch.ones_like(dot_xy)))
            w_vis = torch.clamp(d_theta / dt_now, min=-15.0, max=15.0)
            w_feat = torch.where(w_ok, w_vis / 12.0, torch.zeros_like(w_vis))
            if include_omega_vis:
                step_parts.append(w_feat)
        step_parts.append(diff_ok.to(v_feat.dtype))

        latch = (new_t > 0.5) & (val_t > 0.5)

        if include_kin_prior:
            # Chassis-center proxy p_anc_t stays continuous across Spin plate handoffs!
            # With V3.6 dual_geom, use exact measured (r1_vis, 0.5*dz_vis) whenever 2 plates are visible!
            n_xy_norm = torch.clamp(torch.sqrt(n1_t[:, 0:1] * n1_t[:, 0:1] + n1_t[:, 1:2] * n1_t[:, 1:2] + 1e-8), min=1e-4)
            n_horiz = torch.cat([n1_t[:, 0:2] / n_xy_norm, torch.zeros_like(n_xy_norm)], dim=-1)
            if include_dual_geom:
                d_ok_t = d_ok_all[t] > 0.5
                r_use = torch.where(d_ok_t, r1_v_all[t], torch.full_like(n_xy_norm, 0.24))
                dz_use = torch.where(d_ok_t, 0.5 * dz_v_all[t], torch.zeros_like(n_xy_norm))
                z_corr = torch.cat([torch.zeros_like(n1_t[:, 0:2]), dz_use], dim=-1)
                p_anc_t = p1_t - r_use * n_horiz - z_corr
            else:
                p_anc_t = p1_t - 0.24 * n_horiz

            # Exact gyro-compensated prediction step L(t-1) -> L(t)
            pf_rot_x = cy * p_filt[:, 0:1] + sy * p_filt[:, 1:2]
            pf_rot_y = -sy * p_filt[:, 0:1] + cy * p_filt[:, 1:2]
            pf_rot = torch.cat([pf_rot_x, pf_rot_y, p_filt[:, 2:3]], dim=-1)

            vf_rot_x = cy * v_filt[:, 0:1] + sy * v_filt[:, 1:2]
            vf_rot_y = -sy * v_filt[:, 0:1] + cy * v_filt[:, 1:2]
            vf_rot = torch.cat([vf_rot_x, vf_rot_y, v_filt[:, 2:3]], dim=-1)

            p_pred = pf_rot + vf_rot * 0.01
            has_prior = f_init > 0.5
            upd_ok = latch & has_prior

            innov_p_raw = p_anc_t - p_pred
            innov_p = torch.where(upd_ok, torch.clamp(innov_p_raw, min=-1.5, max=1.5), torch.zeros_like(p_pred))
            innov_w = torch.where(w_ok & has_prior, torch.clamp(w_vis - w_filt, min=-15.0, max=15.0), torch.zeros_like(w_filt))

            p_pred_feat = torch.where(has_prior, torch.clamp(p_pred / 8.0, min=-2.0, max=2.0), torch.zeros_like(p_pred))
            v_pred_feat = torch.where(has_prior, torch.clamp(vf_rot / 4.0, min=-2.0, max=2.0), torch.zeros_like(vf_rot))
            w_pred_feat = torch.where(has_prior, torch.clamp(w_filt / 12.0, min=-2.0, max=2.0), torch.zeros_like(w_filt))
            step_parts.extend([p_pred_feat, v_pred_feat, w_pred_feat, innov_p / 0.5, innov_w / 12.0])

            # Closed-form alpha-beta kinematic update (resets cleanly on >0.25s target loss)
            p_upd = p_pred + 0.45 * torch.clamp(innov_p_raw, min=-1.5, max=1.5)
            v_meas = torch.clamp(innov_p_raw / dt_now, min=-4.5, max=4.5)
            v_upd = torch.clamp(vf_rot + 0.30 * v_meas, min=-4.5, max=4.5)

            lost_long = dt_now >= 0.249
            p_filt = torch.where(upd_ok, p_upd, torch.where(latch, p_anc_t, torch.where(lost_long, torch.zeros_like(p_pred), p_pred)))
            v_filt = torch.where(upd_ok, v_upd, torch.where(latch | lost_long, torch.zeros_like(vf_rot), vf_rot * 0.995))
            w_upd = torch.clamp(w_filt + 0.35 * (w_vis - w_filt), min=-15.0, max=15.0)
            w_filt = torch.where(w_ok & has_prior, w_upd, torch.where(w_ok, w_vis, torch.where(lost_long, torch.zeros_like(w_filt), w_filt * 0.995)))
            f_init = torch.where(latch, torch.ones_like(f_init), torch.where(lost_long, torch.zeros_like(f_init), f_init))

        feats.append(torch.cat(step_parts, dim=-1))

        p_prev = torch.where(latch, p1_t, p_rot)
        n_prev = torch.where(latch, n1_t, n_rot)
        v_prev = torch.where(
            latch,
            torch.ones_like(v_prev),
            torch.where(dt_now > 0.20, torch.zeros_like(v_prev), v_prev),
        )
        dt_prev = torch.where(latch, torch.zeros_like(dt_now), dt_now)

    vis_diff_feats = torch.stack(feats, dim=0)  # [T, B, 4, 5, or 16]
    if include_kin_prior:
        cache_out = torch.cat([p_prev, n_prev, v_prev, dt_prev, p_filt, v_filt, w_filt, f_init], dim=-1).unsqueeze(0)  # [1, B, 16]
    else:
        cache_out = torch.cat([p_prev, n_prev, v_prev, dt_prev], dim=-1).unsqueeze(0)  # [1, B, 8]
    return vis_diff_feats, cache_out


def compute_v4_causal_sequence(
    obs_seq: torch.Tensor,
    R_LB: torch.Tensor,
    elev_all: torch.Tensor,
    roll_all: torch.Tensor,
    cam_off: torch.Tensor,
    r_imu: torch.Tensor,
    cache_in: torch.Tensor,
    use_exp_align: bool = True,
    use_m4_omega: bool = True,
    include_omega_vis: bool = True,
    include_imu_accel: bool = True,
    include_dual_geom: bool = True,
    include_kin_prior: bool = True,
    include_kalman_prior: bool = False,
    use_kf_jump_unlock: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    V4.0 P1a + P1b zero-parameter causal exposure-aligned geometric & kinematic observer.

    P1a (Exposure-Time Coordinate & Time Alignment):
      - Maintains a bounded 5-slot read-before-write ring buffer of past gimbal poses
        (elev, roll, cumulative yaw delta dpsi) so delayed visual packets exposed at
        t_exp = t - k*0.01 (1 <= k <= min(hist_len, 5)) are rotated from B(t_exp) into L(t)
        via exact R_Lnow_Bexp = R_z(-dpsi_exp) @ R_LB(t_exp) instead of current R_LB(t).
      - Monotonic relative-age exposure clock rejects duplicate (~9.7%) and out-of-order (~0.4%)
        frames cleanly with bounded states (zero overflow on infinite runs).
      - Subtracts IMU centripetal lever-arm acceleration omega x (omega x r_imu) before
        rotating specific force to L(t), and feeds a_imu_L into kin_prior prediction.

    P1b (Multi-Plate 4th-Moment Angular Velocity m4 + Center-Proxy Velocity):
      - Computes multi-plate complex 4th moment m4 = N_t^{-1} sum_k n_k^4 (NEVER (mean n)^4)
        across all valid horizontal plates k in {1,2,3}, invariant under 90-deg plate handoffs
        and slot permutations.
      - Rotates cached m4_prev by exp(-4i * dpsi_t) each 10ms step so m4_now and m4_rot live
        in the same L(t) frame with ZERO double yaw compensation.
      - Strict Nyquist/quality gate: 0.008 <= dt_exp <= 0.055s, |m4_now| > 0.25, |m4_rot| > 0.25.

    cache layout [1, B, 28 or 36]:
      [0:3]   p_anc_prev (chassis-center proxy in L)
      [3:5]   m4_prev (m4_x, m4_y when use_m4_omega else n1_prev_x, n1_prev_y in L)
      [5:6]   has_prev_exp (0 or 1)
      [6:7]   last_exp_age (steps in [0, 25])
      [7:8]   dt_since_latch (wall-clock seconds in [0, 0.25])
      [8:13]  elev_buf (5 slots for k=1..5)
      [13:18] roll_buf (5 slots for k=1..5)
      [18:23] dpsi_buf (5 slots cumulative yaw delta to t-1)
      [23:24] hist_len (0..5)
      [24:28] elev_latched(1), roll_latched(1), dpsi_latched(1), has_pose_latched(1)
      [28:36] (when include_kin_prior) p_filt(3), v_filt(3), w_filt(1), f_init(1)
    """
    T, B = obs_seq.shape[0], obs_seq.shape[1]
    dev = obs_seq.device
    dtype = obs_seq.dtype

    p_anc_prev = cache_in[0, :, 0:3]
    m4_prev = cache_in[0, :, 3:5]
    has_prev_exp = cache_in[0, :, 5:6]
    last_exp_age = cache_in[0, :, 6:7]
    dt_since_latch = cache_in[0, :, 7:8]
    elev_buf = cache_in[0, :, 8:13]
    roll_buf = cache_in[0, :, 13:18]
    dpsi_buf = cache_in[0, :, 18:23]
    hist_len = cache_in[0, :, 23:24]
    elev_latched = cache_in[0, :, 24:25]
    roll_latched = cache_in[0, :, 25:26]
    dpsi_latched = cache_in[0, :, 26:27]
    has_pose_latched = cache_in[0, :, 27:28]
    if include_kalman_prior:
        p_kf = cache_in[0, :, 28:31]
        v_kf = cache_in[0, :, 31:34]
        a_kf = cache_in[0, :, 34:36]
        P_pos = cache_in[0, :, 36:37]
        P_vel = cache_in[0, :, 37:38]
        P_acc = cache_in[0, :, 38:39]
        w_kf = cache_in[0, :, 39:40]
        alpha_kf = cache_in[0, :, 40:41]
        P_w = cache_in[0, :, 41:42]
        m4_ema = cache_in[0, :, 42:44]
        kf_init = cache_in[0, :, 44:45]
    elif include_kin_prior:
        p_filt = cache_in[0, :, 28:31]
        v_filt = cache_in[0, :, 31:34]
        w_filt = cache_in[0, :, 34:35]
        f_init = cache_in[0, :, 35:36]

    # Vectorized pre-extraction across [T, B]
    p1_c_all = obs_seq[..., 8:11] * 8.0 + cam_off
    n1_c_all = obs_seq[..., 11:14]
    v1_all = obs_seq[..., 17:18]
    p2_c_all = obs_seq[..., 26:29] * 8.0 + cam_off
    n2_c_all = obs_seq[..., 29:32]
    v2_all = obs_seq[..., 35:36]
    p3_c_all = obs_seq[..., 44:47] * 8.0 + cam_off
    n3_c_all = obs_seq[..., 47:50]
    v3_all = obs_seq[..., 53:54]

    is_new_all = obs_seq[..., 54:55]
    k_f_all = torch.round(obs_seq[..., 55:56] * 20.0)  # obs[55] = clamp(vision_age_s / 0.20, 0, 1)

    gyro_body_all = obs_seq[..., 63:66] * 5.0  # rad/s
    gyro_L_all = torch.einsum("...ij,...j->...i", R_LB, gyro_body_all)  # rad/s
    gyro_L_feat_all = gyro_L_all / 5.0

    # IMU centripetal lever-arm correction: a_centrip = omega_body x (omega_body x r_imu)
    if use_exp_align:
        wx = gyro_body_all[..., 0:1]
        wy = gyro_body_all[..., 1:2]
        wz = gyro_body_all[..., 2:3]
        rx, ry, rz = r_imu[0], r_imu[1], r_imu[2]
        cx = wy * rz - wz * ry
        cy_c = wz * rx - wx * rz
        cz = wx * ry - wy * rx
        acx = wy * cz - wz * cy_c
        acy = wz * cx - wx * cz
        acz = wx * cy_c - wy * cx
        accel_sf_body = obs_seq[..., 66:69] * 10.0 - torch.cat([acx, acy, acz], dim=-1)
    else:
        accel_sf_body = obs_seq[..., 66:69] * 10.0
    accel_sf_L = torch.einsum("...ij,...j->...i", R_LB, accel_sf_body)
    g_up = accel_sf_L.new_tensor([0.0, 0.0, GRAVITY_MS2])
    a_imu_L_mps2_all = torch.clamp(accel_sf_L - g_up, min=-10.0, max=10.0)
    a_imu_L_feat_all = a_imu_L_mps2_all / 5.0

    slot_grid = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=dev, dtype=dtype).view(1, 5)
    zeros_1 = torch.zeros((B, 1), device=dev, dtype=dtype)
    ones_1 = torch.ones((B, 1), device=dev, dtype=dtype)

    geo_list = []
    vis_list = []
    p1_L_list = []
    n1_L_list = []

    for t in range(T):
        elev_t = elev_all[t].unsqueeze(-1)  # [B, 1]
        roll_t = roll_all[t].unsqueeze(-1)  # [B, 1]
        d_psi = gyro_L_all[t, :, 2:3] * 0.01  # [B, 1]
        cy = torch.cos(d_psi)
        sy = torch.sin(d_psi)

        # 1. Read-before-write 5-slot exposure pose alignment (plus gyro-stabilized hold for k_f > 5)
        dpsi_to_now = dpsi_buf + d_psi  # [B, 5]: yaw(t) - yaw(t - k) for k=1..5
        dpsi_latched_now = dpsi_latched + d_psi
        k_f = k_f_all[t]  # [B, 1]
        new_t = is_new_all[t] > 0.5
        if use_exp_align:
            buf_hit = (k_f >= 1.0) & (k_f <= 5.0) & (k_f <= hist_len + 0.1)
            hold_latched = (~buf_hit) & (~new_t) & (k_f > 5.0) & (has_pose_latched > 0.5)
            w_slot = (torch.abs(k_f - slot_grid) < 0.5).to(dtype)  # [B, 5]
            elev_buf_sel = (w_slot * elev_buf).sum(dim=-1, keepdim=True)
            roll_buf_sel = (w_slot * roll_buf).sum(dim=-1, keepdim=True)
            dpsi_buf_sel = (w_slot * dpsi_to_now).sum(dim=-1, keepdim=True)
            elev_exp = torch.where(buf_hit, elev_buf_sel, torch.where(hold_latched, elev_latched, elev_t))
            roll_exp = torch.where(buf_hit, roll_buf_sel, torch.where(hold_latched, roll_latched, roll_t))
            dpsi_exp = torch.where(buf_hit, dpsi_buf_sel, torch.where(hold_latched, dpsi_latched_now, zeros_1))
            R_vis = _rot_from_elev_roll_dpsi(elev_exp, roll_exp, dpsi_exp)  # [B, 3, 3]
        else:
            elev_exp = elev_t
            roll_exp = roll_t
            dpsi_exp = zeros_1
            R_vis = R_LB[t]

        # 2. Rotate all 3 plates from B(t_exp) into L(t)
        v1_t = v1_all[t]
        v2_t = v2_all[t]
        v3_t = v3_all[t]
        p1_t = torch.einsum("bij,bj->bi", R_vis, p1_c_all[t])
        n1_t = torch.einsum("bij,bj->bi", R_vis, n1_c_all[t])
        p2_t = torch.einsum("bij,bj->bi", R_vis, p2_c_all[t])
        n2_t = torch.einsum("bij,bj->bi", R_vis, n2_c_all[t])
        p3_t = torch.einsum("bij,bj->bi", R_vis, p3_c_all[t])
        n3_t = torch.einsum("bij,bj->bi", R_vis, n3_c_all[t])

        p1_L_list.append(p1_t)
        n1_L_list.append(n1_t)

        # Build exposure-aligned geo_feats (21, 24, or 28 dims)
        p1_m = p1_t * v1_t
        n1_m = n1_t * v1_t
        p2_m = p2_t * v2_t
        n2_m = n2_t * v2_t
        p3_m = p3_t * v3_t
        n3_m = n3_t * v3_t
        geo_parts = [p1_m / 8.0, n1_m, p2_m / 8.0, n2_m, p3_m / 8.0, n3_m, gyro_L_feat_all[t]]
        if include_imu_accel:
            geo_parts.append(a_imu_L_feat_all[t])
        if include_dual_geom:
            r1_v, r2_v, dz_v, d_ok = compute_dual_plate_geometry(p1_m, n1_m, v1_t, p2_m, n2_m, v2_t)
            geo_parts.extend([r1_v / 0.4, r2_v / 0.4, dz_v / 0.1, d_ok])
        geo_list.append(torch.cat(geo_parts, dim=-1))

        # 3. Rotate cached states from L(t-1) to L(t)
        p_rot_x = cy * p_anc_prev[:, 0:1] + sy * p_anc_prev[:, 1:2]
        p_rot_y = -sy * p_anc_prev[:, 0:1] + cy * p_anc_prev[:, 1:2]
        p_anc_rot = torch.cat([p_rot_x, p_rot_y, p_anc_prev[:, 2:3]], dim=-1)

        if use_m4_omega:
            c_ang = torch.cos(4.0 * d_psi)
            s_ang = torch.sin(4.0 * d_psi)
        else:
            c_ang = cy
            s_ang = sy
        m4_rot_x = c_ang * m4_prev[:, 0:1] + s_ang * m4_prev[:, 1:2]
        m4_rot_y = -s_ang * m4_prev[:, 0:1] + c_ang * m4_prev[:, 1:2]
        m4_rot = torch.cat([m4_rot_x, m4_rot_y], dim=-1)

        prev_exp_age_now = torch.clamp(last_exp_age + 1.0, min=0.0, max=25.0)
        dt_wall_now = torch.clamp(dt_since_latch + 0.01, min=0.01, max=0.25)
        lost_long = dt_wall_now >= 0.249
        has_prev_eff = (has_prev_exp > 0.5) & (~lost_long)

        # 4. Monotonic exposure clock gate (allows k_f == 0 for <5ms real cameras; rejects dup/ooo!)
        val1_t = v1_t > 0.5
        k_valid = (k_f >= -0.5) & (k_f <= 20.0)
        if use_exp_align:
            is_fresh_mono = new_t & val1_t & k_valid & ((~has_prev_eff) | (k_f < prev_exp_age_now - 0.5))
            dt_exp = torch.clamp((prev_exp_age_now - k_f) * 0.01, min=0.0, max=0.25)
        else:
            is_fresh_mono = new_t & val1_t
            dt_exp = dt_wall_now
        dt_exp_safe = torch.clamp(dt_exp, min=0.008)

        # 5. Chassis-center proxy p_anc_t & translational velocity diff (stays alive across 90-deg swaps!)
        n1_xy_norm = torch.clamp(torch.sqrt(n1_t[:, 0:1] * n1_t[:, 0:1] + n1_t[:, 1:2] * n1_t[:, 1:2] + 1e-8), min=1e-4)
        n1_horiz = torch.cat([n1_t[:, 0:2] / n1_xy_norm, zeros_1], dim=-1)
        if include_dual_geom:
            d_ok_b = d_ok > 0.5
            r_use = torch.where(d_ok_b, r1_v, torch.full_like(n1_xy_norm, 0.24))
            dz_use = torch.where(d_ok_b, 0.5 * dz_v, zeros_1)
            p_anc_t = p1_t - r_use * n1_horiz - torch.cat([zeros_1, zeros_1, dz_use], dim=-1)
        else:
            p_anc_t = p1_t - 0.24 * n1_horiz

        diff_ok = is_fresh_mono & has_prev_eff & (dt_exp >= 0.008) & (dt_exp <= 0.12)
        v_raw = torch.clamp((p_anc_t - p_anc_rot) / dt_exp_safe, min=-4.5, max=4.5)
        v_feat = torch.where(diff_ok, v_raw / 4.0, torch.zeros_like(v_raw))

        # 6. Angular velocity: frontality-weighted multi-plate 4th-moment m4 (P1b) or single-plate fallback (P1a-only)
        if use_m4_omega:
            m4_sum_x = zeros_1
            m4_sum_y = zeros_1
            w_sum_m4 = zeros_1
            n_valid_m4 = zeros_1
            for pk_t, nk_t, vk_t in ((p1_t, n1_t, v1_t), (p2_t, n2_t, v2_t), (p3_t, n3_t, v3_t)):
                rho_k = torch.sqrt(nk_t[:, 0:1] * nk_t[:, 0:1] + nk_t[:, 1:2] * nk_t[:, 1:2] + 1e-8)
                ok_k = ((vk_t > 0.5) & (rho_k > 0.25)).to(dtype)
                # Permutation- & handoff-invariant frontality weight suppresses oblique (>48 deg) PnP flip spikes
                p_norm_k = torch.clamp(
                    torch.sqrt((pk_t * pk_t).sum(dim=-1, keepdim=True) + 1e-8), min=1e-4
                )
                cos_k = torch.clamp(-(pk_t * nk_t).sum(dim=-1, keepdim=True) / p_norm_k, min=0.0, max=1.0)
                w_k_base = torch.clamp(cos_k - 0.30, min=0.05)
                w_k = ok_k * (w_k_base * w_k_base)
                ux = nk_t[:, 0:1] / torch.clamp(rho_k, min=1e-4)
                uy = nk_t[:, 1:2] / torch.clamp(rho_k, min=1e-4)
                c2 = ux * ux - uy * uy
                s2 = 2.0 * ux * uy
                c4 = c2 * c2 - s2 * s2
                s4 = 2.0 * c2 * s2
                m4_sum_x = m4_sum_x + w_k * c4
                m4_sum_y = m4_sum_y + w_k * s4
                w_sum_m4 = w_sum_m4 + w_k
                n_valid_m4 = n_valid_m4 + ok_k

            m4_denom = torch.clamp(w_sum_m4, min=1e-6)
            m4_now_x = m4_sum_x / m4_denom
            m4_now_y = m4_sum_y / m4_denom
            m4_now_mag = torch.sqrt(m4_now_x * m4_now_x + m4_now_y * m4_now_y + 1e-10)
            m4_rot_mag = torch.sqrt(m4_rot_x * m4_rot_x + m4_rot_y * m4_rot_y + 1e-10)
            m4_now_ok = (n_valid_m4 > 0.5) & (m4_now_mag > 0.25)

            w_ok = is_fresh_mono & has_prev_eff & m4_now_ok & (m4_rot_mag > 0.25) & (dt_exp >= 0.008) & (dt_exp <= 0.055)
            re4 = m4_now_x * m4_rot_x + m4_now_y * m4_rot_y
            im4 = m4_now_y * m4_rot_x - m4_now_x * m4_rot_y
            d4theta = torch.atan2(im4, re4 + torch.where(w_ok, zeros_1, ones_1))
            w_vis = torch.clamp(d4theta / (4.0 * dt_exp_safe), min=-15.0, max=15.0)
        else:
            # Pure P1a ablation fallback: exposure-aligned single-plate Plate 1 normal diff (same-plate gate >0.85)
            rho_1 = torch.sqrt(n1_t[:, 0:1] * n1_t[:, 0:1] + n1_t[:, 1:2] * n1_t[:, 1:2] + 1e-8)
            m4_now_x = n1_t[:, 0:1] / torch.clamp(rho_1, min=1e-4)
            m4_now_y = n1_t[:, 1:2] / torch.clamp(rho_1, min=1e-4)
            m4_now_ok = (v1_t > 0.5) & (rho_1 > 0.25)
            m4_rot_mag = torch.sqrt(m4_rot_x * m4_rot_x + m4_rot_y * m4_rot_y + 1e-10)
            dot_xy = m4_now_x * m4_rot_x + m4_now_y * m4_rot_y
            cross_z = m4_rot_x * m4_now_y - m4_rot_y * m4_now_x
            w_ok = (
                is_fresh_mono & has_prev_eff & m4_now_ok & (m4_rot_mag > 0.5)
                & (dot_xy > 0.85) & (dt_exp >= 0.008) & (dt_exp <= 0.12)
            )
            d_theta = torch.atan2(cross_z, dot_xy + torch.where(w_ok, zeros_1, ones_1))
            w_vis = torch.clamp(d_theta / dt_exp_safe, min=-15.0, max=15.0)
        w_feat = torch.where(w_ok, w_vis / 12.0, zeros_1)

        step_parts = [v_feat]
        if include_omega_vis:
            step_parts.append(w_feat)
        step_parts.append(diff_ok.to(dtype))
        if use_m4_omega:
            step_parts.append(w_ok.to(dtype))
        if use_exp_align:
            k_age_feat = torch.clamp((k_f * 0.01) / 0.05, min=0.0, max=2.0)
            dpsi_feat = torch.clamp(dpsi_exp, min=-1.0, max=1.0)
            step_parts.extend([k_age_feat, dpsi_feat, is_fresh_mono.to(dtype)])

        # 7. Kinematic pre-filter: V4.1 2nd-order distance-adaptive Kalman OR V4.0 alpha-beta kin_prior
        if include_kalman_prior:
            # Exact SO(2) gyro rotation of (p_kf, v_kf, a_kf) from L(t-1) to L(t)
            pf_rot_x = cy * p_kf[:, 0:1] + sy * p_kf[:, 1:2]
            pf_rot_y = -sy * p_kf[:, 0:1] + cy * p_kf[:, 1:2]
            pf_rot = torch.cat([pf_rot_x, pf_rot_y, p_kf[:, 2:3]], dim=-1)

            vf_rot_x = cy * v_kf[:, 0:1] + sy * v_kf[:, 1:2]
            vf_rot_y = -sy * v_kf[:, 0:1] + cy * v_kf[:, 1:2]
            vf_rot = torch.cat([vf_rot_x, vf_rot_y, v_kf[:, 2:3]], dim=-1)

            af_rot_x = cy * a_kf[:, 0:1] + sy * a_kf[:, 1:2]
            af_rot_y = -sy * a_kf[:, 0:1] + cy * a_kf[:, 1:2]
            af_rot = torch.cat([af_rot_x, af_rot_y], dim=-1)
            af_rot_3 = torch.cat([af_rot, zeros_1], dim=-1)

            # Singer 10ms propagation (tau=0.18s -> exp(-0.01/0.18)=0.9460, A_tau=0.009727, B_tau=4.909e-5)
            if use_exp_align:
                a_ego_use = torch.clamp(a_imu_L_mps2_all[t], min=-6.0, max=6.0)
                p_pred = pf_rot + vf_rot * 0.01 + af_rot_3 * 4.909e-5 - 0.5 * a_ego_use * 1.0e-4
                v_pred_kin = torch.clamp(vf_rot + af_rot_3 * 0.009727 - a_ego_use * 0.01, min=-4.5, max=4.5)
            else:
                p_pred = pf_rot + vf_rot * 0.01 + af_rot_3 * 4.909e-5
                v_pred_kin = torch.clamp(vf_rot + af_rot_3 * 0.009727, min=-4.5, max=4.5)
            a_pred = torch.clamp(af_rot * 0.9460, min=-5.0, max=5.0)

            w_pred = torch.clamp(w_kf + alpha_kf * 0.01, min=-15.0, max=15.0)
            alpha_pred = torch.clamp(alpha_kf * 0.94, min=-40.0, max=40.0)

            has_prior = (kf_init > 0.5) & (~lost_long)
            upd_ok = is_fresh_mono & has_prior

            # Covariance predict (strictly bounded scalar proxies)
            P_pos_p = torch.clamp(
                P_pos + 2.0 * 0.01 * torch.sqrt(torch.clamp(P_pos * P_vel, min=1e-8)) + P_vel * 1.0e-4 + 1.5e-4,
                min=1e-4,
                max=4.0,
            )
            P_vel_p = torch.clamp(P_vel + P_acc * 1.0e-4 + 0.015, min=1e-3, max=16.0)
            P_acc_p = torch.clamp(P_acc * 0.94 + 0.12, min=1e-2, max=25.0)
            P_w_p = torch.clamp(P_w + 0.65, min=0.05, max=64.0)

            # Exposure-jitter alignment under +/-1 step jitter
            dt_jitter = torch.clamp(dt_exp - dt_wall_now, min=-0.03, max=0.03)
            p_pred_obs = torch.where(diff_ok & has_prior, p_pred + v_pred_kin * dt_jitter, p_pred)

            # Distance-adaptive PnP + center-proxy measurement variance R_p(d) + Huber Mahalanobis outlier gate
            d_meas = torch.clamp(torch.sqrt((p_anc_t * p_anc_t).sum(dim=-1, keepdim=True) + 1e-6), min=0.5, max=8.0)
            R_p = (0.008 * d_meas * d_meas) ** 2 + (0.012 * d_meas) ** 2 + 1.2e-3
            S_p = P_pos_p + R_p
            innov_p_raw = p_anc_t - p_pred_obs
            innov_p_norm = torch.sqrt((innov_p_raw * innov_p_raw).sum(dim=-1, keepdim=True) + 1e-8)
            maha_p = torch.where(upd_ok, innov_p_norm / torch.sqrt(3.0 * S_p + 1e-6), zeros_1)
            if use_kf_jump_unlock:
                # Real2Sim v2.4: keep 1-frame outlier damping (min=0.35), but once a real
                # target jump persists into frame 2+ (P_pos_p > 0.020), unlock gate_p to 0.75
                # so K_p snaps to 0.72 within 20-40ms instead of lagging 150-300ms.
                gate_floor = torch.where(
                    P_pos_p > 0.020,
                    torch.full_like(maha_p, 0.75),
                    torch.full_like(maha_p, 0.35),
                )
                gate_p = torch.maximum(torch.clamp(3.0 / torch.clamp(maha_p, min=3.0), min=0.25, max=1.0), gate_floor)
            else:
                gate_p = torch.clamp(3.0 / torch.clamp(maha_p, min=3.0), min=0.25, max=1.0)

            # Exact Kalata coupled steady-state Kalman gains (dimensionally consistent across all distances!):
            #   alpha = K_p, beta = alpha^2 / (2 - alpha), gamma = beta^2 / (2 * alpha)
            K_p = torch.clamp(gate_p * P_pos_p / (S_p + 1e-6), min=0.08, max=0.72)
            K_v = torch.clamp((K_p * K_p) / (2.0 - K_p), min=0.005, max=0.35)
            K_a = torch.clamp(0.14 * (K_v * K_v) / (2.0 * K_p + 1e-6), min=0.0002, max=0.012)

            innov_p_cl = torch.clamp(innov_p_raw, min=-1.5, max=1.5)
            dt_v_use = torch.where(diff_ok, dt_exp_safe, dt_wall_now)
            v_innov = torch.clamp(innov_p_cl / dt_v_use, min=-4.5, max=4.5)
            p_upd = p_pred_obs + K_p * innov_p_cl
            v_upd = torch.clamp(v_pred_kin + K_v * v_innov, min=-4.5, max=4.5)
            a_upd = torch.clamp(
                a_pred + K_a * torch.clamp(v_innov[:, 0:2] / torch.clamp(dt_v_use, min=0.02), min=-10.0, max=10.0),
                min=-5.0,
                max=5.0,
            )

            # Adaptive variance inflation on true sharp maneuvers (maha_p > 2.2)
            if use_kf_jump_unlock:
                maneuver_boost = torch.where(
                    upd_ok & (maha_p > 3.2),
                    torch.full_like(P_pos_p, 3.5),
                    torch.where(upd_ok & (maha_p > 2.2), torch.full_like(P_pos_p, 1.8), ones_1),
                )
            else:
                maneuver_boost = torch.where(upd_ok & (maha_p > 2.2), torch.full_like(P_pos_p, 1.6), ones_1)
            P_pos_u = torch.clamp((1.0 - K_p) * P_pos_p * maneuver_boost, min=1e-4, max=4.0)
            P_vel_u = torch.clamp(P_vel_p * (1.0 - 0.50 * K_v) * maneuver_boost, min=1e-3, max=16.0)
            P_acc_u = torch.clamp(P_acc_p * (1.0 - 0.50 * K_a) * maneuver_boost, min=1e-2, max=25.0)

            # Rotational 2nd-order Kalman + dual-scale smoothed m4_ema phase residual
            c4_ema = torch.cos(4.0 * (d_psi - w_pred * 0.01))
            s4_ema = torch.sin(4.0 * (d_psi - w_pred * 0.01))
            m4_ema_rx = c4_ema * m4_ema[:, 0:1] + s4_ema * m4_ema[:, 1:2]
            m4_ema_ry = -s4_ema * m4_ema[:, 0:1] + c4_ema * m4_ema[:, 1:2]
            m4_ema_mag = torch.sqrt(m4_ema_rx * m4_ema_rx + m4_ema_ry * m4_ema_ry + 1e-10)
            slow_ok = is_fresh_mono & has_prior & m4_now_ok & (m4_ema_mag > 0.25)
            re_s = m4_now_x * m4_ema_rx + m4_now_y * m4_ema_ry
            im_s = m4_now_y * m4_ema_rx - m4_now_x * m4_ema_ry
            d4_slow = torch.atan2(im_s, re_s + torch.where(slow_ok, zeros_1, ones_1))
            w_slow_res = torch.where(slow_ok, torch.clamp(d4_slow / (4.0 * 0.03), min=-15.0, max=15.0), zeros_1)

            sig_n = 0.045 + 0.025 * (d_meas / 4.0)
            R_w = (sig_n * sig_n) / (dt_exp_safe * dt_exp_safe) + 0.8
            S_w = P_w_p + R_w
            innov_w_raw = w_vis - w_pred
            maha_w = torch.where(w_ok & has_prior, innov_w_raw.abs() / torch.sqrt(S_w + 1e-6), zeros_1)
            gate_w = torch.clamp(2.5 / torch.clamp(maha_w, min=2.5), min=0.20, max=1.0)
            K_w = torch.clamp(gate_w * P_w_p / (S_w + 1e-6), min=0.10, max=0.65)
            K_alpha = 0.08 * (K_w * K_w) / (2.0 - K_w)
            w_upd = torch.clamp(w_pred + K_w * innov_w_raw, min=-15.0, max=15.0)
            alpha_upd = torch.clamp(
                alpha_pred + K_alpha * torch.clamp(innov_w_raw / dt_exp_safe, min=-60.0, max=60.0),
                min=-40.0,
                max=40.0,
            )
            w_boost = torch.where(w_ok & has_prior & (maha_w > 2.2), torch.full_like(P_w_p, 1.8), ones_1)
            P_w_u = torch.clamp((1.0 - K_w) * P_w_p * w_boost, min=0.05, max=64.0)

            # Emit 18 rich Kalman features to GRU
            innov_p_f = torch.where(upd_ok, innov_p_cl / 0.5, torch.zeros_like(p_pred))
            innov_w_f = torch.where(w_ok & has_prior, torch.clamp(innov_w_raw, min=-15.0, max=15.0) / 12.0, zeros_1)
            p_pred_feat = torch.where(has_prior, torch.clamp(p_pred / 8.0, min=-2.0, max=2.0), torch.zeros_like(p_pred))
            v_pred_feat = torch.where(has_prior, torch.clamp(v_pred_kin / 4.0, min=-2.0, max=2.0), torch.zeros_like(v_pred_kin))
            a_pred_feat = torch.where(has_prior, torch.clamp(a_pred / 5.0, min=-2.0, max=2.0), torch.zeros_like(a_pred))
            w_pred_feat = torch.where(has_prior, torch.clamp(w_pred / 12.0, min=-2.0, max=2.0), zeros_1)
            al_pred_feat = torch.where(has_prior, torch.clamp(alpha_pred / 40.0, min=-2.0, max=2.0), zeros_1)
            maha_p_feat = torch.clamp(maha_p / 5.0, min=0.0, max=2.0)
            std_p_feat = torch.where(has_prior, torch.clamp(torch.sqrt(P_pos_p) / 0.3, min=0.0, max=2.0), ones_1)
            std_w_feat = torch.where(has_prior, torch.clamp(torch.sqrt(P_w_p) / 5.0, min=0.0, max=2.0), ones_1)
            step_parts.extend([
                p_pred_feat, v_pred_feat, a_pred_feat, w_pred_feat, al_pred_feat,
                innov_p_f, innov_w_f, w_slow_res / 12.0, maha_p_feat, std_p_feat, std_w_feat,
            ])

            # Commit Kalman cache updates (clean init on first fresh frame, clean reset on lost_long)
            p_kf = torch.where(upd_ok, p_upd, torch.where(is_fresh_mono, p_anc_t, torch.where(lost_long, torch.zeros_like(p_pred), p_pred)))
            v_kf = torch.where(upd_ok, v_upd, torch.where(is_fresh_mono | lost_long, torch.zeros_like(v_pred_kin), v_pred_kin * 0.995))
            a_kf = torch.where(upd_ok, a_upd, torch.where(is_fresh_mono | lost_long, torch.zeros_like(a_pred), a_pred))
            P_pos = torch.where(upd_ok, P_pos_u, torch.where(is_fresh_mono, torch.full_like(P_pos_p, 0.08), torch.where(lost_long, torch.full_like(P_pos_p, 0.25), P_pos_p)))
            P_vel = torch.where(upd_ok, P_vel_u, torch.where(is_fresh_mono | lost_long, torch.full_like(P_vel_p, 4.0), P_vel_p))
            P_acc = torch.where(upd_ok, P_acc_u, torch.where(is_fresh_mono | lost_long, torch.full_like(P_acc_p, 9.0), P_acc_p))
            w_kf = torch.where(w_ok & has_prior, w_upd, torch.where(w_ok, w_vis, torch.where(lost_long, zeros_1, w_pred * 0.995)))
            alpha_kf = torch.where(w_ok & has_prior, alpha_upd, torch.where(w_ok | lost_long, zeros_1, alpha_pred))
            P_w = torch.where(
                w_ok & has_prior,
                P_w_u,
                torch.where(
                    w_ok | (is_fresh_mono & (~has_prior)) | lost_long,
                    torch.full_like(P_w_p, 16.0),
                    P_w_p,
                ),
            )

            m4_blend_x = 0.65 * m4_ema_rx + 0.35 * m4_now_x
            m4_blend_y = 0.65 * m4_ema_ry + 0.35 * m4_now_y
            m4_b_mag = torch.sqrt(m4_blend_x * m4_blend_x + m4_blend_y * m4_blend_y + 1e-10)
            m4_ema_upd = torch.where(
                m4_b_mag > 0.25,
                torch.cat([m4_blend_x / m4_b_mag, m4_blend_y / m4_b_mag], dim=-1),
                torch.cat([m4_now_x, m4_now_y], dim=-1),
            )
            m4_ema_rot_vec = torch.cat([m4_ema_rx, m4_ema_ry], dim=-1)
            m4_ema = torch.where(
                is_fresh_mono & m4_now_ok,
                torch.where(has_prior & (m4_ema_mag > 0.25), m4_ema_upd, torch.cat([m4_now_x, m4_now_y], dim=-1)),
                torch.where(lost_long, torch.zeros_like(m4_ema_rot_vec), m4_ema_rot_vec),
            )
            kf_init = torch.where(is_fresh_mono, ones_1, torch.where(lost_long, zeros_1, kf_init))
        elif include_kin_prior:
            pf_rot_x = cy * p_filt[:, 0:1] + sy * p_filt[:, 1:2]
            pf_rot_y = -sy * p_filt[:, 0:1] + cy * p_filt[:, 1:2]
            pf_rot = torch.cat([pf_rot_x, pf_rot_y, p_filt[:, 2:3]], dim=-1)

            vf_rot_x = cy * v_filt[:, 0:1] + sy * v_filt[:, 1:2]
            vf_rot_y = -sy * v_filt[:, 0:1] + cy * v_filt[:, 1:2]
            vf_rot = torch.cat([vf_rot_x, vf_rot_y, v_filt[:, 2:3]], dim=-1)

            if use_exp_align:
                a_ego_use = torch.clamp(a_imu_L_mps2_all[t], min=-6.0, max=6.0)
                p_pred = pf_rot + vf_rot * 0.01 - 0.5 * a_ego_use * 1.0e-4
                v_pred_kin = torch.clamp(vf_rot - a_ego_use * 0.01, min=-4.5, max=4.5)
            else:
                p_pred = pf_rot + vf_rot * 0.01
                v_pred_kin = vf_rot

            has_prior = f_init > 0.5
            upd_ok = is_fresh_mono & has_prior

            # Align p_pred from arrival-clock delta (dt_wall_now) to exact exposure delta (dt_exp) under delay jitter!
            dt_jitter = torch.clamp(dt_exp - dt_wall_now, min=-0.03, max=0.03)
            p_pred_obs = torch.where(diff_ok & has_prior, p_pred + v_pred_kin * dt_jitter, p_pred)

            innov_p_raw = p_anc_t - p_pred_obs
            innov_p = torch.where(upd_ok, torch.clamp(innov_p_raw, min=-1.5, max=1.5), torch.zeros_like(p_pred))
            innov_w = torch.where(w_ok & has_prior, torch.clamp(w_vis - w_filt, min=-15.0, max=15.0), zeros_1)

            p_pred_feat = torch.where(has_prior, torch.clamp(p_pred / 8.0, min=-2.0, max=2.0), torch.zeros_like(p_pred))
            v_pred_feat = torch.where(has_prior, torch.clamp(v_pred_kin / 4.0, min=-2.0, max=2.0), torch.zeros_like(v_pred_kin))
            w_pred_feat = torch.where(has_prior, torch.clamp(w_filt / 12.0, min=-2.0, max=2.0), zeros_1)
            step_parts.extend([p_pred_feat, v_pred_feat, w_pred_feat, innov_p / 0.5, innov_w / 12.0])

            p_upd = p_pred_obs + 0.45 * torch.clamp(innov_p_raw, min=-1.5, max=1.5)
            dt_v_use = torch.where(diff_ok, dt_exp_safe, dt_wall_now)
            v_meas = torch.clamp(innov_p_raw / dt_v_use, min=-4.5, max=4.5)
            v_upd = torch.clamp(v_pred_kin + 0.30 * v_meas, min=-4.5, max=4.5)

            p_filt = torch.where(upd_ok, p_upd, torch.where(is_fresh_mono, p_anc_t, torch.where(lost_long, torch.zeros_like(p_pred), p_pred)))
            v_filt = torch.where(upd_ok, v_upd, torch.where(is_fresh_mono | lost_long, torch.zeros_like(v_pred_kin), v_pred_kin * 0.995))
            w_upd = torch.clamp(w_filt + 0.35 * (w_vis - w_filt), min=-15.0, max=15.0)
            w_filt = torch.where(w_ok & has_prior, w_upd, torch.where(w_ok, w_vis, torch.where(lost_long, zeros_1, w_filt * 0.995)))
            f_init = torch.where(is_fresh_mono, ones_1, torch.where(lost_long, zeros_1, f_init))

        vis_list.append(torch.cat(step_parts, dim=-1))

        # 8. Write-after-read cache updates (strictly synced m4_prev reset on ~m4_now_ok -> ZERO 2x timestamp desync!)
        p_anc_prev = torch.where(is_fresh_mono, p_anc_t, torch.where(lost_long, torch.zeros_like(p_anc_rot), p_anc_rot))
        m4_now_vec = torch.cat([m4_now_x, m4_now_y], dim=-1)
        m4_prev = torch.where(
            is_fresh_mono,
            torch.where(m4_now_ok, m4_now_vec, torch.zeros_like(m4_now_vec)),
            torch.where(lost_long, torch.zeros_like(m4_rot), m4_rot),
        )
        has_prev_exp = torch.where(is_fresh_mono, ones_1, torch.where(lost_long, zeros_1, has_prev_exp))
        last_exp_age = torch.where(is_fresh_mono, torch.clamp(k_f, min=0.0, max=25.0), prev_exp_age_now)
        dt_since_latch = torch.where(is_fresh_mono, zeros_1, dt_wall_now)

        # Latch latest accepted exposure pose for smooth gyro-stabilized held frames beyond k_f > 5
        pose_latch = is_fresh_mono
        elev_latched = torch.where(pose_latch, elev_exp, elev_latched)
        roll_latched = torch.where(pose_latch, roll_exp, roll_latched)
        dpsi_latched = torch.where(pose_latch, dpsi_exp, torch.where(lost_long, zeros_1, dpsi_latched_now))
        has_pose_latched = torch.where(pose_latch, ones_1, torch.where(lost_long, zeros_1, has_pose_latched))

        elev_buf = torch.cat([elev_t, elev_buf[:, :4]], dim=-1)
        roll_buf = torch.cat([roll_t, roll_buf[:, :4]], dim=-1)
        dpsi_buf = torch.cat([zeros_1, dpsi_to_now[:, :4]], dim=-1)
        hist_len = torch.clamp(hist_len + 1.0, max=5.0)

    geo_feats = torch.stack(geo_list, dim=0)
    vis_diff_feats = torch.stack(vis_list, dim=0)
    p1_L_seq = torch.stack(p1_L_list, dim=0)
    n1_L_seq = torch.stack(n1_L_list, dim=0)

    cache_parts = [
        p_anc_prev, m4_prev, has_prev_exp, last_exp_age, dt_since_latch,
        elev_buf, roll_buf, dpsi_buf, hist_len,
        elev_latched, roll_latched, dpsi_latched, has_pose_latched,
    ]
    if include_kalman_prior:
        cache_parts.extend([p_kf, v_kf, a_kf, P_pos, P_vel, P_acc, w_kf, alpha_kf, P_w, m4_ema, kf_init])
    elif include_kin_prior:
        cache_parts.extend([p_filt, v_filt, w_filt, f_init])
    cache_out = torch.cat(cache_parts, dim=-1).unsqueeze(0)  # [1, B, 28, 36, or 45]
    return geo_feats, vis_diff_feats, p1_L_seq, n1_L_seq, cache_out


def _fp32_ctx(t: torch.Tensor):
    return torch.amp.autocast("cuda", enabled=False) if t.is_cuda else contextlib.nullcontext()


class V3NeuralPhysicsPolicy(nn.Module):
    """
    Model A: 78-dim Native Temporal Encoder + Continuous 4-Plate State +
    ONNX-Native Differentiable 3D Ballistics + Bounded Residual + Calibrated P(hit) Fire Head.
    V3.3-V3.6 additions: distance/spin-adaptive tau, vis_diff, omega_vis, kin_prior, dual_geom, geom_anchor.
    V4.0 additions (Phase 1 P1a-P1d, all default False for 100% backward compatibility):
      - P1a (use_exp_align): 5-slot exposure pose/yaw alignment + monotonic exposure clock + IMU lever-arm
      - P1b (use_m4_omega): multi-plate 4th-moment angular velocity m4 + center-proxy translational velocity
      - P1c (use_singer_acc): smooth Singer translational extrapolation B_tau(T)
      - P1d (use_quotient_loss): joint-horizon C4 matching + branch-cut-free C2 quotient-space loss
    """

    def __init__(
        self,
        obs_dim: int = 78,
        gru_hidden: int = 256,
        num_layers: int = 2,
        act_scale_yaw: float = 0.20,
        act_scale_pitch: float = 0.15,
        res_max_yaw_rad: float = 0.05,
        res_max_pitch_rad: float = 0.035,
        use_third_order_spin: bool = True,
        beta_lookahead: float = 0.0,
        dt_slew: float = 0.03,
        fire_tau: float = 0.50,
        fire_tau_d0: float = 3.5,
        fire_tau_slope: float = 0.0,
        fire_tau_min: float = 0.20,
        fire_tau_spin_boost: float = 0.0,
        use_level_geo: bool = True,
        use_vis_diff: bool = False,
        use_omega_vis: bool = False,
        use_plate_hyst: bool = False,
        use_imu_accel_L: bool = False,
        use_front_gate: bool = False,
        use_kin_prior: bool = False,
        use_uncertainty: bool = False,
        use_dual_geom: bool = False,
        use_geom_anchor: bool = False,
        dt_acc_max: float = 0.25,
        use_exp_align: bool = False,
        use_m4_omega: bool = False,
        use_singer_acc: bool = False,
        tau_singer: float = 0.18,
        use_quotient_loss: bool = False,
        use_kalman_prior: bool = False,
        use_ball_lead_loss: bool = False,
        use_fire_v41: bool = False,
        head_dropout: float = 0.0,
        dt_aim_ff: float = 0.0,
        dt_aim_ff_yaw: float | None = None,
        dt_aim_ff_pitch: float | None = None,
        slow_w_max: float = _BALLISTICS_CFG.slow_w_max,
        hyst_gain: float = _BALLISTICS_CFG.hyst_gain,
        v_bullet_nom: float = _BALLISTICS_CFG.v_bullet_nom,
        pitch_min_rad: float = _BALLISTICS_CFG.pitch_min_rad,
        pitch_max_rad: float = _BALLISTICS_CFG.pitch_max_rad,
        center_lock_lo_rads: float = 0.0,
        center_lock_hi_rads: float = 0.0,
        center_lock_v_deadband_ms: float = 0.0,
        center_lock_no_acc: bool = False,
        leaving_angle_deg: float = 0.0,
        use_kf_jump_unlock: bool = False,
        use_fire_delay_track: bool = False,
        dt_fire_warm_s: float = 0.032,
        dt_fire_cold_s: float = 0.070,
        fire_warm_window_s: float = 0.120,
    ) -> None:
        super().__init__()
        self.model_type = "model_a_neural_physics"
        self.obs_dim = int(obs_dim)
        self.gru_hidden = int(gru_hidden)
        self.num_layers = int(num_layers)
        self.act_scale_yaw = float(act_scale_yaw)
        self.act_scale_pitch = float(act_scale_pitch)
        self.res_max_yaw_rad = float(res_max_yaw_rad)
        self.res_max_pitch_rad = float(res_max_pitch_rad)
        self.use_third_order_spin = bool(use_third_order_spin)
        self.beta_lookahead = float(beta_lookahead)
        self.dt_slew = float(dt_slew)
        self.use_level_geo = bool(use_level_geo)
        self.use_vis_diff = bool(use_vis_diff)
        self.use_exp_align = bool(use_exp_align) and self.use_vis_diff
        self.use_m4_omega = bool(use_m4_omega) and self.use_vis_diff
        self.use_v4_causal = self.use_exp_align or self.use_m4_omega
        self.use_omega_vis = (bool(use_omega_vis) or self.use_m4_omega) and self.use_vis_diff
        self.use_plate_hyst = bool(use_plate_hyst)
        self.use_imu_accel_L = bool(use_imu_accel_L) and self.use_level_geo
        self.use_front_gate = bool(use_front_gate) and self.use_plate_hyst
        self.use_kalman_prior = bool(use_kalman_prior) and self.use_v4_causal
        self.use_kin_prior = (bool(use_kin_prior) and self.use_vis_diff) and (not self.use_kalman_prior)
        self.use_uncertainty = bool(use_uncertainty)
        self.use_dual_geom = bool(use_dual_geom) and self.use_level_geo
        self.use_geom_anchor = bool(use_geom_anchor)
        self.dt_acc_max = float(dt_acc_max)
        self.use_singer_acc = bool(use_singer_acc)
        self.tau_singer = float(tau_singer)
        self.use_quotient_loss = bool(use_quotient_loss)
        self.use_ball_lead_loss = bool(use_ball_lead_loss)
        self.use_fire_v41 = bool(use_fire_v41)
        self.head_dropout = float(max(0.0, min(head_dropout, 0.3)))
        # dt_aim_ff upper bound relaxed 0.08 -> 0.15 s to cover real-robot ~60-90 ms naked Yaw lag baseline.
        self.dt_aim_ff = float(max(0.0, min(dt_aim_ff, DT_AIM_FF_MAX_S)))
        self.dt_aim_ff_yaw = float(
            max(0.0, min(self.dt_aim_ff if dt_aim_ff_yaw is None else dt_aim_ff_yaw, DT_AIM_FF_MAX_S))
        )
        self.dt_aim_ff_pitch = float(
            max(0.0, min(self.dt_aim_ff if dt_aim_ff_pitch is None else dt_aim_ff_pitch, DT_AIM_FF_MAX_S))
        )
        self.slow_w_max = float(_BALLISTICS_CFG.slow_w_max if slow_w_max is None else slow_w_max)
        self.hyst_gain = float(_BALLISTICS_CFG.hyst_gain if hyst_gain is None else hyst_gain)
        self.v_bullet_nom = float(_BALLISTICS_CFG.v_bullet_nom if v_bullet_nom is None else v_bullet_nom)
        self.pitch_min_rad = float(_BALLISTICS_CFG.pitch_min_rad if pitch_min_rad is None else pitch_min_rad)
        self.pitch_max_rad = float(_BALLISTICS_CFG.pitch_max_rad if pitch_max_rad is None else pitch_max_rad)
        self.center_lock_lo_rads = float(max(0.0, center_lock_lo_rads))
        self.center_lock_hi_rads = float(max(0.0, center_lock_hi_rads))
        self.center_lock_v_deadband_ms = float(max(0.0, center_lock_v_deadband_ms))
        self.center_lock_no_acc = bool(center_lock_no_acc)
        self.leaving_angle_deg = float(max(0.0, leaving_angle_deg))
        self.use_kf_jump_unlock = bool(use_kf_jump_unlock)
        self.use_fire_delay_track = bool(use_fire_delay_track)
        self.dt_fire_warm_s = float(max(0.005, dt_fire_warm_s))
        self.dt_fire_cold_s = float(max(0.005, dt_fire_cold_s))
        self.fire_warm_window_s = float(max(0.01, fire_warm_window_s))
        self.fire_cache_dim = 1 if self.use_fire_delay_track else 0

        if self.use_v4_causal:
            if self.use_kalman_prior:
                self.vis_cache_dim = 45
            else:
                self.vis_cache_dim = 36 if self.use_kin_prior else 28
        else:
            self.vis_cache_dim = (16 if self.use_kin_prior else 8) if self.use_vis_diff else 0

        cam_off_init = CAM_OFFSET_PIVOT_NOM if self.use_exp_align else CAM_OFFSET_NOM
        self.register_buffer("cam_off", torch.tensor(cam_off_init, dtype=torch.float32))
        self.register_buffer("r_imu", torch.tensor(R_IMU_PITCH, dtype=torch.float32), persistent=False)
        self.register_buffer("fire_tau", torch.tensor(float(fire_tau), dtype=torch.float32))
        self.register_buffer("fire_tau_d0", torch.tensor(float(fire_tau_d0), dtype=torch.float32))
        self.register_buffer("fire_tau_slope", torch.tensor(float(fire_tau_slope), dtype=torch.float32))
        self.register_buffer("fire_tau_min", torch.tensor(float(fire_tau_min), dtype=torch.float32))
        self.register_buffer("fire_tau_spin_boost", torch.tensor(float(fire_tau_spin_boost), dtype=torch.float32))

        self.obs_norm = RunningObsNormalizer(self.obs_dim)
        geo_dim = (21 + (3 if self.use_imu_accel_L else 0) + (4 if self.use_dual_geom else 0)) if self.use_level_geo else 0
        if self.use_v4_causal:
            prior_dim = 18 if self.use_kalman_prior else (11 if self.use_kin_prior else 0)
            vis_dim = (
                (5 if self.use_omega_vis else 4)
                + (1 if self.use_m4_omega else 0)
                + (3 if self.use_exp_align else 0)
                + prior_dim
            )
        else:
            vis_dim = ((5 if self.use_omega_vis else 4) + (11 if self.use_kin_prior else 0)) if self.use_vis_diff else 0
        in_dim = self.obs_dim + geo_dim + vis_dim
        self.in_dim = in_dim

        embed_dim = max(256, self.gru_hidden)
        dp = self.head_dropout

        def _mlp3(d_in: int, d_h1: int, d_h2: int, d_out: int, dropout: float = 0.0) -> nn.Sequential:
            layers: list[nn.Module] = [nn.Linear(d_in, d_h1), nn.LayerNorm(d_h1), nn.SiLU()]
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            layers.extend([nn.Linear(d_h1, d_h2), nn.SiLU()])
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(d_h2, d_out))
            return nn.Sequential(*layers)

        # IMPORTANT: obs_embed and state_head MUST NEVER use per-step Dropout!
        # Independent per-timestep dropout injects uncorrelated frame-to-frame noise into state["omega"],
        # which loss_w_dyn (dw_pred / 0.01, 100x amplification) collapses to zero.
        # head_dropout is strictly restricted to non-differential heads (unc_head, residual_head, fire_head).
        self.obs_embed = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.gru = ExplicitMultiLayerGRU(embed_dim, hidden_size=self.gru_hidden, num_layers=self.num_layers)
        self.gru_flat_hidden = self.gru.flat_hidden
        self.flat_hidden = self.gru_flat_hidden + self.vis_cache_dim + self.fire_cache_dim

        # 1. Continuous 19-dim physical state head (16 state + 3 dedicated dropout dead-reckoning p_c_free)
        st_h1 = max(256, self.gru_hidden)
        self.state_head = _mlp3(self.gru_hidden + in_dim, st_h1, 128, 19, dropout=0.0)

        # 1b. Optional V3.5 M5 detached-mean heteroscedastic uncertainty head: log_sigma for (p, v, a, omega)
        unc_dim = 4 if self.use_uncertainty else 0
        if self.use_uncertainty:
            self.unc_head = _mlp3(self.gru_hidden + in_dim + 16, 128, 64, 4, dropout=dp)
        else:
            self.unc_head = None

        # 2. Bounded dynamics residual head (zero-init output -> starts identically at pure physics!)
        res_in = self.gru_hidden + in_dim + 16 + 4 + 16 + unc_dim
        self.residual_head = _mlp3(res_in, max(256, self.gru_hidden), 128, 2, dropout=dp)
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

        # 3. Calibrated P(hit) fire probability head (V4.1 adds all4_feats(16) + angular margins(3) + LOS rate(2))
        fire_extra = 21 if self.use_fire_v41 else 0
        fire_in = self.gru_hidden + in_dim + 16 + 4 + 2 + unc_dim + fire_extra
        fire_h1, fire_h2 = (256, 128) if self.use_fire_v41 else (192, 96)
        self.fire_head = _mlp3(fire_in, fire_h1, fire_h2, 1, dropout=dp)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.flat_hidden), device=device)

    def set_fire_tau(self, tau: float) -> None:
        self.fire_tau.fill_(float(min(max(tau, 0.02), 0.98)))

    def set_adaptive_fire_tau(
        self,
        tau_near: float,
        d0: float = 3.5,
        slope: float = 0.065,
        tau_min: float = 0.20,
        spin_boost: float = 0.0,
    ) -> None:
        self.fire_tau.fill_(float(min(max(tau_near, 0.05), 0.95)))
        self.fire_tau_d0.fill_(float(d0))
        self.fire_tau_slope.fill_(float(max(slope, 0.0)))
        self.fire_tau_min.fill_(float(min(max(tau_min, 0.05), 0.95)))
        self.fire_tau_spin_boost.fill_(float(min(max(spin_boost, -0.20), 0.25)))

    @torch.no_grad()
    def precompute_causal_features(self, obs_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Precompute zero-parameter causal geometric & recurrence features once per round
        for GPU-saturated BPTT training (bit-identical to online step-by-step recurrence!).
        Args:
          obs_seq: [T, B, 78]
        Returns:
          dict with optional keys 'geo', 'vis_diff', 'p1_L', 'n1_L' (all FP32 on obs_seq.device).
        """
        B = obs_seq.shape[1]
        with _fp32_ctx(obs_seq):
            obs_f = obs_seq.float()
            R_LB, elev_cur, roll_cur = level_frame_from_gbody(obs_f[..., 60:63])
            out: dict[str, torch.Tensor] = {}
            if self.use_v4_causal:
                cache_zero = torch.zeros((1, B, self.vis_cache_dim), device=obs_f.device, dtype=torch.float32)
                geo_f, vis_f, p1_L, n1_L, _ = compute_v4_causal_sequence(
                    obs_f,
                    R_LB,
                    elev_cur,
                    roll_cur,
                    self.cam_off,
                    self.r_imu,
                    cache_zero,
                    use_exp_align=self.use_exp_align,
                    use_m4_omega=self.use_m4_omega,
                    include_omega_vis=self.use_omega_vis,
                    include_imu_accel=self.use_imu_accel_L,
                    include_dual_geom=self.use_dual_geom,
                    include_kin_prior=self.use_kin_prior,
                    include_kalman_prior=self.use_kalman_prior,
                    use_kf_jump_unlock=bool(getattr(self, "use_kf_jump_unlock", False)),
                )
                if self.use_level_geo:
                    out["geo"] = geo_f
                out["vis_diff"] = vis_f
                out["p1_L"] = p1_L
                out["n1_L"] = n1_L
            if self.use_fire_delay_track:
                w_zero = torch.zeros((1, B, 1), device=obs_f.device, dtype=torch.float32)
                is_warm_seq, _ = compute_fire_warm_sequence(obs_f, w_zero, self.fire_warm_window_s)
                out["is_warm"] = is_warm_seq
            else:
                pass
            if not self.use_v4_causal:
                if self.use_level_geo:
                    out["geo"] = build_level_geo_features(
                        obs_f,
                        R_LB,
                        self.cam_off,
                        include_imu_accel=self.use_imu_accel_L,
                        include_dual_geom=self.use_dual_geom,
                    )
                if self.use_vis_diff:
                    cache_zero = torch.zeros((1, B, self.vis_cache_dim), device=obs_f.device, dtype=torch.float32)
                    vis_f, _ = compute_vis_diff_sequence(
                        obs_f,
                        R_LB,
                        self.cam_off,
                        cache_zero,
                        include_omega_vis=self.use_omega_vis,
                        include_kin_prior=self.use_kin_prior,
                        include_dual_geom=self.use_dual_geom,
                    )
                    out["vis_diff"] = vis_f
                p1_c = obs_f[..., 8:11] * 8.0 + self.cam_off
                n1_c = obs_f[..., 11:14]
                out["p1_L"] = torch.einsum("...ij,...j->...i", R_LB, p1_c)
                out["n1_L"] = torch.einsum("...ij,...j->...i", R_LB, n1_c)
            return out

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        h_in: torch.Tensor,
        precomp: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """
        Args:
          obs_seq: [T, B, 78]
          h_in:    [1, B, flat_hidden]  (gru_flat_hidden + optional 8/16/24/32-dim causal cache)
          precomp: optional precomputed zero-parameter causal features from precompute_causal_features()
        """
        with _fp32_ctx(obs_seq):
            obs_f = obs_seq.float()
            R_LB, elev_cur, roll_cur = level_frame_from_gbody(obs_f[..., 60:63])
            obs_n = self.obs_norm(obs_f)

            in_parts = [obs_n]
            h_gru_in = h_in[..., : self.gru_flat_hidden]

            if precomp is not None:
                if self.use_level_geo:
                    in_parts.append(precomp["geo"].float())
                if self.use_vis_diff:
                    in_parts.append(precomp["vis_diff"].float())
                p1_L = precomp["p1_L"].float()
                n1_L = precomp["n1_L"].float()
                cache_out = (
                    torch.zeros((1, obs_f.shape[1], self.vis_cache_dim), device=obs_f.device, dtype=torch.float32)
                    if self.vis_cache_dim > 0
                    else None
                )
                if self.use_fire_delay_track:
                    is_warm_seq = precomp["is_warm"].float()
                    fire_cache_out = torch.zeros((1, obs_f.shape[1], 1), device=obs_f.device, dtype=torch.float32)
                else:
                    is_warm_seq = None
                    fire_cache_out = None
            elif self.use_v4_causal:
                vis_end = self.gru_flat_hidden + self.vis_cache_dim
                cache_in = h_in[..., self.gru_flat_hidden : vis_end].float()
                geo_f, vis_diff, p1_L, n1_L, cache_out = compute_v4_causal_sequence(
                    obs_f,
                    R_LB,
                    elev_cur,
                    roll_cur,
                    self.cam_off,
                    self.r_imu,
                    cache_in,
                    use_exp_align=self.use_exp_align,
                    use_m4_omega=self.use_m4_omega,
                    include_omega_vis=self.use_omega_vis,
                    include_imu_accel=self.use_imu_accel_L,
                    include_dual_geom=self.use_dual_geom,
                    include_kin_prior=self.use_kin_prior,
                    include_kalman_prior=self.use_kalman_prior,
                    use_kf_jump_unlock=bool(getattr(self, "use_kf_jump_unlock", False)),
                )
                if self.use_level_geo:
                    in_parts.append(geo_f)
                in_parts.append(vis_diff)
                if self.use_fire_delay_track:
                    fire_cache_in = h_in[..., vis_end : self.flat_hidden].float()
                    is_warm_seq, fire_cache_out = compute_fire_warm_sequence(
                        obs_f, fire_cache_in, self.fire_warm_window_s
                    )
                else:
                    is_warm_seq = None
                    fire_cache_out = None
            else:
                if self.use_level_geo:
                    in_parts.append(
                        build_level_geo_features(
                            obs_f,
                            R_LB,
                            self.cam_off,
                            include_imu_accel=self.use_imu_accel_L,
                            include_dual_geom=self.use_dual_geom,
                        )
                    )
                vis_end = self.gru_flat_hidden + self.vis_cache_dim
                if self.use_vis_diff:
                    cache_in = h_in[..., self.gru_flat_hidden : vis_end].float()
                    vis_diff, cache_out = compute_vis_diff_sequence(
                        obs_f,
                        R_LB,
                        self.cam_off,
                        cache_in,
                        include_omega_vis=self.use_omega_vis,
                        include_kin_prior=self.use_kin_prior,
                        include_dual_geom=self.use_dual_geom,
                    )
                    in_parts.append(vis_diff)
                else:
                    cache_out = None
                if self.use_fire_delay_track:
                    fire_cache_in = h_in[..., vis_end : self.flat_hidden].float()
                    is_warm_seq, fire_cache_out = compute_fire_warm_sequence(
                        obs_f, fire_cache_in, self.fire_warm_window_s
                    )
                else:
                    is_warm_seq = None
                    fire_cache_out = None
                p1_c = obs_f[..., 8:11] * 8.0 + self.cam_off
                n1_c = obs_f[..., 11:14]
                p1_L = torch.einsum("...ij,...j->...i", R_LB, p1_c)
                n1_L = torch.einsum("...ij,...j->...i", R_LB, n1_c)

            x_in = torch.cat(in_parts, dim=-1) if len(in_parts) > 1 else obs_n

        # Neural temporal backbone (runs in BF16 when autocast is enabled!)
        emb = self.obs_embed(x_in)
        feat, h_gru_out = self.gru(emb, h_gru_in)
        h_out_parts = [h_gru_out.float()]
        if cache_out is not None:
            h_out_parts.append(cache_out)
        if fire_cache_out is not None:
            h_out_parts.append(fire_cache_out)
        h_out = torch.cat(h_out_parts, dim=-1) if len(h_out_parts) > 1 else h_out_parts[0]

        state_raw = self.state_head(torch.cat([feat, x_in], dim=-1))

        # Physical state decode + 3D iterative ballistics (strictly FP32!)
        with _fp32_ctx(obs_seq):
            valid1 = obs_f[..., 17:18]
            n1_xy_norm = torch.clamp(torch.sqrt(n1_L[..., 0:1] ** 2 + n1_L[..., 1:2] ** 2 + 1e-8), min=1e-4)
            n1_horiz = torch.cat([n1_L[..., 0:2] / n1_xy_norm, torch.zeros_like(n1_xy_norm)], dim=-1)
            p_anchor_L = (p1_L - 0.24 * n1_horiz) * valid1

            state = decode_physical_state(
                state_raw.float(),
                p_anchor_L=p_anchor_L,
                valid1=valid1,
                use_third_order_spin=self.use_third_order_spin,
                p1_L=p1_L,
                n1_horiz=n1_horiz,
                use_geom_anchor=self.use_geom_anchor,
            )
            gyro_L_full_ball = torch.einsum("...ij,...j->...i", R_LB, obs_f[..., 63:66] * 5.0)
            if self.use_fire_delay_track and is_warm_seq is not None:
                dt_fire_est = torch.where(
                    is_warm_seq > 0.5,
                    torch.full_like(is_warm_seq, self.dt_fire_warm_s),
                    torch.full_like(is_warm_seq, self.dt_fire_cold_s),
                )
            else:
                dt_fire_est = None
            ball = differentiable_4plate_ballistics(
                state,
                elev_cur,
                beta_lookahead=self.beta_lookahead,
                dt_slew=self.dt_slew,
                use_plate_hyst=self.use_plate_hyst,
                use_front_gate=self.use_front_gate,
                dt_acc_max=self.dt_acc_max,
                use_singer_acc=self.use_singer_acc,
                tau_singer=self.tau_singer,
                dt_aim_ff=self.dt_aim_ff,
                dt_aim_ff_yaw=self.dt_aim_ff_yaw,
                dt_aim_ff_pitch=self.dt_aim_ff_pitch,
                slow_w_max=self.slow_w_max,
                hyst_gain=self.hyst_gain,
                v_bullet_nom=self.v_bullet_nom,
                pitch_min_rad=self.pitch_min_rad,
                pitch_max_rad=self.pitch_max_rad,
                center_lock_lo_rads=getattr(self, "center_lock_lo_rads", 0.0),
                center_lock_hi_rads=getattr(self, "center_lock_hi_rads", 0.0),
                center_lock_v_deadband_ms=getattr(self, "center_lock_v_deadband_ms", 0.0),
                center_lock_no_acc=bool(getattr(self, "center_lock_no_acc", False)),
                leaving_angle_deg=float(getattr(self, "leaving_angle_deg", 0.0)),
                dt_fire_est=dt_fire_est,
                gyro_z_L=gyro_L_full_ball[..., 2] if dt_fire_est is not None else None,
            )

            # Compact 4-plate & selected-plate feature vectors
            best_phys = torch.stack(
                [
                    ball["best_dyaw"] / self.act_scale_yaw,
                    ball["best_dpitch"] / self.act_scale_pitch,
                    ball["best_cos"],
                    ball["best_tof"] / 0.3,
                ],
                dim=-1,
            )  # [T, B, 4]
            all4_feats = torch.cat(
                [
                    ball["dyaw_4"] / self.act_scale_yaw,
                    ball["dpitch_4"] / self.act_scale_pitch,
                    ball["cos_inc_4"],
                    ball["tof_4"] / 0.3,
                ],
                dim=-1,
            )  # [T, B, 16]

        # Optional V3.5 M5 calibrated heteroscedastic uncertainty head (detached from state_head!)
        log_sigma = None
        unc_feat = None
        if self.use_uncertainty and self.unc_head is not None:
            log_sigma_raw = self.unc_head(torch.cat([feat.detach(), x_in.detach(), state["state_vec"].detach()], dim=-1))
            with _fp32_ctx(obs_seq):
                log_sigma = torch.clamp(log_sigma_raw.float(), min=-4.0, max=1.5)
                sigma = torch.exp(log_sigma)
                unc_scales = sigma.new_tensor([0.5, 1.5, 3.0, 3.0])
                unc_feat = torch.clamp(sigma / unc_scales, min=0.0, max=3.0)

        # Stop-gradient into physics state from residual head to avoid shortcut drift
        res_parts = [feat, x_in, state["state_vec"].detach(), best_phys.detach(), all4_feats.detach()]
        if unc_feat is not None:
            res_parts.append(unc_feat.detach())
        res_in = torch.cat(res_parts, dim=-1)
        res_logits = self.residual_head(res_in)

        with _fp32_ctx(obs_seq):
            res_raw = torch.tanh(res_logits.float())
            # Smooth total-motion gate (checks BOTH |omega| and ||v_rel|| -> 0.0 ONLY on pure static,
            # 1.0 on ALL Move/Spin/SpinMove targets! Prevents OOD residual bias at 5.5-7.5m Static!)
            motion_speed = torch.maximum(
                state["omega"].detach().abs() / 0.6,
                torch.linalg.norm(state["v_rel"].detach(), dim=-1) / 0.25,
            )
            motion_gate = torch.clamp((motion_speed - 0.25) / 0.75, 0.0, 1.0)
            res_yaw = motion_gate * res_raw[..., 0] * self.res_max_yaw_rad
            if (
                getattr(self, "center_lock_no_acc", False)
                and self.center_lock_hi_rads > self.center_lock_lo_rads
                and self.center_lock_hi_rads > 0.0
            ):
                w_cl_res = torch.clamp(
                    (state["omega"].detach().abs() - self.center_lock_lo_rads)
                    / (self.center_lock_hi_rads - self.center_lock_lo_rads),
                    0.0,
                    1.0,
                )
                res_yaw = res_yaw * (1.0 - w_cl_res)
            res_pitch = motion_gate * res_raw[..., 1] * self.res_max_pitch_rad

            final_dyaw = ball["best_dyaw"].detach() + res_yaw
            final_dpitch = ball["best_dpitch"].detach() + res_pitch

            act_yaw = torch.clamp(final_dyaw / self.act_scale_yaw, -1.0, 1.0)
            act_pitch = torch.clamp(final_dpitch / self.act_scale_pitch, -1.0, 1.0)
            act_aim = torch.stack([act_yaw, act_pitch], dim=-1)

            d_hat = torch.linalg.norm(state["p_c"].detach(), dim=-1)  # [T, B]
            gyro_L_full = torch.einsum("...ij,...j->...i", R_LB, obs_f[..., 63:66] * 5.0)
            gyro_z_L = gyro_L_full[..., 2]
            if self.use_fire_v41:
                p_c_d = state["p_c"].detach()
                v_rel_d = state["v_rel"].detach()
                d_safe = torch.clamp(d_hat, min=0.4)
                armor_w_est = 0.135 + 0.095 * obs_f[..., 56]
                th_w_hat = torch.clamp(armor_w_est / d_safe, min=0.02)
                th_h_hat = torch.clamp(0.125 / d_safe, min=0.02)
                p_xy2 = torch.clamp(p_c_d[..., 0] * p_c_d[..., 0] + p_c_d[..., 1] * p_c_d[..., 1], min=0.16)
                los_yaw_rate = (p_c_d[..., 0] * v_rel_d[..., 1] - p_c_d[..., 1] * v_rel_d[..., 0]) / p_xy2
                # When use_fire_delay_track is enabled, feed exact decoupled impact-time
                # plate alignment (t + dt_fire_est + tof, automatically switching warm/cold).
                # Otherwise use pre-center-lock best_plate_dyaw + res_yaw.
                if self.use_fire_delay_track:
                    fire_plate_dyaw = ball["fire_plate_dyaw"].detach()
                    fire_plate_dpitch = ball["fire_plate_dpitch"].detach()
                else:
                    fire_plate_dyaw = ball["best_plate_dyaw"].detach() + res_yaw
                    fire_plate_dpitch = final_dpitch.detach()
                fire_v41_extra = torch.stack(
                    [
                        torch.clamp(fire_plate_dyaw.detach() / th_w_hat, min=-4.0, max=4.0),
                        torch.clamp(fire_plate_dpitch.detach() / th_h_hat, min=-4.0, max=4.0),
                        torch.clamp(d_hat / 5.0, min=0.0, max=2.0),
                        torch.clamp((gyro_z_L - los_yaw_rate) / 6.0, min=-2.0, max=2.0),
                        torch.clamp(gyro_L_full[..., 1] / 4.0, min=-2.0, max=2.0),
                    ],
                    dim=-1,
                )  # [T, B, 5]
            else:
                fire_v41_extra = None

        fire_parts = [feat, x_in, state["state_vec"].detach(), best_phys.detach(), act_aim.detach()]
        if unc_feat is not None:
            fire_parts.append(unc_feat.detach())
        if self.use_fire_v41 and fire_v41_extra is not None:
            fire_parts.append(all4_feats.detach())
            fire_parts.append(fire_v41_extra.detach())
        fire_in = torch.cat(fire_parts, dim=-1)
        fire_prob_logit_raw = self.fire_head(fire_in).squeeze(-1)  # [T, B]

        with _fp32_ctx(obs_seq):
            fire_prob_logit = fire_prob_logit_raw.float()
            # Distance- and spin-adaptive threshold tau(d_hat, |omega_hat|):
            # When slope==0 and spin_boost==0 recovers exact fixed tau == fire_tau!
            spin_w = torch.clamp(state["omega"].detach().abs() / 6.0, 0.0, 1.0)
            tau_near = torch.clamp(self.fire_tau, 0.05, 0.95)
            tau_base = tau_near + self.fire_tau_spin_boost * spin_w
            tau_raw = tau_base - self.fire_tau_slope * torch.clamp(d_hat - self.fire_tau_d0, min=0.0)
            tau_d = torch.minimum(torch.maximum(tau_raw, self.fire_tau_min), torch.clamp(tau_base, max=0.95))
            tau_d = torch.clamp(tau_d, 0.02, 0.98)
            logit_tau = torch.log(tau_d / (1.0 - tau_d))
            act_fire = torch.clamp((fire_prob_logit - logit_tau) * 0.5, -1.0, 1.0)

            action_mean = torch.cat([act_aim, act_fire.unsqueeze(-1)], dim=-1)

            # Map physical state back to standard 15-dim est_pred (body frame) for C++ BlackBoxRecord compatibility
            R_BL = R_LB.transpose(-1, -2)
            p_c_b = torch.einsum("...ij,...j->...i", R_BL, state["p_c"]) / 8.0
            v_rel_b = torch.einsum("...ij,...j->...i", R_BL, state["v_rel"]) / 4.0
            ego_v_zero = torch.zeros_like(p_c_b)
            est_pred = torch.cat(
                [
                    p_c_b,
                    v_rel_b,
                    (state["omega"] / 12.0).unsqueeze(-1),
                    ego_v_zero,
                    (state["r_A"] / 0.4).unsqueeze(-1),
                    (state["r_B"] / 0.4).unsqueeze(-1),
                    (2.0 * state["dz_half"] / 0.15).unsqueeze(-1),
                    act_aim,
                ],
                dim=-1,
            )

            res_dict = {
                "action_mean": action_mean,
                "est_pred": est_pred,
                "h_out": h_out,
                "state": state,
                "ball": ball,
                "res_rad": torch.stack([res_yaw, res_pitch], dim=-1),
                "final_aim_rad": torch.stack([final_dyaw, final_dpitch], dim=-1),
                "fire_prob_logit": fire_prob_logit,
                "gyro_z_L": gyro_z_L,
            }
            if log_sigma is not None:
                res_dict["log_sigma"] = log_sigma
            return res_dict

    def actor_step(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        use_lead_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step interface matching verify/eval_deterministic.py."""
        out = self.forward_sequence(obs.unsqueeze(0), h_in)
        return out["action_mean"].squeeze(0), out["est_pred"].squeeze(0), out["h_out"]


class V3PureNeural4PlatePolicy(nn.Module):
    """
    Model B (Control Ablation): Same 78-dim GRU-256 + Level Geo + Calibrated P(hit) Fire Head,
    replacing the analytical 3D ballistic layer with direct 4-Plate Multi-Head [4, 2] + Selector [4].
    """

    def __init__(
        self,
        obs_dim: int = 78,
        gru_hidden: int = 256,
        num_layers: int = 2,
        act_scale_yaw: float = 0.20,
        act_scale_pitch: float = 0.15,
        fire_tau: float = 0.45,
        use_level_geo: bool = True,
    ) -> None:
        super().__init__()
        self.model_type = "model_b_pure_neural_4plate"
        self.obs_dim = int(obs_dim)
        self.gru_hidden = int(gru_hidden)
        self.num_layers = int(num_layers)
        self.act_scale_yaw = float(act_scale_yaw)
        self.act_scale_pitch = float(act_scale_pitch)
        self.use_level_geo = bool(use_level_geo)

        self.register_buffer("cam_off", torch.tensor(CAM_OFFSET_NOM, dtype=torch.float32))
        self.register_buffer("fire_tau", torch.tensor(float(fire_tau), dtype=torch.float32))

        self.obs_norm = RunningObsNormalizer(self.obs_dim)
        in_dim = self.obs_dim + (21 if self.use_level_geo else 0)
        self.in_dim = in_dim

        self.obs_embed = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.gru = ExplicitMultiLayerGRU(256, hidden_size=self.gru_hidden, num_layers=self.num_layers)
        self.flat_hidden = self.gru.flat_hidden

        # Direct 4-plate leads [4, 2] + predicted cos_inc [4] + plate selector logits [4] = 16 dims
        self.multi_plate_head = nn.Sequential(
            nn.Linear(self.gru_hidden + in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 16),
        )
        # Auxiliary 13-dim estimator head for fair debug comparison
        self.aux_est_head = nn.Sequential(
            nn.Linear(self.gru_hidden + in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 13),
        )
        # Same calibrated P(hit) fire probability head
        self.fire_head = nn.Sequential(
            nn.Linear(self.gru_hidden + in_dim + 16 + 2, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.gru.init_hidden(batch_size, device)

    def set_fire_tau(self, tau: float) -> None:
        self.fire_tau.fill_(float(min(max(tau, 0.02), 0.98)))

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        h_in: torch.Tensor,
    ) -> dict[str, Any]:
        R_LB, _elev_cur, _roll = level_frame_from_gbody(obs_seq[..., 60:63])
        obs_n = self.obs_norm(obs_seq)
        if self.use_level_geo:
            geo = build_level_geo_features(obs_seq, R_LB, self.cam_off)
            x_in = torch.cat([obs_n, geo], dim=-1)
        else:
            x_in = obs_n

        emb = self.obs_embed(x_in)
        feat, h_out = self.gru(emb, h_in)

        mp = self.multi_plate_head(torch.cat([feat, x_in], dim=-1))  # [T, B, 16]
        leads_4_rad = mp[..., :8].view(mp.shape[:-1] + (4, 2)) * mp.new_tensor(
            [self.act_scale_yaw, self.act_scale_pitch]
        )
        cos_4 = torch.tanh(mp[..., 8:12])
        sel_logits = mp[..., 12:16]

        best_idx = torch.argmax(sel_logits, dim=-1)
        idx_grid = torch.arange(4, device=best_idx.device, dtype=best_idx.dtype)
        mask = (best_idx.unsqueeze(-1) == idx_grid).to(leads_4_rad.dtype)  # [T, B, 4]

        best_dyaw = (mask * leads_4_rad[..., 0]).sum(dim=-1)
        best_dpitch = (mask * leads_4_rad[..., 1]).sum(dim=-1)

        act_yaw = torch.clamp(best_dyaw / self.act_scale_yaw, -1.0, 1.0)
        act_pitch = torch.clamp(best_dpitch / self.act_scale_pitch, -1.0, 1.0)
        act_aim = torch.stack([act_yaw, act_pitch], dim=-1)

        fire_in = torch.cat([feat, x_in, mp.detach(), act_aim.detach()], dim=-1)
        fire_prob_logit = self.fire_head(fire_in).squeeze(-1)
        tau = torch.clamp(self.fire_tau, 0.02, 0.98)
        logit_tau = torch.log(tau / (1.0 - tau))
        act_fire = torch.clamp((fire_prob_logit - logit_tau) * 0.5, -1.0, 1.0)
        action_mean = torch.cat([act_aim, act_fire.unsqueeze(-1)], dim=-1)

        aux13 = self.aux_est_head(torch.cat([feat, x_in], dim=-1))
        est_pred = torch.cat([aux13, act_aim], dim=-1)

        return {
            "action_mean": action_mean,
            "est_pred": est_pred,
            "h_out": h_out,
            "leads_4_rad": leads_4_rad,
            "cos_4": cos_4,
            "sel_logits": sel_logits,
            "best_idx": best_idx,
            "final_aim_rad": torch.stack([best_dyaw, best_dpitch], dim=-1),
            "fire_prob_logit": fire_prob_logit,
        }

    def actor_step(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        use_lead_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward_sequence(obs.unsqueeze(0), h_in)
        return out["action_mean"].squeeze(0), out["est_pred"].squeeze(0), out["h_out"]


class ONNXDeployV3Actor(nn.Module):
    """
    ONNX-exportable single-step wrapper preserving exact deployment contract:
      Inputs:  obs [1, 78], h_in [1, 1, flat_hidden]
      Outputs: action_mean [1, 3], est_pred [1, 15], h_out [1, 1, flat_hidden]
    """

    def __init__(self, policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.policy.forward_sequence(obs.unsqueeze(0), h_in)
        return out["action_mean"].squeeze(0), out["est_pred"].squeeze(0), out["h_out"]
