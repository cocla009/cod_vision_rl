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

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.networks import RunningObsNormalizer


# Nominal camera optical center in pitch_link frame (+X fwd, +Y left, +Z up), from configs/robot_config.yaml
CAM_OFFSET_NOM = (0.1650, -0.0174, -0.0097)
MUZZLE_FWD_M = 0.2360
GRAVITY_MS2 = 9.81
AIR_DRAG_K_NOM = 0.019
V_BULLET_NOM = 24.5
PITCH_MIN_RAD = math.radians(-10.0)
PITCH_MAX_RAD = math.radians(45.0)
COS_INC_65 = math.cos(math.radians(65.0))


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Differentiably extrapolate all 4 armor plates in L(t) at future time t + dt.
    Args:
      state:      decoded dict from decode_physical_state; leading shape [...]
      dt:         [..., 4] or [..., 1] seconds (>= 0)
      dt_acc_max: horizon clamp for quadratic translational acceleration term (0.16s in V3.5)
    Returns:
      pos_4:  [..., 4, 3]
      norm_4: [..., 4, 3]
      yaw_4:  [..., 4]
    """
    dt_eff = torch.clamp(dt, min=0.0, max=0.25)
    dt2 = 0.5 * dt_eff * dt_eff
    dt3 = (1.0 / 6.0) * dt_eff * dt_eff * dt_eff
    dt_acc = torch.clamp(dt, min=0.0, max=float(dt_acc_max))
    dt_acc2 = 0.5 * dt_acc * dt_acc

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
        + a_3d.unsqueeze(-2) * dt_acc2.unsqueeze(-1)
    )  # [..., 4, 3]

    px = c_pos[..., 0] + r_4 * ct
    py = c_pos[..., 1] + r_4 * st
    pz = c_pos[..., 2] + dz_4
    pos_4 = torch.stack([px, py, pz], dim=-1)
    norm_4 = torch.stack([ct, st, torch.zeros_like(ct)], dim=-1)
    return pos_4, norm_4, theta


def differentiable_4plate_ballistics(
    state: dict[str, torch.Tensor],
    elev_cur: torch.Tensor,
    beta_lookahead: float = 0.0,
    dt_slew: float = 0.03,
    use_plate_hyst: bool = False,
    use_front_gate: bool = False,
    dt_acc_max: float = 0.25,
) -> dict[str, torch.Tensor]:
    """
    Zero-parameter ONNX-native 4-step iterative air-drag ballistic solver for all 4 plates in L(t).
    Matches sim/ballistics.py physics identically under constant nominal bullet speed (24.5 m/s)
    and air drag (k = 0.019 1/m).
    """
    lead_shape = elev_cur.shape
    tof = elev_cur.new_full(lead_shape + (4,), 0.12)

    for _ in range(4):
        pos_4, _norm_4, _ = predict_4plates_in_level_frame(state, tof, dt_acc_max=dt_acc_max)
        horiz_raw = torch.clamp(
            torch.sqrt(pos_4[..., 0] * pos_4[..., 0] + pos_4[..., 1] * pos_4[..., 1] + 1e-10),
            min=0.15,
        )
        dz = pos_4[..., 2] + 0.5 * GRAVITY_MS2 * tof * tof
        elev_est = torch.atan2(dz, horiz_raw)
        horiz_flight = torch.clamp(horiz_raw - MUZZLE_FWD_M * torch.cos(elev_est), min=0.05)
        v_h = torch.clamp(V_BULLET_NOM * torch.cos(elev_est), min=10.0)
        kx = torch.clamp(AIR_DRAG_K_NOM * horiz_flight, min=1e-5, max=2.0)
        tof = (torch.exp(kx) - 1.0) / (AIR_DRAG_K_NOM * v_h)
        tof = torch.clamp(tof, min=0.01, max=0.45)

    pos_4, norm_4, _ = predict_4plates_in_level_frame(state, tof, dt_acc_max=dt_acc_max)
    horiz_raw = torch.clamp(
        torch.sqrt(pos_4[..., 0] * pos_4[..., 0] + pos_4[..., 1] * pos_4[..., 1] + 1e-10),
        min=0.15,
    )
    dz = pos_4[..., 2] + 0.5 * GRAVITY_MS2 * tof * tof
    dyaw_4 = torch.atan2(pos_4[..., 1], pos_4[..., 0])
    elev_4 = torch.clamp(torch.atan2(dz, horiz_raw), PITCH_MIN_RAD, PITCH_MAX_RAD)
    dpitch_4 = elev_4 - elev_cur.unsqueeze(-1)

    p_norm = torch.clamp(torch.linalg.norm(pos_4, dim=-1, keepdim=True), min=1e-6)
    cos_inc_4 = (-(pos_4 / p_norm) * norm_4).sum(dim=-1)
    valid_face = cos_inc_4 > COS_INC_65

    if beta_lookahead > 0.0:
        pos_f, norm_f, _ = predict_4plates_in_level_frame(state, tof + dt_slew, dt_acc_max=dt_acc_max)
        pf_norm = torch.clamp(torch.linalg.norm(pos_f, dim=-1, keepdim=True), min=1e-6)
        cos_inc_f = (-(pos_f / pf_norm) * norm_f).sum(dim=-1)
        cos_score = (1.0 - beta_lookahead) * cos_inc_4 + beta_lookahead * cos_inc_f
    else:
        cos_score = cos_inc_4

    ang_err_4 = torch.sqrt(dyaw_4 * dyaw_4 + dpitch_4 * dpitch_4 + 1e-10)
    invalid_pen = torch.where(valid_face, torch.zeros_like(cos_score), torch.full_like(cos_score, 10.0))
    if use_plate_hyst:
        # V3.4 M1 + V3.5 M3: low-speed & frontality-gated hysteresis: full 0.26 lock <=50 deg, releases >=61.3 deg
        slow_w = torch.clamp(1.0 - state["omega"].abs() / 2.5, 0.0, 1.0).unsqueeze(-1)
        if use_front_gate:
            front_gate = torch.clamp((cos_inc_4 - 0.48) / 0.16, 0.0, 1.0)
        else:
            front_gate = torch.ones_like(cos_inc_4)
        hyst_bonus = 0.26 * slow_w * front_gate * torch.exp(-((ang_err_4 / 0.055) ** 2))
        cost_4 = -cos_score + 0.04 * ang_err_4 - hyst_bonus + invalid_pen
    else:
        cost_4 = -cos_score + 0.04 * ang_err_4 + invalid_pen

    best_idx = torch.argmin(cost_4, dim=-1)  # [...]
    # ONNX-clean one-hot selection (avoids GatherND quirks on arbitrary leading dims)
    idx_grid = torch.arange(4, device=best_idx.device, dtype=best_idx.dtype)
    mask = (best_idx.unsqueeze(-1) == idx_grid).to(dyaw_4.dtype)  # [..., 4]

    best_dyaw = (mask * dyaw_4).sum(dim=-1)
    best_dpitch = (mask * dpitch_4).sum(dim=-1)
    best_cos = (mask * cos_inc_4).sum(dim=-1)
    best_tof = (mask * tof).sum(dim=-1)

    return {
        "dyaw_4": dyaw_4,
        "dpitch_4": dpitch_4,
        "cos_inc_4": cos_inc_4,
        "tof_4": tof,
        "pos_4": pos_4,
        "norm_4": norm_4,
        "best_idx": best_idx,
        "best_dyaw": best_dyaw,
        "best_dpitch": best_dpitch,
        "best_cos": best_cos,
        "best_tof": best_tof,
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


class V3NeuralPhysicsPolicy(nn.Module):
    """
    Model A: 78-dim Native Temporal Encoder + Continuous 4-Plate State +
    ONNX-Native Differentiable 3D Ballistics + Bounded Residual + Calibrated P(hit) Fire Head.
    V3.3 additions:
      - Distance-adaptive fire threshold tau(d_hat) (eliminates 5-8m Spin+Strafe silence)
      - Optional gyro-compensated inter-frame visual velocity difference (8-dim cache in h_in/h_out)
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
        self.use_omega_vis = bool(use_omega_vis) and self.use_vis_diff
        self.use_plate_hyst = bool(use_plate_hyst)
        self.use_imu_accel_L = bool(use_imu_accel_L) and self.use_level_geo
        self.use_front_gate = bool(use_front_gate) and self.use_plate_hyst
        self.use_kin_prior = bool(use_kin_prior) and self.use_vis_diff
        self.use_uncertainty = bool(use_uncertainty)
        self.use_dual_geom = bool(use_dual_geom) and self.use_level_geo
        self.use_geom_anchor = bool(use_geom_anchor)
        self.dt_acc_max = float(dt_acc_max)
        self.vis_cache_dim = (16 if self.use_kin_prior else 8) if self.use_vis_diff else 0

        self.register_buffer("cam_off", torch.tensor(CAM_OFFSET_NOM, dtype=torch.float32))
        self.register_buffer("fire_tau", torch.tensor(float(fire_tau), dtype=torch.float32))
        self.register_buffer("fire_tau_d0", torch.tensor(float(fire_tau_d0), dtype=torch.float32))
        self.register_buffer("fire_tau_slope", torch.tensor(float(fire_tau_slope), dtype=torch.float32))
        self.register_buffer("fire_tau_min", torch.tensor(float(fire_tau_min), dtype=torch.float32))
        self.register_buffer("fire_tau_spin_boost", torch.tensor(float(fire_tau_spin_boost), dtype=torch.float32))

        self.obs_norm = RunningObsNormalizer(self.obs_dim)
        geo_dim = (21 + (3 if self.use_imu_accel_L else 0) + (4 if self.use_dual_geom else 0)) if self.use_level_geo else 0
        vis_dim = ((5 if self.use_omega_vis else 4) + (11 if self.use_kin_prior else 0)) if self.use_vis_diff else 0
        in_dim = self.obs_dim + geo_dim + vis_dim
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
        self.gru_flat_hidden = self.gru.flat_hidden
        self.flat_hidden = self.gru_flat_hidden + self.vis_cache_dim

        # 1. Continuous 19-dim physical state head (16 state + 3 dedicated dropout dead-reckoning p_c_free)
        self.state_head = nn.Sequential(
            nn.Linear(self.gru_hidden + in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 19),
        )

        # 1b. Optional V3.5 M5 detached-mean heteroscedastic uncertainty head: log_sigma for (p, v, a, omega)
        unc_dim = 4 if self.use_uncertainty else 0
        if self.use_uncertainty:
            self.unc_head = nn.Sequential(
                nn.Linear(self.gru_hidden + in_dim + 16, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, 64),
                nn.SiLU(),
                nn.Linear(64, 4),
            )
        else:
            self.unc_head = None

        # 2. Bounded dynamics residual head (zero-init output -> starts identically at pure physics!)
        res_in = self.gru_hidden + in_dim + 16 + 4 + 16 + unc_dim
        self.residual_head = nn.Sequential(
            nn.Linear(res_in, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

        # 3. Calibrated P(hit) fire probability head
        fire_in = self.gru_hidden + in_dim + 16 + 4 + 2 + unc_dim
        self.fire_head = nn.Sequential(
            nn.Linear(fire_in, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Linear(96, 1),
        )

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

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        h_in: torch.Tensor,
    ) -> dict[str, Any]:
        """
        Args:
          obs_seq: [T, B, 78]
          h_in:    [1, B, flat_hidden]  (gru_flat_hidden + optional 8/16-dim vis_diff cache)
        """
        R_LB, elev_cur, _roll = level_frame_from_gbody(obs_seq[..., 60:63])
        obs_n = self.obs_norm(obs_seq)

        in_parts = [obs_n]
        if self.use_level_geo:
            in_parts.append(
                build_level_geo_features(
                    obs_seq,
                    R_LB,
                    self.cam_off,
                    include_imu_accel=self.use_imu_accel_L,
                    include_dual_geom=self.use_dual_geom,
                )
            )

        h_gru_in = h_in[..., : self.gru_flat_hidden]
        if self.use_vis_diff:
            cache_in = h_in[..., self.gru_flat_hidden : self.flat_hidden]
            vis_diff, cache_out = compute_vis_diff_sequence(
                obs_seq,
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

        x_in = torch.cat(in_parts, dim=-1) if len(in_parts) > 1 else obs_n
        emb = self.obs_embed(x_in)
        feat, h_gru_out = self.gru(emb, h_gru_in)
        h_out = torch.cat([h_gru_out, cache_out], dim=-1) if cache_out is not None else h_gru_out

        # Visual Plate 1 anchor in L(t) (V3.6 G2 uses self-consistent predicted r_A/r_B/dz_half when enabled!)
        p1_c = obs_seq[..., 8:11] * 8.0 + self.cam_off
        n1_c = obs_seq[..., 11:14]
        valid1 = obs_seq[..., 17:18]
        p1_L = torch.einsum("...ij,...j->...i", R_LB, p1_c)
        n1_L = torch.einsum("...ij,...j->...i", R_LB, n1_c)
        n1_xy_norm = torch.clamp(torch.sqrt(n1_L[..., 0:1] ** 2 + n1_L[..., 1:2] ** 2 + 1e-8), min=1e-4)
        n1_horiz = torch.cat([n1_L[..., 0:2] / n1_xy_norm, torch.zeros_like(n1_xy_norm)], dim=-1)
        p_anchor_L = (p1_L - 0.24 * n1_horiz) * valid1

        state_raw = self.state_head(torch.cat([feat, x_in], dim=-1))
        state = decode_physical_state(
            state_raw,
            p_anchor_L=p_anchor_L,
            valid1=valid1,
            use_third_order_spin=self.use_third_order_spin,
            p1_L=p1_L,
            n1_horiz=n1_horiz,
            use_geom_anchor=self.use_geom_anchor,
        )
        ball = differentiable_4plate_ballistics(
            state,
            elev_cur,
            beta_lookahead=self.beta_lookahead,
            dt_slew=self.dt_slew,
            use_plate_hyst=self.use_plate_hyst,
            use_front_gate=self.use_front_gate,
            dt_acc_max=self.dt_acc_max,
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
            log_sigma = torch.clamp(
                self.unc_head(torch.cat([feat.detach(), x_in.detach(), state["state_vec"].detach()], dim=-1)),
                min=-4.0,
                max=1.5,
            )
            sigma = torch.exp(log_sigma)
            unc_scales = sigma.new_tensor([0.5, 1.5, 3.0, 3.0])
            unc_feat = torch.clamp(sigma / unc_scales, min=0.0, max=3.0)

        # Stop-gradient into physics state from residual head to avoid shortcut drift
        res_parts = [feat, x_in, state["state_vec"].detach(), best_phys.detach(), all4_feats.detach()]
        if unc_feat is not None:
            res_parts.append(unc_feat.detach())
        res_in = torch.cat(res_parts, dim=-1)
        res_raw = torch.tanh(self.residual_head(res_in))
        # Smooth total-motion gate (checks BOTH |omega| and ||v_rel|| -> 0.0 ONLY on pure static,
        # 1.0 on ALL Move/Spin/SpinMove targets! Prevents OOD residual bias at 5.5-7.5m Static!)
        motion_speed = torch.maximum(
            state["omega"].detach().abs() / 0.6,
            torch.linalg.norm(state["v_rel"].detach(), dim=-1) / 0.25,
        )
        motion_gate = torch.clamp((motion_speed - 0.25) / 0.75, 0.0, 1.0)
        res_yaw = motion_gate * res_raw[..., 0] * self.res_max_yaw_rad
        res_pitch = motion_gate * res_raw[..., 1] * self.res_max_pitch_rad

        final_dyaw = ball["best_dyaw"].detach() + res_yaw
        final_dpitch = ball["best_dpitch"].detach() + res_pitch

        act_yaw = torch.clamp(final_dyaw / self.act_scale_yaw, -1.0, 1.0)
        act_pitch = torch.clamp(final_dpitch / self.act_scale_pitch, -1.0, 1.0)
        act_aim = torch.stack([act_yaw, act_pitch], dim=-1)

        fire_parts = [feat, x_in, state["state_vec"].detach(), best_phys.detach(), act_aim.detach()]
        if unc_feat is not None:
            fire_parts.append(unc_feat.detach())
        fire_in = torch.cat(fire_parts, dim=-1)
        fire_prob_logit = self.fire_head(fire_in).squeeze(-1)  # [T, B]
        # Distance- and spin-adaptive threshold tau(d_hat, |omega_hat|):
        # When slope==0 and spin_boost==0 recovers exact fixed tau == fire_tau!
        d_hat = torch.linalg.norm(state["p_c"].detach(), dim=-1)  # [T, B]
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

        gyro_z_L = torch.einsum("...j,...j->...", R_LB[..., 2, :], obs_seq[..., 63:66] * 5.0)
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
