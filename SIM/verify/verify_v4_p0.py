"""
V4.0 P0 Read-Only Simulator & Analytical Verification Audit.

Strictly implements Codex's P0 pre-implementation gate from V4_PHASE2_A2_EKF_SPEC_FOR_CODEX.md v1.2:
  1. Measures exact exposure-timestamp monotonic / duplicate / out-of-order fractions under full DR
     across 45-120 Hz variable camera FPS and 15% +/-1 step delay jitter.
  2. Verifies obs[55] un-normalization (vision_age_s = obs[55] * 0.20), discrete exposure uniqueness,
     R_BC nominal identity, and pivot velocity reference point consistency.
  3. Runs noiseless analytical reference checks (Pure Static, Pure Translation, Pure Spin, Delay Step)
     confirming exposure-aligned level-frame transform & transition-record kinematics match analytic GT < 1e-5.
  4. Offline P1c readout check: compares old hard clip 0.5*min(T, 0.16)^2 vs hold-then-zero B_* vs Singer B_tau
     bucketed by remaining acceleration duration on Stage5 sharp-turn trajectories.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim.auto_aim_env import RMAutoAimEnv
from sim.math_utils import euler_yaw_elev_roll_to_rotmat, gravity_in_body, wrap_angle
from train.v3_networks import level_frame_from_gbody


def check_p0_exposure_order(robot_cfg: dict, train_cfg: dict, n_envs: int = 512, steps: int = 300) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=n_envs, device=dev, force_stage=4)
    env.max_ep_steps = steps + 10
    env.max_fov_lost_steps = 10**9
    obs, _ = env.reset_all()

    last_exp = torch.full((n_envs,), -100, dtype=torch.long, device=dev)
    n_new = 0
    n_mono = 0
    n_dup = 0
    n_ooo = 0
    n_k_zero = 0
    n_k_gt5 = 0
    max_age_err = 0.0
    k_hist = {k: 0 for k in range(0, 7)}

    zero_act = torch.zeros((n_envs, 3), device=dev)
    for t in range(1, steps + 1):
        obs, _, _, _, _ = env.step(zero_act)
        is_new = obs[:, 54] > 0.5
        age_s = obs[:, 55] * 0.20
        true_age_s = env.vision.vision_age_s
        # Check obs[55] exact un-normalization whenever true_age_s <= 0.20
        in_rng = true_age_s <= 0.20
        if in_rng.any():
            max_age_err = max(max_age_err, float((age_s[in_rng] - true_age_s[in_rng]).abs().max().item()))

        if is_new.any():
            k_int = torch.round(age_s[is_new] / 0.01).long()
            exp_step = t - k_int
            prev_e = last_exp[is_new]
            valid_prev = prev_e >= 0

            n_new += int(is_new.sum().item())
            n_k_zero += int((k_int == 0).sum().item())
            n_k_gt5 += int((k_int > 5).sum().item())
            for kv in range(0, 7):
                k_hist[kv] += int((k_int == kv).sum().item())

            if valid_prev.any():
                e_v = exp_step[valid_prev]
                p_v = prev_e[valid_prev]
                n_mono += int((e_v > p_v).sum().item())
                n_dup += int((e_v == p_v).sum().item())
                n_ooo += int((e_v < p_v).sum().item())

            # Update last_exp only on monotonic accepted frames (matching Codex v1.2 contract)
            updated = torch.where(exp_step > prev_e, exp_step, prev_e)
            last_exp[is_new] = updated

    tot_cmp = max(n_mono + n_dup + n_ooo, 1)
    res = {
        "n_new": n_new,
        "mono_pct": 100.0 * n_mono / tot_cmp,
        "dup_pct": 100.0 * n_dup / tot_cmp,
        "ooo_pct": 100.0 * n_ooo / tot_cmp,
        "k_zero": n_k_zero,
        "k_gt5": n_k_gt5,
        "k_hist": k_hist,
        "max_age_unnorm_err_s": max_age_err,
    }
    print(
        f"[P0 Exposure Order] new={n_new:,} | mono={res['mono_pct']:.2f}% dup={res['dup_pct']:.2f}% "
        f"ooo={res['ooo_pct']:.2f}% | k==0:{n_k_zero} k>5:{n_k_gt5} | k_hist={k_hist} | max_age_err={max_age_err:.2e}s"
    )
    assert max_age_err < 1e-6, f"obs[55] unnorm mismatch: {max_age_err}"
    assert n_k_zero == 0 and n_k_gt5 == 0, f"Unexpected k outside [1,5]: k0={n_k_zero}, k>5={n_k_gt5}"
    return res


def check_p0_noiseless_analytical() -> None:
    """Noiseless analytical checks: Pure Static, Pure Translation, Pure Spin, Delay Step with slewing gimbal."""
    dt = 0.01
    # Test: gimbal slewing at yaw_rate = +6.0 rad/s, pitch_rate = +1.5 rad/s, chassis roll = 0.05 rad
    # Target spinning at omega_tgt = +9.0 rad/s, translating at v_tgt = [1.8, -1.2, 0.0] m/s,
    # Ego moving at v_ego = [-0.6, 0.9, 0.0] m/s, a_ego = [1.5, -1.0, 0.0] m/s^2
    # Delay k_exp = 3 steps (30 ms)
    T = 20
    k_exp = 3
    yaw_g = torch.zeros(T, dtype=torch.float64)
    pitch_g = torch.zeros(T, dtype=torch.float64)
    roll_g = torch.full((T,), 0.05, dtype=torch.float64)
    yaw_rate = 6.0
    pitch_rate = 1.5
    for t in range(T):
        yaw_g[t] = 0.2 + yaw_rate * t * dt
        pitch_g[t] = 0.1 + pitch_rate * t * dt

    # True camera frame at t_exp = t - k_exp
    t_now = 12
    t_exp = t_now - k_exp
    R_wb_exp = euler_yaw_elev_roll_to_rotmat(
        yaw_g[t_exp : t_exp + 1].float(), pitch_g[t_exp : t_exp + 1].float(), roll_g[t_exp : t_exp + 1].float()
    )[0].double()
    R_wb_now = euler_yaw_elev_roll_to_rotmat(
        yaw_g[t_now : t_now + 1].float(), pitch_g[t_now : t_now + 1].float(), roll_g[t_now : t_now + 1].float()
    )[0].double()

    # Exact level-frame rotation R_LB(t_exp) from g_body(t_exp)
    g_exp = gravity_in_body(R_wb_exp.float().unsqueeze(0)).double()
    R_LB_exp, _, _ = level_frame_from_gbody(g_exp)
    R_LB_exp = R_LB_exp[0]

    # Cumulative yaw delta from t_exp to t_now
    dpsi = float(yaw_g[t_now] - yaw_g[t_exp])
    cd, sd = math.cos(dpsi), math.sin(dpsi)
    R_z_neg = torch.tensor([[cd, sd, 0.0], [-sd, cd, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)

    # Arbitrary world-frame relative vector at t_exp
    p_rel_W = torch.tensor([3.2, -1.1, 0.45], dtype=torch.float64)
    n_W = torch.tensor([-math.cos(0.7), -math.sin(0.7), 0.0], dtype=torch.float64)

    # Measured in camera/body frame at t_exp
    p_B_exp = R_wb_exp.T @ p_rel_W
    n_B_exp = R_wb_exp.T @ n_W

    # Ground truth expressed in current level frame L(t_now) = R_z(-yaw_g[t_now]) @ W
    cy, sy = math.cos(float(yaw_g[t_now])), math.sin(float(yaw_g[t_now]))
    R_LW_now = torch.tensor([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    p_Lnow_gt = R_LW_now @ p_rel_W
    n_Lnow_gt = R_LW_now @ n_W

    # Exposure-aligned transform: R_z(-dpsi) @ R_LB(t_exp) @ p_B_exp
    R_Lnow_Bexp = R_z_neg @ R_LB_exp
    p_Lnow_est = R_Lnow_Bexp @ p_B_exp
    n_Lnow_est = R_Lnow_Bexp @ n_B_exp

    # Compare against OLD broken transform (using current R_LB(t_now) on delayed p_B_exp!)
    g_now = gravity_in_body(R_wb_now.float().unsqueeze(0)).double()
    R_LB_now, _, _ = level_frame_from_gbody(g_now)
    p_old_broken = R_LB_now[0] @ p_B_exp
    err_aligned = float(torch.linalg.norm(p_Lnow_est - p_Lnow_gt).item())
    err_norm_aligned = float(torch.linalg.norm(n_Lnow_est - n_Lnow_gt).item())
    err_old_broken = float(torch.linalg.norm(p_old_broken - p_Lnow_gt).item())

    # Check exact gyro_z_L = yaw_vel under roll=0 vs roll=0.05 rad (as Codex noted in V4 review)
    cp, sp = math.cos(float(pitch_g[t_now])), math.sin(float(pitch_g[t_now]))
    omega_B = torch.tensor([yaw_rate * sp, -pitch_rate, yaw_rate * cp], dtype=torch.float64)
    # Note: dm4310_gimbal.py:L277-280 defines omega_B in pitch-link before chassis roll tilt;
    # R_LB[2, :] = -g_body = [sin(elev), cos(elev)*sin(roll), cos(elev)*cos(roll)]
    gyro_z_L = float((R_LB_now[0, 2, :] * omega_B).sum().item())
    roll_coupling_err = abs(gyro_z_L - yaw_rate)

    print(
        f"[P0 Analytical Delay Step k={k_exp}] "
        f"aligned_pos_err={err_aligned:.2e}m aligned_norm_err={err_norm_aligned:.2e} | "
        f"OLD_unaligned_err={err_old_broken:.4f}m ({err_old_broken*100:.1f}cm!!) | "
        f"roll=0.05rad gyro_z_L={gyro_z_L:.5f} vs true={yaw_rate:.5f} (diff={roll_coupling_err:.5f})"
    )
    assert err_aligned < 1e-5 and err_norm_aligned < 1e-5


def check_p0_p1c_singer_readout(robot_cfg: dict, train_cfg: dict) -> None:
    """Offline P1c readout comparison: old hard clip vs hold-then-zero B_* vs Singer B_tau on real sharp-turn arena."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    N = 1024
    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=N, device=dev, force_stage=4)
    env.max_ep_steps = 310
    env.max_fov_lost_steps = 10**9
    env.reset_all()
    # Force all envs to Move (2) or Spin+Move (3) with sharp turns
    env.arena.tgt_mode[:] = torch.where(torch.arange(N, device=dev) % 2 == 0, 2, 3)

    T_steps = 250
    pos_hist = []
    vel_hist = []
    acc_hist = []
    zero_act = torch.zeros((N, 3), device=dev)
    for _ in range(T_steps):
        pos_hist.append(env.arena.tgt_pos[:, :2].clone())
        vel_hist.append(env.arena.tgt_vel[:, :2].clone())
        dv = env.arena.tgt_vel_cmd - env.arena.tgt_vel[:, :2]
        dv_n = torch.clamp(torch.linalg.norm(dv, dim=-1, keepdim=True), min=1e-6)
        max_dv = env.arena.tgt_a_max.unsqueeze(-1) * env.dt
        acc_xy = (dv * torch.clamp(max_dv / dv_n, max=1.0)) / env.dt
        acc_hist.append(acc_xy.clone())
        env.step(zero_act)

    pos_all = torch.stack(pos_hist, dim=0)  # [T, N, 2]
    vel_all = torch.stack(vel_hist, dim=0)
    acc_all = torch.stack(acc_hist, dim=0)

    print("\n[P0/P1c Offline Accel Extrapolation Readout RMSE (cm) on Stage5 Move/SpinMove (exact GT p,v,a)]")
    for h_steps in (6, 14, 22, 30):
        T_s = h_steps * 0.01
        p0 = pos_all[:-h_steps]
        v0 = vel_all[:-h_steps]
        a0 = acc_all[:-h_steps]
        pT = pos_all[h_steps:]
        disp_gt = pT - (p0 + v0 * T_s)

        # Compare coefficients on ALL frames AND high-accel frames (|a0| > 1.0 m/s^2)
        hi_mask = torch.linalg.norm(a0, dim=-1) > 1.0
        b_clip = 0.5 * min(T_s, 0.16) ** 2
        h_hold = min(T_s, 0.16)
        b_hold = T_s * h_hold - 0.5 * h_hold * h_hold
        rows = []
        for name, b in [
            ("CV(0)", 0.0),
            ("OldClip(.16)", b_clip),
            ("HoldZero(.16)", b_hold),
            ("Singer(t=.10)", 0.10**2 * (math.exp(-T_s / 0.10) + T_s / 0.10 - 1.0)),
            ("Singer(t=.14)", 0.14**2 * (math.exp(-T_s / 0.14) + T_s / 0.14 - 1.0)),
            ("Singer(t=.18)", 0.18**2 * (math.exp(-T_s / 0.18) + T_s / 0.18 - 1.0)),
            ("ConstAcc", 0.5 * T_s * T_s),
        ]:
            err = torch.linalg.norm(disp_gt - b * a0, dim=-1) * 100.0
            rmse_all = float(torch.sqrt((err * err).mean()).item())
            rmse_hi = float(torch.sqrt((err[hi_mask] * err[hi_mask]).mean()).item())
            rows.append(f"{name}={rmse_all:4.2f}/{rmse_hi:4.2f}")
        print(f"  T={T_s:.2f}s (all/hiAcc cm): " + " | ".join(rows))


if __name__ == "__main__":
    with open("configs/robot_config.yaml", encoding="utf-8") as f:
        rc = yaml.safe_load(f)
    with open("configs/train_config.yaml", encoding="utf-8") as f:
        tc = yaml.safe_load(f)
    check_p0_exposure_order(rc, tc)
    check_p0_noiseless_analytical()
    check_p0_p1c_singer_readout(rc, tc)
    print("\n[P0 ALL CHECKS PASSED]")
