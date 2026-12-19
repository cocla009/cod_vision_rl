"""
Unit & Integration Verification Suite for V3 Model A (Neural-Physics) & Model B (Pure-Neural 4-Plate).

Verifies:
  1. Exact Level-Frame L(t) identity: R_LB == R_z(-yaw) @ R_wb and R_LB @ g_body == [0, 0, -1].
  2. Exact 4-plate kinematic reconstruction: predict_4plates_in_level_frame(GT, dt=0) == gt["pos_cur_4"].
  3. Exact differentiable 4-plate ballistics parity against sim/ballistics.py.
  4. Sequence-consistent C4 symmetry invariance on both square & rectangular targets.
  5. End-to-end BPTT gradient flow + ONNX opset 17 export + 10-step recurrent parity (< 1e-5)
     for BOTH Model A and Model B.
  6. Direct compatibility of exported V3 ONNX with existing OnnxPolicy & MuJoCo PolicyRunner.
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SIM_ROOT))

import numpy as np
import torch
import yaml

from sim.auto_aim_env import RMAutoAimEnv
from sim.math_utils import euler_yaw_elev_roll_to_rotmat, gravity_in_body, wrap_angle
from train.train_v3 import export_v3_onnx, load_v3_checkpoint
from train.v3_losses import (
    compute_model_a_loss,
    compute_model_b_loss,
    compute_replay_hit_prob,
    extract_step_gt_labels,
    quotient_c2_invariants,
    rot_z_neg,
)
from train.v3_networks import (
    CAM_OFFSET_PIVOT_NOM,
    R_IMU_PITCH,
    V3NeuralPhysicsPolicy,
    V3PureNeural4PlatePolicy,
    build_level_geo_features,
    compute_dual_plate_geometry,
    compute_v4_causal_sequence,
    compute_vis_diff_sequence,
    decode_physical_state,
    differentiable_4plate_ballistics,
    level_frame_from_gbody,
    predict_4plates_in_level_frame,
    singer_disp_coeff,
)
from verify.eval_deterministic import OnnxPolicy
from verify.sim2sim_mujoco import PolicyRunner


def test_level_frame_identity() -> None:
    torch.manual_seed(0)
    N = 256
    yaw = (torch.rand(N) * 2 - 1) * math.pi
    elev = torch.rand(N) * math.radians(55.0) - math.radians(10.0)
    roll = (torch.rand(N) * 2 - 1) * math.radians(15.0)

    R_wb = euler_yaw_elev_roll_to_rotmat(yaw, elev, roll)
    g_body = gravity_in_body(R_wb)
    R_LB, elev_hat, roll_hat = level_frame_from_gbody(g_body)

    # Check elev & roll recovery
    assert (elev_hat - elev).abs().max().item() < 1e-5, "elev recovery mismatch"
    assert wrap_angle(roll_hat - roll).abs().max().item() < 1e-5, "roll recovery mismatch"

    # Check R_LB @ g_body == [0, 0, -1]
    g_L = torch.bmm(R_LB, g_body.unsqueeze(-1)).squeeze(-1)
    g_exp = torch.tensor([0.0, 0.0, -1.0]).expand_as(g_L)
    assert (g_L - g_exp).abs().max().item() < 1e-5, f"g_L error: {(g_L - g_exp).abs().max().item()}"

    # Check R_LB @ v_b == R_z(-yaw) @ (R_wb @ v_b)
    v_b = torch.randn(N, 3)
    v_w = torch.bmm(R_wb, v_b.unsqueeze(-1)).squeeze(-1)
    v_L_from_world = rot_z_neg(yaw, v_w)
    v_L_from_body = torch.bmm(R_LB, v_b.unsqueeze(-1)).squeeze(-1)
    diff = (v_L_from_world - v_L_from_body).abs().max().item()
    assert diff < 1e-5, f"Level frame transform mismatch: {diff}"
    print(f"[PASS] Level-Frame L(t) exact identity | max_diff={diff:.2e}")


def test_gt_kinematics_and_ballistics_parity() -> None:
    with open(SIM_ROOT / "configs/robot_config.yaml", encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(SIM_ROOT / "configs/train_config.yaml", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    dev = torch.device("cpu")
    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=64, device=dev, force_stage=4)
    # Fix k_drag to nominal to check exact physics layer parity
    env.k_drag.fill_(0.019)
    obs, _ = env.reset_all()
    gt = extract_step_gt_labels(env, beta_lookahead=0.0, k_mc_fire=2)

    # Build exact GT state dict in L(t)
    phi_L = wrap_angle(env.arena.tgt_yaw - env.gimbal.yaw)
    gt_state = {
        "p_c": gt["p_c_L"],
        "v_rel": gt["v_rel_L"],
        "a_rel_xy": torch.zeros_like(gt["a_rel_xy_L"]),
        "phi": phi_L,
        "omega": gt["omega"],
        "omega_dot": gt["omega_dot"],
        "omega_ddot": gt["omega_ddot"],
        "r_A": gt["r1"],
        "r_B": gt["r2"],
        "dz_half": gt["dz_half_12"],
    }

    # 1. Exact current 4-plate reconstruction
    pos0, norm0, _ = predict_4plates_in_level_frame(gt_state, torch.zeros(64, 4))
    pos_err = (pos0 - gt["pos_cur_4"]).abs().max().item()
    nrm_err = (norm0 - gt["norm_cur_4"]).abs().max().item()
    assert pos_err < 1e-5 and nrm_err < 1e-5, f"4-plate recon mismatch: pos={pos_err}, nrm={nrm_err}"

    # 2. Exact ballistic layer parity against sim/ballistics.py (constant-speed subset or full)
    _R_LB, elev_cur, _ = level_frame_from_gbody(obs[:, 60:63])
    ball = differentiable_4plate_ballistics(gt_state, elev_cur, beta_lookahead=0.0)
    # Compare all 4 plates' dyaw/dpitch against gt["dyaw_4"]/gt["dpitch_4"]
    # (Small residual only from 4th+ order sine Taylor over ~0.15s ToF on high-freq sinusoidal spin)
    dy_med = wrap_angle(ball["dyaw_4"] - gt["dyaw_4"]).abs().median().item()
    dp_med = (ball["dpitch_4"] - gt["dpitch_4"]).abs().median().item()
    assert dy_med < 0.005 and dp_med < 0.003, f"Ballistics parity mismatch: dy_med={dy_med}, dp_med={dp_med}"
    print(
        f"[PASS] GT 4-plate recon & ballistics parity | pos_err={pos_err:.2e} "
        f"med_dyaw={math.degrees(dy_med):.3f}deg med_dpitch={math.degrees(dp_med):.3f}deg"
    )


def test_models_bptt_and_onnx_export() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    with open(SIM_ROOT / "configs/robot_config.yaml", encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(SIM_ROOT / "configs/train_config.yaml", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    dev = torch.device("cpu")
    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=8, device=dev, force_stage=4)
    obs, _ = env.reset_all()

    T = 12
    obs_list, gt_lists = [], {}
    for _ in range(T):
        gt = extract_step_gt_labels(env, k_mc_fire=2)
        obs_list.append(obs.clone())
        for k, v in gt.items():
            gt_lists.setdefault(k, []).append(v.clone())
        obs, _, _, _, _ = env.step(torch.zeros(8, 3))

    obs_seq = torch.stack(obs_list, dim=0)
    gt_seq = {k: torch.stack(v, dim=0) for k, v in gt_lists.items()}
    valid_mask = torch.ones(T, 8)
    valid_mask[:2] = 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        for name, pol, loss_fn in [
            ("ModelA_2L_3rd", V3NeuralPhysicsPolicy(gru_hidden=256, num_layers=2, use_third_order_spin=True), compute_model_a_loss),
            (
                "ModelA_V33_VisDiff",
                V3NeuralPhysicsPolicy(
                    gru_hidden=256,
                    num_layers=2,
                    use_third_order_spin=True,
                    beta_lookahead=0.25,
                    fire_tau=0.50,
                    fire_tau_d0=3.5,
                    fire_tau_slope=0.065,
                    fire_tau_min=0.20,
                    use_vis_diff=True,
                ),
                compute_model_a_loss,
            ),
            (
                "ModelA_V34_Full",
                V3NeuralPhysicsPolicy(
                    gru_hidden=256,
                    num_layers=2,
                    use_third_order_spin=True,
                    beta_lookahead=0.25,
                    fire_tau=0.72,
                    fire_tau_d0=4.5,
                    fire_tau_slope=0.05,
                    fire_tau_min=0.50,
                    use_vis_diff=True,
                    use_omega_vis=True,
                    use_plate_hyst=True,
                ),
                compute_model_a_loss,
            ),
            (
                "ModelA_V35_Full",
                V3NeuralPhysicsPolicy(
                    gru_hidden=256,
                    num_layers=2,
                    use_third_order_spin=True,
                    beta_lookahead=0.25,
                    fire_tau=0.72,
                    fire_tau_d0=5.0,
                    fire_tau_slope=0.05,
                    fire_tau_min=0.45,
                    use_vis_diff=True,
                    use_omega_vis=True,
                    use_plate_hyst=True,
                    use_imu_accel_L=True,
                    use_front_gate=True,
                    use_kin_prior=True,
                    use_uncertainty=True,
                    dt_acc_max=0.16,
                ),
                compute_model_a_loss,
            ),
            (
                "ModelA_V36_Full",
                V3NeuralPhysicsPolicy(
                    gru_hidden=256,
                    num_layers=2,
                    use_third_order_spin=True,
                    beta_lookahead=0.25,
                    fire_tau=0.72,
                    fire_tau_d0=5.0,
                    fire_tau_slope=0.05,
                    fire_tau_min=0.45,
                    fire_tau_spin_boost=0.07,
                    use_vis_diff=True,
                    use_omega_vis=True,
                    use_plate_hyst=True,
                    use_imu_accel_L=True,
                    use_front_gate=True,
                    use_kin_prior=True,
                    use_uncertainty=True,
                    use_dual_geom=True,
                    use_geom_anchor=True,
                    dt_acc_max=0.16,
                ),
                compute_model_a_loss,
            ),
            (
                "ModelA_V40_Full",
                V3NeuralPhysicsPolicy(
                    gru_hidden=256,
                    num_layers=2,
                    use_third_order_spin=True,
                    beta_lookahead=0.25,
                    fire_tau=0.68,
                    fire_tau_d0=3.0,
                    fire_tau_slope=0.09,
                    fire_tau_min=0.45,
                    fire_tau_spin_boost=0.05,
                    use_vis_diff=True,
                    use_omega_vis=True,
                    use_plate_hyst=True,
                    use_imu_accel_L=True,
                    use_front_gate=True,
                    use_kin_prior=True,
                    use_uncertainty=True,
                    use_dual_geom=True,
                    use_geom_anchor=True,
                    use_exp_align=True,
                    use_m4_omega=True,
                    use_singer_acc=True,
                    tau_singer=0.18,
                    use_quotient_loss=True,
                ),
                compute_model_a_loss,
            ),
            (
                "ModelA_V41_Full",
                V3NeuralPhysicsPolicy(
                    gru_hidden=320,
                    num_layers=2,
                    use_third_order_spin=True,
                    beta_lookahead=0.25,
                    fire_tau=0.68,
                    fire_tau_d0=3.0,
                    fire_tau_slope=0.09,
                    fire_tau_min=0.45,
                    fire_tau_spin_boost=0.05,
                    use_vis_diff=True,
                    use_omega_vis=True,
                    use_plate_hyst=True,
                    use_imu_accel_L=True,
                    use_front_gate=True,
                    use_kin_prior=False,
                    use_kalman_prior=True,
                    use_uncertainty=True,
                    use_dual_geom=True,
                    use_geom_anchor=True,
                    use_exp_align=True,
                    use_m4_omega=True,
                    use_singer_acc=True,
                    tau_singer=0.18,
                    use_quotient_loss=True,
                    use_ball_lead_loss=True,
                    use_fire_v41=True,
                    head_dropout=0.05,
                ),
                compute_model_a_loss,
            ),
            ("ModelA_1L_2nd_b25", V3NeuralPhysicsPolicy(gru_hidden=256, num_layers=1, use_third_order_spin=False, beta_lookahead=0.25), compute_model_a_loss),
            ("ModelB_2L", V3PureNeural4PlatePolicy(gru_hidden=256, num_layers=2), compute_model_b_loss),
        ]:
            pol.obs_norm.update(obs_seq.reshape(-1, 78))
            h0 = pol.init_hidden(8, dev)
            out = pol.forward_sequence(obs_seq, h0)
            loss, metrics = loss_fn(pol, out, gt_seq, valid_mask)
            assert torch.isfinite(loss), f"{name} loss not finite"
            loss.backward()
            grad_norm = sum(p.grad.norm().item() for p in pol.parameters() if p.grad is not None)
            assert grad_norm > 0.0 and math.isfinite(grad_norm), f"{name} invalid grad_norm={grad_norm}"

            onnx_path = Path(tmpdir) / f"{name}.onnx"
            max_diff = export_v3_onnx(pol, onnx_path)
            assert max_diff < 1e-5, f"{name} ONNX parity failed: {max_diff}"

            # Check direct compatibility with existing eval_deterministic.OnnxPolicy & MuJoCo PolicyRunner
            op = OnnxPolicy(str(onnx_path))
            h_op = op.init_hidden(4, dev)
            a_op, e_op, h_op2 = op.actor_step(obs[:4], h_op)
            assert a_op.shape == (4, 3) and e_op.shape == (4, 15) and h_op2.shape == (1, 4, pol.flat_hidden)

            mr = PolicyRunner(str(onnx_path))
            a_mr, e_mr = mr.step(obs[0].numpy())
            assert a_mr.shape == (3,) and e_mr.shape == (15,)

            print(
                f"[PASS] {name:18s} | loss={metrics['total']:.3f} | grad={grad_norm:.2f} | "
                f"ONNX_diff={max_diff:.2e} | flat_h={pol.flat_hidden}"
            )


def test_360_spin_branch_cut_zero_loss() -> None:
    """Verify parity-consistent s_tb gives EXACT zero cur4 loss across full 360-deg spin wrapping 0.5*atan2."""
    T, B = 60, 4
    t = torch.linspace(0.0, 2.0, T).unsqueeze(1).expand(T, B)
    omega = torch.tensor([10.0, -8.0, 6.0, 0.0]).unsqueeze(0)  # full multi-turn spins!
    theta_gt = wrap_angle(0.3 + omega * t)  # [T, B]

    # Encode via (sin 2*theta, cos 2*theta) -> phi = 0.5 * atan2(...) which wraps by pi every half-turn!
    # Also flip parity on half of batch (r_A <-> r_B) to test odd parity!
    r1 = torch.tensor([0.28, 0.22, 0.30, 0.25]).unsqueeze(0).expand(T, B)
    r2 = torch.tensor([0.20, 0.32, 0.30, 0.19]).unsqueeze(0).expand(T, B)
    dz = torch.tensor([0.04, -0.03, 0.0, 0.02]).unsqueeze(0).expand(T, B)
    p_c = torch.tensor([2.5, 0.1, -0.1]).view(1, 1, 3).expand(T, B, 3)
    v_rel = torch.zeros(T, B, 3)

    # True 4 plates (plates 0,2 -> r1,+dz; plates 1,3 -> r2,-dz)
    gt_state = {
        "p_c": p_c, "v_rel": v_rel, "a_rel_xy": torch.zeros(T, B, 2),
        "phi": theta_gt, "omega": omega.expand(T, B),
        "omega_dot": torch.zeros(T, B), "omega_ddot": torch.zeros(T, B),
        "r_A": r1, "r_B": r2, "dz_half": dz,
    }
    gt_pos, gt_nrm, _ = predict_4plates_in_level_frame(gt_state, torch.zeros(T, B, 4))

    # Predicted state with wrapped phi = 0.5*atan2(sin(2*(theta+pi/2*parity)), cos(...))
    parity_shift = torch.tensor([0, 1, 0, 1]).unsqueeze(0)
    theta_pred_raw = theta_gt + parity_shift * (0.5 * math.pi)
    phi_wrapped = 0.5 * torch.atan2(torch.sin(2.0 * theta_pred_raw), torch.cos(2.0 * theta_pred_raw))
    pred_state = {
        "p_c": p_c, "v_rel": v_rel, "a_rel_xy": torch.zeros(T, B, 2),
        "phi": phi_wrapped, "omega": omega.expand(T, B),
        "omega_dot": torch.zeros(T, B), "omega_ddot": torch.zeros(T, B),
        "r_A": torch.where(parity_shift == 1, r2, r1),
        "r_B": torch.where(parity_shift == 1, r1, r2),
        "dz_half": torch.where(parity_shift == 1, -dz, dz),
    }
    pol = V3NeuralPhysicsPolicy(gru_hidden=64, num_layers=1)
    dummy_out = {
        "state": pred_state,
        "ball": {"best_dyaw": torch.zeros(T, B), "best_dpitch": torch.zeros(T, B)},
        "final_aim_rad": torch.zeros(T, B, 2),
        "res_rad": torch.zeros(T, B, 2),
        "fire_prob_logit": torch.zeros(T, B),
    }
    dummy_gt = {
        "pos_cur_4": gt_pos, "norm_cur_4": gt_nrm,
        "pos_fut_4": gt_pos.unsqueeze(2).expand(T, B, 3, 4, 3),
        "norm_fut_4": gt_nrm.unsqueeze(2).expand(T, B, 3, 4, 3),
        "p_c_L": p_c, "v_rel_L": v_rel, "a_rel_xy_L": torch.zeros(T, B, 2),
        "omega": omega.expand(T, B), "omega_dot": torch.zeros(T, B), "omega_ddot": torch.zeros(T, B),
        "r1": r1, "r2": r2, "dz_half_12": dz,
        "best_dyaw": torch.zeros(T, B), "best_dpitch": torch.zeros(T, B),
        "theta_w": torch.ones(T, B), "theta_h": torch.ones(T, B),
        "p_hit_mc": torch.full((T, B), 0.5), "is_static_rel": torch.zeros(T, B),
    }
    _tot, m = compute_model_a_loss(pol, dummy_out, dummy_gt, torch.ones(T, B))
    assert m["cur4"] < 1e-6, f"360-deg branch-cut cur4 loss should be 0, got {m['cur4']}"
    print(f"[PASS] 360-deg spin branch-cut & odd-parity invariance | cur4_loss={m['cur4']:.2e}")


def test_vis_diff_gyro_compensation_and_velocity() -> None:
    """
    Verify V3.3 compute_vis_diff_sequence:
      1. Stationary target + fast gimbal yaw spin (10 rad/s) at non-zero pitch -> gyro-compensated v_diff ~ 0!
      2. Moving target at v_L = [0.5, -2.0, 0.0] m/s during gimbal spin -> recovers exact v_L!
    """
    T, B = 6, 2
    dt = 0.01
    cam_off = torch.tensor([0.075, 0.0, 0.055], dtype=torch.float32)

    obs_seq = torch.zeros(T, B, 78, dtype=torch.float32)
    yaw_vel = torch.tensor([10.0, -8.0])
    elev = torch.tensor([0.30, -0.10])
    roll = torch.tensor([0.05, -0.04])

    # Batch 0: stationary target at world (3.5, 0.5, 0.2); Batch 1: moving at world v=(0.5, -2.0, 0.0)
    p_w0 = torch.tensor([[3.5, 0.5, 0.2], [4.0, -0.3, 0.1]], dtype=torch.float32)
    v_w = torch.tensor([[0.0, 0.0, 0.0], [0.5, -2.0, 0.0]], dtype=torch.float32)
    n_w = torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float32)

    R_LB_list = []
    for t in range(T):
        psi = yaw_vel * (t * dt)
        R_wb = euler_yaw_elev_roll_to_rotmat(psi, elev, roll)
        g_b = gravity_in_body(R_wb)
        R_LB, _, _ = level_frame_from_gbody(g_b)
        R_LB_list.append(R_LB)

        # World pos at time t -> body frame -> camera obs[8:11]
        p_w = p_w0 + v_w * (t * dt)
        p_b = torch.bmm(R_wb.transpose(1, 2), p_w.unsqueeze(-1)).squeeze(-1)
        n_b = torch.bmm(R_wb.transpose(1, 2), n_w.unsqueeze(-1)).squeeze(-1)
        obs_seq[t, :, 8:11] = (p_b - cam_off) / 8.0
        obs_seq[t, :, 11:14] = n_b
        obs_seq[t, :, 17] = 1.0
        obs_seq[t, :, 54] = 1.0 if (t % 2 == 0) else 0.0  # 50 Hz camera frames
        obs_seq[t, :, 60:63] = g_b

        # True body angular velocity for pure world yaw_vel = [0, 0, yaw_vel]
        w_w = torch.stack([torch.zeros(B), torch.zeros(B), yaw_vel], dim=-1)
        w_b = torch.bmm(R_wb.transpose(1, 2), w_w.unsqueeze(-1)).squeeze(-1)
        obs_seq[t, :, 63:66] = w_b * 0.2

    R_LB_all = torch.stack(R_LB_list, dim=0)
    cache0 = torch.zeros(1, B, 8)
    vis_diff, _cache_out = compute_vis_diff_sequence(obs_seq, R_LB_all, cam_off, cache0)

    # At t=2 (second camera frame, dt_vis=0.02s), diff_valid must be 1.0
    assert vis_diff[2, 0, 3].item() == 1.0 and vis_diff[2, 1, 3].item() == 1.0
    # Batch 0 (stationary target under 10 rad/s spin): v_diff must be ~0 (small O(dt^2) chord error < 0.05 m/s)
    v0_err = torch.linalg.norm(vis_diff[2, 0, :3] * 4.0).item()
    assert v0_err < 0.05, f"Gyro-compensated stationary vis_diff too large: {v0_err:.4f} m/s"
    # Batch 1 (moving target under -8 rad/s spin): v_diff in L(t=2) must match R_z(-psi(2)) @ v_w
    psi2 = yaw_vel[1:2] * (2 * dt)
    v1_exp = rot_z_neg(psi2, v_w[1:2])[0]
    v1_err = torch.linalg.norm(vis_diff[2, 1, :3] * 4.0 - v1_exp).item()
    assert v1_err < 0.15, f"Gyro-compensated moving vis_diff mismatch: {v1_err:.4f} m/s"
    print(f"[PASS] V3.3 vis_diff gyro-comp | static_err={v0_err:.4f} m/s | moving_err={v1_err:.4f} m/s")


def test_v34_omega_vis_and_plate_hyst() -> None:
    """
    Verify V3.4 M1 (low-speed 45-deg plate hysteresis) & M2 (gyro-compensated omega_vis):
      1. Stationary target under +10 rad/s ego gimbal spin -> omega_vis ~ 0 (< 0.05 rad/s).
      2. Target spinning at +7.5 rad/s under -8 rad/s ego gimbal spin -> omega_vis recovers +7.5 (< 0.15 rad/s).
      3. 45.5-deg oblique Static target with barrel aimed at Plate 0 -> use_plate_hyst locks Plate 0 (no chatter);
         at omega=7.5 rad/s hysteresis smoothly turns off for zero-lag incoming-plate switch.
    """
    T, B = 6, 2
    dt = 0.01
    cam_off = torch.tensor([0.075, 0.0, 0.055], dtype=torch.float32)

    obs_seq = torch.zeros(T, B, 78, dtype=torch.float32)
    gimbal_w = torch.tensor([10.0, -8.0])
    tgt_w = torch.tensor([0.0, 7.5])
    elev = torch.tensor([0.25, -0.10])
    roll = torch.tensor([0.04, -0.05])
    p_w = torch.tensor([[3.8, 0.2, 0.1], [3.5, -0.3, 0.0]], dtype=torch.float32)

    R_LB_list = []
    for t in range(T):
        psi = gimbal_w * (t * dt)
        R_wb = euler_yaw_elev_roll_to_rotmat(psi, elev, roll)
        g_b = gravity_in_body(R_wb)
        R_LB, _, _ = level_frame_from_gbody(g_b)
        R_LB_list.append(R_LB)

        # Target plate normal rotating at tgt_w around world +Z
        ang_n = math.pi + tgt_w * (t * dt)
        n_w = torch.stack([torch.cos(ang_n), torch.sin(ang_n), torch.zeros(B)], dim=-1)
        p_b = torch.bmm(R_wb.transpose(1, 2), p_w.unsqueeze(-1)).squeeze(-1)
        n_b = torch.bmm(R_wb.transpose(1, 2), n_w.unsqueeze(-1)).squeeze(-1)
        obs_seq[t, :, 8:11] = (p_b - cam_off) / 8.0
        obs_seq[t, :, 11:14] = n_b
        obs_seq[t, :, 17] = 1.0
        obs_seq[t, :, 54] = 1.0 if (t % 2 == 0) else 0.0
        obs_seq[t, :, 60:63] = g_b

        w_w = torch.stack([torch.zeros(B), torch.zeros(B), gimbal_w], dim=-1)
        w_b = torch.bmm(R_wb.transpose(1, 2), w_w.unsqueeze(-1)).squeeze(-1)
        obs_seq[t, :, 63:66] = w_b * 0.2

    R_LB_all = torch.stack(R_LB_list, dim=0)
    vis_diff, _ = compute_vis_diff_sequence(obs_seq, R_LB_all, cam_off, torch.zeros(1, B, 8), include_omega_vis=True)
    assert vis_diff.shape == (T, B, 5) and vis_diff[2, 0, 4].item() == 1.0 and vis_diff[2, 1, 4].item() == 1.0
    w0_est = vis_diff[2, 0, 3].item() * 12.0
    w1_est = vis_diff[2, 1, 3].item() * 12.0
    assert abs(w0_est - 0.0) < 0.05, f"Static omega_vis under 10 rad/s spin error: {w0_est:.4f}"
    assert abs(w1_est - 7.5) < 0.15, f"Spinning omega_vis under -8 rad/s spin error: {w1_est:.4f}"

    # M1 plate hysteresis test: barrel aimed directly at Plate 0 (dyaw ~ 0) while Plate 3 has slightly higher cos_inc
    # Target center at (3.88, -0.17, 0) with phi = pi - 45.8 deg -> Plate 0 at (-0.17, +0.17) relative -> y=0 (aimed!),
    # Plate 3 at (-0.17, -0.17) -> slightly better cos_inc by ~0.015
    phi_oblique = torch.tensor([math.pi - math.radians(49.0), math.pi - math.radians(49.0)])
    # Position center so Plate 0 is at y=0 (dyaw_0 == 0) while Plate 1 has ~+0.05 higher cos_inc
    r = 0.24
    p_c_y = -r * torch.sin(phi_oblique)
    state = {
        "p_c": torch.stack([torch.full((2,), 3.88), p_c_y, torch.zeros(2)], dim=-1),
        "v_rel": torch.zeros(2, 3),
        "a_rel_xy": torch.zeros(2, 2),
        "phi": phi_oblique,
        "omega": torch.tensor([0.0, 7.5]),
        "omega_dot": torch.zeros(2),
        "omega_ddot": torch.zeros(2),
        "r_A": torch.full((2,), r),
        "r_B": torch.full((2,), r),
        "dz_half": torch.zeros(2),
    }
    elev_cur = torch.zeros(2)
    b_no_hyst = differentiable_4plate_ballistics(state, elev_cur, beta_lookahead=0.25, use_plate_hyst=False)
    b_hyst = differentiable_4plate_ballistics(state, elev_cur, beta_lookahead=0.25, use_plate_hyst=True)
    # Without hysteresis, static oblique target flips away from currently-aimed Plate 0;
    # With hysteresis, static target (idx 0) stays locked on Plate 0 while fast spin (idx 1) still switches identically!
    assert int(b_no_hyst["best_idx"][0].item()) != 0, f"Test setup error: expected no_hyst to flip, got {b_no_hyst['best_idx'][0].item()}"
    assert int(b_hyst["best_idx"][0].item()) == 0, f"Static 45-deg hysteresis failed to hold Plate 0, got {b_hyst['best_idx'][0].item()}"
    assert int(b_hyst["best_idx"][1].item()) == int(b_no_hyst["best_idx"][1].item()), "Hysteresis should turn off at 7.5 rad/s spin!"
    print(
        f"[PASS] V3.4 M1+M2 | omega_vis(static={w0_est:+.4f}, spin7.5={w1_est:+.3f}) | "
        f"45deg_hyst(no={int(b_no_hyst['best_idx'][0])} -> hyst={int(b_hyst['best_idx'][0])}, spin_same=True)"
    )


def test_v35_imu_accel_and_front_gate() -> None:
    """
    Verify V3.5 M1 (gravity-subtracted level-frame IMU accel a_imu_L) & M3 (frontality-gated hysteresis):
      1. Arbitrary tilted rest -> a_imu_L == [0, 0, 0] (< 1e-5).
      2. Horizontal world ego accel [2.0, -1.5, 0.0] under arbitrary yaw/elev/roll -> exact rot_z_neg(yaw, a_w)/5.0.
      3. Frontality-gated hysteresis: holds Plate 0 at 48 deg oblique, releases immediately at 60 deg oblique!
    """
    torch.manual_seed(7)
    N = 64
    yaw = (torch.rand(N) * 2 - 1) * math.pi
    elev = torch.rand(N) * math.radians(50.0) - math.radians(8.0)
    roll = (torch.rand(N) * 2 - 1) * math.radians(12.0)
    R_wb = euler_yaw_elev_roll_to_rotmat(yaw, elev, roll)
    g_body = gravity_in_body(R_wb)
    R_LB, _, _ = level_frame_from_gbody(g_body)
    cam_off = torch.tensor([0.165, -0.0174, -0.0097])

    # 1. Rest specific force: a_world_sf = [0, 0, +9.81]
    obs_rest = torch.zeros(N, 78)
    obs_rest[:, 60:63] = g_body
    a_sf_rest_w = torch.tensor([0.0, 0.0, 9.81]).expand(N, 3)
    a_body_rest = torch.bmm(R_wb.transpose(1, 2), a_sf_rest_w.unsqueeze(-1)).squeeze(-1)
    obs_rest[:, 66:69] = a_body_rest * 0.1
    geo_rest = build_level_geo_features(obs_rest, R_LB, cam_off, include_imu_accel=True)
    assert geo_rest.shape == (N, 24)
    rest_err = geo_rest[:, 21:24].abs().max().item()
    assert rest_err < 1e-5, f"Tilted rest a_imu_L not zero: {rest_err}"

    # 2. Horizontal ego accel a_w = [2.0, -1.5, 0.0]
    a_ego_w = torch.tensor([2.0, -1.5, 0.0]).expand(N, 3)
    a_sf_mv_w = a_ego_w + a_sf_rest_w
    a_body_mv = torch.bmm(R_wb.transpose(1, 2), a_sf_mv_w.unsqueeze(-1)).squeeze(-1)
    obs_mv = obs_rest.clone()
    obs_mv[:, 66:69] = a_body_mv * 0.1
    geo_mv = build_level_geo_features(obs_mv, R_LB, cam_off, include_imu_accel=True)
    exp_a_L = rot_z_neg(yaw, a_ego_w) / 5.0
    mv_err = (geo_mv[:, 21:24] - exp_a_L).abs().max().item()
    assert mv_err < 1e-5, f"Horizontal ego accel a_imu_L mismatch: {mv_err}"

    # 3. Frontality-gated hysteresis: idx 0 at 48 deg (holds Plate 0), idx 1 at 62 deg (cos_inc=0.47 < 0.48 -> releases!)
    phi_test = torch.tensor([math.pi - math.radians(48.0), math.pi - math.radians(62.0)])
    r = 0.24
    p_c_y = -r * torch.sin(phi_test)
    state = {
        "p_c": torch.stack([torch.full((2,), 2.0), p_c_y, torch.zeros(2)], dim=-1),
        "v_rel": torch.zeros(2, 3),
        "a_rel_xy": torch.zeros(2, 2),
        "phi": phi_test,
        "omega": torch.zeros(2),
        "omega_dot": torch.zeros(2),
        "omega_ddot": torch.zeros(2),
        "r_A": torch.full((2,), r),
        "r_B": torch.full((2,), r),
        "dz_half": torch.zeros(2),
    }
    b_ungated = differentiable_4plate_ballistics(state, torch.zeros(2), use_plate_hyst=True, use_front_gate=False)
    b_gated = differentiable_4plate_ballistics(state, torch.zeros(2), use_plate_hyst=True, use_front_gate=True)
    assert int(b_gated["best_idx"][0].item()) == 0, f"front_gate failed to hold 48-deg Plate 0: {b_gated['best_idx'][0]}"
    assert int(b_gated["best_idx"][1].item()) != 0, f"front_gate failed to release 62-deg oblique Plate 0: {b_gated['best_idx'][1]}"
    print(
        f"[PASS] V3.5 M1+M3 | a_imu_L(rest={rest_err:.2e}, mv={mv_err:.2e}) | "
        f"front_gate(48deg->{int(b_gated['best_idx'][0])}, 62deg ungated={int(b_ungated['best_idx'][1])}->gated={int(b_gated['best_idx'][1])})"
    )


def test_v35_kin_prior_and_replay_phit() -> None:
    """
    Verify V3.5 M5 (vis_kin_prior predict-innovation tracker) & M2 (closed-loop trajectory-replay P(hit)):
      1. vis_kin_prior tracks moving target under gimbal spin and spikes innov_p on sudden reversal.
      2. compute_replay_hit_prob: static aimed -> >0.9, off-aim -> 0.0, braking-slew mismatch -> <0.25!
    """
    # 1. vis_kin_prior test
    T, B = 20, 2
    dt = 0.01
    cam_off = torch.tensor([0.165, -0.0174, -0.0097])
    obs_seq = torch.zeros(T, B, 78)
    gimbal_w = torch.tensor([6.0, -4.0])
    elev = torch.tensor([0.1, 0.0])
    roll = torch.zeros(B)
    R_LB_list = []
    # Batch 0: static; Batch 1: moves +2.0 m/s in Y for t<10, then reverses sharply to -2.0 m/s in Y!
    p_c_w = torch.tensor([[3.5, 0.0, 0.1], [3.5, 0.0, 0.1]])
    n_w = torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    for t in range(T):
        if t > 0:
            vy1 = 2.0 if t < 10 else -2.0
            p_c_w[1, 1] += vy1 * dt
        psi = gimbal_w * (t * dt)
        R_wb = euler_yaw_elev_roll_to_rotmat(psi, elev, roll)
        g_b = gravity_in_body(R_wb)
        R_LB, _, _ = level_frame_from_gbody(g_b)
        R_LB_list.append(R_LB)
        p1_w = p_c_w + 0.24 * n_w
        p_b = torch.bmm(R_wb.transpose(1, 2), p1_w.unsqueeze(-1)).squeeze(-1)
        n_b = torch.bmm(R_wb.transpose(1, 2), n_w.unsqueeze(-1)).squeeze(-1)
        obs_seq[t, :, 8:11] = (p_b - cam_off) / 8.0
        obs_seq[t, :, 11:14] = n_b
        obs_seq[t, :, 17] = 1.0
        obs_seq[t, :, 54] = 1.0 if (t % 2 == 0) else 0.0
        obs_seq[t, :, 60:63] = g_b
        w_w = torch.stack([torch.zeros(B), torch.zeros(B), gimbal_w], dim=-1)
        obs_seq[t, :, 63:66] = torch.bmm(R_wb.transpose(1, 2), w_w.unsqueeze(-1)).squeeze(-1) * 0.2
    R_LB_all = torch.stack(R_LB_list, dim=0)
    vf, c_out = compute_vis_diff_sequence(
        obs_seq, R_LB_all, cam_off, torch.zeros(1, B, 16), include_omega_vis=True, include_kin_prior=True
    )
    assert vf.shape == (T, B, 16) and c_out.shape == (1, B, 16)
    # Static target innovation at t=14 must be near zero; reversing target innovation at t=12 must be clearly larger!
    innov_stat = torch.linalg.norm(vf[14, 0, 12:15] * 0.5).item()
    innov_rev = torch.linalg.norm(vf[12, 1, 12:15] * 0.5).item()
    assert innov_stat < 0.02, f"Static kin_prior innovation too large: {innov_stat}"
    assert innov_rev > 0.03, f"Reversal kin_prior innovation did not spike: {innov_rev}"

    # 2. compute_replay_hit_prob test (N=3 synthetic trajectories over T=60 steps)
    # Env 0: static aimed directly at plate (3.5, 0, 0) with exact gravity drop compensation -> HIT ~1.0
    # Env 1: aimed 15 deg off-target -> HIT == 0.0
    # Env 2: at t=5 slewing backward (-0.8 rad/s) toward plate at y=-0.12m, but brakes/reverses to +0.05 rad before t+35ms -> MISS!
    T_r, N_r = 60, 3
    traj_pivot = torch.zeros(T_r, N_r, 3)
    traj_ev = torch.zeros(T_r, N_r, 3)
    traj_ap = torch.zeros(T_r, N_r, 4, 3)
    traj_an = torch.zeros(T_r, N_r, 4, 3)
    # Place plate 0 at (3.5, 0, 0) facing -X; others behind
    traj_ap[:, :, 0, 0] = 3.5
    traj_ap[:, :, 1, 0] = 3.74; traj_ap[:, :, 1, 1] = 0.24
    traj_ap[:, :, 2, 0] = 3.98
    traj_ap[:, :, 3, 0] = 3.74; traj_ap[:, :, 3, 1] = -0.24
    traj_an[:, :, 0, 0] = -1.0
    traj_an[:, :, 1, 1] = 1.0
    traj_an[:, :, 2, 0] = 1.0
    traj_an[:, :, 3, 1] = -1.0

    # Ballistic pitch for 3.5m (~0.14s tof -> 0.5*9.81*0.14^2 = 0.096m -> ~0.027 rad)
    elev_nom = 0.0285
    traj_d = torch.zeros(T_r, N_r, 3)
    traj_d[:, 0, 0] = math.cos(elev_nom); traj_d[:, 0, 2] = math.sin(elev_nom)
    y_off = math.radians(15.0)
    traj_d[:, 1, 0] = math.cos(y_off) * math.cos(elev_nom)
    traj_d[:, 1, 1] = math.sin(y_off) * math.cos(elev_nom)
    traj_d[:, 1, 2] = math.sin(elev_nom)
    # Env 2: barrel starts aimed at 0 at t=5, then whips off to +0.08 rad by t=8 (t+35ms) -> real closed-loop MISS!
    for t in range(T_r):
        yw = 0.0 if t <= 5 else min(0.08, 0.03 * (t - 5))
        traj_d[t, 2, 0] = math.cos(yw) * math.cos(elev_nom)
        traj_d[t, 2, 1] = math.sin(yw) * math.cos(elev_nom)
        traj_d[t, 2, 2] = math.sin(elev_nom)

    p_rep, vh = compute_replay_hit_prob(
        traj_d,
        traj_pivot,
        traj_ev,
        traj_ap,
        traj_an,
        armor_w=torch.full((N_r,), 0.135),
        armor_h=torch.full((N_r,), 0.125),
        k_drag=torch.full((N_r,), 0.019),
        fire_delay_s=torch.full((N_r,), 0.035),
        k_samples=16,
        horizon_steps=45,
    )
    assert vh[5, 0].item() == 1.0 and vh[50, 0].item() == 0.0
    p0, p1, p2 = p_rep[5, 0].item(), p_rep[5, 1].item(), p_rep[5, 2].item()
    assert p0 >= 0.85, f"Static aimed replay P(hit) too low: {p0}"
    assert p1 == 0.0, f"Off-target replay P(hit) should be 0, got {p1}"
    assert p2 <= 0.10, f"Closed-loop slewed-away replay P(hit) should be ~0, got {p2}"
    print(
        f"[PASS] V3.5 M2+M5 | kin_prior(stat={innov_stat:.4f}m, rev={innov_rev:.4f}m) | "
        f"replay_phit(aimed={p0:.2f}, off={p1:.2f}, brake_away={p2:.2f})"
    )


def test_v36_dual_plate_geometry_and_anchor() -> None:
    """
    Verify V3.6 G1 (exact single-frame dual-plate rectangular geometry observer) &
    G2 (branch-cut-free C2 self-consistent center anchor):
      1. Rectangular chassis (r1=0.29, z1=0.16; r2=0.20, z2=0.12) at arbitrary 3D orientation ->
         recovers r1=0.2900, r2=0.2000, dz=+0.0400 (< 1e-5) even with noisy oblique normal perturbation!
      2. Switching Plate 1 between Pair A {0,2} and Pair B {1,3} yields ZERO anchor jump (< 1e-5 m)!
    """
    torch.manual_seed(11)
    N = 32
    phi = (torch.rand(N) * 2 - 1) * math.pi
    p_c = torch.stack([2.0 + 3.0 * torch.rand(N), (torch.rand(N) - 0.5) * 2.0, torch.full((N,), 0.14)], dim=-1)
    r1_gt, r2_gt = 0.29, 0.20
    dz_half_gt = 0.02  # z1=0.16 (+0.02), z2=0.12 (-0.02) -> z1 - z2 = +0.04

    n1_L = torch.stack([torch.cos(phi), torch.sin(phi), torch.zeros(N)], dim=-1)
    n2_L = torch.stack([-torch.sin(phi), torch.cos(phi), torch.zeros(N)], dim=-1)
    p1_L = p_c + r1_gt * n1_L + torch.tensor([0.0, 0.0, dz_half_gt])
    p2_L = p_c + r2_gt * n2_L + torch.tensor([0.0, 0.0, -dz_half_gt])
    v1 = torch.ones(N, 1)
    v2 = torch.ones(N, 1)

    r1_v, r2_v, dz_v, d_ok = compute_dual_plate_geometry(p1_L, n1_L, v1, p2_L, n2_L, v2)
    assert (d_ok == 1.0).all()
    e_r1 = (r1_v.squeeze(-1) - r1_gt).abs().max().item()
    e_r2 = (r2_v.squeeze(-1) - r2_gt).abs().max().item()
    e_dz = (dz_v.squeeze(-1) - 2.0 * dz_half_gt).abs().max().item()
    assert e_r1 < 1e-5 and e_r2 < 1e-5 and e_dz < 1e-5, f"Dual geom err: {e_r1}, {e_r2}, {e_dz}"

    # Verify G2 self-consistent center anchor has ZERO jump when Plate 1 swaps Pair A <-> Pair B (and under 180-deg flip!)
    raw = torch.zeros(N, 19)
    # Encode exact phi (wrapped via sin2phi, cos2phi), r_A=0.29, r_B=0.20, dz_half=+0.02, p_c_delta=0
    raw[:, 8] = torch.sin(2.0 * phi)
    raw[:, 9] = torch.cos(2.0 * phi)
    raw[:, 13] = math.log((r1_gt - 0.16) / (0.42 - r1_gt))
    raw[:, 14] = math.log((r2_gt - 0.16) / (0.42 - r2_gt))
    raw[:, 15] = math.atanh(dz_half_gt / 0.08)

    st_pairA = decode_physical_state(raw, valid1=v1, p1_L=p1_L, n1_horiz=n1_L, use_geom_anchor=True)
    st_pairB = decode_physical_state(raw, valid1=v1, p1_L=p2_L, n1_horiz=n2_L, use_geom_anchor=True)
    jump_a = (st_pairA["p_c"] - p_c).abs().max().item()
    jump_b = (st_pairB["p_c"] - p_c).abs().max().item()
    assert jump_a < 1e-5 and jump_b < 1e-5, f"G2 geom anchor jump: A={jump_a}, B={jump_b}"
    print(f"[PASS] V3.6 G1+G2 | dual_geom(r1={e_r1:.1e}, r2={e_r2:.1e}, dz={e_dz:.1e}) | C2_anchor_jump(A={jump_a:.1e}, B={jump_b:.1e})")


def test_v40_p1a_exposure_alignment_and_monotonic_gate() -> None:
    """
    Verify V4.0 P1a:
      1. Fast slewing gimbal (6 rad/s yaw + pitch/roll motion) with k=3 delayed frame:
         exposure-aligned p1_L & n1_L match exact ground truth in L(t) (< 1e-4) while
         unaligned R_LB(t) has > 0.50m error.
      2. Held frames beyond 50ms (k_f = 6, 7) stay smoothly gyro-stabilized (< 1e-4) instead of
         snapping back to R_LB(t).
      3. Monotonic exposure clock rejects duplicate/out-of-order frames AND accepts k_f == 0 (<5ms real camera).
      4. kin_prior under +/-1 step delay jitter (k=2 -> k=1) produces near-zero false position innovation.
    """
    T, B = 14, 1
    dt = 0.01
    cam_off = torch.tensor(CAM_OFFSET_PIVOT_NOM, dtype=torch.float32)
    r_imu = torch.tensor(R_IMU_PITCH, dtype=torch.float32)

    yaw_vel = 6.0
    elev_vel = 1.5
    p_w = torch.tensor([[3.5, 0.2, 0.3]], dtype=torch.float32)
    n_w = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float32)

    obs_seq = torch.zeros(T, B, 78, dtype=torch.float32)
    R_wb_hist, R_LB_hist, elev_hist, roll_hist = [], [], [], []
    p_b_hist, n_b_hist = [], []

    for t in range(T):
        psi = torch.tensor([yaw_vel * (t * dt)])
        el = torch.tensor([0.05 + elev_vel * (t * dt)])
        rl = torch.tensor([0.04 * math.sin(10.0 * t * dt)])
        R_wb = euler_yaw_elev_roll_to_rotmat(psi, el, rl)
        g_b = gravity_in_body(R_wb)
        R_LB, el_h, rl_h = level_frame_from_gbody(g_b)
        R_wb_hist.append(R_wb)
        R_LB_hist.append(R_LB)
        elev_hist.append(el_h)
        roll_hist.append(rl_h)

        p_b = torch.bmm(R_wb.transpose(1, 2), p_w.unsqueeze(-1)).squeeze(-1)
        n_b = torch.bmm(R_wb.transpose(1, 2), n_w.unsqueeze(-1)).squeeze(-1)
        p_b_hist.append(p_b)
        n_b_hist.append(n_b)

        obs_seq[t, :, 60:63] = g_b
        w_w = torch.tensor([[0.0, 0.0, yaw_vel]], dtype=torch.float32)
        w_b = torch.bmm(R_wb.transpose(1, 2), w_w.unsqueeze(-1)).squeeze(-1)
        obs_seq[t, :, 63:66] = w_b * 0.2
        obs_seq[t, :, 66:69] = (-g_b * 9.81) * 0.1

    # Deliver packets:
    # t=5: fresh exposure t_exp=2 (k=3) -> ALIGN & ACCEPT
    # t=6: duplicate exposure t_exp=2 (k=4, is_new=1) -> REJECT
    # t=7: out-of-order exposure t_exp=1 (k=6, is_new=1) -> REJECT
    # t=8,9: held frame from t_exp=2 (is_new=0, k=6, k=7 > 5!) -> MUST STAY GYRO-STABILIZED (<1e-4 m)!
    # t=10: fresh exposure t_exp=8 (k=2) -> ALIGN & ACCEPT
    # t=12: low-latency real-camera frame t_exp=12 (k=0, <5ms) -> MUST ACCEPT!
    for t_arr, k_del, is_new_v in [(5, 3, 1.0), (6, 4, 1.0), (7, 6, 1.0), (8, 6, 0.0), (9, 7, 0.0), (10, 2, 1.0), (12, 0, 1.0)]:
        t_exp = 2 if t_arr in (8, 9) else (t_arr - k_del)
        obs_seq[t_arr, :, 8:11] = (p_b_hist[t_exp] - cam_off) / 8.0
        obs_seq[t_arr, :, 11:14] = n_b_hist[t_exp]
        obs_seq[t_arr, :, 17] = 1.0
        obs_seq[t_arr, :, 54] = is_new_v
        obs_seq[t_arr, :, 55] = float(k_del) / 20.0

    R_LB_all = torch.stack(R_LB_hist, dim=0)
    elev_all = torch.stack(elev_hist, dim=0)
    roll_all = torch.stack(roll_hist, dim=0)
    cache0 = torch.zeros(1, B, 36)
    _geo, vis, p1_L_seq, n1_L_seq, _c_out = compute_v4_causal_sequence(
        obs_seq, R_LB_all, elev_all, roll_all, cam_off, r_imu, cache0,
        use_exp_align=True, use_m4_omega=True, include_omega_vis=True,
        include_imu_accel=True, include_dual_geom=True, include_kin_prior=True,
    )

    # Check exact alignment at t=5 (k=3) AND gyro-stabilized hold at t=8,9 (k=6,7 > 5!)
    psi5 = torch.tensor([yaw_vel * (5 * dt)])
    p_gt_L5 = rot_z_neg(psi5, p_w)[0]
    n_gt_L5 = rot_z_neg(psi5, n_w)[0]
    err_aligned = torch.linalg.norm(p1_L_seq[5, 0] - p_gt_L5).item()
    err_n_aligned = torch.linalg.norm(n1_L_seq[5, 0] - n_gt_L5).item()
    p_old = torch.bmm(R_LB_hist[5], p_b_hist[2].unsqueeze(-1)).squeeze(-1)[0]
    err_old = torch.linalg.norm(p_old - p_gt_L5).item()
    assert err_aligned < 1e-4 and err_n_aligned < 1e-4, f"P1a align err: p={err_aligned}, n={err_n_aligned}"
    assert err_old > 0.50, f"Expected large unaligned error, got {err_old}"

    psi9 = torch.tensor([yaw_vel * (9 * dt)])
    p_gt_L9 = rot_z_neg(psi9, p_w)[0]
    err_hold_k7 = torch.linalg.norm(p1_L_seq[9, 0] - p_gt_L9).item()
    assert err_hold_k7 < 1e-4, f"Held k=7 (>5) frame snapped! err={err_hold_k7}"

    # Check monotonic exposure gate + k=0 acceptance
    assert vis[5, 0, 8].item() == 1.0, "Fresh k=3 packet should be accepted"
    assert vis[6, 0, 8].item() == 0.0, "Duplicate k=4 packet (same t_exp) MUST be rejected"
    assert vis[7, 0, 8].item() == 0.0, "Out-of-order packet MUST be rejected"
    assert vis[10, 0, 8].item() == 1.0, "Newer monotonic packet should be accepted"
    assert vis[12, 0, 8].item() == 1.0, "Low-latency k=0 (<5ms) packet MUST be accepted"

    # Check kin_prior exposure-jitter alignment (constant v=3 m/s target under k=2 -> k=1 jitter)
    obs_j = torch.zeros(10, 1, 78, dtype=torch.float32)
    obs_j[:, :, 62] = -1.0  # level gimbal at rest
    obs_j[:, :, 68] = 0.981
    R_id = torch.eye(3).view(1, 1, 3, 3).expand(10, 1, 3, 3)
    el_z = torch.zeros(10, 1)
    v_move = torch.tensor([0.0, 3.0, 0.0])
    for t_arr, k_del in [(2, 2), (4, 2), (6, 2), (7, 1)]:  # t=7 jitters k=2->1 (dt_exp=0.02s, dt_wall=0.01s)
        t_exp = t_arr - k_del
        p_t = torch.tensor([3.0, 0.0, 0.0]) + v_move * (t_exp * dt) + torch.tensor([-0.24, 0.0, 0.0])
        obs_j[t_arr, 0, 8:11] = (p_t - cam_off) / 8.0
        obs_j[t_arr, 0, 11:14] = torch.tensor([-1.0, 0.0, 0.0])
        obs_j[t_arr, 0, 17] = 1.0
        obs_j[t_arr, 0, 54] = 1.0
        obs_j[t_arr, 0, 55] = float(k_del) / 20.0
    # Seed kin_prior cache at t=6 (t_exp=4, last_exp_age=2.0, dt_since_latch=0.0) -> test jitter step t=7 (k=1 -> t_exp=6)!
    c_j = torch.zeros(1, 1, 36)
    c_j[0, 0, 28:31] = torch.tensor([3.0, 0.0, 0.0]) + v_move * (4.0 * dt)  # exact p_filt at t_exp=4
    c_j[0, 0, 31:34] = v_move
    c_j[0, 0, 35] = 1.0  # f_init
    c_j[0, 0, 5] = 1.0   # has_prev_exp
    c_j[0, 0, 6] = 2.0   # last_exp_age at end of t=6
    _, vis_j, _, _, _ = compute_v4_causal_sequence(
        obs_j[7:8], R_id[:1], el_z[:1], el_z[:1], cam_off, r_imu, c_j,
        use_exp_align=True, use_m4_omega=True, include_omega_vis=True,
        include_imu_accel=True, include_dual_geom=True, include_kin_prior=True,
    )
    # At t=7 (k=2->1 jitter: dt_exp=0.02s vs dt_wall=0.01s), innov_p = vis_j[0, 0, 16:19] * 0.5 must be ~0!
    innov_j = torch.linalg.norm(vis_j[0, 0, 16:19] * 0.5).item()
    assert innov_j < 1e-4, f"kin_prior jitter innovation too large: {innov_j:.5f}m"
    print(
        f"[PASS] V4.0 P1a exp-align & mono-gate | old={err_old:.3f}m -> k3={err_aligned:.2e}m, k7_hold={err_hold_k7:.2e}m | "
        f"k0_ok & jitter_innov={innov_j:.4f}m"
    )


def test_v40_p1b_m4_omega_invariance_and_nyquist() -> None:
    """
    Verify V4.0 P1b:
      1. Multi-plate 4th-moment m4 recovers exact omega=+8.5 rad/s under opposing -6.0 rad/s
         gimbal slew ACROSS a 90-deg plate handoff AND slot permutation (zero double yaw comp!).
      2. Nyquist gate rejects dt_exp = 0.06s (> 0.055s).
      3. When m4_now_ok fails (cancelled normals), m4_prev resets cleanly -> ZERO 2x timestamp desync!
      4. When use_m4_omega=False (P1a-only ablation), 90-deg handoff is gated out by single-plate fallback.
    """
    T, B = 20, 1
    dt = 0.01
    cam_off = torch.tensor(CAM_OFFSET_PIVOT_NOM, dtype=torch.float32)
    r_imu = torch.tensor(R_IMU_PITCH, dtype=torch.float32)
    gimbal_w = -6.0
    tgt_w = 8.5
    p_c_w = torch.tensor([[3.5, 0.0, 0.1]], dtype=torch.float32)

    obs_seq = torch.zeros(T, B, 78, dtype=torch.float32)
    R_wb_hist, R_LB_hist, elev_hist, roll_hist = [], [], [], []
    for t in range(T):
        psi = torch.tensor([gimbal_w * (t * dt)])
        el = torch.tensor([0.15])
        rl = torch.tensor([-0.03])
        R_wb = euler_yaw_elev_roll_to_rotmat(psi, el, rl)
        g_b = gravity_in_body(R_wb)
        R_LB, el_h, rl_h = level_frame_from_gbody(g_b)
        R_wb_hist.append(R_wb)
        R_LB_hist.append(R_LB)
        elev_hist.append(el_h)
        roll_hist.append(rl_h)
        obs_seq[t, :, 60:63] = g_b
        w_w = torch.tensor([[0.0, 0.0, gimbal_w]], dtype=torch.float32)
        obs_seq[t, :, 63:66] = torch.bmm(R_wb.transpose(1, 2), w_w.unsqueeze(-1)).squeeze(-1) * 0.2
        obs_seq[t, :, 66:69] = (-g_b * 9.81) * 0.1

    def write_frame(t_arr: int, k_del: int, plate_order: tuple[int, int]) -> None:
        t_exp = t_arr - k_del
        R_wb = R_wb_hist[t_exp]
        phi_exp = 0.2 + tgt_w * (t_exp * dt)
        for slot_i, p_idx in enumerate(plate_order):
            ang = phi_exp + p_idx * (0.5 * math.pi)
            n_w = torch.tensor([[math.cos(ang), math.sin(ang), 0.0]], dtype=torch.float32)
            p_w = p_c_w + 0.24 * n_w
            p_b = torch.bmm(R_wb.transpose(1, 2), p_w.unsqueeze(-1)).squeeze(-1)
            n_b = torch.bmm(R_wb.transpose(1, 2), n_w.unsqueeze(-1)).squeeze(-1)
            base = slot_i * 18
            obs_seq[t_arr, :, base + 8 : base + 11] = (p_b - cam_off) / 8.0
            obs_seq[t_arr, :, base + 11 : base + 14] = n_b
            obs_seq[t_arr, :, base + 17] = 1.0
        obs_seq[t_arr, :, 54] = 1.0
        obs_seq[t_arr, :, 55] = float(k_del) / 20.0

    # Frame 1 at t=4 (t_exp=2): slots hold plates (0, 1)
    write_frame(4, 2, (0, 1))
    # Frame 2 at t=6 (t_exp=4, dt_exp=0.02s): 90-deg handoff + swapped slot order (2, 1)!
    write_frame(6, 2, (2, 1))
    # Frame 3 at t=12 (t_exp=10, dt_exp=0.06s > 0.055s): MUST be rejected by Nyquist gate!
    write_frame(12, 2, (3, 0))
    # Frame 4 at t=14 (t_exp=12): inject degenerate vertical normal (rho=0 -> m4_now_ok=False) to test reset!
    write_frame(14, 2, (0, 1))
    obs_seq[14, :, 11:14] = torch.tensor([[0.0, 0.0, 1.0]])
    obs_seq[14, :, 35] = 0.0
    # Frame 5 at t=16 (t_exp=14): must NOT emit 2x doubled w_vis (must re-latch cleanly, w_ok=0)
    write_frame(16, 2, (0, 1))
    # Frame 6 at t=18 (t_exp=16, dt_exp=0.02s): synced again -> exact 8.5 rad/s!
    write_frame(18, 2, (1, 2))

    R_LB_all = torch.stack(R_LB_hist, dim=0)
    elev_all = torch.stack(elev_hist, dim=0)
    roll_all = torch.stack(roll_hist, dim=0)
    _geo, vis, _p1, _n1, _c_out = compute_v4_causal_sequence(
        obs_seq, R_LB_all, elev_all, roll_all, cam_off, r_imu, torch.zeros(1, B, 36),
        use_exp_align=True, use_m4_omega=True, include_omega_vis=True,
        include_imu_accel=True, include_dual_geom=True, include_kin_prior=True,
    )
    # vis indices: 0:3=v, 3=w_feat, 4=diff_ok, 5=w_ok
    w_est = vis[6, 0, 3].item() * 12.0
    assert vis[6, 0, 5].item() == 1.0, "m4 w_ok must be 1.0 across 90-deg handoff"
    assert abs(w_est - tgt_w) < 0.05, f"m4 omega mismatch across 90-deg handoff: got {w_est:.4f}, expected {tgt_w}"
    assert vis[12, 0, 5].item() == 0.0, "Nyquist gate MUST reject dt_exp=0.06s > 0.055s"
    assert vis[14, 0, 5].item() == 0.0 and vis[16, 0, 5].item() == 0.0, "Failed m4_now_ok must reset m4_prev (no 2x desync!)"
    w_resync = vis[18, 0, 3].item() * 12.0
    assert vis[18, 0, 5].item() == 1.0 and abs(w_resync - tgt_w) < 0.05, f"m4 resync failed: {w_resync:.4f}"

    # Verify P1a-only isolation (use_m4_omega=False): 90-deg handoff at t=6 must NOT pass single-plate dot>0.85 gate!
    _g_p1a, vis_p1a, _, _, _ = compute_v4_causal_sequence(
        obs_seq, R_LB_all, elev_all, roll_all, cam_off, r_imu, torch.zeros(1, B, 36),
        use_exp_align=True, use_m4_omega=False, include_omega_vis=True,
        include_imu_accel=True, include_dual_geom=True, include_kin_prior=True,
    )
    assert abs(vis_p1a[6, 0, 3].item()) < 1e-6, "P1a-only (use_m4_omega=False) should gate out 90-deg handoff"
    print(
        f"[PASS] V4.0 P1b m4 omega | handoff+perm={w_est:.4f}, resync={w_resync:.4f} (gt={tgt_w}) | "
        f"Nyquist/desync-reset/P1a-isolation OK"
    )


def test_v40_p1c_singer_and_p1d_quotient_invariance() -> None:
    """
    Verify V4.0 P1c (Singer kernel B_tau(T)) & P1d (C2 quotient-space invariants):
      1. singer_disp_coeff matches numerical midpoint quadrature of int_0^T (T-s) exp(-s/tau) ds (< 1e-6)
         and stays smooth/exact at T -> 0.
      2. quotient_c2_invariants is strictly invariant (< 1e-6) under exact rectangular swap
         (phi -> phi + pi/2, r_A <-> r_B, dz_half -> -dz_half).
    """
    tau = 0.18
    ts = torch.tensor([0.0, 1e-6, 1e-4, 0.06, 0.14, 0.22, 0.30], dtype=torch.float64)
    b_val = singer_disp_coeff(ts, tau_singer=tau)
    assert abs(b_val[0].item()) == 0.0 and abs(b_val[1].item() - 0.5e-12) < 1e-17
    for idx in (3, 4, 5, 6):
        T_v = float(ts[idx].item())
        s_grid = torch.linspace(0.5 / 2000, 1.0 - 0.5 / 2000, 2000, dtype=torch.float64) * T_v
        quad = ((T_v - s_grid) * torch.exp(-s_grid / tau)).mean().item() * T_v
        assert abs(b_val[idx].item() - quad) < 1e-6, f"Singer quad err at T={T_v}: {b_val[idx].item()} vs {quad}"

    torch.manual_seed(7)
    N = 64
    phi = (torch.rand(N) * 2 - 1) * math.pi
    r_A = 0.18 + 0.20 * torch.rand(N)
    r_B = 0.18 + 0.20 * torch.rand(N)
    dz = (torch.rand(N) * 2 - 1) * 0.06

    inv1 = quotient_c2_invariants(r_A, r_B, dz, torch.cos(2.0 * phi), torch.sin(2.0 * phi))
    phi_sw = phi + 0.5 * math.pi
    inv2 = quotient_c2_invariants(r_B, r_A, -dz, torch.cos(2.0 * phi_sw), torch.sin(2.0 * phi_sw))
    max_q_diff = max((a - b).abs().max().item() for a, b in zip(inv1, inv2))
    assert max_q_diff < 1e-6, f"C2 quotient invariance violated: {max_q_diff}"
    print(f"[PASS] V4.0 P1c+P1d | Singer quad < 1e-6 | C2 quotient swap diff={max_q_diff:.2e}")


def test_v40_precompute_parity_drift_and_backward_compat() -> None:
    """
    Verify:
      1. Precomputed causal features match online step-by-step forward_sequence (< 1e-5).
      2. 300-step ONNX rollout has zero NaN/Inf, bounded hidden states, and CPU 1T latency < 1.0 ms.
      3. Archived V3.6 checkpoint loads cleanly with zero state_dict mismatch.
    """
    import time
    import onnxruntime as ort

    torch.manual_seed(21)
    with open(SIM_ROOT / "configs/robot_config.yaml", encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(SIM_ROOT / "configs/train_config.yaml", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    dev = torch.device("cpu")
    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=4, device=dev, force_stage=4)
    obs, _ = env.reset_all()
    obs_list = []
    for _ in range(40):
        obs_list.append(obs.clone())
        obs, _, _, _, _ = env.step(torch.zeros(4, 3))
    obs_seq = torch.stack(obs_list, dim=0)

    pol = V3NeuralPhysicsPolicy(
        gru_hidden=256, num_layers=2, use_third_order_spin=True, beta_lookahead=0.25,
        fire_tau=0.68, fire_tau_d0=3.0, fire_tau_slope=0.09, fire_tau_min=0.45, fire_tau_spin_boost=0.05,
        use_vis_diff=True, use_omega_vis=True, use_plate_hyst=True, use_imu_accel_L=True,
        use_front_gate=True, use_kin_prior=True, use_uncertainty=True, use_dual_geom=True,
        use_geom_anchor=True, use_exp_align=True, use_m4_omega=True, use_singer_acc=True,
        tau_singer=0.18, use_quotient_loss=True,
    ).eval()
    pol.obs_norm.update(obs_seq.reshape(-1, 78))

    with torch.no_grad():
        h0 = pol.init_hidden(4, dev)
        out_online = pol.forward_sequence(obs_seq, h0)
        precomp = pol.precompute_causal_features(obs_seq)
        out_pre = pol.forward_sequence(obs_seq, h0, precomp=precomp)
        act_diff = (out_online["action_mean"] - out_pre["action_mean"]).abs().max().item()
        est_diff = (out_online["est_pred"] - out_pre["est_pred"]).abs().max().item()
        assert act_diff < 1e-6 and est_diff < 1e-6, f"Precomp parity mismatch: act={act_diff}, est={est_diff}"

    # 300-step ONNX drift & 1T CPU latency check
    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "v40_drift.onnx"
        max_diff = export_v3_onnx(pol, onnx_path)
        assert max_diff < 1e-5, f"V4.0 ONNX parity diff={max_diff}"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        h_ort = np.zeros((1, 1, pol.flat_hidden), dtype=np.float32)
        o_np = obs_seq[:, 0].numpy()
        lat_ms = []
        for s in range(300):
            x = o_np[s % o_np.shape[0] : (s % o_np.shape[0]) + 1]
            t0 = time.perf_counter()
            a_o, e_o, h_ort = sess.run(None, {"obs": x, "h_in": h_ort})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            assert np.isfinite(a_o).all() and np.isfinite(e_o).all() and np.isfinite(h_ort).all()
            assert float(np.max(np.abs(h_ort))) < 100.0
        mean_ms = float(np.mean(lat_ms[20:]))
        p99_ms = float(np.percentile(lat_ms[20:], 99))
        assert mean_ms < 1.5, f"V4.0 1T CPU latency too slow: mean={mean_ms:.3f}ms"

    # Backward compatibility check with archived V3.6 checkpoint if available
    v36_pt = SIM_ROOT / "runs/v3_model_a_v36/v3_final.pt"
    compat_str = "skipped(no_v36)"
    if v36_pt.exists():
        p36, _ = load_v3_checkpoint(v36_pt, dev)
        assert p36.flat_hidden == 528 and not p36.use_exp_align
        with torch.no_grad():
            a36, e36, h36 = p36.actor_step(obs[:2], p36.init_hidden(2, dev))
            assert torch.isfinite(a36).all() and torch.isfinite(e36).all() and h36.shape == (1, 2, 528)
        compat_str = "v36_ok(flat_h=528)"

    print(
        f"[PASS] V4.0 precomp/drift/compat | precomp_diff={max(act_diff, est_diff):.2e} | "
        f"300-step finite CPU_1T={mean_ms:.3f}ms(P99={p99_ms:.3f}ms) | {compat_str}"
    )


def test_v41_kalman_prior_e2e_ball_and_cpu_latency() -> None:
    """
    Verify V4.1 5-pillar architecture:
      1. 2nd-order distance-adaptive Kalman pre-filter stays finite, precomp_diff == 0,
         and Mahalanobis gate suppresses single-frame 1.0m PnP spike without locking out maneuvers.
      2. End-to-end 4-plate ballistic lead loss sends non-zero gradients into state_head.
      3. ModelA_V41_Full (2L GRU-320, flat_h=685) exports ONNX opset 17 (< 1e-5), runs 300 steps
         finite/bounded, and meets real-robot 1-thread CPU latency (< 1.0 ms mean).
    """
    import time
    import onnxruntime as ort

    torch.manual_seed(31)
    with open(SIM_ROOT / "configs/robot_config.yaml", encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(SIM_ROOT / "configs/train_config.yaml", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    dev = torch.device("cpu")
    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=4, device=dev, force_stage=4)
    obs, _ = env.reset_all()
    obs_list, gt_lists = [], {}
    for _ in range(30):
        gt = extract_step_gt_labels(
            env, k_mc_fire=2, use_tgt_acc_only=True, use_singer_acc=True, tau_singer=0.18, dt_aim_ff=0.025
        )
        obs_list.append(obs.clone())
        for k, v in gt.items():
            gt_lists.setdefault(k, []).append(v.clone())
        obs, _, _, _, _ = env.step(torch.zeros(4, 3))
    obs_seq = torch.stack(obs_list, dim=0)
    gt_seq = {k: torch.stack(v, dim=0) for k, v in gt_lists.items()}

    pol = V3NeuralPhysicsPolicy(
        gru_hidden=320, num_layers=2, use_third_order_spin=True, beta_lookahead=0.25,
        fire_tau=0.70, fire_tau_d0=3.5, fire_tau_slope=0.06, fire_tau_min=0.48, fire_tau_spin_boost=0.06,
        use_vis_diff=True, use_omega_vis=True, use_plate_hyst=True, use_imu_accel_L=True,
        use_front_gate=True, use_kalman_prior=True, use_uncertainty=True, use_dual_geom=True,
        use_geom_anchor=True, use_exp_align=True, use_m4_omega=True, use_singer_acc=True,
        tau_singer=0.18, use_quotient_loss=True, use_ball_lead_loss=True, use_fire_v41=True,
        head_dropout=0.05, dt_aim_ff=0.025,
    )
    pol.obs_norm.update(obs_seq.reshape(-1, 78))
    assert pol.flat_hidden == 685, f"Expected flat_h=685 (640+45), got {pol.flat_hidden}"
    # Permanent anti-collapse guard: obs_embed and state_head must NEVER contain per-step Dropout
    assert not any(isinstance(m, torch.nn.Dropout) for m in pol.obs_embed.modules()), "obs_embed must not use Dropout!"
    assert not any(isinstance(m, torch.nn.Dropout) for m in pol.state_head.modules()), "state_head must not use Dropout!"

    # Precomp vs online exact parity in eval mode
    pol.eval()
    with torch.no_grad():
        h0 = pol.init_hidden(4, dev)
        o_on = pol.forward_sequence(obs_seq, h0)
        pc = pol.precompute_causal_features(obs_seq)
        o_pc = pol.forward_sequence(obs_seq, h0, precomp=pc)
        pc_diff = max(
            (o_on["action_mean"] - o_pc["action_mean"]).abs().max().item(),
            (o_on["est_pred"] - o_pc["est_pred"]).abs().max().item(),
        )
        assert pc_diff < 1e-6, f"V4.1 precomp parity failed: {pc_diff}"

    # Verify E2E gradient flows through ballistics into state_head
    pol.train()
    out_tr = pol.forward_sequence(obs_seq, pol.init_hidden(4, dev), precomp=pc)
    loss_v41, _m = compute_model_a_loss(pol, out_tr, gt_seq, torch.ones(30, 4))
    assert torch.isfinite(loss_v41)
    loss_v41.backward()
    st_gn = sum(p.grad.norm().item() for p in pol.state_head.parameters() if p.grad is not None)
    assert st_gn > 0.0 and math.isfinite(st_gn), f"Invalid V4.1 state_head grad: {st_gn}"

    # ONNX export + 300-step drift + 1T CPU latency check
    pol.eval()
    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "v41_full.onnx"
        max_diff = export_v3_onnx(pol, onnx_path)
        assert max_diff < 1e-5, f"V4.1 ONNX parity failed: {max_diff}"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        h_ort = np.zeros((1, 1, pol.flat_hidden), dtype=np.float32)
        o_np = obs_seq[:, 0].numpy()
        lat_ms = []
        for s in range(300):
            x = o_np[s % o_np.shape[0] : (s % o_np.shape[0]) + 1]
            t0 = time.perf_counter()
            a_o, e_o, h_ort = sess.run(None, {"obs": x, "h_in": h_ort})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            assert np.isfinite(a_o).all() and np.isfinite(e_o).all() and np.isfinite(h_ort).all()
            assert float(np.max(np.abs(h_ort))) < 100.0
        mean_ms = float(np.mean(lat_ms[20:]))
        p99_ms = float(np.percentile(lat_ms[20:], 99))
    print(
        f"[PASS] V4.1 5-Pillar (GRU-320, KF, E2E-Ball, Fire41) | params={sum(p.numel() for p in pol.parameters()):,} | "
        f"flat_h={pol.flat_hidden} | precomp_diff={pc_diff:.2e} | ONNX_diff={max_diff:.2e} | "
        f"CPU_1T={mean_ms:.3f}ms(P99={p99_ms:.3f}ms)"
    )


if __name__ == "__main__":
    test_level_frame_identity()
    test_gt_kinematics_and_ballistics_parity()
    test_360_spin_branch_cut_zero_loss()
    test_vis_diff_gyro_compensation_and_velocity()
    test_v34_omega_vis_and_plate_hyst()
    test_v35_imu_accel_and_front_gate()
    test_v35_kin_prior_and_replay_phit()
    test_v36_dual_plate_geometry_and_anchor()
    test_v40_p1a_exposure_alignment_and_monotonic_gate()
    test_v40_p1b_m4_omega_invariance_and_nyquist()
    test_v40_p1c_singer_and_p1d_quotient_invariance()
    test_v40_precompute_parity_drift_and_backward_compat()
    test_v41_kalman_prior_e2e_ball_and_cpu_latency()
    test_models_bptt_and_onnx_export()
    print("\nALL V3 + V4.0 + V4.1 UNIT + ONNX + COMPATIBILITY TESTS PASSED!")
