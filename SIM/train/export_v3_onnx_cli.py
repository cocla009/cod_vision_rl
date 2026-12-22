#!/usr/bin/env python3
"""
Reproducible, zero-retrain V3 ONNX re-export CLI.

Loads a V3 ``.pt`` checkpoint (e.g. REAL/model/v4_model_a_v41_fix/v3_final.pt),
applies graph-baked scalar overrides (per-axis feed-forward, plate selection,
ballistics, fire-tau head), exports an opset-17 ONNX model, optionally emits the
``aux_ff`` diagnostic/feed-forward output tensor, and verifies multi-step
recurrent parity against PyTorch with onnxruntime.

Usage example:
  python SIM/train/export_v3_onnx_cli.py \
    --ckpt REAL/model/v4_model_a_v41_fix/v3_final.pt \
    --out /tmp/test_v3_std.onnx \
    --ff-yaw-ms 60.0 --ff-pitch-ms 30.0 --slow-w-max 0.8 \
    --dt-slew-ms 80.0 --beta-lookahead 0.45 --parity-steps 10
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# Allow running as `python SIM/train/export_v3_onnx_cli.py` from the repo root.
_SIM_ROOT = Path(__file__).resolve().parent.parent
if str(_SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SIM_ROOT))

from train.v3_ballistics_cfg import DEFAULT_BALLISTICS_CFG as _BALLISTICS_CFG, DT_AIM_FF_MAX_S
from train.v3_networks import (
    ONNXDeployV3Actor,
    V3NeuralPhysicsPolicy,
    V3PureNeural4PlatePolicy,
)


_ALLOWED_MISSING_KEYS = {
    "fire_tau_d0",
    "fire_tau_slope",
    "fire_tau_min",
    "fire_tau_spin_boost",
    "r_imu",
}


def _clamp_ff(value: float) -> float:
    return float(max(0.0, min(float(value), DT_AIM_FF_MAX_S)))


def load_v3_policy(ckpt_path: str | Path) -> V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(ckpt["v3_cfg"])
    mtype = cfg.pop("model_type")
    if mtype == "model_a_neural_physics":
        policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy = V3NeuralPhysicsPolicy(**cfg)
    elif mtype == "model_b_pure_neural_4plate":
        policy = V3PureNeural4PlatePolicy(**cfg)
    else:
        raise ValueError(f"Unknown v3 model_type: {mtype}")

    incompatible = policy.load_state_dict(ckpt["state_dict"], strict=False)
    bad_missing = set(incompatible.missing_keys) - _ALLOWED_MISSING_KEYS
    if bad_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint state_dict mismatch: "
            f"missing={sorted(bad_missing)}, unexpected={sorted(incompatible.unexpected_keys)}"
        )
    policy.eval()
    return policy


def apply_overrides(policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy, args: argparse.Namespace) -> None:
    """Apply CLI overrides AFTER load_state_dict so buffers cannot silently revert them."""
    # --- Fire head buffers (shared by Model A / B) ---
    for attr, val in (
        ("fire_tau", args.fire_tau),
        ("fire_tau_d0", args.fire_tau_d0),
        ("fire_tau_slope", args.fire_tau_slope),
        ("fire_tau_min", args.fire_tau_min),
        ("fire_tau_spin_boost", args.fire_tau_spin_boost),
    ):
        if val is not None and hasattr(policy, attr):
            getattr(policy, attr).fill_(float(val))

    if not isinstance(policy, V3NeuralPhysicsPolicy):
        if args.export_aux:
            raise ValueError("--export-aux requires Model A (neural-physics ballistics)")
        unsupported = [
            name
            for name, val in (
                ("--dt-aim-ff-ms", args.dt_aim_ff_ms),
                ("--ff-yaw-ms", args.ff_yaw_ms),
                ("--ff-pitch-ms", args.ff_pitch_ms),
                ("--dt-slew-ms", args.dt_slew_ms),
                ("--beta-lookahead", args.beta_lookahead),
                ("--slow-w-max", args.slow_w_max),
                ("--hyst-gain", args.hyst_gain),
                ("--v-bullet-nom", args.v_bullet_nom),
                ("--pitch-min-deg", args.pitch_min_deg),
                ("--pitch-max-deg", args.pitch_max_deg),
                ("--center-lock-lo", args.center_lock_lo),
                ("--center-lock-hi", args.center_lock_hi),
            )
            if val is not None
        ]
        if unsupported:
            raise ValueError(f"Overrides not supported for Model B: {', '.join(unsupported)}")
        return

    # --- Composite split-axis feed-forward (constructor bound: 0.15 s) ---
    if args.dt_aim_ff_ms is not None:
        base_ff = float(args.dt_aim_ff_ms) / 1000.0
        policy.dt_aim_ff = _clamp_ff(base_ff)
        yaw_s = base_ff
        pitch_s = base_ff
    else:
        yaw_s = float(policy.dt_aim_ff_yaw)
        pitch_s = float(policy.dt_aim_ff_pitch)
    if args.ff_yaw_ms is not None:
        yaw_s = float(args.ff_yaw_ms) / 1000.0
    if args.ff_pitch_ms is not None:
        pitch_s = float(args.ff_pitch_ms) / 1000.0
    policy.dt_aim_ff_yaw = _clamp_ff(yaw_s)
    policy.dt_aim_ff_pitch = _clamp_ff(pitch_s)
    if abs(policy.dt_aim_ff_yaw - policy.dt_aim_ff_pitch) <= 1e-12:
        # Keep the legacy scalar attribute consistent with an equal-axis export.
        policy.dt_aim_ff = policy.dt_aim_ff_yaw

    # --- Selection / ballistics scalars ---
    if args.dt_slew_ms is not None:
        policy.dt_slew = float(args.dt_slew_ms) / 1000.0
    if args.beta_lookahead is not None:
        policy.beta_lookahead = float(args.beta_lookahead)
    if args.slow_w_max is not None:
        policy.slow_w_max = float(args.slow_w_max)
    if args.hyst_gain is not None:
        policy.hyst_gain = float(args.hyst_gain)
    if args.v_bullet_nom is not None:
        policy.v_bullet_nom = float(args.v_bullet_nom)
    if args.pitch_min_deg is not None:
        policy.pitch_min_rad = math.radians(float(args.pitch_min_deg))
    if args.pitch_max_deg is not None:
        policy.pitch_max_rad = math.radians(float(args.pitch_max_deg))
    if args.center_lock_lo is not None:
        policy.center_lock_lo_rads = float(max(0.0, args.center_lock_lo))
    if args.center_lock_hi is not None:
        policy.center_lock_hi_rads = float(max(0.0, args.center_lock_hi))
    if args.center_lock_v_deadband is not None:
        policy.center_lock_v_deadband_ms = float(max(0.0, args.center_lock_v_deadband))
    if args.center_lock_no_acc:
        policy.center_lock_no_acc = True
    if args.leaving_angle_deg is not None:
        policy.leaving_angle_deg = float(max(0.0, args.leaving_angle_deg))
    if args.use_kf_jump_unlock:
        policy.use_kf_jump_unlock = True
    if args.dt_fire_warm_ms is not None:
        policy.dt_fire_warm_s = float(max(0.005, args.dt_fire_warm_ms / 1000.0))
    if args.dt_fire_cold_ms is not None:
        policy.dt_fire_cold_s = float(max(0.005, args.dt_fire_cold_ms / 1000.0))
    if args.fire_warm_window_ms is not None:
        policy.fire_warm_window_s = float(max(0.01, args.fire_warm_window_ms / 1000.0))
    if not policy.pitch_min_rad < policy.pitch_max_rad:
        raise ValueError(
            f"pitch limits invalid: min={policy.pitch_min_rad:.6f} rad >= max={policy.pitch_max_rad:.6f} rad"
        )


class ONNXDeployV3ActorAux(torch.nn.Module):
    """
    ONNX-exportable single-step wrapper with auxiliary velocity-FF outputs:
      Inputs:  obs [1, 78], h_in [1, 1, flat_hidden]
      Outputs: action_mean [1, 3], est_pred [1, 15], h_out [1, 1, flat_hidden],
               aux_ff [1, 4] = [yaw_rate_ff, pitch_rate_ff, best_idx, has_valid_face]
    """

    def __init__(self, policy: V3NeuralPhysicsPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self, obs: torch.Tensor, h_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.policy.forward_sequence(obs.unsqueeze(0), h_in)
        ball = out["ball"]
        rate_dtype = ball["yaw_rate_ff"].dtype
        aux_ff = torch.stack(
            [
                ball["yaw_rate_ff"],
                ball["pitch_rate_ff"],
                ball["best_idx"].to(rate_dtype),
                ball["has_valid_face"].to(rate_dtype),
            ],
            dim=-1,
        ).squeeze(0)  # [1, 4]
        return (
            out["action_mean"].squeeze(0),
            out["est_pred"].squeeze(0),
            out["h_out"],
            aux_ff,
        )


def build_parity_obs(step: int) -> torch.Tensor:
    """
    Deterministic stress frame generator for recurrent ONNX parity:
      mode 0: empty frame (all plate slots invalid)
      mode 1: random valid frame (1-3 visible plates, rotating spin phase)
      mode 2: cross +/-pi branch-cut frame (target behind + yaw encoder at +/-pi)
      mode 3: mixed valid/empty frame with held (is_new=0) and fresh frames
    Returns [1, 78] float32.
    """
    gen = torch.Generator().manual_seed(20261218 + step * 97)
    rnd = lambda *shape: torch.randn(*shape, generator=gen)

    obs = torch.zeros(1, 78, dtype=torch.float32)
    obs[0] = torch.clamp(rnd(78) * 0.05, min=-0.25, max=0.25)

    def clear_plates() -> None:
        obs[0, 0:54] = 0.0

    def set_plate(slot: int, p_m: list[float], n_xy: list[float], valid: bool) -> None:
        base = slot * 18
        if not valid:
            obs[0, base : base + 18] = 0.0
            return
        obs[0, base : base + 8] = torch.clamp(rnd(8) * 0.04, min=-0.3, max=0.3)
        obs[0, base + 8 : base + 11] = torch.tensor(p_m, dtype=torch.float32) / 8.0
        n = torch.tensor([n_xy[0], n_xy[1], 0.0], dtype=torch.float32)
        n = n / torch.clamp(torch.linalg.norm(n), min=1e-6)
        obs[0, base + 11 : base + 14] = n
        obs[0, base + 14 : base + 17] = torch.clamp(rnd(3) * 0.1, min=-0.5, max=0.5)
        obs[0, base + 17] = 1.0

    mode = step % 4
    clear_plates()

    if mode == 0:
        # Empty frame: all three plate slots invalid
        pass
    elif mode == 1:
        ang = 0.35 * step + float(rnd(()).item()) * 0.2
        set_plate(0, [float(1.5 + 2.0 * torch.rand((), generator=gen)), -0.45, 0.12], [-math.cos(ang), -math.sin(ang)], True)
        if step % 3 != 2:
            set_plate(1, [1.8, -0.30, 0.05], [math.sin(ang), -math.cos(ang)], True)
        if step % 5 == 0:
            set_plate(2, [2.2, -0.10, -0.04], [math.cos(ang), math.sin(ang)], True)
    elif mode == 2:
        # Cross +/-pi: x negative, y sign flips between consecutive branch-cut frames;
        # yaw encoder angle also sits on opposite sides of the +/-pi cut.
        y_sign = 0.03 if (step // 4) % 2 == 0 else -0.03
        set_plate(0, [-3.0, y_sign, 0.15], [0.02, -1.0], True)
        set_plate(1, [-2.8, -y_sign, 0.02], [1.0, 0.02], True)
        yaw_enc = (math.pi - 0.015) if (step // 4) % 2 == 0 else (-math.pi + 0.015)
        obs[0, 70] = math.sin(yaw_enc)
        obs[0, 71] = math.cos(yaw_enc)
    else:
        ang = 0.55 * step
        valid_plates = [True, (step % 2 == 0), (step % 3 == 0)]
        pos = [[2.0 + float(rnd(()).abs()), -0.25, 0.08], [2.3, -0.38, 0.02], [2.6, -0.05, -0.05]]
        nrm = [[-math.cos(ang), -math.sin(ang)], [math.sin(ang), -math.cos(ang)], [math.cos(ang), math.sin(ang)]]
        for slot in range(3):
            set_plate(slot, pos[slot], nrm[slot], valid_plates[slot])

    obs[0, 54] = 0.0 if (step % 5 == 4) else 1.0  # is_new_frame (also exercises held-frame path)
    if step % 5 == 4:
        obs[0, 55] = 6.0 / 20.0  # held frame k_f=6 (>5 -> hold_latched branch)
    else:
        k_f = float((step % 4))  # 0..3 -> within 5-slot exposure alignment buffer
        obs[0, 55] = k_f / 20.0
    obs[0, 56] = 1.0 if (step % 2 == 0) else 0.0
    cls_idx = step % 3
    obs[0, 57:60] = 0.0
    obs[0, 57 + cls_idx] = 1.0

    # Realistic unit gravity vector in body frame (elevation [-10, +45] deg, roll +/-15 deg)
    elev = float(-0.17 + 0.95 * torch.rand((), generator=gen).item())
    roll = float(-0.25 + 0.50 * torch.rand((), generator=gen).item())
    g_body = torch.tensor(
        [-math.sin(elev), -math.cos(elev) * math.sin(roll), -math.cos(elev) * math.cos(roll)],
        dtype=torch.float32,
    )
    obs[0, 60:63] = g_body

    # Gyro rad/s * 0.2; branch-cut mode adds strong yaw slew
    gyro = torch.tensor(
        [
            float(rnd(()).item()) * 0.6,
            float(rnd(()).item()) * 0.6,
            float(rnd(()).item()) * 4.5 + (4.0 if mode == 2 else 0.0),
        ],
        dtype=torch.float32,
    )
    obs[0, 63:66] = gyro * 0.2
    # Specific force m/s^2 * 0.1 (gravity reaction + small ego accel)
    accel_sf = -g_body * 9.81 + torch.tensor(
        [float(rnd(()).item()) * 0.8, float(rnd(()).item()) * 0.8, float(rnd(()).item()) * 0.5],
        dtype=torch.float32,
    )
    obs[0, 66:69] = accel_sf * 0.1

    obs[0, 69] = float(rnd(()).item()) * 0.4  # pitch encoder
    if mode != 2:
        yaw_enc = float(-math.pi + 2.0 * math.pi * torch.rand((), generator=gen).item())
        obs[0, 70] = math.sin(yaw_enc)
        obs[0, 71] = math.cos(yaw_enc)
    obs[0, 72] = float(rnd(()).item()) * 0.2
    obs[0, 73] = 1.0 if (step % 3 != 0) else 0.0
    obs[0, 74] = float(0.2 * torch.rand((), generator=gen).item())
    obs[0, 75:78] = torch.clamp(rnd(3) * 0.6, min=-1.0, max=1.0)
    assert torch.isfinite(obs).all(), f"non-finite parity obs at step {step}"
    return obs


def run_parity_check(
    wrapper: torch.nn.Module,
    onnx_path: Path,
    flat_hidden: int,
    output_names: list[str],
    steps: int,
) -> float:
    import onnxruntime as ort

    if steps <= 0:
        return 0.0
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    h_pt = torch.zeros(1, 1, flat_hidden, dtype=torch.float32)
    h_ort = np.zeros((1, 1, flat_hidden), dtype=np.float32)
    max_diff = 0.0
    per_output_max = {name: 0.0 for name in output_names}

    for step in range(steps):
        obs_t = build_parity_obs(step)  # [1, 78]
        with torch.no_grad():
            pt_outs = wrapper(obs_t, h_pt)
        pt_list = list(pt_outs) if isinstance(pt_outs, (tuple, list)) else [pt_outs]
        ort_list = sess.run(output_names, {"obs": obs_t.numpy(), "h_in": h_ort})

        h_pt = pt_list[2]
        h_ort = ort_list[2]
        for name, pt_out, ort_out in zip(output_names, pt_list, ort_list):
            pt_np = pt_out.detach().cpu().numpy()
            diff = float(np.max(np.abs(pt_np - np.asarray(ort_out))))
            per_output_max[name] = max(per_output_max[name], diff)
            max_diff = max(max_diff, diff)
            if not np.isfinite(pt_np).all() or not np.isfinite(np.asarray(ort_out)).all():
                raise AssertionError(f"non-finite output {name} at parity step {step}")

    detail = ", ".join(f"{k}={v:.2e}" for k, v in per_output_max.items())
    print(f"[PARITY] steps={steps} max_abs_diff={max_diff:.2e} ({detail})")
    if not max_diff < 1e-4:
        raise AssertionError(f"ONNX/PyTorch recurrent parity failed: max_abs_diff={max_diff:.3e} >= 1e-4")
    return max_diff


def dump_baked_yaml(path: str | Path, policy: V3NeuralPhysicsPolicy) -> dict:
    """Emit baked_scalars YAML matching the final exported graph (post-load buffers)."""
    cam_off = [round(float(x), 7) for x in policy.cam_off.detach().cpu().reshape(-1).tolist()]
    r_imu = [round(float(x), 7) for x in policy.r_imu.detach().cpu().reshape(-1).tolist()]
    yaw_ms = round(float(policy.dt_aim_ff_yaw) * 1000.0, 6)
    pitch_ms = round(float(policy.dt_aim_ff_pitch) * 1000.0, 6)
    split = abs(yaw_ms - pitch_ms) > 1e-6

    baked: dict = {
        "cam_off_pivot_m": cam_off,
        "r_imu_pitch_m": r_imu,
        "dt_aim_ff_ms": yaw_ms,
        "fire_tau": {
            "tau_near": round(float(policy.fire_tau.item()), 6),
            "d0_m": round(float(policy.fire_tau_d0.item()), 6),
            "slope": round(float(policy.fire_tau_slope.item()), 6),
            "tau_min": round(float(policy.fire_tau_min.item()), 6),
            "spin_boost": round(float(policy.fire_tau_spin_boost.item()), 6),
        },
        "ballistics": {
            "muzzle_fwd_m": float(_BALLISTICS_CFG.muzzle_fwd_m),
            "v_nom_ms": round(float(policy.v_bullet_nom), 6),
            "air_drag_k": float(_BALLISTICS_CFG.air_drag_k_nom),
            "g_ms2": float(_BALLISTICS_CFG.gravity_ms2),
            "pitch_hard_deg": [
                round(math.degrees(float(policy.pitch_min_rad)), 6),
                round(math.degrees(float(policy.pitch_max_rad)), 6),
            ],
        },
        "residual_limits_rad": {
            "yaw": round(float(policy.res_max_yaw_rad), 6),
            "pitch": round(float(policy.res_max_pitch_rad), 6),
        },
    }
    if split:
        # Split-axis graph: expose both per-axis scalars alongside the legacy field.
        baked["dt_aim_ff_yaw_ms"] = yaw_ms
        baked["dt_aim_ff_pitch_ms"] = pitch_ms
    cl_lo = float(getattr(policy, "center_lock_lo_rads", 0.0))
    cl_hi = float(getattr(policy, "center_lock_hi_rads", 0.0))
    if cl_hi > cl_lo and cl_hi > 0.0:
        baked["center_lock_rads"] = [round(cl_lo, 4), round(cl_hi, 4)]
        cl_db = float(getattr(policy, "center_lock_v_deadband_ms", 0.0))
        if cl_db > 0.0 or bool(getattr(policy, "center_lock_no_acc", False)):
            baked["center_lock_damping"] = {
                "v_deadband_ms": round(cl_db, 4),
                "no_acc": bool(getattr(policy, "center_lock_no_acc", False)),
            }
    if bool(getattr(policy, "use_fire_delay_track", False)):
        baked["fire_delay_track_ms"] = {
            "warm": round(float(getattr(policy, "dt_fire_warm_s", 0.032)) * 1000.0, 3),
            "cold": round(float(getattr(policy, "dt_fire_cold_s", 0.070)) * 1000.0, 3),
            "warm_window": round(float(getattr(policy, "fire_warm_window_s", 0.120)) * 1000.0, 3),
        }

    out_path = Path(path)
    if out_path.parent and str(out_path.parent) != "":
        out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump({"baked_scalars": baked}, f, sort_keys=False, default_flow_style=False)
    return {"baked_scalars": baked}


def compute_final_effective_scalars(policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy) -> dict:
    out = {
        "fire_tau": float(policy.fire_tau.item()),
        "fire_tau_d0": float(getattr(policy, "fire_tau_d0", torch.tensor(0.0)).item()),
        "fire_tau_slope": float(getattr(policy, "fire_tau_slope", torch.tensor(0.0)).item()),
        "fire_tau_min": float(getattr(policy, "fire_tau_min", torch.tensor(0.0)).item()),
        "fire_tau_spin_boost": float(getattr(policy, "fire_tau_spin_boost", torch.tensor(0.0)).item()),
    }
    if isinstance(policy, V3NeuralPhysicsPolicy):
        out.update(
            {
                "dt_aim_ff_ms": float(policy.dt_aim_ff) * 1000.0,
                "dt_aim_ff_yaw_ms": float(policy.dt_aim_ff_yaw) * 1000.0,
                "dt_aim_ff_pitch_ms": float(policy.dt_aim_ff_pitch) * 1000.0,
                "dt_slew_ms": float(policy.dt_slew) * 1000.0,
                "beta_lookahead": float(policy.beta_lookahead),
                "slow_w_max": float(policy.slow_w_max),
                "hyst_gain": float(policy.hyst_gain),
                "v_bullet_nom": float(policy.v_bullet_nom),
                "pitch_min_deg": math.degrees(float(policy.pitch_min_rad)),
                "pitch_max_deg": math.degrees(float(policy.pitch_max_rad)),
                "center_lock_lo_rads": float(getattr(policy, "center_lock_lo_rads", 0.0)),
                "center_lock_hi_rads": float(getattr(policy, "center_lock_hi_rads", 0.0)),
                "use_fire_delay_track": float(int(bool(getattr(policy, "use_fire_delay_track", False)))),
                "dt_fire_warm_ms": float(getattr(policy, "dt_fire_warm_s", 0.032)) * 1000.0,
                "dt_fire_cold_ms": float(getattr(policy, "dt_fire_cold_s", 0.070)) * 1000.0,
            }
        )
    return out


def export_onnx_cli(policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy, args: argparse.Namespace) -> tuple[Path, float]:
    import onnx

    out_path = Path(args.out)
    if out_path.parent and str(out_path.parent) != "":
        out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.export_aux:
        if not isinstance(policy, V3NeuralPhysicsPolicy):
            raise ValueError("--export-aux requires Model A (neural-physics ballistics)")
        wrapper: torch.nn.Module = ONNXDeployV3ActorAux(policy).eval()
        output_names = ["action_mean", "est_pred", "h_out", "aux_ff"]
    else:
        wrapper = ONNXDeployV3Actor(policy).eval()
        output_names = ["action_mean", "est_pred", "h_out"]

    dummy_obs = build_parity_obs(1)
    dummy_h = torch.zeros(1, 1, policy.flat_hidden, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_h),
        str(out_path),
        input_names=["obs", "h_in"],
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    model = onnx.load(str(out_path))
    onnx.checker.check_model(model)

    max_diff = run_parity_check(
        wrapper, out_path, policy.flat_hidden, output_names, int(args.parity_steps)
    )
    return out_path, max_diff


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Zero-retrain reproducible V3 ONNX re-export CLI")
    p.add_argument("--ckpt", required=True, help="Input V3 .pt checkpoint")
    p.add_argument("--out", required=True, help="Output .onnx path")
    p.add_argument("--dt-aim-ff-ms", type=float, default=None, help="Legacy single-axis dt_aim_ff (ms)")
    p.add_argument("--ff-yaw-ms", type=float, default=None, help="Yaw-axis feed-forward (ms)")
    p.add_argument("--ff-pitch-ms", type=float, default=None, help="Pitch-axis feed-forward (ms)")
    p.add_argument("--dt-slew-ms", type=float, default=None, help="Lookahead slew time dt_slew (ms)")
    p.add_argument("--beta-lookahead", type=float, default=None, help="Lookahead blending weight beta")
    p.add_argument("--slow-w-max", type=float, default=None, help="Low-speed hysteresis omega cutoff (rad/s)")
    p.add_argument("--hyst-gain", type=float, default=None, help="Plate-selection hysteresis gain")
    p.add_argument("--v-bullet-nom", type=float, default=None, help="Nominal bullet speed (m/s)")
    p.add_argument("--pitch-min-deg", type=float, default=None, help="Pitch hard lower limit (deg)")
    p.add_argument("--pitch-max-deg", type=float, default=None, help="Pitch hard upper limit (deg)")
    p.add_argument("--center-lock-lo", type=float, default=None, help="ONNX-native high-spin center-lock start |omega| (rad/s)")
    p.add_argument("--center-lock-hi", type=float, default=None, help="ONNX-native high-spin center-lock end |omega| (rad/s)")
    p.add_argument("--center-lock-v-deadband", type=float, default=None, help="Soft deadband on |v_rel| (m/s) during high-spin center-lock to suppress PnP drift oscillation")
    p.add_argument("--center-lock-no-acc", action="store_true", default=False, help="Disable a_rel_xy extrapolation during high-spin center-lock")
    p.add_argument("--leaving-angle-deg", type=float, default=None, help="Asymmetric leaving-plate cutoff angle (deg; 0=disabled)")
    p.add_argument("--use-kf-jump-unlock", action="store_true", default=False, help="Enable Real2Sim v2.4 multi-frame KF sudden-jump fast unlock")
    p.add_argument("--dt-fire-warm-ms", type=float, default=None, help="Warm burst fire delay (ms) for v2.2 decoupled fire timing")
    p.add_argument("--dt-fire-cold-ms", type=float, default=None, help="Cold first-shot fire delay (ms) for v2.2 decoupled fire timing")
    p.add_argument("--fire-warm-window-ms", type=float, default=None, help="Warm-to-cold fire window (ms)")
    p.add_argument("--fire-tau", type=float, default=None, help="Fire head tau_near")
    p.add_argument("--fire-tau-d0", type=float, default=None, help="Fire head distance pivot d0 (m)")
    p.add_argument("--fire-tau-slope", type=float, default=None, help="Fire head distance slope")
    p.add_argument("--fire-tau-min", type=float, default=None, help="Fire head minimum tau")
    p.add_argument("--fire-tau-spin-boost", type=float, default=None, help="Fire head spin threshold boost")
    p.add_argument(
        "--export-aux",
        action="store_true",
        default=False,
        help="Also export aux_ff [1,4] = [yaw_rate_ff, pitch_rate_ff, best_idx, has_valid_face]",
    )
    p.add_argument("--parity-steps", type=int, default=10, help="Recurrent PyTorch/ORT parity steps")
    p.add_argument("--dump-baked-yaml", default=None, help="Write baked_scalars YAML fragment matching graph")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    policy = load_v3_policy(args.ckpt)
    apply_overrides(policy, args)
    policy.eval()

    out_path, max_diff = export_onnx_cli(policy, args)

    if args.dump_baked_yaml:
        doc = dump_baked_yaml(args.dump_baked_yaml, policy)
        print(f"[BAKED_YAML] Wrote {args.dump_baked_yaml}")
        print(yaml.safe_dump(doc, sort_keys=False, default_flow_style=False).rstrip())

    scalars = compute_final_effective_scalars(policy)
    scalar_txt = ", ".join(f"{k}={v:.4g}" for k, v in scalars.items())
    outputs = "action_mean,est_pred,h_out" + (",aux_ff" if args.export_aux else "")
    print(
        f"[EXPORT] {args.ckpt} -> {out_path} | opset=17 | outputs={outputs} | "
        f"parity_max_abs_diff={max_diff:.2e} | {scalar_txt}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
