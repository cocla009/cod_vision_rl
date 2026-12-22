#!/usr/bin/env python3
"""Closed-loop equivalence verification: SIM Python ONNX vs REAL C++ stack.

Stage A: open-loop per-tick exact observation/action/estimator alignment.
Stage B: closed-loop hit-rate / fire-rate equivalence per curriculum stage.
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Fixed binary protocol constants (little-endian, x86_64 struct layouts).
MAGIC_RESET = 0x52535431  # "RST1"
MAGIC_STEP = 0x53545031   # "STP1"
MAGIC_QUIT = 0x51554954   # "QUIT"
REPLY_OK = 0x4F4B3030     # "OK00"

PLATE_STRUCT = struct.Struct("<8f3f6ff")
VISION_STRUCT = struct.Struct("<Qq" + "f" * 0)  # placeholder, build below

# VisionPacket: Q frame_seq, q exposure_ts_ns, 3 plates, f armor_size,
# 3f cls_onehot, B locked_id, 7 pad, Q target_epoch, B has_valid_target, 7 pad.
VISION_PACKET_STRUCT = struct.Struct(
    "<Qq"
    + "8f3f6ff" * 3
    + "f3fB7xQB7x"
)
# RobotState: q rx_ts_ns, B valid, 3 pad, 3f yaw/pitch/chassis_tilt,
# 3f g_body, 3f gyro, 3f accel, 4f yaw_enc/pitch_enc/v_prev/heat,
# B enemy_color, B aim_enabled, 2 pad.
ROBOT_STATE_STRUCT = struct.Struct("<qB3x3f3f3f3f4fBB2x")
# GimbalCommand: B control_active, 3 pad, f yaw, f pitch, B fire, 3 pad.
GIMBAL_CMD_STRUCT = struct.Struct("<B3x2fB3x")
# PolicyOutput: 3f action, 15f est_pred, f infer_ms, B fire_ready, 3 pad, i cd.
POLICY_OUT_STRUCT = struct.Struct("<3f15ffB3xi")
OBS_DIM = 78
HIDDEN_DIM = 686
DT_NS = 10_000_000
DT_S = 0.01
BASE_NOW_NS = 10_000_000_000


def read_exact(stream: Any, size: int, label: str) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise RuntimeError(f"bridge closed while reading {label} ({size - remaining}/{size} bytes)")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class BridgeClient:
    def __init__(self, bridge_path: Path, config_path: Path) -> None:
        self.bridge_path = bridge_path
        self.config_path = config_path
        self.proc = subprocess.Popen(
            [str(bridge_path), "--config", str(config_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )
        if self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("failed to open bridge pipes")
        self._closed = False

    def reset(self) -> None:
        self.proc.stdin.write(struct.pack("<I", MAGIC_RESET))
        reply = read_exact(self.proc.stdout, 4, "RST1 reply")
        (ok,) = struct.unpack("<I", reply)
        if ok != REPLY_OK:
            raise RuntimeError(f"bridge RST1 invalid reply 0x{ok:08x}")

    def step(self, now_ns: int, vis_bytes: bytes, state_bytes: bytes) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        if len(vis_bytes) != 272 or len(state_bytes) != 80:
            raise RuntimeError("invalid STP1 payload sizes")
        self.proc.stdin.write(struct.pack("<Iq", MAGIC_STEP, int(now_ns)))
        self.proc.stdin.write(vis_bytes)
        self.proc.stdin.write(state_bytes)
        raw = read_exact(self.proc.stdout, 4 + 16 + 84 + OBS_DIM * 4, "STP1 reply")
        (ok,) = struct.unpack_from("<I", raw, 0)
        if ok != REPLY_OK:
            raise RuntimeError(f"bridge STP1 invalid reply 0x{ok:08x}")
        off = 4
        cmd_vals = GIMBAL_CMD_STRUCT.unpack_from(raw, off)
        off += 16
        po_vals = POLICY_OUT_STRUCT.unpack_from(raw, off)
        off += 84
        obs = np.frombuffer(raw, dtype="<f4", count=OBS_DIM, offset=off).copy()
        cmd = {
            "control_active": bool(cmd_vals[0]),
            "yaw_cmd_rad": float(cmd_vals[1]),
            "pitch_cmd_rad": float(cmd_vals[2]),
            "fire": bool(cmd_vals[3]),
        }
        action = np.asarray(po_vals[0:3], dtype=np.float32)
        est_pred = np.asarray(po_vals[3:18], dtype=np.float32)
        po = {
            "action_mean": action,
            "est_pred": est_pred,
            "infer_ms": float(po_vals[18]),
            "fire_ready": bool(po_vals[19]),
            "cooldown_steps": int(po_vals[20]),
            "cmd": cmd,
        }
        return po, obs, est_pred

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        rc = None
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(struct.pack("<I", MAGIC_QUIT))
                self.proc.stdin.flush()
            self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            rc = self.proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait()
        finally:
            if self.proc.stdout is not None:
                self.proc.stdout.close()
        if rc != 0:
            raise RuntimeError(f"bridge exited with code {rc}")


class OnnxPolicy:
    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        for required in ("obs", "h_in"):
            if required not in self.input_names:
                raise RuntimeError(f"ONNX model missing input {required}")
        for required in ("action_mean", "est_pred", "h_out"):
            if required not in self.output_names:
                raise RuntimeError(f"ONNX model missing output {required}")
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, HIDDEN_DIM), dtype=np.float32)

    def step(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obs_batch = np.ascontiguousarray(obs, dtype=np.float32).reshape(1, OBS_DIM)
        outputs = self.session.run(
            ["action_mean", "est_pred", "h_out"],
            {"obs": obs_batch, "h_in": self.h},
        )
        action = np.asarray(outputs[0], dtype=np.float32).reshape(3)
        est = np.asarray(outputs[1], dtype=np.float32).reshape(15)
        self.h = np.asarray(outputs[2], dtype=np.float32).reshape(1, 1, HIDDEN_DIM)
        return action, est


def seed_all(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


class FrameTracker:
    """Per-env VisionPacket frame tracking (frame_seq + exposure timestamp)."""

    def __init__(self, env_count: int) -> None:
        self.frame_seq = [0] * env_count
        self.exposure_ts_ns = [0] * env_count

    def update(self, idx: int, is_new_frame: bool, age_s: float, now_ns: int) -> None:
        if is_new_frame:
            self.frame_seq[idx] += 1
            self.exposure_ts_ns[idx] = int(round(now_ns - age_s * 1e9))


def make_env(
    sim_dir: Path,
    robot_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    stage: int,
    num_envs: int,
    device: torch.device,
) -> tuple[Any, dict[str, Any]]:
    sim_dir_str = str(sim_dir)
    if sim_dir_str not in sys.path:
        sys.path.insert(0, sim_dir_str)
    from sim.auto_aim_env import RMAutoAimEnv  # noqa: PLC0415

    env = RMAutoAimEnv(
        robot_cfg,
        train_cfg,
        num_envs=num_envs,
        device=device,
        force_stage=int(stage),
    )
    env.max_ep_steps = 10**9  # manual episode control; never auto-reset mid-run
    env.max_fov_lost_steps = 10**9

    captured: dict[str, Any] = {}

    orig_imu = env.gimbal.get_imu_and_encoders

    def imu_wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_imu(*args, **kwargs)
        captured["imu"] = {
            k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in out.items()
        }
        return out

    env.gimbal.get_imu_and_encoders = imu_wrapper

    orig_observe = env.vision.observe

    def observe_wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_observe(*args, **kwargs)
        captured["vis"] = {
            k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in out.items()
        }
        captured["vision_age_s"] = env.vision.vision_age_s.detach().clone()
        return out

    env.vision.observe = observe_wrapper
    return env, captured


def scalar_f32(tensor: torch.Tensor, idx: int) -> float:
    return float(tensor.detach().cpu().reshape(-1)[idx].item())


def vec_f32(tensor: torch.Tensor, idx: int, n: int) -> list[float]:
    arr = tensor.detach().cpu().reshape(-1, n)[idx].numpy().astype(np.float32)
    return [float(x) for x in arr]


def build_payloads(
    captured: dict[str, Any],
    env: Any,
    tracker: FrameTracker,
    idx: int,
    now_ns: int,
) -> tuple[bytes, bytes]:
    vis = captured["vis"]
    imu = captured["imu"]
    is_new = scalar_f32(vis["is_new_frame"], idx) > 0.5
    age_s = scalar_f32(captured["vision_age_s"], idx)
    tracker.update(idx, is_new, age_s, now_ns)

    plate_list: list[float] = []
    slot_keys = (
        ("corners_norm", "pnp_pos_norm", "pnp_rot6d", "valid"),
        ("corners2_norm", "pnp2_pos_norm", "pnp2_rot6d", "valid2"),
        ("corners3_norm", "pnp3_pos_norm", "pnp3_rot6d", "valid3"),
    )
    for corners_key, pos_key, rot_key, valid_key in slot_keys:
        corners = vec_f32(vis[corners_key], idx, 8)
        pos = vec_f32(vis[pos_key], idx, 3)
        rot = vec_f32(vis[rot_key], idx, 6)
        valid = scalar_f32(vis[valid_key], idx)
        plate_list.extend(corners)
        plate_list.extend(pos)
        plate_list.extend(rot)
        plate_list.append(valid)

    armor_size = scalar_f32(env.arena.tgt_armor_size, idx)
    cls_id = int(env.arena.tgt_class.detach().cpu().reshape(-1)[idx].item())
    cls_onehot = [1.0 if cls_id == k else 0.0 for k in range(3)]
    locked_id = 3  # ArmorName::THREE; not used by ObsAssembler
    target_epoch = 0
    has_valid_target = 1
    vis_bytes = VISION_PACKET_STRUCT.pack(
        int(tracker.frame_seq[idx]),
        int(tracker.exposure_ts_ns[idx]),
        *plate_list,
        float(armor_size),
        *cls_onehot,
        locked_id,
        target_epoch,
        has_valid_target,
    )

    yaw = scalar_f32(env.gimbal.yaw, idx)
    pitch = scalar_f32(env.gimbal.pitch, idx)
    chassis_tilt = scalar_f32(env.arena.ego_pitch_tilt, idx)
    g_body = vec_f32(imu["g_body"], idx, 3)
    gyro = vec_f32(imu["gyro"], idx, 3)
    accel = vec_f32(imu["accel"], idx, 3)
    yaw_enc = scalar_f32(imu["yaw_enc"], idx)
    pitch_enc = scalar_f32(imu["pitch_enc"], idx)
    v_prev = scalar_f32(env.v_prev, idx)
    state_bytes = ROBOT_STATE_STRUCT.pack(
        int(now_ns),
        1,  # valid
        yaw,
        pitch,
        chassis_tilt,
        *g_body,
        *gyro,
        *accel,
        yaw_enc,
        pitch_enc,
        v_prev,
        100.0,  # heat_remaining
        0,      # enemy_color RED
        1,      # aim_enabled
    )
    return vis_bytes, state_bytes


def obs_dim_name(dim: int) -> str:
    if 0 <= dim < 54:
        slot = dim // 18
        off = dim % 18
        if off < 8:
            return f"plate{slot + 1}.corners_norm[{off}]"
        if off < 11:
            return f"plate{slot + 1}.pnp_pos_norm[{off - 8}]"
        if off < 17:
            return f"plate{slot + 1}.pnp_rot6d[{off - 11}]"
        return f"plate{slot + 1}.valid"
    names = {
        54: "is_new_frame",
        55: "vision_age_norm",
        56: "armor_size",
        57: "cls_infantry",
        58: "cls_sentry",
        59: "cls_hero",
        60: "g_body.x",
        61: "g_body.y",
        62: "g_body.z",
        63: "gyro_scaled.x",
        64: "gyro_scaled.y",
        65: "gyro_scaled.z",
        66: "accel_scaled.x",
        67: "accel_scaled.y",
        68: "accel_scaled.z",
        69: "pitch_enc",
        70: "sin_yaw_enc",
        71: "cos_yaw_enc",
        72: "v_prev_norm",
        73: "fire_ready",
        74: "cooldown_rem",
        75: "prev_action[0]",
        76: "prev_action[1]",
        77: "prev_action[2]",
    }
    return names.get(dim, f"dim_{dim}")


def model_path_from_config(config_path: Path) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    active = cfg["meta"]["active_model"]
    model_rel = cfg["meta"]["models"][active]["onnx_path"]
    real_root = config_path.resolve().parent.parent
    model_path = (real_root / model_rel).resolve()
    if not model_path.exists():
        raise RuntimeError(f"active ONNX model not found: {model_path}")
    return model_path


def action_scales_from_config(config_path: Path) -> tuple[float, float]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dec = cfg["model_contract"]["action_decode"]
    return float(dec["yaw_scale_rad"]), float(dec["pitch_scale_rad"])


def stage_seed(seed: int, stage: int, episode: int = 0) -> int:
    return int(seed) + int(stage) * 1009 + int(episode) * 9176


def run_stage_a(
    args: argparse.Namespace,
    stages: list[int],
    config_path: Path,
    bridge_path: Path,
    sim_dir: Path,
    robot_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    model_path: Path,
    yaw_scale: float,
    pitch_scale: float,
    device: torch.device,
) -> None:
    from sim.math_utils import wrap_angle  # noqa: PLC0415

    del yaw_scale, pitch_scale  # Stage A feeds Python actions directly
    print("\n=== Stage A: Open-loop per-tick exact alignment ===")
    global_max_obs = 0.0
    global_obs_dim = 0
    global_max_act = 0.0
    global_max_est = 0.0
    all_ok = True

    for stage in stages:
        env, captured = make_env(sim_dir, robot_cfg, train_cfg, stage, 1, device)
        seed_all(stage_seed(args.seed, stage))
        env.reset_all()
        tracker = FrameTracker(1)
        client = BridgeClient(bridge_path, config_path)
        client.reset()
        py_policy = OnnxPolicy(model_path)
        now_ns = BASE_NOW_NS

        stage_max_obs = 0.0
        stage_obs_dim = 0
        stage_max_act = 0.0
        stage_max_est = 0.0
        stage_obs_values: tuple[float, float] | None = None
        try:
            for tick in range(args.steps):
                vis_bytes, state_bytes = build_payloads(captured, env, tracker, 0, now_ns)
                po_cpp, obs_cpp, est_cpp = client.step(now_ns, vis_bytes, state_bytes)
                obs_sim = env.actor_obs[0].detach().cpu().numpy().astype(np.float32)
                action_sim, est_sim = py_policy.step(obs_sim)
                action_cpp = po_cpp["action_mean"]

                obs_diff = np.abs(obs_cpp - obs_sim)
                if obs_diff.size:
                    dim = int(np.argmax(obs_diff))
                    val = float(obs_diff[dim])
                    if val > stage_max_obs:
                        stage_max_obs = val
                        stage_obs_dim = dim
                        stage_obs_values = (float(obs_cpp[dim]), float(obs_sim[dim]))
                stage_max_act = max(stage_max_act, float(np.max(np.abs(action_cpp - action_sim))))
                stage_max_est = max(stage_max_est, float(np.max(np.abs(est_cpp - est_sim))))

                if tick + 1 < args.steps:
                    act_t = torch.tensor(action_sim, dtype=torch.float32, device=device).reshape(1, 3)
                    env.step(act_t)
                    now_ns += DT_NS
        finally:
            client.close()

        if stage_max_obs > global_max_obs:
            global_max_obs = stage_max_obs
            global_obs_dim = stage_obs_dim
        global_max_act = max(global_max_act, stage_max_act)
        global_max_est = max(global_max_est, stage_max_est)

        print(
            f"  Stage {stage}: max|obs|={stage_max_obs:.3e} dim={stage_obs_dim} "
            f"({obs_dim_name(stage_obs_dim)}), max|action|={stage_max_act:.3e}, "
            f"max|est_pred|={stage_max_est:.3e}"
        )
        if stage_obs_values is not None and stage_max_obs >= 1e-4:
            print(
                f"    worst obs dim {stage_obs_dim} ({obs_dim_name(stage_obs_dim)}): "
                f"cpp={stage_obs_values[0]:.8g} sim={stage_obs_values[1]:.8g}"
            )
        if stage_max_obs >= 1e-4 or stage_max_act >= 1e-4 or stage_max_est >= 1e-4:
            all_ok = False
            print(
                f"  [FAIL] Stage {stage} tolerance exceeded: "
                f"obs dim {stage_obs_dim} ({obs_dim_name(stage_obs_dim)}) "
                f"delta={stage_max_obs:.6g}, act={stage_max_act:.6g}, est={stage_max_est:.6g}"
            )

    print(
        f"  Stage A max: |obs_cpp-obs_sim|={global_max_obs:.3e} "
        f"(dim {global_obs_dim}: {obs_dim_name(global_obs_dim)}), "
        f"|action|={global_max_act:.3e}, |est_pred|={global_max_est:.3e}"
    )
    if not all_ok:
        raise RuntimeError("Stage A alignment assertion failed (tolerance 1e-4)")
    print("  [PASS] Stage A all stages < 1e-4")


def max_fire_rate(events: np.ndarray, dt: float) -> float:
    """events: [N, T] bool; max fire count in any sliding 1-second window (Hz)."""
    if events.size == 0:
        return 0.0
    win = max(1, int(round(1.0 / dt)))
    win = min(win, events.shape[1])
    rate = 0.0
    for i in range(events.shape[0]):
        for t0 in range(0, events.shape[1] - win + 1):
            count = float(np.sum(events[i, t0 : t0 + win]))
            rate = max(rate, count / (win * dt))
    return rate


def compute_metrics(
    env: Any,
    shot_events: np.ndarray,
    steps: int,
    num_envs: int,
    dt: float,
) -> dict[str, float]:
    hits = float(env.ep_hits.detach().cpu().sum().item())
    shots = float(env.ep_shots.detach().cpu().sum().item())
    ang_sum = float(env.ep_ang_err_sum.detach().cpu().sum().item())
    total_time = float(steps * num_envs * dt)
    total_steps = float(steps * num_envs)
    return {
        "hits": hits,
        "shots": shots,
        "hit_rate": (hits / shots) if shots > 0.0 else 0.0,
        "hps": hits / max(total_time, 1e-9),
        "sps": shots / max(total_time, 1e-9),
        "aim_err_deg": math.degrees(ang_sum / max(total_steps, 1.0)),
        "fire_max_hz": max_fire_rate(shot_events, dt),
    }


def run_python_stage_b(
    args: argparse.Namespace,
    stage: int,
    sim_dir: Path,
    robot_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    model_path: Path,
    device: torch.device,
) -> dict[str, float]:
    n = int(args.episodes)
    env, _captured = make_env(sim_dir, robot_cfg, train_cfg, stage, n, device)
    seed_all(stage_seed(args.seed, stage))
    env.reset_all()
    policies = [OnnxPolicy(model_path) for _ in range(n)]
    shot_events = np.zeros((n, args.steps), dtype=bool)
    for tick in range(args.steps):
        obs = env.actor_obs.detach().cpu().numpy().astype(np.float32)
        actions = np.zeros((n, 3), dtype=np.float32)
        for i in range(n):
            act, _est = policies[i].step(obs[i])
            if not np.all(np.isfinite(act)):
                raise RuntimeError(f"Python ONNX produced non-finite action at stage {stage} tick {tick}")
            actions[i] = act
        act_t = torch.tensor(actions, dtype=torch.float32, device=device)
        before = env.ep_shots.detach().clone()
        env.step(act_t)
        after = env.ep_shots.detach().clone()
        shot_events[:, tick] = ((after - before) > 0.5).detach().cpu().numpy()
        if not torch.isfinite(env.actor_obs).all():
            raise RuntimeError(f"SIM env produced non-finite obs at stage {stage} tick {tick}")
    return compute_metrics(env, shot_events, args.steps, n, float(env.dt))


def run_cpp_stage_b(
    args: argparse.Namespace,
    stage: int,
    sim_dir: Path,
    robot_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    config_path: Path,
    bridge_path: Path,
    yaw_scale: float,
    pitch_scale: float,
    device: torch.device,
) -> dict[str, float]:
    from sim.math_utils import wrap_angle  # noqa: PLC0415

    n = int(args.episodes)
    env, captured = make_env(sim_dir, robot_cfg, train_cfg, stage, n, device)
    seed_all(stage_seed(args.seed, stage))
    env.reset_all()
    tracker = FrameTracker(n)
    clients = [BridgeClient(bridge_path, config_path) for _ in range(n)]
    try:
        for client in clients:
            client.reset()
        shot_events = np.zeros((n, args.steps), dtype=bool)
        now_ns = BASE_NOW_NS
        for tick in range(args.steps):
            actions = np.zeros((n, 3), dtype=np.float32)
            for i in range(n):
                vis_bytes, state_bytes = build_payloads(captured, env, tracker, i, now_ns)
                po, obs_cpp, _est = clients[i].step(now_ns, vis_bytes, state_bytes)
                cmd = po["cmd"]
                if not np.all(np.isfinite(obs_cpp)):
                    raise RuntimeError(f"C++ obs non-finite at stage {stage} env {i} tick {tick}")
                if not np.all(np.isfinite(po["action_mean"])) or not np.all(np.isfinite(po["est_pred"])):
                    raise RuntimeError(f"C++ policy output non-finite at stage {stage} env {i} tick {tick}")
                if not (math.isfinite(cmd["yaw_cmd_rad"]) and math.isfinite(cmd["pitch_cmd_rad"])):
                    raise RuntimeError(f"C++ gimbal command non-finite at stage {stage} env {i} tick {tick}")
                yaw_imu = float(env.gimbal.yaw[i].detach().cpu().item())
                pitch_imu = float(env.gimbal.pitch[i].detach().cpu().item())
                dyaw = float(wrap_angle(torch.tensor(cmd["yaw_cmd_rad"] - yaw_imu, dtype=torch.float32)).item())
                actions[i, 0] = dyaw / yaw_scale
                actions[i, 1] = (cmd["pitch_cmd_rad"] - pitch_imu) / pitch_scale
                actions[i, 2] = 1.0 if cmd["fire"] else -1.0
                shot_events[i, tick] = bool(cmd["fire"])
            act_t = torch.tensor(actions, dtype=torch.float32, device=device)
            env.step(act_t)
            now_ns += DT_NS
        return compute_metrics(env, shot_events, args.steps, n, float(env.dt))
    finally:
        first_error: Exception | None = None
        for client in clients:
            try:
                client.close()
            except Exception as exc:  # noqa: BLE001
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


def parse_stages(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid stage value: {part!r}") from exc
        if value < 0 or value > 4:
            raise argparse.ArgumentTypeError(f"stage must be in 0..4, got {value}")
        if value not in out:
            out.append(value)
    if not out:
        raise argparse.ArgumentTypeError("--stages must contain at least one stage")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="REAL/configs/robot_calib.yaml")
    parser.add_argument("--bridge", default="REAL/build/sim_closedloop_bridge")
    parser.add_argument("--sim-dir", default="SIM")
    parser.add_argument("--stages", type=parse_stages, default=parse_stages("0,1,2,4"))
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.episodes <= 0 or args.steps <= 0:
        print("[FAIL] --episodes and --steps must be positive", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parents[3]
    config_path = Path(args.config)
    if not config_path.exists() and not config_path.is_absolute():
        alt = repo_root / config_path
        if alt.exists():
            config_path = alt
    config_path = config_path.resolve()
    bridge_path = Path(args.bridge)
    if not bridge_path.exists() and not bridge_path.is_absolute():
        alt = repo_root / bridge_path
        if alt.exists():
            bridge_path = alt
    bridge_path = bridge_path.resolve()
    sim_dir = Path(args.sim_dir)
    if not sim_dir.exists() and not sim_dir.is_absolute():
        alt = repo_root / sim_dir
        if alt.exists():
            sim_dir = alt
    sim_dir = sim_dir.resolve()

    if not config_path.exists():
        print(f"[FAIL] config not found: {config_path}", file=sys.stderr)
        return 2
    if not bridge_path.exists():
        print(f"[FAIL] bridge not found: {bridge_path}", file=sys.stderr)
        return 2
    if not (sim_dir / "sim" / "auto_aim_env.py").exists():
        print(f"[FAIL] SIM directory invalid: {sim_dir}", file=sys.stderr)
        return 2

    if str(sim_dir) not in sys.path:
        sys.path.insert(0, str(sim_dir))
    robot_cfg = yaml.safe_load((sim_dir / "configs" / "robot_config.yaml").read_text(encoding="utf-8"))
    train_cfg = yaml.safe_load((sim_dir / "configs" / "train_config.yaml").read_text(encoding="utf-8"))
    model_path = model_path_from_config(config_path)
    yaw_scale, pitch_scale = action_scales_from_config(config_path)
    # CPU is deterministic and faster than CUDA for these small batched SIM envs.
    device = torch.device("cpu")

    print(
        f"[INFO] config={config_path} bridge={bridge_path} sim_dir={sim_dir} "
        f"model={model_path.name} stages={args.stages} episodes={args.episodes} "
        f"steps={args.steps} seed={args.seed} device={device}"
    )

    try:
        run_stage_a(
            args, args.stages, config_path, bridge_path, sim_dir,
            robot_cfg, train_cfg, model_path, yaw_scale, pitch_scale, device,
        )

        print("\n=== Stage B: Closed-loop equivalence ===")
        print("Stage | Mode        | HitRate% | Hits/s | Shots/s | AimErr(deg) | FireMaxHz")
        print("------+-------------+----------+--------+---------+-------------+----------")
        stage_results: list[tuple[int, dict[str, float], dict[str, float]]] = []
        for stage in args.stages:
            py_metrics = run_python_stage_b(
                args, stage, sim_dir, robot_cfg, train_cfg, model_path, device
            )
            cpp_metrics = run_cpp_stage_b(
                args, stage, sim_dir, robot_cfg, train_cfg, config_path,
                bridge_path, yaw_scale, pitch_scale, device,
            )
            print(
                f"{stage:5d} | {'Python ONNX':11s} | "
                f"{100.0 * py_metrics['hit_rate']:8.2f} | {py_metrics['hps']:6.2f} | "
                f"{py_metrics['sps']:7.2f} | {py_metrics['aim_err_deg']:11.3f} | "
                f"{py_metrics['fire_max_hz']:8.2f}"
            )
            print(
                f"{stage:5d} | {'REAL C++':11s} | "
                f"{100.0 * cpp_metrics['hit_rate']:8.2f} | {cpp_metrics['hps']:6.2f} | "
                f"{cpp_metrics['sps']:7.2f} | {cpp_metrics['aim_err_deg']:11.3f} | "
                f"{cpp_metrics['fire_max_hz']:8.2f}"
            )
            stage_results.append((stage, py_metrics, cpp_metrics))

        ok = True
        for stage, py_m, cpp_m in stage_results:
            hit_diff = abs(cpp_m["hit_rate"] - py_m["hit_rate"])
            print(
                f"[INFO] Stage {stage}: |HitRate_cpp - HitRate_py| = "
                f"{100.0 * hit_diff:.2f}% (limit 5.00%)"
            )
            if hit_diff >= 0.05:
                ok = False
                print(f"[FAIL] Stage {stage} hit-rate gap {100.0 * hit_diff:.2f}% >= 5.00%")
            for label, metrics in (("Python", py_m), ("C++", cpp_m)):
                if metrics["fire_max_hz"] > 20.0 + 1e-6:
                    ok = False
                    print(
                        f"[FAIL] Stage {stage} {label} FireMaxHz "
                        f"{metrics['fire_max_hz']:.2f} > 20.00"
                    )
        if not ok:
            raise RuntimeError("Stage B equivalence assertion failed")
        print("[PASS] Stage B all stages within HitRate <5.0% and FireMaxHz <= 20.0 Hz")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
