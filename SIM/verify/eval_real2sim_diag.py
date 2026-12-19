"""
Offline Real2Sim 1 kHz frequency-domain & plate-selection diagnostics for V3 ONNX policies.

Runs a V3 ONNX policy deterministically over the 4x4 ego x target Stage5 cells and
emits a structured JSON report covering:
  - Basic combat metrics: hit_rate, hps, sps, mean_ang_err_deg, signed_yaw_err_mean_deg
  - 1 kHz frequency metrics from the DM4310GimbalSim per-substep trace (NOT 100 Hz commands):
      band_0p5_2hz_energy / peak_0p9hz_psd   (low-frequency 0.9 Hz oscillation monitor)
      band_6_20hz_energy / peak_10p9hz_psd   (10.9 Hz mechanical resonance monitor)
  - Action & tracking metrics:
      action_chatter_rms  (RMS of da = act[:, :2] - prev_act[:, :2])
      est_lag_ms          (cross-correlation lag of yaw vs yaw_des on the 1 kHz trace)

Usage:
  python SIM/verify/eval_real2sim_diag.py \
      --onnx REAL/model/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx \
      --episodes 1 --ep-sec 2.0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

_SIM_ROOT = Path(__file__).resolve().parent.parent
if str(_SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SIM_ROOT))

from train.eval_deterministic import build_eval_env  # noqa: E402
from verify.eval_deterministic import OnnxPolicy  # noqa: E402

TRACE_COLUMNS = ("yaw", "yaw_vel", "tau_yaw", "pitch", "pitch_vel", "yaw_des", "pitch_des")
TRACE_FS_HZ = 1000.0
LOW_BAND_HZ = (0.5, 2.0)
HIGH_BAND_HZ = (6.0, 20.0)
PEAK_0P9_TARGET_HZ = 0.9
PEAK_10P9_TARGET_HZ = 10.9

# Trace column indices
_TR_YAW = 0
_TR_YAW_VEL = 1
_TR_YAW_DES = 5


def welch_psd(
    x: np.ndarray,
    fs: float = TRACE_FS_HZ,
    nperseg: int = 4096,
    nfft: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided Welch PSD with periodic Hann window, 50% overlap, zero padding.

    Scaling follows scipy.signal.welch(scaling='density'): the integral of the PSD
    over positive frequencies equals the mean-square (variance after mean removal)
    of the signal.
    """
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = arr.size
    if n == 0:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)

    nperseg = int(min(max(8, int(nperseg)), n))
    if nfft is None or nfft < nperseg:
        nfft = int(max(8192, 1 << int(math.ceil(math.log2(max(nperseg, 1))))))
    noverlap = nperseg // 2
    step = max(nperseg - noverlap, 1)

    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(nperseg) / float(nperseg))
    win_energy = float(np.sum(win * win))
    if win_energy <= 0.0:
        win_energy = 1.0

    starts = list(range(0, n - nperseg + 1, step))
    if not starts:
        starts = [0]

    psd = np.zeros(nfft // 2 + 1, dtype=np.float64)
    for st in starts:
        seg = arr[st : st + nperseg].astype(np.float64, copy=True)
        seg -= float(np.mean(seg))
        seg *= win
        spec = np.fft.rfft(seg, n=nfft)
        p = (spec.real * spec.real + spec.imag * spec.imag) / (fs * win_energy)
        if nfft % 2 == 0:
            p[1:-1] *= 2.0
        else:
            p[1:] *= 2.0
        psd += p
    psd /= float(len(starts))

    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, psd


def _band_energy(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    if freqs.size < 2:
        return 0.0
    df = float(freqs[1] - freqs[0])
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return 0.0
    return float(np.sum(psd[mask]) * df)


def _peak_in_band(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    """Return (interpolated peak frequency, peak PSD value) inside [lo, hi] Hz."""
    if freqs.size < 3:
        return 0.0, 0.0
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return 0.0, 0.0
    idxs = np.nonzero(mask)[0]
    i = int(idxs[int(np.argmax(psd[idxs]))])
    df = float(freqs[1] - freqs[0])

    delta = 0.0
    p_peak = float(psd[i])
    if 0 < i < psd.size - 1:
        y0, y1, y2 = float(psd[i - 1]), float(psd[i]), float(psd[i + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-30:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
            p_peak = max(float(y1 - 0.5 * denom * delta * delta), 0.0)
    f_peak = float(freqs[i] + delta * df)
    return f_peak, p_peak


def compute_psd_metrics(
    signal: np.ndarray,
    fs: float = TRACE_FS_HZ,
    low_band: tuple[float, float] = LOW_BAND_HZ,
    high_band: tuple[float, float] = HIGH_BAND_HZ,
) -> dict[str, float]:
    """Compute low/high band PSD energy and peak PSD metrics for a 1 kHz trace.

    Metric definitions:
      - band_0p5_2hz_energy : integral of PSD over [0.5, 2.0] Hz
      - peak_0p9hz_psd      : peak PSD inside the low band (with interpolated peak freq)
      - band_6_20hz_energy  : integral of PSD over [6.0, 20.0] Hz
      - peak_10p9hz_psd     : peak PSD inside the high band (with interpolated peak freq)
    """
    freqs, psd = welch_psd(signal, fs=fs)
    low_e = _band_energy(freqs, psd, float(low_band[0]), float(low_band[1]))
    high_e = _band_energy(freqs, psd, float(high_band[0]), float(high_band[1]))
    f_low, p_low = _peak_in_band(freqs, psd, float(low_band[0]), float(low_band[1]))
    f_high, p_high = _peak_in_band(freqs, psd, float(high_band[0]), float(high_band[1]))
    return {
        "band_0p5_2hz_energy": low_e,
        "peak_0p9hz_psd": p_low,
        "peak_0p9hz_freq_hz": f_low,
        "band_6_20hz_energy": high_e,
        "peak_10p9hz_psd": p_high,
        "peak_10p9hz_freq_hz": f_high,
    }


def estimate_lag_ms(
    yaw_des: np.ndarray,
    yaw: np.ndarray,
    fs: float = TRACE_FS_HZ,
    max_lag_ms: float = 80.0,
) -> float:
    """Cross-correlation lag of ``yaw`` relative to ``yaw_des`` in milliseconds.

    Positive values mean ``yaw`` lags (follows) ``yaw_des`` by that many ms.
    """
    des = np.unwrap(np.asarray(yaw_des, dtype=np.float64).reshape(-1))
    yw = np.unwrap(np.asarray(yaw, dtype=np.float64).reshape(-1))
    n = min(des.size, yw.size)
    if n < 4:
        return 0.0
    des = des[:n] - float(np.mean(des[:n]))
    yw = yw[:n] - float(np.mean(yw[:n]))
    max_lag = int(min(max(0, round(max_lag_ms * fs / 1000.0)), n - 2))
    if max_lag <= 0:
        return 0.0

    scores = np.zeros(2 * max_lag + 1, dtype=np.float64)
    for k, lag in enumerate(range(-max_lag, max_lag + 1)):
        if lag >= 0:
            a = des[: n - lag]
            b = yw[lag:]
        else:
            a = des[-lag:]
            b = yw[: n + lag]
        denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
        scores[k] = float(np.dot(a, b)) / denom if denom > 1e-12 else 0.0

    idx = int(np.argmax(scores))
    delta = 0.0
    if 0 < idx < scores.size - 1:
        y0, y1, y2 = float(scores[idx - 1]), float(scores[idx]), float(scores[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    lag_samples = float(idx - max_lag) + delta
    return float(lag_samples * 1000.0 / fs)


def _adapt_obs(obs: torch.Tensor, legacy_obs60: bool) -> torch.Tensor:
    if legacy_obs60:
        return torch.cat([obs[:, :36], obs[:, 54:78]], dim=-1)
    return obs


def _empty_freq_metrics() -> dict[str, float]:
    return {
        "band_0p5_2hz_energy": 0.0,
        "peak_0p9hz_psd": 0.0,
        "peak_0p9hz_freq_hz": 0.0,
        "band_6_20hz_energy": 0.0,
        "peak_10p9hz_psd": 0.0,
        "peak_10p9hz_freq_hz": 0.0,
    }


def evaluate_real2sim_diag(
    onnx_path: str,
    robot_cfg: dict,
    train_cfg: dict,
    *,
    episodes: int = 1,
    ep_sec: float = 2.0,
    num_envs: int = 8,
    device: str | torch.device = "cpu",
    seed: int = 1234,
    dist_range: tuple[float, float] = (0.5, 8.0),
    max_lag_ms: float = 80.0,
    ego_modes: list[int] | None = None,
    tgt_modes: list[int] | None = None,
    verbose: bool = False,
) -> dict:
    """Run the deterministic diagnostic evaluation and return a structured dict."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    if dev.type == "cpu" and torch.get_num_threads() > 1:
        # Tiny-batch env/physics ops are faster (and deterministic) single-threaded
        torch.set_num_threads(1)
    policy = OnnxPolicy(onnx_path)
    obs_dim = int(getattr(policy, "obs_dim", 78))
    legacy_obs60 = obs_dim == 60

    ego_modes = list(range(4)) if ego_modes is None else list(ego_modes)
    tgt_modes = list(range(4)) if tgt_modes is None else list(tgt_modes)

    env, cell, records = build_eval_env(
        robot_cfg,
        train_cfg,
        dev,
        num_envs=num_envs,
        ep_sec=ep_sec,
        dist_range=tuple(dist_range),
    )
    # Enable the 1 kHz env-0 trace hook for offline frequency diagnostics.
    env.gimbal.enable_trace = True
    zero_fd = torch.zeros_like(env.fire_delay_s)

    per_episode: list[dict] = []
    for ego_mode in ego_modes:
        for tgt_mode in tgt_modes:
            cell["ego"] = int(ego_mode)
            cell["tgt"] = int(tgt_mode)
            for ep_i in range(int(episodes)):
                obs, _cobs = env.reset_all()
                records.clear()
                env.gimbal.pop_trace()  # discard anything before this episode
                n = int(env.N)
                h = policy.init_hidden(n, dev)
                prev_act = torch.zeros((n, 2), device=dev)
                da_sq_sum = 0.0
                da_count = 0
                signed_yaw_sum_deg = 0.0
                signed_yaw_steps = 0
                obs_in = _adapt_obs(obs, legacy_obs60)

                with torch.no_grad():
                    for _ in range(int(env.max_ep_steps)):
                        act, _est, h = policy.actor_step(obs_in, h)
                        act_clamped = torch.clamp(act, -1.0, 1.0)
                        da = act_clamped[:, :2] - prev_act
                        da_sq_sum += float((da * da).sum().item())
                        da_count += int(da.numel())
                        prev_act = act_clamped[:, :2].clone()

                        # Signed privileged ballistic yaw error before advancing physics
                        # (positive = must turn CCW/left to reach the optimal lead angle).
                        lead = env.ballistics.compute_optimal_lead_target(
                            env.arena,
                            env.gimbal.yaw,
                            env.gimbal.pitch,
                            zero_fd,
                            env.k_drag,
                        )
                        signed_yaw_sum_deg += float(torch.rad2deg(lead["dyaw"]).mean().item())
                        signed_yaw_steps += 1

                        obs, _cobs, _rew, _done, _info = env.step(act)
                        obs_in = _adapt_obs(obs, legacy_obs60)

                if not records:
                    raise RuntimeError("diagnostic episode produced no reset record")
                rec = records[-1]
                hits = float(rec["hits"].sum().item())
                shots = float(rec["shots"].sum().item())
                steps = float(rec["steps"].sum().item())
                err_sum_rad = float(rec["err_sum"].sum().item())

                trace = env.gimbal.pop_trace()
                trace_np = trace.detach().cpu().numpy() if trace.numel() else np.zeros((0, 7))
                if trace_np.shape[0] >= 16:
                    freq = compute_psd_metrics(trace_np[:, _TR_YAW_VEL], fs=TRACE_FS_HZ)
                    lag_ms = estimate_lag_ms(
                        trace_np[:, _TR_YAW_DES],
                        trace_np[:, _TR_YAW],
                        fs=TRACE_FS_HZ,
                        max_lag_ms=max_lag_ms,
                    )
                else:
                    freq = _empty_freq_metrics()
                    lag_ms = 0.0

                ep_rec = {
                    "ego_mode": int(ego_mode),
                    "tgt_mode": int(tgt_mode),
                    "episode": int(ep_i),
                    "hits": hits,
                    "shots": shots,
                    "steps": steps,
                    "err_sum_rad": err_sum_rad,
                    "mean_ang_err_deg": math.degrees(err_sum_rad / max(steps, 1.0)),
                    "signed_yaw_err_mean_deg": signed_yaw_sum_deg / max(signed_yaw_steps, 1),
                    "action_chatter_rms": math.sqrt(da_sq_sum / max(da_count, 1)),
                    "est_lag_ms": float(lag_ms),
                    "trace_samples": int(trace_np.shape[0]),
                    **freq,
                }
                per_episode.append(ep_rec)
                if verbose:
                    print(
                        f"[cell ego={ego_mode} tgt={tgt_mode} ep={ep_i}] "
                        f"hit={ep_rec['mean_ang_err_deg']:.2f}deg "
                        f"lag={lag_ms:.2f}ms "
                        f"psd09={freq['peak_0p9hz_psd']:.4g} "
                        f"psd109={freq['peak_10p9hz_psd']:.4g} "
                        f"samples={trace_np.shape[0]}",
                        file=sys.stderr,
                    )

    total_hits = sum(r["hits"] for r in per_episode)
    total_shots = sum(r["shots"] for r in per_episode)
    total_steps = sum(r["steps"] for r in per_episode)
    total_err_rad = sum(r["err_sum_rad"] for r in per_episode)
    total_time = max(float(ep_sec) * float(num_envs) * float(episodes) * float(len(per_episode)), 1e-6)

    signed_weighted = sum(r["signed_yaw_err_mean_deg"] * max(r["steps"], 1.0) for r in per_episode)
    chatter_weighted_sq = sum(
        (r["action_chatter_rms"] ** 2) * max(r["steps"], 1.0) for r in per_episode
    )
    trace_weight = sum(max(r["trace_samples"], 0) for r in per_episode)

    def _trace_weighted(key: str) -> float:
        if trace_weight <= 0:
            return 0.0
        return sum(r[key] * max(r["trace_samples"], 0) for r in per_episode) / float(trace_weight)

    summary = {
        "hit_rate": total_hits / max(total_shots, 1.0),
        "hps": total_hits / total_time,
        "sps": total_shots / total_time,
        "mean_ang_err_deg": math.degrees(total_err_rad / max(total_steps, 1.0)),
        "signed_yaw_err_mean_deg": signed_weighted / max(total_steps, 1.0),
        "band_0p5_2hz_energy": _trace_weighted("band_0p5_2hz_energy"),
        "peak_0p9hz_psd": _trace_weighted("peak_0p9hz_psd"),
        "band_6_20hz_energy": _trace_weighted("band_6_20hz_energy"),
        "peak_10p9hz_psd": _trace_weighted("peak_10p9hz_psd"),
        "action_chatter_rms": math.sqrt(chatter_weighted_sq / max(total_steps, 1.0)),
        "est_lag_ms": _trace_weighted("est_lag_ms"),
        # Diagnostic context (extra keys, not part of the required core metrics)
        "peak_0p9hz_freq_hz": _trace_weighted("peak_0p9hz_freq_hz"),
        "peak_10p9hz_freq_hz": _trace_weighted("peak_10p9hz_freq_hz"),
        "total_hits": total_hits,
        "total_shots": total_shots,
        "total_time_s": total_time,
        "trace_samples": trace_weight,
        "cells": int(len(per_episode)),
        "episodes": int(episodes),
        "ep_sec": float(ep_sec),
        "num_envs": int(num_envs),
        "seed": int(seed),
    }
    return {
        "model": str(onnx_path),
        "device": str(dev),
        "trace_fs_hz": float(TRACE_FS_HZ),
        "trace_columns": list(TRACE_COLUMNS),
        "summary": summary,
        **summary,
        "per_episode": per_episode,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Offline Real2Sim 1 kHz frequency-domain & selection diagnostics for V3 ONNX models"
    )
    parser.add_argument("--onnx", required=True, help="Path to V3 ONNX model")
    parser.add_argument(
        "--robot_cfg",
        default=str(_SIM_ROOT / "configs" / "robot_config.yaml"),
        help="Robot configuration YAML",
    )
    parser.add_argument(
        "--train_cfg",
        default=str(_SIM_ROOT / "configs" / "train_config.yaml"),
        help="Training configuration YAML",
    )
    parser.add_argument("--episodes", type=int, default=1, help="Episodes per ego x target cell")
    parser.add_argument("--ep-sec", "--ep_sec", dest="ep_sec", type=float, default=3.0, help="Seconds per episode")
    parser.add_argument("--num_envs", type=int, default=8, help="Parallel envs per cell")
    parser.add_argument("--dist_range", nargs=2, type=float, default=(0.5, 8.0), help="Target distance range (m)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max_lag_ms", type=float, default=80.0, help="Max cross-correlation lag search (ms)")
    parser.add_argument("--out_json", default="", help="Optional path to write the JSON report")
    parser.add_argument("--verbose", action="store_true", help="Print per-episode progress to stderr")
    args = parser.parse_args(argv)

    with open(args.robot_cfg, encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(args.train_cfg, encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    report = evaluate_real2sim_diag(
        args.onnx,
        robot_cfg,
        train_cfg,
        episodes=args.episodes,
        ep_sec=args.ep_sec,
        num_envs=args.num_envs,
        device=args.device,
        seed=args.seed,
        dist_range=tuple(args.dist_range),
        max_lag_ms=args.max_lag_ms,
        verbose=args.verbose,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
