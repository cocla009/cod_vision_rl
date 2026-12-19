#!/usr/bin/env python3
"""Offline system identification for gimbal_sysid captures.

Reads tx_cmd.csv, rx_feedback.csv and meta.json from a capture directory,
fits delay / first-order / second-order (saturation + deadzone) closed-loop
models for Yaw and Pitch, extracts classical step metrics and sine-sweep Bode
points, and writes sysid_report.yaml into the capture directory.

Dependencies: numpy, scipy. Optional: matplotlib (only with --plot).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import (
    butter,
    csd,
    filtfilt,
    find_peaks,
    hilbert,
    lfilter,
    welch,
    windows,
)

DT = 0.001  # 1 ms uniform grid / simulation step
FS = 1.0 / DT
RAD2DEG = 180.0 / math.pi
DEG2RAD = math.pi / 180.0

STIMULUS_STAGES = {
    "static_baseline",
    "yaw_step_small",
    "yaw_step_large",
    "yaw_sine_sweep",
    "pitch_step_small",
    "pitch_step_large",
    "pitch_sine_sweep",
    "yaw_hf_chirp",
    "yaw_ringdown",
    "pitch_hf_chirp",
    "pitch_ringdown",
}

LOW_BAND_HZ = (0.5, 2.0)
NEAR_0P9_BAND_HZ = (0.7, 1.1)
RESONANCE_BAND_HZ = (6.0, 20.0)

SINE_SCHEDULE = {
    "yaw": [
        (0.5, 10.0, 4.0),
        (1.0, 10.0, 3.0),
        (1.5, 8.0, 3.0),
        (2.0, 7.0, 3.0),
        (2.5, 6.0, 2.5),
        (3.0, 5.0, 2.5),
    ],
    "pitch": [
        (0.5, 8.0, 4.0),
        (1.0, 8.0, 3.0),
        (2.0, 6.0, 3.0),
        (3.0, 4.0, 2.5),
    ],
}

TX_COLUMNS = [
    "t_tx_ns",
    "seq_tx",
    "stage_id",
    "stage_name",
    "axis",
    "control_active",
    "yaw_cmd_rad",
    "pitch_cmd_rad",
    "delta_yaw_cmd_rad",
    "delta_pitch_cmd_rad",
]
RX_COLUMNS = [
    "t_rx_ns",
    "seq_rx",
    "aim_enabled",
    "imu_valid",
    "yaw_imu_rad",
    "pitch_imu_rad",
    "raw_yaw_imu_rad",
    "raw_pitch_imu_rad",
    "chassis_pitch_tilt_rad",
    "gyro_x_rads",
    "gyro_y_rads",
    "gyro_z_rads",
    "yaw_enc_rad",
    "pitch_enc_rad",
]


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------
def finite_or_none(value):
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def wrap_deg(angle_deg: float) -> float:
    wrapped = math.fmod(angle_deg + 180.0, 360.0)
    if wrapped < 0.0:
        wrapped += 360.0
    return wrapped - 180.0


def load_csv(path: Path, required_columns):
    arr = np.genfromtxt(
        str(path), delimiter=",", names=True, dtype=None, encoding="utf-8"
    )
    if arr.dtype.names is None:
        raise RuntimeError(f"{path} has no CSV header")
    arr = np.atleast_1d(arr)
    names = set(arr.dtype.names)
    missing = [c for c in required_columns if c not in names]
    if missing:
        raise RuntimeError(f"{path} missing columns: {missing}")
    if arr.size == 0 or arr.dtype.names is None:
        return None
    return arr


def to_float_array(arr, name):
    return np.asarray(arr[name], dtype=np.float64)


def to_int_array(arr, name):
    return np.asarray(arr[name], dtype=np.int64)


def to_str_array(arr, name):
    return np.asarray(arr[name]).astype(str)


def contiguous_runs(mask: np.ndarray, min_len: int = 50):
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    padded = np.concatenate(([False], m, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    runs = []
    for s, e in zip(starts, ends):
        if int(e - s) >= min_len:
            runs.append((int(s), int(e)))
    return runs


def zoh_at(tx_t: np.ndarray, tx_val: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(tx_t, query_t, side="right") - 1
    idx = np.clip(idx, 0, len(tx_t) - 1)
    return tx_val[idx]


# -----------------------------------------------------------------------------
# Model simulation
# -----------------------------------------------------------------------------
def delayed_input(t: np.ndarray, u: np.ndarray, td: float) -> np.ndarray:
    if td <= 0.0:
        return u
    # Linear interpolation of the sampled command stream with zero pre-history.
    return np.interp(t - td, t, u, left=0.0)


def simulate_first_order(t, u, y0, tau, K, b, td, karr):
    ud = delayed_input(t, u, td)
    n = len(u)
    alpha = 1.0 - math.exp(-DT / tau)
    x = K * ud + b
    x_shift = np.empty(n, dtype=np.float64)
    x_shift[0] = 0.0
    if n > 1:
        x_shift[1:] = x[:-1]
    z = lfilter([alpha], [1.0, -(1.0 - alpha)], x_shift)
    y = z + y0 * np.power(1.0 - alpha, karr)
    return y


def simulate_second_order(t, u, y0, wn, zeta, vmax, dz, b_acc, td):
    ud = delayed_input(t, u, td).tolist()
    n = len(u)
    y = [0.0] * n
    y[0] = y0
    yk = y0
    v = 0.0
    wn2 = wn * wn
    damp = 2.0 * zeta * wn
    for k in range(n - 1):
        err = ud[k] - yk
        if err > dz:
            e = err - dz
        elif err < -dz:
            e = err + dz
        else:
            e = 0.0
        v += (wn2 * e - damp * v + b_acc) * DT
        if v > vmax:
            v = vmax
        elif v < -vmax:
            v = -vmax
        yk += v * DT
        y[k + 1] = yk
    return np.asarray(y, dtype=np.float64)


def prepare_segments(runs, u_grid, y_grid):
    segs = []
    for s, e in runs:
        u = np.asarray(u_grid[s:e], dtype=np.float64)
        y = np.asarray(y_grid[s:e], dtype=np.float64)
        if len(u) < 100:
            continue
        n = len(u)
        t = np.arange(n, dtype=np.float64) * DT
        segs.append(
            {
                "t": t,
                "u": u,
                "y": y,
                "y0": float(y[0]),
                "karr": np.arange(n, dtype=np.float64),
            }
        )
    return segs


def residual_quality(segs, residual_deg):
    y_meas = np.concatenate([s["y"] for s in segs]) * RAD2DEG
    res = np.asarray(residual_deg, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(res * res)))
    ss_res = float(np.dot(res, res))
    centered = y_meas - float(np.mean(y_meas))
    ss_tot = float(np.dot(centered, centered))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    return rmse, r2


def estimate_vmax(segs):
    slopes = []
    for seg in segs:
        y = seg["y"]
        if len(y) > 10:
            step = 5
            d = (y[step:] - y[:-step]) / (step * DT)
            slopes.append(np.abs(d))
    if not slopes:
        return 6.0
    all_slopes = np.concatenate(slopes)
    est = float(np.percentile(all_slopes, 99.5)) * 1.25
    return float(np.clip(est, 0.5, 30.0))


def fit_first_order(segs):
    if not segs:
        return None
    fallback_tau = 0.08

    def fun(params):
        tau, K, b, td = params
        parts = []
        for seg in segs:
            ysim = simulate_first_order(
                seg["t"], seg["u"], seg["y0"], tau, K, b, td, seg["karr"]
            )
            parts.append((ysim - seg["y"]) * RAD2DEG)
        return np.concatenate(parts)

    x0 = np.array([fallback_tau, 1.0, 0.0, 0.010])
    lb = np.array([0.003, 0.05, -0.35, 0.001])
    ub = np.array([5.0, 2.0, 0.35, 0.080])
    try:
        res = least_squares(
            fun, x0, bounds=(lb, ub), x_scale="jac", max_nfev=120,
            xtol=1e-7, ftol=1e-7, gtol=1e-7,
        )
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[WARN] first-order fit failed: {exc}", file=sys.stderr)
        return None
    if not np.all(np.isfinite(res.x)):
        return None
    res_deg = fun(res.x)
    rmse, r2 = residual_quality(segs, res_deg)
    tau, K, b, td = [float(v) for v in res.x]
    return {
        "params": {"tau": tau, "K": K, "b": b, "td": td},
        "report": {
            "tau_ms": tau * 1000.0,
            "dc_gain": K,
            "bias_deg": b * RAD2DEG,
            "pure_delay_ms": td * 1000.0,
            "rmse_deg": rmse,
            "r2": r2,
        },
    }


def fit_second_order(segs, first_order_result):
    if not segs:
        return None

    def fun(params):
        wn, zeta, vmax, dz, b_acc, td = params
        parts = []
        for seg in segs:
            ysim = simulate_second_order(
                seg["t"], seg["u"], seg["y0"], wn, zeta, vmax, dz, b_acc, td
            )
            parts.append((ysim - seg["y"]) * RAD2DEG)
        return np.concatenate(parts)

    tau0 = 0.08
    td0 = 0.010
    if first_order_result is not None:
        tau0 = max(0.005, float(first_order_result["params"]["tau"]))
        td0 = float(first_order_result["params"]["td"])
    wn0 = float(np.clip(1.5 / tau0, 1.5, 60.0))
    zeta0 = 0.85
    vmax0 = estimate_vmax(segs)
    dz0 = 0.0005
    bacc0 = 0.0
    td0 = float(np.clip(td0, 0.0015, 0.0790))

    lb = np.array([1.0, 0.05, 0.05, 0.0, -50.0, 0.001])
    ub = np.array([80.0, 3.0, 50.0, 0.08, 50.0, 0.080])
    x0 = np.clip(
        np.array([wn0, zeta0, vmax0, dz0, bacc0, td0]), lb + 1e-9, ub - 1e-9
    )

    best = None
    try:
        res = least_squares(
            fun, x0, bounds=(lb, ub), x_scale="jac", max_nfev=300,
            xtol=1e-6, ftol=1e-6, gtol=1e-6,
        )
        if np.all(np.isfinite(res.x)):
            res_deg = fun(res.x)
            rmse, r2 = residual_quality(segs, res_deg)
            best = (res.x, rmse, r2)
            # One extra restart if the fit is not convincing.
            if not (math.isfinite(r2) and r2 > 0.98):
                x1 = x0.copy()
                x1[0] = float(np.clip(2.5 * wn0, lb[0] + 1e-6, ub[0] - 1e-6))
                x1[1] = 0.6
                x1[4] = 0.0
                res2 = least_squares(
                    fun, x1, bounds=(lb, ub), x_scale="jac", max_nfev=300,
                    xtol=1e-6, ftol=1e-6, gtol=1e-6,
                )
                if np.all(np.isfinite(res2.x)):
                    res2_deg = fun(res2.x)
                    rmse2, r22 = residual_quality(segs, res2_deg)
                    if math.isfinite(r22) and (
                        not math.isfinite(r2) or r22 > r2
                    ):
                        best = (res2.x, rmse2, r22)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[WARN] second-order fit failed: {exc}", file=sys.stderr)
        return None
    if best is None:
        return None

    x, rmse, r2 = best
    wn, zeta, vmax, dz, b_acc, td = [float(v) for v in x]
    bias_deg = (b_acc / (wn * wn)) * RAD2DEG if wn > 1e-9 else 0.0
    return {
        "params": {
            "wn": wn,
            "zeta": zeta,
            "vmax": vmax,
            "dz": dz,
            "b_acc": b_acc,
            "td": td,
        },
        "report": {
            "wn_rad_s": wn,
            "zeta": zeta,
            "v_max_rad_s": vmax,
            "deadzone_deg": dz * RAD2DEG,
            "bias_deg": bias_deg,
            "bias_acc_rad_s2": b_acc,
            "pure_delay_ms": td * 1000.0,
            "rmse_deg": rmse,
            "r2": r2,
        },
    }


def replay_model_metrics(segs, model):
    """Replay a fitted model on segments, returning rmse/r2 in degrees."""
    if not segs or model is None:
        return None
    kind = model["kind"]
    p = model["params"]
    res_parts = []
    for seg in segs:
        if kind == "first_order":
            ysim = simulate_first_order(
                seg["t"], seg["u"], seg["y0"], p["tau"], p["K"], p["b"],
                p["td"], seg["karr"],
            )
        else:
            ysim = simulate_second_order(
                seg["t"], seg["u"], seg["y0"], p["wn"], p["zeta"], p["vmax"],
                p["dz"], p["b_acc"], p["td"],
            )
        res_parts.append((ysim - seg["y"]) * RAD2DEG)
    rmse, r2 = residual_quality(segs, np.concatenate(res_parts))
    return {"rmse_deg": rmse, "r2": r2}


# -----------------------------------------------------------------------------
# Step metrics
# -----------------------------------------------------------------------------
def _crossing_time(resp, target):
    """Interpolated first time a signed response >= target (returns seconds)."""
    if len(resp) <= 1:
        return float("nan")
    if resp[0] >= target:
        return 0.0
    idx = np.where(resp[1:] >= target)[0]
    if idx.size == 0:
        return float("nan")
    j = int(idx[0]) + 1
    prev = float(resp[j - 1])
    cur = float(resp[j])
    denom = cur - prev
    frac = 0.0 if abs(denom) < 1e-15 else (target - prev) / denom
    frac = float(np.clip(frac, 0.0, 1.0))
    return (j - 1 + frac) * DT


def compute_step_metrics_for_runs(runs, u_grid, y_grid):
    edges = []
    for s, e in runs:
        u = np.asarray(u_grid[s:e], dtype=np.float64)
        y = np.asarray(y_grid[s:e], dtype=np.float64)
        n = len(u)
        if n < 100:
            continue
        diff = np.abs(np.diff(u))
        change_idx = np.where(diff > 0.5 * DEG2RAD)[0] + 1
        edge_indices = []
        for k in change_idx:
            k = int(k)
            if edge_indices and k - edge_indices[-1] <= 5:
                continue
            edge_indices.append(k)
        for ei, k in enumerate(edge_indices):
            next_k = edge_indices[ei + 1] if ei + 1 < len(edge_indices) else n
            hold_len = next_k - k
            if hold_len < 400:  # need >= 0.4 s hold
                continue
            u_before = float(np.median(u[max(0, k - 5):k]))
            u_after = float(np.median(u[k:min(n, k + 5)]))
            du_cmd = u_after - u_before
            if abs(du_cmd) < 1.0 * DEG2RAD:
                continue
            base_win = max(0, k - 120)
            if k - base_win < 20:
                continue
            y_base = float(np.mean(y[base_win:k]))
            steady_len = min(300, max(50, hold_len // 4))
            y_final = float(np.mean(y[next_k - steady_len:next_k]))
            y_change = y_final - y_base
            if abs(y_change) < 0.2 * DEG2RAD:
                continue
            sign = 1.0 if y_change > 0.0 else -1.0
            amp = abs(y_change)
            # Onset pure delay: 5% threshold.
            signed_resp = (y[k:next_k] - y_base) * sign
            j_onset = np.where(signed_resp >= 0.05 * amp)[0]
            delay_ms = float(j_onset[0]) * DT * 1000.0 if j_onset.size else float("nan")
            t10 = _crossing_time(signed_resp, 0.10 * amp)
            t90 = _crossing_time(signed_resp, 0.90 * amp)
            rise_ms = (t90 - t10) * 1000.0 if (
                math.isfinite(t10) and math.isfinite(t90)
            ) else float("nan")
            peak = float(np.max((y[k:next_k] - y_base) * sign))
            overshoot = max(0.0, (peak - amp) / amp * 100.0)
            residual = np.abs(y[k:next_k] - y_final)
            outside = np.where(residual > 0.02 * amp)[0]
            if outside.size:
                settle_ms = (int(outside[-1]) + 1) * DT * 1000.0
            else:
                settle_ms = 0.0
            steady_err_deg = (u_after - y_final) * RAD2DEG
            gain = (
                y_change / du_cmd
                if abs(u_after) > 1.0 * DEG2RAD
                else float("nan")
            )
            edges.append(
                {
                    "delay_ms": delay_ms,
                    "rise_ms": rise_ms,
                    "overshoot_pct": overshoot,
                    "settle_ms": settle_ms,
                    "steady_err_deg": steady_err_deg,
                    "cmd_target_deg": u_after * RAD2DEG,
                    "gain": gain,
                }
            )
    return edges


def aggregate_edges(edges):
    if not edges:
        return None
    def mean_of(key):
        vals = [e[key] for e in edges if math.isfinite(e[key])]
        return float(np.mean(vals)) if vals else None

    return {
        "pure_delay_ms": mean_of("delay_ms"),
        "rise_time_ms": mean_of("rise_ms"),
        "overshoot_pct": mean_of("overshoot_pct"),
        "settling_time_ms": mean_of("settle_ms"),
        "steady_err_deg": mean_of("steady_err_deg"),
        "edges": len(edges),
    }


def compute_asymmetry(edges):
    up_errs = []
    down_errs = []
    up_gains = []
    down_gains = []
    for e in edges:
        target = e["cmd_target_deg"]
        if target > 1.0:
            up_errs.append(e["steady_err_deg"])
            if math.isfinite(e["gain"]):
                up_gains.append(e["gain"])
        elif target < -1.0:
            down_errs.append(e["steady_err_deg"])
            if math.isfinite(e["gain"]):
                down_gains.append(e["gain"])
        # target ~ 0 (return-to-center edges) are not up/down holds
    if not up_errs and not down_errs:
        return None
    up = float(np.mean(up_errs)) if up_errs else None
    down = float(np.mean(down_errs)) if down_errs else None
    diff = (up - down) if (up is not None and down is not None) else None
    result = {
        "up_steady_err_deg": up,
        "down_steady_err_deg": down,
        "diff_deg": diff,
        "up_gain": float(np.mean(up_gains)) if up_gains else None,
        "down_gain": float(np.mean(down_gains)) if down_gains else None,
    }
    return result


# -----------------------------------------------------------------------------
# Static baseline metrics
# -----------------------------------------------------------------------------
def compute_static_baseline(
    axis,
    tx_t,
    tx_stage,
    tx_control,
    tx_delta_yaw,
    tx_delta_pitch,
    rx_t,
    rx_delta_yaw,
    rx_delta_pitch,
    rx_gyro,
):
    mask_tx = np.isin(tx_stage, ["static_baseline"]) & (tx_control != 0)
    idx = np.where(mask_tx)[0]
    if idx.size < 5:
        return None
    # tx_t passed as relative seconds already
    t_start = float(tx_t[idx[0]])
    t_end = float(tx_t[idx[-1]]) + 0.01
    rx_mask = (rx_t >= t_start) & (rx_t <= t_end)
    if int(np.sum(rx_mask)) < 10:
        return None
    q_t = rx_t[rx_mask]
    if axis == "yaw":
        meas = rx_delta_yaw[rx_mask]
        cmd_tx = tx_delta_yaw
        gyro_vals = rx_gyro["gyro_z"][rx_mask]
        gyro_name = "gyro_z_noise_std_rads"
    else:
        meas = rx_delta_pitch[rx_mask]
        cmd_tx = tx_delta_pitch
        gyro_vals = rx_gyro["gyro_y"][rx_mask]
        gyro_name = "gyro_y_noise_std_rads"
    cmd = zoh_at(tx_t, cmd_tx, q_t)
    steady_err = float(np.mean(cmd - meas)) * RAD2DEG
    jitter_pp = float(np.ptp(meas)) * RAD2DEG
    gyro_std = (
        float(np.std(gyro_vals, ddof=1)) if len(gyro_vals) > 1 else 0.0
    )
    return {
        gyro_name: gyro_std,
        "jitter_pp_deg": jitter_pp,
        "steady_err_deg": steady_err,
        "samples": int(np.sum(rx_mask)),
    }


# -----------------------------------------------------------------------------
# Sine sweep analysis
# -----------------------------------------------------------------------------
def fit_sinusoid(t, y, freq_hz):
    w = 2.0 * math.pi * freq_hz
    X = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
    amp = math.hypot(a, b)
    phase = math.atan2(b, a)  # a sin + b cos = amp * sin(wt + phase)
    return amp, phase, c


def analyze_sine_sweep(axis, t_grid, u_grid, y_grid, stage_mask):
    runs = contiguous_runs(stage_mask, min_len=100)
    if not runs:
        return []
    out = []
    schedule = SINE_SCHEDULE[axis]
    # Use the first sine stage run; schedule durations sum to stage duration.
    rs, re = runs[0]
    stage_t0 = float(t_grid[rs])
    stage_t_end = float(t_grid[re - 1])
    cum = 0.0
    for freq_hz, _amp_deg, dur_s in schedule:
        seg_start = stage_t0 + cum
        seg_end = seg_start + dur_s
        cum += dur_s
        if seg_end > stage_t_end + 0.05:
            break
        skip_s = 0.5
        t_from = seg_start + skip_s
        t_to = seg_end - 0.001
        i0 = int(np.searchsorted(t_grid, t_from, side="left"))
        i1 = int(np.searchsorted(t_grid, t_to, side="right"))
        i0 = max(i0, rs)
        i1 = min(i1, re)
        if i1 - i0 < 150:
            continue
        t_loc = t_grid[i0:i1] - seg_start
        u = np.asarray(u_grid[i0:i1], dtype=np.float64)
        y = np.asarray(y_grid[i0:i1], dtype=np.float64)
        A_u, phi_u, _ = fit_sinusoid(t_loc, u, freq_hz)
        A_y, phi_y, _ = fit_sinusoid(t_loc, y, freq_hz)
        if A_u < 1e-7:
            continue
        gain = A_y / A_u
        lag_deg = wrap_deg(math.degrees(phi_u - phi_y))
        lag_ms = lag_deg / (360.0 * freq_hz) * 1000.0
        out.append(
            {
                "freq_hz": float(freq_hz),
                "gain": float(gain),
                "phase_lag_deg": float(lag_deg),
                "lag_ms": float(lag_ms),
            }
        )
    return out


# -----------------------------------------------------------------------------
# High-frequency modal analysis (PSD / FRF / coherence / damping)
# -----------------------------------------------------------------------------
def _trapz(y, x):
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if y.size < 2 or x.size != y.size:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _band_peak(freqs, values, f_lo, f_hi):
    if freqs is None or values is None:
        return None, None
    freqs = np.asarray(freqs, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    mask = (freqs >= f_lo) & (freqs <= f_hi) & np.isfinite(values)
    if not np.any(mask):
        return None, None
    idx = np.where(mask)[0]
    j = idx[int(np.argmax(values[idx]))]
    return float(freqs[j]), float(values[j])


def _band_summary(freqs, psd, f_lo, f_hi):
    if freqs is None or psd is None:
        return None
    freqs = np.asarray(freqs, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    f_peak, peak_val = _band_peak(freqs, psd, f_lo, f_hi)
    mask = (freqs >= f_lo) & (freqs <= f_hi) & np.isfinite(psd)
    energy = _trapz(psd[mask], freqs[mask]) if int(np.sum(mask)) >= 2 else 0.0
    return {
        "f_min_hz": float(f_lo),
        "f_max_hz": float(f_hi),
        "f_peak_hz": finite_or_none(f_peak),
        "peak_psd_deg2_hz": finite_or_none(peak_val),
        "band_energy_deg2": finite_or_none(energy),
    }


def _welch_psd(sig, fs=FS, nperseg_target=4096):
    sig = np.asarray(sig, dtype=np.float64)
    n = sig.size
    if n < 16:
        return None, None
    nperseg = int(min(n, nperseg_target))
    nperseg = max(8, nperseg)
    noverlap = nperseg // 2
    f, p = welch(
        sig, fs=fs, nperseg=nperseg, noverlap=noverlap,
        detrend="constant", scaling="density",
    )
    return f, p


def _fft_frf(u, y, fs=FS):
    """Full-record FFT spectral-division FRF H = Y/U for a swept chirp."""
    u = np.asarray(u, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = int(min(u.size, y.size))
    if n < 64:
        return None, None
    u = u[:n]
    y = y[:n]
    win = windows.tukey(n, alpha=0.1)
    U = np.fft.rfft(u * win)
    Y = np.fft.rfft(y * win)
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    pxx = np.abs(U) ** 2
    eps = max(float(np.max(pxx)) * 1e-12, 1e-30)
    H = (Y * np.conj(U)) / (pxx + eps)
    return f, H


def _welch_coherence(u, y, fs=FS):
    n = int(min(len(u), len(y)))
    if n < 64:
        return None, None
    u = np.asarray(u[:n], dtype=np.float64)
    y = np.asarray(y[:n], dtype=np.float64)
    nperseg = int(min(n, 2048))
    if nperseg < 32:
        return None, None
    noverlap = nperseg // 2
    f, pxx = welch(
        u, fs=fs, nperseg=nperseg, noverlap=noverlap,
        detrend="constant", scaling="density",
    )
    _, pyy = welch(
        y, fs=fs, nperseg=nperseg, noverlap=noverlap,
        detrend="constant", scaling="density",
    )
    _, pxy = csd(
        u, y, fs=fs, nperseg=nperseg, noverlap=noverlap,
        detrend="constant", scaling="density",
    )
    denom = pxx * pyy
    coh = np.zeros_like(f)
    ok = denom > 1e-30
    coh[ok] = (np.abs(pxy[ok]) ** 2) / denom[ok]
    return f, np.clip(coh, 0.0, 1.0)


def _damping_half_power(freqs, mag, f_lo, f_hi):
    """Estimate zeta from the -3 dB half-power bandwidth around a peak."""
    if freqs is None or mag is None:
        return None, None
    freqs = np.asarray(freqs, dtype=np.float64)
    mag = np.asarray(mag, dtype=np.float64)
    mask = (freqs >= f_lo) & (freqs <= f_hi) & np.isfinite(mag)
    idx = np.where(mask)[0]
    if idx.size < 3:
        return None, None
    f_peak, peak_val = _band_peak(freqs, mag, f_lo, f_hi)
    if f_peak is None or not (peak_val > 0.0):
        return f_peak, None
    j_peak = int(idx[int(np.argmax(mag[idx]))])
    target = peak_val / math.sqrt(2.0)
    f_lo_cross = None
    j = j_peak
    while j > int(idx[0]):
        if mag[j - 1] <= target:
            denom = mag[j] - mag[j - 1]
            t = 0.0 if abs(denom) < 1e-15 else (target - mag[j - 1]) / denom
            t = float(np.clip(t, 0.0, 1.0))
            f_lo_cross = freqs[j - 1] + t * (freqs[j] - freqs[j - 1])
            break
        j -= 1
    f_hi_cross = None
    j = j_peak
    while j < int(idx[-1]):
        if mag[j + 1] <= target:
            denom = mag[j + 1] - mag[j]
            t = 0.0 if abs(denom) < 1e-15 else (target - mag[j]) / denom
            t = float(np.clip(t, 0.0, 1.0))
            f_hi_cross = freqs[j] + t * (freqs[j + 1] - freqs[j])
            break
        j += 1
    if f_lo_cross is None or f_hi_cross is None:
        return f_peak, None
    bw = f_hi_cross - f_lo_cross
    if bw <= 0.0 or f_peak <= 0.0:
        return f_peak, None
    return f_peak, float(bw / (2.0 * f_peak))


def _analyze_ringdown(y_rad, fs=FS):
    """Analyze a stationary ringdown hold: PSD peak + decay-based damping."""
    y = np.asarray(y_rad, dtype=np.float64)
    n = int(y.size)
    if n < 100:
        return None
    t = np.arange(n, dtype=np.float64) / fs
    y = y - float(np.mean(y))
    try:
        trend = np.polyfit(t, y, 1)
        y = y - (trend[0] * t + trend[1])
    except Exception:
        pass
    f_psd, p_psd = _welch_psd(y, fs)
    if f_psd is None:
        return None
    p_deg2 = p_psd * (RAD2DEG ** 2)
    f_peak, peak_psd = _band_peak(
        f_psd, p_deg2, RESONANCE_BAND_HZ[0], RESONANCE_BAND_HZ[1]
    )
    out = {
        "samples": n,
        "duration_s": float(n * DT),
        "f_peak_hz": finite_or_none(f_peak),
        "peak_psd_deg2_hz": finite_or_none(peak_psd),
        "damping_ratio": None,
    }
    if f_peak is None:
        return out

    lo = max(0.5, 0.5 * f_peak)
    hi = min(0.45 * fs, 1.5 * f_peak)
    yf = y
    if hi > lo:
        try:
            b, a = butter(2, [lo, hi], btype="bandpass", fs=fs)
            yf = filtfilt(b, a, y)
        except Exception:
            yf = y
    damping = None
    try:
        peaks, _ = find_peaks(
            yf, distance=max(1, int(0.5 * fs / max(f_peak, 0.1)))
        )
        if peaks.size >= 2:
            amps = np.abs(yf[peaks])
            t_pk = peaks.astype(np.float64) / fs
            keep = amps > 0.02 * float(np.max(amps))
            amps = amps[keep][:20]
            t_pk = t_pk[keep][:20]
            if amps.size >= 2:
                slope = float(np.polyfit(t_pk, np.log(amps), 1)[0])
                lam = -slope
                if lam > 0.0:
                    wd = 2.0 * math.pi * f_peak
                    damping = float(lam / math.sqrt(wd * wd + lam * lam))
        if damping is None:
            env = np.abs(hilbert(yf))
            max_env = float(np.max(env))
            if max_env > 0.0:
                idx = np.where(env > 0.05 * max_env)[0]
                if idx.size >= 10:
                    slope = float(
                        np.polyfit(
                            idx.astype(np.float64) / fs, np.log(env[idx]), 1
                        )[0]
                    )
                    lam = -slope
                    if lam > 0.0:
                        wd = 2.0 * math.pi * f_peak
                        damping = float(lam / math.sqrt(wd * wd + lam * lam))
    except Exception:
        damping = None
    out["damping_ratio"] = finite_or_none(damping)
    return out


def analyze_modal_axis(
    axis, cmd_grid, meas_grid, stage_grid, axis_grid, valid_grid,
    chirp_band_hz=(3.0, 22.0),
):
    """Welch PSD + FFT FRF/coherence modal diagnostics for one axis.

    Returns None when the capture contains no *_hf_chirp / *_ringdown stage for
    this axis, preserving backward compatibility for legacy captures.
    """
    stage_lower = np.char.lower(np.asarray(stage_grid).astype(str))
    axis_lower = np.char.lower(np.asarray(axis_grid).astype(str))
    axis_tag = axis.lower()
    axis_match = (axis_lower == axis_tag) | np.char.startswith(
        stage_lower, axis_tag + "_"
    )
    chirp_mask = (
        valid_grid
        & axis_match
        & np.char.endswith(stage_lower, "_hf_chirp")
    )
    ring_mask = (
        valid_grid
        & axis_match
        & np.char.endswith(stage_lower, "_ringdown")
    )
    chirp_runs = contiguous_runs(chirp_mask, min_len=100)
    ring_runs = contiguous_runs(ring_mask, min_len=100)
    if not chirp_runs and not ring_runs:
        return None

    result = {"fs_hz": float(FS), "grid_dt_s": float(DT)}

    # Welch PSD of the 1 kHz feedback signal over the HF segments.
    hf_idx = np.where(chirp_mask | ring_mask)[0]
    psd_f = None
    psd_p = None
    if hf_idx.size >= 32:
        y_hf_deg = np.asarray(meas_grid[hf_idx], dtype=np.float64) * RAD2DEG
        psd_f, psd_p = _welch_psd(y_hf_deg, FS)

    low_band = _band_summary(psd_f, psd_p, LOW_BAND_HZ[0], LOW_BAND_HZ[1])
    if low_band is not None:
        near = _band_summary(
            psd_f, psd_p, NEAR_0P9_BAND_HZ[0], NEAR_0P9_BAND_HZ[1]
        )
        if near is not None:
            low_band["near_0p9hz_band_hz"] = [
                NEAR_0P9_BAND_HZ[0],
                NEAR_0P9_BAND_HZ[1],
            ]
            low_band["near_0p9hz_peak_freq_hz"] = near["f_peak_hz"]
            low_band["near_0p9hz_peak_psd_deg2_hz"] = near["peak_psd_deg2_hz"]
            low_band["near_0p9hz_band_energy_deg2"] = near["band_energy_deg2"]
        if psd_f is not None and psd_p is not None:
            low_band["psd_at_0p9hz_deg2_hz"] = finite_or_none(
                float(np.interp(0.9, psd_f, psd_p))
            )

    # FRF / coherence from the longest chirp segment.
    frf_f = None
    frf_mag = None
    coh_f = None
    coh = None
    f_peak_res = None
    peak_gain = None
    peak_gain_db = None
    peak_psd_res = None
    coherence_at_peak = None
    coherence_mean = None
    damping_frf = None
    damping_psd = None
    source = None
    frf_bode = []
    chirp_samples = 0
    chirp_duration_s = 0.0
    if chirp_runs:
        cs, ce = max(chirp_runs, key=lambda r: r[1] - r[0])
        chirp_samples = int(ce - cs)
        chirp_duration_s = float(chirp_samples * DT)
        u_seg = np.asarray(cmd_grid[cs:ce], dtype=np.float64)
        y_seg = np.asarray(meas_grid[cs:ce], dtype=np.float64)
        frf_f, H = _fft_frf(u_seg, y_seg, FS)
        if frf_f is not None:
            frf_mag = np.abs(H)
            f_peak_res, peak_gain = _band_peak(
                frf_f, frf_mag,
                RESONANCE_BAND_HZ[0], RESONANCE_BAND_HZ[1],
            )
            _, damping_frf = _damping_half_power(
                frf_f, frf_mag,
                RESONANCE_BAND_HZ[0], RESONANCE_BAND_HZ[1],
            )
            if peak_gain is not None and peak_gain > 0.0:
                peak_gain_db = 20.0 * math.log10(max(peak_gain, 1e-12))
            coh_f, coh = _welch_coherence(u_seg, y_seg, FS)
            if coh_f is not None and f_peak_res is not None:
                coherence_at_peak = float(
                    np.interp(f_peak_res, coh_f, coh)
                )
                band = (
                    (coh_f >= RESONANCE_BAND_HZ[0])
                    & (coh_f <= RESONANCE_BAND_HZ[1])
                )
                if np.any(band):
                    coherence_mean = float(np.mean(coh[band]))
            if psd_f is not None and psd_p is not None and f_peak_res is not None:
                peak_psd_res = float(np.interp(f_peak_res, psd_f, psd_p))
            source = "frf"
            bode_lo = max(0.5, float(chirp_band_hz[0]))
            bode_hi = min(float(chirp_band_hz[1]), float(frf_f[-1]))
            band = (frf_f >= bode_lo) & (frf_f <= bode_hi)
            idx = np.where(band)[0]
            if idx.size > 0:
                stride = max(1, int(math.ceil(idx.size / 80.0)))
                for j in idx[::stride]:
                    fv = float(frf_f[j])
                    gv = float(frf_mag[j])
                    entry = {
                        "freq_hz": fv,
                        "gain": finite_or_none(gv),
                        "gain_db": finite_or_none(
                            20.0 * math.log10(gv) if gv > 0.0 else None
                        ),
                    }
                    if coh_f is not None and coh is not None:
                        entry["coherence"] = finite_or_none(
                            float(np.interp(fv, coh_f, coh))
                        )
                    frf_bode.append(entry)

    # Fallback when no usable chirp FRF exists: use PSD peak and half-power
    # bandwidth on sqrt(PSD).
    if f_peak_res is None and psd_f is not None and psd_p is not None:
        f_peak_res, peak_psd_res = _band_peak(
            psd_f, psd_p, RESONANCE_BAND_HZ[0], RESONANCE_BAND_HZ[1]
        )
        _, damping_psd = _damping_half_power(
            psd_f, np.sqrt(np.maximum(psd_p, 0.0)),
            RESONANCE_BAND_HZ[0], RESONANCE_BAND_HZ[1],
        )
        source = "psd"

    # Ringdown decay analysis.
    ring_meta = {
        "detected": bool(ring_runs),
        "segments": int(len(ring_runs)),
        "samples": 0,
        "duration_s": 0.0,
        "f_peak_hz": None,
        "peak_psd_deg2_hz": None,
        "damping_ratio": None,
    }
    damping_ringdown = None
    if ring_runs:
        rs, re_ = max(ring_runs, key=lambda r: r[1] - r[0])
        rd = _analyze_ringdown(meas_grid[rs:re_], FS)
        if rd is not None:
            damping_ringdown = finite_or_none(rd.get("damping_ratio"))
            ring_meta.update({
                "samples": rd["samples"],
                "duration_s": rd["duration_s"],
                "f_peak_hz": rd["f_peak_hz"],
                "peak_psd_deg2_hz": rd["peak_psd_deg2_hz"],
                "damping_ratio": damping_ringdown,
            })

    damping_primary = None
    for cand in (damping_frf, damping_ringdown, damping_psd):
        if cand is not None and math.isfinite(cand):
            damping_primary = float(cand)
            break

    chirp_meta = {
        "detected": bool(chirp_runs),
        "segments": int(len(chirp_runs)),
        "samples": chirp_samples,
        "duration_s": chirp_duration_s,
        "coherence_at_peak": finite_or_none(coherence_at_peak),
        "coherence_mean_6_20hz": finite_or_none(coherence_mean),
    }
    resonance = {
        "f_min_hz": float(RESONANCE_BAND_HZ[0]),
        "f_max_hz": float(RESONANCE_BAND_HZ[1]),
        "f_peak_hz": finite_or_none(f_peak_res),
        "peak_gain": finite_or_none(peak_gain),
        "peak_gain_db": finite_or_none(peak_gain_db),
        "peak_psd_deg2_hz": finite_or_none(peak_psd_res),
        "damping_ratio": finite_or_none(damping_primary),
        "damping_ratio_frf": finite_or_none(
            damping_frf if source == "frf" else None
        ),
        "damping_ratio_ringdown": finite_or_none(damping_ringdown),
        "damping_ratio_psd": finite_or_none(
            damping_psd if source == "psd" else None
        ),
        "coherence_at_peak": finite_or_none(coherence_at_peak),
        "coherence_mean_6_20hz": finite_or_none(coherence_mean),
        "source": source,
    }

    result.update({
        "hf_chirp": chirp_meta,
        "ringdown": ring_meta,
        "low_freq_band": low_band,
        "resonance_band": resonance,
        "frf_bode": frf_bode,
    })
    return result


# -----------------------------------------------------------------------------
# YAML writer (no PyYAML dependency)
# -----------------------------------------------------------------------------
def format_yaml_scalar(value):
    if value is None:
        return "null"
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            return "null"
        s = format(fv, ".9g")
        if "e" in s or "E" in s:
            mant, exp = s.lower().split("e")
            if "." not in mant:
                mant += ".0"
            s = mant + "e" + exp
        elif "." not in s:
            s += ".0"
        return s
    return json.dumps(str(value), ensure_ascii=False)


def _is_scalar(v):
    return not isinstance(v, (dict, list))


def to_yaml_lines(obj, indent=0):
    sp = "  " * indent
    lines = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                if not v:
                    lines.append(f"{sp}{k}: {{}}")
                else:
                    lines.append(f"{sp}{k}:")
                    lines.extend(to_yaml_lines(v, indent + 1))
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{sp}{k}: []")
                elif all(_is_scalar(x) for x in v):
                    inner = ", ".join(format_yaml_scalar(x) for x in v)
                    lines.append(f"{sp}{k}: [{inner}]")
                elif all(
                    isinstance(x, dict) and all(_is_scalar(xx) for xx in x.values())
                    for x in v
                ):
                    lines.append(f"{sp}{k}:")
                    for item in v:
                        inner = ", ".join(
                            f"{kk}: {format_yaml_scalar(vv)}" for kk, vv in item.items()
                        )
                        lines.append(f"{sp}  - {{{inner}}}")
                else:
                    lines.append(f"{sp}{k}:")
                    lines.extend(to_yaml_lines(v, indent + 1))
            else:
                lines.append(f"{sp}{k}: {format_yaml_scalar(v)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                if all(_is_scalar(vv) for vv in item.values()):
                    inner = ", ".join(
                        f"{kk}: {format_yaml_scalar(vv)}" for kk, vv in item.items()
                    )
                    lines.append(f"{sp}- {{{inner}}}")
                else:
                    lines.append(f"{sp}-")
                    lines.extend(to_yaml_lines(item, indent + 1))
            elif isinstance(item, list):
                if all(_is_scalar(x) for x in item):
                    inner = ", ".join(format_yaml_scalar(x) for x in item)
                    lines.append(f"{sp}- [{inner}]")
                else:
                    lines.append(f"{sp}-")
                    lines.extend(to_yaml_lines(item, indent + 1))
            else:
                lines.append(f"{sp}- {format_yaml_scalar(item)}")
    else:
        lines.append(f"{sp}{format_yaml_scalar(obj)}")
    return lines


def dump_yaml(obj):
    return "\n".join(to_yaml_lines(obj)) + "\n"


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def simulate_segments_with_model(segs, model):
    if model is None:
        return None
    kind = model["kind"]
    p = model["params"]
    ys = []
    for seg in segs:
        if kind == "first_order":
            ysim = simulate_first_order(
                seg["t"], seg["u"], seg["y0"], p["tau"], p["K"], p["b"],
                p["td"], seg["karr"],
            )
        else:
            ysim = simulate_second_order(
                seg["t"], seg["u"], seg["y0"], p["wn"], p["zeta"], p["vmax"],
                p["dz"], p["b_acc"], p["td"],
            )
        ys.append(ysim)
    return ys


def make_plots(input_dir: Path, cache: dict, models: dict):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[WARN] matplotlib unavailable, skipping plots: {exc}", file=sys.stderr)
        return
    plot_dir = input_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    for axis in ("yaw", "pitch"):
        # Step plot: prefer the large-step stage, else any step run.
        runs = cache[axis]["step_large_runs"] or cache[axis]["step_runs"]
        if runs and models.get(axis) is not None:
            s, e = max(runs, key=lambda r: r[1] - r[0])
            t = cache[axis]["t_grid"][s:e] - cache[axis]["t_grid"][s]
            u = cache[axis]["u_grid"][s:e] * RAD2DEG
            y = cache[axis]["y_grid"][s:e] * RAD2DEG
            segs = prepare_segments([(0, e - s)], cache[axis]["u_grid"][s:e],
                                    cache[axis]["y_grid"][s:e])
            sims = simulate_segments_with_model(segs, models[axis])
            ysim = sims[0] * RAD2DEG if sims else None
            fig, ax = plt.subplots(figsize=(11, 4.5))
            ax.plot(t, u, "--", color="#888888", lw=1.0, label="command")
            ax.plot(t, y, color="#1f77b4", lw=1.2, label="measured")
            if ysim is not None:
                ax.plot(t, ysim, color="#d62728", lw=1.1, label="model")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Delta angle (deg)")
            ax.set_title(f"{axis.capitalize()} step response: measured vs fitted model")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")
            fig.tight_layout()
            fig.savefig(plot_dir / f"{axis}_step_fit.png", dpi=130)
            plt.close(fig)
        # Sine plot
        runs = cache[axis]["sine_runs"]
        if runs and cache[axis]["sine_bode"]:
            s, e = runs[0]
            t = cache[axis]["t_grid"][s:e] - cache[axis]["t_grid"][s]
            u = cache[axis]["u_grid"][s:e] * RAD2DEG
            y = cache[axis]["y_grid"][s:e] * RAD2DEG
            fig, ax = plt.subplots(figsize=(11, 4.5))
            ax.plot(t, u, "--", color="#888888", lw=1.0, label="command")
            ax.plot(t, y, color="#1f77b4", lw=1.0, label="measured")
            model = models.get(axis)
            if model is not None:
                segs = prepare_segments([(0, e - s)], cache[axis]["u_grid"][s:e],
                                        cache[axis]["y_grid"][s:e])
                sims = simulate_segments_with_model(segs, model)
                if sims:
                    ax.plot(t, sims[0] * RAD2DEG, color="#d62728", lw=1.0,
                            label="model")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Delta angle (deg)")
            ax.set_title(f"{axis.capitalize()} sine sweep: measured vs fitted model")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")
            fig.tight_layout()
            fig.savefig(plot_dir / f"{axis}_sine_fit.png", dpi=130)
            plt.close(fig)
    print(f"[INFO] plots saved to {plot_dir}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Fit gimbal closed-loop dynamics from gimbal_sysid capture"
    )
    parser.add_argument("--input", required=True, help="capture directory")
    parser.add_argument("--plot", action="store_true", help="save fit plots")
    args = parser.parse_args()

    input_dir = Path(args.input)
    meta_path = input_dir / "meta.json"
    tx_path = input_dir / "tx_cmd.csv"
    rx_path = input_dir / "rx_feedback.csv"
    for p in (meta_path, tx_path, rx_path):
        if not p.exists():
            print(f"[ERROR] missing file: {p}", file=sys.stderr)
            return 1
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    try:
        tx = load_csv(tx_path, TX_COLUMNS)
        rx = load_csv(rx_path, RX_COLUMNS)
    except Exception as exc:
        print(f"[ERROR] failed to read CSV: {exc}", file=sys.stderr)
        return 1
    if tx is None or rx is None:
        print("[ERROR] empty tx_cmd.csv or rx_feedback.csv", file=sys.stderr)
        return 1

    tx_t_ns = to_int_array(tx, "t_tx_ns")
    rx_t_ns = to_int_array(rx, "t_rx_ns")
    if tx_t_ns.size == 0 or rx_t_ns.size == 0:
        print("[ERROR] no samples in tx/rx CSV", file=sys.stderr)
        return 1
    # Ensure chronological order.
    if tx_t_ns.size > 1 and np.any(np.diff(tx_t_ns) < 0):
        order = np.argsort(tx_t_ns, kind="stable")
        tx = tx[order]
        tx_t_ns = tx_t_ns[order]
    if rx_t_ns.size > 1 and np.any(np.diff(rx_t_ns) < 0):
        order = np.argsort(rx_t_ns, kind="stable")
        rx = rx[order]
        rx_t_ns = rx_t_ns[order]

    t0_ns = int(tx_t_ns[0])
    tx_t = (tx_t_ns - t0_ns) / 1e9
    rx_t = (rx_t_ns - t0_ns) / 1e9

    tx_stage = to_str_array(tx, "stage_name")
    tx_axis = to_str_array(tx, "axis")
    tx_control = to_int_array(tx, "control_active")
    tx_delta_yaw = to_float_array(tx, "delta_yaw_cmd_rad")
    tx_delta_pitch = to_float_array(tx, "delta_pitch_cmd_rad")

    # Measured increments (unwrap yaw over the full recorded session).
    yaw_center = float(meta.get("yaw_center_rad", 0.0))
    pitch_center = float(meta.get("pitch_center_rad", 0.0))
    rx_yaw_raw = to_float_array(rx, "yaw_imu_rad")
    rx_pitch_raw = to_float_array(rx, "pitch_imu_rad")
    rx_yaw_unwrapped = np.unwrap(rx_yaw_raw)
    rx_delta_yaw = rx_yaw_unwrapped - yaw_center
    rx_delta_pitch = rx_pitch_raw - pitch_center
    rx_gyro = {
        "gyro_x": to_float_array(rx, "gyro_x_rads"),
        "gyro_y": to_float_array(rx, "gyro_y_rads"),
        "gyro_z": to_float_array(rx, "gyro_z_rads"),
    }

    # Drop pre-takeover RX rows (if any) for interpolation/metrics.
    keep_rx = rx_t >= 0.0
    if int(np.sum(keep_rx)) < 2:
        print("[ERROR] fewer than 2 RX samples after t0", file=sys.stderr)
        return 1
    rx_t_k = rx_t[keep_rx]
    rx_dy_k = rx_delta_yaw[keep_rx]
    rx_dp_k = rx_delta_pitch[keep_rx]
    # Remove duplicate timestamps for np.interp.
    uniq = np.concatenate(([True], np.diff(rx_t_k) > 0.0))
    rx_t_u = rx_t_k[uniq]
    rx_dy_u = rx_dy_k[uniq]
    rx_dp_u = rx_dp_k[uniq]

    t_end = float(min(tx_t[-1], rx_t_u[-1]))
    if t_end <= 0.05:
        print("[ERROR] recording too short", file=sys.stderr)
        return 1
    t_grid = np.arange(0.0, t_end + 1e-9, DT)
    if t_grid[-1] > t_end + 1e-6:
        t_grid = t_grid[:-1]
    n_grid = len(t_grid)

    # TX ZOH onto grid.
    idx = np.searchsorted(tx_t, t_grid, side="right") - 1
    idx = np.clip(idx, 0, len(tx_t) - 1)
    stage_grid = tx_stage[idx]
    axis_grid = tx_axis[idx]
    control_grid = tx_control[idx]
    delta_yaw_cmd_grid = tx_delta_yaw[idx]
    delta_pitch_cmd_grid = tx_delta_pitch[idx]
    valid_grid = (control_grid != 0) & np.isin(stage_grid, list(STIMULUS_STAGES))

    delta_yaw_meas_grid = np.interp(t_grid, rx_t_u, rx_dy_u)
    delta_pitch_meas_grid = np.interp(t_grid, rx_t_u, rx_dp_u)

    rx_hz_measured = (
        float((rx_t_ns.size - 1) / ((rx_t_ns[-1] - rx_t_ns[0]) / 1e9))
        if rx_t_ns.size > 1 and rx_t_ns[-1] > rx_t_ns[0]
        else 0.0
    )
    tx_hz_measured = (
        float((tx_t_ns.size - 1) / ((tx_t_ns[-1] - tx_t_ns[0]) / 1e9))
        if tx_t_ns.size > 1 and tx_t_ns[-1] > tx_t_ns[0]
        else 0.0
    )

    # Static baseline.
    static_baseline = {"yaw": None, "pitch": None}
    for axis in ("yaw", "pitch"):
        static_baseline[axis] = compute_static_baseline(
            axis,
            tx_t,
            tx_stage,
            tx_control,
            tx_delta_yaw,
            tx_delta_pitch,
            rx_t_k,
            rx_dy_k,
            rx_dp_k,
            {
                "gyro_y": rx_gyro["gyro_y"][keep_rx],
                "gyro_z": rx_gyro["gyro_z"][keep_rx],
            },
        )

    cache = {}
    models = {}
    report_axes = {}
    modal_axes = {}

    for axis in ("yaw", "pitch"):
        meas_grid = delta_yaw_meas_grid if axis == "yaw" else delta_pitch_meas_grid
        cmd_grid = delta_yaw_cmd_grid if axis == "yaw" else delta_pitch_cmd_grid
        step_names = [f"{axis}_step_small", f"{axis}_step_large"]
        step_mask = valid_grid & np.isin(stage_grid, step_names)
        step_small_mask = valid_grid & (stage_grid == f"{axis}_step_small")
        step_large_mask = valid_grid & (stage_grid == f"{axis}_step_large")
        sine_mask = valid_grid & (stage_grid == f"{axis}_sine_sweep")

        step_runs = contiguous_runs(step_mask, min_len=200)
        step_small_runs = contiguous_runs(step_small_mask, min_len=200)
        step_large_runs = contiguous_runs(step_large_mask, min_len=200)
        sine_runs = contiguous_runs(sine_mask, min_len=200)

        step_segs = prepare_segments(step_runs, cmd_grid, meas_grid)
        sine_segs = prepare_segments(sine_runs, cmd_grid, meas_grid)
        fit_segs = step_segs if step_segs else sine_segs

        first_fit = fit_first_order(fit_segs) if fit_segs else None
        second_fit = fit_second_order(fit_segs, first_fit) if fit_segs else None

        model_for_replay = None
        if second_fit is not None:
            model_for_replay = {
                "kind": "second_order",
                "params": second_fit["params"],
            }
        elif first_fit is not None:
            model_for_replay = {"kind": "first_order", "params": first_fit["params"]}

        sine_bode = analyze_sine_sweep(
            axis, t_grid, cmd_grid, meas_grid, sine_mask
        ) if sine_runs else []
        sine_replay = (
            replay_model_metrics(sine_segs, model_for_replay)
            if sine_segs and model_for_replay is not None
            else None
        )

        # Step metrics from large steps (fallback to any step runs).
        metric_runs = step_large_runs if step_large_runs else step_runs
        edges = compute_step_metrics_for_runs(metric_runs, cmd_grid, meas_grid)
        step_metrics = aggregate_edges(edges)

        pure_delay_ms = None
        if second_fit is not None:
            pure_delay_ms = second_fit["report"]["pure_delay_ms"]
        elif first_fit is not None:
            pure_delay_ms = first_fit["report"]["pure_delay_ms"]

        axis_report = {
            "pure_delay_ms": finite_or_none(pure_delay_ms),
            "first_order": first_fit["report"] if first_fit is not None else None,
            "second_order": second_fit["report"] if second_fit is not None else None,
            "step_metrics": step_metrics,
            "sine_bode": sine_bode,
            "sine_replay": sine_replay,
        }
        if axis == "pitch":
            axis_report["asymmetry"] = compute_asymmetry(edges)
        report_axes[axis] = axis_report

        modal_axis = analyze_modal_axis(
            axis, cmd_grid, meas_grid, stage_grid, axis_grid, valid_grid,
            chirp_band_hz=(
                finite_or_none(meta.get("hf_f0_hz")) or 3.0,
                finite_or_none(meta.get("hf_f1_hz")) or 22.0,
            ),
        )
        if modal_axis is not None:
            modal_axes[axis] = modal_axis

        cache[axis] = {
            "t_grid": t_grid,
            "u_grid": cmd_grid,
            "y_grid": meas_grid,
            "step_runs": step_runs,
            "step_small_runs": step_small_runs,
            "step_large_runs": step_large_runs,
            "sine_runs": sine_runs,
            "sine_bode": sine_bode,
        }
        models[axis] = model_for_replay

    report = {
        "meta": {
            "session_dir": str(input_dir.resolve()),
            "rx_hz_measured": finite_or_none(rx_hz_measured),
            "tx_hz_measured": finite_or_none(tx_hz_measured),
            "tx_samples": int(tx_t_ns.size),
            "rx_samples": int(rx_t_ns.size),
            "aborted": bool(meta.get("aborted", False)),
            "abort_reason": str(meta.get("abort_reason", "")),
            "yaw_center_rad": yaw_center,
            "pitch_center_rad": pitch_center,
            "pitch_soft_min_deg": meta.get("pitch_soft_min_deg"),
            "pitch_soft_max_deg": meta.get("pitch_soft_max_deg"),
        },
        "static_baseline": static_baseline,
        "yaw": report_axes["yaw"],
        "pitch": report_axes["pitch"],
    }

    if modal_axes:
        modal_analysis = {
            "fs_hz": float(FS),
            "grid_dt_s": float(DT),
            "method": "welch_psd_fft_frf",
        }
        for axis in ("yaw", "pitch"):
            modal_analysis[axis] = modal_axes.get(axis)
        report["modal_analysis"] = modal_analysis

    report_path = input_dir / "sysid_report.yaml"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(dump_yaml(report))
    print(f"[INFO] report written: {report_path}")

    def fmt(v, digits=3):
        return "n/a" if v is None else f"{v:.{digits}f}"

    for axis in ("yaw", "pitch"):
        r = report_axes[axis]
        so = r["second_order"]
        fo = r["first_order"]
        print(f"=== {axis} ===")
        print(f"  pure_delay_ms: {fmt(r['pure_delay_ms'], 2)}")
        if fo:
            print(
                f"  first_order : tau={fmt(fo['tau_ms'], 1)} ms "
                f"gain={fmt(fo['dc_gain'], 3)} rmse={fmt(fo['rmse_deg'], 3)} deg "
                f"R2={fmt(fo['r2'], 4)}"
            )
        else:
            print("  first_order : n/a")
        if so:
            print(
                f"  second_order: wn={fmt(so['wn_rad_s'], 2)} rad/s "
                f"zeta={fmt(so['zeta'], 3)} vmax={fmt(so['v_max_rad_s'], 2)} rad/s "
                f"dz={fmt(so['deadzone_deg'], 3)} deg "
                f"rmse={fmt(so['rmse_deg'], 3)} deg R2={fmt(so['r2'], 4)}"
            )
        else:
            print("  second_order: n/a")
        sm = r["step_metrics"]
        if sm:
            print(
                f"  step_metrics: delay={fmt(sm['pure_delay_ms'], 2)} ms "
                f"rise={fmt(sm['rise_time_ms'], 1)} ms "
                f"overshoot={fmt(sm['overshoot_pct'], 2)} % "
                f"settle={fmt(sm['settling_time_ms'], 1)} ms "
                f"steady_err={fmt(sm['steady_err_deg'], 3)} deg"
            )
        if r["sine_bode"]:
            print("  sine_bode   :")
            for b in r["sine_bode"]:
                print(
                    f"    f={b['freq_hz']:.1f} Hz gain={b['gain']:.3f} "
                    f"lag={b['phase_lag_deg']:.1f} deg ({b['lag_ms']:.1f} ms)"
                )
        else:
            print("  sine_bode   : n/a")
        if r["sine_replay"]:
            sr = r["sine_replay"]
            print(
                f"  sine_replay : rmse={fmt(sr['rmse_deg'], 3)} deg "
                f"R2={fmt(sr['r2'], 4)}"
            )
        if axis == "pitch" and r.get("asymmetry"):
            a = r["asymmetry"]
            print(
                f"  asymmetry   : up_err={fmt(a['up_steady_err_deg'], 3)} deg "
                f"down_err={fmt(a['down_steady_err_deg'], 3)} deg "
                f"diff={fmt(a['diff_deg'], 3)} deg"
            )
        ma = modal_axes.get(axis)
        if ma:
            lb = ma.get("low_freq_band")
            rb = ma.get("resonance_band")
            rd = ma.get("ringdown")
            print("  modal_analysis:")
            if lb:
                print(
                    f"    low_band(0.5-2.0Hz): "
                    f"f_peak={fmt(lb.get('f_peak_hz'), 2)} Hz "
                    f"peak_psd={fmt(lb.get('peak_psd_deg2_hz'), 4)} deg^2/Hz "
                    f"energy={fmt(lb.get('band_energy_deg2'), 4)} deg^2"
                )
            if rb:
                print(
                    f"    resonance(6-20Hz): "
                    f"f_peak={fmt(rb.get('f_peak_hz'), 2)} Hz "
                    f"gain={fmt(rb.get('peak_gain'), 3)} "
                    f"({fmt(rb.get('peak_gain_db'), 1)} dB) "
                    f"zeta={fmt(rb.get('damping_ratio'), 4)} "
                    f"coh={fmt(rb.get('coherence_at_peak'), 3)}"
                )
            if rd and rd.get("detected"):
                print(
                    f"    ringdown: f_peak={fmt(rd.get('f_peak_hz'), 2)} Hz "
                    f"zeta={fmt(rd.get('damping_ratio'), 4)}"
                )

    if args.plot:
        make_plots(input_dir, cache, models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
