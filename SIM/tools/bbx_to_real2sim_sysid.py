#!/usr/bin/env python3
"""
P2 Real2Sim Data-Flywheel Tool: Automated .bbx -> Real2Sim Physics Identification.

Reads one or more real-robot RLAIMBB1 (.bbx) blackboxes and automatically extracts:
  1. Bullet speed distribution (v_prev P10/P50/P90 -> recommended v_bullet_nom)
  2. Dual-plate visibility rate (-> recommended pnp_secondary_drop_prob DR)
  3. Rectangular target dual-height separation z_sep (cm)
  4. Gimbal cmd -> imu tracking lag (ms)
  5. High-spin est_omega stability & optimal trigger-to-exit fire delay sweep
  6. Ready-to-paste Real2Sim DR / export parameter recommendations

Usage:
  python SIM/tools/bbx_to_real2sim_sysid.py path/to/blackbox1.bbx [blackbox2.bbx ...]
"""
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path
import numpy as np


def wrap_pi(a: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a), np.cos(a))


def load_bbx_arrays(path: str) -> dict[str, np.ndarray]:
    data = Path(path).read_bytes()
    magic, _ver, rec_sz, _start = struct.unpack("<8sIIq", data[:24])
    if magic != b"RLAIMBB1" or rec_sz != 464:
        raise ValueError(f"{path}: invalid header magic={magic!r}, rec_sz={rec_sz}")
    n = (len(data) - 64) // 464
    t = np.zeros(n, dtype=np.float64)
    yaw_imu = np.zeros(n, dtype=np.float64)
    pitch_imu = np.zeros(n, dtype=np.float64)
    yaw_cmd = np.zeros(n, dtype=np.float64)
    v_prev = np.zeros(n, dtype=np.float64)
    ctrl = np.zeros(n, dtype=bool)
    fire = np.zeros(n, dtype=bool)
    valid1 = np.zeros(n, dtype=bool)
    valid2 = np.zeros(n, dtype=bool)
    pnp1 = np.zeros((n, 3), dtype=np.float64)
    est_w = np.zeros(n, dtype=np.float64)

    t0 = struct.unpack_from("<q", data, 64)[0] if n > 0 else 0
    for i in range(n):
        off = 64 + i * 464
        t[i] = (struct.unpack_from("<q", data, off)[0] - t0) * 1e-9
        plates = np.frombuffer(data, dtype=np.float32, count=54, offset=off + 24)
        valid1[i] = plates[17] > 0.5
        valid2[i] = plates[35] > 0.5
        pnp1[i] = plates[8:11] * 8.0
        rs_f = np.frombuffer(data, dtype=np.float32, count=16, offset=off + 292)
        yaw_imu[i] = rs_f[0]
        pitch_imu[i] = rs_f[1]
        v_prev[i] = rs_f[14]
        est_w[i] = struct.unpack_from("<f", data, off + 372 + 6 * 4)[0] * 12.0
        ctrl[i] = data[off + 444] != 0
        yaw_cmd[i] = struct.unpack_from("<f", data, off + 448)[0]
        fire[i] = data[off + 456] != 0

    return {
        "t": t, "yaw_imu": yaw_imu, "pitch_imu": pitch_imu, "yaw_cmd": yaw_cmd,
        "v_prev": v_prev, "ctrl": ctrl, "fire": fire,
        "valid1": valid1, "valid2": valid2, "pnp1": pnp1, "est_w": est_w,
    }


def identify_file(path: str) -> None:
    d = load_bbx_arrays(path)
    n = len(d["t"])
    v1, v2, ctrl = d["valid1"], d["valid2"], d["ctrl"]
    act_v = v1 & ctrl

    vp = d["v_prev"][(d["v_prev"] >= 15.0) & (d["v_prev"] <= 30.0)]
    v_med = float(np.median(vp)) if len(vp) else 24.0
    dual_rate = float(v2[v1].mean()) if v1.any() else 0.0
    sec_drop_rec = float(np.clip(1.0 - dual_rate / 0.45, 0.20, 0.85))

    # Gimbal cmd -> imu lag
    dy_c = wrap_pi(np.diff(d["yaw_cmd"]))
    dy_i = wrap_pi(np.diff(d["yaw_imu"]))
    mc = ctrl[:-1] & ctrl[1:]
    best_lag_ms, best_r = 0, -1.0
    for lag in range(0, 12):
        a = dy_c[: len(dy_c) - lag][mc[: len(dy_c) - lag]]
        b = dy_i[lag:][mc[: len(dy_c) - lag]]
        if a.std() > 1e-6 and b.std() > 1e-6:
            r = float(np.corrcoef(a, b)[0, 1])
            if r > best_r:
                best_r, best_lag_ms = r, lag * 10

    # World Z separation (high/low armor)
    wz = np.where(v1, d["pnp1"][:, 0] * np.sin(d["pitch_imu"]) + d["pnp1"][:, 2] * np.cos(d["pitch_imu"]), np.nan)
    wz_act = wz[act_v & np.isfinite(wz)]
    z_sep_cm = float((np.percentile(wz_act, 85) - np.percentile(wz_act, 15)) * 100.0) if len(wz_act) > 50 else 0.0

    # High-spin fire-delay sweep
    dist1 = np.where(v1, np.linalg.norm(d["pnp1"], axis=1), np.nan)
    plate_wyaw = np.where(v1, wrap_pi(d["yaw_imu"] + np.arctan2(d["pnp1"][:, 1], np.maximum(d["pnp1"][:, 0], 0.1))), np.nan)
    hs_shots = np.where(act_v & d["fire"] & (np.abs(d["est_w"]) >= 5.5))[0]
    best_fd_ms, best_abs_mean = None, 999.0
    if len(hs_shots) >= 15:
        for fd_ms in range(40, 105, 5):
            dys = []
            for idx in hs_shots:
                rng = dist1[idx]
                if not np.isfinite(rng):
                    continue
                j_ex = min(int(np.searchsorted(d["t"], d["t"][idx] + fd_ms * 1e-3)), n - 1)
                j_im = int(np.searchsorted(d["t"], d["t"][idx] + fd_ms * 1e-3 + rng / v_med))
                if j_im < n and abs(d["t"][j_im] - (d["t"][idx] + fd_ms * 1e-3 + rng / v_med)) < 0.025 and np.isfinite(plate_wyaw[j_im]):
                    dy = math.degrees(float(wrap_pi(d["yaw_imu"][j_ex] - plate_wyaw[j_im])))
                    if abs(dy) < 12.0:
                        dys.append(dy)
            if len(dys) >= 10:
                m = abs(float(np.mean(dys)))
                if m < best_abs_mean:
                    best_abs_mean, best_fd_ms = m, fd_ms

    print(f"\n=== Real2Sim Auto-SysID: {Path(path).name} ({n} frames, {d['t'][-1]:.1f}s) ===")
    if len(vp):
        print(f"  v_prev (m/s):          P10={np.percentile(vp,10):.2f}  P50={v_med:.2f}  P90={np.percentile(vp,90):.2f}  -> recommend v_bullet_nom={v_med:.1f}")
    print(f"  Dual-plate rate:       {dual_rate*100:.1f}%  -> recommend pnp_secondary_drop_prob: [0.0, {sec_drop_rec:.2f}]")
    print(f"  Armor Z spread (P85-15): {z_sep_cm:.1f} cm  -> recommend dz_max >= {max(0.08, z_sep_cm*0.012):.2f} m")
    print(f"  Gimbal cmd->imu lag:   {best_lag_ms} ms (corr={best_r:.3f})")
    if best_fd_ms is not None:
        print(f"  High-spin zero-bias fd: {best_fd_ms} ms (n={len(hs_shots)} shots, |mean|={best_abs_mean:.2f} deg)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Automated .bbx -> Real2Sim physics identification")
    ap.add_argument("bbx_files", nargs="+", help="One or more .bbx blackbox files")
    args = ap.parse_args()
    for p in args.bbx_files:
        identify_file(p)


if __name__ == "__main__":
    main()
