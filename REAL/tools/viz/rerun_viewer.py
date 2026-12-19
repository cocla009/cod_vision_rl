#!/usr/bin/env python3
"""Real-time UDP receiver / offline .bbx viewer for the REAL Rerun debugging system.

The binary black-box decoder uses only the Python standard library so that
`--verify-bbx` works even when neither `rerun-sdk` nor `numpy` is installed.
`rerun` (and optionally `numpy`) is imported lazily only for viewer modes.
"""

import argparse
import collections
import errno
import math
import os
import select
import socket
import struct
import sys
import time

# ---------------------------------------------------------------------------
# Exact x86_64 GCC / C++17 BlackBoxFrame binary layout (verified with
# sizeof/offsetof):
#   BlackBoxFileHeader = 64 B
#   PlateObs18         = 72 B  (18 x float)
#   VisionPacket       = 272 B (8 + 8 + 3*72 + 4 + 12 + 1 + 7 pad + 8 + 1 + 7 pad)
#   RobotState         = 80 B
#   PolicyOutput       = 84 B
#   GimbalCommand      = 16 B
#   BlackBoxFrame      = 464 B (8 + 272 + 80 + 84 + 16 + 4 tail pad)
# ---------------------------------------------------------------------------
HEADER_STRUCT = struct.Struct("<8sIIq40s")
PLATE_STRUCT = struct.Struct("<18f")
VISION_HEAD_STRUCT = struct.Struct("<Qq")
VISION_TAIL_STRUCT = struct.Struct("<f3fB7xQB7x")
ROBOT_STRUCT = struct.Struct("<qB3x16fBB2x")
POLICY_STRUCT = struct.Struct("<18ffB3xi")
GIMBAL_STRUCT = struct.Struct("<B3xffB3x")
RERUN_HEADER_STRUCT = struct.Struct("<4sBBHHHIq")

FRAME_SIZE = 464
HEADER_SIZE = 64
assert HEADER_STRUCT.size == HEADER_SIZE
assert PLATE_STRUCT.size == 72
assert VISION_HEAD_STRUCT.size + 3 * PLATE_STRUCT.size + VISION_TAIL_STRUCT.size == 272
assert ROBOT_STRUCT.size == 80
assert POLICY_STRUCT.size == 84
assert GIMBAL_STRUCT.size == 16
assert 8 + 272 + 80 + 84 + 16 + 4 == FRAME_SIZE
assert RERUN_HEADER_STRUCT.size == 24

VISION_OFFSET = 8
PLATES_OFFSET = VISION_OFFSET + VISION_HEAD_STRUCT.size
VISION_TAIL_OFFSET = PLATES_OFFSET + 3 * PLATE_STRUCT.size
ROBOT_OFFSET = VISION_OFFSET + 272
POLICY_OFFSET = ROBOT_OFFSET + 80
GIMBAL_OFFSET = POLICY_OFFSET + 84


def decode_header(data):
    if len(data) < HEADER_SIZE:
        raise ValueError("truncated BlackBoxFileHeader")
    magic, version, record_size, start_steady_ns, reserved = HEADER_STRUCT.unpack_from(data, 0)
    return {
        "magic": magic,
        "version": version,
        "record_size": record_size,
        "start_steady_ns": start_steady_ns,
        "reserved": reserved,
    }


def decode_frame(data):
    if len(data) < FRAME_SIZE:
        raise ValueError("truncated BlackBoxFrame")
    now_ns = struct.unpack_from("<q", data, 0)[0]
    frame_seq, exposure_ts_ns = VISION_HEAD_STRUCT.unpack_from(data, VISION_OFFSET)
    plates = []
    for slot in range(3):
        vals = PLATE_STRUCT.unpack_from(data, PLATES_OFFSET + slot * PLATE_STRUCT.size)
        plates.append({
            "corners_norm": list(vals[0:8]),
            "pnp_pos_norm": list(vals[8:11]),
            "pnp_rot6d": list(vals[11:17]),
            "valid": vals[17],
        })
    vt = VISION_TAIL_STRUCT.unpack_from(data, VISION_TAIL_OFFSET)
    vision = {
        "frame_seq": frame_seq,
        "exposure_ts_ns": exposure_ts_ns,
        "plates": plates,
        "armor_size": vt[0],
        "cls_onehot": list(vt[1:4]),
        "locked_id": vt[4],
        "target_epoch": vt[5],
        "has_valid_target": bool(vt[6]),
    }

    rv = ROBOT_STRUCT.unpack_from(data, ROBOT_OFFSET)
    rf = rv[2:18]
    robot_state = {
        "rx_ts_ns": rv[0],
        "valid": bool(rv[1]),
        "yaw_imu_rad": rf[0],
        "pitch_imu_rad": rf[1],
        "chassis_pitch_tilt_rad": rf[2],
        "g_body": list(rf[3:6]),
        "gyro_body_rads": list(rf[6:9]),
        "accel_sf_body_ms2": list(rf[9:12]),
        "yaw_enc_rad": rf[12],
        "pitch_enc_rad": rf[13],
        "v_prev_ms": rf[14],
        "heat_remaining": rf[15],
        "enemy_color": rv[18],
        "aim_enabled": bool(rv[19]),
    }

    pv = POLICY_STRUCT.unpack_from(data, POLICY_OFFSET)
    policy_output = {
        "action_mean": list(pv[0:3]),
        "est_pred": list(pv[3:18]),
        "infer_ms": pv[18],
        "fire_ready": bool(pv[19]),
        "cooldown_steps": pv[20],
    }

    gv = GIMBAL_STRUCT.unpack_from(data, GIMBAL_OFFSET)
    gimbal_command = {
        "control_active": bool(gv[0]),
        "yaw_cmd_rad": gv[1],
        "pitch_cmd_rad": gv[2],
        "fire": bool(gv[3]),
    }
    return {
        "now_ns": now_ns,
        "vision": vision,
        "robot_state": robot_state,
        "policy_output": policy_output,
        "gimbal_command": gimbal_command,
    }


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def decode_enemy_model(est_pred):
    return {
        "p_c": [est_pred[0] * 8.0, est_pred[1] * 8.0, est_pred[2] * 8.0],
        "v_rel": [est_pred[3] * 4.0, est_pred[4] * 4.0, est_pred[5] * 4.0],
        "omega": est_pred[6] * 12.0,
        "r_A": clamp(est_pred[10] * 0.4, 0.12, 0.45),
        "r_B": clamp(est_pred[11] * 0.4, 0.12, 0.45),
        "dz": clamp(est_pred[12] * 0.15, -0.15, 0.15),
    }


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mat_vec(m, v):
    return [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def rot_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def world_from_pitch(yaw_rad, pitch_rad):
    return mat_mul(rot_z(yaw_rad), rot_y(-pitch_rad))


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def vec_norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def normalize(v):
    n = vec_norm(v)
    if n < 1e-12:
        return [0.0, 0.0, 0.0]
    return [v[0] / n, v[1] / n, v[2] / n]


def rotmat_to_quat(m):
    """Convert a 3x3 rotation matrix (rows) to [x, y, z, w] quaternion."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2][1] - m[1][2]) / s
        y = (m[0][2] - m[2][0]) / s
        z = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        w = (m[2][1] - m[1][2]) / s
        x = 0.25 * s
        y = (m[0][1] + m[1][0]) / s
        z = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        w = (m[0][2] - m[2][0]) / s
        x = (m[0][1] + m[1][0]) / s
        y = 0.25 * s
        z = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        w = (m[1][0] - m[0][1]) / s
        x = (m[0][2] + m[2][0]) / s
        y = (m[1][2] + m[2][1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [x / n, y / n, z / n, w / n]


def vec_add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def vec_scale(a, s):
    return [a[0] * s, a[1] * s, a[2] * s]


def wrap_pi(angle):
    two_pi = 2.0 * math.pi
    wrapped = (angle + math.pi) % two_pi
    if wrapped < 0.0:
        wrapped += two_pi
    return wrapped - math.pi


def reconstruct_enemy_geometry(frame, prev_theta0=None, dt_s=0.0, theta_alpha=1.0):
    rs = frame["robot_state"]
    vis = frame["vision"]
    enemy = decode_enemy_model(frame["policy_output"]["est_pred"])
    R = world_from_pitch(rs["yaw_imu_rad"], rs["pitch_imu_rad"])
    p_c_world = mat_vec(R, enemy["p_c"])
    v_rel_world = mat_vec(R, enemy["v_rel"])

    plate0 = vis["plates"][0]
    have_visual = plate0["valid"] > 0.5
    if have_visual:
        n_body = plate0["pnp_rot6d"][0:3]
        n_world = mat_vec(R, n_body)
        theta_vis = math.atan2(n_world[1], n_world[0])
        if prev_theta0 is not None and 0.0 < theta_alpha < 1.0:
            dt_clamped = clamp(dt_s, 0.0, 0.2)
            if abs(enemy["omega"]) >= 0.4:
                theta_pred = wrap_pi(prev_theta0 + enemy["omega"] * dt_clamped)
            else:
                theta_pred = prev_theta0
            # Align 4-fold symmetric chassis heading mod 90 deg so plate swaps
            # advance continuously instead of snapping back 90 deg.
            diff = wrap_pi(theta_vis - theta_pred)
            half_pi = math.pi * 0.5
            k_turn = round(diff / half_pi)
            err_mod90 = wrap_pi(diff - k_turn * half_pi)
            theta0 = wrap_pi(theta_pred + theta_alpha * err_mod90)
        else:
            theta0 = theta_vis
    elif prev_theta0 is not None:
        dt_clamped = clamp(dt_s, 0.0, 0.2)
        if abs(enemy["omega"]) >= 0.4:
            theta0 = wrap_pi(prev_theta0 + enemy["omega"] * dt_clamped)
        else:
            theta0 = prev_theta0
    else:
        theta0 = 0.0

    large = vis["armor_size"] > 0.5
    armor_width = 0.230 if large else 0.135
    armor_height = 0.127 if large else 0.125
    tilt = math.radians(15.0)
    plate_geoms = []
    for k in range(4):
        theta = theta0 + k * (math.pi * 0.5)
        radius = enemy["r_A"] if (k % 2 == 0) else enemy["r_B"]
        dz_k = 0.0 if (k % 2 == 0) else enemy["dz"]
        center = [
            p_c_world[0] + radius * math.cos(theta),
            p_c_world[1] + radius * math.sin(theta),
            p_c_world[2] + dz_k,
        ]
        normal = [
            math.cos(theta) * math.cos(tilt),
            math.sin(theta) * math.cos(tilt),
            math.sin(tilt),
        ]
        tangent = [-math.sin(theta), math.cos(theta), 0.0]
        vertical = normalize(cross(normal, tangent))
        corners = []
        for sw, sh in [(-1, 1), (1, 1), (1, -1), (-1, -1)]:
            corner = vec_add(
                center,
                vec_add(vec_scale(tangent, sw * 0.5 * armor_width),
                        vec_scale(vertical, sh * 0.5 * armor_height)),
            )
            corners.append(corner)
        corners.append(corners[0])
        plate_geoms.append({
            "theta": theta,
            "center": center,
            "normal": normal,
            "tangent": tangent,
            "vertical": vertical,
            "corners": corners,
        })
    return {
        "R_world_from_pitch": R,
        "p_c_body": enemy["p_c"],
        "v_rel_body": enemy["v_rel"],
        "omega": enemy["omega"],
        "r_A": enemy["r_A"],
        "r_B": enemy["r_B"],
        "dz": enemy["dz"],
        "p_c_world": p_c_world,
        "v_rel_world": v_rel_world,
        "theta0": theta0,
        "have_visual": have_visual,
        "armor_width": armor_width,
        "armor_height": armor_height,
        "plates": plate_geoms,
    }


def read_bbx(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < HEADER_SIZE:
        raise ValueError("empty or truncated file (missing BlackBoxFileHeader)")
    header = decode_header(data[:HEADER_SIZE])
    if header["magic"] != b"RLAIMBB1":
        raise ValueError("bad magic (expected RLAIMBB1)")
    if header["version"] != 1:
        raise ValueError("unsupported header version: %d" % header["version"])
    if header["record_size"] != FRAME_SIZE:
        raise ValueError(
            "unexpected record_size=%d (expected %d)" % (header["record_size"], FRAME_SIZE)
        )
    body = data[HEADER_SIZE:]
    if len(body) % FRAME_SIZE != 0:
        raise ValueError("file length is not header + N * 464 bytes")
    frames = []
    for off in range(0, len(body), FRAME_SIZE):
        frames.append(decode_frame(body[off:off + FRAME_SIZE]))
    return header, frames


def format_vec(v):
    return "[%.6f, %.6f, %.6f]" % (v[0], v[1], v[2])


def print_frame_summary(label, frame, geom):
    rs = frame["robot_state"]
    gc = frame["gimbal_command"]
    print("%s:" % label)
    print("  frame_seq=%d now_ns=%d exposure_ts_ns=%d" % (
        frame["vision"]["frame_seq"], frame["now_ns"], frame["vision"]["exposure_ts_ns"]))
    print("  yaw_imu=%.6f pitch_imu=%.6f yaw_cmd=%.6f pitch_cmd=%.6f" % (
        rs["yaw_imu_rad"], rs["pitch_imu_rad"],
        gc["yaw_cmd_rad"], gc["pitch_cmd_rad"]))
    print("  p_c=%s v_rel=%s omega=%.6f r_A=%.6f r_B=%.6f dz=%.6f" % (
        format_vec(geom["p_c_body"]), format_vec(geom["v_rel_body"]),
        geom["omega"], geom["r_A"], geom["r_B"], geom["dz"]))
    for k, plate in enumerate(geom["plates"]):
        print("  armor_plate_%d=%s" % (k, format_vec(plate["center"])))


def run_verify_bbx(path):
    try:
        header, frames = read_bbx(path)
    except Exception as exc:
        sys.stderr.write("[ERROR] %s\n" % exc)
        return 1
    if not frames:
        sys.stderr.write("[ERROR] bbx file contains no frames\n")
        return 1
    first_geom = None
    last_geom = None
    theta0 = None
    prev_now = None
    for idx, frame in enumerate(frames):
        dt = 0.0 if prev_now is None else (frame["now_ns"] - prev_now) * 1e-9
        geom = reconstruct_enemy_geometry(frame, theta0, dt)
        theta0 = geom["theta0"]
        if idx == 0:
            first_geom = geom
        last_geom = geom
        prev_now = frame["now_ns"]
    print("=== bbx decode summary ===")
    print("magic=%s version=%d record_size=%d frames=%d" % (
        "RLAIMBB1", header["version"], header["record_size"], len(frames)))
    print_frame_summary("first_frame", frames[0], first_geom)
    print_frame_summary("last_frame", frames[-1], last_geom)
    return 0


# ---------------------------------------------------------------------------
# Optional Rerun viewer support (lazy import)
# ---------------------------------------------------------------------------
def _lazy_viewer_imports():
    try:
        import rerun as rr  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "rerun-sdk is required for viewer modes (pip install rerun-sdk numpy): %s" % exc
        )
    try:
        import numpy as np  # type: ignore
    except Exception:
        np = None
    return rr, np


class RerunLogger:
    def __init__(self, rr, np, save_path=None, headless=False, theta_alpha=0.2,
                 memory_limit="256MB"):
        self.rr = rr
        self.np = np
        self.trail = collections.deque(maxlen=100)
        self.last_frame_now_ns = None
        self.theta0 = None
        self.theta_alpha = float(theta_alpha)
        self.memory_limit = memory_limit if memory_limit is not None else ""
        try:
            rr.init("real_aim_rerun_viewer", spawn=False)
        except TypeError:
            rr.init("real_aim_rerun_viewer")
        if save_path:
            try:
                rr.save(save_path)
            except Exception:
                try:
                    rr.save(save_path, application_id="real_aim_rerun_viewer")
                except Exception:
                    pass
        if not headless:
            if self.memory_limit and self.memory_limit != "0":
                try:
                    rr.spawn(memory_limit=self.memory_limit)
                except TypeError as exc:
                    print("[WARN] rr.spawn(memory_limit=...) unsupported (%s); "
                          "falling back to rr.spawn()" % exc, flush=True)
                    rr.spawn()
            else:
                rr.spawn()
            print("[INFO] Rerun viewer spawned (memory_limit=%s)" % self.memory_limit,
                  flush=True)
        self._log_static_scene()

    def _log_static_scene(self):
        rr = self.rr
        try:
            rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        except Exception as exc:
            print("[WARN] static ViewCoordinates failed: %s" % exc, flush=True)
        grid = []
        xi = 0
        while True:
            x = -1.0 + 0.5 * xi
            if x > 6.0 + 1e-9:
                break
            grid.append([[x, -3.0, 0.0], [x, 3.0, 0.0]])
            xi += 1
        yi = 0
        while True:
            y = -3.0 + 0.5 * yi
            if y > 3.0 + 1e-9:
                break
            grid.append([[-1.0, y, 0.0], [6.0, y, 0.0]])
            yi += 1
        try:
            rr.log("world/ground_grid", rr.LineStrips3D(
                strips=[self.arr(strip) for strip in grid],
                colors=[[150, 150, 150]] * len(grid)), static=True)
        except Exception as exc:
            print("[WARN] static ground_grid failed: %s" % exc, flush=True)

    def arr(self, value):
        if self.np is not None:
            return self.np.asarray(value, dtype=float)
        return value

    def _clear_entity(self, path, recursive=False):
        rr = self.rr
        if hasattr(rr, "Clear"):
            try:
                rr.log(path, rr.Clear(recursive=recursive))
                return
            except Exception as exc:
                print("[WARN] clear %s failed: %s" % (path, exc), flush=True)

    def reset_session(self):
        """Reset per-session smoothing state and safely clear stale 3D entities."""
        try:
            self.trail.clear()
            self.theta0 = None
            self.last_frame_now_ns = None
            for path in ("world/enemy_model", "world/vision_plates", "world/ego"):
                self._clear_entity(path, recursive=True)
        except Exception as exc:
            print("[WARN] session reset cleanup failed: %s" % exc, flush=True)

    def set_time(self, seconds):
        rr = self.rr
        sec = float(seconds)
        if hasattr(rr, "set_time"):
            try:
                rr.set_time("time", duration=sec)
                return
            except Exception:
                pass
        if hasattr(rr, "set_time_seconds"):
            try:
                rr.set_time_seconds("time", sec)
                return
            except Exception:
                pass
        if hasattr(rr, "set_time"):
            try:
                rr.set_time("time", timestamp=sec)
                return
            except Exception:
                pass

    def log_scalar(self, path, value):
        rr = self.rr
        if hasattr(rr, "Scalars"):
            try:
                rr.log(path, rr.Scalars(float(value)))
                return
            except Exception:
                try:
                    rr.log(path, rr.Scalars([float(value)]))
                    return
                except Exception:
                    pass
        if hasattr(rr, "Scalar"):
            rr.log(path, rr.Scalar(float(value)))

    def log_image(self, path, jpeg_bytes, t_sec):
        try:
            self.set_time(t_sec)
            self.rr.log(path, self.rr.EncodedImage(contents=bytes(jpeg_bytes),
                                                   media_type="image/jpeg"))
        except Exception as exc:
            print("[WARN] log_image failed: %s" % exc, flush=True)

    def log_frame(self, frame, t_sec=None, loop_dt_ms_override=None):
        rr = self.rr
        rs = frame["robot_state"]
        po = frame["policy_output"]
        gc = frame["gimbal_command"]
        now_ns = frame["now_ns"]
        if t_sec is None:
            t_sec = (now_ns - self.last_frame_now_ns) * 1e-9 if self.last_frame_now_ns else 0.0
        dt_s = 0.0 if self.last_frame_now_ns is None else (now_ns - self.last_frame_now_ns) * 1e-9
        geom = reconstruct_enemy_geometry(frame, self.theta0, dt_s,
                                          theta_alpha=self.theta_alpha)
        self.theta0 = geom["theta0"]
        self.last_frame_now_ns = now_ns
        self.set_time(t_sec)

        yaw_imu_deg = math.degrees(rs["yaw_imu_rad"])
        yaw_cmd_deg = math.degrees(gc["yaw_cmd_rad"])
        yaw_err_deg = math.degrees(wrap_pi(gc["yaw_cmd_rad"] - rs["yaw_imu_rad"]))
        pitch_imu_deg = math.degrees(rs["pitch_imu_rad"])
        pitch_cmd_deg = math.degrees(gc["pitch_cmd_rad"])
        pitch_err_deg = math.degrees(gc["pitch_cmd_rad"] - rs["pitch_imu_rad"])
        self.log_scalar("curves/yaw/imu_deg", yaw_imu_deg)
        self.log_scalar("curves/yaw/cmd_deg", yaw_cmd_deg)
        self.log_scalar("curves/yaw/err_deg", yaw_err_deg)
        self.log_scalar("curves/pitch/imu_deg", pitch_imu_deg)
        self.log_scalar("curves/pitch/cmd_deg", pitch_cmd_deg)
        self.log_scalar("curves/pitch/err_deg", pitch_err_deg)

        self.log_scalar("curves/policy/act_yaw", po["action_mean"][0])
        self.log_scalar("curves/policy/act_pitch", po["action_mean"][1])
        self.log_scalar("curves/policy/fire_logit", po["action_mean"][2])
        self.log_scalar("curves/policy/fire_ready", 1.0 if po["fire_ready"] else 0.0)
        self.log_scalar("curves/policy/cmd_fire", 1.0 if gc["fire"] else 0.0)

        age_ms = ((now_ns - frame["vision"]["exposure_ts_ns"]) * 1e-6
                  if frame["vision"]["exposure_ts_ns"] > 0 else 0.0)
        loop_dt_ms = (float(loop_dt_ms_override) if loop_dt_ms_override is not None
                      else dt_s * 1e3)
        self.log_scalar("curves/timing/vision_age_ms", age_ms)
        self.log_scalar("curves/timing/infer_ms", po["infer_ms"])
        self.log_scalar("curves/timing/loop_dt_ms", loop_dt_ms)

        self.log_scalar("curves/enemy/omega_rads", geom["omega"])
        self.log_scalar("curves/enemy/vx_ms", geom["v_rel_body"][0])
        self.log_scalar("curves/enemy/vy_ms", geom["v_rel_body"][1])
        self.log_scalar("curves/enemy/vz_ms", geom["v_rel_body"][2])
        self.log_scalar("curves/enemy/r_A_m", geom["r_A"])
        self.log_scalar("curves/enemy/r_B_m", geom["r_B"])
        self.log_scalar("curves/enemy/dz_m", geom["dz"])

        R = geom["R_world_from_pitch"]
        axis_x = mat_vec(R, [1.0, 0.0, 0.0])
        axis_y = mat_vec(R, [0.0, 1.0, 0.0])
        axis_z = mat_vec(R, [0.0, 0.0, 1.0])
        rr.log("world/ego/axes", rr.Arrows3D(
            origins=self.arr([[0, 0, 0]] * 3),
            vectors=self.arr([[axis_x[0] * 0.5, axis_x[1] * 0.5, axis_x[2] * 0.5],
                              [axis_y[0] * 0.5, axis_y[1] * 0.5, axis_y[2] * 0.5],
                              [axis_z[0] * 0.5, axis_z[1] * 0.5, axis_z[2] * 0.5]]),
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]))
        barrel_dir = mat_vec(R, [1.0, 0.0, 0.0])
        rr.log("world/ego/barrel_ray", rr.Arrows3D(
            origins=self.arr([[0, 0, 0]]),
            vectors=self.arr([[barrel_dir[0] * 3.0, barrel_dir[1] * 3.0, barrel_dir[2] * 3.0]]),
            colors=[[0, 80, 255]]))
        R_cmd = world_from_pitch(gc["yaw_cmd_rad"], gc["pitch_cmd_rad"])
        cmd_dir = mat_vec(R_cmd, [1.0, 0.0, 0.0])
        rr.log("world/ego/cmd_ray", rr.Arrows3D(
            origins=self.arr([[0, 0, 0]]),
            vectors=self.arr([[cmd_dir[0] * 3.0, cmd_dir[1] * 3.0, cmd_dir[2] * 3.0]]),
            colors=[[0, 230, 0]]))
        if gc["fire"]:
            rr.log("world/ego/fire_ray", rr.Arrows3D(
                origins=self.arr([[0, 0, 0]]),
                vectors=self.arr([[cmd_dir[0] * 3.0, cmd_dir[1] * 3.0, cmd_dir[2] * 3.0]]),
                colors=[[255, 0, 0]]))
        else:
            self._clear_entity("world/ego/fire_ray", recursive=False)

        vis_strips = []
        vis_norm_origins = []
        vis_norm_vectors = []
        large = frame["vision"]["armor_size"] > 0.5
        armor_w = 0.230 if large else 0.135
        armor_h = 0.127 if large else 0.125
        for plate in frame["vision"]["plates"]:
            if plate["valid"] <= 0.5:
                continue
            pb = [plate["pnp_pos_norm"][0] * 8.0,
                  plate["pnp_pos_norm"][1] * 8.0,
                  plate["pnp_pos_norm"][2] * 8.0]
            nb = normalize(plate["pnp_rot6d"][0:3])
            tb = normalize(plate["pnp_rot6d"][3:6])
            vb = normalize(cross(nb, tb))
            corners_body = []
            for sw, sh in [(-1, 1), (1, 1), (1, -1), (-1, -1)]:
                corners_body.append(vec_add(
                    pb, vec_add(vec_scale(tb, sw * 0.5 * armor_w),
                                vec_scale(vb, sh * 0.5 * armor_h))))
            corners_world = [mat_vec(R, c) for c in corners_body]
            corners_world.append(corners_world[0])
            vis_strips.append(self.arr(corners_world))
            pb_w = mat_vec(R, pb)
            nb_w = mat_vec(R, nb)
            vis_norm_origins.append(pb_w)
            vis_norm_vectors.append(vec_scale(nb_w, 0.25))
        if vis_strips:
            rr.log("world/vision_plates/boxes", rr.LineStrips3D(
                strips=vis_strips, colors=[[0, 220, 255]] * len(vis_strips)))
            rr.log("world/vision_plates/normals", rr.Arrows3D(
                origins=self.arr(vis_norm_origins),
                vectors=self.arr(vis_norm_vectors),
                colors=[[0, 220, 255]] * len(vis_norm_origins)))
        else:
            self._clear_entity("world/vision_plates/boxes", recursive=False)
            self._clear_entity("world/vision_plates/normals", recursive=False)

        p_c_w = geom["p_c_world"]
        has_enemy = bool(frame["vision"]["has_valid_target"]) or (
            bool(gc["control_active"]) and (vec_norm(p_c_w) > 0.25)
        )
        if not has_enemy:
            self._clear_entity("world/enemy_model", recursive=True)
            self.trail.clear()
            self.theta0 = None
            return

        self.trail.append(p_c_w)
        rr.log("world/enemy_model/center", rr.Points3D(
            positions=self.arr([p_c_w]), radii=0.08, colors=[[255, 40, 40]],
            labels=["omega=%.2f rad/s" % geom["omega"]]))
        if len(self.trail) >= 2:
            rr.log("world/enemy_model/trail", rr.LineStrips3D(
                strips=[self.arr(list(self.trail))], colors=[[255, 140, 0]]))
        rr.log("world/enemy_model/velocity", rr.Arrows3D(
            origins=self.arr([p_c_w]), vectors=self.arr([geom["v_rel_world"]]),
            colors=[[255, 220, 0]]))

        theta0 = geom["theta0"]
        chassis_q = [0.0, 0.0, math.sin(0.5 * theta0), math.cos(0.5 * theta0)]
        rr.log("world/enemy_model/chassis", rr.Boxes3D(
            centers=self.arr([p_c_w]),
            half_sizes=self.arr([[
                geom["r_A"] * 0.75 * 0.5,
                geom["r_B"] * 0.75 * 0.5,
                0.16 * 0.5,
            ]]),
            quaternions=self.arr([chassis_q]),
            colors=[[90, 120, 150, 160]]))

        plate_centers = []
        plate_half_sizes = []
        plate_quats = []
        plate_colors = []
        plate_normal_origins = []
        plate_normal_vectors = []
        plate_outline_strips = []
        for k, plate in enumerate(geom["plates"]):
            t = plate["tangent"]
            v = plate["vertical"]
            n = plate["normal"]
            rot = [
                [t[0], v[0], n[0]],
                [t[1], v[1], n[1]],
                [t[2], v[2], n[2]],
            ]
            plate_centers.append(plate["center"])
            plate_half_sizes.append([armor_w * 0.5, armor_h * 0.5, 0.025 * 0.5])
            plate_quats.append(rotmat_to_quat(rot))
            plate_colors.append([255, 60, 255, 200] if (k % 2 == 0)
                                else [120, 60, 255, 200])
            plate_normal_origins.append(plate["center"])
            plate_normal_vectors.append(vec_scale(n, 0.25))
            plate_outline_strips.append(self.arr(plate["corners"]))
        rr.log("world/enemy_model/plates_4", rr.Boxes3D(
            centers=self.arr(plate_centers),
            half_sizes=self.arr(plate_half_sizes),
            quaternions=self.arr(plate_quats),
            colors=plate_colors))
        rr.log("world/enemy_model/plates_4_outline", rr.LineStrips3D(
            strips=plate_outline_strips,
            colors=[[255, 255, 255]] * len(plate_outline_strips)))
        rr.log("world/enemy_model/plates_4_normals", rr.Arrows3D(
            origins=self.arr(plate_normal_origins),
            vectors=self.arr(plate_normal_vectors),
            colors=plate_colors))


def parse_listen_addr(text):
    if ":" not in text:
        raise ValueError("--listen expects host:port")
    host, port_text = text.rsplit(":", 1)
    port = int(port_text)
    if port < 0 or port > 65535:
        raise ValueError("invalid port")
    return host if host else "0.0.0.0", port


def run_listen(args):
    rr, np = _lazy_viewer_imports()
    theta_alpha = getattr(args, "theta_smooth", 0.2)
    logger = RerunLogger(rr, np, args.save, args.headless, theta_alpha=theta_alpha,
                         memory_limit=getattr(args, "memory_limit", "256MB"))
    ui_hz = float(getattr(args, "ui_hz", 20.0))
    host, port = parse_listen_addr(args.listen)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    except OSError:
        pass
    sock.bind((host, port))
    sock.setblocking(False)
    print("[INFO] listening on %s:%d" % (host, port), flush=True)

    pending = {}
    rx_frames = 0
    ui_frames = 0
    dropped_frames = 0
    raw_img = 0
    det_img = 0
    raw_chunks = 0
    det_chunks = 0
    incomplete_dropped = 0
    prev_rx_now_ns = None
    prev_seq_id = None
    last_rx_mono = None
    latest_frame = None
    latest_raw_img = None
    latest_det_img = None
    last_log_mono = None
    last_stat = time.monotonic()
    # Receiver-side monotonic display clock.  Used for curves, 3D and images in
    # live mode so a stale source exposure timestamp can never move the Rerun
    # timeline backwards.
    viewer_start_mono = time.monotonic()
    viewer_time_base = 0.0
    last_viewer_t_sec = None

    def viewer_now():
        nonlocal last_viewer_t_sec
        t = viewer_time_base + (time.monotonic() - viewer_start_mono)
        if last_viewer_t_sec is not None and t < last_viewer_t_sec:
            t = last_viewer_t_sec
        last_viewer_t_sec = t
        return t

    def reset_session(reason):
        nonlocal pending, latest_frame, latest_raw_img, latest_det_img
        nonlocal prev_rx_now_ns, prev_seq_id, last_log_mono
        nonlocal viewer_start_mono, viewer_time_base
        pending.clear()
        latest_frame = None
        latest_raw_img = None
        latest_det_img = None
        prev_rx_now_ns = None
        prev_seq_id = None
        last_log_mono = None
        # Advance the monotonic display clock base so the new session continues
        # right after the previous point instead of jumping by the gap or
        # moving backwards.
        now_mono = time.monotonic()
        if last_viewer_t_sec is not None:
            viewer_time_base = last_viewer_t_sec + 0.001
        else:
            viewer_time_base = 0.0
        viewer_start_mono = now_mono
        logger.reset_session()
        print("[INFO] Rerun session reset detected (%s)" % reason, flush=True)

    def cleanup_pending(now):
        nonlocal incomplete_dropped
        for key in list(pending.keys()):
            if now - pending[key]["last_update"] > 1.0:
                del pending[key]
                incomplete_dropped += 1
        while len(pending) > 16:
            oldest = min(pending.keys(),
                         key=lambda k: pending[k]["last_update"])
            del pending[oldest]
            incomplete_dropped += 1

    def print_stat():
        print("[STAT] rx_frames=%d ui_frames=%d dropped_frames=%d raw_img=%d "
              "det_img=%d raw_chunks=%d det_chunks=%d incomplete_img=%d"
              % (rx_frames, ui_frames, dropped_frames, raw_img, det_img,
                 raw_chunks, det_chunks, incomplete_dropped), flush=True)

    try:
        while True:
            readable, _, _ = select.select([sock], [], [], 0.05)
            if readable:
                while True:
                    try:
                        data, _addr = sock.recvfrom(65535)
                    except BlockingIOError:
                        break
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                            break
                        print("[WARN] recvfrom failed: %s" % exc, flush=True)
                        break
                    if len(data) < RERUN_HEADER_STRUCT.size:
                        continue
                    (magic, msg_type, channel, chunk_idx, total_chunks,
                     payload_len, seq_id, ts_ns) = RERUN_HEADER_STRUCT.unpack_from(data, 0)
                    if (magic != b"RLRR" or payload_len > 1200 or
                            total_chunks < 1 or chunk_idx >= total_chunks or
                            len(data) < RERUN_HEADER_STRUCT.size + payload_len):
                        continue
                    now_rx_mono = time.monotonic()
                    reset_reason = None
                    if (last_rx_mono is not None and
                            now_rx_mono - last_rx_mono > 2.0):
                        reset_reason = "rx_gap=%.2fs" % (now_rx_mono - last_rx_mono)
                    if (prev_seq_id is not None and prev_seq_id > 100 and
                            seq_id < 20):
                        reset_reason = "seq_id_rewind=%d->%d" % (prev_seq_id, seq_id)
                    if reset_reason is not None:
                        reset_session(reset_reason)
                    last_rx_mono = now_rx_mono
                    prev_seq_id = seq_id
                    if msg_type == 2:
                        if channel == 0:
                            raw_chunks += 1
                        elif channel == 1:
                            det_chunks += 1
                    key = (msg_type, channel, seq_id)
                    entry = pending.get(key)
                    if entry is None:
                        if len(pending) >= 16:
                            oldest = min(pending.keys(),
                                         key=lambda k: pending[k]["last_update"])
                            del pending[oldest]
                            incomplete_dropped += 1
                        entry = {"total": total_chunks, "parts": {},
                                 "last_update": time.monotonic()}
                        pending[key] = entry
                    entry["last_update"] = time.monotonic()
                    entry["parts"][chunk_idx] = data[
                        RERUN_HEADER_STRUCT.size:
                        RERUN_HEADER_STRUCT.size + payload_len]
                    if (len(entry["parts"]) == entry["total"] and
                            all(i in entry["parts"] for i in range(entry["total"]))):
                        payload = b"".join(entry["parts"][i]
                                           for i in range(entry["total"]))
                        del pending[key]
                        if msg_type == 1 and len(payload) == FRAME_SIZE:
                            try:
                                frame = decode_frame(payload)
                                if (prev_rx_now_ns is not None and
                                        frame["now_ns"] - prev_rx_now_ns < -500_000_000):
                                    reset_session(
                                        "now_ns_rewind=%.3fs" %
                                        ((frame["now_ns"] - prev_rx_now_ns) * 1e-9))
                                rx_frames += 1
                                actual_dt_ms = 0.0
                                if prev_rx_now_ns is not None:
                                    actual_dt_ms = (frame["now_ns"] - prev_rx_now_ns) * 1e-6
                                prev_rx_now_ns = frame["now_ns"]
                                if latest_frame is not None:
                                    dropped_frames += 1
                                latest_frame = (frame, actual_dt_ms)
                            except Exception as exc:
                                print("[WARN] frame decode failed: %s" % exc, flush=True)
                        elif msg_type == 2:
                            if channel == 0:
                                latest_raw_img = payload
                                raw_img += 1
                            elif channel == 1:
                                latest_det_img = payload
                                det_img += 1

            now = time.monotonic()
            cleanup_pending(now)
            if latest_frame is not None:
                min_period = (1.0 / ui_hz) if ui_hz > 0.0 else 0.0
                if (ui_hz <= 0.0 or last_log_mono is None or
                        now - last_log_mono >= min_period):
                    frame, actual_dt_ms = latest_frame
                    logger.log_frame(frame, viewer_now(),
                                     loop_dt_ms_override=actual_dt_ms)
                    ui_frames += 1
                    last_log_mono = now
                    latest_frame = None
            if latest_raw_img is not None:
                logger.log_image("camera/raw", latest_raw_img, viewer_now())
                latest_raw_img = None
            if latest_det_img is not None:
                logger.log_image("camera/detected", latest_det_img, viewer_now())
                latest_det_img = None
            if now - last_stat >= 2.0:
                print_stat()
                last_stat = now
    except KeyboardInterrupt:
        pass
    finally:
        print_stat()
        sock.close()
    return 0


def run_bbx_viewer(args):
    rr, np = _lazy_viewer_imports()
    try:
        _header, frames = read_bbx(args.bbx)
    except Exception as exc:
        sys.stderr.write("[ERROR] %s\n" % exc)
        return 1
    logger = RerunLogger(rr, np, args.save, args.headless,
                         theta_alpha=getattr(args, "theta_smooth", 0.2),
                         memory_limit=getattr(args, "memory_limit", "256MB"))
    if not frames:
        print("[WARN] bbx contains no frames")
        return 0
    first_now = frames[0]["now_ns"]
    for frame in frames:
        t_sec = (frame["now_ns"] - first_now) * 1e-9
        logger.log_frame(frame, t_sec)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="REAL Rerun UDP/BBX viewer")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--listen", help="UDP listen address host:port")
    group.add_argument("--bbx", help="offline .bbx file path")
    group.add_argument("--verify-bbx", dest="verify_bbx",
                       help="decode .bbx and verify layout/3D geometry without rerun")
    parser.add_argument("--save", help="optional save output .rrd path")
    parser.add_argument("--headless", action="store_true",
                        help="do not spawn Rerun viewer window")
    parser.add_argument("--ui-hz", type=float, default=20.0,
                        help="max live curves/world render rate in Hz (<=0 unlimited)")
    parser.add_argument("--theta-smooth", type=float, default=0.2,
                        help="3D enemy heading circular smoothing alpha in (0, 1]")
    parser.add_argument("--memory-limit", type=str, default="256MB",
                        help="Rerun viewer rolling memory limit (e.g. 256MB, 512MB, 1GB; 0/empty=default)")
    args = parser.parse_args(argv)
    if not (0.0 < args.theta_smooth <= 1.0):
        parser.error("--theta-smooth must be in (0, 1]")

    if args.verify_bbx:
        return run_verify_bbx(args.verify_bbx)
    try:
        if args.listen:
            return run_listen(args)
        return run_bbx_viewer(args)
    except Exception as exc:
        sys.stderr.write("[ERROR] %s\n" % exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
