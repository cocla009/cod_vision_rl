"""
Unit tests for the TASK-029 P2 Real2Sim foundation:

  1. Configuration drift guard: v3_ballistics_cfg.DEFAULT_BALLISTICS_CFG,
     v3_networks.py and v3_losses.py shared constants are identical.
  2. 1 ms sub-step action communication delay queue in RMAutoAimEnv:
     with action_delay_ms=[4.0, 4.0], the first 4 x 1 ms substeps execute the old
     command and the 5th substep (t=4 ms) switches exactly to the new command.
  3. Asymmetric yaw Coulomb friction (pos/neg) and optional 15 Hz accelerometer
     first-order LPF (attenuates 50 Hz vibration, never alters g_body).
  4. 1 kHz frequency diagnostics in verify/eval_real2sim_diag.py: synthetic
     0.9 Hz / 10.9 Hz tones yield accurate PSD peak/band extraction; synthetic
     cross-correlation lag estimation is accurate too.

Run:
  PYTHONPATH=SIM ~/miniconda3/envs/airplan_SIM/bin/python SIM/tests/test_real2sim_foundation.py
"""
from __future__ import annotations

import copy
import inspect
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from sim.auto_aim_env import RMAutoAimEnv
from sim.dm4310_gimbal import DM4310GimbalSim
from sim.math_utils import wrap_angle
from verify.eval_real2sim_diag import compute_psd_metrics, estimate_lag_ms, welch_psd


def load_cfgs() -> tuple[dict, dict]:
    with open(ROOT / "configs" / "robot_config.yaml", encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(ROOT / "configs" / "train_config.yaml", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    return robot_cfg, train_cfg


def test_config_drift() -> None:
    """All shared ballistics / plate-selection constants must match single source of truth."""
    from train import v3_ballistics_cfg as bcfg
    from train import v3_losses as v3l
    from train import v3_networks as v3n

    cfg = bcfg.DEFAULT_BALLISTICS_CFG
    assert isinstance(cfg, bcfg.BallisticsSelectConfig)

    # Single-source aliases in v3_ballistics_cfg itself
    alias_pairs = {
        "v_bullet_nom": "V_BULLET_NOM",
        "air_drag_k_nom": "AIR_DRAG_K_NOM",
        "gravity_ms2": "GRAVITY_MS2",
        "muzzle_fwd_m": "MUZZLE_FWD_M",
        "pitch_min_rad": "PITCH_MIN_RAD",
        "pitch_max_rad": "PITCH_MAX_RAD",
        "cos_inc_65": "COS_INC_65",
        "slow_w_max": "SLOW_W_MAX",
        "hyst_gain": "HYST_GAIN",
        "hyst_front_lo": "HYST_FRONT_LO",
        "hyst_front_span": "HYST_FRONT_SPAN",
        "hyst_ang_sigma": "HYST_ANG_SIGMA",
    }
    for field, alias in alias_pairs.items():
        val = getattr(cfg, field)
        assert getattr(bcfg, alias) == val, f"v3_ballistics_cfg.{alias} drift"
        assert getattr(v3n, alias) == val, f"v3_networks.{alias} drift: {getattr(v3n, alias)} != {val}"

    # v3_losses shares the same config object & constant
    assert v3l._BALLISTICS_CFG == cfg, "v3_losses._BALLISTICS_CFG drifted from DEFAULT_BALLISTICS_CFG"
    assert v3l.COS_INC_65 == cfg.cos_inc_65, "v3_losses.COS_INC_65 drift"
    assert v3n.DT_AIM_FF_MAX_S == bcfg.DT_AIM_FF_MAX_S, "DT_AIM_FF_MAX_S drift"
    assert v3n._BALLISTICS_CFG == cfg, "v3_networks._BALLISTICS_CFG drifted"

    # Function default arguments that mirror shared constants must also match
    shared_defaults = {
        "slow_w_max": cfg.slow_w_max,
        "hyst_gain": cfg.hyst_gain,
        "v_bullet_nom": cfg.v_bullet_nom,
        "pitch_min_rad": cfg.pitch_min_rad,
        "pitch_max_rad": cfg.pitch_max_rad,
    }
    for mod in (v3n, v3l):
        checked = 0
        for _name, obj in vars(mod).items():
            if not inspect.isfunction(obj) or obj.__module__ != mod.__name__:
                continue
            sig = inspect.signature(obj)
            for pname, expected in shared_defaults.items():
                if pname not in sig.parameters:
                    continue
                default = sig.parameters[pname].default
                if default is inspect.Parameter.empty or default is None:
                    continue
                assert abs(float(default) - float(expected)) < 1e-12, (
                    f"{mod.__name__}.{obj.__name__} default {pname}={default} != {expected}"
                )
                checked += 1
        assert checked > 0, f"Expected at least one shared-default check in {mod.__name__}"

    print(
        "[PASS] Config drift | "
        f"v_bullet={cfg.v_bullet_nom} k_drag={cfg.air_drag_k_nom} "
        f"hyst={cfg.hyst_front_lo}/{cfg.hyst_front_span} shared constants identical"
    )


def test_substep_delay_queue() -> None:
    """Verify 4 ms delay: 4 substeps old command, 5th substep exact switch (t=4 ms)."""
    rc, tc = load_cfgs()
    tc = copy.deepcopy(tc)
    tc["domain_randomization"]["action_delay_ms"] = [4.0, 4.0]
    dev = torch.device("cpu")
    torch.manual_seed(7)

    n_envs = 4
    env = RMAutoAimEnv(rc, tc, num_envs=n_envs, device=dev, force_stage=4)

    # Fix a deterministic static flat cell with full drift scale so delay is exactly 4 ms.
    def fixed_params(n: int):
        return {
            "ego_modes": torch.zeros(n, dtype=torch.long),
            "tgt_modes": torch.zeros(n, dtype=torch.long),
            "dist_range": (2.5, 2.5),
            "ego_v_max": 0.0,
            "ego_w_max": 0.0,
            "tgt_v_max": 0.0,
            "tgt_w_max": 0.0,
            "dr_scale": 1.0,
            "dist_far_frac": 0.0,
        }

    env.curriculum.sample_reset_params = fixed_params
    env.reset_all()

    assert env.act_delay_substeps.shape == (n_envs,)
    assert torch.all(env.act_delay_substeps == 4), (
        f"Expected exact 4 ms substep delay for [4.0, 4.0], got {env.act_delay_substeps.tolist()}"
    )
    assert torch.all(env.act_delay_steps == 0), (
        f"Expected act_delay_steps == 4 // 10 == 0, got {env.act_delay_steps.tolist()}"
    )
    assert env.act_delay_sub_buf.ndim == 3 and env.act_delay_sub_buf.shape[0] == n_envs
    assert env.act_delay_sub_buf.shape[2] == 2

    # Reset gimbal to a clean known pose and settle the buffer with two zero-action steps.
    env.gimbal.yaw.fill_(0.0)
    env.gimbal.pitch.fill_(0.0)
    env.gimbal.yaw_vel.fill_(0.0)
    env.gimbal.pitch_vel.fill_(0.0)
    env.gimbal.tau_yaw.fill_(0.0)
    env.gimbal.tau_pitch.fill_(0.0)
    env.gimbal.prev_yaw_des.fill_(0.0)
    env.gimbal.prev_pitch_des.fill_(0.0)
    env.gimbal.yaw_vel_ff.fill_(0.0)
    env.gimbal.pitch_vel_ff.fill_(0.0)
    env.gimbal.enable_trace = True
    env.gimbal.pop_trace()
    zero_act = torch.zeros((n_envs, 3), device=dev)
    env.step(zero_act)
    env.step(zero_act)
    prev_trace = env.gimbal.pop_trace()  # trace of the two zero-action steps
    old_yaw = prev_trace[-1, 5].item()
    old_pitch = prev_trace[-1, 6].item()

    yaw_before = env.gimbal.yaw[0].item()
    pitch_before = env.gimbal.pitch[0].item()
    step_act = torch.zeros((n_envs, 3), device=dev)
    step_act[:, 0] = 0.5
    step_act[:, 1] = 0.2
    env.step(step_act)
    trace = env.gimbal.pop_trace()
    assert trace.shape == (10, 7), f"Expected 10 x 1 ms trace rows for env0, got {tuple(trace.shape)}"

    expected_new_yaw = wrap_angle(
        torch.tensor(yaw_before) + env.act_scale_yaw * 0.5
    ).item()
    ego_tilt = env.arena.ego_pitch_tilt[0].item()
    expected_new_pitch = float(
        torch.clamp(
            torch.tensor(pitch_before) + env.act_scale_pitch * 0.2,
            ego_tilt + env.gimbal.pitch_soft_min,
            ego_tilt + env.gimbal.pitch_soft_max,
        ).item()
    )
    assert abs((wrap_angle(trace[3, 5]) - old_yaw).item()) < 1e-5, (
        f"Substep 3 (t=3ms) must still use old yaw cmd {old_yaw}, got {trace[3,5].item()}"
    )
    assert abs((wrap_angle(trace[4, 5]) - expected_new_yaw).item()) < 1e-5, (
        f"Substep 4 (t=4ms) must switch to new yaw cmd {expected_new_yaw}, got {trace[4,5].item()}"
    )
    for s in range(4):
        assert abs((wrap_angle(trace[s, 5]) - old_yaw).item()) < 1e-5, f"yaw_des substep {s} not old cmd"
        assert abs((trace[s, 6] - old_pitch).item()) < 1e-5, f"pitch_des substep {s} not old cmd"
    for s in range(4, 10):
        assert abs((wrap_angle(trace[s, 5]) - expected_new_yaw).item()) < 1e-5, (
            f"yaw_des substep {s} not new cmd"
        )
        assert abs((trace[s, 6] - expected_new_pitch).item()) < 1e-5, (
            f"pitch_des substep {s} not new cmd {expected_new_pitch}, got {trace[s,6].item()}"
        )
    # Ensure the step was actually observable (not a degenerate no-op)
    assert abs(expected_new_yaw - old_yaw) > 0.05
    assert abs(expected_new_pitch - old_pitch) > 1e-3

    # pop_trace clears the buffer
    assert env.gimbal.pop_trace().shape == (0, 7)

    print(
        "[PASS] 1 ms sub-step delay | "
        f"delay=4ms | switch at substep idx={int(torch.where(trace[:,5] > 0.05)[0][0])} (t=4ms) | "
        f"yaw_cmd {old_yaw:.3f}->{expected_new_yaw:.3f} rad"
    )


def test_asym_friction_and_accel_lpf() -> None:
    """Asymmetric yaw Coulomb friction + optional 15 Hz accel LPF (g_body untouched)."""
    rc, tc = load_cfgs()
    base_dr = copy.deepcopy(tc["domain_randomization"])
    base_dr["enabled"] = False

    # ---- 1) Asymmetric yaw Coulomb friction ----
    dr_asym = copy.deepcopy(base_dr)
    dr_asym["coulomb_friction_yaw_pos_nm"] = 0.173
    dr_asym["coulomb_friction_yaw_neg_nm"] = 0.134
    dr_asym["accel_lpf_hz"] = 0.0
    dev = torch.device("cpu")
    g = DM4310GimbalSim(2, rc, dr_asym, dev)
    ids = torch.arange(2)
    g.reset(ids, torch.zeros(2), torch.zeros(2), dr_scale=1.0)
    assert torch.allclose(g.fc_yaw_pos, torch.full((2,), 0.173), atol=1e-6)
    assert torch.allclose(g.fc_yaw_neg, torch.full((2,), 0.134), atol=1e-6)

    # Isolate friction: zero controller gains/damping, pure positive vs negative velocity.
    g.kp_yaw.fill_(0.0)
    g.kd_yaw.fill_(0.0)
    g.bv_yaw.fill_(0.0)
    g.slip_ring_c.fill_(0.0)
    g.J_yaw.fill_(g.J_yaw_nom)
    g.yaw_vel_ff.fill_(0.0)
    g.prev_yaw_des.fill_(0.0)
    g.yaw.fill_(0.0)
    g.pitch.fill_(0.0)
    g.pitch_vel.fill_(0.0)
    g.yaw_vel = torch.tensor([+1.0, -1.0], device=dev)
    zeros = torch.zeros(2, device=dev)
    g.step_substeps(
        zeros, zeros, zeros, zeros, zeros, zeros, dt_sub=0.001, num_substeps=1
    )
    acc_pos = (g.yaw_vel[0].item() - 1.0) / 0.001
    acc_neg = (g.yaw_vel[1].item() + 1.0) / 0.001
    tanh15 = math.tanh(15.0)
    exp_pos = -0.173 * tanh15 / g.J_yaw_nom
    exp_neg = +0.134 * tanh15 / g.J_yaw_nom
    assert abs(acc_pos - exp_pos) < 1e-4, f"Positive-dir friction mismatch: {acc_pos} vs {exp_pos}"
    assert abs(acc_neg - exp_neg) < 1e-4, f"Negative-dir friction mismatch: {acc_neg} vs {exp_neg}"
    assert abs(acc_pos) > abs(acc_neg) * 1.2, "Asymmetric friction did not take effect"

    # Absent optional keys -> symmetric legacy fallback
    g_sym = DM4310GimbalSim(2, rc, base_dr, dev)
    g_sym.reset(ids, torch.zeros(2), torch.zeros(2), dr_scale=1.0)
    assert not g_sym._asym_yaw_friction
    assert torch.equal(g_sym.fc_yaw_pos, g_sym.fc_yaw)
    assert torch.equal(g_sym.fc_yaw_neg, g_sym.fc_yaw)

    # ---- 2) Optional 15 Hz accelerometer first-order LPF ----
    dr_lpf = copy.deepcopy(base_dr)
    dr_lpf["accel_lpf_hz"] = 15.0
    dr_off = copy.deepcopy(base_dr)
    dr_off["accel_lpf_hz"] = 0.0
    g_lpf = DM4310GimbalSim(1, rc, dr_lpf, dev, dt=0.01)
    g_off = DM4310GimbalSim(1, rc, dr_off, dev, dt=0.01)
    one = torch.arange(1)
    g_lpf.reset(one, torch.zeros(1), torch.zeros(1), dr_scale=1.0)
    g_off.reset(one, torch.zeros(1), torch.zeros(1), dr_scale=1.0)
    for gb in (g_lpf, g_off):
        gb.accel_noise_std.fill_(0.0)
        gb.accel_bias.zero_()
        gb.gyro_noise_std.fill_(0.0)
        gb.gyro_bias.zero_()
        gb.yaw.fill_(0.0)
        gb.pitch.fill_(0.0)

    assert abs(g_off.accel_lpf_hz) == 0.0
    assert abs(g_lpf.accel_lpf_hz - 15.0) < 1e-12

    n_steps = 200  # 2.0 s at 100 Hz
    amp = 2.0
    raw_z = []
    filt_z = []
    g_body_lpf = []
    g_body_off = []
    zeros1 = torch.zeros(1, device=dev)
    for k in range(n_steps):
        t = k * 0.01
        # 50 Hz vibration (cos avoids the zero-sampling pitfall at fs=100 Hz)
        az = amp * math.cos(2.0 * math.pi * 50.0 * t)
        acc_w = torch.tensor([[0.0, 0.0, az]], device=dev)
        out_off = g_off.get_imu_and_encoders(zeros1, zeros1, zeros1, acc_w, dt=0.01)
        out_lpf = g_lpf.get_imu_and_encoders(zeros1, zeros1, zeros1, acc_w, dt=0.01)
        raw_z.append(out_off["accel"][0, 2].item())
        filt_z.append(out_lpf["accel"][0, 2].item())
        g_body_off.append(out_off["g_body"].clone())
        g_body_lpf.append(out_lpf["g_body"].clone())
        assert torch.equal(out_off["g_body"], out_lpf["g_body"]), "Accel LPF must never alter g_body"

    raw_arr = np.asarray(raw_z[n_steps // 4 :], dtype=np.float64)
    filt_arr = np.asarray(filt_z[n_steps // 4 :], dtype=np.float64)
    raw_rms = float(np.sqrt(np.mean((raw_arr - raw_arr.mean()) ** 2)))
    filt_rms = float(np.sqrt(np.mean((filt_arr - filt_arr.mean()) ** 2)))
    assert raw_rms > 1.0, f"Unfiltered 50 Hz vibration unexpectedly tiny: {raw_rms}"
    assert filt_rms < 0.60 * raw_rms, (
        f"15 Hz accel LPF did not significantly attenuate 50 Hz vibration: {filt_rms:.3f} vs {raw_rms:.3f}"
    )
    assert abs(float(raw_arr.mean()) - 9.81) < 0.05 and abs(float(filt_arr.mean()) - 9.81) < 0.05
    # g_body identical across all steps
    assert torch.equal(torch.stack(g_body_off), torch.stack(g_body_lpf))

    print(
        "[PASS] Asym friction & 15 Hz accel LPF | "
        f"acc(+)= {acc_pos:.2f} acc(-)= {acc_neg:.2f} rad/s^2 | "
        f"50Hz RMS raw={raw_rms:.3f} -> lpf={filt_rms:.3f} ({filt_rms / raw_rms:.2f}x) | g_body unchanged"
    )


def test_frequency_diagnostics() -> None:
    """Synthetic 0.9 Hz / 10.9 Hz tones verify PSD band/peak extraction and lag estimation."""
    fs = 1000.0
    duration = 8.0
    t = np.arange(int(round(duration * fs)), dtype=np.float64) / fs
    low_tone = 1.0 * np.sin(2.0 * np.pi * 0.9 * t)
    high_tone = 0.5 * np.sin(2.0 * np.pi * 10.9 * t)
    sig = low_tone + high_tone

    m = compute_psd_metrics(sig, fs=fs)
    assert abs(m["peak_0p9hz_freq_hz"] - 0.9) < 0.05, (
        f"0.9 Hz peak frequency error: {m['peak_0p9hz_freq_hz']}"
    )
    assert abs(m["peak_10p9hz_freq_hz"] - 10.9) < 0.15, (
        f"10.9 Hz peak frequency error: {m['peak_10p9hz_freq_hz']}"
    )
    # Expected variance A^2/2: low = 0.5, high = 0.125
    assert abs(m["band_0p5_2hz_energy"] - 0.5) < 0.15 * 0.5, (
        f"0.9 Hz band energy inaccurate: {m['band_0p5_2hz_energy']}"
    )
    assert abs(m["band_6_20hz_energy"] - 0.125) < 0.20 * 0.125, (
        f"10.9 Hz band energy inaccurate: {m['band_6_20hz_energy']}"
    )
    assert m["peak_0p9hz_psd"] > m["peak_10p9hz_psd"] > 0.0

    # Pure low tone must have negligible high-band energy and vice versa
    m_low = compute_psd_metrics(low_tone, fs=fs)
    m_high = compute_psd_metrics(high_tone, fs=fs)
    assert m_low["band_6_20hz_energy"] < 1e-3 * m_low["band_0p5_2hz_energy"]
    assert m_high["band_0p5_2hz_energy"] < 1e-2 * m_high["band_6_20hz_energy"]

    # PSD peak scales quadratically with amplitude (2x amplitude -> 4x PSD peak)
    m_low_x2 = compute_psd_metrics(2.0 * low_tone, fs=fs)
    ratio = m_low_x2["peak_0p9hz_psd"] / max(m_low["peak_0p9hz_psd"], 1e-30)
    assert abs(ratio - 4.0) < 0.08 * 4.0, f"PSD amplitude scaling off: {ratio}"

    # One-sided PSD total integral equals signal variance
    freqs, psd = welch_psd(sig, fs=fs)
    df = float(freqs[1] - freqs[0])
    total_var = float(np.sum(psd) * df)
    assert abs(total_var - 0.625) < 0.15 * 0.625, f"PSD Parseval mismatch: {total_var}"

    # Synthetic cross-correlation lag: yaw lags yaw_des by exactly 7 ms
    des = np.sin(2.0 * np.pi * 3.0 * t) + 0.4 * np.sin(2.0 * np.pi * 0.9 * t)
    delay_samples = 7
    yaw = np.concatenate([np.zeros(delay_samples), des[:-delay_samples]])
    lag_ms = estimate_lag_ms(des, yaw, fs=fs, max_lag_ms=50.0)
    assert abs(lag_ms - 7.0) < 1.0, f"Lag estimate inaccurate: {lag_ms} ms"
    lag0 = estimate_lag_ms(des, des, fs=fs, max_lag_ms=50.0)
    assert abs(lag0) < 0.5, f"Zero-lag estimate inaccurate: {lag0} ms"

    print(
        "[PASS] 1 kHz diagnostics | "
        f"peaks {m['peak_0p9hz_freq_hz']:.3f}Hz/{m['peak_10p9hz_freq_hz']:.3f}Hz | "
        f"bandE low={m['band_0p5_2hz_energy']:.3f} high={m['band_6_20hz_energy']:.3f} | "
        f"amp2x PSD ratio={ratio:.2f} | lag={lag_ms:.2f}ms"
    )


if __name__ == "__main__":
    test_config_drift()
    test_substep_delay_queue()
    test_asym_friction_and_accel_lpf()
    test_frequency_diagnostics()
    print("\nALL REAL2SIM FOUNDATION TESTS PASSED")
