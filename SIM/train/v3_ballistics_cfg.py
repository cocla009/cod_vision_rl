"""
Single source of truth for V3 ballistic / plate-selection constants.

Shared by ``SIM/train/v3_networks.py`` (ONNX-native differentiable 4-plate
ballistics + hysteresis selector) and ``SIM/train/v3_losses.py``
(``extract_step_gt_labels``) so training labels, the neural-physics policy
and the zero-retrain ONNX re-export CLI can never drift apart.

All defaults preserve the legacy V3.0-V3.6 / V4.1 checkpoint semantics
(pitch limits -10 deg ~ +45 deg, nominal bullet speed 24.5 m/s, air drag
0.019 1/m, gravity 9.81 m/s^2, muzzle forward 0.236 m, hysteresis 0.26 / 0.48
/ 0.16 / 0.055 @ slow_w_max=2.5).  Overrides (e.g. real-robot pitch limits
-28 deg ~ +32 deg) can be supplied via ``BallisticsSelectConfig(...)`` or the
``export_v3_onnx_cli.py`` CLI.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class BallisticsSelectConfig:
    """Shared ballistic and plate-selection constants (single source of truth)."""

    # --- Exterior ballistics / launch geometry ---
    v_bullet_nom: float = 24.5          # nominal bullet speed (m/s)
    air_drag_k_nom: float = 0.019       # nominal linear-ish air drag (1/m)
    gravity_ms2: float = 9.81           # gravity (m/s^2)
    muzzle_fwd_m: float = 0.236         # muzzle forward offset from pitch pivot (m)

    # --- Pitch hard limits (gimbal elevation command clamp) ---
    pitch_min_rad: float = math.radians(-10.0)
    pitch_max_rad: float = math.radians(45.0)

    # --- Plate visibility (frontality incidence angle threshold) ---
    cos_inc_65: float = math.cos(math.radians(65.0))

    # --- Low-speed plate-selection hysteresis / front gate ---
    slow_w_max: float = 2.5             # low-speed weight cutoff |omega| (rad/s)
    hyst_gain: float = 0.26             # hysteresis bonus gain
    hyst_front_lo: float = 0.48         # front gate lower edge on cos_inc
    hyst_front_span: float = 0.16       # front gate ramp span
    hyst_ang_sigma: float = 0.055       # angular-error Gaussian sigma (rad)


# Default singleton used by v3_networks / v3_losses (kept mutable-friendly: pass
# explicit overrides to BallisticsSelectConfig or function kwargs instead of editing).
DEFAULT_BALLISTICS_CFG = BallisticsSelectConfig()

# Convenience aliases for callers that prefer plain module-level constants.
V_BULLET_NOM = DEFAULT_BALLISTICS_CFG.v_bullet_nom
AIR_DRAG_K_NOM = DEFAULT_BALLISTICS_CFG.air_drag_k_nom
GRAVITY_MS2 = DEFAULT_BALLISTICS_CFG.gravity_ms2
MUZZLE_FWD_M = DEFAULT_BALLISTICS_CFG.muzzle_fwd_m
PITCH_MIN_RAD = DEFAULT_BALLISTICS_CFG.pitch_min_rad
PITCH_MAX_RAD = DEFAULT_BALLISTICS_CFG.pitch_max_rad
COS_INC_65 = DEFAULT_BALLISTICS_CFG.cos_inc_65
SLOW_W_MAX = DEFAULT_BALLISTICS_CFG.slow_w_max
HYST_GAIN = DEFAULT_BALLISTICS_CFG.hyst_gain
HYST_FRONT_LO = DEFAULT_BALLISTICS_CFG.hyst_front_lo
HYST_FRONT_SPAN = DEFAULT_BALLISTICS_CFG.hyst_front_span
HYST_ANG_SIGMA = DEFAULT_BALLISTICS_CFG.hyst_ang_sigma

# Constructor / CLI upper bound for dt_aim_ff (relaxed from 0.08 s to cover
# real-robot ~60-90 ms bare Yaw lag baseline).
DT_AIM_FF_MAX_S = 0.15
