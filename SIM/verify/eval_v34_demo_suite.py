"""
Fixed-Seed Headless V3.4 Demo Verification Suite (C-09, C-10, C-11 Verifier).

Measures on identical fixed seeds across BOTH use_dr=False and use_dr=True:
  1. C-09 (Static_45deg_3.9m, 10s): 45-deg oblique static target plate-chatter jump count (|delta est_lead_dyaw| > 2.5 deg), Hit%, HPS, Err.
  2. C-10 (ModeSwitch_S5_Sp8_St8, 21s): continuous Static(5s) -> Spin 7.5(8s) -> Strafe(8s) within [0.8, 5.0] m:
     - Spin transient [5.5s, 6.5s] mean |est_w - 7.5| (C-10 target <= 1.2 rad/s)
     - Strafe transient [13.5s, 14.5s] mean |est_w| (C-10 target <= 0.8 rad/s)
     - Per-phase Hit% & overall Hit%
  3. C-11 (0-5m 4-Mode Suite, [0.8, 5.0] m): Static_3.9m(10s), Spin_3.9m_7.5rad(15s), Strafe_0_5m(15s), SpinStrafe_0_5m(15s) -> overall Hit%, per-mode Hit%/HPS/Err.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from verify.interactive_demo import InteractivePlayground


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _init_pg_0_5m(pg: InteractivePlayground, seed: int) -> None:
    _set_seed(seed)
    pg.reset_scene()
    pg.auto_aim_on = True
    pg.require_space_fire = False
    pg.control_who = "EGO"
    pg.man_ego_v_body[:] = 0.0
    pg.man_ego_w0 = 0.0
    pg.is_rect_enemy = True
    pg.enemy_cls = 0
    pg.terrain_idx = 0
    pg.apply_geometry_and_terrain()


def run_c09_static_45deg(pg: InteractivePlayground, seed: int, duration_s: float = 10.0) -> dict[str, float]:
    _init_pg_0_5m(pg, seed)
    pg.enemy_ai_mode = 0
    pg.arena.tgt_pos[0, :2] = torch.tensor([3.88, 0.0])
    # Exact 45 deg oblique angle where two adjacent armor plates have nearly equal cos_inc
    pg.arena.tgt_yaw[0] = math.radians(45.0)

    n_steps = int(round(duration_s / pg.dt))
    warmup = 50
    prev_edy = None
    big_jumps = 0
    errs = []
    for i in range(n_steps):
        pg.step_100hz()
        edy = math.degrees(float(pg.last_est[13]) * 0.20) if len(pg.last_est) >= 15 else 0.0
        if i >= warmup:
            errs.append(float(pg.last_ang_err_deg))
            if prev_edy is not None and abs(edy - prev_edy) > 2.5:
                big_jumps += 1
        prev_edy = edy

    pg.require_space_fire = True
    for _ in range(35):
        pg.step_100hz()

    return {
        "jumps_gt_2p5deg": float(big_jumps),
        "shots": float(pg.total_shots),
        "hits": float(pg.total_hits),
        "hit_pct": 100.0 * pg.total_hits / max(pg.total_shots, 1),
        "hps": pg.total_hits / duration_s,
        "err_mean": float(np.mean(errs)),
    }


def run_c10_mode_switch(pg: InteractivePlayground, seed: int) -> dict[str, float]:
    _init_pg_0_5m(pg, seed)
    pg.arena.tgt_pos[0, :2] = torch.tensor([3.88, 0.0])
    pg.arena.tgt_yaw[0] = 0.0
    pg.enemy_ai_mode = 0

    spin_tr_errs = []
    strafe_tr_errs = []
    phase_shots = {}
    phase_hits = {}
    prev_sh, prev_hi = 0, 0

    for step_i in range(2100):  # 5s Static + 8s Spin + 8s Strafe = 21.0s
        t = step_i * 0.01
        if step_i == 500:
            phase_shots["static"] = pg.total_shots - prev_sh
            phase_hits["static"] = pg.total_hits - prev_hi
            prev_sh, prev_hi = pg.total_shots, pg.total_hits
            pg.enemy_ai_mode = 1
            pg.enemy_ai_next_t = 0.0
        elif step_i == 1300:
            phase_shots["spin"] = pg.total_shots - prev_sh
            phase_hits["spin"] = pg.total_hits - prev_hi
            prev_sh, prev_hi = pg.total_shots, pg.total_hits
            pg.enemy_ai_mode = 2
            pg.enemy_ai_next_t = 0.0

        pg.step_100hz()
        est_w = float(pg.last_est[6]) * 12.0 if len(pg.last_est) >= 7 else 0.0
        tgt_w = float(pg.arena.tgt_yaw_vel[0])
        if 5.50 <= t < 6.50:
            spin_tr_errs.append(abs(est_w - tgt_w))
        elif 13.50 <= t < 14.50:
            strafe_tr_errs.append(abs(est_w - 0.0))

    pg.require_space_fire = True
    for _ in range(35):
        pg.step_100hz()
    phase_shots["strafe"] = pg.total_shots - prev_sh
    phase_hits["strafe"] = pg.total_hits - prev_hi

    return {
        "spin_tr_w_mae": float(np.mean(spin_tr_errs)),
        "strafe_tr_w_mae": float(np.mean(strafe_tr_errs)),
        "static_hit_pct": 100.0 * phase_hits["static"] / max(phase_shots["static"], 1),
        "spin_hit_pct": 100.0 * phase_hits["spin"] / max(phase_shots["spin"], 1),
        "strafe_hit_pct": 100.0 * phase_hits["strafe"] / max(phase_shots["strafe"], 1),
        "all_hit_pct": 100.0 * pg.total_hits / max(pg.total_shots, 1),
        "all_hits": float(pg.total_hits),
        "all_shots": float(pg.total_shots),
    }


def run_c11_0_5m_mode(pg: InteractivePlayground, ai_mode: int, seed: int, duration_s: float) -> dict[str, float]:
    _init_pg_0_5m(pg, seed)
    pg.enemy_ai_mode = ai_mode
    pg.arena.tgt_pos[0, :2] = torch.tensor([3.88 if ai_mode in (0, 1) else 3.20, 0.0])
    pg.enemy_ai_next_t = 0.0

    n_steps = int(round(duration_s / pg.dt))
    errs = []
    dists = []
    for i in range(n_steps):
        pg.step_100hz()
        if i >= 50:
            errs.append(float(pg.last_ang_err_deg))
            dists.append(float(torch.linalg.norm(pg.arena.tgt_pos[0, :2] - pg.arena.ego_pos[0, :2])))

    pg.require_space_fire = True
    for _ in range(35):
        pg.step_100hz()

    return {
        "shots": float(pg.total_shots),
        "hits": float(pg.total_hits),
        "hit_pct": 100.0 * pg.total_hits / max(pg.total_shots, 1),
        "hps": pg.total_hits / duration_s,
        "sps": pg.total_shots / duration_s,
        "err_mean": float(np.mean(errs)),
        "dist_mean": float(np.mean(dists)),
    }


def evaluate_model(model_path: str, seeds: list[int]) -> dict:
    out = {}
    for use_dr in (False, True):
        key = "use_dr_True" if use_dr else "use_dr_False"
        pg = InteractivePlayground(model_path, use_dr=use_dr, log_path=None, min_dist=0.8, max_dist=5.0)
        c09_list = [run_c09_static_45deg(pg, s, 10.0) for s in seeds]
        c10_list = [run_c10_mode_switch(pg, s) for s in seeds]
        c11_modes = {}
        tot_h, tot_s = 0.0, 0.0
        for ai_mode, name, dur in [(0, "Static", 10.0), (1, "Spin", 15.0), (2, "Strafe", 15.0), (3, "SpinStrafe", 15.0)]:
            ml = [run_c11_0_5m_mode(pg, ai_mode, s, dur) for s in seeds]
            agg = {k: float(np.mean([r[k] for r in ml])) for k in ml[0]}
            c11_modes[name] = agg
            tot_h += sum(r["hits"] for r in ml)
            tot_s += sum(r["shots"] for r in ml)

        out[key] = {
            "C09_Static45": {k: float(np.mean([r[k] for r in c09_list])) for k in c09_list[0]},
            "C10_ModeSwitch": {k: float(np.mean([r[k] for r in c10_list])) for k in c10_list[0]},
            "C11_0_5m": {
                "overall_hit_pct": 100.0 * tot_h / max(tot_s, 1.0),
                "overall_hits": tot_h / len(seeds),
                "overall_shots": tot_s / len(seeds),
                "modes": c11_modes,
            },
        }
    return out


def print_report(label: str, res: dict) -> None:
    print(f"\n=== V3.4 Demo Suite (C-09 / C-10 / C-11) : {label} ===")
    for dr_k, d in res.items():
        c09 = d["C09_Static45"]
        c10 = d["C10_ModeSwitch"]
        c11 = d["C11_0_5m"]
        print(f"  [{dr_k}]")
        print(
            f"    C-09 Static_45deg | jumps(>2.5d)={c09['jumps_gt_2p5deg']:.1f} | "
            f"Hit={c09['hit_pct']:5.1f}% | HPS={c09['hps']:5.2f} | Err={c09['err_mean']:.2f}d"
        )
        print(
            f"    C-10 ModeSwitch   | SpinTr|w_err|={c10['spin_tr_w_mae']:.2f} StrafeTr|w_err|={c10['strafe_tr_w_mae']:.2f} | "
            f"Hit(St/Sp/Sr/All)={c10['static_hit_pct']:.1f}/{c10['spin_hit_pct']:.1f}/{c10['strafe_hit_pct']:.1f}/{c10['all_hit_pct']:.1f}%"
        )
        m_str = " | ".join(
            f"{k}:{v['hit_pct']:.1f}%({v['hps']:.1f}/s)" for k, v in c11["modes"].items()
        )
        print(
            f"    C-11 0-5m Suite   | OverallHit={c11['overall_hit_pct']:5.1f}% ({c11['overall_hits']:.0f}/{c11['overall_shots']:.0f}) | {m_str}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Fixed-seed V3.4 C-09/C-10/C-11 Demo Verifier")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    p.add_argument("--save_json", default="")
    args = p.parse_args()

    all_out = {}
    for mp in args.models:
        r = evaluate_model(mp, seeds=args.seeds)
        all_out[mp] = r
        print_report(mp, r)

    if args.save_json:
        sp = Path(args.save_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps({"seeds": args.seeds, "results": all_out}, indent=2), encoding="utf-8")
        print(f"\n[Saved] {sp}")


if __name__ == "__main__":
    main()
