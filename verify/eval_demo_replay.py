"""
Fixed-Seed Headless Interactive-Demo Scenario Replay Evaluator (C-13 Verifier).

Objectively measures the exact 3 failure modes reported in runs/demo_logs/session_latest.jsonl
plus Static sanity check, across BOTH use_dr=False and use_dr=True with fixed random seeds:
  1. Spin_4.5m_7.5rad   (15s): |est_w - 7.5| MAE, Hit%, HPS, ideal_err
  2. SpinStrafe_5_8m    (20s): shots in 20s, HPS, Hit%, act[2]>0 fraction, mean dist
  3. Strafe_SharpTurns  (20s): overall Hit%/HPS, reversal-frame (|dv/dt|>1.5) P90 ideal_err & signed yaw bias
  4. Static_4.5m        (10s): sanity check Hit%, HPS, ideal_err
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


def run_scenario(
    pg: InteractivePlayground,
    name: str,
    seed: int,
    duration_s: float,
) -> dict[str, float]:
    _set_seed(seed)
    pg.reset_scene()
    pg.auto_aim_on = True
    pg.require_space_fire = False  # Auto-fire gated strictly by model act[2] > 0 (<= 20 Hz)
    pg.control_who = "EGO"
    pg.man_ego_v_body[:] = 0.0
    pg.man_ego_w0 = 0.0
    pg.is_rect_enemy = True
    pg.enemy_cls = 0
    pg.terrain_idx = 0
    pg.apply_geometry_and_terrain()

    if name == "Static_4.5m":
        pg.enemy_ai_mode = 0
        pg.arena.tgt_pos[0, :2] = torch.tensor([4.5, 0.0])
    elif name == "Spin_4.5m_7.5rad":
        pg.enemy_ai_mode = 1
        pg.arena.tgt_pos[0, :2] = torch.tensor([4.5, 0.0])
    elif name == "Strafe_SharpTurns":
        pg.enemy_ai_mode = 2
        pg.arena.tgt_pos[0, :2] = torch.tensor([4.5, 0.0])
        pg.enemy_ai_next_t = 0.0
    elif name == "SpinStrafe_5_8m":
        pg.enemy_ai_mode = 3
        pg.arena.tgt_pos[0, :2] = torch.tensor([6.2, 0.0])
        pg.enemy_ai_next_t = 0.0
    else:
        raise ValueError(f"Unknown scenario: {name}")

    n_steps = int(round(duration_s / pg.dt))
    warmup_steps = 50  # 0.5s settling before steady-state error stats

    w_errs: list[float] = []
    est_ws: list[float] = []
    ideal_errs: list[float] = []
    rev_errs: list[float] = []
    signed_dyaws: list[float] = []
    dists: list[float] = []
    act2_pos = 0
    total_eval_steps = 0

    prev_v = pg.arena.tgt_vel[0, :2].numpy().copy()

    for step_i in range(n_steps):
        # For SpinStrafe_5_8m, gently bias enemy AI outward if drifting < 5.1m so test stays in 5-8m band
        if name == "SpinStrafe_5_8m":
            rel_xy = (pg.arena.tgt_pos[0, :2] - pg.arena.ego_pos[0, :2]).numpy()
            d_now = float(np.linalg.norm(rel_xy))
            if d_now < 5.1 and pg.sim_t >= pg.enemy_ai_next_t:
                rad_u = rel_xy / max(d_now, 0.1)
                tan_u = np.array([-rad_u[1], rad_u[0]], dtype=np.float32)
                side = 1.0 if np.random.rand() < 0.5 else -1.0
                v_cmd = 1.2 * rad_u + side * np.random.uniform(1.4, 2.5) * tan_u
                vm = float(np.linalg.norm(v_cmd))
                if vm > 3.0:
                    v_cmd = v_cmd * (3.0 / vm)
                pg.enemy_ai_v_cmd = v_cmd.astype(np.float32)
                pg.enemy_ai_next_t = pg.sim_t + float(np.random.uniform(1.1, 2.0))

        pg.step_100hz()

        cur_v = pg.arena.tgt_vel[0, :2].numpy().copy()
        dv_dt = float(np.linalg.norm((cur_v - prev_v) / pg.dt))
        prev_v = cur_v

        if step_i >= warmup_steps:
            total_eval_steps += 1
            d_cur = float(torch.linalg.norm(pg.arena.tgt_pos[0, :2] - pg.arena.ego_pos[0, :2]))
            dists.append(d_cur)
            tgt_w = float(pg.arena.tgt_yaw_vel[0])
            est_w = float(pg.last_est[6]) * 12.0 if len(pg.last_est) >= 7 else 0.0
            w_errs.append(abs(est_w - tgt_w))
            est_ws.append(est_w)
            ideal_errs.append(float(pg.last_ang_err_deg))
            if pg.last_lead is not None:
                signed_dyaws.append(math.degrees(float(pg.last_lead["dyaw"][0])))
            if dv_dt > 1.5:
                rev_errs.append(float(pg.last_ang_err_deg))
            if float(pg.prev_act[2]) > 0.0:
                act2_pos += 1

    # Flush remaining bullets for 0.40s with fire disabled so late shots resolve fairly
    pg.require_space_fire = True
    pg.space_trigger_timer = 0.0
    for _ in range(40):
        pg.step_100hz()

    shots = int(pg.total_shots)
    hits = int(pg.total_hits)
    hit_pct = 100.0 * hits / max(shots, 1)
    hps = hits / duration_s
    sps = shots / duration_s

    return {
        "shots": float(shots),
        "hits": float(hits),
        "hit_pct": float(hit_pct),
        "hps": float(hps),
        "sps": float(sps),
        "mean_dist": float(np.mean(dists)) if dists else 0.0,
        "w_mae": float(np.mean(w_errs)) if w_errs else 0.0,
        "est_w_mean": float(np.mean(est_ws)) if est_ws else 0.0,
        "err_mean": float(np.mean(ideal_errs)) if ideal_errs else 0.0,
        "err_p90": float(np.percentile(ideal_errs, 90)) if ideal_errs else 0.0,
        "rev_err_p90": float(np.percentile(rev_errs, 90)) if rev_errs else (float(np.percentile(ideal_errs, 90)) if ideal_errs else 0.0),
        "rev_frames": float(len(rev_errs)),
        "signed_dyaw_mean": float(np.mean(signed_dyaws)) if signed_dyaws else 0.0,
        "act2_pos_pct": 100.0 * act2_pos / max(total_eval_steps, 1),
    }


def evaluate_model(
    model_path: str,
    seeds: list[int],
    dr_modes: list[bool],
) -> dict[str, dict[str, dict[str, float]]]:
    scenarios = [
        ("Static_4.5m", 10.0),
        ("Spin_4.5m_7.5rad", 15.0),
        ("Strafe_SharpTurns", 20.0),
        ("SpinStrafe_5_8m", 20.0),
    ]
    all_out: dict[str, dict[str, dict[str, float]]] = {}
    for use_dr in dr_modes:
        dr_key = "use_dr_True" if use_dr else "use_dr_False"
        pg = InteractivePlayground(model_path, use_dr=use_dr, log_path=None, min_dist=0.6, max_dist=8.0)
        all_out[dr_key] = {}
        for sc_name, dur in scenarios:
            per_seed = [run_scenario(pg, sc_name, s, dur) for s in seeds]
            agg = {k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0]}
            all_out[dr_key][sc_name] = agg
    return all_out


def print_summary(label: str, res: dict[str, dict[str, dict[str, float]]]) -> None:
    print(f"\n=== Fixed-Seed Demo Replay (C-13) : {label} ===")
    for dr_key, sc_map in res.items():
        print(f"  [{dr_key}]")
        for sc, m in sc_map.items():
            extra = ""
            if sc == "Spin_4.5m_7.5rad":
                extra = f" | |w_err|={m['w_mae']:.2f} (est_w={m['est_w_mean']:.2f})"
            elif sc == "Strafe_SharpTurns":
                extra = f" | revP90={m['rev_err_p90']:.2f}deg (N={int(m['rev_frames'])}) biasY={m['signed_dyaw_mean']:+.2f}deg"
            elif sc == "SpinStrafe_5_8m":
                extra = f" | shots20s={m['shots']:.1f} act2>0={m['act2_pos_pct']:.1f}%"
            print(
                f"    {sc:18s} | d={m['mean_dist']:.2f}m | Hit={m['hit_pct']:5.1f}% | "
                f"HPS={m['hps']:5.2f} | SPS={m['sps']:5.2f} | Err={m['err_mean']:.2f}deg (P90={m['err_p90']:.2f}){extra}"
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Headless fixed-seed interactive_demo C-13 evaluator")
    p.add_argument("--models", nargs="+", required=True, help="One or more ONNX model paths to compare")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    p.add_argument("--save_json", default="", help="Optional JSON output path")
    args = p.parse_args()

    out = {}
    for mp in args.models:
        res = evaluate_model(mp, seeds=args.seeds, dr_modes=[False, True])
        out[mp] = res
        print_summary(mp, res)

    if args.save_json:
        sp = Path(args.save_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps({"seeds": args.seeds, "results": out}, indent=2), encoding="utf-8")
        print(f"\n[Saved] {sp}")


if __name__ == "__main__":
    main()
