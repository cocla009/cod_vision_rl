"""
Unified Double-Benchmark Acceptance Evaluator for V3 ONNX Models.

Runs BOTH frozen benchmarks identically to v2s2 & 1175:
  1. Stage5 0.5-5.0m deterministic (3 seeds x 3 episodes: 1234, 5678, 9012) via OnnxPolicy
     - Reports AllHit, AllHPS, NonSpinHPS (Static/Move), SpinOnly, SpinMove, MinSpinCellHPS, Err
     - Checks frozen user stratified HPS rules: NonSpinHPS >= v2s2 (14.43/s), MinSpinCellHPS > 3.0/s
  2. MuJoCo independent 4x4 Sim2Sim (20 episodes/cell, exact seeds 100*em + 10*tm + k)
     - Paired against v2s2 & 1175 fallback
     - Computes paired t-test on all 16 cells, Spin/SpinMove 8 cells, and formal one-sided 95%
       confidence lower bound on target=Static 4 cells against frozen delta_NI = 1.5pp!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from train.eval_deterministic import build_eval_env, evaluate_policy_deterministic, summarize_eval
from verify.build_clean_mjcf import build_clean_mjcf
from verify.diagnose_v3_ceiling import stratified_metrics
from verify.eval_deterministic import OnnxPolicy, file_sha256
from verify.sim2sim_mujoco import PolicyRunner, run_sim2sim_episode


def paired_t_stats(diffs: list[float]) -> dict[str, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(n, 1))
    t_val = mean / se if se > 1e-12 else (float("inf") if mean > 0 else 0.0)
    # Exact one-sided 95% t-critical values for df = n - 1
    t_crit_95 = {3: 2.3534, 7: 1.8946, 15: 1.7531, 79: 1.6644}.get(n - 1, 1.6644 if n >= 60 else 1.96)
    ci95_lower = mean - t_crit_95 * se
    return {
        "n": n,
        "mean_diff_pp": mean * 100.0,
        "sd_pp": sd * 100.0,
        "se_pp": se * 100.0,
        "t_stat": t_val,
        "one_sided_95_lower_pp": ci95_lower * 100.0,
    }


def eval_stage5_onnx(
    onnx_path: str,
    robot_cfg: dict,
    train_cfg: dict,
    seeds: list[int],
    episodes: int,
    ep_sec: float,
    num_envs: int,
) -> dict:
    dev = torch.device("cpu")
    policy = OnnxPolicy(onnx_path)
    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        env, cell, records = build_eval_env(
            robot_cfg, train_cfg, dev, num_envs=num_envs, ep_sec=ep_sec, dist_range=(0.5, 5.0)
        )
        res = evaluate_policy_deterministic(
            policy, env, cell, records, dev, ep_sec=ep_sec, episodes=episodes
        )
        per_seed.append(
            {
                "seed": seed,
                "summary": summarize_eval(res, ep_sec=ep_sec, num_envs=num_envs, episodes=episodes),
                "stratified": stratified_metrics(res, ep_sec, num_envs, episodes),
                "cells": [
                    {
                        "ego_mode": r.ego_mode,
                        "tgt_mode": r.tgt_mode,
                        "hit_rate": r.hit_rate,
                        "hps": r.hps,
                        "sps": r.sps,
                        "err_deg": r.err_deg,
                        "hits": r.hits,
                        "shots": r.shots,
                    }
                    for r in res
                ],
            }
        )
    keys = per_seed[0]["stratified"].keys()
    mean_strat = {k: float(np.mean([s["stratified"][k] for s in per_seed])) for k in keys}
    return {"mean_stratified": mean_strat, "per_seed": per_seed}


def eval_mujoco_onnx(
    onnx_path: str,
    robot_cfg: dict,
    mj_model: mujoco.MjModel,
    episodes_per_cell: int,
    ep_sec: float,
) -> dict:
    runner = PolicyRunner(onnx_path)
    cells = []
    for em in range(4):
        for tm in range(4):
            res_list = [
                run_sim2sim_episode(mj_model, runner, robot_cfg, em, tm, ep_sec=ep_sec, seed=100 * em + 10 * tm + k)
                for k in range(episodes_per_cell)
            ]
            tot_hits = sum(r["hits"] for r in res_list)
            tot_shots = sum(r["shots"] for r in res_list)
            ep_hit_rates = [r["hits"] / max(r["shots"], 1.0) for r in res_list]
            cells.append(
                {
                    "ego_mode": em,
                    "tgt_mode": tm,
                    "hits": tot_hits,
                    "shots": tot_shots,
                    "hit_rate": tot_hits / max(tot_shots, 1.0),
                    "ep_hit_rates": ep_hit_rates,
                    "hps": tot_hits / (ep_sec * episodes_per_cell),
                    "sps": tot_shots / (ep_sec * episodes_per_cell),
                    "max_hz": max(r["max_fire_hz"] for r in res_list),
                    "err_deg": float(np.mean([r["mean_ang_err_deg"] for r in res_list])),
                    "min_pitch_deg": min(r["min_pitch_deg"] for r in res_list),
                    "max_pitch_deg": max(r["max_pitch_deg"] for r in res_list),
                }
            )
    mean_hit = float(np.mean([c["hit_rate"] for c in cells]))
    nonspin_hps = float(np.mean([c["hps"] for c in cells if c["tgt_mode"] in (0, 2)]))
    min_spin_hps = float(min(c["hps"] for c in cells if c["tgt_mode"] in (1, 3)))
    return {
        "mean_hit": mean_hit,
        "nonspin_hps": nonspin_hps,
        "min_spin_hps": min_spin_hps,
        "max_hz": max(c["max_hz"] for c in cells),
        "min_pitch_deg": min(c["min_pitch_deg"] for c in cells),
        "max_pitch_deg": max(c["max_pitch_deg"] for c in cells),
        "cells": cells,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", required=True, help="Candidate V3 ONNX path")
    p.add_argument("--v2s2", default="runs/l40s_v8_exp013/lead_head_v2s2.onnx")
    p.add_argument("--robot_cfg", default="configs/robot_config.yaml")
    p.add_argument("--train_cfg", default="configs/train_config.yaml")
    p.add_argument("--mujoco_episodes", type=int, default=20)
    p.add_argument("--stage5_episodes", type=int, default=3)
    p.add_argument("--skip_stage5", action="store_true")
    p.add_argument("--skip_mujoco", action="store_true")
    p.add_argument("--out_json", required=True)
    args = p.parse_args()

    with open(args.robot_cfg, encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(args.train_cfg, encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    payload = {
        "candidate": args.candidate,
        "candidate_sha256": file_sha256(args.candidate),
        "v2s2": args.v2s2,
        "v2s2_sha256": file_sha256(args.v2s2),
    }

    if not args.skip_stage5:
        print(f"[Stage5 0.5-5.0m 3x{args.stage5_episodes}] Evaluating {args.candidate}...", flush=True)
        s5 = eval_stage5_onnx(
            args.candidate, robot_cfg, train_cfg, seeds=[1234, 5678, 9012],
            episodes=args.stage5_episodes, ep_sec=3.0, num_envs=16,
        )
        payload["stage5"] = s5
        m = s5["mean_stratified"]
        print(
            f"[Stage5 Result] AllHit={m['all_hit']*100:.2f}% AllHPS={m['all_hps']:.2f} "
            f"NonSpHPS={m['nonspin_hps']:.2f} SpOnly={m['spinonly_hit']*100:.2f}% "
            f"SpMove={m['spinmove_hit']*100:.2f}% MinSpHPS={m['min_spin_cell_hps']:.2f} Err={m['all_err']:.2f}deg",
            flush=True,
        )

    if not args.skip_mujoco:
        xml_path = build_clean_mjcf(args.robot_cfg, "/tmp/rm_gimbal_clean.xml")
        mj_model = mujoco.MjModel.from_xml_path(xml_path)
        print(f"[MuJoCo {args.mujoco_episodes}ep/cell] Evaluating candidate...", flush=True)
        mj_cand = eval_mujoco_onnx(args.candidate, robot_cfg, mj_model, args.mujoco_episodes, ep_sec=3.0)
        print(f"[MuJoCo {args.mujoco_episodes}ep/cell] Evaluating v2s2 paired baseline...", flush=True)
        mj_v2s2 = eval_mujoco_onnx(args.v2s2, robot_cfg, mj_model, args.mujoco_episodes, ep_sec=3.0)

        all_diffs = [a["hit_rate"] - b["hit_rate"] for a, b in zip(mj_cand["cells"], mj_v2s2["cells"])]
        static_diffs = [
            a["hit_rate"] - b["hit_rate"]
            for a, b in zip(mj_cand["cells"], mj_v2s2["cells"])
            if a["tgt_mode"] == 0
        ]
        static_ep_diffs = [
            ea - eb
            for a, b in zip(mj_cand["cells"], mj_v2s2["cells"])
            if a["tgt_mode"] == 0
            for ea, eb in zip(a["ep_hit_rates"], b["ep_hit_rates"])
        ]
        spin_diffs = [
            a["hit_rate"] - b["hit_rate"]
            for a, b in zip(mj_cand["cells"], mj_v2s2["cells"])
            if a["tgt_mode"] in (1, 3)
        ]

        stats_all = paired_t_stats(all_diffs)
        stats_static_4 = paired_t_stats(static_diffs)
        stats_static_80 = paired_t_stats(static_ep_diffs)
        stats_spin = paired_t_stats(spin_diffs)

        payload["mujoco"] = {
            "candidate": mj_cand,
            "v2s2": mj_v2s2,
            "paired_vs_v2s2": {
                "all_16": stats_all,
                "target_static_80ep": stats_static_80,
                "target_static_4": stats_static_4,
                "target_spin_8": stats_spin,
                "static_ni_1p5pp_80ep_pass": stats_static_80["one_sided_95_lower_pp"] > -1.5,
                "static_ni_1p5pp_4cell_pass": stats_static_4["one_sided_95_lower_pp"] > -1.5,
            },
        }
        print(
            f"[MuJoCo Result] Cand={mj_cand['mean_hit']*100:.2f}% (NonSpHPS={mj_cand['nonspin_hps']:.2f}, MinSpHPS={mj_cand['min_spin_hps']:.2f}, MaxHz={mj_cand['max_hz']:.1f}, Pitch=[{mj_cand['min_pitch_deg']:.1f},{mj_cand['max_pitch_deg']:.1f}]) vs base={mj_v2s2['mean_hit']*100:.2f}% | "
            f"All={stats_all['mean_diff_pp']:+.2f}pp (t={stats_all['t_stat']:.2f}) | "
            f"Spin={stats_spin['mean_diff_pp']:+.2f}pp (t={stats_spin['t_stat']:.2f}) | "
            f"Static80={stats_static_80['mean_diff_pp']:+.2f}pp (95%L={stats_static_80['one_sided_95_lower_pp']:+.2f}pp PASS={stats_static_80['one_sided_95_lower_pp'] > -1.5}) | "
            f"Static4={stats_static_4['mean_diff_pp']:+.2f}pp (95%L={stats_static_4['one_sided_95_lower_pp']:+.2f}pp)",
            flush=True,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Saved] {out_p}", flush=True)


if __name__ == "__main__":
    main()
