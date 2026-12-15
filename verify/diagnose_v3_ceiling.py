"""
Unified Stage5 0.5-5.0m (3 seeds x 3 episodes) Ceiling & Stratified Baseline Diagnostic.

Measures on the exact unified protocol (seeds 1234, 5678, 9012; 3 episodes/cell; 0.5-5.0m):
  1. v2s2 ONNX stratified baseline (NonSpin [Static/Move] vs SpinOnly vs SpinMove)
  2. Pure Oracle Lead (blind 20Hz spray) — standard selector (beta=0)
  3. Pure Oracle Lead + incoming-plate lookahead selector (beta=0.25, 0.45; dt_slew=0.03s)
  4. Pure Oracle Lead + True MC P(hit) > tau (tau = 0.35, 0.50, 0.65; K=8 MC samples)

Read-only diagnostic; does not modify any checkpoints or locked artifacts.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from sim.math_utils import wrap_angle
from train.eval_deterministic import EvalCell, build_eval_env, summarize_eval
from verify.eval_deterministic import OnnxPolicy


def compute_oracle_lead_lookahead(
    env,
    beta: float = 0.0,
    dt_slew: float = 0.03,
    v_nominal: float = 24.5,
) -> torch.Tensor:
    """Exact 4-plate ballistic lead with optional incoming-plate lookahead weight beta."""
    b = env.ballistics
    arena = env.arena
    gimbal_yaw = env.gimbal.yaw
    gimbal_pitch = env.gimbal.pitch
    k_d = env.k_drag.unsqueeze(-1)
    N = gimbal_yaw.shape[0]
    dev = gimbal_yaw.device

    pivot = arena.get_ego_pitch_pivot_world()
    ego_vel = arena.ego_vel
    tof = torch.full((N, 4), 0.12, device=dev)

    for _ in range(4):
        armor_pos, armor_norm, _ = arena.predict_armors_at(tof)
        rel = armor_pos - pivot.unsqueeze(1) - ego_vel.unsqueeze(1) * tof.unsqueeze(-1)
        horiz_raw = torch.clamp(torch.sqrt(rel[..., 0] ** 2 + rel[..., 1] ** 2), min=0.15)
        dz = rel[..., 2] + 0.5 * b.g * tof * tof
        elev_est = torch.atan2(dz, horiz_raw)
        horiz_flight = torch.clamp(horiz_raw - b.muzzle_fwd_m * torch.cos(elev_est), min=0.05)
        v_h = torch.clamp(v_nominal * torch.cos(elev_est), min=10.0)
        tof, _ = b._flight_time_and_drop(horiz_flight, v_h, k_d)

    armor_pos, armor_norm, _ = arena.predict_armors_at(tof)
    rel = armor_pos - pivot.unsqueeze(1) - ego_vel.unsqueeze(1) * tof.unsqueeze(-1)
    horiz_raw = torch.clamp(torch.sqrt(rel[..., 0] ** 2 + rel[..., 1] ** 2), min=0.15)
    dz = rel[..., 2] + 0.5 * b.g * tof * tof
    lead_yaw = torch.atan2(rel[..., 1], rel[..., 0])
    lead_pitch = torch.clamp(torch.atan2(dz, horiz_raw), b.pitch_min, b.pitch_max)

    in_dir = armor_pos - pivot.unsqueeze(1)
    in_dir = in_dir / torch.clamp(torch.linalg.norm(in_dir, dim=-1, keepdim=True), min=1e-6)
    cos_inc = (-in_dir * armor_norm).sum(dim=-1)
    valid_face = cos_inc > math.cos(math.radians(65.0))

    if beta > 0.0:
        armor_pos_f, armor_norm_f, _ = arena.predict_armors_at(tof + dt_slew)
        in_dir_f = armor_pos_f - (pivot + ego_vel * dt_slew).unsqueeze(1)
        in_dir_f = in_dir_f / torch.clamp(torch.linalg.norm(in_dir_f, dim=-1, keepdim=True), min=1e-6)
        cos_inc_f = (-in_dir_f * armor_norm_f).sum(dim=-1)
        cos_score = (1.0 - beta) * cos_inc + beta * cos_inc_f
    else:
        cos_score = cos_inc

    dyaw = wrap_angle(lead_yaw - gimbal_yaw.unsqueeze(-1))
    dpitch = lead_pitch - gimbal_pitch.unsqueeze(-1)
    ang_err = torch.sqrt(dyaw * dyaw + dpitch * dpitch + 1e-10)

    cost = -cos_score + 0.04 * ang_err + torch.where(valid_face, 0.0, 10.0)
    best_idx = torch.argmin(cost, dim=-1)
    ar = torch.arange(N, device=dev)
    best_dyaw = dyaw[ar, best_idx]
    best_dpitch = dpitch[ar, best_idx]
    return torch.stack(
        [best_dyaw / env.act_scale_yaw, best_dpitch / env.act_scale_pitch], dim=-1
    ).clamp(-1.0, 1.0)


@torch.no_grad()
def compute_mc_hit_prob(env, k_samples: int = 8) -> torch.Tensor:
    """Unbiased Monte Carlo hit probability at current trigger instant over random bullet speed & spread."""
    R_wb = env.gimbal.get_rotmat_world(env.arena.ego_roll_tilt)
    hits = torch.zeros(env.N, device=env.device)
    for _ in range(k_samples):
        v_shot = env.ballistics.v_min + torch.rand(env.N, device=env.device) * (
            env.ballistics.v_max - env.ballistics.v_min
        )
        is_hit, _, _ = env.ballistics.evaluate_shot_hit(
            env.arena,
            R_wb,
            env.gimbal.yaw_vel,
            env.gimbal.pitch_vel,
            env.fire_delay_s,
            v_shot,
            env.k_drag,
            spread_std_rad=env.spread_std_rad,
            n_steps=20,
        )
        hits += is_hit.float()
    return hits / float(k_samples)


def stratified_metrics(results: list[EvalCell], ep_sec: float, num_envs: int, episodes: int) -> dict[str, float]:
    def grp(cells: list[EvalCell], prefix: str) -> dict[str, float]:
        hits = sum(r.hits for r in cells)
        shots = sum(r.shots for r in cells)
        t = max(ep_sec * num_envs * episodes * len(cells), 1e-6)
        return {
            f"{prefix}_hit": hits / max(shots, 1.0),
            f"{prefix}_hps": hits / t,
            f"{prefix}_sps": shots / t,
            f"{prefix}_err": sum(r.err_deg for r in cells) / max(len(cells), 1),
        }

    out = {}
    out.update(grp(results, "all"))
    out.update(grp([r for r in results if r.tgt_mode == 0], "static"))
    out.update(grp([r for r in results if r.tgt_mode == 2], "move"))
    out.update(grp([r for r in results if r.tgt_mode in (0, 2)], "nonspin"))
    out.update(grp([r for r in results if r.tgt_mode == 1], "spinonly"))
    out.update(grp([r for r in results if r.tgt_mode == 3], "spinmove"))
    out["min_spin_cell_hps"] = min(r.hps for r in results if r.tgt_mode in (1, 3))
    return out


def eval_config(
    mode: str,
    robot_cfg: dict,
    train_cfg: dict,
    seeds: list[int],
    episodes: int,
    ep_sec: float,
    num_envs: int,
    device: torch.device,
    onnx_path: str = "",
    beta: float = 0.0,
    tau: float | None = None,
    k_mc: int = 8,
) -> dict[str, float]:
    """Batched GPU evaluator: runs all 16 cells x episodes x num_envs in one parallel rollout per seed."""
    from sim.auto_aim_env import RMAutoAimEnv

    total_envs = 16 * episodes * num_envs
    seed_stats = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=total_envs, device=device, force_stage=4)
        steps_n = int(round(ep_sec / env.dt))
        env.max_ep_steps = steps_n + 5
        env.max_fov_lost_steps = 10**9

        cell_ids = torch.arange(total_envs, device=device) // (episodes * num_envs)
        ego_modes = cell_ids // 4
        tgt_modes = cell_ids % 4

        def batched_params(n: int):
            return {
                "ego_modes": ego_modes[:n],
                "tgt_modes": tgt_modes[:n],
                "dist_range": (0.5, 5.0),
                "ego_v_max": 2.5,
                "ego_w_max": 12.0,
                "tgt_v_max": 3.0,
                "tgt_w_max": 12.0,
                "dr_scale": 1.0,
                "dist_far_frac": 0.0,
            }

        env.curriculum.sample_reset_params = batched_params
        obs, _ = env.reset_all()

        with torch.no_grad():
            for _t in range(steps_n):
                aim = compute_oracle_lead_lookahead(env, beta=beta)
                if tau is None:
                    fire = torch.ones((total_envs, 1), device=device)
                else:
                    ready = env.fire_cooldown == 0
                    fire = torch.full((total_envs, 1), -1.0, device=device)
                    if ready.any():
                        p_hit = compute_mc_hit_prob(env, k_samples=k_mc)
                        fire = torch.where(
                            (p_hit >= tau).unsqueeze(-1),
                            torch.ones_like(fire),
                            -torch.ones_like(fire),
                        )
                act = torch.cat([aim, fire], dim=-1)
                obs, _, _, _, _ = env.step(act)

        results: list[EvalCell] = []
        for em in range(4):
            for tm in range(4):
                m = (ego_modes == em) & (tgt_modes == tm)
                hits = float(env.ep_hits[m].sum().item())
                shots = float(env.ep_shots[m].sum().item())
                steps = float(env.ep_step[m].sum().item())
                err_sum = float(env.ep_ang_err_sum[m].sum().item())
                results.append(
                    EvalCell(
                        ego_mode=em,
                        tgt_mode=tm,
                        hits=hits,
                        shots=shots,
                        steps=steps,
                        hit_rate=hits / max(shots, 1.0),
                        hps=hits / max(ep_sec * num_envs * episodes, 1e-6),
                        sps=shots / max(ep_sec * num_envs * episodes, 1e-6),
                        err_deg=math.degrees(err_sum / max(steps, 1.0)),
                    )
                )
        seed_stats.append(stratified_metrics(results, ep_sec, num_envs, episodes))

    keys = seed_stats[0].keys()
    return {k: float(np.mean([s[k] for s in seed_stats])) for k in keys}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v2s2", default="runs/l40s_v8_exp013/lead_head_v2s2.onnx")
    p.add_argument("--robot_cfg", default="configs/robot_config.yaml")
    p.add_argument("--train_cfg", default="configs/train_config.yaml")
    p.add_argument("--seeds", nargs="+", type=int, default=[1234, 5678, 9012])
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--ep_sec", type=float, default=3.0)
    p.add_argument("--num_envs", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out_json", default="runs/v3_diag/ceiling_3x3.json")
    args = p.parse_args()

    with open(args.robot_cfg, encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(args.train_cfg, encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    configs = [
        ("oracle_b0.00_spray", dict(mode="oracle", beta=0.0, tau=None)),
        ("oracle_b0.25_spray", dict(mode="oracle", beta=0.25, tau=None)),
        ("oracle_b0.45_spray", dict(mode="oracle", beta=0.45, tau=None)),
        ("oracle_b0.00_tau0.35", dict(mode="oracle", beta=0.0, tau=0.35)),
        ("oracle_b0.00_tau0.50", dict(mode="oracle", beta=0.0, tau=0.50)),
        ("oracle_b0.00_tau0.65", dict(mode="oracle", beta=0.0, tau=0.65)),
        ("oracle_b0.25_tau0.50", dict(mode="oracle", beta=0.25, tau=0.50)),
        ("oracle_b0.25_tau0.65", dict(mode="oracle", beta=0.25, tau=0.65)),
    ]

    print(
        f"{'Config':22s} | {'AllHit':>6s} | {'AllHPS':>6s} | {'NonSpHPS':>8s} | "
        f"{'SpOnly':>6s} | {'SpMove':>6s} | {'MinSpHPS':>8s} | {'Err':>5s}",
        flush=True,
    )
    print("-" * 92, flush=True)
    out = {}
    # Load official locked v2s2 3x3 JSON baselines directly (zero recomputation, 100% consistent)
    v2s2_jsons = [
        Path(f"runs/l40s_v8_exp013/eval_v2s2_05m_ep3_seed{s}.json")
        for s in args.seeds
    ]
    if all(jp.exists() for jp in v2s2_jsons):
        s_list = []
        for jp in v2s2_jsons:
            data = json.loads(jp.read_text(encoding="utf-8"))
            cells = [
                EvalCell(
                    ego_mode=c["ego_mode"],
                    tgt_mode=c["tgt_mode"],
                    hits=c["hits"],
                    shots=c["shots"],
                    steps=1.0,
                    hit_rate=c["hit_rate"] or 0.0,
                    hps=c["hps"],
                    sps=c["sps"],
                    err_deg=c["err_deg"],
                )
                for c in data["cells"]
            ]
            s_list.append(stratified_metrics(cells, args.ep_sec, args.num_envs, args.episodes))
        m_v2 = {k: float(np.mean([s[k] for s in s_list])) for k in s_list[0]}
        out["v2s2_official_json"] = m_v2
        print(
            f"{'v2s2_official_json':22s} | {m_v2['all_hit']*100:5.2f}% | {m_v2['all_hps']:6.2f} | "
            f"{m_v2['nonspin_hps']:8.2f} | {m_v2['spinonly_hit']*100:5.2f}% | "
            f"{m_v2['spinmove_hit']*100:5.2f}% | {m_v2['min_spin_cell_hps']:8.2f} | {m_v2['all_err']:5.2f}",
            flush=True,
        )
    for name, kw in configs:
        m = eval_config(
            robot_cfg=robot_cfg,
            train_cfg=train_cfg,
            seeds=args.seeds,
            episodes=args.episodes,
            ep_sec=args.ep_sec,
            num_envs=args.num_envs,
            device=device,
            **kw,
        )
        out[name] = m
        print(
            f"{name:22s} | {m['all_hit']*100:5.2f}% | {m['all_hps']:6.2f} | "
            f"{m['nonspin_hps']:8.2f} | {m['spinonly_hit']*100:5.2f}% | "
            f"{m['spinmove_hit']*100:5.2f}% | {m['min_spin_cell_hps']:8.2f} | {m['all_err']:5.2f}",
            flush=True,
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_path}")


if __name__ == "__main__":
    main()
