"""
Deterministic Stage5 16-cell acceptance evaluation for a .pt checkpoint or .onnx model.

Usage:
  python -m verify.eval_deterministic --model runs/l40s_v7/actor_policy.onnx
  python -m verify.eval_deterministic --model runs/l40s_v7/best_policy.pt --episodes 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from sim.auto_aim_env import ACTION_DIM, ACTOR_OBS_DIM, CRITIC_OBS_DIM, ESTIMATOR_TARGET_DIM
from train.eval_deterministic import (
    build_eval_env,
    evaluate_policy_deterministic,
    format_eval_table,
    summarize_eval,
)
from train.networks import AsymmetricGRUActorCritic


class OnnxPolicy:
    """Minimal adapter so ONNX and PyTorch policies share actor_step/init_hidden."""

    def __init__(self, path: str) -> None:
        import onnxruntime as ort

        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.obs_dim = int(self.sess.get_inputs()[0].shape[-1])
        self.h_dim = int(self.sess.get_inputs()[1].shape[-1])

    def init_hidden(self, n: int, device: torch.device):
        return np.zeros((1, n, self.h_dim), dtype=np.float32)

    def actor_step(self, obs: torch.Tensor, h, use_lead_head: bool = False):
        # The exported ONNX graph bakes in the lead head when trained; the flag
        # is accepted only to keep the eval interface uniform.
        # The exported ONNX has a static batch dimension of 1. Loop rows so the
        # evaluator can still use 16 parallel envs.
        if torch.is_tensor(h):
            h = h.detach().cpu().numpy()
        obs_np = obs.detach().cpu().numpy().astype(np.float32)
        acts, ests, h_outs = [], [], []
        for i in range(obs_np.shape[0]):
            outs = self.sess.run(
                None,
                {"obs": obs_np[i : i + 1], "h_in": h[:, i : i + 1, :]},
            )
            act, est, h_out = outs[0], outs[1], outs[2]
            acts.append(act)
            ests.append(est)
            h_outs.append(h_out)
        return (
            torch.from_numpy(np.concatenate(acts, axis=0)).to(obs.device),
            torch.from_numpy(np.concatenate(ests, axis=0)).to(obs.device),
            np.concatenate(h_outs, axis=1),
        )


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pct(value: float | None) -> str:
    """Format a protocol percentage; None means N/A, never 0.0."""
    return "N/A" if value is None else f"{value * 100.0:.1f}%"


def load_policy(path: str, train_cfg: dict, device: torch.device):
    if path.endswith(".onnx"):
        return OnnxPolicy(path)

    ckpt = torch.load(path, map_location=device, weights_only=False)
    ppo_cfg = ckpt["train_cfg"]["ppo"]
    sd = ckpt["policy_state_dict"]
    policy = AsymmetricGRUActorCritic(
        actor_obs_dim=int(sd["actor_norm.mean"].numel()),
        critic_obs_dim=int(sd["critic_norm.mean"].numel()),
        est_dim=ESTIMATOR_TARGET_DIM,
        action_dim=ACTION_DIM,
        gru_hidden=int(ppo_cfg["gru_hidden_size"]),
        actor_mlp_dims=list(ppo_cfg["actor_mlp_dims"]),
        critic_mlp_dims=list(ppo_cfg["critic_mlp_dims"]),
    ).to(device)
    policy.load_state_dict(ckpt["policy_state_dict"], strict=False)
    policy.lead_head_residual = bool(ckpt.get("lead_head_residual", False))
    policy.lead_head_use_gate = bool(ckpt.get("lead_head_use_gate", True))
    policy.eval()
    return policy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="actor_policy.onnx or best_policy.pt")
    p.add_argument("--robot_cfg", default="configs/robot_config.yaml")
    p.add_argument("--train_cfg", default="configs/train_config.yaml")
    p.add_argument("--episodes", type=int, default=1, help="Episodes per cell")
    p.add_argument("--ep_sec", type=float, default=3.0, help="Seconds per episode")
    p.add_argument("--num_envs", type=int, default=16, help="Parallel envs per cell")
    p.add_argument("--dist_range", nargs=2, type=float, default=(0.5, 8.0), help="Fixed distance sampling range (m)")
    p.add_argument("--oracle_plate_reorder", action="store_true", help="Diagnostic: put ballistic-best visible plate in slot 1")
    p.add_argument("--oracle_lead", action="store_true", help="Diagnostic (.pt only): replace predicted lead with true lead before actor_head")
    p.add_argument("--analytic_lead", action="store_true", help="Use analytic lead from estimator target state (.pt only)")
    p.add_argument("--analytic_lead_true_state", action="store_true", help="Diagnostic: analytic lead using true target state (.pt only)")
    p.add_argument("--plate_lead", action="store_true", help="Plate-aware lead from visible plate packets + estimated state (.pt only)")
    p.add_argument("--plate_lead_true_state", action="store_true", help="Diagnostic: plate-aware lead using true center/velocity (.pt only)")
    p.add_argument("--use_lead_head", action="store_true", help="Use the trained dedicated lead_head (.pt only)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=1234, help="Torch/NumPy RNG seed for reproducible eval")
    p.add_argument("--run_id", default="", help="Explicit evaluation run id for audit")
    p.add_argument("--out_json", default="")
    args = p.parse_args()

    with open(args.robot_cfg, encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(args.train_cfg, encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if not args.run_id:
        args.run_id = f"{Path(args.model).stem}_seed{args.seed}"

    device = torch.device(args.device)
    policy = load_policy(args.model, train_cfg, device)
    if args.oracle_lead and args.model.endswith(".onnx"):
        raise SystemExit("--oracle_lead requires a PyTorch .pt checkpoint")
    if args.analytic_lead and args.model.endswith(".onnx"):
        raise SystemExit("--analytic_lead requires a PyTorch .pt checkpoint")
    if args.analytic_lead_true_state and args.model.endswith(".onnx"):
        raise SystemExit("--analytic_lead_true_state requires a PyTorch .pt checkpoint")
    if args.plate_lead and args.model.endswith(".onnx"):
        raise SystemExit("--plate_lead requires a PyTorch .pt checkpoint")
    if args.plate_lead_true_state and args.model.endswith(".onnx"):
        raise SystemExit("--plate_lead_true_state requires a PyTorch .pt checkpoint")
    if args.use_lead_head and args.model.endswith(".onnx"):
        raise SystemExit("--use_lead_head requires a PyTorch .pt checkpoint")
    eval_env, eval_cell, eval_records = build_eval_env(
        robot_cfg, train_cfg, device,
        num_envs=args.num_envs, ep_sec=args.ep_sec,
        dist_range=tuple(args.dist_range),
        oracle_plate_reorder=args.oracle_plate_reorder,
    )
    policy_obs_dim = int(getattr(policy, "obs_dim", getattr(policy, "actor_obs_dim", 78)))
    legacy_obs60 = policy_obs_dim == 60
    results = evaluate_policy_deterministic(
        policy, eval_env, eval_cell, eval_records, device,
        ep_sec=args.ep_sec, episodes=args.episodes,
        legacy_obs60=legacy_obs60,
        oracle_lead=args.oracle_lead,
        analytic_lead=args.analytic_lead,
        analytic_lead_true_state=args.analytic_lead_true_state,
        plate_lead=args.plate_lead,
        plate_lead_true_state=args.plate_lead_true_state,
        use_lead_head=args.use_lead_head,
    )
    summary = summarize_eval(
        results, ep_sec=args.ep_sec,
        num_envs=args.num_envs, episodes=args.episodes,
    )

    print(format_eval_table(results))
    print(
        f"\n[Summary] microHit={summary['hit_rate_micro'] * 100.0:.1f}% "
        f"macroHit={summary['hit_rate_macro'] * 100.0:.1f}% "
        f"macroHitIncluded={_pct(summary['hit_rate_macro_included'])} "
        f"HPS={summary['hps_micro']:.1f} SPS={summary['sps_micro']:.1f} "
        f"Err={summary['err_deg']:.2f}deg score={summary['score']:.2f}"
    )
    print(
        f"[Summary] SpinOnly micro={summary['spin_only_hit_micro'] * 100.0:.1f}% "
        f"macroIncluded={_pct(summary['spin_only_hit_macro_included'])} "
        f"(n={summary['spin_only_included_cells']}, excl={summary['spin_only_excluded_cells']}) | "
        f"SpinMove micro={summary['spin_move_hit_micro'] * 100.0:.1f}% "
        f"macroIncluded={_pct(summary['spin_move_hit_macro_included'])} "
        f"(n={summary['spin_move_included_cells']}, excl={summary['spin_move_excluded_cells']}) | "
        f"Spin(1+3) macroIncluded={_pct(summary['spin_hit_macro_included'])} | "
        f"included/excluded={summary['included_cells']}/{summary['excluded_cells']}"
    )
    if summary["excluded_cells"]:
        print("[Summary] NOTE: legacy group keys average all cells; protocol endpoints use *_included keys.")

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": args.run_id,
            "model": args.model,
            "model_sha256": file_sha256(args.model),
            "seed": args.seed,
            "episodes": args.episodes,
            "ep_sec": args.ep_sec,
            "num_envs": args.num_envs,
            "dist_range": [float(args.dist_range[0]), float(args.dist_range[1])],
            "legacy_obs60": legacy_obs60,
            "oracle_plate_reorder": bool(args.oracle_plate_reorder),
            "oracle_lead": bool(args.oracle_lead),
            "analytic_lead": bool(args.analytic_lead),
            "plate_lead": bool(args.plate_lead),
            "use_lead_head": bool(args.use_lead_head),
            "device": str(device),
            "timestamp": datetime.now().isoformat(),
            "summary": summary,
            "cells": [
                {
                    "ego_mode": r.ego_mode,
                    "tgt_mode": r.tgt_mode,
                    "hit_rate": None if r.shots <= 0 else r.hit_rate,
                    "hit_rate_defined": r.shots > 0,
                    "hps": r.hps,
                    "sps": r.sps,
                    "err_deg": r.err_deg,
                    "would_hit_rate": r.would_hit_rate,
                    "would_hit_shots": r.would_hit_shots,
                    "lead_err_deg": r.lead_err_deg,
                    "hits": r.hits,
                    "shots": r.shots,
                }
                for r in results
            ],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Saved] {out}")


if __name__ == "__main__":
    main()
