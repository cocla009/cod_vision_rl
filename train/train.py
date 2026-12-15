"""
Main Training Entrypoint for RoboMaster RL Auto-Aim (L40S 48GB Ready).

Usage:
  # Full L40S 48GB run (8192 envs, 2000 iters, ~25-40 min):
  python -m train.train --robot_cfg configs/robot_config.yaml --train_cfg configs/train_config.yaml

  # Fast local smoke run (RTX 3060 / CPU):
  python -m train.train --num_envs 512 --iterations 50 --out_dir runs/smoke
"""
from __future__ import annotations
import argparse
import json
import os
import time
from pathlib import Path
import yaml
import torch

from sim.auto_aim_env import RMAutoAimEnv, ACTOR_OBS_DIM, CRITIC_OBS_DIM, ESTIMATOR_TARGET_DIM, ACTION_DIM
from .networks import AsymmetricGRUActorCritic
from .ppo import RecurrentPPO
from .export_onnx import export_checkpoint_to_onnx
from .eval_deterministic import (
    build_eval_env,
    evaluate_policy_deterministic,
    format_eval_table,
    summarize_eval,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train RoboMaster RL Auto-Aim Persistent-GRU Policy")
    p.add_argument("--robot_cfg", type=str, default="configs/robot_config.yaml")
    p.add_argument("--train_cfg", type=str, default="configs/train_config.yaml")
    p.add_argument("--num_envs", type=int, default=None, help="Override parallel env count")
    p.add_argument("--num_minibatches", type=int, default=None, help="Override PPO minibatch count")
    p.add_argument("--iterations", type=int, default=None, help="Override PPO iterations")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile kernel fusion on GPU")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--force_stage", type=int, default=None, help="Lock curriculum to specific stage [0..4]")
    p.add_argument("--legacy_obs60", action="store_true", help="Train/eval a legacy 60-dim Top-2 actor (env still builds 78, plate3 is dropped)")
    p.add_argument("--estimator_only", action="store_true", help="Freeze actor; only supervise estimator_head (diagnostic lead fix)")
    p.add_argument("--use_lead_head", action="store_true", help="Use the dedicated lead_head during actor rollout/eval")
    p.add_argument("--freeze_backbone", action="store_true", help="Freeze normalizer/obs_embed/GRU/estimator/lead_head; train actor_head+critic only")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume")
    p.add_argument("--bump_std", action="store_true", help="Re-open exploration std on resume (unfreezes collapsed fire/aim std)")
    p.add_argument("--eval_interval", type=int, default=25, help="Deterministic 16-cell Stage5 eval interval (0=off)")
    p.add_argument("--eval_ep_sec", type=float, default=3.0, help="Seconds per eval cell episode")
    p.add_argument("--eval_episodes", type=int, default=1, help="Episodes per eval cell")
    p.add_argument("--eval_envs", type=int, default=16, help="Parallel envs per eval cell")
    p.add_argument("--eval_dist_range", nargs=2, type=float, default=None, help="Fixed eval distance range (default 0.5 8.0)")
    p.add_argument("--out_dir", type=str, default="runs/rm_auto_aim")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.robot_cfg, "r", encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(args.train_cfg, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    seed = int(train_cfg.get("seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")
    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=args.num_envs, device=device, force_stage=args.force_stage)

    ppo_cfg = dict(train_cfg["ppo"])
    if args.num_minibatches is not None:
        ppo_cfg["num_minibatches"] = int(args.num_minibatches)
    if args.estimator_only:
        ppo_cfg["estimator_only"] = True
    if args.freeze_backbone:
        ppo_cfg["freeze_backbone"] = True
    if args.use_lead_head:
        ppo_cfg["use_lead_head"] = True
    actor_dim = 60 if args.legacy_obs60 else ACTOR_OBS_DIM
    critic_dim = 92 if args.legacy_obs60 else CRITIC_OBS_DIM
    policy = AsymmetricGRUActorCritic(
        actor_obs_dim=actor_dim,
        critic_obs_dim=critic_dim,
        est_dim=ESTIMATOR_TARGET_DIM,
        action_dim=ACTION_DIM,
        gru_hidden=int(ppo_cfg["gru_hidden_size"]),
        actor_mlp_dims=list(ppo_cfg["actor_mlp_dims"]),
        critic_mlp_dims=list(ppo_cfg["critic_mlp_dims"]),
    )
    if args.compile and device.type == "cuda":
        env.gimbal.step_substeps = torch.compile(env.gimbal.step_substeps)
        env.ballistics.compute_optimal_lead_target = torch.compile(env.ballistics.compute_optimal_lead_target)
        env.ballistics.evaluate_shot_hit = torch.compile(env.ballistics.evaluate_shot_hit)
        print("[Compile] Enabled torch.compile on DM4310 gimbal + 3D ballistics kernels")
    trainer = RecurrentPPO(policy, ppo_cfg, device)

    eval_env = eval_cell = eval_records = None
    if args.eval_interval > 0:
        eval_env, eval_cell, eval_records = build_eval_env(
            robot_cfg,
            train_cfg,
            device,
            num_envs=args.eval_envs,
            ep_sec=args.eval_ep_sec,
            dist_range=tuple(args.eval_dist_range) if args.eval_dist_range else (0.5, 8.0),
        )
        if args.compile and device.type == "cuda":
            eval_env.gimbal.step_substeps = torch.compile(eval_env.gimbal.step_substeps)
            eval_env.ballistics.compute_optimal_lead_target = torch.compile(
                eval_env.ballistics.compute_optimal_lead_target
            )
            eval_env.ballistics.evaluate_shot_hit = torch.compile(
                eval_env.ballistics.evaluate_shot_hit
            )

    start_iter = 0
    best_score = -1e9
    best_eval_score = -1e9
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        missing, unexpected = policy.load_state_dict(ckpt["policy_state_dict"], strict=False)
        bad_missing = [k for k in missing if not k.startswith("lead_head.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
        policy.lead_head_residual = bool(ckpt.get("lead_head_residual", False))
        policy.lead_head_use_gate = bool(ckpt.get("lead_head_use_gate", True))
        if args.freeze_backbone:
            for p in policy.parameters():
                p.requires_grad = False
            for p in policy.actor_head.parameters():
                p.requires_grad = True
            for p in policy.critic_head.parameters():
                p.requires_grad = True
        try:
            trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except (KeyError, ValueError, RuntimeError) as exc:
            print(f"[Resume] optimizer state incompatible ({type(exc).__name__}); reinitialized")
        if trainer.est_optimizer is not None and "est_optimizer_state_dict" in ckpt:
            try:
                trainer.est_optimizer.load_state_dict(ckpt["est_optimizer_state_dict"])
            except (KeyError, ValueError, RuntimeError) as exc:
                print(f"[Resume] est_optimizer state incompatible ({type(exc).__name__}); reinitialized")
        start_iter = int(ckpt.get("iteration", 0))
        if "stage_idx" in ckpt and args.force_stage is None:
            env.curriculum.stage_idx = int(ckpt["stage_idx"])
        best_score = float(ckpt.get("best_score", -1e9))
        best_eval_score = float(ckpt.get("best_eval_score", -1e9))
        if args.bump_std:
            with torch.no_grad():
                policy.log_std.data = torch.maximum(
                    policy.log_std.data,
                    policy.log_std.data.new_tensor([-2.6, -2.6, -0.85]),
                )
            trainer.lr = max(trainer.lr, 4.0e-4)
            for pg in trainer.optimizer.param_groups:
                pg["lr"] = trainer.lr
            print(f"[Resume] Unfroze exploration std -> {policy._clamped_std().detach().cpu().tolist()} | lr={trainer.lr:.1e}")
        print(f"[Resume] Loaded {args.resume} at iter={start_iter}, stage={env.curriculum.stage_idx}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "metrics.jsonl"

    num_iters = int(args.iterations if args.iterations is not None else ppo_cfg["num_iterations"])
    lr_start = float(ppo_cfg["learning_rate"])
    lr_final = float(ppo_cfg.get("lr_final", lr_start))
    T = int(ppo_cfg["rollout_steps"])
    N = env.N
    H = policy.gru_hidden
    save_interval = int(ppo_cfg["save_interval"])
    log_interval = int(ppo_cfg["log_interval"])

    # Pre-allocate GPU rollout storage
    buf_obs = torch.zeros((T, N, actor_dim), device=device)
    buf_cobs = torch.zeros((T, N, critic_dim), device=device)
    buf_act = torch.zeros((T, N, ACTION_DIM), device=device)
    buf_lp = torch.zeros((T, N), device=device)
    buf_val = torch.zeros((T, N), device=device)
    buf_rew = torch.zeros((T, N), device=device)
    buf_done = torch.zeros((T, N), device=device)
    buf_est = torch.zeros((T, N, ESTIMATOR_TARGET_DIM), device=device)

    def adapt_obs(o: torch.Tensor) -> torch.Tensor:
        if args.legacy_obs60:
            return torch.cat([o[:, :36], o[:, 54:78]], dim=-1)
        return o

    def adapt_cobs(o: torch.Tensor) -> torch.Tensor:
        # Old 92 = actor60 + est15 + extra17; drop new plate3 block [36:54].
        if args.legacy_obs60:
            return torch.cat([o[:, :36], o[:, 54:110]], dim=-1)
        return o

    obs, cobs = env.reset_all()
    obs = adapt_obs(obs)
    cobs = adapt_cobs(cobs)
    h = policy.init_hidden(N, device)
    prev_stage_idx = env.curriculum.stage_idx

    # On Stage5 resume, evaluate the loaded checkpoint once to seed the selection
    # baseline; otherwise the first eval (possibly a worse policy) would overwrite
    # an existing good best_policy.pt.
    if (
        eval_env is not None
        and args.resume
        and env.curriculum.stage_idx == len(env.curriculum.stages) - 1
        and best_eval_score < -1e8
    ):
        was_training = policy.training
        policy.eval()
        base_results = evaluate_policy_deterministic(
            policy, eval_env, eval_cell, eval_records, device,
            ep_sec=args.eval_ep_sec, episodes=args.eval_episodes,
            legacy_obs60=args.legacy_obs60,
            use_lead_head=args.use_lead_head,
        )
        policy.train(was_training)
        base_summary = summarize_eval(
            base_results, ep_sec=args.eval_ep_sec,
            num_envs=args.eval_envs, episodes=args.eval_episodes,
        )
        best_eval_score = base_summary["score"]
        print(
            f"[Eval] resume baseline | Hit={base_summary['hit_rate']*100:.1f}% "
            f"SpinHit={base_summary['spin_hit_rate']*100:.1f}% HPS={base_summary['hps']:.1f} "
            f"Err={base_summary['err_deg']:.2f}deg score={best_eval_score:.2f}"
        )
        print(format_eval_table(base_results))

    print(f"[Train] Device={device} | N={N} envs | T={T} steps | Iters={num_iters} | Stage={env.curriculum.current_stage['name']}")
    t_start = time.time()

    for it in range(start_iter, start_iter + num_iters):
        progress = (it - start_iter) / max(num_iters - 1, 1)
        trainer.lr = lr_start + (lr_final - lr_start) * progress
        for pg in trainer.optimizer.param_groups:
            pg["lr"] = trainer.lr
        t0 = time.time()
        env.set_training_iteration(it)
        h_init = h.detach().clone()

        mean_ang_err = 0.0
        mean_r_aim = 0.0
        mean_r_fire = 0.0
        mean_r_hes = 0.0

        with torch.no_grad():
            for t in range(T):
                buf_obs[t] = obs
                buf_cobs[t] = cobs
                act, lp, _, h = policy.act_sample(
                    obs, h, deterministic=False, use_lead_head=args.use_lead_head
                )
                val = policy.evaluate_critic(cobs)

                next_obs, next_cobs, rew, done, info = env.step(act)
                next_obs = adapt_obs(next_obs)
                next_cobs = adapt_cobs(next_cobs)

                buf_act[t] = act
                buf_lp[t] = lp
                buf_val[t] = val
                buf_rew[t] = rew
                buf_done[t] = done.float()
                buf_est[t] = info["est_target"]

                # Reset GRU hidden state ONLY for environments whose episode finished!
                if done.any():
                    h[:, done, :] = 0.0

                obs, cobs = next_obs, next_cobs
                mean_ang_err += float(info["mean_ang_err_deg"])
                mean_r_aim += float(info["r_aim"])
                mean_r_fire += float(info["r_fire"])
                mean_r_hes += float(info["r_hesitate"])

            last_val = policy.evaluate_critic(cobs)

        stats = trainer.update({
            "obs": buf_obs,
            "critic_obs": buf_cobs,
            "actions": buf_act,
            "log_probs": buf_lp,
            "values": buf_val,
            "rewards": buf_rew,
            "dones": buf_done,
            "est_target": buf_est,
            "h_init": h_init,
            "last_value": last_val,
        })

        dt_iter = max(time.time() - t0, 1e-6)
        fps = (N * T) / dt_iter
        curr = env.curriculum.get_metrics()
        mean_rew = float(buf_rew.mean().item())

        # Automatically re-open exploration std when entering a harder curriculum stage!
        if env.curriculum.stage_idx > prev_stage_idx:
            with torch.no_grad():
                policy.log_std.data = torch.maximum(
                    policy.log_std.data,
                    policy.log_std.data.new_tensor([-2.8, -2.8, -1.20]),
                )
            trainer.lr = max(trainer.lr, 4.0e-4)
            for pg in trainer.optimizer.param_groups:
                pg["lr"] = trainer.lr
            prev_stage_idx = env.curriculum.stage_idx
            print(f"[Curriculum] Promoted -> {env.curriculum.current_stage['name']} | bumped std={policy._clamped_std().detach().cpu().tolist()}")

        eval_summary = None
        if (
            eval_env is not None
            and env.curriculum.stage_idx == len(env.curriculum.stages) - 1
            and args.eval_interval > 0
            and (it + 1) % args.eval_interval == 0
        ):
            was_training = policy.training
            policy.eval()
            eval_results = evaluate_policy_deterministic(
                policy, eval_env, eval_cell, eval_records, device,
                ep_sec=args.eval_ep_sec, episodes=args.eval_episodes,
                legacy_obs60=args.legacy_obs60,
                use_lead_head=args.use_lead_head,
            )
            policy.train(was_training)
            eval_summary = summarize_eval(
                eval_results, ep_sec=args.eval_ep_sec,
                num_envs=args.eval_envs, episodes=args.eval_episodes,
            )
            print(
                f"[Eval] iter={it+1} Hit={eval_summary['hit_rate']*100:.1f}% "
                f"SpinHit={eval_summary['spin_hit_rate']*100:.1f}% "
                f"HPS={eval_summary['hps']:.1f} Err={eval_summary['err_deg']:.2f}deg "
                f"score={eval_summary['score']:.2f}"
            )
            print(format_eval_table(eval_results))

        std_vec = policy._clamped_std().detach().cpu().tolist()
        mean_std = sum(std_vec) / len(std_vec)
        record = {
            "iter": it + 1,
            "stage": int(curr["stage_idx"]),
            "stage_name": env.curriculum.current_stage["name"],
            "fps": round(fps, 1),
            "mean_rew": round(mean_rew, 4),
            "ang_err_deg": round(mean_ang_err / T, 3),
            "hit_rate": round(curr["hit_rate"], 4),
            "hits_per_sec": round(curr["hits_per_sec"], 2),
            "shots_per_sec": round(curr["shots_per_sec"], 2),
            "miss_pen": round(env.current_miss_penalty, 2),
            "est_rmse": round(stats["est_rmse"], 4),
            "std": round(mean_std, 4),
            "std_ypf": [round(s, 3) for s in std_vec],
            "kl": round(stats["kl"], 5),
            "lr": round(stats["lr"], 6),
        }
        if eval_summary is not None:
            record["eval_hit"] = round(eval_summary["hit_rate"], 4)
            record["eval_spin_hit"] = round(eval_summary["spin_hit_rate"], 4)
            record["eval_hps"] = round(eval_summary["hps"], 2)
            record["eval_err_deg"] = round(eval_summary["err_deg"], 3)
            record["eval_score"] = round(eval_summary["score"], 2)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if (it + 1) % log_interval == 0 or it == start_iter:
            print(
                f"Iter {it+1:4d}/{start_iter+num_iters} | {record['stage_name']:28s} | "
                f"FPS={fps:8.0f} | Rew={mean_rew:+6.3f} | Err={record['ang_err_deg']:5.2f}deg | "
                f"Hit={record['hit_rate']*100:5.1f}% | HPS={record['hits_per_sec']:4.1f}/s | "
                f"SPS={record['shots_per_sec']:4.1f}/s | Std=({std_vec[0]:.2f},{std_vec[1]:.2f},{std_vec[2]:.2f}) | "
                f"KL={record['kl']:.4f} | LR={record['lr']:.1e}"
            )

        # Save best & periodic checkpoints. Stage5 uses deterministic eval score;
        # earlier stages use the curriculum aggregate score.
        curr_score = curr["stage_idx"] * 100.0 + curr["hits_per_sec"] * 2.0 + curr["hit_rate"] * 20.0 + mean_rew
        save_best = False
        if eval_summary is not None:
            if eval_summary["score"] > best_eval_score:
                best_eval_score = eval_summary["score"]
                save_best = True
        elif env.curriculum.stage_idx < len(env.curriculum.stages) - 1 or args.eval_interval <= 0:
            if curr_score > best_score:
                best_score = curr_score
                save_best = True
        if save_best:
            torch.save({
                "iteration": it + 1,
                "stage_idx": env.curriculum.stage_idx,
                "policy_state_dict": policy.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                **({} if trainer.est_optimizer is None else {"est_optimizer_state_dict": trainer.est_optimizer.state_dict()}),
                "robot_cfg": robot_cfg,
                "train_cfg": train_cfg,
                "best_score": best_score,
                "best_eval_score": best_eval_score,
            }, out_dir / "best_policy.pt")

        if (it + 1) % save_interval == 0 or (it + 1) == (start_iter + num_iters):
            ckpt_path = out_dir / f"ckpt_{it+1:05d}.pt"
            torch.save({
                "iteration": it + 1,
                "stage_idx": env.curriculum.stage_idx,
                "policy_state_dict": policy.state_dict(),
                "optimizer_state_dict": trainer.optimizer.state_dict(),
                **({} if trainer.est_optimizer is None else {"est_optimizer_state_dict": trainer.est_optimizer.state_dict()}),
                "robot_cfg": robot_cfg,
                "train_cfg": train_cfg,
                "best_score": best_score,
                "best_eval_score": best_eval_score,
            }, ckpt_path)
            if (out_dir / "best_policy.pt").exists():
                export_checkpoint_to_onnx(str(out_dir / "best_policy.pt"), str(out_dir / "actor_policy.onnx"))

    elapsed = time.time() - t_start
    print(f"[Done] Finished {num_iters} iters in {elapsed:.1f}s. Exporting best_policy.pt -> ONNX...")
    export_checkpoint_to_onnx(str(out_dir / "best_policy.pt"), str(out_dir / "actor_policy.onnx"))


if __name__ == "__main__":
    main()
