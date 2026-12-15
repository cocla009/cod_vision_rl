"""Train a dedicated plate-aware lead head with oracle lead supervision.

Supports:
  - 60-dim legacy actor or 78-dim tri-plate actor (real plate3 features for lead head)
  - absolute lead head (v1) or residual lead head (v2: est_lead + head)
  - optional soft/hard gate (v2 uses --no_gate)
  - input noise injection, Huber loss, static/low-spin residual L2 penalty
  - cell reweighting (uniform vs hard-cell)

Actor/GRU/estimator/normalizers stay frozen; only lead_head is optimized.
"""
from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn.functional as F
import yaml

from sim.auto_aim_env import ACTION_DIM, ESTIMATOR_TARGET_DIM, RMAutoAimEnv
from train.networks import AsymmetricGRUActorCritic


def adapt_obs60(o: torch.Tensor) -> torch.Tensor:
    return torch.cat([o[:, :36], o[:, 54:78]], dim=-1)


def rmse_deg(pred: torch.Tensor, gt: torch.Tensor, scales: torch.Tensor) -> tuple[float, float]:
    err = (pred - gt) * scales
    return (
        float(torch.sqrt((err[:, 0] ** 2).mean()).item()) * 180.0 / math.pi,
        float(torch.sqrt((err[:, 1] ** 2).mean()).item()) * 180.0 / math.pi,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Checkpoint to load actor/GRU/estimator from")
    ap.add_argument("--robot_cfg", default="configs/robot_config.yaml")
    ap.add_argument("--train_cfg", default="configs/train_config_exp007.yaml")
    ap.add_argument("--out", default="runs/l40s_v8_exp013/lead_head_v2.pt")
    ap.add_argument("--obs_dim", type=int, choices=[60, 78], default=60)
    ap.add_argument("--num_envs", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--residual", action="store_true", help="Predict est_lead + head instead of absolute lead")
    ap.add_argument("--no_gate", action="store_true", help="Disable spin gating")
    ap.add_argument("--reset_lead_head", action="store_true", help="Do not load old lead_head weights")
    ap.add_argument("--cell_weights", choices=["hard", "uniform"], default="hard")
    ap.add_argument("--noise_est", type=float, default=0.0, help="Gaussian noise on est_pred[:13]")
    ap.add_argument("--noise_plate", type=float, default=0.0, help="Gaussian noise on explicit plate features")
    ap.add_argument("--static_penalty", type=float, default=0.0, help="L2 penalty on residual when |w|<2 rad/s")
    ap.add_argument("--huber_delta", type=float, default=0.0, help="0=MSE, >0=SmoothL1 beta")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    with open(args.robot_cfg, encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(args.train_cfg, encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=args.num_envs, device=device, force_stage=4)
    env.curriculum.stages[-1]["dist_range"] = (0.5, 5.0)
    env.curriculum.stages[-1]["dist_far_frac"] = 0.0
    if args.cell_weights == "uniform":
        env.curriculum.cfg = dict(env.curriculum.cfg)
        env.curriculum.cfg["stage5_cell_weights"] = [1.0] * 16

    ckpt = torch.load(args.base, map_location="cpu", weights_only=False)
    sd = ckpt["policy_state_dict"]
    actor_dim = int(sd["actor_norm.mean"].numel())
    critic_dim = int(sd["critic_norm.mean"].numel())
    if actor_dim != args.obs_dim:
        raise SystemExit(f"--obs_dim={args.obs_dim} but checkpoint actor dim={actor_dim}")
    policy = AsymmetricGRUActorCritic(
        actor_obs_dim=actor_dim,
        critic_obs_dim=critic_dim,
        est_dim=ESTIMATOR_TARGET_DIM,
        action_dim=ACTION_DIM,
        gru_hidden=int(train_cfg["ppo"]["gru_hidden_size"]),
        actor_mlp_dims=list(train_cfg["ppo"]["actor_mlp_dims"]),
        critic_mlp_dims=list(train_cfg["ppo"]["critic_mlp_dims"]),
        lead_head_residual=args.residual,
        lead_head_use_gate=not args.no_gate,
    ).to(device)
    if args.reset_lead_head:
        sd = {k: v for k, v in sd.items() if not k.startswith("lead_head.")}
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing if not k.startswith("lead_head.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    for p in policy.parameters():
        p.requires_grad = False
    for p in policy.lead_head.parameters():
        p.requires_grad = True
    if args.residual:
        # Start exactly at the estimator lead; residual grows only if labels justify it.
        with torch.no_grad():
            policy.lead_head[-1].weight.zero_()
            policy.lead_head[-1].bias.zero_()
    policy.eval()

    n = args.num_envs
    obs, _cobs = env.reset_all()
    if actor_dim == 60:
        obs = adapt_obs60(obs)
    h = policy.init_hidden(n, device)

    obs_buf, feat_buf, est_buf, label_buf = [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for _t in range(args.steps):
            mean, est, feat, h_next = policy.actor_step_features(obs, h)
            noise = torch.zeros_like(mean)
            noise[:, :2] = torch.randn_like(noise[:, :2]) * 0.03
            act = (mean + noise).clamp(-1.0, 1.0)
            obs_buf.append(obs.detach())
            feat_buf.append(feat.detach())
            est_buf.append(est.detach())
            label_buf.append(env.est_target[:, 13:15].detach().clone())
            next_obs, _cobs, _rew, done, _info = env.step(act)
            h = h_next
            if done.any():
                h[:, done, :] = 0.0
            obs = adapt_obs60(next_obs) if actor_dim == 60 else next_obs
    print(f"[Collect] {args.steps} steps x {n} envs in {time.time() - t0:.1f}s")

    obs_all = torch.cat(obs_buf, dim=0)
    feat_all = torch.cat(feat_buf, dim=0)
    est_all = torch.cat(est_buf, dim=0)
    label_all = torch.cat(label_buf, dim=0)
    with torch.no_grad():
        obs_n = policy.actor_norm(obs_all)
        x_all = policy.lead_features(obs_n, feat_all, est_all)
    print(f"[Dataset] {x_all.shape[0]} samples | lead input dim={x_all.shape[1]}")

    est_start = actor_dim + policy.gru_hidden
    est_end = est_start + 13
    plate_start = est_end
    plate_end = x_all.shape[1]

    m = x_all.shape[0]
    perm = torch.randperm(m, device=device)
    n_val = max(1, int(m * args.val_frac))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    scales = torch.tensor([env.act_scale_yaw, env.act_scale_pitch], device=device)
    est_lead = est_all[:, 13:15]

    base_rmse = rmse_deg(est_lead[val_idx], label_all[val_idx], scales)
    print(f"[Baseline] estimator lead val RMSE deg={base_rmse[0]:.3f},{base_rmse[1]:.3f}")

    def predict(head: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return est_lead[idx] + head if args.residual else head

    def loss_fn(head: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        pred = predict(head, idx)
        if args.huber_delta > 0.0:
            loss = F.smooth_l1_loss(pred, label_all[idx], beta=args.huber_delta)
        else:
            loss = F.mse_loss(pred, label_all[idx])
        if args.static_penalty > 0.0:
            spin = est_all[idx, 6].abs() * 12.0
            static = spin < 2.0
            if static.any():
                loss = loss + args.static_penalty * (head[static] ** 2).mean()
        return loss

    opt = torch.optim.Adam(policy.lead_head.parameters(), lr=args.lr)
    best = None
    best_state = None
    val_rmse = (0.0, 0.0)
    for epoch in range(1, args.epochs + 1):
        policy.lead_head.train()
        ep = torch.randperm(tr_idx.numel(), device=device)
        tot = 0.0
        nb = 0
        for start in range(0, tr_idx.numel(), args.batch):
            idx = tr_idx[ep[start : start + args.batch]]
            xb = x_all[idx]
            if args.noise_est > 0.0 or args.noise_plate > 0.0:
                xb = xb.clone()
                if args.noise_est > 0.0:
                    xb[:, est_start:est_end] += torch.randn_like(xb[:, est_start:est_end]) * args.noise_est
                if args.noise_plate > 0.0:
                    xb[:, plate_start:plate_end] += torch.randn_like(xb[:, plate_start:plate_end]) * args.noise_plate
            head = policy.lead_head(xb)
            loss = loss_fn(head, idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        policy.lead_head.eval()
        with torch.no_grad():
            head_val = policy.lead_head(x_all[val_idx])
            val_pred = predict(head_val, val_idx)
            val_loss = float(loss_fn(head_val, val_idx).item())
            val_rmse = rmse_deg(val_pred, label_all[val_idx], scales)
        if best is None or val_loss < best:
            best = val_loss
            best_state = {k: v.detach().clone() for k, v in policy.lead_head.state_dict().items()}
        print(
            f"[Epoch {epoch:02d}] train_loss={tot / max(nb, 1):.6f} val_loss={val_loss:.6f} "
            f"val_rmse_deg={val_rmse[0]:.3f},{val_rmse[1]:.3f}"
        )

    if best_state is not None:
        policy.lead_head.load_state_dict(best_state)
    out = dict(ckpt)
    out["policy_state_dict"] = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
    out["lead_head_trained"] = True
    out["lead_head_residual"] = bool(args.residual)
    out["lead_head_use_gate"] = not bool(args.no_gate)
    out["lead_head_val_rmse_deg"] = list(val_rmse)
    out["lead_head_v2"] = True
    torch.save(out, args.out)
    print(f"[Saved] {args.out} | val_rmse_deg={val_rmse[0]:.3f},{val_rmse[1]:.3f}")


if __name__ == "__main__":
    main()
