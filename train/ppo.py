"""
RSL-RL Style Recurrent PPO Trainer with Truncated BPTT, Adaptive KL LR Schedule,
and Explicit Privileged State Estimator Auxiliary Supervision.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import AsymmetricGRUActorCritic


class RecurrentPPO:
    def __init__(
        self,
        policy: AsymmetricGRUActorCritic,
        ppo_cfg: dict,
        device: torch.device,
    ) -> None:
        self.policy = policy.to(device)
        self.device = device
        self.cfg = ppo_cfg

        self.num_epochs = int(ppo_cfg["num_epochs"])
        self.num_minibatches = int(ppo_cfg["num_minibatches"])
        self.gamma = float(ppo_cfg["gamma"])
        self.gae_lambda = float(ppo_cfg["gae_lambda"])
        self.clip_param = float(ppo_cfg["clip_param"])
        self.entropy_coef = float(ppo_cfg["entropy_coef"])
        self.value_loss_coef = float(ppo_cfg["value_loss_coef"])
        self.estimator_loss_coef = float(ppo_cfg["estimator_loss_coef"])
        self.estimator_only = bool(ppo_cfg.get("estimator_only", False))
        self.freeze_backbone = bool(ppo_cfg.get("freeze_backbone", False))
        self.use_lead_head = bool(ppo_cfg.get("use_lead_head", False))
        self.max_grad_norm = float(ppo_cfg["max_grad_norm"])
        self.lr = float(ppo_cfg["learning_rate"])
        self.desired_kl = float(ppo_cfg["desired_kl"])

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr, eps=1e-5)
        # Dedicated supervised optimizer for GRU + EstimatorHead (synced LR prevents fighting PPO over GRU!)
        est_params = (
            list(self.policy.estimator_head.parameters())
            if self.estimator_only
            else list(self.policy.obs_embed.parameters())
            + list(self.policy.gru.parameters())
            + list(self.policy.estimator_head.parameters())
        )
        self.est_optimizer = None if self.freeze_backbone else torch.optim.Adam(est_params, lr=4.0e-4, eps=1e-5)

    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        last_value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation over [T, N] rollout."""
        T, N = rewards.shape
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros(N, device=self.device)
        for t in reversed(range(T)):
            next_val = last_value if t == T - 1 else values[t + 1]
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        return advantages, returns

    def update(self, storage: dict[str, torch.Tensor]) -> dict[str, float]:
        """
        storage keys (all on GPU):
          obs:        [T, N, 42]
          critic_obs: [T, N, 72]
          actions:    [T, N, 3]
          log_probs:  [T, N]
          values:     [T, N]
          rewards:    [T, N]
          dones:      [T, N]
          est_target: [T, N, 13]
          h_init:     [1, N, H]
          last_value: [N]
        """
        T, N, _ = storage["obs"].shape
        advantages, returns = self.compute_gae(
            storage["rewards"], storage["values"], storage["dones"], storage["last_value"]
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # IMPORTANT: Do NOT update obs normalizers before PPO epochs!
        # Rollout old_lp was computed with the previous normalizer stats; updating after
        # PPO epochs guarantees exact on-policy ratio == 1.0 and kl == 0.0 at epoch 0.
        env_batch = max(N // self.num_minibatches, 1)

        tot_pg_loss = torch.zeros((), device=self.device)
        tot_v_loss = torch.zeros((), device=self.device)
        tot_ent = torch.zeros((), device=self.device)
        tot_est_loss = torch.zeros((), device=self.device)
        tot_kl = torch.zeros((), device=self.device)
        n_updates = 0
        use_bf16 = (self.device.type == "cuda") and torch.cuda.is_bf16_supported()

        for _ in range(self.num_epochs):
            if self.estimator_only:
                break
            perm = torch.randperm(N, device=self.device)
            epoch_kl = torch.zeros((), device=self.device)
            epoch_mb = 0
            for start in range(0, N, env_batch):
                idx = perm[start : start + env_batch]
                if idx.numel() == 0:
                    continue

                obs_b = storage["obs"][:, idx]
                cobs_b = storage["critic_obs"][:, idx]
                act_b = storage["actions"][:, idx]
                old_lp_b = storage["log_probs"][:, idx]
                adv_b = advantages[:, idx]
                ret_b = returns[:, idx]
                old_v_b = storage["values"][:, idx]
                dones_b = storage["dones"][:, idx]
                est_gt_b = storage["est_target"][:, idx]
                h0_b = storage["h_init"][:, idx]

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    new_lp, ent, new_v, est_pred, _, _ = self.policy.evaluate_sequence(
                        obs_b, cobs_b, act_b, h0_b, dones_b,
                        use_lead_head=self.use_lead_head,
                    )

                    log_ratio = new_lp - old_lp_b
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()

                    surr1 = adv_b * ratio
                    surr2 = adv_b * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
                    pg_loss = -torch.min(surr1, surr2).mean()

                    # Clipped value loss
                    v_clipped = old_v_b + torch.clamp(new_v - old_v_b, -self.clip_param, self.clip_param)
                    v_loss = 0.5 * torch.max((new_v - ret_b) ** 2, (v_clipped - ret_b) ** 2).mean()
                    ent_mean = ent.mean()

                    # PPO updates actor_head + critic + log_std without shifting estimator_head mid-epoch
                    # (keeps residual base_lead stationary so PPO KL stays exact & stable!)
                    loss = (
                        pg_loss
                        + self.value_loss_coef * v_loss
                        - self.entropy_coef * ent_mean
                    )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Accumulate on GPU without per-minibatch CPU sync stalls!
                epoch_kl += approx_kl.detach()
                epoch_mb += 1
                tot_pg_loss += pg_loss.detach()
                tot_v_loss += v_loss.detach()
                tot_ent += ent_mean.detach()
                tot_kl += approx_kl.detach()
                n_updates += 1

            # Adaptive KL LR schedule once per epoch (single sync per epoch)
            if self.desired_kl > 0.0 and epoch_mb > 0:
                mean_ep_kl = float((epoch_kl / epoch_mb).item())
                if mean_ep_kl > self.desired_kl * 2.0:
                    self.lr = max(5e-5, self.lr / 1.5)
                elif mean_ep_kl < self.desired_kl * 0.5 and mean_ep_kl > 0.0:
                    self.lr = min(1e-3, self.lr * 1.25)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = self.lr

        # Decoupled supervised MSE update for GRU + EstimatorHead (1 gentle epoch synced with PPO LR -> zero KL shocks!)
        est_updates = 0
        if self.est_optimizer is not None:
            est_lr = min(4.0e-4, max(1.0e-4, self.lr))
            for pg in self.est_optimizer.param_groups:
                pg["lr"] = est_lr
            for _ in range(1):
                perm = torch.randperm(N, device=self.device)
                for mb_start in range(0, N, env_batch):
                    idx = perm[mb_start : mb_start + env_batch]
                    if idx.numel() == 0:
                        continue
                    obs_b = storage["obs"][:, idx]
                    dones_b = storage["dones"][:, idx]
                    est_gt_b = storage["est_target"][:, idx]
                    h0_b = storage["h_init"][:, idx]

                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        _, est_pred = self.policy.actor_sequence(obs_b, h0_b, dones_b)
                        est_sq = (est_pred - est_gt_b) ** 2
                        if est_sq.shape[-1] >= 15:
                            w_est = est_sq.new_ones(est_sq.shape[-1])
                            w_est[13:15] = 8.0
                            est_loss = (est_sq * w_est).mean()
                        else:
                            est_loss = est_sq.mean()

                    self.est_optimizer.zero_grad(set_to_none=True)
                    (self.estimator_loss_coef * est_loss).backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.est_optimizer.step()
                    tot_est_loss += est_loss.detach()
                    est_updates += 1

        # Update observation normalizers AFTER PPO + Estimator epochs for the next rollout!
        # Estimator-only / frozen backbone keeps the actor's input distribution frozen.
        if not self.estimator_only and not self.freeze_backbone:
            self.policy.actor_norm.update(storage["obs"])
            self.policy.critic_norm.update(storage["critic_obs"])

        denom = max(n_updates, 1)
        est_denom = max(est_updates, 1)
        return {
            "pg_loss": float(tot_pg_loss.item()) / denom,
            "v_loss": float(tot_v_loss.item()) / denom,
            "entropy": float(tot_ent.item()) / denom,
            "est_rmse": (float(tot_est_loss.item()) / est_denom) ** 0.5,
            "kl": float(tot_kl.item()) / denom,
            "lr": self.lr,
        }
