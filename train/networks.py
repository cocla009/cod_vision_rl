"""
Persistent-GRU Asymmetric Actor-Critic with Explicit Privileged State Estimator.

Architecture:
  - RunningMeanStd normalization buffers (baked into ONNX graph on export!)
  - Actor:
      obs(42) -> ObsNorm -> Linear(42, 128) + LayerNorm + ELU -> GRU(128, 128)
      GRU_out(128) -> EstimatorHead(128 -> 64 -> 13) [supervised by privileged GT]
      concat([obs_norm(42), gru_out(128), est_pred(13)]) -> ActorMLP(256, 128, 64) -> action_mean(3)
  - Critic (Asymmetric, training only):
      critic_obs(72) -> CriticNorm -> CriticMLP(512, 256, 128) -> value(1)
"""
from __future__ import annotations
import torch
import torch.nn as nn
from torch.distributions import Normal


class RunningObsNormalizer(nn.Module):
    """Online Welford running mean/std normalizer stored as buffers (ONNX-exportable)."""

    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-5) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1])
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta * delta * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-4))
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return torch.clamp(out, -self.clip, self.clip)


def _build_mlp(in_dim: int, hidden_dims: list[int], out_dim: int, act=nn.ELU) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(act())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class AsymmetricGRUActorCritic(nn.Module):
    def __init__(
        self,
        actor_obs_dim: int = 78,
        critic_obs_dim: int = 110,
        est_dim: int = 15,
        action_dim: int = 3,
        gru_hidden: int = 128,
        actor_mlp_dims: list[int] | None = None,
        critic_mlp_dims: list[int] | None = None,
        lead_head_residual: bool = False,
        lead_head_use_gate: bool = True,
    ) -> None:
        super().__init__()
        self.actor_obs_dim = actor_obs_dim
        self.critic_obs_dim = critic_obs_dim
        self.est_dim = est_dim
        self.action_dim = action_dim
        self.gru_hidden = gru_hidden

        actor_mlp_dims = actor_mlp_dims or [256, 128, 64]
        critic_mlp_dims = critic_mlp_dims or [512, 256, 128]

        self.actor_norm = RunningObsNormalizer(actor_obs_dim)
        self.critic_norm = RunningObsNormalizer(critic_obs_dim)

        # Actor temporal encoder (Persistent GRU)
        self.obs_embed = nn.Sequential(
            nn.Linear(actor_obs_dim, gru_hidden),
            nn.LayerNorm(gru_hidden),
            nn.ELU(),
        )
        self.gru = nn.GRU(input_size=gru_hidden, hidden_size=gru_hidden, num_layers=1, batch_first=False)

        # Explicit privileged state & 3D ballistic lead estimator head (skip-connected with current obs_n!)
        # Predicts: [tgt_c(3), v_rel(3), w_tgt(1), ego_v(3), r_curr(1), r_other(1), z_diff(1), lead_dyaw_act(1), lead_dpitch_act(1)]
        self.estimator_head = _build_mlp(actor_obs_dim + gru_hidden, [128, 64], est_dim)

        # Residual Actor policy head: refines convex-supervised 3D ballistic lead + optimal fire window!
        actor_in = actor_obs_dim + gru_hidden + est_dim
        self.actor_head = _build_mlp(actor_in, actor_mlp_dims, action_dim)
        # Learnable log_std (initial std ≈ 0.18 yaw/pitch residual + 0.45 fire exploration)
        self.log_std = nn.Parameter(torch.tensor([-1.7, -1.7, -0.80], dtype=torch.float32))

        # Asymmetric Critic (training only)
        self.critic_head = _build_mlp(critic_obs_dim, critic_mlp_dims, 1)

        # Dedicated plate-aware lead head: predicts the 2 lead action dims from
        # normalized obs + GRU feature + predicted target state + visible plate packet.
        # Kept separate from estimator_head so it can be supervised/frozen independently.
        self.plate_feat_idx = (
            [8, 9, 10, 11, 12, 13, 17, 26, 27, 28, 29, 30, 31, 35]
            if actor_obs_dim == 60
            else [8, 9, 10, 11, 12, 13, 17, 26, 27, 28, 29, 30, 31, 35, 44, 45, 46, 47, 48, 49, 53]
        )
        lead_in_dim = actor_obs_dim + gru_hidden + 13 + len(self.plate_feat_idx)
        self.lead_head = _build_mlp(lead_in_dim, [256, 128], 2)
        self.lead_head_residual = bool(lead_head_residual)
        self.lead_head_use_gate = bool(lead_head_use_gate)
        # Use the dedicated lead head only for spinning targets; static/translating
        # targets keep the estimator lead. Soft gate 3–5 rad/s avoids chatter.
        self.lead_head_spin_gate_lo = 3.0  # rad/s
        self.lead_head_spin_gate_hi = 5.0  # rad/s
        # For residual lead heads: attenuate the residual smoothly near zero spin
        # so static/low-speed targets fall back to the estimator lead without a
        # hard predictor switch.
        self.lead_head_static_atten_lo = 0.2  # rad/s
        self.lead_head_static_atten_hi = 0.8  # rad/s

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        # Small final layer init for smooth initial policy & zero initial residual lead bias
        nn.init.orthogonal_(self.actor_head[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor_head[-1].bias)
        nn.init.orthogonal_(self.estimator_head[-1].weight, gain=0.02)
        nn.init.zeros_(self.estimator_head[-1].bias)
        # Slight positive bias on initial fire logit so agent explores shooting immediately!
        with torch.no_grad():
            self.actor_head[-1].bias[2] = 0.25

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.gru_hidden), device=device)

    def _compose_residual_action(self, raw_act: torch.Tensor, est_pred: torch.Tensor) -> torch.Tensor:
        """
        Residual Lead Control (100% Sim2Real legal):
          yaw/pitch = clamp(est_lead_act.detach() + 0.35 * raw_residual, -1, 1)
          fire      = raw_act[..., 2] in [-1, 1]
        Anchors aiming directly onto the convex-supervised 3D ballistic lead while RL learns
        fine dynamic/latency residual compensation & optimal fire-window gating!
        """
        base_lead = torch.clamp(est_pred[..., 13:15].detach(), -1.0, 1.0)
        zeros_fire = torch.zeros_like(base_lead[..., :1])
        base_pad = torch.cat([base_lead, zeros_fire], dim=-1)
        res_scale = raw_act.new_tensor([0.35, 0.35, 1.0])
        return torch.clamp(base_pad + res_scale * raw_act, -1.0, 1.0)

    def lead_features(
        self,
        obs_n: torch.Tensor,
        feat: torch.Tensor,
        est_pred: torch.Tensor,
    ) -> torch.Tensor:
        plate = obs_n[..., self.plate_feat_idx]
        return torch.cat([obs_n, feat, est_pred[..., :13], plate], dim=-1)

    def actor_step_features(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        lead_override: torch.Tensor | None = None,
        use_lead_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward returning (mean, est_pred, feat, h_out)."""
        obs_n = self.actor_norm(obs)
        emb = self.obs_embed(obs_n).unsqueeze(0)  # [1, B, H]
        gru_out, h_out = self.gru(emb, h_in)      # [1, B, H], [1, B, H]
        feat = gru_out.squeeze(0)                 # [B, H]
        est_pred = self.estimator_head(torch.cat([obs_n, feat], dim=-1))  # [B, 15]
        est_used = est_pred
        if use_lead_head:
            head = self.lead_head(self.lead_features(obs_n, feat, est_pred))
            if self.lead_head_residual:
                spin = est_pred[:, 6].abs() * 12.0
                atten = torch.clamp(
                    (spin - self.lead_head_static_atten_lo)
                    / (self.lead_head_static_atten_hi - self.lead_head_static_atten_lo),
                    0.0,
                    1.0,
                ).unsqueeze(-1)
                lead = est_pred[:, 13:15] + atten * head
            else:
                lead = head
            if self.lead_head_use_gate:
                spin = est_pred[:, 6].abs() * 12.0
                gate = torch.clamp(
                    (spin - self.lead_head_spin_gate_lo)
                    / (self.lead_head_spin_gate_hi - self.lead_head_spin_gate_lo),
                    0.0,
                    1.0,
                ).unsqueeze(-1)
                lead = gate * lead + (1.0 - gate) * est_pred[:, 13:15]
            est_used = est_pred.clone()
            est_used[:, 13:15] = lead
        if lead_override is not None:
            est_used = est_pred.clone() if est_used is est_pred else est_used
            est_used[:, 13:15] = lead_override
        actor_in = torch.cat([obs_n, feat, est_used.detach()], dim=-1)
        raw_act = torch.tanh(self.actor_head(actor_in))
        mean = self._compose_residual_action(raw_act, est_used)
        return mean, est_pred, feat, h_out

    def actor_step(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        lead_override: torch.Tensor | None = None,
        use_lead_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward: obs [B, 42], h_in [1, B, H] -> (mean [B, 3], est [B, 15], h_out [1, B, H])."""
        mean, est_pred, _feat, h_out = self.actor_step_features(
            obs, h_in, lead_override=lead_override, use_lead_head=use_lead_head
        )
        return mean, est_pred, h_out

    def actor_sequence(
        self,
        obs_seq: torch.Tensor,
        h_init: torch.Tensor,
        dones_seq: torch.Tensor,
        use_lead_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sequence forward for truncated BPTT with mid-sequence episode resets!
        obs_seq:   [T, B, 42]
        h_init:    [1, B, H]
        dones_seq: [T, B] (1.0 when step t ended an episode, so step t+1 starts with h=0)
        Returns: (means [T, B, 3], est_preds [T, B, 13])
        """
        T, B, _ = obs_seq.shape
        obs_n = self.actor_norm(obs_seq)
        emb = self.obs_embed(obs_n)  # [T, B, H]

        # Fast fused cuDNN GRU over contiguous segments between episode resets!
        # (Runs 1 single fused CUDA kernel instead of 48 Python steps when no reset occurs!)
        h = h_init
        any_done_per_t = (dones_seq > 0.5).any(dim=1)  # [T]
        if not any_done_per_t[:-1].any():
            feats, _ = self.gru(emb, h)  # Single fused cuDNN call! [T, B, H]
        else:
            gru_outs = []
            seg_start = 0
            reset_ts = any_done_per_t[:-1].nonzero(as_tuple=False).squeeze(-1).tolist()
            for rt in reset_ts:
                out_seg, h = self.gru(emb[seg_start : rt + 1], h)
                gru_outs.append(out_seg)
                mask = (1.0 - dones_seq[rt]).view(1, B, 1)
                h = h * mask
                seg_start = rt + 1
            if seg_start < T:
                out_seg, h = self.gru(emb[seg_start:T], h)
                gru_outs.append(out_seg)
            feats = torch.cat(gru_outs, dim=0)  # [T, B, H]
        est_preds = self.estimator_head(torch.cat([obs_n, feats], dim=-1))  # [T, B, 15]
        est_used = est_preds
        if use_lead_head:
            head = self.lead_head(self.lead_features(obs_n, feats, est_preds))
            if self.lead_head_residual:
                spin = est_preds[..., 6].abs() * 12.0
                atten = torch.clamp(
                    (spin - self.lead_head_static_atten_lo)
                    / (self.lead_head_static_atten_hi - self.lead_head_static_atten_lo),
                    0.0,
                    1.0,
                ).unsqueeze(-1)
                lead = est_preds[..., 13:15] + atten * head
            else:
                lead = head
            if self.lead_head_use_gate:
                spin = est_preds[..., 6].abs() * 12.0
                gate = torch.clamp(
                    (spin - self.lead_head_spin_gate_lo)
                    / (self.lead_head_spin_gate_hi - self.lead_head_spin_gate_lo),
                    0.0,
                    1.0,
                ).unsqueeze(-1)
                lead = gate * lead + (1.0 - gate) * est_preds[..., 13:15]
            est_used = torch.cat([est_preds[..., :13], lead], dim=-1)
        actor_in = torch.cat([obs_n, feats, est_used.detach()], dim=-1)
        raw_acts = torch.tanh(self.actor_head(actor_in))
        means = self._compose_residual_action(raw_acts, est_used)
        return means, est_preds

    def _clamped_std(self) -> torch.Tensor:
        """Per-channel std bounds: keep yaw/pitch >= 0.027 (~0.3 deg) and fire >= 0.20 (unfrozen yet low misfire noise!)."""
        lo = self.log_std.new_tensor([-3.6, -3.6, -1.60])
        hi = self.log_std.new_tensor([0.5, 0.5, 0.5])
        return torch.exp(torch.clamp(self.log_std, min=lo, max=hi))

    def act_sample(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        deterministic: bool = False,
        use_lead_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, est_pred, h_out = self.actor_step(obs, h_in, use_lead_head=use_lead_head)
        std = self._clamped_std().expand_as(mean)
        if deterministic:
            return mean, torch.zeros(obs.shape[0], device=obs.device), est_pred, h_out
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        # Return RAW unclamped action so evaluate_sequence() computes exact on-policy log_prob!
        # (env.step() clamps actions to [-1, 1] internally.)
        return action, log_prob, est_pred, h_out

    def evaluate_critic(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic_head(self.critic_norm(critic_obs)).squeeze(-1)

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,
        critic_obs_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        h_init: torch.Tensor,
        dones_seq: torch.Tensor,
        use_lead_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        means, est_preds = self.actor_sequence(
            obs_seq, h_init, dones_seq, use_lead_head=use_lead_head
        )
        std = self._clamped_std().expand_as(means)
        dist = Normal(means, std)
        log_probs = dist.log_prob(actions_seq).sum(dim=-1)  # [T, B]
        entropy = dist.entropy().sum(dim=-1)                # [T, B]
        values = self.critic_head(self.critic_norm(critic_obs_seq)).squeeze(-1)  # [T, B]
        return log_probs, entropy, values, est_preds, means, std


class ONNXDeployActor(nn.Module):
    """Stateless single-step export wrapper for OpenVINO C++20 deployment."""

    def __init__(self, ac: AsymmetricGRUActorCritic, use_lead_head: bool = False) -> None:
        super().__init__()
        self.actor_norm = ac.actor_norm
        self.obs_embed = ac.obs_embed
        self.gru = ac.gru
        self.estimator_head = ac.estimator_head
        self.actor_head = ac.actor_head
        self.lead_head = ac.lead_head
        self.plate_feat_idx = list(ac.plate_feat_idx)
        self.use_lead_head = bool(use_lead_head)
        self.lead_head_spin_gate_lo = float(ac.lead_head_spin_gate_lo)
        self.lead_head_spin_gate_hi = float(ac.lead_head_spin_gate_hi)
        self.lead_head_static_atten_lo = float(ac.lead_head_static_atten_lo)
        self.lead_head_static_atten_hi = float(ac.lead_head_static_atten_hi)
        self.lead_head_residual = bool(ac.lead_head_residual)
        self.lead_head_use_gate = bool(ac.lead_head_use_gate)

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        obs:  [1, 42] float32
        h_in: [1, 1, 128] float32
        Returns:
          action_mean: [1, 3] float32 in [-1, 1] -> [Δyaw, Δpitch, fire_logit]
          est_pred:    [1, 13] float32 (for debug/logging)
          h_out:       [1, 1, 128] float32
        """
        obs_n = self.actor_norm(obs)
        emb = self.obs_embed(obs_n).unsqueeze(0)
        gru_out, h_out = self.gru(emb, h_in)
        feat = gru_out.squeeze(0)
        est_pred = self.estimator_head(torch.cat([obs_n, feat], dim=-1))
        if self.use_lead_head:
            plate = obs_n[:, self.plate_feat_idx]
            head = self.lead_head(torch.cat([obs_n, feat, est_pred[:, :13], plate], dim=-1))
            if self.lead_head_residual:
                spin = est_pred[:, 6].abs() * 12.0
                atten = torch.clamp(
                    (spin - self.lead_head_static_atten_lo)
                    / (self.lead_head_static_atten_hi - self.lead_head_static_atten_lo),
                    0.0,
                    1.0,
                ).unsqueeze(-1)
                lead = est_pred[:, 13:15] + atten * head
            else:
                lead = head
            if self.lead_head_use_gate:
                spin = est_pred[:, 6].abs() * 12.0
                gate = torch.clamp(
                    (spin - self.lead_head_spin_gate_lo)
                    / (self.lead_head_spin_gate_hi - self.lead_head_spin_gate_lo),
                    0.0,
                    1.0,
                ).unsqueeze(-1)
                lead = gate * lead + (1.0 - gate) * est_pred[:, 13:15]
            est_used = torch.cat([est_pred[:, :13], lead], dim=-1)
        else:
            est_used = est_pred
        actor_in = torch.cat([obs_n, feat, est_used], dim=-1)
        raw_act = torch.tanh(self.actor_head(actor_in))
        base_lead = torch.clamp(est_used[:, 13:15], -1.0, 1.0)
        zeros_fire = torch.zeros_like(base_lead[:, :1])
        base_pad = torch.cat([base_lead, zeros_fire], dim=-1)
        res_scale = raw_act.new_tensor([0.35, 0.35, 1.0])
        action_mean = torch.clamp(base_pad + res_scale * raw_act, -1.0, 1.0)
        return action_mean, est_pred, h_out
