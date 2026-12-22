"""
V3 Sequence BPTT + Multi-Round Closed-Loop DAgger Trainer & ONNX Exporter.

Supports:
  - Model A: V3NeuralPhysicsPolicy (78-dim GRU-256 + L(t) 4-plate state + ONNX differentiable ballistics + residual + P(hit))
  - Model B: V3PureNeural4PlatePolicy (same backbone + P(hit), pure-neural 4-plate multi-head + selector)
  - Strictly adheres to ADR-016: 100% 0.5-5.0m Stage5 4x4 uniform sampling with full DR.
  - Never touches locked v2s2 or 1175 fallback artifacts.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from sim.auto_aim_env import RMAutoAimEnv
from train.eval_deterministic import EvalCell, build_eval_env
from train.v3_losses import (
    compute_model_a_loss,
    compute_model_b_loss,
    compute_replay_hit_prob,
    extract_step_gt_labels,
)
from train.v3_ballistics_cfg import DEFAULT_BALLISTICS_CFG as _BALLISTICS_CFG
from train.v3_networks import (
    ONNXDeployV3Actor,
    V3NeuralPhysicsPolicy,
    V3PureNeural4PlatePolicy,
)
from verify.diagnose_v3_ceiling import compute_oracle_lead_lookahead, stratified_metrics


def build_uniform_stage5_env(
    robot_cfg: dict,
    train_cfg: dict,
    num_envs: int,
    seq_len: int,
    device: torch.device,
    dist_range: tuple[float, float] = (0.5, 5.0),
    far_guard_frac: float = 0.0,
    far_guard_range: tuple[float, float] = (5.0, 7.5),
    ego_move_frac: float = 0.50,
    spin_move_tgt_frac: float = 0.25,
) -> RMAutoAimEnv:
    """Create Stage5 full-DR env on 0.5-5.0m (+ optional approved far-guard, ego_move & Spin+Strafe emphasis)."""
    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=num_envs, device=device, force_stage=4)
    env.max_ep_steps = seq_len + 10
    env.max_fov_lost_steps = 10**9  # Unbroken full-length trajectories for sequence BPTT

    def uniform_params(n: int):
        if abs(float(ego_move_frac) - 0.50) < 1e-4 and abs(float(spin_move_tgt_frac) - 0.25) < 1e-4:
            # Exact balanced 4x4 coverage across all 16 cells
            cell_ids = torch.arange(n, device=device) % 16
            perm = torch.randperm(n, device=device)
            cell_ids = cell_ids[perm]
            ego_m = cell_ids // 4
            tgt_m = cell_ids % 4
        else:
            p_mv = min(max(float(ego_move_frac), 0.2), 0.8)
            p_st = 0.5 * (1.0 - p_mv)
            p_em = 0.5 * p_mv
            e_probs = torch.tensor([p_st, p_st, p_em, p_em], device=device)
            ego_m = torch.multinomial(e_probs, n, replacement=True)
            p_sm = min(max(float(spin_move_tgt_frac), 0.15), 0.45)
            p_oth = (1.0 - p_sm) / 3.0
            t_probs = torch.tensor([p_oth, p_oth, p_oth, p_sm], device=device)
            tgt_m = torch.multinomial(t_probs, n, replacement=True)
        return {
            "ego_modes": ego_m,
            "tgt_modes": tgt_m,
            "dist_range": (float(dist_range[0]), float(dist_range[1])),
            "ego_v_max": 2.5,
            "ego_w_max": 12.0,
            "tgt_v_max": 3.0,
            "tgt_w_max": 12.0,
            "dr_scale": 1.0,
            "dist_far_frac": float(far_guard_frac),
            "dist_far_range": (float(far_guard_range[0]), float(far_guard_range[1])),
        }

    env.curriculum.sample_reset_params = uniform_params
    return env


@torch.no_grad()
def collect_trajectories(
    env: RMAutoAimEnv,
    seq_len: int,
    num_batches: int,
    policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy | None,
    beta_lookahead: float,
    dt_slew: float,
    k_mc_fire: int,
    oracle_mix: float,
    aim_noise_std: float,
    sharp_turn_frac: float = 0.0,
    mode_switch_frac: float = 0.0,
    use_plate_hyst: bool = False,
    use_front_gate: bool = False,
    use_tgt_acc_only: bool = False,
    dt_acc_max: float = 0.25,
    use_replay_phit: bool = False,
    use_singer_acc: bool = False,
    tau_singer: float = 0.18,
    dt_aim_ff: float = 0.0,
    dt_aim_ff_yaw: float | None = None,
    dt_aim_ff_pitch: float | None = None,
    slow_w_max: float = _BALLISTICS_CFG.slow_w_max,
    hyst_gain: float = _BALLISTICS_CFG.hyst_gain,
    v_bullet_nom: float = _BALLISTICS_CFG.v_bullet_nom,
    center_lock_lo_rads: float = 0.0,
    center_lock_hi_rads: float = 0.0,
    leaving_angle_deg: float = 0.0,
) -> dict[str, torch.Tensor]:
    """
    Collect full unbroken trajectories of shape [T, N_total, ...] stored on CPU RAM.
    When policy is None (Round 0), runs noisy Oracle Lead + diverse fire timings.
    When policy is provided (DAgger Round >= 1), runs closed-loop policy on (1 - oracle_mix) envs
    and noisy Oracle on oracle_mix envs.
    """
    if policy is not None:
        policy.eval()
    dev = env.device
    N = env.N

    all_obs = []
    all_gt: dict[str, list[torch.Tensor]] = {}

    for _b in range(num_batches):
        obs, _ = env.reset_all()
        h = policy.init_hidden(N, dev) if policy is not None else None

        # V3.3 sharp-turn curriculum: shorten velocity-change intervals & inject ~180 deg reversals
        sharp_mask = (
            (torch.rand(N, device=dev) < sharp_turn_frac)
            if sharp_turn_frac > 0.0
            else torch.zeros(N, dtype=torch.bool, device=dev)
        )
        if sharp_mask.any():
            n_sh = int(sharp_mask.sum().item())
            env.arena.tgt_vel_change_t[sharp_mask] = 0.35 + 0.60 * torch.rand(n_sh, device=dev)

        # V3.4 M3 mid-episode mode-switching curriculum: abrupt Static <-> Spin <-> Strafe <-> Spin+Strafe
        if mode_switch_frac > 0.0 and seq_len >= 120:
            do_sw = torch.rand(N, device=dev) < mode_switch_frac
            sw_lo = min(80, max(30, seq_len // 4))
            sw_hi = min(220, max(sw_lo + 10, (seq_len * 3) // 4))
            switch_step = torch.where(
                do_sw,
                torch.randint(sw_lo, sw_hi, (N,), device=dev),
                torch.full((N,), 10**9, dtype=torch.long, device=dev),
            )
        else:
            switch_step = torch.full((N,), 10**9, dtype=torch.long, device=dev)

        # Per-env rollout mode (fixed across each episode for clean temporal trajectories)
        use_oracle = (
            torch.ones(N, dtype=torch.bool, device=dev)
            if policy is None
            else (torch.rand(N, device=dev) < oracle_mix)
        )
        # Half of policy envs run exact clean closed-loop (unbiased P(hit) calibration),
        # half run light exploration noise for DAgger recovery robustness.
        # Oracle envs include broader aim perturbations (up to 3x) so Round 0 sees wide off-axis offsets!
        has_noise = use_oracle | (torch.rand(N, device=dev) < 0.5)
        noise_scale = torch.where(
            use_oracle,
            torch.where(torch.rand(N, device=dev) < 0.50, aim_noise_std * 3.0, aim_noise_std),
            torch.where(has_noise, aim_noise_std * 0.5, 0.0),
        ).unsqueeze(-1)
        # Slow random aim bias on 25% of Oracle envs so R0 covers sustained off-center tracking (e.g. +/-8 deg)
        oracle_bias = torch.where(
            (use_oracle & (torch.rand(N, device=dev) < 0.25)).unsqueeze(-1),
            (torch.rand((N, 2), device=dev) * 2.0 - 1.0) * 0.25,
            torch.zeros((N, 2), device=dev),
        )
        # Diverse fire threshold per oracle env so fire_ready / cooldown / prev_action states are rich
        oracle_fire_tau = torch.where(
            torch.rand(N, device=dev) < 0.5,
            torch.zeros(N, device=dev),
            0.20 + 0.55 * torch.rand(N, device=dev),
        )

        ep_obs = []
        ep_gt: dict[str, list[torch.Tensor]] = {}
        if use_replay_phit:
            tr_d_muz, tr_piv, tr_ev, tr_ap, tr_an, tr_fd = [], [], [], [], [], []
            zero_dt_n = torch.zeros(N, device=dev)

        for _t in range(seq_len):
            # V3.4 M3: apply mid-episode target mode switch cleanly before GT snapshot & step
            if mode_switch_frac > 0.0:
                sw_now = switch_step == _t
                if sw_now.any():
                    sidx = sw_now.nonzero(as_tuple=False).squeeze(-1)
                    ns = sidx.numel()
                    old_m = env.arena.tgt_mode[sidx]
                    new_m = (old_m + torch.randint(1, 4, (ns,), device=dev)) % 4
                    env.arena.tgt_mode[sidx] = new_m

                    has_sp = (new_m == 1) | (new_m == 3)
                    has_mv = (new_m == 2) | (new_m == 3)

                    sign_s = torch.where(torch.rand(ns, device=dev) < 0.5, 1.0, -1.0)
                    use_var = (torch.rand(ns, device=dev) < 0.45).float()
                    amp = use_var * (1.5 + 3.0 * torch.rand(ns, device=dev))
                    w_cap = torch.clamp(12.0 - amp, min=3.0)
                    w0_mag = 3.0 + (w_cap - 3.0) * torch.rand(ns, device=dev)
                    w0 = torch.where(has_sp, sign_s * w0_mag, torch.zeros(ns, device=dev))
                    amp = torch.where(has_sp, amp, torch.zeros(ns, device=dev))
                    freq = 0.35 + 0.65 * torch.rand(ns, device=dev)
                    phase = 2.0 * math.pi * torch.rand(ns, device=dev)

                    env.arena.tgt_spin_w0[sidx] = w0
                    env.arena.tgt_spin_amp[sidx] = amp
                    env.arena.tgt_spin_freq[sidx] = freq
                    env.arena.tgt_spin_phase[sidx] = phase
                    w_inst = torch.where(
                        has_sp,
                        torch.clamp(
                            w0 + amp * torch.sin(2.0 * math.pi * freq * env.arena.sim_time[sidx] + phase),
                            -12.0,
                            12.0,
                        ),
                        torch.zeros(ns, device=dev),
                    )
                    env.arena.tgt_yaw_vel[sidx] = w_inst

                    # Trigger immediate move command or brake cleanly to zero
                    env.arena.tgt_vel_change_t[sidx] = torch.where(
                        has_mv, torch.zeros(ns, device=dev), torch.full((ns,), 10.0, device=dev)
                    )
                    env.arena.tgt_vel_cmd[sidx] = torch.where(
                        has_mv.unsqueeze(-1), env.arena.tgt_vel_cmd[sidx], torch.zeros((ns, 2), device=dev)
                    )

            gt = extract_step_gt_labels(
                env,
                beta_lookahead=beta_lookahead,
                dt_slew=dt_slew,
                k_mc_fire=k_mc_fire,
                use_plate_hyst=use_plate_hyst,
                use_front_gate=use_front_gate,
                use_tgt_acc_only=use_tgt_acc_only,
                dt_acc_max=dt_acc_max,
                skip_mc_fire=use_replay_phit,
                use_singer_acc=use_singer_acc,
                tau_singer=tau_singer,
                dt_aim_ff=dt_aim_ff,
                dt_aim_ff_yaw=dt_aim_ff_yaw,
                dt_aim_ff_pitch=dt_aim_ff_pitch,
                slow_w_max=slow_w_max,
                hyst_gain=hyst_gain,
                v_bullet_nom=v_bullet_nom,
                center_lock_lo_rads=center_lock_lo_rads,
                center_lock_hi_rads=center_lock_hi_rads,
                leaving_angle_deg=leaving_angle_deg,
            )
            if use_replay_phit:
                R_wb_t = env.gimbal.get_rotmat_world(env.arena.ego_roll_tilt)
                tr_d_muz.append(R_wb_t[:, :, 0].clone())
                tr_piv.append(env.arena.get_ego_pitch_pivot_world().clone())
                tr_ev.append(env.arena.ego_vel.clone())
                ap0_w, an0_w, _ = env.arena.predict_armors_at(zero_dt_n)
                tr_ap.append(ap0_w.clone())
                tr_an.append(an0_w.clone())
                tr_fd.append(env.get_effective_fire_delay_s().clone())
            ep_obs.append(obs.detach().clone())
            gt["fire_mask"] = torch.ones(N, device=dev) if policy is None else (~use_oracle).float()
            gt["mode_sw_mask"] = ((_t >= switch_step) & (_t < switch_step + 50)).float()
            for k, v in gt.items():
                ep_gt.setdefault(k, []).append(v.detach().clone())

            # Compute action
            ff_any = max(
                float(dt_aim_ff),
                float(dt_aim_ff_yaw) if dt_aim_ff_yaw is not None else 0.0,
                float(dt_aim_ff_pitch) if dt_aim_ff_pitch is not None else 0.0,
            )
            if ff_any > 0.0 or center_lock_hi_rads > center_lock_lo_rads:
                oracle_aim = torch.stack(
                    [
                        torch.clamp(gt["best_dyaw"] / float(env.act_scale_yaw), -1.0, 1.0),
                        torch.clamp(gt["best_dpitch"] / float(env.act_scale_pitch), -1.0, 1.0),
                    ],
                    dim=-1,
                )
            else:
                oracle_aim = compute_oracle_lead_lookahead(env, beta=beta_lookahead, dt_slew=dt_slew)
            if use_replay_phit:
                ang_o = torch.sqrt(gt["best_dyaw"] ** 2 + gt["best_dpitch"] ** 2)
                oracle_fire = torch.where(
                    ang_o < (0.04 + 0.08 * oracle_fire_tau),
                    torch.ones(N, device=dev),
                    -torch.ones(N, device=dev),
                ).unsqueeze(-1)
            else:
                oracle_fire = torch.where(
                    gt["p_hit_mc"] >= oracle_fire_tau,
                    torch.ones(N, device=dev),
                    -torch.ones(N, device=dev),
                ).unsqueeze(-1)
            oracle_act = torch.cat([oracle_aim, oracle_fire], dim=-1)

            if policy is not None:
                pol_act, _est, h = policy.actor_step(obs, h)
                act = torch.where(use_oracle.unsqueeze(-1), oracle_act, pol_act)
            else:
                act = oracle_act

            if aim_noise_std > 0.0:
                eps = torch.randn((N, 2), device=dev) * noise_scale + oracle_bias
                act = act.clone()
                act[:, :2] = torch.clamp(act[:, :2] + eps, -1.0, 1.0)

            if sharp_turn_frac > 0.0:
                prev_t_chg = env.arena.tgt_vel_change_t.clone()
                prev_v = env.arena.tgt_vel[:, :2].clone()

            obs, _, _, _, _ = env.step(act)

            if sharp_turn_frac > 0.0:
                just_chg = sharp_mask & (env.arena.tgt_vel_change_t > prev_t_chg + 0.1)
                if just_chg.any():
                    idx = just_chg.nonzero(as_tuple=False).squeeze(-1)
                    env.arena.tgt_vel_change_t[idx] = 0.35 + 0.60 * torch.rand(idx.numel(), device=dev)
                    # Inject true ~180 deg strafe reversals on 50% of safe-distance sharp turns
                    rel_xy = env.arena.tgt_pos[idx, :2] - env.arena.ego_pos[idx, :2]
                    d_now = torch.linalg.norm(rel_xy, dim=-1)
                    v_sp = torch.linalg.norm(prev_v[idx], dim=-1)
                    do_rev = (torch.rand(idx.numel(), device=dev) < 0.5) & (d_now > 1.2) & (d_now < 6.8) & (v_sp > 0.6)
                    if do_rev.any():
                        ridx = idx[do_rev]
                        v_dir = -prev_v[ridx] / torch.clamp(torch.linalg.norm(prev_v[ridx], dim=-1, keepdim=True), min=1e-4)
                        new_sp = 1.5 + 1.5 * torch.rand((ridx.numel(), 1), device=dev)
                        env.arena.tgt_vel_cmd[ridx] = v_dir * new_sp

        all_obs.append(torch.stack(ep_obs, dim=0).cpu())  # [T, N, 78]
        stacked_gt = {k: torch.stack(vlist, dim=0).cpu() for k, vlist in ep_gt.items()}
        del ep_obs, ep_gt
        if use_replay_phit:
            p_hit_rep, valid_h = compute_replay_hit_prob(
                torch.stack(tr_d_muz, dim=0),
                torch.stack(tr_piv, dim=0),
                torch.stack(tr_ev, dim=0),
                torch.stack(tr_ap, dim=0),
                torch.stack(tr_an, dim=0),
                armor_w=env.arena.tgt_armor_w,
                armor_h=env.arena.tgt_armor_h,
                k_drag=env.k_drag,
                fire_delay_s=torch.stack(tr_fd, dim=0),
                dt=env.dt,
                k_samples=k_mc_fire,
                jitter_fire_delay_s=0.004,
                spread_std_rad=math.radians(0.14),
                v_min=env.ballistics.v_min,
                v_max=env.ballistics.v_max,
                muzzle_fwd_m=env.ballistics.muzzle_fwd_m,
                g=env.ballistics.g,
                horizon_steps=min(55, max(10, seq_len // 3)),
            )
            stacked_gt["p_hit_mc"] = p_hit_rep.detach().cpu()
            stacked_gt["fire_mask"] = stacked_gt["fire_mask"] * valid_h.detach().cpu()
        for k, vten in stacked_gt.items():
            all_gt.setdefault(k, []).append(vten)

    dataset = {"obs": torch.cat(all_obs, dim=1)}  # [T, N_total, 78]
    for k, vlist in all_gt.items():
        dataset[k] = torch.cat(vlist, dim=1)
    return dataset


def merge_replay(
    old_ds: dict[str, torch.Tensor] | None,
    new_ds: dict[str, torch.Tensor],
    keep_old_frac: float = 0.30,
) -> dict[str, torch.Tensor]:
    if old_ds is None or keep_old_frac <= 0.0:
        return new_ds
    n_new = new_ds["obs"].shape[1]
    n_old_avail = old_ds["obs"].shape[1]
    n_keep = min(n_old_avail, max(1, int(round(n_new * keep_old_frac / max(1.0 - keep_old_frac, 0.1)))))
    perm = torch.randperm(n_old_avail)[:n_keep]
    merged = {}
    for k in new_ds:
        old_slice = old_ds[k][:, perm]
        if k == "fire_mask":
            # Keep FireProbHead calibrated on the newest round's closed-loop distribution
            old_slice = torch.zeros_like(old_slice)
        merged[k] = torch.cat([old_slice, new_ds[k]], dim=1)
    return merged


def train_epochs(
    policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy,
    dataset: dict[str, torch.Tensor],
    epochs: int,
    batch_seqs: int,
    lr: float,
    weight_decay: float,
    warmup_steps: int,
    chunk_len: int,
    device: torch.device,
    val_frac: float = 0.10,
    use_bf16: bool = False,
    gpu_resident: bool = False,
    precompute_causal: bool = False,
    ema_decay: float = 0.0,
    train_modules: str = "all",
) -> dict[str, float]:
    n_total = dataset["obs"].shape[1]
    T = dataset["obs"].shape[0]
    is_model_a = isinstance(policy, V3NeuralPhysicsPolicy)
    bf16_enabled = bool(use_bf16) and device.type == "cuda" and torch.cuda.is_bf16_supported()

    # Keep only keys needed by the active model type during training epochs
    if is_model_a:
        if getattr(policy, "use_ball_lead_loss", False):
            skip_keys = {"est_target13", "best_idx"}
        else:
            skip_keys = {"est_target13", "dyaw_4", "dpitch_4", "cos_4", "best_idx"}
    else:
        skip_keys = set()
    active_keys = [k for k in dataset.keys() if k not in skip_keys]

    # Optionally precompute zero-parameter causal features once per round on GPU (exact <1e-6 parity!)
    precomp_cpu: dict[str, torch.Tensor] | None = None
    if precompute_causal and is_model_a:
        t_pc = time.time()
        pc_chunks: dict[str, list[torch.Tensor]] = {}
        pc_bs = min(1024, max(batch_seqs, 256))
        with torch.no_grad():
            for s in range(0, n_total, pc_bs):
                obs_c = dataset["obs"][:, s : s + pc_bs].to(device, non_blocking=True)
                pc_c = policy.precompute_causal_features(obs_c)
                for pk, pv in pc_c.items():
                    pc_chunks.setdefault(pk, []).append(pv.cpu())
        precomp_cpu = {pk: torch.cat(plist, dim=1) for pk, plist in pc_chunks.items()}
        del pc_chunks
        print(f"  [Precomp] {n_total} seqs causal features cached in {time.time() - t_pc:.1f}s", flush=True)

    # Decide GPU-resident vs pinned-CPU storage with strict VRAM headroom check
    on_gpu = False
    work_ds: dict[str, torch.Tensor] = {}
    work_pc: dict[str, torch.Tensor] | None = None
    if gpu_resident and device.type == "cuda":
        torch.cuda.empty_cache()
        ds_bytes = sum(dataset[k].numel() * dataset[k].element_size() for k in active_keys)
        if precomp_cpu is not None:
            ds_bytes += sum(v.numel() * v.element_size() for v in precomp_cpu.values())
        free_vram, _total_vram = torch.cuda.mem_get_info(device)
        if ds_bytes < int(0.55 * free_vram):
            work_ds = {k: dataset[k].to(device, non_blocking=True) for k in active_keys}
            if precomp_cpu is not None:
                work_pc = {k: v.to(device, non_blocking=True) for k, v in precomp_cpu.items()}
                precomp_cpu = None
            on_gpu = True
            print(
                f"  [GPU-Resident] Staged {ds_bytes / (1024**3):.2f} GB in VRAM "
                f"(free={free_vram / (1024**3):.1f} GB, bf16={bf16_enabled})",
                flush=True,
            )
        else:
            print(
                f"  [CPU-Stream Fallback] Need {ds_bytes / (1024**3):.2f} GB > 55% of free VRAM "
                f"({free_vram / (1024**3):.1f} GB); streaming with bf16={bf16_enabled}",
                flush=True,
            )
    if not on_gpu:
        work_ds = {k: dataset[k] for k in active_keys}
        work_pc = precomp_cpu

    idx_dev = device if on_gpu else torch.device("cpu")
    perm = torch.randperm(n_total, device=idx_dev)
    n_val = max(1, int(round(n_total * val_frac)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError(f"No trainable parameters for train_modules={train_modules}")
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
    use_ema = float(ema_decay) > 0.0
    ema_params = {k: p.detach().clone() for k, p in policy.named_parameters() if p.requires_grad} if use_ema else None
    ema_step = [0]

    loss_fn = compute_model_a_loss if is_model_a else compute_model_b_loss

    def run_batch(idx: torch.Tensor, is_train: bool) -> dict[str, float]:
        if on_gpu:
            obs_b = work_ds["obs"][:, idx]
            gt_b = {k: v[:, idx] for k, v in work_ds.items() if k != "obs"}
            pc_b = {k: v[:, idx] for k, v in work_pc.items()} if work_pc is not None else None
        else:
            obs_b = work_ds["obs"][:, idx].to(device, non_blocking=True)
            gt_b = {k: v[:, idx].to(device, non_blocking=True) for k, v in work_ds.items() if k != "obs"}
            pc_b = (
                {k: v[:, idx].to(device, non_blocking=True) for k, v in work_pc.items()}
                if work_pc is not None
                else None
            )
        B = obs_b.shape[1]
        h = policy.init_hidden(B, device)

        c_len = T if chunk_len <= 0 else chunk_len
        metrics_acc: dict[str, float] = {}
        n_chunks = 0

        for t0 in range(0, T, c_len):
            t1 = min(T, t0 + c_len)
            sub_obs = obs_b[t0:t1]
            sub_gt = {k: v[t0:t1] for k, v in gt_b.items()}
            sub_pc = {k: v[t0:t1] for k, v in pc_b.items()} if pc_b is not None else None
            valid_m = torch.ones((t1 - t0, B), device=device)
            if t0 < warmup_steps:
                w_end = min(t1 - t0, warmup_steps - t0)
                valid_m[:w_end] = 0.0

            if is_train:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_enabled):
                    out = policy.forward_sequence(sub_obs, h, precomp=sub_pc) if is_model_a else policy.forward_sequence(sub_obs, h)
                loss, m = loss_fn(policy, out, sub_gt, valid_m)
                loss.backward()
                nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                if ema_params is not None:
                    ema_step[0] += 1
                    with torch.no_grad():
                        d_ema = min(float(ema_decay), (1.0 + ema_step[0]) / (10.0 + ema_step[0]))
                        for pk, pv in policy.named_parameters():
                            if pk in ema_params:
                                ema_params[pk].mul_(d_ema).add_(pv.detach(), alpha=1.0 - d_ema)
            else:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_enabled):
                        out = policy.forward_sequence(sub_obs, h, precomp=sub_pc) if is_model_a else policy.forward_sequence(sub_obs, h)
                    _loss, m = loss_fn(policy, out, sub_gt, valid_m)

            h = out["h_out"].detach()
            for mk, mv in m.items():
                metrics_acc[mk] = metrics_acc.get(mk, 0.0) + mv
            n_chunks += 1

        return {k: v / max(n_chunks, 1) for k, v in metrics_acc.items()}

    best_val = float("inf")
    best_sd = None
    last_val_m: dict[str, float] = {}

    for ep in range(1, epochs + 1):
        policy.train()
        tr_perm = tr_idx[torch.randperm(tr_idx.numel(), device=idx_dev)]
        tr_m_list = []
        for s in range(0, tr_perm.numel(), batch_seqs):
            b_idx = tr_perm[s : s + batch_seqs]
            if b_idx.numel() < 2:
                continue
            tr_m_list.append(run_batch(b_idx, is_train=True))
        sched.step()

        policy.eval()
        val_m_list = []
        for s in range(0, val_idx.numel(), batch_seqs):
            val_m_list.append(run_batch(val_idx[s : s + batch_seqs], is_train=False))

        tr_m = {k: float(np.mean([x[k] for x in tr_m_list])) for k in tr_m_list[0]}
        val_m = {k: float(np.mean([x[k] for x in val_m_list])) for k in val_m_list[0]}
        def _val_score(vm: dict[str, float]) -> float:
            if train_modules == "fire_head":
                return vm["fire"]
            if train_modules == "fire_residual":
                return 0.6 * vm["aim"] + 0.8 * vm["fire"]
            return vm["total"]

        if _val_score(val_m) < best_val:
            best_val = _val_score(val_m)
            best_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

        if ema_params is not None:
            saved_live = {}
            with torch.no_grad():
                for pk, pv in policy.named_parameters():
                    if pk in ema_params:
                        saved_live[pk] = pv.data.clone()
                        pv.data.copy_(ema_params[pk])
            ema_val_list = []
            for s in range(0, val_idx.numel(), batch_seqs):
                ema_val_list.append(run_batch(val_idx[s : s + batch_seqs], is_train=False))
            ema_val_m = {k: float(np.mean([x[k] for x in ema_val_list])) for k in ema_val_list[0]}
            if _val_score(ema_val_m) < best_val:
                best_val = _val_score(ema_val_m)
                best_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                val_m = ema_val_m
            with torch.no_grad():
                for pk, pv in policy.named_parameters():
                    if pk in saved_live:
                        pv.data.copy_(saved_live[pk])

        last_val_m = val_m

        if ep == 1 or ep % max(1, epochs // 5) == 0 or ep == epochs:
            extra = (
                f"physYaw={val_m['phys_yaw_rmse_deg']:.2f}deg"
                if "phys_yaw_rmse_deg" in val_m
                else f"selAcc={val_m['sel_acc']*100:.1f}%"
            )
            print(
                f"  Epoch {ep:3d}/{epochs} | tr={tr_m['total']:.3f} val={val_m['total']:.3f} | "
                f"yaw={val_m['final_yaw_rmse_deg']:.2f}deg pitch={val_m['final_pitch_rmse_deg']:.2f}deg | "
                f"{extra} | fireMAE={val_m['fire_prob_mae']:.3f} | lr={sched.get_last_lr()[0]:.1e}",
                flush=True,
            )

    if on_gpu:
        del work_ds, work_pc
        torch.cuda.empty_cache()
    if best_sd is not None:
        policy.load_state_dict(best_sd)
    return last_val_m


@torch.no_grad()
def eval_v3_stage5(
    policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy,
    robot_cfg: dict,
    train_cfg: dict,
    device: torch.device,
    taus: list[float],
    seeds: list[int],
    episodes: int = 1,
    ep_sec: float = 3.0,
    num_envs: int = 16,
    dist_range: tuple[float, float] = (0.5, 5.0),
) -> dict[str, dict[str, float]]:
    """Fast batched GPU Stage5 stratified eval across multiple P(hit) thresholds tau."""
    policy.eval()
    orig_tau = float(policy.fire_tau.item())
    total_envs = 16 * episodes * num_envs
    out = {}

    for tau in taus:
        policy.set_fire_tau(tau)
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
                    "dist_range": (float(dist_range[0]), float(dist_range[1])),
                    "ego_v_max": 2.5,
                    "ego_w_max": 12.0,
                    "tgt_v_max": 3.0,
                    "tgt_w_max": 12.0,
                    "dr_scale": 1.0,
                    "dist_far_frac": 0.0,
                }

            env.curriculum.sample_reset_params = batched_params
            obs, _ = env.reset_all()
            h = policy.init_hidden(total_envs, device)
            for _t in range(steps_n):
                act, _est, h = policy.actor_step(obs, h)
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
        out[f"tau_{tau:.2f}"] = {k: float(np.mean([s[k] for s in seed_stats])) for k in seed_stats[0]}

    policy.set_fire_tau(orig_tau)
    return out


def export_v3_onnx(
    policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy,
    onnx_path: str | Path,
) -> float:
    """Export single-step V3 ONNX model and verify exact recurrent parity against PyTorch."""
    import onnx
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    orig_dev = next(policy.parameters()).device
    policy_cpu = policy.to("cpu").eval()
    wrapper = ONNXDeployV3Actor(policy_cpu).eval()

    dummy_obs = torch.randn(1, policy_cpu.obs_dim, dtype=torch.float32)
    dummy_obs[:, 60:63] = torch.tensor([[0.0, 0.0, -1.0]])
    dummy_h = torch.zeros(1, 1, policy_cpu.flat_hidden, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_h),
        str(onnx_path),
        input_names=["obs", "h_in"],
        output_names=["action_mean", "est_pred", "h_out"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    h_pt = torch.zeros(1, 1, policy_cpu.flat_hidden, dtype=torch.float32)
    h_ort = np.zeros((1, 1, policy_cpu.flat_hidden), dtype=np.float32)
    max_diff = 0.0
    for step_i in range(10):
        obs_t = torch.randn(1, policy_cpu.obs_dim, dtype=torch.float32) * 0.2
        # Realistic rotating plate1 + is_new_frame so vis_diff, omega_vis & gyro rotation branches are exercised
        obs_t[0, 8:11] = torch.tensor([0.45 + 0.01 * step_i, 0.02 * step_i, 0.0], dtype=torch.float32)
        ang_n = 0.12 * step_i
        n1 = torch.tensor([-math.cos(ang_n), -math.sin(ang_n), 0.0], dtype=torch.float32)
        obs_t[0, 11:14] = n1 / torch.linalg.norm(n1)
        obs_t[0, 17] = 1.0
        # Realistic adjacent Plate 2 on alternating steps so V3.6 dual_geom branch is exercised
        if step_i % 2 == 0:
            n2 = torch.tensor([math.sin(ang_n), -math.cos(ang_n), 0.0], dtype=torch.float32)
            obs_t[0, 26:29] = obs_t[0, 8:11] + torch.tensor([0.025, -0.030, -0.005], dtype=torch.float32)
            obs_t[0, 29:32] = n2 / torch.linalg.norm(n2)
            obs_t[0, 35] = 1.0
        if step_i % 3 == 0:
            n3 = torch.tensor([math.cos(ang_n), math.sin(ang_n), 0.0], dtype=torch.float32)
            obs_t[0, 44:47] = obs_t[0, 8:11] + torch.tensor([0.040, 0.010, 0.0], dtype=torch.float32)
            obs_t[0, 47:50] = n3 / torch.linalg.norm(n3)
            obs_t[0, 53] = 1.0
        obs_t[0, 54] = 1.0 if (step_i % 2 == 0) else 0.0
        obs_t[0, 55] = (2.0 / 20.0) if (step_i % 2 == 0) else (3.0 / 20.0)
        # Keep g_body unit length with valid elev in [-10, +45] deg
        elev = float(np.random.uniform(-0.15, 0.6))
        roll = float(np.random.uniform(-0.08, 0.08))
        obs_t[0, 60] = -math.sin(elev)
        obs_t[0, 61] = -math.cos(elev) * math.sin(roll)
        obs_t[0, 62] = -math.cos(elev) * math.cos(roll)
        obs_t[0, 63:66] = torch.tensor([0.05, -0.08, 0.85], dtype=torch.float32)  # fast yaw slew (~4.25 rad/s)
        # Realistic specific-force IMU accel so V3.5/V4.0 a_imu_L branch is exercised
        obs_t[0, 66:69] = (-obs_t[0, 60:63] * 9.81 + torch.tensor([0.8, -0.5, 0.0])) * 0.1
        with torch.no_grad():
            a_pt, e_pt, h_pt = wrapper(obs_t, h_pt)
        a_ort, e_ort, h_ort = sess.run(None, {"obs": obs_t.numpy(), "h_in": h_ort})
        max_diff = max(
            max_diff,
            float(np.max(np.abs(a_pt.numpy() - a_ort))),
            float(np.max(np.abs(e_pt.numpy() - e_ort))),
            float(np.max(np.abs(h_pt.numpy() - h_ort))),
        )

    policy.to(orig_dev)
    return max_diff


def save_v3_checkpoint(
    policy: V3NeuralPhysicsPolicy | V3PureNeural4PlatePolicy,
    ckpt_path: str | Path,
    meta: dict,
) -> None:
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": policy.model_type,
        "obs_dim": policy.obs_dim,
        "gru_hidden": policy.gru_hidden,
        "num_layers": policy.num_layers,
        "act_scale_yaw": policy.act_scale_yaw,
        "act_scale_pitch": policy.act_scale_pitch,
        "fire_tau": float(policy.fire_tau.item()),
        "use_level_geo": policy.use_level_geo,
    }
    if isinstance(policy, V3NeuralPhysicsPolicy):
        cfg.update(
            {
                "res_max_yaw_rad": policy.res_max_yaw_rad,
                "res_max_pitch_rad": policy.res_max_pitch_rad,
                "use_third_order_spin": policy.use_third_order_spin,
                "beta_lookahead": policy.beta_lookahead,
                "dt_slew": policy.dt_slew,
                "fire_tau_d0": float(policy.fire_tau_d0.item()),
                "fire_tau_slope": float(policy.fire_tau_slope.item()),
                "fire_tau_min": float(policy.fire_tau_min.item()),
                "fire_tau_spin_boost": float(policy.fire_tau_spin_boost.item()),
                "use_vis_diff": policy.use_vis_diff,
                "use_omega_vis": policy.use_omega_vis,
                "use_plate_hyst": policy.use_plate_hyst,
                "use_imu_accel_L": policy.use_imu_accel_L,
                "use_front_gate": policy.use_front_gate,
                "use_kin_prior": policy.use_kin_prior,
                "use_uncertainty": policy.use_uncertainty,
                "use_dual_geom": policy.use_dual_geom,
                "use_geom_anchor": policy.use_geom_anchor,
                "dt_acc_max": policy.dt_acc_max,
                "use_exp_align": policy.use_exp_align,
                "use_m4_omega": policy.use_m4_omega,
                "use_singer_acc": policy.use_singer_acc,
                "tau_singer": policy.tau_singer,
                "use_quotient_loss": policy.use_quotient_loss,
                "use_kalman_prior": policy.use_kalman_prior,
                "use_ball_lead_loss": policy.use_ball_lead_loss,
                "use_fire_v41": policy.use_fire_v41,
                "head_dropout": policy.head_dropout,
                "dt_aim_ff": policy.dt_aim_ff,
                "dt_aim_ff_yaw": getattr(policy, "dt_aim_ff_yaw", policy.dt_aim_ff),
                "dt_aim_ff_pitch": getattr(policy, "dt_aim_ff_pitch", policy.dt_aim_ff),
                "slow_w_max": getattr(policy, "slow_w_max", _BALLISTICS_CFG.slow_w_max),
                "hyst_gain": getattr(policy, "hyst_gain", _BALLISTICS_CFG.hyst_gain),
                "v_bullet_nom": getattr(policy, "v_bullet_nom", _BALLISTICS_CFG.v_bullet_nom),
                "pitch_min_rad": getattr(policy, "pitch_min_rad", _BALLISTICS_CFG.pitch_min_rad),
                "pitch_max_rad": getattr(policy, "pitch_max_rad", _BALLISTICS_CFG.pitch_max_rad),
                "center_lock_lo_rads": getattr(policy, "center_lock_lo_rads", 0.0),
                "center_lock_hi_rads": getattr(policy, "center_lock_hi_rads", 0.0),
                "center_lock_v_deadband_ms": getattr(policy, "center_lock_v_deadband_ms", 0.0),
                "center_lock_no_acc": getattr(policy, "center_lock_no_acc", False),
                "leaving_angle_deg": getattr(policy, "leaving_angle_deg", 0.0),
                "use_kf_jump_unlock": getattr(policy, "use_kf_jump_unlock", False),
                "use_fire_delay_track": getattr(policy, "use_fire_delay_track", False),
                "dt_fire_warm_s": getattr(policy, "dt_fire_warm_s", 0.032),
                "dt_fire_cold_s": getattr(policy, "dt_fire_cold_s", 0.070),
                "fire_warm_window_s": getattr(policy, "fire_warm_window_s", 0.120),
            }
        )
    torch.save({"v3_cfg": cfg, "state_dict": policy.state_dict(), "meta": meta}, str(ckpt_path))


def load_v3_checkpoint(ckpt_path: str | Path, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = dict(ckpt["v3_cfg"])
    mtype = cfg.pop("model_type")
    if mtype == "model_a_neural_physics":
        policy = V3NeuralPhysicsPolicy(**cfg).to(device)
    elif mtype == "model_b_pure_neural_4plate":
        policy = V3PureNeural4PlatePolicy(**cfg).to(device)
    else:
        raise ValueError(f"Unknown v3 model_type: {mtype}")
    incompatible = policy.load_state_dict(ckpt["state_dict"], strict=False)
    allowed_missing = {"fire_tau_d0", "fire_tau_slope", "fire_tau_min", "fire_tau_spin_boost", "r_imu"}
    bad_missing = set(incompatible.missing_keys) - allowed_missing
    if bad_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint state_dict mismatch: missing={sorted(bad_missing)}, unexpected={incompatible.unexpected_keys}"
        )
    policy.eval()
    return policy, ckpt


def main() -> None:
    p = argparse.ArgumentParser(description="Train V3 Model A (Neural-Physics) or Model B (Pure-Neural 4-Plate)")
    p.add_argument("--model_type", choices=["model_a", "model_b"], default="model_a")
    p.add_argument("--robot_cfg", default="configs/robot_config.yaml")
    p.add_argument("--train_cfg", default="configs/train_config.yaml")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--gru_hidden", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--third_order_spin", type=int, default=1, help="1=3rd order (w,w',w''), 0=2nd order (w,w')")
    p.add_argument("--beta_lookahead", type=float, default=0.0)
    p.add_argument("--dt_slew", type=float, default=0.03)
    p.add_argument("--fire_tau", type=float, default=0.50)
    p.add_argument("--fire_tau_d0", type=float, default=3.5)
    p.add_argument("--fire_tau_slope", type=float, default=0.0, help="V3.3 distance-adaptive tau slope (0.065)")
    p.add_argument("--fire_tau_min", type=float, default=0.20)
    p.add_argument("--fire_tau_spin_boost", type=float, default=0.0, help="V3.6 G3 spin-adaptive threshold boost (+0.07)")
    p.add_argument("--use_vis_diff", type=int, default=0, help="1=enable V3.3 gyro-compensated vis_diff cache")
    p.add_argument("--use_omega_vis", type=int, default=0, help="1=enable V3.4 M2 gyro-compensated omega_vis")
    p.add_argument("--use_plate_hyst", type=int, default=0, help="1=enable V3.4 M1 low-speed 45-deg plate hysteresis")
    p.add_argument("--use_imu_accel_L", type=int, default=0, help="1=enable V3.5 M1 gravity-subtracted level-frame IMU accel")
    p.add_argument("--use_front_gate", type=int, default=0, help="1=enable V3.5 M3 frontality-gated plate hysteresis")
    p.add_argument("--use_kin_prior", type=int, default=0, help="1=enable V3.5 M5 zero-param physical predict-innovation pre-filter")
    p.add_argument("--use_uncertainty", type=int, default=0, help="1=enable V3.5 M5 detached-mean heteroscedastic uncertainty head")
    p.add_argument("--use_dual_geom", type=int, default=0, help="1=enable V3.6 G1 exact dual-plate rectangular geometry observer")
    p.add_argument("--use_geom_anchor", type=int, default=0, help="1=enable V3.6 G2 self-consistent C2 center anchor")
    p.add_argument("--use_exp_align", type=int, default=0, help="1=enable V4.0 P1a 5-slot exposure pose/yaw alignment + IMU lever-arm")
    p.add_argument("--use_m4_omega", type=int, default=0, help="1=enable V4.0 P1b multi-plate 4th-moment angular velocity m4")
    p.add_argument("--use_singer_acc", type=int, default=0, help="1=enable V4.0 P1c smooth Singer translational extrapolation B_tau(T)")
    p.add_argument("--tau_singer", type=float, default=0.18, help="V4.0 P1c Singer decorrelation time constant (s)")
    p.add_argument("--use_quotient_loss", type=int, default=0, help="1=enable V4.0 P1d joint-horizon C2 quotient-space loss")
    p.add_argument("--use_kalman_prior", type=int, default=0, help="1=enable V4.1 2nd-order distance-adaptive Kalman pre-filter")
    p.add_argument("--use_ball_lead_loss", type=int, default=0, help="1=enable V4.1 end-to-end 4-plate ballistic lead & cos loss")
    p.add_argument("--use_fire_v41", type=int, default=0, help="1=enable V4.1 enriched fire_head (all4 + margins + LOS rate + Brier)")
    p.add_argument("--head_dropout", type=float, default=0.0, help="V4.1 MLP head dropout (0.05; 0=disabled)")
    p.add_argument("--dt_aim_ff", type=float, default=0.0, help="V4.1 analytical servo-lag + fire-delay aim feedforward (0.025s)")
    p.add_argument("--lr_round_decay", type=float, default=0.0, help="V4.1 smooth per-round LR decay (0.80; 0=legacy 0.5**min(r,2))")
    p.add_argument("--ema_decay", type=float, default=0.0, help="V4.1 parameter EMA decay (0.995; 0=disabled)")
    p.add_argument("--use_bf16", type=int, default=0, help="1=enable V4 GPU BF16 neural backbone + FP32 physics/losses")
    p.add_argument("--gpu_resident", type=int, default=0, help="1=stage round dataset in GPU VRAM when free VRAM permits")
    p.add_argument("--precompute_causal", type=int, default=0, help="1=precompute zero-param causal features once per round")
    p.add_argument("--use_tgt_acc_only", type=int, default=0, help="1=enable V3.5 M1 pure target-only ballistic acceleration GT")
    p.add_argument("--dt_acc_max", type=float, default=0.25, help="Max horizon for quadratic target accel extrapolation (0.16 in V3.5)")
    p.add_argument("--use_replay_phit", type=int, default=0, help="1=enable V3.5 M2 closed-loop trajectory-replay Monte Carlo P(hit)")
    p.add_argument("--ego_move_frac", type=float, default=0.50, help="V3.5 M4 fraction of envs in E:Move + E:Spin+Move (0.60)")
    p.add_argument("--spin_move_tgt_frac", type=float, default=0.25, help="V3.6 fraction of envs with tgt_mode==Spin+Move (0.30)")
    p.add_argument("--sharp_turn_frac", type=float, default=0.0, help="Fraction of envs with dense sharp turns")
    p.add_argument("--mode_switch_frac", type=float, default=0.0, help="V3.4 M3 fraction of envs with mid-episode mode switch")
    p.add_argument("--seq_len", type=int, default=400, help="Trajectory length in steps (400 = 4.0s)")
    p.add_argument("--num_envs", type=int, default=512, help="Parallel collection envs")
    p.add_argument("--collect_batches", type=int, default=4, help="Batches per round -> num_envs * batches trajectories")
    p.add_argument("--k_mc_fire", type=int, default=8, help="Monte Carlo samples for P(hit) label")
    p.add_argument("--dagger_rounds", type=int, default=3, help="Number of DAgger rounds after Round 0")
    p.add_argument("--epochs_r0", type=int, default=35)
    p.add_argument("--epochs_dagger", type=int, default=20)
    p.add_argument("--batch_seqs", type=int, default=64)
    p.add_argument("--chunk_len", type=int, default=0, help="0=full sequence BPTT, >0=TBPTT chunk length")
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--weight_decay", type=float, default=1.0e-4)
    p.add_argument("--aim_noise", type=float, default=0.04)
    p.add_argument("--aim_noise_final", type=float, default=-1.0, help="Optional final aim_noise for linear annealing (<0 disables)")
    p.add_argument("--oracle_mix", type=float, default=0.20)
    p.add_argument("--oracle_mix_final", type=float, default=-1.0, help="Optional final oracle_mix for linear annealing (<0 disables)")
    p.add_argument("--keep_old_frac", type=float, default=0.30, help="Replay buffer fraction kept from previous rounds (0.0 for pure on-policy)")
    p.add_argument("--far_guard_frac", type=float, default=0.0, help="Optional approved 5.0-far_guard_hi fraction")
    p.add_argument("--far_guard_hi", type=float, default=7.5, help="Upper distance bound for far-guard sampling")
    p.add_argument("--resume", default="", help="Optional V3 .pt checkpoint to resume closed-loop DAgger fine-tuning")
    p.add_argument("--train_modules", choices=["all", "fire_head", "fire_residual"], default="all", help="Staged fine-tuning scope (freeze backbone when != all)")
    p.add_argument("--dt_aim_ff_yaw", type=float, default=-1.0, help="Optional override for dt_aim_ff_yaw (s) on resume")
    p.add_argument("--dt_aim_ff_pitch", type=float, default=-1.0, help="Optional override for dt_aim_ff_pitch (s) on resume")
    p.add_argument("--v_bullet_nom", type=float, default=-1.0, help="Optional override for v_bullet_nom (m/s)")
    p.add_argument("--slow_w_max", type=float, default=-1.0, help="Optional override for plate-selection slow_w_max (rad/s)")
    p.add_argument("--hyst_gain", type=float, default=-1.0, help="Optional override for plate-selection hyst_gain")
    p.add_argument("--center_lock_lo", type=float, default=0.0, help="High-spin center-lock ramp start |omega| (rad/s)")
    p.add_argument("--center_lock_hi", type=float, default=0.0, help="High-spin center-lock ramp end |omega| (rad/s)")
    p.add_argument("--center_lock_v_deadband", type=float, default=-1.0, help="High-spin center-lock translational velocity deadband (m/s; <0 keeps ckpt/0.0)")
    p.add_argument("--center_lock_no_acc", type=int, default=-1, help="1=disable spurious acc/spin-acc in high-spin center-lock (-1 keeps ckpt/False)")
    p.add_argument("--leaving_angle_deg", type=float, default=-1.0, help="Asymmetric leaving-plate cutoff angle (deg; <0 keeps ckpt/0.0)")
    p.add_argument("--use_kf_jump_unlock", type=int, default=-1, help="1=enable Real2Sim v2.4 multi-frame KF sudden-jump fast unlock (-1 keeps ckpt/False)")
    p.add_argument("--use_fire_delay_track", type=int, default=0, help="1=enable Real2Sim v2.2 in-graph cold/warm fire-delay tracker + decoupled fire timing")
    p.add_argument("--dt_fire_warm_s", type=float, default=0.032, help="Warm burst fire delay (s) for decoupled fire timing")
    p.add_argument("--dt_fire_cold_s", type=float, default=0.070, help="Cold first-shot fire delay (s) for decoupled fire timing")
    p.add_argument("--fire_warm_window_s", type=float, default=0.120, help="Warm-to-cold fire window (s)")
    p.add_argument("--res_max_yaw_rad", type=float, default=-1.0, help="Optional override for ResidualHead yaw bound (rad; <0 keeps default 0.05/ckpt)")
    p.add_argument("--tau_target_nonspin_hps", type=float, default=15.0, help="Per-round best_tau selector NonSpHPS target (12.5 for Real2Sim v2)")
    p.add_argument("--tau_target_min_spin_hps", type=float, default=5.0, help="Per-round best_tau selector MinSpHPS target")
    p.add_argument("--pitch_min_deg", type=float, default=None, help="Optional override for pitch_min_rad on resume")
    p.add_argument("--pitch_max_deg", type=float, default=None, help="Optional override for pitch_max_rad on resume")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    with open(args.robot_cfg, encoding="utf-8") as f:
        robot_cfg = yaml.safe_load(f)
    with open(args.train_cfg, encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = train_cfg["env"]
    act_sy = float(env_cfg["action_scale_yaw_rad"])
    act_sp = float(env_cfg["action_scale_pitch_rad"])

    if args.resume:
        policy, _ckpt = load_v3_checkpoint(args.resume, device)
        if isinstance(policy, V3NeuralPhysicsPolicy):
            if args.fire_tau_slope > 0.0 or args.fire_tau_spin_boost != 0.0:
                policy.set_adaptive_fire_tau(
                    args.fire_tau, args.fire_tau_d0, args.fire_tau_slope, args.fire_tau_min, args.fire_tau_spin_boost
                )
            if args.dt_aim_ff_yaw >= 0.0:
                policy.dt_aim_ff_yaw = float(args.dt_aim_ff_yaw)
            if args.dt_aim_ff_pitch >= 0.0:
                policy.dt_aim_ff_pitch = float(args.dt_aim_ff_pitch)
            if args.v_bullet_nom > 0.0:
                policy.v_bullet_nom = float(args.v_bullet_nom)
            if args.slow_w_max > 0.0:
                policy.slow_w_max = float(args.slow_w_max)
            if args.hyst_gain >= 0.0:
                policy.hyst_gain = float(args.hyst_gain)
            if args.beta_lookahead > 0.0:
                policy.beta_lookahead = float(args.beta_lookahead)
            if args.dt_slew > 0.0:
                policy.dt_slew = float(args.dt_slew)
            if args.center_lock_hi > args.center_lock_lo and args.center_lock_hi > 0.0:
                policy.center_lock_lo_rads = float(args.center_lock_lo)
                policy.center_lock_hi_rads = float(args.center_lock_hi)
            if args.center_lock_v_deadband >= 0.0:
                policy.center_lock_v_deadband_ms = float(args.center_lock_v_deadband)
            if args.center_lock_no_acc >= 0:
                policy.center_lock_no_acc = bool(args.center_lock_no_acc)
            if args.leaving_angle_deg >= 0.0:
                policy.leaving_angle_deg = float(args.leaving_angle_deg)
            if args.use_kf_jump_unlock >= 0:
                policy.use_kf_jump_unlock = bool(args.use_kf_jump_unlock)
            if args.use_fire_delay_track:
                policy.use_fire_delay_track = True
                policy.dt_fire_warm_s = float(args.dt_fire_warm_s)
                policy.dt_fire_cold_s = float(args.dt_fire_cold_s)
                policy.fire_warm_window_s = float(args.fire_warm_window_s)
                policy.fire_cache_dim = 1
                policy.flat_hidden = policy.gru_flat_hidden + policy.vis_cache_dim + policy.fire_cache_dim
            if args.res_max_yaw_rad > 0.0:
                policy.res_max_yaw_rad = float(args.res_max_yaw_rad)
            if args.use_ball_lead_loss:
                policy.use_ball_lead_loss = True
            if args.use_fire_v41:
                policy.use_fire_v41 = True
            if args.pitch_min_deg is not None:
                policy.pitch_min_rad = math.radians(float(args.pitch_min_deg))
            if args.pitch_max_deg is not None:
                policy.pitch_max_rad = math.radians(float(args.pitch_max_deg))
        print(
            f"[V3 Resume] Loaded {args.resume} | fire_tau={float(policy.fire_tau.item()):.2f} | "
            f"ff_yaw={getattr(policy, 'dt_aim_ff_yaw', 0.0)*1000:.1f}ms ff_pitch={getattr(policy, 'dt_aim_ff_pitch', 0.0)*1000:.1f}ms | "
            f"v_nom={getattr(policy, 'v_bullet_nom', 24.5):.2f}m/s cl=[{getattr(policy, 'center_lock_lo_rads', 0.0):.1f},{getattr(policy, 'center_lock_hi_rads', 0.0):.1f}] "
            f"cl_db={getattr(policy, 'center_lock_v_deadband_ms', 0.0):.2f} cl_noacc={int(getattr(policy, 'center_lock_no_acc', False))} "
            f"fire_trk={int(getattr(policy, 'use_fire_delay_track', False))}({getattr(policy, 'dt_fire_warm_s', 0.032)*1000:.0f}/{getattr(policy, 'dt_fire_cold_s', 0.070)*1000:.0f}ms) "
            f"res_y={math.degrees(getattr(policy, 'res_max_yaw_rad', 0.05)):.2f}deg | "
            f"ball_e2e={int(getattr(policy, 'use_ball_lead_loss', False))} fire41={int(getattr(policy, 'use_fire_v41', False))} | "
            f"pitch=[{math.degrees(getattr(policy, 'pitch_min_rad', -0.1745)):.1f}, {math.degrees(getattr(policy, 'pitch_max_rad', 0.7854)):.1f}]deg",
            flush=True,
        )
    elif args.model_type == "model_a":
        policy = V3NeuralPhysicsPolicy(
            obs_dim=78,
            gru_hidden=args.gru_hidden,
            num_layers=args.num_layers,
            act_scale_yaw=act_sy,
            act_scale_pitch=act_sp,
            res_max_yaw_rad=float(args.res_max_yaw_rad) if args.res_max_yaw_rad > 0.0 else 0.05,
            use_third_order_spin=bool(args.third_order_spin),
            beta_lookahead=args.beta_lookahead,
            dt_slew=args.dt_slew,
            fire_tau=args.fire_tau,
            fire_tau_d0=args.fire_tau_d0,
            fire_tau_slope=args.fire_tau_slope,
            fire_tau_min=args.fire_tau_min,
            fire_tau_spin_boost=args.fire_tau_spin_boost,
            use_vis_diff=bool(args.use_vis_diff),
            use_omega_vis=bool(args.use_omega_vis),
            use_plate_hyst=bool(args.use_plate_hyst),
            use_imu_accel_L=bool(args.use_imu_accel_L),
            use_front_gate=bool(args.use_front_gate),
            use_kin_prior=bool(args.use_kin_prior),
            use_uncertainty=bool(args.use_uncertainty),
            use_dual_geom=bool(args.use_dual_geom),
            use_geom_anchor=bool(args.use_geom_anchor),
            dt_acc_max=float(args.dt_acc_max),
            use_exp_align=bool(args.use_exp_align),
            use_m4_omega=bool(args.use_m4_omega),
            use_singer_acc=bool(args.use_singer_acc),
            tau_singer=float(args.tau_singer),
            use_quotient_loss=bool(args.use_quotient_loss),
            use_kalman_prior=bool(args.use_kalman_prior),
            use_ball_lead_loss=bool(args.use_ball_lead_loss),
            use_fire_v41=bool(args.use_fire_v41),
            head_dropout=float(args.head_dropout),
            dt_aim_ff=float(args.dt_aim_ff),
            center_lock_lo_rads=float(args.center_lock_lo),
            center_lock_hi_rads=float(args.center_lock_hi),
            center_lock_v_deadband_ms=max(0.0, float(args.center_lock_v_deadband)),
            center_lock_no_acc=bool(args.center_lock_no_acc == 1),
            leaving_angle_deg=max(0.0, float(args.leaving_angle_deg)),
            use_kf_jump_unlock=bool(args.use_kf_jump_unlock == 1),
            use_fire_delay_track=bool(args.use_fire_delay_track),
            dt_fire_warm_s=float(args.dt_fire_warm_s),
            dt_fire_cold_s=float(args.dt_fire_cold_s),
            fire_warm_window_s=float(args.fire_warm_window_s),
        ).to(device)
    else:
        policy = V3PureNeural4PlatePolicy(
            obs_dim=78,
            gru_hidden=args.gru_hidden,
            num_layers=args.num_layers,
            act_scale_yaw=act_sy,
            act_scale_pitch=act_sp,
            fire_tau=args.fire_tau,
        ).to(device)

    n_params = sum(param.numel() for param in policy.parameters())
    print(
        f"[V3/V4 Train] type={policy.model_type} | layers={policy.num_layers} H={policy.gru_hidden} flat_h={policy.flat_hidden} | "
        f"vis_diff={getattr(policy, 'use_vis_diff', False)} omega_vis={getattr(policy, 'use_omega_vis', False)} "
        f"plate_hyst={getattr(policy, 'use_plate_hyst', False)} front_gate={getattr(policy, 'use_front_gate', False)} | "
        f"imu_acc={getattr(policy, 'use_imu_accel_L', False)} kin_prior={getattr(policy, 'use_kin_prior', False)} "
        f"unc={getattr(policy, 'use_uncertainty', False)} dual_geom={getattr(policy, 'use_dual_geom', False)} "
        f"geom_anc={getattr(policy, 'use_geom_anchor', False)} | "
        f"V4[exp_align={getattr(policy, 'use_exp_align', False)} m4_w={getattr(policy, 'use_m4_omega', False)} "
        f"singer={getattr(policy, 'use_singer_acc', False)}({getattr(policy, 'tau_singer', 0.18):.2f}) "
        f"quot={getattr(policy, 'use_quotient_loss', False)} kf={getattr(policy, 'use_kalman_prior', False)} "
        f"ball_e2e={getattr(policy, 'use_ball_lead_loss', False)} fire41={getattr(policy, 'use_fire_v41', False)} "
        f"dp={getattr(policy, 'head_dropout', 0.0):.2f} ff={getattr(policy, 'dt_aim_ff', 0.0)*1000:.0f}ms] | "
        f"eng[bf16={bool(args.use_bf16)} gpu_res={bool(args.gpu_resident)} precomp={bool(args.precompute_causal)} "
        f"bs={args.batch_seqs} ema={args.ema_decay:.3f} lrd={args.lr_round_decay:.2f}] | "
        f"tgt_acc_only={bool(args.use_tgt_acc_only)} replay_phit={bool(args.use_replay_phit)} "
        f"ego_mv={args.ego_move_frac:.2f} sm_tgt={args.spin_move_tgt_frac:.2f} | "
        f"tau(d0={args.fire_tau_d0:.1f},sl={args.fire_tau_slope:.3f},min={args.fire_tau_min:.2f},sb={args.fire_tau_spin_boost:.3f}) | "
        f"sharp_turn={args.sharp_turn_frac:.2f} mode_sw={args.mode_switch_frac:.2f} | "
        f"far_guard={args.far_guard_frac:.2f} (5.0-{args.far_guard_hi:.1f}m) | "
        f"params={n_params:,} | dev={device}",
        flush=True,
    )

    if args.train_modules != "all":
        allow_prefixes = ("fire_head.",) if args.train_modules == "fire_head" else ("fire_head.", "residual_head.")
        n_train = 0
        for pk, pv in policy.named_parameters():
            req = pk.startswith(allow_prefixes)
            pv.requires_grad_(req)
            if req:
                n_train += pv.numel()
        print(f"[Staged FT] train_modules={args.train_modules} | trainable_params={n_train:,}/{n_params:,}", flush=True)

    env = build_uniform_stage5_env(
        robot_cfg,
        train_cfg,
        num_envs=args.num_envs,
        seq_len=args.seq_len,
        device=device,
        dist_range=(0.5, 5.0),
        far_guard_frac=args.far_guard_frac,
        far_guard_range=(5.0, args.far_guard_hi),
        ego_move_frac=args.ego_move_frac,
        spin_move_tgt_frac=args.spin_move_tgt_frac,
    )

    replay_ds = None
    history = []

    start_round = 1 if args.resume else 0
    total_span = max(args.dagger_rounds - start_round, 1)
    for r in range(start_round, args.dagger_rounds + 1):
        t0 = time.time()
        frac_r = float(r - start_round) / float(total_span)
        aim_noise_r = (
            args.aim_noise + frac_r * (args.aim_noise_final - args.aim_noise)
            if args.aim_noise_final >= 0.0
            else args.aim_noise
        )
        oracle_mix_r = (
            args.oracle_mix + frac_r * (args.oracle_mix_final - args.oracle_mix)
            if args.oracle_mix_final >= 0.0
            else args.oracle_mix
        )
        print(
            f"\n=== Round {r}/{args.dagger_rounds} ({'Oracle Cold-Start' if r == 0 else 'Closed-Loop DAgger'}) "
            f"| noise={aim_noise_r:.4f} oracle={oracle_mix_r:.3f} ===",
            flush=True,
        )
        new_ds = collect_trajectories(
            env,
            seq_len=args.seq_len,
            num_batches=args.collect_batches,
            policy=None if r == 0 else policy,
            beta_lookahead=args.beta_lookahead,
            dt_slew=args.dt_slew,
            k_mc_fire=args.k_mc_fire,
            oracle_mix=1.0 if r == 0 else oracle_mix_r,
            aim_noise_std=aim_noise_r,
            sharp_turn_frac=args.sharp_turn_frac,
            mode_switch_frac=args.mode_switch_frac,
            use_plate_hyst=bool(args.use_plate_hyst),
            use_front_gate=bool(args.use_front_gate),
            use_tgt_acc_only=bool(args.use_tgt_acc_only),
            dt_acc_max=float(args.dt_acc_max),
            use_replay_phit=bool(args.use_replay_phit),
            use_singer_acc=bool(args.use_singer_acc),
            tau_singer=float(args.tau_singer),
            dt_aim_ff=float(getattr(policy, "dt_aim_ff", args.dt_aim_ff)),
            dt_aim_ff_yaw=float(getattr(policy, "dt_aim_ff_yaw", getattr(policy, "dt_aim_ff", args.dt_aim_ff))),
            dt_aim_ff_pitch=float(getattr(policy, "dt_aim_ff_pitch", getattr(policy, "dt_aim_ff", args.dt_aim_ff))),
            slow_w_max=float(getattr(policy, "slow_w_max", _BALLISTICS_CFG.slow_w_max)),
            hyst_gain=float(getattr(policy, "hyst_gain", _BALLISTICS_CFG.hyst_gain)),
            v_bullet_nom=float(getattr(policy, "v_bullet_nom", _BALLISTICS_CFG.v_bullet_nom)),
            center_lock_lo_rads=float(getattr(policy, "center_lock_lo_rads", 0.0)),
            center_lock_hi_rads=float(getattr(policy, "center_lock_hi_rads", 0.0)),
            leaving_angle_deg=float(getattr(policy, "leaving_angle_deg", 0.0)),
        )
        n_traj = new_ds["obs"].shape[1]
        print(f"[Collect R{r}] {n_traj} trajs x {args.seq_len} steps ({n_traj*args.seq_len:,} frames) in {time.time()-t0:.1f}s", flush=True)

        if r == 0:
            # Fit obs normalizer once on Round 0 and keep fixed across all DAgger rounds
            policy.obs_norm.update(new_ds["obs"].reshape(-1, 78).to(device))
            replay_ds = new_ds
        elif replay_ds is None:
            replay_ds = new_ds
        else:
            replay_ds = merge_replay(replay_ds, new_ds, keep_old_frac=float(args.keep_old_frac))

        ep_n = args.epochs_r0 if r == 0 else args.epochs_dagger
        if args.lr_round_decay > 0.0:
            r_eff = (r - start_round) if args.resume else r
            lr_r = max(args.lr * (args.lr_round_decay ** r_eff), args.lr * 0.08)
        else:
            lr_r = args.lr if (r == 0 or args.resume) else args.lr * (0.5 ** min(r, 2))
            if args.resume and r > start_round:
                lr_r = args.lr * (0.5 ** (r - start_round))
        val_m = train_epochs(
            policy,
            replay_ds,
            epochs=ep_n,
            batch_seqs=args.batch_seqs,
            lr=lr_r,
            weight_decay=args.weight_decay,
            warmup_steps=15,
            chunk_len=args.chunk_len,
            device=device,
            use_bf16=bool(args.use_bf16),
            gpu_resident=bool(args.gpu_resident),
            precompute_causal=bool(args.precompute_causal),
            ema_decay=float(args.ema_decay),
            train_modules=args.train_modules,
        )

        # Quick Stage5 0.5-5.0m stratified eval across Pareto fire thresholds
        eval_res = eval_v3_stage5(
            policy,
            robot_cfg,
            train_cfg,
            device=device,
            taus=[0.50, 0.60, 0.65, 0.68, 0.70, 0.72, 0.75],
            seeds=[1234],
            episodes=2,
        )
        print(f"[Eval R{r} Stage5 0.5-5m seed1234x2]", flush=True)
        for tk, m in eval_res.items():
            print(
                f"  {tk} | AllHit={m['all_hit']*100:5.2f}% AllHPS={m['all_hps']:5.2f} "
                f"NonSpHPS={m['nonspin_hps']:5.2f} SpOnly={m['spinonly_hit']*100:5.2f}% "
                f"SpMove={m['spinmove_hit']*100:5.2f}% MinSpHPS={m['min_spin_cell_hps']:4.2f} Err={m['all_err']:4.2f}deg",
                flush=True,
            )

        # Select best working point satisfying stratified HPS rule:
        # NonSpHPS >= tau_target_nonspin_hps and MinSpHPS >= tau_target_min_spin_hps -> maximize AllHit
        best_tau = args.fire_tau
        best_hit = -1.0
        t_nonsp = float(args.tau_target_nonspin_hps)
        t_minsp = float(args.tau_target_min_spin_hps)
        for tk, m in eval_res.items():
            t_val = float(tk.split("_")[1])
            if m["min_spin_cell_hps"] >= t_minsp and m["nonspin_hps"] >= t_nonsp and m["all_hit"] > best_hit:
                best_hit = m["all_hit"]
                best_tau = t_val
        if best_hit < 0.0:
            for tk, m in eval_res.items():
                t_val = float(tk.split("_")[1])
                if (
                    m["min_spin_cell_hps"] >= max(t_minsp - 0.8, 3.0)
                    and m["nonspin_hps"] >= max(t_nonsp - 0.5, 10.0)
                    and m["all_hit"] > best_hit
                ):
                    best_hit = m["all_hit"]
                    best_tau = t_val
        policy.set_fire_tau(best_tau)

        ckpt_path = out_dir / f"v3_r{r}.pt"
        save_v3_checkpoint(policy, ckpt_path, meta={"round": r, "val": val_m, "eval_seed1234": eval_res, "selected_tau": best_tau})
        history.append({"round": r, "val": val_m, "eval_seed1234": eval_res, "selected_tau": best_tau})

    # Export final ONNX & run full 3x3 unified Stage5 evaluation
    final_pt = out_dir / "v3_final.pt"
    final_onnx = out_dir / "v3_final.onnx"
    save_v3_checkpoint(policy, final_pt, meta={"history": history})
    max_diff = export_v3_onnx(policy, final_onnx)
    print(f"\n[ONNX] Exported {final_onnx} | recurrent 10-step max_abs_diff={max_diff:.2e}", flush=True)

    full_3x3 = eval_v3_stage5(
        policy,
        robot_cfg,
        train_cfg,
        device=device,
        taus=[0.40, 0.50, 0.60, 0.65, 0.70, 0.75],
        seeds=[1234, 5678, 9012],
        episodes=3,
        dist_range=(0.5, 5.0),
    )
    print("\n=== Final Unified Stage5 0.5-5.0m (3 seeds x 3 ep) Pareto Table ===", flush=True)
    for tk, m in full_3x3.items():
        print(
            f"  {tk} | AllHit={m['all_hit']*100:5.2f}% AllHPS={m['all_hps']:5.2f} "
            f"NonSpHPS={m['nonspin_hps']:5.2f} SpOnly={m['spinonly_hit']*100:5.2f}% "
            f"SpMove={m['spinmove_hit']*100:5.2f}% MinSpHPS={m['min_spin_cell_hps']:4.2f} Err={m['all_err']:4.2f}deg",
            flush=True,
        )

    far_5_8m = eval_v3_stage5(
        policy,
        robot_cfg,
        train_cfg,
        device=device,
        taus=[float(policy.fire_tau.item())],
        seeds=[1234, 5678, 9012],
        episodes=2,
        dist_range=(5.0, 8.0),
    )
    print("\n=== Final Stage5 5.0-8.0m Far-Range (3 seeds x 2 ep) Check ===", flush=True)
    for tk, m in far_5_8m.items():
        print(
            f"  {tk} | AllHit={m['all_hit']*100:5.2f}% AllHPS={m['all_hps']:5.2f} "
            f"NonSpHPS={m['nonspin_hps']:5.2f} SpOnly={m['spinonly_hit']*100:5.2f}% "
            f"SpMove={m['spinmove_hit']*100:5.2f}% MinSpHPS={m['min_spin_cell_hps']:4.2f} Err={m['all_err']:4.2f}deg",
            flush=True,
        )

    summary_path = out_dir / "v3_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "args": vars(args),
                "onnx_max_abs_diff": max_diff,
                "history": history,
                "full_3x3_pareto": full_3x3,
                "far_5_8m": far_5_8m,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Saved] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
