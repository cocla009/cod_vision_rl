"""
Deterministic Stage5 16-cell evaluation for model selection and acceptance.

The training log's Hit/HPS are aggregated over 25% earlier-stage replay and
stochastic exploration, which overstates deployment performance. This module
runs the policy deterministically (action mean) on all 4x4 ego x target modes
with Stage5 full DR in the *training env*, and reports per-cell Hit/HPS/SPS/Err
plus a dynamic-target-focused score used to select `best_policy.pt`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from sim.auto_aim_env import RMAutoAimEnv


@dataclass
class EvalCell:
    ego_mode: int
    tgt_mode: int
    hits: float
    shots: float
    steps: float
    hit_rate: float
    hps: float
    sps: float
    err_deg: float
    would_hit_shots: float = 0.0
    would_hit_rate: float | None = None
    lead_err_deg: float = 0.0


def build_eval_env(
    robot_cfg: dict,
    train_cfg: dict,
    device: torch.device,
    num_envs: int = 16,
    ep_sec: float = 3.0,
    dist_range: tuple[float, float] = (0.5, 8.0),
    oracle_plate_reorder: bool = False,
):
    """Create a fixed-cell Stage5 eval env (all envs share one cell at a time)."""
    env = RMAutoAimEnv(robot_cfg, train_cfg, num_envs=num_envs, device=device, force_stage=4)
    env.oracle_plate_reorder = bool(oracle_plate_reorder)
    env.max_ep_steps = int(round(ep_sec / env.dt))
    # Never terminate early on FOV loss during evaluation; all envs must reset together.
    env.max_fov_lost_steps = 10**9

    cell = {"ego": 0, "tgt": 0}

    def fixed_params(n: int):
        return {
            "ego_modes": torch.full((n,), cell["ego"], dtype=torch.long, device=device),
            "tgt_modes": torch.full((n,), cell["tgt"], dtype=torch.long, device=device),
            "dist_range": (float(dist_range[0]), float(dist_range[1])),
            "ego_v_max": 2.5,
            "ego_w_max": 12.0,
            "tgt_v_max": 3.0,
            "tgt_w_max": 12.0,
            "dr_scale": 1.0,
            "dist_far_frac": 0.0,
        }

    env.curriculum.sample_reset_params = fixed_params

    records: list[dict[str, torch.Tensor]] = []
    orig_reset = env.reset_idx

    def wrapped_reset(env_ids: torch.Tensor):
        records.append(
            {
                "hits": env.ep_hits[env_ids].detach().clone(),
                "shots": env.ep_shots[env_ids].detach().clone(),
                "steps": env.ep_step[env_ids].detach().clone(),
                "err_sum": env.ep_ang_err_sum[env_ids].detach().clone(),
                "would_hit_shots": env.ep_shots_would_hit[env_ids].detach().clone(),
            }
        )
        orig_reset(env_ids)

    env.reset_idx = wrapped_reset
    return env, cell, records


def analytic_lead_from_est(est: torch.Tensor, env) -> torch.Tensor:
    """Compute a deployable ballistic lead from the estimator's target state.

    est layout: [tgt_c_b/8 (3), v_rel_b/4 (3), w_tgt/12, ego_v_b/2.5 (3), ...]
    Returns normalized [dyaw/act_scale_yaw, dpitch/act_scale_pitch].
    """
    tgt = est[:, 0:3] * 8.0
    v_rel = est[:, 3:6] * 4.0
    # Estimator outputs are in the gimbal body frame; rotate to world for yaw/pitch lead.
    R_wb = env.gimbal.get_rotmat_world(env.arena.ego_roll_tilt)
    tgt = torch.bmm(R_wb, tgt.unsqueeze(-1)).squeeze(-1)
    v_rel = torch.bmm(R_wb, v_rel.unsqueeze(-1)).squeeze(-1)
    g = 9.81
    t = torch.linalg.norm(tgt, dim=-1) / 24.5
    lead_pt = tgt
    for _ in range(2):
        lead_pt = tgt + v_rel * t.unsqueeze(-1)
        lead_pt = lead_pt.clone()
        lead_pt[:, 2] = lead_pt[:, 2] + 0.5 * g * t * t
        t = torch.linalg.norm(lead_pt, dim=-1) / 24.5
    yaw = torch.atan2(lead_pt[:, 1], lead_pt[:, 0])
    pitch = torch.atan2(
        lead_pt[:, 2],
        torch.sqrt(lead_pt[:, 0] ** 2 + lead_pt[:, 1] ** 2).clamp(min=1e-4),
    )
    dyaw = torch.atan2(torch.sin(yaw - env.gimbal.yaw), torch.cos(yaw - env.gimbal.yaw))
    dpitch = pitch - env.gimbal.pitch
    return torch.stack(
        [dyaw / env.act_scale_yaw, dpitch / env.act_scale_pitch], dim=-1
    ).clamp(-1.5, 1.5)


def plate_aware_lead_from_est(est: torch.Tensor, env) -> torch.Tensor:
    """Predict each visible plate's ToF position (center + relative velocity + spin)
    and aim at the most face-on predicted plate. Uses only actor-observable packet
    fields (plate pnp position/normal, valid flags) plus estimator center/velocity/spin.
    """
    a = env.actor_obs
    cam_off = env.vision.cam_offset_nom
    p1 = a[:, 8:11] * 8.0 + cam_off
    n1 = a[:, 11:14]
    v1 = a[:, 17] > 0.5
    p2 = a[:, 26:29] * 8.0 + cam_off
    n2 = a[:, 29:32]
    v2 = a[:, 35] > 0.5
    p3 = a[:, 44:47] * 8.0 + cam_off
    n3 = a[:, 47:50]
    v3 = a[:, 53] > 0.5

    tgt = est[:, 0:3] * 8.0
    v_rel = est[:, 3:6] * 4.0
    w_tgt = est[:, 6] * 12.0
    g = 9.81
    cos65 = math.cos(math.radians(65.0))

    preds, costs, valids = [], [], []
    for pos, nrm, valid in ((p1, n1, v1), (p2, n2, v2), (p3, n3, v3)):
        off = pos - tgt
        t = torch.linalg.norm(tgt, dim=-1) / 24.5
        pred = tgt
        n_rot = nrm
        for _ in range(2):
            c = torch.cos(w_tgt * t)
            s = torch.sin(w_tgt * t)
            ox = c * off[:, 0] - s * off[:, 1]
            oy = s * off[:, 0] + c * off[:, 1]
            pred = tgt + v_rel * t.unsqueeze(-1)
            pred = pred.clone()
            pred[:, 0] += ox
            pred[:, 1] += oy
            pred[:, 2] += off[:, 2] + 0.5 * g * t * t
            nx = c * nrm[:, 0] - s * nrm[:, 1]
            ny = s * nrm[:, 0] + c * nrm[:, 1]
            n_rot = torch.stack([nx, ny, nrm[:, 2]], dim=-1)
            t = torch.linalg.norm(pred, dim=-1) / 24.5
        unit = pred / torch.linalg.norm(pred, dim=-1, keepdim=True).clamp(min=1e-6)
        cos_inc = (-unit * n_rot).sum(dim=-1)
        ok = valid & (cos_inc > cos65) & (pred[:, 0] > 0.2)
        preds.append(pred)
        costs.append(cos_inc)
        valids.append(ok)

    pred_stack = torch.stack(preds, dim=1)  # [N, 3, 3]
    cost_stack = torch.stack(costs, dim=1)  # [N, 3]
    valid_stack = torch.stack(valids, dim=1)
    score = torch.where(valid_stack, cost_stack, torch.full_like(cost_stack, -1e9))
    best = score.argmax(dim=-1, keepdim=True)
    chosen = pred_stack.gather(1, best.unsqueeze(-1).expand(-1, -1, 3)).squeeze(1)

    # Fallback to center lead when no plate is predicted face-on.
    t = torch.linalg.norm(tgt, dim=-1) / 24.5
    center = tgt + v_rel * t.unsqueeze(-1)
    center = center.clone()
    center[:, 2] += 0.5 * g * t * t
    no_valid = (score.max(dim=-1).values < -1e8)
    chosen = torch.where(no_valid.unsqueeze(-1), center, chosen)

    R_wb = env.gimbal.get_rotmat_world(env.arena.ego_roll_tilt)
    world = torch.bmm(R_wb, chosen.unsqueeze(-1)).squeeze(-1)
    yaw = torch.atan2(world[:, 1], world[:, 0])
    pitch = torch.atan2(
        world[:, 2], torch.sqrt(world[:, 0] ** 2 + world[:, 1] ** 2).clamp(min=1e-4)
    )
    dyaw = torch.atan2(torch.sin(yaw - env.gimbal.yaw), torch.cos(yaw - env.gimbal.yaw))
    dpitch = pitch - env.gimbal.pitch
    return torch.stack([dyaw / env.act_scale_yaw, dpitch / env.act_scale_pitch], dim=-1).clamp(-1.5, 1.5)


def evaluate_policy_deterministic(
    policy,
    env,
    cell: dict[str, int],
    records: list[dict[str, torch.Tensor]],
    device: torch.device,
    ep_sec: float = 3.0,
    episodes: int = 1,
    legacy_obs60: bool = False,
    oracle_lead: bool = False,
    analytic_lead: bool = False,
    analytic_lead_true_state: bool = False,
    plate_lead: bool = False,
    plate_lead_true_state: bool = False,
    use_lead_head: bool = False,
) -> list[EvalCell]:
    """Run deterministic action-mean rollouts over all 16 ego x target cells."""
    results: list[EvalCell] = []
    n = int(env.N)

    def adapt_obs(obs: torch.Tensor) -> torch.Tensor:
        # New 78-dim layout inserts plate3 at [36:54]; old 60-dim is
        # [plate1 18][plate2 18][rest 24], so drop the plate3 block.
        if legacy_obs60:
            return torch.cat([obs[:, :36], obs[:, 54:78]], dim=-1)
        return obs

    for ego_mode in range(4):
        for tgt_mode in range(4):
            cell["ego"] = ego_mode
            cell["tgt"] = tgt_mode
            hits = shots = steps = 0.0
            err_sum = 0.0
            lead_err_sum = 0.0
            would_hit_shots = 0.0
            lead_scale = torch.tensor([env.act_scale_yaw, env.act_scale_pitch], device=device)
            for _ in range(episodes):
                obs, _cobs = env.reset_all()
                obs = adapt_obs(obs)
                records.clear()  # drop the initial zero-step reset record
                h = policy.init_hidden(n, device)
                with torch.no_grad():
                    for _t in range(int(env.max_ep_steps)):
                        if plate_lead:
                            if plate_lead_true_state:
                                ref = env.est_target
                            else:
                                _, est, _ = policy.actor_step(obs, h)
                                ref = est
                            lead = plate_aware_lead_from_est(ref, env)
                            act, est, h = policy.actor_step(obs, h, lead_override=lead)
                        elif analytic_lead:
                            if analytic_lead_true_state:
                                lead = analytic_lead_from_est(env.est_target, env)
                            else:
                                _, est, _ = policy.actor_step(obs, h)
                                lead = analytic_lead_from_est(est, env)
                            act, est, h = policy.actor_step(obs, h, lead_override=lead)
                        elif oracle_lead:
                            act, est, h = policy.actor_step(
                                obs, h, lead_override=env.est_target[:, 13:15]
                            )
                        else:
                            act, est, h = policy.actor_step(
                                obs, h, use_lead_head=use_lead_head
                            )
                        if est is not None:
                            lead_err = (est[:, 13:15] - env.est_target[:, 13:15]) * lead_scale
                            lead_err_sum += float(torch.linalg.norm(lead_err, dim=-1).sum().item())
                        obs, _cobs, _rew, _done, _info = env.step(act)
                        obs = adapt_obs(obs)
                if not records:
                    raise RuntimeError("eval episode produced no reset record")
                rec = records[-1]
                hits += float(rec["hits"].sum().item())
                shots += float(rec["shots"].sum().item())
                steps += float(rec["steps"].sum().item())
                err_sum += float(rec["err_sum"].sum().item())
                would_hit_shots += float(rec["would_hit_shots"].sum().item())

            hit_rate = hits / max(shots, 1.0)
            results.append(
                EvalCell(
                    ego_mode=ego_mode,
                    tgt_mode=tgt_mode,
                    hits=hits,
                    shots=shots,
                    steps=steps,
                    hit_rate=hit_rate,
                    hps=hits / max(ep_sec * n * episodes, 1e-6),
                    sps=shots / max(ep_sec * n * episodes, 1e-6),
                    err_deg=math.degrees(err_sum / max(steps, 1.0)),
                    would_hit_shots=would_hit_shots,
                    would_hit_rate=(would_hit_shots / shots) if shots > 0 else None,
                    lead_err_deg=math.degrees(lead_err_sum / max(steps, 1.0)),
                )
            )
    return results


def _micro(cells: list[EvalCell]) -> float:
    hits = sum(r.hits for r in cells)
    shots = sum(r.shots for r in cells)
    return hits / max(shots, 1.0)


def _macro(cells: list[EvalCell]) -> float:
    return sum(r.hit_rate for r in cells) / max(len(cells), 1)


def _macro_or_none(cells: list[EvalCell]) -> float | None:
    """Protocol macro: None for an empty group, never 0.0."""
    if not cells:
        return None
    return _macro(cells)


def summarize_eval(results: list[EvalCell], ep_sec: float = 3.0, num_envs: int = 16, episodes: int = 1) -> dict:
    """Aggregate cells; report micro AND macro definitions explicitly.

    Existing keys (`hit_rate`, `spin_hit_rate`, `hps`, `sps`, `err_deg`, `score`)
    keep their historical micro/mean meaning for training selection. New keys add
    macro and SpinOnly/SpinMove splits for the research protocol.
    """
    total_hits = sum(r.hits for r in results)
    total_shots = sum(r.shots for r in results)
    total_would_hit = sum(r.would_hit_shots for r in results)
    total_time = max(ep_sec * num_envs * episodes * len(results), 1e-6)

    spin = [r for r in results if r.tgt_mode in (1, 3)]
    spin_only = [r for r in results if r.tgt_mode == 1]
    spin_move = [r for r in results if r.tgt_mode == 3]
    included = [r for r in results if r.shots >= 50.0]
    spin_included = [r for r in spin if r.shots >= 50.0]
    spin_only_included = [r for r in spin_only if r.shots >= 50.0]
    spin_move_included = [r for r in spin_move if r.shots >= 50.0]

    hit_rate = _micro(results)
    spin_hit_rate = _micro(spin)
    hps = total_hits / total_time
    sps = total_shots / total_time
    # EvalCell.err_deg is already in degrees; do not convert again.
    err_deg = sum(r.err_deg for r in results) / max(len(results), 1)

    # Heavy weight on dynamic Spin/Spin+Move; penalize mean angular error.
    # Training selection keeps the historical micro score; research confirmation
    # uses the protocol's macro endpoint.
    score = 100.0 * hit_rate + 50.0 * spin_hit_rate + 2.0 * hps - 5.0 * err_deg
    return {
        # historical keys (micro/mean)
        "hit_rate": hit_rate,
        "spin_hit_rate": spin_hit_rate,
        "hps": hps,
        "sps": sps,
        "err_deg": err_deg,
        "would_hit_rate_micro": total_would_hit / max(total_shots, 1.0),
        "lead_err_deg_macro": sum(r.lead_err_deg for r in results) / max(len(results), 1),
        "score": score,
        "cells": len(results),
        # explicit micro/macro (B-1A D)
        "hit_rate_micro": hit_rate,
        "hit_rate_macro": _macro(results),
        "hit_rate_macro_included": _macro_or_none(included),
        "hps_micro": hps,
        "hps_macro": sum(r.hps for r in results) / max(len(results), 1),
        "sps_micro": sps,
        "sps_macro": sum(r.sps for r in results) / max(len(results), 1),
        "err_deg_macro": err_deg,
        "spin_hit_micro": spin_hit_rate,
        "spin_hit_macro": _macro(spin),
        "spin_only_hit_micro": _micro(spin_only),
        "spin_only_hit_macro": _macro(spin_only),
        "spin_move_hit_micro": _micro(spin_move),
        "spin_move_hit_macro": _macro(spin_move),
        # protocol v1.2 group endpoints: included cells only, None for empty groups
        "spin_hit_macro_included": _macro_or_none(spin_included),
        "spin_only_hit_macro_included": _macro_or_none(spin_only_included),
        "spin_move_hit_macro_included": _macro_or_none(spin_move_included),
        "spin_included_cells": len(spin_included),
        "spin_only_included_cells": len(spin_only_included),
        "spin_only_excluded_cells": len(spin_only) - len(spin_only_included),
        "spin_move_included_cells": len(spin_move_included),
        "spin_move_excluded_cells": len(spin_move) - len(spin_move_included),
        "included_cells": len(included),
        "excluded_cells": len(results) - len(included),
        "primary_endpoint_ready": len(included) == len(results) == 16,
        "inclusion_rule": "cell included iff shots>=50; protocol group macros use *_included keys; empty group is None (N/A)",
        "legacy_group_keys_note": "spin_only_hit_macro / spin_move_hit_macro average all cells and are NOT protocol endpoints",
        "zero_denominator_rule": "per-cell rate is undefined (N/A) at shots==0; macro_included excludes shots<50; empty group is None",
    }


def format_eval_table(results: list[EvalCell]) -> str:
    lines = ["Ego x Target  | HitRate |   HPS |   SPS |  Err(deg) | WHitRate | LeadErr"]
    names = ["Static", "Spin", "Move", "Spin+Move"]
    for r in results:
        rate = "   N/A" if r.shots <= 0 else f"{r.hit_rate * 100:6.1f}%"
        whit = "   N/A" if r.would_hit_rate is None else f"{r.would_hit_rate * 100:6.1f}%"
        lines.append(
            f"E{names[r.ego_mode]:9s} x T{names[r.tgt_mode]:9s} | "
            f"{rate} | {r.hps:5.1f} | {r.sps:5.1f} | {r.err_deg:7.2f} | "
            f"{whit} | {r.lead_err_deg:7.2f}"
        )
    return "\n".join(lines)
