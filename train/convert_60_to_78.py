"""Expand a 60-dim Top-2 checkpoint to 78-dim Top-3 (warm start).

Old actor layout: [plate1 18][plate2 18][rest 24]
New actor layout: [plate1 18][plate2 18][plate3 18][rest 24]

old rest columns 36:60 -> new 54:78; new plate3 columns 36:54 = 0.
Critic: old [actor 60][extra 32] -> new [actor 78][extra 32].
"""
from __future__ import annotations

import argparse

import torch

from train.networks import AsymmetricGRUActorCritic


def _actor_matrix(w: torch.Tensor) -> torch.Tensor:
    out = w.new_zeros((w.shape[0], 78))
    out[:, 0:36] = w[:, 0:36]
    out[:, 54:78] = w[:, 36:60]
    return out


def _critic_matrix(w: torch.Tensor) -> torch.Tensor:
    out = w.new_zeros((w.shape[0], 110))
    out[:, 0:36] = w[:, 0:36]
    out[:, 54:78] = w[:, 36:60]
    out[:, 78:110] = w[:, 60:92]
    return out


def _actor_vec(v: torch.Tensor, fill: float) -> torch.Tensor:
    out = v.new_full((78,), fill)
    out[0:36] = v[0:36]
    out[54:78] = v[36:60]
    return out


def _critic_vec(v: torch.Tensor, fill: float) -> torch.Tensor:
    out = v.new_full((110,), fill)
    out[0:36] = v[0:36]
    out[54:78] = v[36:60]
    out[78:110] = v[60:92]
    return out


def main(src: str, dst: str) -> None:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    old = ckpt["policy_state_dict"]
    new = {}
    for k, v in old.items():
        if k in ("actor_norm.mean",):
            new[k] = _actor_vec(v, 0.0)
        elif k in ("actor_norm.var",):
            new[k] = _actor_vec(v, 1.0)
        elif k in ("critic_norm.mean",):
            new[k] = _critic_vec(v, 0.0)
        elif k in ("critic_norm.var",):
            new[k] = _critic_vec(v, 1.0)
        elif k == "obs_embed.0.weight":
            new[k] = _actor_matrix(v)
        elif k == "estimator_head.0.weight":
            out = _actor_matrix(v[:, :60])
            out = torch.cat([out, v[:, 60:188]], dim=1)
            new[k] = out
        elif k == "actor_head.0.weight":
            out = _actor_matrix(v[:, :60])
            out = torch.cat([out, v[:, 60:203]], dim=1)
            new[k] = out
        elif k == "lead_head.0.weight":
            # old lead input: [obs60][feat128][est13][plate14] = 215
            # new lead input: [obs78][feat128][est13][plate21] = 240
            if v.shape[1] == 215:
                out = v.new_zeros((v.shape[0], 240))
                out[:, 0:36] = v[:, 0:36]
                out[:, 54:78] = v[:, 36:60]
                out[:, 78:206] = v[:, 60:188]
                out[:, 206:219] = v[:, 188:201]
                out[:, 219:233] = v[:, 201:215]
                new[k] = out
            else:
                new[k] = v
        elif k == "critic_head.0.weight":
            new[k] = _critic_matrix(v)
        else:
            new[k] = v

    policy = AsymmetricGRUActorCritic(actor_obs_dim=78, critic_obs_dim=110)
    policy.load_state_dict(new)
    out = {
        "iteration": ckpt.get("iteration", 0),
        "stage_idx": ckpt.get("stage_idx", 4),
        "policy_state_dict": new,
        "robot_cfg": ckpt.get("robot_cfg"),
        "train_cfg": ckpt.get("train_cfg"),
        "best_score": -1e9,
        "best_eval_score": -1e9,
        "lead_head_trained": ckpt.get("lead_head_trained", False),
        "lead_head_residual": ckpt.get("lead_head_residual", False),
        "lead_head_use_gate": ckpt.get("lead_head_use_gate", True),
        "lead_head_v2": ckpt.get("lead_head_v2", False),
    }
    torch.save(out, dst)
    print(f"wrote {dst} | iter={out['iteration']} stage={out['stage_idx']} | keys={len(new)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    main(args.src, args.dst)
