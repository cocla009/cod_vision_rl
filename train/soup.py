"""Linear weight interpolation between two compatible checkpoints."""
from __future__ import annotations

import argparse

import torch

from train.export_onnx import export_checkpoint_to_onnx


def main(base_path: str, other_path: str, alpha: float, out_ckpt: str, out_onnx: str | None) -> None:
    base = torch.load(base_path, map_location="cpu", weights_only=False)
    other = torch.load(other_path, map_location="cpu", weights_only=False)
    a = base["policy_state_dict"]
    b = other["policy_state_dict"]
    if set(a) != set(b):
        raise SystemExit("state_dict keys differ")
    merged = {}
    for k in a:
        if a[k].shape != b[k].shape:
            raise SystemExit(f"shape mismatch {k}: {a[k].shape} vs {b[k].shape}")
        merged[k] = (1.0 - alpha) * a[k].float() + alpha * b[k].float()
    out = {
        "iteration": base.get("iteration", 0),
        "stage_idx": base.get("stage_idx", 4),
        "policy_state_dict": merged,
        "robot_cfg": base.get("robot_cfg"),
        "train_cfg": base.get("train_cfg"),
        "best_score": -1e9,
        "best_eval_score": -1e9,
    }
    torch.save(out, out_ckpt)
    print(f"wrote {out_ckpt} | alpha={alpha}")
    if out_onnx:
        export_checkpoint_to_onnx(out_ckpt, out_onnx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--other", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out_ckpt", required=True)
    ap.add_argument("--out_onnx", default="")
    args = ap.parse_args()
    main(args.base, args.other, args.alpha, args.out_ckpt, args.out_onnx or None)
