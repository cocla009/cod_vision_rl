"""Plot training curves from runs/.../metrics.jsonl."""
from __future__ import annotations
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True, help="Path to metrics.jsonl")
    p.add_argument("--out", default="training_curves.png")
    args = p.parse_args()

    rows = [json.loads(line) for line in open(args.log, "r", encoding="utf-8") if line.strip()]
    iters = [r["iter"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes[0, 0].plot(iters, [r["mean_rew"] for r in rows], label="Mean Step Reward")
    axes[0, 0].set_title("Reward & Curriculum Stage")
    ax_s = axes[0, 0].twinx()
    ax_s.step(iters, [r["stage"] for r in rows], color="tab:orange", alpha=0.6, label="Stage")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(iters, [r["ang_err_deg"] for r in rows], color="tab:red")
    axes[0, 1].set_title("Mean Lead Aiming Error (deg)")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(iters, [r["hit_rate"] * 100 for r in rows], label="Hit Rate (%)")
    axes[1, 0].set_title("Hit Rate (%) vs Effective Fire Output")
    axes[1, 0].legend(loc="upper left")
    ax_f = axes[1, 0].twinx()
    ax_f.plot(iters, [r["hits_per_sec"] for r in rows], color="tab:green", label="Hits/s")
    ax_f.plot(iters, [r["shots_per_sec"] for r in rows], color="tab:gray", linestyle="--", label="Shots/s (<=20)")
    ax_f.legend(loc="lower right")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(iters, [r["est_rmse"] for r in rows], color="tab:purple")
    axes[1, 1].set_title("Privileged State Estimator RMSE")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"Saved training curves to {args.out}")


if __name__ == "__main__":
    main()
