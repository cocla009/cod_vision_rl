"""
Export Trained Persistent-GRU Actor Checkpoint (.pt) to Static-Shape ONNX (.onnx)
with Numerical Parity Verification for Intel OpenVINO C++20 Deployment.
"""
from __future__ import annotations
import argparse
import numpy as np
import torch
import onnx

from sim.auto_aim_env import ACTOR_OBS_DIM, CRITIC_OBS_DIM, ESTIMATOR_TARGET_DIM, ACTION_DIM
from .networks import AsymmetricGRUActorCritic, ONNXDeployActor


def export_checkpoint_to_onnx(ckpt_path: str, onnx_path: str, use_lead_head: bool | None = None) -> float:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    ppo_cfg = ckpt["train_cfg"]["ppo"]
    sd = ckpt["policy_state_dict"]
    actor_dim = int(sd["actor_norm.mean"].numel())
    critic_dim = int(sd["critic_norm.mean"].numel())
    if use_lead_head is None:
        use_lead_head = bool(ckpt.get("lead_head_trained", False))

    ac = AsymmetricGRUActorCritic(
        actor_obs_dim=actor_dim,
        critic_obs_dim=critic_dim,
        est_dim=ESTIMATOR_TARGET_DIM,
        action_dim=ACTION_DIM,
        gru_hidden=int(ppo_cfg["gru_hidden_size"]),
        actor_mlp_dims=list(ppo_cfg["actor_mlp_dims"]),
        critic_mlp_dims=list(ppo_cfg["critic_mlp_dims"]),
    )
    ac.load_state_dict(ckpt["policy_state_dict"], strict=False)
    ac.lead_head_residual = bool(ckpt.get("lead_head_residual", False))
    ac.lead_head_use_gate = bool(ckpt.get("lead_head_use_gate", True))
    ac.eval()

    deploy_net = ONNXDeployActor(ac, use_lead_head=use_lead_head).eval()
    dummy_obs = torch.randn(1, actor_dim, dtype=torch.float32)
    dummy_h = torch.zeros(1, 1, ac.gru_hidden, dtype=torch.float32)

    torch.onnx.export(
        deploy_net,
        (dummy_obs, dummy_h),
        onnx_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["obs", "h_in"],
        output_names=["action_mean", "est_pred", "h_out"],
    )

    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)

    # Verify numerical parity if onnxruntime is installed
    max_diff = 0.0
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_act, pt_est, pt_h = deploy_net(dummy_obs, dummy_h)
        ort_act, ort_est, ort_h = sess.run(
            None, {"obs": dummy_obs.numpy(), "h_in": dummy_h.numpy()}
        )
        max_diff = float(max(
            np.max(np.abs(pt_act.numpy() - ort_act)),
            np.max(np.abs(pt_est.numpy() - ort_est)),
            np.max(np.abs(pt_h.numpy() - ort_h)),
        ))
        print(f"[ONNX] Exported & verified {onnx_path} | max_abs_diff={max_diff:.2e}")
    except ImportError:
        print(f"[ONNX] Exported & schema-checked {onnx_path} (install onnxruntime to check numerical parity)")
    return max_diff


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="actor_policy.onnx")
    args = p.parse_args()
    export_checkpoint_to_onnx(args.ckpt, args.out)
