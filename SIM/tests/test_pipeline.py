"""
End-to-End Automated Verification Suite for RoboMaster RL Auto-Aim.
Tests physics invariants, 20Hz fire cap, Option A pitch limits, GPU PPO training,
ONNX export, and independent MuJoCo Sim2Sim execution.
"""
from __future__ import annotations
import math
import os
import sys
import tempfile
from pathlib import Path
import yaml
import torch
import mujoco

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.auto_aim_env import RMAutoAimEnv, ACTOR_OBS_DIM, CRITIC_OBS_DIM, ESTIMATOR_TARGET_DIM, ACTION_DIM
from train.networks import AsymmetricGRUActorCritic
from train.ppo import RecurrentPPO
from train.export_onnx import export_checkpoint_to_onnx
from verify.build_clean_mjcf import build_clean_mjcf
from verify.sim2sim_mujoco import PolicyRunner, run_sim2sim_episode


def load_cfgs():
    with open(ROOT / "configs/robot_config.yaml", "r", encoding="utf-8") as f:
        rc = yaml.safe_load(f)
    with open(ROOT / "configs/train_config.yaml", "r", encoding="utf-8") as f:
        tc = yaml.safe_load(f)
    return rc, tc


def test_invariants_and_20hz_and_limits():
    rc, tc = load_cfgs()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    env = RMAutoAimEnv(rc, tc, num_envs=256, device=dev, force_stage=4)
    obs, cobs = env.reset_all()

    assert obs.shape == (256, ACTOR_OBS_DIM), f"Unexpected obs shape: {obs.shape}"
    assert cobs.shape == (256, CRITIC_OBS_DIM), f"Unexpected cobs shape: {cobs.shape}"
    assert torch.isfinite(obs).all() and torch.isfinite(cobs).all()

    # Verify square + rectangular targets and flat + highland terrain all appear
    is_rect = (env.arena.tgt_r1 - env.arena.tgt_r2).abs() > 1e-3
    assert is_rect.any() and (~is_rect).any(), "Expected both square and rectangular enemy chassis!"
    high_ego = env.arena.ego_ground_z > 0.19
    high_tgt = env.arena.tgt_ground_z > 0.19
    assert high_ego.any() and high_tgt.any(), "Expected highland (200-400mm) terrain!"
    assert float(env.arena.ego_ground_z.max()) <= 0.401 and float(env.arena.tgt_ground_z.max()) <= 0.401

    # Stress test 1: Slam pitch DOWN (-1.0) and spam fire (+1.0) for 100 steps (1.0s)
    # Disable FOV-loss early termination here: a reset would zero ep_shots and
    # falsely fail the "full 20 Hz" assertion (the hard cap check is unaffected).
    env.max_fov_lost_steps = 10**9
    act_down_spam = torch.tensor([[0.0, -1.0, 1.0]], device=env.device).repeat(256, 1)
    min_pitch_deg = 90.0
    v_prev_samples = []
    for _ in range(100):
        obs, cobs, rew, done, info = env.step(act_down_spam)
        assert torch.isfinite(obs).all() and torch.isfinite(rew).all()
        pitch_rel_deg = float(torch.rad2deg((env.gimbal.pitch - env.arena.ego_pitch_tilt).min()).item())
        min_pitch_deg = min(min_pitch_deg, pitch_rel_deg)
        v_prev_samples.append(env.v_prev.clone())

    # Option A hard lower limit is -10.0 deg
    assert min_pitch_deg >= -10.05, f"Pitch violated Option A lower hard limit: {min_pitch_deg:.2f} deg"
    # 20 Hz hard cap over 100 steps (1.0s) => at most 20 shots!
    max_shots = float(env.ep_shots.max().item())
    assert max_shots <= 20.0, f"Fire rate exceeded 20 Hz hard cap! Fired {max_shots} shots in 1.0s"
    assert float(env.ep_shots.min().item()) >= 19.0, f"Expected full 20 Hz when spamming fire, got {env.ep_shots.min().item()}"

    # Bullet speed strictly within [24.0, 25.0] m/s and varies per shot
    v_all = torch.stack(v_prev_samples)
    assert float(v_all.min()) >= 24.0 - 1e-4 and float(v_all.max()) <= 25.0 + 1e-4
    assert float(v_all.std()) > 0.1, "Bullet speed should vary randomly in [24.0, 25.0] m/s!"

    # Stress test 2: Slam pitch UP (+1.0) for 100 steps -> must respect +45.0 deg hard limit
    act_up = torch.tensor([[0.0, 1.0, -1.0]], device=env.device).repeat(256, 1)
    max_pitch_deg = -90.0
    for _ in range(100):
        env.step(act_up)
        pitch_rel_deg = float(torch.rad2deg((env.gimbal.pitch - env.arena.ego_pitch_tilt).max()).item())
        max_pitch_deg = max(max_pitch_deg, pitch_rel_deg)
    assert max_pitch_deg <= 45.05, f"Pitch violated Option A upper hard limit: {max_pitch_deg:.2f} deg"

    print(f"[PASS] Invariants OK | Pitch=[{min_pitch_deg:.2f}, {max_pitch_deg:.2f}] deg | MaxShots/1s={max_shots:.0f} (<=20Hz) | v_std={float(v_all.std()):.3f}")


def test_smoke_ppo_onnx_and_mujoco():
    rc, tc = load_cfgs()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = RMAutoAimEnv(rc, tc, num_envs=256, device=dev, force_stage=0)
    ppo_cfg = tc["ppo"]
    ac = AsymmetricGRUActorCritic(
        actor_obs_dim=ACTOR_OBS_DIM,
        critic_obs_dim=CRITIC_OBS_DIM,
        est_dim=ESTIMATOR_TARGET_DIM,
        action_dim=ACTION_DIM,
        gru_hidden=int(ppo_cfg["gru_hidden_size"]),
        actor_mlp_dims=list(ppo_cfg["actor_mlp_dims"]),
        critic_mlp_dims=list(ppo_cfg["critic_mlp_dims"]),
    )
    trainer = RecurrentPPO(ac, ppo_cfg, dev)

    T = 24
    N = env.N
    obs, cobs = env.reset_all()
    h = ac.init_hidden(N, dev)

    for it in range(3):
        env.set_training_iteration(it)
        h_init = h.detach().clone()
        b_obs, b_cobs, b_act, b_lp, b_val, b_rew, b_done, b_est = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(T):
                b_obs.append(obs)
                b_cobs.append(cobs)
                act, lp, _, h = ac.act_sample(obs, h)
                val = ac.evaluate_critic(cobs)
                obs, cobs, rew, done, info = env.step(act)
                if done.any():
                    h[:, done, :] = 0.0
                b_act.append(act); b_lp.append(lp); b_val.append(val)
                b_rew.append(rew); b_done.append(done.float()); b_est.append(info["est_target"])
            last_v = ac.evaluate_critic(cobs)

        stats = trainer.update({
            "obs": torch.stack(b_obs),
            "critic_obs": torch.stack(b_cobs),
            "actions": torch.stack(b_act),
            "log_probs": torch.stack(b_lp),
            "values": torch.stack(b_val),
            "rewards": torch.stack(b_rew),
            "dones": torch.stack(b_done),
            "est_target": torch.stack(b_est),
            "h_init": h_init,
            "last_value": last_v,
        })
        assert math.isfinite(stats["pg_loss"]) and math.isfinite(stats["est_rmse"])

    with tempfile.TemporaryDirectory() as td:
        ckpt_p = os.path.join(td, "smoke.pt")
        onnx_p = os.path.join(td, "smoke.onnx")
        xml_p = os.path.join(td, "clean.xml")
        torch.save({
            "iteration": 3,
            "stage_idx": 0,
            "policy_state_dict": ac.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "robot_cfg": rc,
            "train_cfg": tc,
        }, ckpt_p)

        max_diff = export_checkpoint_to_onnx(ckpt_p, onnx_p)
        assert max_diff < 1e-4, f"ONNX parity diff too large: {max_diff}"

        # Independent MuJoCo Sim2Sim test
        build_clean_mjcf(str(ROOT / "configs/robot_config.yaml"), xml_p)
        mj_model = mujoco.MjModel.from_xml_path(xml_p)
        runner = PolicyRunner(ckpt_p)
        res = run_sim2sim_episode(mj_model, runner, rc, ego_mode=3, tgt_mode=3, ep_sec=1.0, seed=7)
        assert res["max_fire_hz"] <= 20.1, f"MuJoCo exceeded 20 Hz: {res['max_fire_hz']}"
        assert res["min_pitch_deg"] >= -10.5 and res["max_pitch_deg"] <= 45.5
        print(f"[PASS] Smoke PPO + ONNX + MuJoCo Sim2Sim OK | EstRMSE={stats['est_rmse']:.3f} | MuJoCo Pitch=[{res['min_pitch_deg']:.1f},{res['max_pitch_deg']:.1f}] deg | MaxHz={res['max_fire_hz']:.1f}")


if __name__ == "__main__":
    test_invariants_and_20hz_and_limits()
    test_smoke_ppo_onnx_and_mujoco()
    print("\nALL PYTHON + GPU + ONNX + MUJOCO TESTS PASSED!")
