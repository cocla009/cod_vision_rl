#!/usr/bin/env bash
# Real2Sim v2.3 Cloud GPU Two-Stage Fine-Tune Launcher (AI-TASK-6: High-Spin Oblique PnP Immunity)
# Key upgrades grounded in real-robot field blackbox forensics (bbx_r6.bbx):
#   1. VirtualVision oblique single-plate IPPE PnP nonlinear yaw distortion (scale 0.65-1.12, asym +-0.22 rad)
#      + low dual-plate visibility DR (secondary plate drop 0-78%) so GRU learns sawtooth-immune omega estimation
#   2. 100% train/deploy graph parity: center_lock_v_deadband=0.75 m/s, center_lock_no_acc=1
#   3. Real measured gun trigger-to-exit delay range: cold=75ms (DR 60-95ms), warm=60ms (DR 42-75ms)
#   4. Stage A: 6-round full-module DAgger resuming from v2.2 (~40 min on RTX 4090)
#   5. Stage B: 2-round pure on-policy fire_residual calibration (~12 min on RTX 4090)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SIM_DIR="${REPO_ROOT}/SIM"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DEFAULT_RESUME="${REPO_ROOT}/REAL/model/real2sim_v22/v3_final.pt"
if [ ! -f "${DEFAULT_RESUME}" ]; then
  DEFAULT_RESUME="${SIM_DIR}/runs/real2sim_20261221_v22_cloud/stage_b/v3_final.pt"
fi
RESUME_CKPT="${RESUME_CKPT:-${DEFAULT_RESUME}}"
OUT_BASE="${OUT_DIR:-${SIM_DIR}/runs/real2sim_20261222_v23_cloud}"
OUT_A="${OUT_BASE}/stage_a"
OUT_B="${OUT_BASE}/stage_b"

mkdir -p "${OUT_A}" "${OUT_B}"

VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
echo "[v2.3 Cloud] Detected GPU VRAM: ${VRAM_MB} MiB"

if [ "${VRAM_MB}" -ge 35000 ]; then
  NUM_ENVS=4096
  COLLECT_BATCHES=4
  BATCH_SEQS=512
  CHUNK_LEN=0
  GPU_RESIDENT=1
  ROUNDS_A=6
  EP_A=16
  LR_A=2.5e-4
  ROUNDS_B=2
  EP_B=18
  LR_B=1.2e-4
elif [ "${VRAM_MB}" -ge 20000 ]; then
  # RTX 4090 (24 GB)
  NUM_ENVS=2048
  COLLECT_BATCHES=4
  BATCH_SEQS=256
  CHUNK_LEN=150
  GPU_RESIDENT=0
  ROUNDS_A=6
  EP_A=16
  LR_A=2.0e-4
  ROUNDS_B=2
  EP_B=18
  LR_B=1.0e-4
else
  # Local 8-16 GB GPU fallback
  NUM_ENVS=1024
  COLLECT_BATCHES=4
  BATCH_SEQS=128
  CHUNK_LEN=100
  GPU_RESIDENT=0
  ROUNDS_A=5
  EP_A=14
  LR_A=1.8e-4
  ROUNDS_B=2
  EP_B=14
  LR_B=1.0e-4
fi

echo "[v2.3 Cloud] RESUME_CKPT=${RESUME_CKPT}"
echo "[v2.3 Cloud] OUT_BASE=${OUT_BASE}"
echo "[v2.3 Cloud] StageA: ENVS=${NUM_ENVS}x${COLLECT_BATCHES} BS=${BATCH_SEQS} R=${ROUNDS_A} EP=${EP_A} LR=${LR_A}"
echo "[v2.3 Cloud] StageB: pure on-policy fire_residual R=${ROUNDS_B} EP=${EP_B} LR=${LR_B}"

cd "${SIM_DIR}"
export PYTHONPATH="${SIM_DIR}:${PYTHONPATH:-}"

# ==================== STAGE A: Full-Module DAgger with Oblique PnP DR ====================
"${PYTHON_BIN}" -u -m train.train_v3 \
  --model_type model_a \
  --robot_cfg configs/robot_config_real2sim_20261220.yaml \
  --train_cfg configs/train_config_real2sim_20261220.yaml \
  --out_dir "${OUT_A}" \
  --resume "${RESUME_CKPT}" \
  --train_modules all \
  --dt_aim_ff_yaw 0.072 --dt_aim_ff_pitch 0.022 \
  --v_bullet_nom 23.5 --slow_w_max 1.2 --hyst_gain 0.12 \
  --beta_lookahead 0.45 --dt_slew 0.10 \
  --center_lock_lo 3.5 --center_lock_hi 5.0 \
  --center_lock_v_deadband 0.75 --center_lock_no_acc 1 \
  --use_fire_delay_track 1 --dt_fire_warm_s 0.060 --dt_fire_cold_s 0.075 --fire_warm_window_s 0.120 \
  --res_max_yaw_rad 0.07 \
  --tau_target_nonspin_hps 12.5 --tau_target_min_spin_hps 5.0 \
  --pitch_min_deg -24.0 --pitch_max_deg 28.0 \
  --fire_tau 0.65 --fire_tau_d0 3.2 --fire_tau_slope 0.025 --fire_tau_min 0.55 --fire_tau_spin_boost 0.01 \
  --sharp_turn_frac 0.45 --mode_switch_frac 0.35 \
  --ego_move_frac 0.50 --spin_move_tgt_frac 0.35 \
  --use_plate_hyst 1 --use_front_gate 1 --use_singer_acc 1 \
  --use_tgt_acc_only 1 --use_replay_phit 1 \
  --use_ball_lead_loss 1 --use_fire_v41 1 \
  --dagger_rounds "${ROUNDS_A}" --epochs_dagger "${EP_A}" \
  --num_envs "${NUM_ENVS}" --collect_batches "${COLLECT_BATCHES}" --seq_len 300 --k_mc_fire 24 \
  --batch_seqs "${BATCH_SEQS}" --chunk_len "${CHUNK_LEN}" \
  --lr "${LR_A}" --lr_round_decay 0.80 --weight_decay 3.0e-4 --ema_decay 0.992 \
  --aim_noise 0.02 --aim_noise_final 0.004 \
  --oracle_mix 0.10 --oracle_mix_final 0.0 \
  --keep_old_frac 0.25 \
  --use_bf16 1 --gpu_resident "${GPU_RESIDENT}" --precompute_causal 1 \
  --seed 42 --device cuda 2>&1 | tee "${OUT_BASE}/train.log"

# ==================== STAGE B: Pure On-Policy Fire + Residual Calibration ====================
"${PYTHON_BIN}" -u -m train.train_v3 \
  --model_type model_a \
  --robot_cfg configs/robot_config_real2sim_20261220.yaml \
  --train_cfg configs/train_config_real2sim_20261220.yaml \
  --out_dir "${OUT_B}" \
  --resume "${OUT_A}/v3_final.pt" \
  --train_modules fire_residual \
  --dt_aim_ff_yaw 0.072 --dt_aim_ff_pitch 0.022 \
  --v_bullet_nom 23.5 --slow_w_max 1.2 --hyst_gain 0.12 \
  --beta_lookahead 0.45 --dt_slew 0.10 \
  --center_lock_lo 3.5 --center_lock_hi 5.0 \
  --center_lock_v_deadband 0.75 --center_lock_no_acc 1 \
  --use_fire_delay_track 1 --dt_fire_warm_s 0.060 --dt_fire_cold_s 0.075 --fire_warm_window_s 0.120 \
  --res_max_yaw_rad 0.07 \
  --tau_target_nonspin_hps 12.5 --tau_target_min_spin_hps 5.0 \
  --pitch_min_deg -24.0 --pitch_max_deg 28.0 \
  --fire_tau 0.65 --fire_tau_d0 3.2 --fire_tau_slope 0.025 --fire_tau_min 0.55 --fire_tau_spin_boost 0.01 \
  --sharp_turn_frac 0.45 --mode_switch_frac 0.35 \
  --ego_move_frac 0.50 --spin_move_tgt_frac 0.35 \
  --use_plate_hyst 1 --use_front_gate 1 --use_singer_acc 1 \
  --use_tgt_acc_only 1 --use_replay_phit 1 \
  --use_ball_lead_loss 1 --use_fire_v41 1 \
  --dagger_rounds "${ROUNDS_B}" --epochs_dagger "${EP_B}" \
  --num_envs "${NUM_ENVS}" --collect_batches "${COLLECT_BATCHES}" --seq_len 300 --k_mc_fire 32 \
  --batch_seqs "${BATCH_SEQS}" --chunk_len "${CHUNK_LEN}" \
  --lr "${LR_B}" --lr_round_decay 0.70 --weight_decay 2.0e-4 --ema_decay 0.992 \
  --aim_noise 0.0 --oracle_mix 0.0 --keep_old_frac 0.0 \
  --use_bf16 1 --gpu_resident "${GPU_RESIDENT}" --precompute_causal 1 \
  --seed 1024 --device cuda 2>&1 | tee -a "${OUT_BASE}/train.log"

# ==================== Export Dual Deployment ONNX + 1kHz Diagnostics ====================
for TAU in 0.60 0.65 0.70; do
  TAG="${TAU/./}"
  "${PYTHON_BIN}" -u -m deploy.export_v3_onnx_cli \
    --ckpt "${OUT_B}/v3_final.pt" \
    --out "${OUT_BASE}/v3_real2sim_v23_ff72_22_cl35_50_tau${TAG}_aux.onnx" \
    --fire_tau "${TAU}" \
    --fire_tau_d0 3.2 --fire_tau_slope 0.025 --fire_tau_min 0.55 --fire_tau_spin_boost 0.01 \
    --dt_aim_ff_yaw 0.072 --dt_aim_ff_pitch 0.022 \
    --v_bullet_nom 23.5 --slow_w_max 1.2 --hyst_gain 0.12 \
    --center_lock_lo 3.5 --center_lock_hi 5.0 \
    --center_lock_v_deadband 0.75 --center_lock_no_acc 1 \
    --use_fire_delay_track 1 --dt_fire_warm_s 0.060 --dt_fire_cold_s 0.075 --fire_warm_window_s 0.120 \
    --pitch_min_deg -24.0 --pitch_max_deg 28.0 \
    --with_aux 1 2>&1 | tee -a "${OUT_BASE}/train.log"
done

"${PYTHON_BIN}" -u -m verify.eval_real2sim_diag \
  --ckpt "${OUT_B}/v3_final.pt" \
  --robot_cfg configs/robot_config_real2sim_20261220.yaml \
  --train_cfg configs/train_config_real2sim_20261220.yaml \
  --fire_tau 0.65 \
  --episodes 32 --dist_lo 0.5 --dist_hi 5.0 --dr_scale 1.0 \
  --device cuda 2>&1 | tee -a "${OUT_BASE}/train.log"

echo "[v2.3 Cloud] ALL DONE! Artifacts in ${OUT_BASE}"
