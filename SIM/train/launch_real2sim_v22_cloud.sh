#!/usr/bin/env bash
# Real2Sim v2.2 Cloud GPU Two-Stage Training Launcher (Beat-Tongji Edition)
# Key upgrades verified by miss-forensics & closed-loop sweep:
#   1. In-graph cold/warm fire-delay tracker (dt_fire_warm=32ms / dt_fire_cold=70ms / window=120ms, h_dim=686)
#   2. Decoupled gimbal-slew FF (ff_yaw=72ms, ff_pitch=22ms) vs impact-time plate fire-timing
#   3. Mid-to-high spin center-lock [3.5, 5.0] rad/s + tightened far-range tau (slope=0.025, min=0.62)
#   4. Stage A: 10-round full-module DAgger with noise/oracle annealing (0.03->0.005, 0.15->0.0, k_mc=24)
#   5. Stage B: 3-round pure on-policy fire_residual calibration (noise=0, oracle=0, keep_old=0, k_mc=32)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SIM_DIR="${REPO_ROOT}/SIM"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DEFAULT_RESUME="${SIM_DIR}/runs/real2sim_20261220_v21_cloud/v3_final.pt"
if [ ! -f "${DEFAULT_RESUME}" ]; then
  DEFAULT_RESUME="${REPO_ROOT}/REAL/model/v4_model_a_v41_fix/v3_final.pt"
fi
RESUME_CKPT="${RESUME_CKPT:-${DEFAULT_RESUME}}"
OUT_BASE="${OUT_DIR:-${SIM_DIR}/runs/real2sim_20261221_v22_cloud}"
OUT_A="${OUT_BASE}/stage_a"
OUT_B="${OUT_BASE}/stage_b"

mkdir -p "${OUT_A}" "${OUT_B}"

VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
echo "[v2.2 Cloud] Detected GPU VRAM: ${VRAM_MB} MiB"

if [ "${VRAM_MB}" -ge 35000 ]; then
  NUM_ENVS=4096
  COLLECT_BATCHES=4
  BATCH_SEQS=512
  CHUNK_LEN=0
  GPU_RESIDENT=1
  ROUNDS_A=10
  EP_A=16
  LR_A=3.0e-4
  ROUNDS_B=3
  EP_B=18
  LR_B=1.5e-4
elif [ "${VRAM_MB}" -ge 20000 ]; then
  # RTX 4090 (24 GB)
  NUM_ENVS=2048
  COLLECT_BATCHES=4
  BATCH_SEQS=256
  CHUNK_LEN=150
  GPU_RESIDENT=0
  ROUNDS_A=10
  EP_A=16
  LR_A=2.5e-4
  ROUNDS_B=3
  EP_B=18
  LR_B=1.2e-4
else
  NUM_ENVS=1024
  COLLECT_BATCHES=6
  BATCH_SEQS=128
  CHUNK_LEN=100
  GPU_RESIDENT=0
  ROUNDS_A=8
  EP_A=15
  LR_A=2.0e-4
  ROUNDS_B=3
  EP_B=16
  LR_B=1.0e-4
fi

echo "[v2.2 Cloud] RESUME_CKPT=${RESUME_CKPT}"
echo "[v2.2 Cloud] OUT_BASE=${OUT_BASE}"
echo "[v2.2 Cloud] StageA: ENVS=${NUM_ENVS}x${COLLECT_BATCHES} BS=${BATCH_SEQS} R=${ROUNDS_A} EP=${EP_A} LR=${LR_A}"
echo "[v2.2 Cloud] StageB: pure on-policy fire_residual R=${ROUNDS_B} EP=${EP_B} LR=${LR_B}"

cd "${SIM_DIR}"
export PYTHONPATH="${SIM_DIR}:${PYTHONPATH:-}"

# ==================== STAGE A: Full-Module DAgger with Annealing ====================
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
  --use_fire_delay_track 1 --dt_fire_warm_s 0.032 --dt_fire_cold_s 0.070 --fire_warm_window_s 0.120 \
  --res_max_yaw_rad 0.07 \
  --tau_target_nonspin_hps 12.5 --tau_target_min_spin_hps 5.0 \
  --pitch_min_deg -24.0 --pitch_max_deg 28.0 \
  --fire_tau 0.70 --fire_tau_d0 3.2 --fire_tau_slope 0.025 --fire_tau_min 0.62 --fire_tau_spin_boost 0.01 \
  --sharp_turn_frac 0.45 --mode_switch_frac 0.35 \
  --ego_move_frac 0.50 --spin_move_tgt_frac 0.35 \
  --use_plate_hyst 1 --use_front_gate 1 --use_singer_acc 1 \
  --use_tgt_acc_only 1 --use_replay_phit 1 \
  --use_ball_lead_loss 1 --use_fire_v41 1 \
  --dagger_rounds "${ROUNDS_A}" --epochs_dagger "${EP_A}" \
  --num_envs "${NUM_ENVS}" --collect_batches "${COLLECT_BATCHES}" --seq_len 300 --k_mc_fire 24 \
  --batch_seqs "${BATCH_SEQS}" --chunk_len "${CHUNK_LEN}" \
  --lr "${LR_A}" --lr_round_decay 0.82 --weight_decay 3.0e-4 --ema_decay 0.992 \
  --aim_noise 0.03 --aim_noise_final 0.005 \
  --oracle_mix 0.15 --oracle_mix_final 0.0 \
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
  --use_fire_delay_track 1 --dt_fire_warm_s 0.032 --dt_fire_cold_s 0.070 --fire_warm_window_s 0.120 \
  --res_max_yaw_rad 0.07 \
  --tau_target_nonspin_hps 12.5 --tau_target_min_spin_hps 5.0 \
  --pitch_min_deg -24.0 --pitch_max_deg 28.0 \
  --fire_tau 0.70 --fire_tau_d0 3.2 --fire_tau_slope 0.025 --fire_tau_min 0.62 --fire_tau_spin_boost 0.01 \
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
for TAU in 0.70 0.75; do
  TAG="${TAU/./}"
  ONNX_OUT="${OUT_BASE}/v3_real2sim_v22_ff72_22_cl35_50_tau${TAG}_aux.onnx"
  "${PYTHON_BIN}" -u -m train.export_v3_onnx_cli \
    --ckpt "${OUT_B}/v3_final.pt" \
    --out "${ONNX_OUT}" \
    --fire-tau "${TAU}" --fire-tau-slope 0.025 --fire-tau-min 0.62 \
    --dump-baked-yaml "${OUT_BASE}/baked_scalars_v22_tau${TAG}_aux.yaml" \
    --export-aux --parity-steps 10 2>&1 | tee -a "${OUT_BASE}/train.log"
done

"${PYTHON_BIN}" -u verify/eval_real2sim_diag.py \
  --onnx "${OUT_BASE}/v3_real2sim_v22_ff72_22_cl35_50_tau070_aux.onnx" \
  --robot_cfg configs/robot_config_real2sim_20261220.yaml \
  --train_cfg configs/train_config_real2sim_20261220.yaml \
  --ep-sec 3.0 \
  --out_json "${OUT_BASE}/real2sim_diag.json" 2>&1 | tee -a "${OUT_BASE}/train.log"

echo "[v2.2 Cloud] ALL DONE: ${OUT_BASE}"
