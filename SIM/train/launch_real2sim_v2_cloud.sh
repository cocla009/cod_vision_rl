#!/usr/bin/env bash
# Real2Sim v2.1 Cloud GPU Large-Scale Training Launcher
# Optimal working point verified by closed-loop sweep:
#   dt_aim_ff_yaw=65ms, dt_aim_ff_pitch=22ms, center_lock=[4.5, 6.0] rad/s, v_bullet_nom=23.5 m/s
# Auto-scales batch size / num_envs / gpu_resident by detected CUDA VRAM.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SIM_DIR="${REPO_ROOT}/SIM"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RESUME_CKPT="${RESUME_CKPT:-${REPO_ROOT}/REAL/model/v4_model_a_v41_fix/v3_final.pt}"
OUT_DIR="${OUT_DIR:-${SIM_DIR}/runs/real2sim_20261220_v21_cloud}"

mkdir -p "${OUT_DIR}"

VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
echo "[Cloud Launch] Detected GPU VRAM: ${VRAM_MB} MiB"

if [ "${VRAM_MB}" -ge 35000 ]; then
  # A100-40G / A100-80G / H100 / H20: ~4,915万帧 (10 rounds x 16,384 trajs x 300 steps)
  NUM_ENVS=4096
  COLLECT_BATCHES=4
  BATCH_SEQS=512
  CHUNK_LEN=0
  GPU_RESIDENT=1
  DAGGER_ROUNDS=10
  EPOCHS_DAGGER=18
  LR=4.0e-4
elif [ "${VRAM_MB}" -ge 20000 ]; then
  # RTX 4090 / 3090 / L4 / A10 (24 GB): ~2,458万帧 (10 rounds x 8,192 trajs x 300 steps)
  NUM_ENVS=2048
  COLLECT_BATCHES=4
  BATCH_SEQS=256
  CHUNK_LEN=150
  GPU_RESIDENT=0
  DAGGER_ROUNDS=10
  EPOCHS_DAGGER=16
  LR=3.0e-4
else
  # 12-16 GB GPU (4070Ti / T4 / L4-16G): ~1,475万帧 (8 rounds x 6,144 trajs x 300 steps)
  NUM_ENVS=1024
  COLLECT_BATCHES=6
  BATCH_SEQS=128
  CHUNK_LEN=100
  GPU_RESIDENT=0
  DAGGER_ROUNDS=8
  EPOCHS_DAGGER=15
  LR=2.5e-4
fi

echo "[Cloud Launch] NUM_ENVS=${NUM_ENVS} COLLECT_BATCHES=${COLLECT_BATCHES} BATCH_SEQS=${BATCH_SEQS} CHUNK_LEN=${CHUNK_LEN} GPU_RES=${GPU_RESIDENT} ROUNDS=${DAGGER_ROUNDS} EP=${EPOCHS_DAGGER} LR=${LR}"
echo "[Cloud Launch] RESUME_CKPT=${RESUME_CKPT}"
echo "[Cloud Launch] OUT_DIR=${OUT_DIR}"

cd "${SIM_DIR}"
export PYTHONPATH="${SIM_DIR}:${PYTHONPATH:-}"
"${PYTHON_BIN}" -u -m train.train_v3 \
  --model_type model_a \
  --robot_cfg configs/robot_config_real2sim_20261220.yaml \
  --train_cfg configs/train_config_real2sim_20261220.yaml \
  --out_dir "${OUT_DIR}" \
  --resume "${RESUME_CKPT}" \
  --train_modules all \
  --dt_aim_ff_yaw 0.065 --dt_aim_ff_pitch 0.022 \
  --v_bullet_nom 23.5 --slow_w_max 1.2 --hyst_gain 0.12 \
  --beta_lookahead 0.45 --dt_slew 0.10 \
  --center_lock_lo 4.5 --center_lock_hi 6.0 \
  --res_max_yaw_rad 0.07 \
  --tau_target_nonspin_hps 12.5 --tau_target_min_spin_hps 5.0 \
  --pitch_min_deg -24.0 --pitch_max_deg 28.0 \
  --fire_tau 0.65 --fire_tau_d0 3.2 --fire_tau_slope 0.06 --fire_tau_min 0.50 --fire_tau_spin_boost 0.01 \
  --sharp_turn_frac 0.45 --mode_switch_frac 0.35 \
  --ego_move_frac 0.50 --spin_move_tgt_frac 0.40 \
  --use_plate_hyst 1 --use_front_gate 1 --use_singer_acc 1 \
  --use_tgt_acc_only 1 --use_replay_phit 1 \
  --use_ball_lead_loss 1 --use_fire_v41 1 \
  --dagger_rounds "${DAGGER_ROUNDS}" --epochs_dagger "${EPOCHS_DAGGER}" \
  --num_envs "${NUM_ENVS}" --collect_batches "${COLLECT_BATCHES}" --seq_len 300 --k_mc_fire 16 \
  --batch_seqs "${BATCH_SEQS}" --chunk_len "${CHUNK_LEN}" \
  --lr "${LR}" --lr_round_decay 0.80 --weight_decay 3.0e-4 --ema_decay 0.992 \
  --aim_noise 0.03 --oracle_mix 0.15 \
  --use_bf16 1 --gpu_resident "${GPU_RESIDENT}" --precompute_causal 1 \
  --seed 42 --device cuda 2>&1 | tee "${OUT_DIR}/train.log"

# Export deployment-ready ONNX with aux_ff [1,4] + baked_scalars YAML
ONNX_OUT="${OUT_DIR}/v3_real2sim_v21_ff65_22_cl45_60_aux.onnx"
"${PYTHON_BIN}" -u -m train.export_v3_onnx_cli \
  --ckpt "${OUT_DIR}/v3_final.pt" \
  --out "${ONNX_OUT}" \
  --dump-baked-yaml "${OUT_DIR}/baked_scalars_v21_ff65_22_cl45_60_aux.yaml" \
  --export-aux --parity-steps 10 2>&1 | tee -a "${OUT_DIR}/train.log"

# Run 1 kHz Real2Sim closed-loop spectral/lag/chatter diagnostic on exported ONNX
"${PYTHON_BIN}" -u verify/eval_real2sim_diag.py \
  --onnx "${ONNX_OUT}" \
  --robot_cfg configs/robot_config_real2sim_20261220.yaml \
  --train_cfg configs/train_config_real2sim_20261220.yaml \
  --ep-sec 3.0 \
  --out_json "${OUT_DIR}/real2sim_diag.json" 2>&1 | tee -a "${OUT_DIR}/train.log"

echo "[Cloud Launch] ALL DONE: ${OUT_DIR}"
