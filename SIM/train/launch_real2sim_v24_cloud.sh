#!/usr/bin/env bash
# Real2Sim v2.4 Cloud GPU Two-Stage Fine-Tune Launcher (AI-TASK-7: P0 + P1 Full Upgrade)
# Grounded in 2026-12-22 field blackboxes (bbx_1112 & bbx_1368) + SOTA RMUC 2025 architecture review:
#   1. Eliminate rotation over-lead bias: v_bullet_nom=24.0 m/s, ff_yaw=50ms, dt_fire=52/67ms
#   2. Asymmetric coming/leaving plate selection (leaving_angle_deg=30.0) + center_lock=[2.6, 4.0]
#   3. Multi-frame KF sudden-jump fast unlock (use_kf_jump_unlock=1) for snappy yaw jumps
#   4. Strengthened dual-height rectangular target sampling (70%, dz_max=11cm) + 2x dz_half loss
#   5. Retains v2.3 oblique IPPE PnP distortion + low dual-plate visibility DR
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SIM_DIR="${REPO_ROOT}/SIM"
PYTHON_BIN="${PYTHON_BIN:-python3}"

DEFAULT_RESUME="${REPO_ROOT}/REAL/model/best/v3_final.pt"
if [ ! -f "${DEFAULT_RESUME}" ]; then
  DEFAULT_RESUME="${REPO_ROOT}/REAL/model/real2sim_v23/v3_final.pt"
fi
RESUME_CKPT="${RESUME_CKPT:-${DEFAULT_RESUME}}"
OUT_BASE="${OUT_DIR:-${SIM_DIR}/runs/real2sim_20261223_v24_cloud}"
OUT_A="${OUT_BASE}/stage_a"
OUT_B="${OUT_BASE}/stage_b"

mkdir -p "${OUT_A}" "${OUT_B}"

VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
echo "[v2.4 Cloud] Detected GPU VRAM: ${VRAM_MB} MiB"

if [ "${VRAM_MB}" -ge 35000 ]; then
  NUM_ENVS=4096
  COLLECT_BATCHES=4
  BATCH_SEQS=512
  CHUNK_LEN=0
  GPU_RESIDENT=1
  ROUNDS_A=6
  EP_A=16
  LR_A=2.2e-4
  ROUNDS_B=2
  EP_B=18
  LR_B=1.2e-4
elif [ "${VRAM_MB}" -ge 20000 ]; then
  # RTX 4090 (24 GB) Deep Overnight Edition (~3.5-4.0h total: 44M Stage A frames + 15M Stage B frames)
  NUM_ENVS=2048
  COLLECT_BATCHES=6
  BATCH_SEQS=256
  CHUNK_LEN=150
  GPU_RESIDENT=0
  ROUNDS_A=12
  EP_A=18
  LR_A=2.0e-4
  ROUNDS_B=4
  EP_B=20
  LR_B=1.0e-4
else
  NUM_ENVS=1024
  COLLECT_BATCHES=4
  BATCH_SEQS=128
  CHUNK_LEN=100
  GPU_RESIDENT=0
  ROUNDS_A=5
  EP_A=14
  LR_A=1.6e-4
  ROUNDS_B=2
  EP_B=14
  LR_B=9.0e-5
fi

echo "[v2.4 Cloud] RESUME_CKPT=${RESUME_CKPT}"
echo "[v2.4 Cloud] OUT_BASE=${OUT_BASE}"

cd "${SIM_DIR}"
export PYTHONPATH="${SIM_DIR}:${PYTHONPATH:-}"

# ==================== STAGE A: Full-Module DAgger ====================
"${PYTHON_BIN}" -u -m train.train_v3 \
  --model_type model_a \
  --robot_cfg configs/robot_config_real2sim_20261220.yaml \
  --train_cfg configs/train_config_real2sim_20261220.yaml \
  --out_dir "${OUT_A}" \
  --resume "${RESUME_CKPT}" \
  --train_modules all \
  --dt_aim_ff_yaw 0.050 --dt_aim_ff_pitch 0.022 \
  --v_bullet_nom 24.0 --slow_w_max 1.2 --hyst_gain 0.12 \
  --beta_lookahead 0.45 --dt_slew 0.10 \
  --center_lock_lo 2.6 --center_lock_hi 4.0 \
  --center_lock_v_deadband 0.75 --center_lock_no_acc 1 \
  --leaving_angle_deg 30.0 --use_kf_jump_unlock 1 \
  --use_fire_delay_track 1 --dt_fire_warm_s 0.052 --dt_fire_cold_s 0.067 --fire_warm_window_s 0.120 \
  --res_max_yaw_rad 0.07 \
  --tau_target_nonspin_hps 12.5 --tau_target_min_spin_hps 5.0 \
  --pitch_min_deg -24.0 --pitch_max_deg 28.0 \
  --fire_tau 0.65 --fire_tau_d0 3.2 --fire_tau_slope 0.025 --fire_tau_min 0.55 --fire_tau_spin_boost 0.01 \
  --sharp_turn_frac 0.50 --mode_switch_frac 0.40 \
  --ego_move_frac 0.50 --spin_move_tgt_frac 0.40 \
  --use_plate_hyst 1 --use_front_gate 1 --use_singer_acc 1 \
  --use_tgt_acc_only 1 --use_replay_phit 1 \
  --use_ball_lead_loss 1 --use_fire_v41 1 \
  --dagger_rounds "${ROUNDS_A}" --epochs_dagger "${EP_A}" \
  --num_envs "${NUM_ENVS}" --collect_batches "${COLLECT_BATCHES}" --seq_len 300 --k_mc_fire 32 \
  --batch_seqs "${BATCH_SEQS}" --chunk_len "${CHUNK_LEN}" \
  --lr "${LR_A}" --lr_round_decay 0.85 --weight_decay 3.0e-4 --ema_decay 0.993 \
  --aim_noise 0.025 --aim_noise_final 0.003 \
  --oracle_mix 0.12 --oracle_mix_final 0.0 \
  --keep_old_frac 0.30 \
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
  --dt_aim_ff_yaw 0.050 --dt_aim_ff_pitch 0.022 \
  --v_bullet_nom 24.0 --slow_w_max 1.2 --hyst_gain 0.12 \
  --beta_lookahead 0.45 --dt_slew 0.10 \
  --center_lock_lo 2.6 --center_lock_hi 4.0 \
  --center_lock_v_deadband 0.75 --center_lock_no_acc 1 \
  --leaving_angle_deg 30.0 --use_kf_jump_unlock 1 \
  --use_fire_delay_track 1 --dt_fire_warm_s 0.052 --dt_fire_cold_s 0.067 --fire_warm_window_s 0.120 \
  --res_max_yaw_rad 0.07 \
  --tau_target_nonspin_hps 12.5 --tau_target_min_spin_hps 5.0 \
  --pitch_min_deg -24.0 --pitch_max_deg 28.0 \
  --fire_tau 0.65 --fire_tau_d0 3.2 --fire_tau_slope 0.025 --fire_tau_min 0.55 --fire_tau_spin_boost 0.01 \
  --sharp_turn_frac 0.50 --mode_switch_frac 0.40 \
  --ego_move_frac 0.50 --spin_move_tgt_frac 0.40 \
  --use_plate_hyst 1 --use_front_gate 1 --use_singer_acc 1 \
  --use_tgt_acc_only 1 --use_replay_phit 1 \
  --use_ball_lead_loss 1 --use_fire_v41 1 \
  --dagger_rounds "${ROUNDS_B}" --epochs_dagger "${EP_B}" \
  --num_envs "${NUM_ENVS}" --collect_batches "${COLLECT_BATCHES}" --seq_len 300 --k_mc_fire 40 \
  --batch_seqs "${BATCH_SEQS}" --chunk_len "${CHUNK_LEN}" \
  --lr "${LR_B}" --lr_round_decay 0.75 --weight_decay 2.0e-4 --ema_decay 0.993 \
  --aim_noise 0.0 --oracle_mix 0.0 --keep_old_frac 0.0 \
  --use_bf16 1 --gpu_resident "${GPU_RESIDENT}" --precompute_causal 1 \
  --seed 1024 --device cuda 2>&1 | tee -a "${OUT_BASE}/train.log"

# ==================== Export Deployment ONNX + 1kHz Diagnostics ====================
for TAU in 0.60 0.65 0.70 0.75; do
  TAG="${TAU/./}"
  ONNX_OUT="${OUT_BASE}/v3_real2sim_v24_ff50_22_cl26_40_lv30_tau${TAG}_aux.onnx"
  "${PYTHON_BIN}" -u -m train.export_v3_onnx_cli \
    --ckpt "${OUT_B}/v3_final.pt" \
    --out "${ONNX_OUT}" \
    --fire-tau "${TAU}" --fire-tau-slope 0.025 --fire-tau-min 0.55 \
    --ff-yaw-ms 50.0 --ff-pitch-ms 22.0 --v-bullet-nom 24.0 \
    --center-lock-lo 2.6 --center-lock-hi 4.0 \
    --center-lock-v-deadband 0.75 --center-lock-no-acc \
    --leaving-angle-deg 30.0 --use-kf-jump-unlock \
    --dt-fire-warm-ms 52.0 --dt-fire-cold-ms 67.0 --fire-warm-window-ms 120.0 \
    --dump-baked-yaml "${OUT_BASE}/baked_scalars_v24_tau${TAG}_aux.yaml" \
    --export-aux --parity-steps 10 2>&1 | tee -a "${OUT_BASE}/train.log"
done

"${PYTHON_BIN}" -u verify/eval_real2sim_diag.py \
  --onnx "${OUT_BASE}/v3_real2sim_v24_ff50_22_cl26_40_lv30_tau065_aux.onnx" \
  --robot_cfg configs/robot_config_real2sim_20261220.yaml \
  --train_cfg configs/train_config_real2sim_20261220.yaml \
  --ep-sec 3.0 \
  --out_json "${OUT_BASE}/real2sim_diag.json" 2>&1 | tee -a "${OUT_BASE}/train.log"

echo "[v2.4 Cloud] ALL DONE! Artifacts in ${OUT_BASE}"
