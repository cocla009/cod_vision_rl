# 仿真交接与当前断点

最后更新：2026-12-14（CST）  
当前主线：**0–5m 精度**。Sim2Real / P1 实机协议已暂停，不执行；未部署任何新模型。

## 1. 当前状态（一句话）

**Model A v3.3（云端 L40 12k-traj DAgger + 陀螺仪补偿视觉速度差分 `flat_h=520` + 距离自适应 $\tau(\hat d)$ + 急转/难例加权）已通过 Stage5 `0.5–5.0m` (3×3)、Stage5 `5.0–8.0m` (3×2)、MuJoCo `20 ep/cell`（配对 vs `v3.2` & `v2s2`）与固定种子 C-13 Demo 复测全部验收，升级锁定为最新仿真基线（ADR-019）**；`v3.2`、`v2s2` 与 `1175` fallback 原封保留只读不动；**P1 实机协议保持暂停，未部署、未上实机**。

## 2. 最新锁定仿真方案：Model A v3.3（`runs/v3_model_a_v33/v3_final.onnx`）

### 结构（在 `V3_ALGORITHM_DESIGN_SPEC.md` v1.2 上按 `V32_DEMO_DIAGNOSIS_AND_V33_PROPOSAL.md` 升级）

- **100% 合法 Sim2Real 78 维 tri-plate 输入 + 陀螺仪补偿视觉速度差分**：零世界绝对 Yaw；IMU `g_body` 构造 $\mathcal{L}(t)$ 与 21 维水平几何预特征；`compute_vis_diff_sequence` 将 8 维视觉缓存并入 `h_in/h_out`（`flat_hidden = 520`），每步以 $R_z(-\text{gyro}_{z,\mathcal{L}}\cdot 0.01)$ 旋转消除自车旋转/甩枪污染（静态误差 `0.0000 m/s`）；
- **原生 2 层残差 GRU-256 + 19 维连续 4 板状态头 + 奇偶一致 $C_4$ 损失**：含视觉 Plate 1 锚点有界修正、`p_c_free` 丢帧推算、三阶正弦变速 $(\omega, \dot\omega, \ddot\omega)$、高加速度 `2.5×` 难例加权及相邻帧 $\omega$ 动力学一致性损失；
- **ONNX 内置可微 3D 四板弹道层**（$\beta = 0.25, \delta t_{\text{slew}} = 0.03\text{ s}$）+ **全运动量平滑门控有界残差头** + **距离自适应校准 `P(hit)` 开火头**（零重训扫描锁定 `tau_near=0.68, d0=4.2, slope=0.120, tau_min=0.24`）；
- **训练流水线**：云端 NVIDIA L40 `12,288` 条/轮 × 300 步 × 4 轮（Round 0 + 3 轮闭环 DAgger，约 `1,475 万`帧，`75% 0.5–5.0m + 25% 5.0–8.0m`、`40%` 密集 180° 急转课程）。

### 核心指标对比

Stage5 `0.5–5.0 m`（3 seeds × 3 episodes）与 `5.0–8.0 m`（3 seeds × 2 episodes）：

| 指标 | **Model A v3.3 (`ADR-019`)** | Model A v3.2 (`ADR-018`) | v2s2（前基线） | 1175（fallback） |
| --- | ---: | ---: | ---: | ---: |
| `0.5–5.0m` AllHit | **87.94%**（+4.19pp vs v3.2） | 83.75% | 56.18% | 49.62% |
| `0.5–5.0m` SpinOnly | **83.78%**（+10.98pp） | 72.80% | 43.31% | 34.74% |
| `0.5–5.0m` SpinMove | **73.30%**（+4.46pp） | 68.84% | 35.33% | 30.53% |
| `0.5–5.0m` NonSpHPS（≥14.43） | **16.07/s** ✅ | 15.02/s ✅ | 14.43/s | — |
| `0.5–5.0m` MinSpHPS（>3.0） | **6.15/s** ✅ | 4.50/s ✅ | 6.36/s | — |
| `0.5–5.0m` AllHPS / Err | **12.02/s / 3.48°** | 10.61/s / 4.08° | 11.08/s / 3.77° | 9.79/s / 4.10° |
| `5.0–8.0m` AllHit / AllHPS / MinSpHPS | **70.77% / 9.91/s / 4.53/s** | — | — | — |

MuJoCo 独立 1000 Hz 物理 `20 episodes/cell`（`0.8–7.5 m`，配对同种子）：

| 指标 | **Model A v3.3** | vs `v3.2`（78.76%） | vs `v2s2`（57.45%） |
| --- | ---: | ---: | ---: |
| 16 单元平均 Hit | **80.92%** | **+2.16pp（t=1.50）** ✅ | **+23.48pp（t=8.52）** ✅ |
| target Spin/SpinMove（8 单元） | — | +0.06pp（t=0.02） | **+31.92pp（t=17.50）** ✅ |
| target=Static 80-ep 主口径（95%L > -1.5pp） | — | **+7.50pp（95%L +3.82pp）** ✅ | **+10.54pp（95%L +7.01pp）** ✅ |
| target=Static 4-cell 副口径 | — | **+3.76pp（95%L -0.35pp）** ✅ | **+10.72pp（95%L -1.05pp）** ✅ |
| NonSpHPS / MinSpHPS / 安全红线 | **16.80/s / 5.83/s**；MaxHz 20.0；Pitch `[-9.5°, +29.8°]` | 全部 PASS ✅ | 全部 PASS ✅ |

### 产物

| 文件 | 说明 | SHA-256 |
| --- | --- | --- |
| `runs/v3_model_a_v33/v3_final.onnx` | **最新锁定 78 维 ONNX（单文件 4.83MB，`h_dim=520`，自适应 $\tau$ 已烘焙）** | `4637a14007a15f2fdbb51b32db73f8bebdbf4f713c7b3fc4935192e74098943c` |
| `runs/v3_model_a_v33/v3_final.pt` | V3.3 PyTorch 权重（支持零重训重导任意 $\tau(\hat d)$ 曲线 ONNX） | — |
| `runs/v3_model_a_v32/v3_final.onnx` | 上一代锁定 78 维 ONNX（归档保留，只读，`h_dim=512`） | `5055786bfe3b5c46116c8c42e54612c610da404df016c314701a7879e693ffaa` |
| `runs/l40s_v8_exp013/lead_head_v2s2.onnx` | 早期锁定 78 维 ONNX（归档保留，只读） | `d4b5f60ed740e3a06f6147c660607bc95d8cbbc51c2e88ff853da632f5e90ae8` |
| `runs/l40s_v8_exp006/1175_top3pad.onnx` | 1175 fallback，78 维填充（只读，禁止部署） | `eb18475420e16029514357037e95839b908bf3079c0621bb6345c27518179e12` |

- V3.3 ONNX 10 步循环数值一致：`max_abs_diff = 1.94e-06`（`< 1e-5`）；单线程 CPU ONNXRuntime 空载实测耗时 **`0.344 ms`**（P95 `0.373 ms`、P99 `0.395 ms < 0.5 ms`）；
- C++ `deploy_cpp/src/rl_policy.cpp` 动态读取 ONNX `h_in` 维度（无缝兼容 128/256/512/520 维模型）；真实 OpenVINO 加载与 M9 Pro 实测延迟仍待实机阶段验证；
- `tests/test_pipeline.py` PASS；`tests/test_v3_pipeline.py` PASS；`cmake --build deploy_cpp/build -j4` PASS；
- **未部署、未上实机**；1175 仅 fallback；P1 实机协议暂停。

## 3. 关键决策与红线

- **0–5m 是硬指标**；5m 以外非硬性（ADR-016）。不要再为 5.5–8m/8m+ 增加训练权重。
- 安全红线：严格 `<=20 Hz` 火控、Option A 俯仰硬/软限位、每发 24–25 m/s 随机弹速、Actor 仅真实可观测输入、100% 合法 Sim2Real。
- 1175 仅 fallback，禁止部署；未通过实机安全验证前不部署任何模型。
- 专用 lead head 使用训练期 privileged label 是合法的；推理输入不含真实状态，只含可观测 obs + estimator 预测。
- 0–5m 验收统一用 Stage5 3 seeds × 3 episodes + MuJoCo 20 episodes/cell；不再无限增加 MuJoCo episodes。
- **不要再尝试**：
  - Top-3 raw 直接喂 actor；
  - 解析“目标中心 lead”；
  - 手工板感知 lead v1；
  - estimator-only；
  - 硬 Gate4 / Soft gate 作为主方案；
  - 只训 actor_head 的微调（EXP-014b 已失败：Hit 56.8→55.5→54.9→49.0%）。
- **长训练暂停**：不启动 1000–1600 iter 盲目长 PPO。若继续提升，优先 DAgger 重采 + lead head 重训 / 板相位建模，而不是只训 actor_head。

## 4. 关键代码与接口

- `train/networks.py`
  - `lead_head`、`lead_features`、`actor_step_features`、`actor_sequence`、`evaluate_sequence`；
  - 标志：`lead_head_residual`、`lead_head_use_gate`、`lead_head_static_atten_lo/hi`；
  - `ONNXDeployActor(use_lead_head=...)`。
- `train/train_lead.py`：lead head 监督训练；`--residual --no_gate --reset_lead_head --cell_weights uniform --noise_est --noise_plate --static_penalty --huber_delta`。
- `train/train.py`：PPO；`--use_lead_head`、`--freeze_backbone`、`--legacy_obs60`；`--force_stage 4` 为 0-indexed Stage5。
- `train/ppo.py`：`freeze_backbone` 跳过 est/normalizer；`use_lead_head` 传入 `evaluate_sequence`，保证 rollout/更新一致。
- `verify/eval_deterministic.py`：`--dist_range 0.5 5.0`、`--use_lead_head`（仅 .pt）、诊断 `WHitRate/LeadErr`；ONNX 已烘焙 lead head，**不要对 ONNX 加 `--use_lead_head`**。
- `train/convert_60_to_78.py`：60→78 填充；保留 lead head 首层扩容和 residual/gate 标志。
- `sim/curriculum.py` / `sim/target_arena.py` / `sim/auto_aim_env.py`：Stage5 cell weights、0–5m 距离、诊断计数 `ep_shots_would_hit`。
- `deploy_cpp/tools/replay_log.py`：78 维 `.rlaim` 格式 `<Iqf78f3f15fffBB`，410 B/条。

## 5. 常用命令

```bash
cd /home/cocla009/workspace/RL_aim

# G0
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_pipeline.py
cmake --build deploy_cpp/build -j4

# v2s2 0.5–5m（ONNX，lead head + 静态衰减已烘焙）
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m verify.eval_deterministic \
  --model runs/l40s_v8_exp013/lead_head_v2s2.onnx \
  --episodes 3 --seed 1234 --dist_range 0.5 5.0 \
  --out_json /tmp/v2s2_eval.json

# MuJoCo 20ep
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m verify.sim2sim_mujoco \
  --model runs/l40s_v8_exp013/lead_head_v2s2.onnx \
  --episodes_per_cell 20

# .rlaim 78 维回放
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python deploy_cpp/tools/replay_log.py flight_log.rlaim
```

## 6. 已排雷（不要重复）

- **不要**在 `estimator_loss_coef=0` 时只冻结 lead head、却不冻结 GRU/obs_embed/normalizer：表征会漂移。
- **不要**在 actor 训练时只让 rollout 走 lead head，而 `evaluate_sequence` 不走 lead head：old/new log-prob 不一致（曾出现 KL=3.2）。
- **不要**用 60 维 C++ 部署 v2s2；v2s2 依赖真实 Top-3，必须 78 维。
- **不要**对 ONNX 模型加 `--use_lead_head`；该参数只用于 `.pt`。
- **不要**用 `--oracle_lead` / 解析中心 lead / 手工板感知作为部署方案；它们仅是诊断。
- **不要**把 20ep 单次 MuJoCo 的静态/整体小差异当成噪声或显著性结论；需按 target 子集/配对统计看。

## 7. TODO / 下一步

- [x] v2s2 锁定：Stage5 3×3 + MuJoCo 20ep 已验收；
- [x] EXP-014b 已停止并回退 v2s2；
- [ ] 归档/最终验收报告（可选）：v2s2 指标、产物哈希、C++ parity、未部署状态；
- [ ] 若继续提升精度：DAgger 重采 v2s2 策略数据 → 重训 lead head；或板相位/最佳板建模；
- [ ] 若未来上实机：先完成 P1 安全前置/相机标定/OpenVINO 真实推理；P1 协议 `project/agent/real/P1_REAL_TEST_PROTOCOL.md` 目前暂停，不执行；
- [ ] 统一 78 维部署契约，删除 60 维路径（1175 fallback 使用 `1175_top3pad.onnx`）。

## 8. 历史归档

- B-1A/F v9 审计、Confirmation 协议、信任边界：`archive/` 与 `runs/l40s_v7/audit/post_f_pending/`；不再作为当前主线。
- 旧长距离/Top-K 计划、Gate4/Ungated 评审、长训练评审：`archive/`；当前只保留 0–5m 主指标。
- 早期实验完整记录：`archive/EXPERIMENTS_FULL_2026-12-14.md`；当前摘要 `EXPERIMENTS.md`，最终方案为 EXP-013 v2s2，EXP-014b 为失败记录。
