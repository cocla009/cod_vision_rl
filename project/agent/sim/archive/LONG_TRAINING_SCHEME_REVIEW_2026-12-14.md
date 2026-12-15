# 长训练前方案评审包：v2s2（2026-12-14）

> 目的：在启动长训练前，把当前锁定方案 v2s2 的**全部细节、数据、训练/评估协议、产物、风险和待决问题**交给另一位 AI/工程师判断。
> **没有上实机、没有部署新模型；1175 仍是 fallback。**

---

## 0. 结论摘要与请求评审的问题

### 当前锁定方案

**v2s2 = soup α=0.75（60→78 维填充 actor）+ 残差 plate-aware lead head + 0.2–0.8 rad/s 静态残差衰减。**

- Stage5 0.5–5m 3 seeds × 3 episodes：Hit **56.20%**、SpinOnly **43.33%**、SpinMove **35.33%**、HPS **11.10**、Err **3.77°**；
- MuJoCo 20ep：平均 **57.44%** vs 1175 **54.84%**（**+2.60pp**，16 单元配对 **t=4.33**）；
- 静态子集：+0.23pp（t=0.51，非劣）；
- target Spin/SpinMove 子集：+3.41pp（t=3.50）。
- v2s2 ONNX：`runs/l40s_v8_exp013/lead_head_v2s2.onnx`（78 维）。

### 请求评审的核心问题

1. 以 Stage5 56.20/35.33/3.77 + MuJoCo +2.60pp（t=4.33）为依据，是否可以**锁定 v2s2 并启动长训练**？SpinMove 35.33 略低于 36 的目标，是否必须先补？
2. 0.2–0.8 rad/s 的静态残差衰减是否可接受？它把 Stage5 Hit 从 v2 的 57.90% 拉到 56.20%，但换回了 MuJoCo 静态（v2 Static×Static 91.5→94.7、Spin×Static 90.3→96.3）。是否存在更好的静态稳定方案？
3. EXP-014 actor 低 LR 微调（3e-5，lead head 固定，estimator_loss_coef=0）是否安全？PPO 仍会更新 GRU/obs_embed，lead head 输入分布会漂移；是否应冻结 GRU/obs_embed/estimator，只训 actor_head？
4. 长训练应该：
   - 保持 lead head 固定，只训 actor；还是
   - 解冻 lead head 联合训练；还是
   - 长训练后做 DAgger 重采再训 lead head？
5. 长训练 800–1200 iter、32768 envs、LR 3e-5 是否合理？是否需要课程/LR schedule/更长时间？
6. 当前评估（Stage5 3×3 + MuJoCo 20ep 单次）是否足够支撑“锁定”？是否需要多种子 MuJoCo 或 held-out 场景？
7. 78 维真实 Top-3 + C++ 78 契约是否可长期维护？是否应统一到 78、删除 60 fallback？

---

## 1. 目标与红线

- **硬性精度范围：0–5m**；5m 以外非硬性。
- 最终目标：实机精度超过现有自瞄基线，并完成合法 Sim2Real。
- 安全红线：
  - 20 Hz 火控硬上限（最小 50 ms）；
  - Option A 俯仰硬限位 `[-10°, +45°]`、软限位 `[-9.5°, +40°]`；
  - 每发弹速 `[24,25] m/s` 随机，仅可观测上一发 `v_prev`；
  - Actor 仅使用真实可观测传感器；
  - 1175 仅 fallback；未通过实机安全验证前不部署。

---

## 2. v2s2 方案全貌

### 2.1 基座 actor

- soup α=0.75：1175 与 EXP-005 权重线性插值（α=0.75），60 维 Top-2 actor；
- 转为 78 维 tri-plate：actor/estimator 的 plate3 输入列置零，其余权重按新布局搬移；
- 78 维填充版与 60 维 action/est/hidden 最大差 **0.0**；
- actor/GRU/estimator/normalizer 在 lead head 训练期间全部冻结。

### 2.2 Lead head v2

- 输入：`obs_n(78) + GRU feat(128) + est_pred[:13] + 可见板特征(21)` = **240 维**；
- 可见板特征：3 个槽位的 pnp 位置(3)、rot6d 前 3 维 normal(3)、valid(1) = 7×3；
- 结构：MLP `[256,128]` → 2 维；
- **残差输出**：`final_lead = est_pred[13:15] + head`；
- 最后一层零初始化：训练开始时 residual=0，等价于 estimator lead；
- **无硬 gate**；
- 训练：
  - 数据：0.5–5m Stage5，4×4 cell **uniform** 采样，983,040 samples（8192 envs × 120 steps）；
  - 标签：仿真真实 lead `est_target[13:15]`（训练期 privileged label，部署不可见）；
  - 输入噪声：`est_pred[:13]` σ=0.05，显式板特征 σ=0.02；
  - Loss：Huber β=0.1；
  - 静态惩罚：`|ω|<2 rad/s` 时 residual L2，系数 1.0；
  - 40 epochs，lr 3e-4，batch 8192。
- val lead RMSE：baseline **3.639/1.254°** → v2 **3.387/1.173°**。

### 2.3 静态残差衰减（v2s2）

- 推理时：
  ```text
  spin = |est_pred[6]| * 12       # rad/s
  atten = clamp((spin - 0.2) / (0.8 - 0.2), 0, 1)
  final_lead = est_pred[13:15] + atten * head
  ```
- 作用：
  - 真静态目标（spin≈0）residual 归零，回到 estimator lead；
  - 动态目标（spin>0.8）完整使用 lead head；
  - 没有任何硬切换/两套模型切换。
- 为什么需要：
  - v2 无衰减在 MuJoCo 20ep 整体 56.68%（+1.84pp），但静态回退：Static×Static 91.5 vs 94.7、Spin×Static 90.3 vs 95.2；
  - v2s2 把静态拉回 94.7/96.3/72.9，同时保持动态增益。

---

## 3. 评估结果

### 3.1 Stage5 0.5–5m，3 seeds × 3 episodes

| 模型 | Hit | SpinOnly | SpinMove | HPS | Err | score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1175 | 49.62% | 34.74% | 30.53% | 9.79 | 4.10° | 65.02 |
| soup α=0.75 | 50.06% | 37.24% | 31.32% | 9.88 | 4.02° | 66.86 |
| v1 ungated | 53.54% | 39.02% | 33.26% | 10.55 | 4.64° | 69.49 |
| Gate4 | 51.22% | 38.47% | 32.93% | 10.07 | 4.44° | 67.01 |
| v2（无衰减） | **57.90%** | 41.47% | 35.37% | **11.43** | 4.02° | **79.81** |
| **v2s2（锁定）** | **56.20%** | **43.33%** | 35.33% | 11.10 | **3.77°** | 79.18 |

v2s2 每 seed：

| seed | Hit | SpinOnly | SpinMove | HPS | Err |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1234 | 55.5% | 44.0% | 34.1% | 11.0 | 3.79° |
| 5678 | 57.4% | 43.5% | 37.2% | 11.3 | 4.03° |
| 9012 | 55.7% | 42.5% | 34.7% | 11.0 | 3.48° |
| **均值** | **56.20%** | **43.33%** | **35.33%** | **11.10** | **3.77°** |

对比：

- vs soup：Hit **+6.14pp**、SpinOnly +6.09pp、SpinMove +4.01pp、HPS +1.22、Err -0.25°；
- vs 1175：Hit **+6.58pp**、SpinOnly +8.59pp、SpinMove +4.80pp、HPS +1.31、Err -0.33°；
- vs v1 ungated：Hit +2.66pp、SpinOnly +4.31pp、SpinMove +2.07pp、HPS +0.55、Err -0.87°。

### 3.2 MuJoCo 20 episodes/cell（v2s2 vs 1175）

| 单元 | 1175 | v2s2 | Δ |
| --- | ---: | ---: | ---: |
| Static × Static | 94.7% | 94.7% | 0.0 |
| Static × Spin | 35.7% | 42.0% | +6.3 |
| Static × Move | 73.9% | 77.2% | +3.3 |
| Static × SpinMove | 35.4% | 38.7% | +3.3 |
| Spin × Static | 95.2% | 96.3% | +1.1 |
| Spin × Spin | 48.2% | 54.2% | +6.0 |
| Spin × Move | 74.7% | 78.8% | +4.1 |
| Spin × SpinMove | 34.5% | 39.8% | +5.3 |
| Move × Static | 64.0% | 64.7% | +0.7 |
| Move × Spin | 29.5% | 34.7% | +5.2 |
| Move × Move | 54.0% | 57.0% | +3.0 |
| Move × SpinMove | 32.9% | 33.4% | +0.5 |
| SpinMove × Static | 73.8% | 72.9% | -0.9 |
| SpinMove × Spin | 39.6% | 41.4% | +1.8 |
| SpinMove × Move | 59.1% | 62.1% | +3.0 |
| SpinMove × SpinMove | 32.3% | 31.2% | -1.1 |
| **平均** | **54.84%** | **57.44%** | **+2.60** |

配对统计（16 单元）：

- 全部：+2.60pp，sd 2.40，se 0.60，**t=4.33**；
- target static（4 单元）：+0.23pp，sd 0.88，se 0.44，**t=0.51**（非劣）；
- target Spin/SpinMove（8 单元）：+3.41pp，sd 2.76，se 0.98，**t=3.50**；
- target Static/Move（8 单元）：+1.79pp，sd 1.80，se 0.64，t=2.81。

**静态基本盘守住（+0.23pp）；动态显著提升；整体显著。**

### 3.3 其他候选（背景）

| 模型 | Stage5 Hit | MuJoCo 20ep |
| --- | ---: | ---: |
| 1175 | 49.62% | 54.84% |
| Gate4 | 51.22% | 55.76% |
| v2（无衰减） | 57.90% | 56.68% |
| **v2s2** | **56.20%** | **57.44%** |

v2（无衰减）整体 MuJoCo 也有 +1.84pp，但静态回退 3–5pp；v2s2 用窄静态衰减换回静态，整体反而更高。

---

## 4. 诊断依据

- **WHitRate ≈ HitRate**：开火时“无散布应命中”比例与实际 Hit 逐单元差 0–1pp，散布/火控不是主瓶颈。
- **LeadErr**：最差单元 2.8–2.9°，静态 0.7°。
- **Oracle lead**：真实 lead 注入后 0–5m Hit **69.6%**、SpinMove 50.0%，说明 lead 仍有约 13pp 空间。
- v2s2 已把 LeadErr 降低一部分（lead RMSE 3.639→3.387 yaw，1.254→1.173 pitch），但离 oracle 仍远。

---

## 5. 已失败/被淘汰的方案

| 方案 | 结果 | 原因 |
| --- | --- | --- |
| Top-3 raw 78 维直接喂 actor | 0–5m Hit 48.25%（3×2） | RL 探索效率差，只 SpinOnly 略好 |
| 难例 cell 加权 | 49.57%（+0.29pp） | 单元互有胜负 |
| estimator-only | LeadErr 未降，Err 5.17° | 同分布监督不足 |
| 解析中心 lead | 32.8%（预测）/39.9%（真实状态） | 忽略最佳板/相位 |
| 手工板感知 lead v1 | 29.2% | 板相位/坐标不可靠 |
| v1 ungated lead head | Stage5 53.54%，MuJoCo 53.64% | 静态 MuJoCo 回退 |
| Gate4 硬门控 | Stage5 51.22%，MuJoCo 55.76% | 静态稳但 Stage5 Hit 低 |
| Soft gate 3–5 rad/s | 50.4%（seed1234 3ep） | 线性混合两头不靠 |
| v2 无衰减 | Stage5 57.90%，MuJoCo 56.68% | 静态回退 3–5pp |
| **v2s2 窄静态衰减** | **Stage5 56.20%，MuJoCo 57.44%** | **锁定候选** |

---

## 6. 产物与部署状态

| 文件 | SHA-256 |
| --- | --- |
| `runs/l40s_v8_exp013/lead_head_v2.pt` | `2a63bc98f71e2d94852329cb8ccec9ef5d8f8ffac56b2833239bacecc135435a` |
| `runs/l40s_v8_exp013/lead_head_v2s2.onnx` | `d4b5f60ed740e3a06f6147c660607bc95d8cbbc51c2e88ff853da632f5e90ae8` |
| `runs/l40s_v7/actor_policy_platefix1175.onnx` | `44738d37eaed0cb9a6f613cddb1fbc89dfb3f2f64403307d9c91a6b96963dc44` |
| `runs/l40s_v8_exp006/soup_a0.75.onnx` | `dea8597016f01e57c2fdfd6b9cf1ec31cf7f4342290cf9e1585f8cfd7ce0566c` |

- v2s2 ONNX 为 **78 维输入**，与当前 C++ `kActorObsDim=78` 一致；
- ONNX 导出 parity：`max_abs_diff=1.07e-06`；
- `tests/test_pipeline.py` PASS；`cmake --build deploy_cpp/build -j4` PASS；
- v2s2 使用真实 Top-3 板特征，**没有 60 维等价版本**；60 维 fallback 仅 1175_top3pad 等。
- 未部署；1175 仍 fallback。

---

## 7. 长训练计划（待评审）

### 7.1 当前进行中：EXP-014 actor 低 LR

- 配置：`configs/train_config_exp014.yaml`；
- v2s2 lead head 固定；
- actor PPO lr **3e-5**；
- `estimator_loss_coef=0`；
- Stage5 0.5–5m、uniform 4×4 cell；
- 100 iter、32768 envs；
- 每 25 iter 0.5–5m Eval；
- tmux `rl_aim_exp014`。

### 7.2 长训练（若 EXP-014 稳定）

- 从 EXP-014 best 继续；
- 800–1200 iter、32768 envs；
- lead head 固定，actor/GRU 继续低 LR；
- 每 25 iter Eval；保留 best；
- 预计 3–6 小时；
- 停止规则：
  - 连续 2 次 Eval Hit 下降或 Err 上升；
  - 任一静态单元比 1175 低超过 1.5pp；
  - fallback/NaN/限位异常。
- 长训练后：
  - Stage5 3 seeds × 3 ep；
  - MuJoCo 20ep；
  - ONNX parity/C++ build；
  - 若 lead head 输入分布漂移，做 DAgger 重采 + lead head 重训（不直接联合训练）。

### 7.3 如果 EXP-014 退化

- 停止 actor 微调；
- 以 **v2s2 frozen actor** 为最终方案；
- 不再加实验，进入最终验收。

---

## 8. 风险与未决问题（请评审 AI 排序）

1. **v2s2 是否已经足够锁定？** Stage5 SpinMove 35.33 <36；MuJoCo 57.44 <58 目标；但整体 +2.60pp、t=4.33、静态非劣。
2. **静态残差衰减**是否是“隐藏 gate”？它只在 residual 上做连续衰减，不改模型；是否可接受？是否应改为训练时更强的静态约束，彻底去掉推理衰减？
3. **EXP-014 微调风险**：lead head 固定，但 actor/GRU/obs_embed 更新会改变 lead head 输入分布；是否应冻结 GRU/obs_embed/estimator，只训 actor_head？
4. **长训练方式**：固定 lead head 的 actor 长训练，还是 actor+lead head 联合训练？还是长训练后 DAgger 重采？
5. **LR/iter**：3e-5、800–1200 iter 是否足够/过多？是否需要 cosine/linear decay？
6. **评估强度**：Stage5 3 seeds × 3 ep + MuJoCo 20ep 单次是否足够？是否需要多种子 MuJoCo 或独立场景？
7. **78 维契约**：真实 Top-3 lead head 必须 78 维；是否放弃 60 fallback，统一 78？
8. **oracle 13pp 空间**：是否值得在长训练前继续追 lead 预测，还是先长训练看 actor 适配收益？

---

## 9. 复现命令

```bash
cd /home/cocla009/workspace/RL_aim

# G0
python tests/test_pipeline.py
cmake --build deploy_cpp/build -j4

# v2s2 0–5m 评估（ONNX，78 维，lead head 已烘焙）
python -m verify.eval_deterministic \
  --model runs/l40s_v8_exp013/lead_head_v2s2.onnx \
  --episodes 3 --seed 1234 --dist_range 0.5 5.0 \
  --out_json /tmp/v2s2_eval.json

# MuJoCo 20ep
python -m verify.sim2sim_mujoco \
  --model runs/l40s_v8_exp013/lead_head_v2s2.onnx \
  --episodes_per_cell 20

# 训练 v2 lead head（关键参数）
python -m train.train_lead \
  --base runs/l40s_v8_exp010/lead_head_top3pad.pt \
  --obs_dim 78 --residual --no_gate --reset_lead_head \
  --cell_weights uniform --noise_est 0.05 --noise_plate 0.02 \
  --static_penalty 1.0 --huber_delta 0.1 \
  --num_envs 8192 --steps 120 --epochs 40 --batch 8192 --lr 3e-4 \
  --out runs/l40s_v8_exp013/lead_head_v2.pt

# actor 低 LR（EXP-014）
python -m train.train \
  --train_cfg configs/train_config_exp014.yaml \
  --num_envs 32768 --iterations 100 --force_stage 4 \
  --resume runs/l40s_v8_exp013/lead_head_v2.pt --use_lead_head \
  --eval_interval 25 --eval_dist_range 0.5 5.0 \
  --out_dir runs/l40s_v8_exp014
```

---

## 10. 当前状态

- **v2s2 已锁定为 0–5m 方案**；
- EXP-014 actor 低 LR 微调运行中（100 iter）；
- 长训练尚未启动，等评审/EXP-014 结果；
- 未上实机；P1 协议暂停；1175 仍 fallback。

## 11. Gemini 评审响应与修正（2026-12-14）

Gemini 评审的核心结论：**v2s2 可以锁定，但不能用当前 EXP-014 配置直接长训练**。以下问题已确认并修复：

### 11.1 已确认/修复的 bug

1. **backbone 漂移**：
   - 原 EXP-014 只设 `estimator_loss_coef=0`，但 GRU/obs_embed/normalizer 仍在更新；
   - 已停止 EXP-014；
   - EXP-014b 冻结 normalizer / obs_embed / GRU / estimator_head / lead_head，只训 actor_head + critic_head。
2. **PPO 序列前向不一致**：
   - 原 `evaluate_sequence` 调用 `actor_sequence` 时不走 lead head，rollout 走 lead head，old/new log-prob 不一致（smoke KL=3.2）；
   - 已给 `actor_sequence` / `evaluate_sequence` 增加 `use_lead_head`，PPO 更新与 rollout 一致；
   - 修复后 smoke KL=**0.006**。
3. **`--force_stage 4` 语义**：
   - 已审计：0-indexed，`force_stage=4` 对应 Stage5，正确。
4. **v2 vs v2s2 复现一致性**：
   - 已审计 checkpoint：`lead_head_residual=True`、`lead_head_use_gate=False`；
   - `actor_step_features` / `actor_sequence` 均应用 0.2–0.8 rad/s 静态残差衰减；
   - 训练/推理一致，不存在“训练无衰减、部署有衰减”。

### 11.2 修正后的执行计划（EXP-014b）

- 冻结 backbone + lead_head + normalizer；
- 只训 actor_head + critic；
- LR 3e-5 → 5e-6 线性衰减，`desired_kl=0`；
- 300–400 iter、32768 envs；
- 在 iter 150 / 300 / 400 跑 MuJoCo 20ep 门禁：
  - MuJoCo 均值 ≥58% 或 ≥ 1175 +2pp；
  - 静态单元不低于 1175 1.5pp；
  - 通过则收手/进入最终验收；不通过则回退 v2s2 frozen actor。
- 若 actor 微调确认涨点，再考虑 1 轮 DAgger 重采 + lead head 重训；不做 RL/监督联合训练。
- 统一 78 维契约，删除 60 维部署路径（1175 fallback 使用 `1175_top3pad.onnx`）。

### 11.3 对 Gemini Q1–Q7 的响应

- **Q1 锁定 v2s2**：已锁定；SpinMove 35.33 不阻塞，actor_head 微调是拉过 36% 的直接手段。
- **Q2 静态衰减**：接受 0.2–0.8 连续残差缩放；不在仿真阶段为“去掉衰减”重训；实机录包后再调宽。
- **Q3 冻结范围**：按建议冻结 GRU/obs_embed/estimator/normalizer + lead_head，只训 actor_head/critic。
- **Q4 长训练方式**：两步走；先冻结 backbone 微调 actor_head；确认涨点后 DAgger 重采 lead head，不联合训练。
- **Q5 LR/iter**：从 800–1200 降为 300–400，LR 3e-5→5e-6；每 100–150 iter 跑 MuJoCo。
- **Q6 评估**：Stage5 3×3 + MuJoCo 20ep 已足够锁定；EXP-014b 再加中途 MuJoCo 门禁。
- **Q7 78 维**：统一 78，删除 60 部署路径。

### 11.4 Sim2Real 风险备注

- v2s2 合法（训练期 privileged label，推理只用可观测输入）；
- 静态衰减阈值 0.2–0.8 rad/s 依赖 `est_pred[6]`；实车 PnP 噪声可能让静态目标估计转速漂过阈值，未来上实车时需根据录包调宽（如 0.5–1.5 rad/s），当前仿真阶段不阻塞。

## 12. EXP-014b 结果与最终决定（2026-12-14）

- **EXP-014b（冻结 backbone，只训 actor_head+critic，LR 3e-5→5e-6）**：
  - baseline：Hit 56.8%、SpinHit 41.6%、HPS 11.2、Err 3.91°、score 80.40；
  - iter 1200：Hit 55.5%、SpinHit 39.4%、Err 3.74°；
  - iter 1225：Hit 54.9%、SpinHit 40.7%、Err 3.58°；
  - iter 1250：Hit **49.0%**、SpinHit 38.1%、HPS 9.6、Err **4.61°**、score 64.31。
- 连续下降且 iter 1250 明显崩塌；未保存新 best；已停止。
- **决定**：阶段 A 失败，**不启动 1000–1600 iter 真长训练**；**v2s2 frozen actor 作为最终 0–5m 方案**。
- v2s2 最终指标不变：Stage5 3×3 Hit **56.20%**、SpinOnly 43.33%、SpinMove 35.33%、Err **3.77°**；MuJoCo 20ep **57.44%**（+2.60pp vs 1175，t=4.33），静态全部在 1.5pp 内。
- 1175 仍 fallback；未部署、未上实机。
- 若未来继续研究，优先方向是 DAgger 重采 + lead head 重训/更强相位建模，而不是继续只训 actor_head 或盲目长 PPO。
