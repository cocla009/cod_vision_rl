# RL 自动瞄准精度问题简报（2026-12-14）

> **更新：v2s2 已锁定；最新完整方案见 `LONG_TRAINING_SCHEME_REVIEW_2026-12-14.md`。本简报保留为问题背景。**

> 目的：把当前“0–5m 精度为什么还不够好、试过什么、下一步怎么想”完整交给另一位 AI 判断。
> 本文只讨论 **RL / 仿真精度**；Sim2Real 实机执行已暂停，P1 协议只作为文档保留，**没有上实机、没有部署**。

---

## 0. 一句话现状

模型还没有训练好：0–5m Hit 约 **50–53.5%**，SpinMove 约 **33%**；oracle lead 上限 **69.6%**。我们已确认主要瓶颈是 **lead/最佳板预测**，但当前专用 lead head 只把 lead RMSE 从 **3.88°/1.34°** 降到 **3.40°/1.20°**，还远不够。

---

## 1. 目标与约束

- **硬性精度范围：0–5m**；5m 以外非硬性。
- 最终目标：实机精度超过现有自瞄基线，并完成合法 Sim2Real。
- 安全红线：20 Hz 火控、Option A 俯仰限位、每发 24–25 m/s 随机弹速、Actor 仅使用真实可观测传感器、1175 仅 fallback。
- 当前不部署；1175 仍是 fallback。

---

## 2. 当前候选与指标

### 2.1 0–5m，3 seeds × 3 episodes（同一协议）

| 模型 | Hit | SpinOnly | SpinMove | HPS | Err | score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1175 fallback | 49.62% | 34.74% | 30.53% | 9.79 | 4.10° | 65.02 |
| soup α=0.75 | 50.06% | 37.24% | 31.32% | 9.88 | **4.02°** | 66.86 |
| **Ungated lead head** | **53.54%** | **39.02%** | **33.26%** | **10.55** | 4.64° | **69.49** |
| **Gate4 lead head** | 51.22% | 38.47% | 32.93% | 10.07 | 4.44° | 67.01 |

关键点：

- Ungated 0–5m Hit **+3.48pp vs soup**，过 G1 的 +3pp 门槛；但 MuJoCo 静态回退。
- Gate4 静态更稳，但 sim Hit 只有 +1.16pp vs soup。
- 两个候选的 Err 都比 soup 差（+0.42～+0.62°）。

### 2.2 MuJoCo 20 episodes/cell

| 模型 | 平均 Hit |
| --- | ---: |
| 1175 | 54.84% |
| **Gate4** | **55.76%**（+0.92pp，16 单元配对 t=1.21，**不显著**；10/16 改善） |
| Ungated | 53.24% |

MuJoCo 关键单元：

| 单元 | 1175 | Gate4 | Ungated |
| --- | ---: | ---: | ---: |
| Static × Static | 94.7% | 93.6% | 85.7% |
| Spin × Static | 95.2% | 95.5% | 87.3% |
| Static × Spin | 35.7% | 42.2% | 41.5% |
| Spin × Spin | 48.2% | 53.0% | 53.2% |
| Static × SpinMove | 35.4% | 36.6% | 38.1% |
| Spin × SpinMove | 34.5% | 38.2% | 39.0% |
| Move × Spin | 29.5% | 36.2% | 36.3% |
| Move × SpinMove | 32.9% | 30.0% | 29.7% |
| SpinMove × Static | 73.8% | 71.8% | 67.4% |
| SpinMove × SpinMove | 32.3% | 30.6% | 30.1% |

**结论：Gate4 方向有利、静态安全，但仿真优势未统计显著；Ungated 在 MuJoCo 静态明显回退。**

---

## 3. 已确认的诊断

### 3.1 散布/火控不是主瓶颈

1175 在 0–5m 的诊断（seed1234，2ep）：

| 单元 | HitRate | WHitRate（无散布应命中） | LeadErr |
| --- | ---: | ---: | ---: |
| SpinMove × SpinMove | 27.8% | 28.9% | 2.84° |
| Move × SpinMove | 29.5% | 30.1% | 2.90° |
| SpinMove × Spin | 28.5% | 28.6% | 2.69° |
| Spin × Spin | 31.5% | 32.2% | 2.55° |
| Static × Static | 85.4% | 85.8% | 0.71° |

`WHitRate ≈ HitRate`，说明问题在开火前的 lead/瞄准，而不是子弹散布或火控时机。

### 3.2 Oracle lead 上限

把预测 lead 替换为仿真真实 lead（soup α=0.75，seed1234，2ep）：

| 指标 | 正常 | Oracle lead |
| --- | ---: | ---: |
| Hit | 51.7% | **69.6%** |
| SpinOnly | 38.9% | **56.1%** |
| SpinMove | 32.7% | **50.0%** |
| HPS | 10.2 | **13.7** |
| Err | 3.83° | **2.40°** |

**+18pp Hit；lead 预测是主瓶颈，且空间巨大。**

### 3.3 专用 lead head 只缩小了一小部分

- 结构：`obs_n + GRU feat + est_pred[:13] + 可见板特征` → `[256,128]` → 2 维 lead；
- 冻结 actor/GRU/estimator，只用真实 lead 标签监督；
- 训练：819k samples，30 epochs；
- val lead RMSE：**3.397°/1.198°** vs estimator baseline **3.880°/1.339°**；
- 只降低约 12% yaw / 10% pitch，离开 oracle 仍远。

---

## 4. 已尝试但失败的方案

| 方案 | 结果 | 失败原因/观察 |
| --- | --- | --- |
| Top-3 raw 78 维 | 0–5m Hit 48.25%（3×2），低于 1175 | 只提升 SpinOnly，SpinMove/Err 变差；raw 拼接未转化为总体收益 |
| 难例 4×4 cell 加权 | 3×3 Hit 49.57%（+0.29pp） | 单元互有胜负，整体持平 |
| estimator-only 只训 estimator head | Hit 50.5%，LeadErr 未降，Err 5.17° | 同分布监督不能降低 lead 误差 |
| 解析中心 lead（预测状态） | Hit 32.8% | 瞄准目标中心忽略最佳板/相位 |
| 解析中心 lead（真实状态） | Hit 39.9% | 即使状态真实，中心瞄准仍差于学习 lead |
| 手工板感知 lead v1 | Hit 29.2% | 板相位/相机-枢轴坐标/选板代价不可靠 |
| 硬 Gate4 lead head | sim Hit 51.22%，MuJoCo 55.76% | 静态稳，但 sim Hit 低于 ungated；+0.92pp 不显著 |
| Soft gate 3–5 rad/s | seed1234 3ep Hit 50.4% | 低于硬 Gate4，sim 不作为主候选 |

---

## 5. 当前最核心的问题

### 问题 1：为什么 ungated lead head 在训练环境 0–5m 大幅提升，却在 MuJoCo 静态回退？

可能原因：

- lead head 在冻结的 estimator 分布上训练，输入 `est_pred[:13]` 在 MuJoCo 中分布偏移；
- 训练数据中静态/低速样本比例低（Stage5 hard-cell 权重偏 SpinMove），lead head 对静态目标外推不稳；
- 训练环境与 MuJoCo 的视觉/动力学噪声不同，lead head 过拟合训练分布；
- actor 冻结，lead head 输出替换了 estimator lead，可能引入静态抖动/误预测。

### 问题 2：lead head 的误差仍然太大（3.4° vs oracle 2.4° 甚至更低）

- 当前输入只有 obs、GRU feat、预测目标状态、可见板特征；
- 缺少显式的**最佳板相位/未来板位**信息；
- 目标自旋相位、板切换、弹道选板仍是隐式的；
- 当前 head 只有 `[256,128]`，可能容量不足；
- 训练标签是真实 lead，但输入可观测性有限，存在不可约误差。

### 问题 3：actor 冻结是否限制了 lead head 的收益？

- 当前 actor 是在 estimator lead 上训练的；
- lead head 输出直接替换 estimator lead，actor 没有机会适配新的 lead 分布；
- Oracle lead 能到 69.6%，说明 actor 对“准确 lead”本身有响应能力；
- 但 actor 是否需要与 lead head 联合微调，尚未验证。

### 问题 4：硬 Gate / Soft Gate 的取舍

- 硬 Gate4 在 3–5 rad/s 附近可能 chatter；
- Soft gate 在 sim 中 Hit 更低；
- 还没有 learned gate / confidence gate；
- 真实部署前不应依赖手工阈值。

### 问题 5：评估协议与显著性

- 0–5m 3 seeds × 3 ep 方差较小，但 MuJoCo 20ep 的 Gate4 vs 1175 仍不显著（t=1.21）；
- 需要更多 MuJoCo 重复/种子，或更好的配对统计；
- 训练环境评估可能偏乐观，MuJoCo 更接近真实。

### 问题 6：训练数据分布

- lead head 训练使用 Stage5 hard-cell 加权，静态/平移样本不足；
- 没有 held-out 训练种子；
- 没有对 `est_pred`/板特征做噪声注入；
- 没有跨分布（MuJoCo-like）验证。

---

## 6. 下一步想法（EXP-013 及后续）

### EXP-013：Lead head v2（首选）

目标：**不用硬 gate，训练出静态/动态都稳的 lead head**。

改动建议：

1. **数据重加权**：静态/平移目标至少占 40–50%，Spin/SpinMove 保留；避免 hard-cell 过度偏向动态；
2. **输入噪声注入**：对 `est_pred`、板位置/法向加高斯/ dropout 噪声，模拟 MuJoCo/实机分布偏移；
3. **更大 head**：`[256,128]` → `[512,256]`，或加 LayerNorm/残差；
4. **held-out 种子**：训练/验证按不同 seed/场景划分；
5. **损失**：Huber 或对 yaw/pitch 加权；可加“静态时 lead 接近 estimator”正则；
6. **不加 gate**：先追求无门控静态不稳的问题消失；
7. 评估：0–5m 3 seeds × 3 ep + MuJoCo 20ep；目标 LeadErr < 2.5°、Hit > 53.5%、静态不回退。

### EXP-014：Actor 与 lead head 联合适配（候选）

如果 EXP-013 的 lead head 更好但 actor 不会用：

- 冻结 lead head，actor 以低 LR 微调 PPO；
- 或加 actor lead 辅助损失（监督到真实 lead）；
- 或 teacher forcing：训练时按概率用真实 lead，推理用 lead head，评估分布偏移；
- 目标：不破坏 1175 的静态能力，同时利用更好的 lead。

### EXP-015：板感知/相位建模（更长期）

Oracle lead 包含“最佳板选择 + 相位”，当前 head 只有可见板特征，缺少显式未来板位：

- 候选：在 lead head 中加入“每块可见板 ToF 后位置/法向”特征；
- 或加一个小型 candidate attention / 选板 head；
- 或让 lead head 预测“最佳板索引 + lead”，用真实最佳板监督；
- 需要避免再次出现手工板感知 v1 的坐标/相位错误。

### 其他想法

- **Learned gate/confidence**：用静态/动态标签训练 gate，而不是手工阈值；
- **MuJoCo-like 噪声训练**：把 MuJoCo 的视觉/动力学差异注入训练；
- **多模型 ensemble**：1175 + lead head 只在高置信时切换，但要有可部署置信度；
- **评估协议**：增加 MuJoCo 重复/种子，使用配对 bootstrap 或 per-episode 统计，避免 8ep 噪声。

---

## 7. 给评审 AI 的具体问题

1. Ungated lead head 在训练环境 0–5m 提升 +3.48pp，但 MuJoCo 静态回退 8–10pp；最可能的原因是数据分布、estimator 分布偏移，还是 actor 冻结？如何用最小实验区分？
2. Lead head v2 应该优先做**数据重加权 + 噪声注入**，还是优先**扩大 head/改特征**？有没有更有效的 cross-domain 训练方法？
3. 是否应该解冻 actor 与 lead head 联合训练？如果解冻，如何避免之前“一微调就退化”的问题（此前多次 PPO 微调在 25 iter 后 Hit 下降）？
4. 要缩小与 oracle lead 的差距，最值得做的是：更好的目标状态估计、显式板相位/最佳板预测，还是模型-based 弹道 lead？请排序。
5. 硬 Gate4 / Soft gate / learned gate，哪一个最适合当前阶段？在还没有实机数据时，是否应该完全避免手工 gate？
6. 当前评估（0–5m 3 seeds × 3 ep；MuJoCo 20ep）是否足够？应该怎样提高统计显著性，而不无限增加仿真成本？
7. 是否存在我们没意识到的明显设计错误（例如 lead head 输入包含 estimator 预测状态导致误差累积、标签时序错位、actor 输入/输出 layout 问题）？

---

## 8. 产物与复现

- 完整评审包（含更多表格/哈希/命令）：`project/agent/sim/REVIEW_PACKET_2026-12-13.md`
- 实验记录：`project/agent/sim/EXPERIMENTS.md`
- 当前候选：
  - Ungated：`runs/l40s_v8_exp010/lead_head_top3pad.onnx`
  - Gate4：`runs/l40s_v8_exp010/lead_head_gated4_top3pad.onnx`
  - 1175 fallback（78 维填充）：`runs/l40s_v8_exp006/1175_top3pad.onnx`
- 训练脚本：`train/train_lead.py`；网络：`train/networks.py`
- 评估：`verify/eval_deterministic.py --dist_range 0.5 5.0 --use_lead_head`
- MuJoCo：`verify/sim2sim_mujoco.py --episodes_per_cell 20`

**当前没有部署、没有上实机；1175 仍 fallback。**
