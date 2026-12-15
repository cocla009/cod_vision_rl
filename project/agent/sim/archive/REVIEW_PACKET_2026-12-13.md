# RL 自动瞄准 0–5m 精度评审包（2026-12-13）

> **更新（2026-12-14）：v2s2 已锁定；最新完整方案见 `LONG_TRAINING_SCHEME_REVIEW_2026-12-14.md`。**

> 目的：把当前工程状态、实验证据、候选模型和未决问题完整交给另一位 AI/工程师判断。
> 本文只记录已执行的结果；未部署任何新模型，1175 仍是 fallback。

## 0. 给评审者的核心问题

1. 在“**5m 以内必须准，5m 以外非硬性要求**”的前提下，应该选 **Ungated lead head**（0–5m Hit 最高）还是 **Gate4 lead head**（MuJoCo 整体更稳）作为主候选？
2. 3 seeds × 3 episodes 的 0–5m 确定性评估 + MuJoCo 20ep 已完成；Gate4 整体 +0.92pp（t=1.21）不显著，但 target Spin/SpinMove 子集 +2.18pp（t=1.63）方向明确。是否应把验收改为自旋子集 + 静态非劣，而不是整体均值？
3. Ungated lead head 的 Hit +3.48pp 伴随 Err +0.62°；这个取舍在实机精度上是否可接受？是否应将 Err 作为硬门禁？
4. 专用 lead head 的监督标签来自仿真真实 lead（训练期 privileged label，部署期不可见）。这是否存在隐性泄漏或分布偏移风险？当前做法是：actor/GRU/estimator 全冻结，只用真实 lead 监督 lead_head，输入仍全部来自可观测 obs + estimator 预测。
5. 78 维填充版（plate3 列置零）与 60 维模型 action/est/hidden 完全一致（0.0），是否可以直接沿用当前 C++ 78 维契约，还是应恢复 60 维部署路径？
6. 当前证据全部来自仿真；实机/Sim2Real 尚未验证。下一步最值得做的是更长 MuJoCo、实机静态/动态场景，还是继续提升 lead 预测（oracle lead 还有 ~16pp 空间）？

## 1. 目标、范围与红线

### 目标

- 最终目标：实机自动瞄准精度超过现有自瞄基线，并完成合法 Sim2Real。
- **硬性精度范围：0–5m。** 5m 以内 Hit/HPS/Err 是主指标；5.5–8m、8m+ 仅作参考，不作为 go/no-go。
- 不以聚合训练 Hit/HPS 作为验收。

### 不可回退红线

- Option A 俯仰机械限位：硬限位 `[-10.0°, +45.0°]`，软限位 `[-9.5°, +40.0°]`（相对底盘俯仰），Yaw 无限连续。
- 严格 `<= 20.0 Hz` 火控，最小发射间隔 50 ms。
- 每发 17mm 弹丸初速独立随机 `[24.0, 25.0] m/s`，仅可观测上一发 `v_prev`。
- Actor 输入严格仅限真实可观测传感器；100% 合法 Sim2Real。
- 1175 仅 fallback；未通过实机安全验证前不部署任何新模型。
- 修改仿真/网络/部署代码后必须跑 `tests/test_pipeline.py` 和 `cmake --build deploy_cpp/build -j4`。

## 2. 评估协议

### 0–5m 主评估

- 训练环境 Stage5 确定性 16 工况（4 ego × 4 target）。
- 固定距离采样 `dist_range=(0.5, 5.0)`。
- 默认 3 seeds（1234 / 5678 / 9012）× 3 episodes；部分早期实验为 3 seeds × 2 episodes，文中会标注。
- 指标：micro/macro Hit、SpinOnly（target mode 1）、SpinMove（target mode 3）、HPS、Err、score。
- score（历史选模公式）：`100*Hit + 50*SpinHit + 2*HPS - 5*Err`，仅用于训练内选模，不是最终验收。

### MuJoCo Sim2Sim

- `verify/sim2sim_mujoco.py` 4×4 矩阵。
- 默认 4 episodes/cell；本评审主要使用 **8 episodes/cell**（仍有时序噪声，见风险）。
- 输出 Hit/HPS/SPS/MaxHz/Err/PitchRange。

### 诊断指标（非部署输入）

- **WHitRate**：开火时用无散布弹道检查“本应命中”的比例。仅诊断，不进入 Actor。
- **LeadErr**：estimator 预测 lead 与真实 lead 的误差（度）。仅诊断。
- **Oracle lead**：推理时把预测 lead 替换为仿真真实 lead，属于上限诊断，不可部署。

## 3. 基线与关键诊断

### 3.1 Phase 0 Demo 距离分层（1175）

| 距离 | Hit |
| --- | ---: |
| 3–5.5m | 51.97% |
| 5.5–8m | 35.31% |
| 8m+ | 4.17% |

5.5–8m 触发率 83.5%，不是憋枪；但按用户优先级，远距不再作为硬指标。

### 3.2 Top-K 候选覆盖（1175，Stage5 400 步 × 256 envs）

| K | 总体 | Spin | Spin+Move | 5.5–8m |
| ---: | ---: | ---: | ---: | ---: |
| Top-1 | 66.6% | 47.6% | 48.9% | 60.3% |
| Top-2 | 82.5% | 71.7% | 72.9% | 77.3% |
| Top-3 | 92.3% | 87.6% | 88.0% | 89.2% |
| Top-4 | 100% | 100% | 100% | 100% |

Top-3 覆盖显著提升，但 raw 78 维拼接未转化为 0–5m 总体提升（见 EXP-002）。

### 3.3 散布/火控已被排除（1175，0.5–5m，seed1234，2ep）

| 单元 | HitRate | WHitRate | LeadErr |
| --- | ---: | ---: | ---: |
| SpinMove × SpinMove | 27.8% | 28.9% | 2.84° |
| Move × SpinMove | 29.5% | 30.1% | 2.90° |
| SpinMove × Spin | 28.5% | 28.6% | 2.69° |
| Spin × Spin | 31.5% | 32.2% | 2.55° |
| Static × Static | 85.4% | 85.8% | 0.71° |

**WHitRate 与 HitRate 逐单元几乎相等（差 0–1pp）**：散布/火控不是主瓶颈；LeadErr 是主要误差源。

### 3.4 Oracle lead 上限（soup α=0.75，0.5–5m，seed1234，2ep）

| 指标 | soup 正常 | soup + 真实 lead |
| --- | ---: | ---: |
| Hit | 51.7% | **69.6%** |
| SpinOnly | 38.9% | **56.1%** |
| SpinMove | 32.7% | **50.0%** |
| HPS | 10.2 | **13.7** |
| Err | 3.83° | **2.40°** |

**+18pp Hit 上限**，证明 lead 预测是主瓶颈，且仍有巨大空间。Oracle lead 不可部署，仅用于判断方向。

## 4. 实验总表

| ID | 状态 | 变量 | 结论 |
| --- | --- | --- | --- |
| EXP-001 | Rejected | Stage5 target Move 权重 `[0.20,0.30,0.20,0.30]` | 两次 Eval 均低于 1175，提前停止 |
| EXP-002 | Rejected | Top-3 raw 78 维观测 | 0–5m 总体不如 1175；只 SpinOnly 略好 |
| EXP-003 | Stopped | Stage5 30% 5.5–8m 采样 | 用户改为 0–5m 优先，方向相反，停止 |
| EXP-004 | Done | 0–5m 固定距离基准 | 1175 是 0–5m 基座；oracle 选板重排更差 |
| EXP-005 | Rejected | 0–5m 难例 4×4 cell 加权 | 3×3 Hit +0.29pp，单元互有胜负，未过 G1 |
| EXP-006 | Candidate | 1175 + EXP-005 权重插值 α=0.75 | 3×3 Hit 50.06%（+0.44 vs 1175） |
| EXP-007 | Rejected | estimator-only 只训 estimator head | LeadErr 未降，Err 恶化 |
| EXP-008 | Rejected | 解析中心 lead（预测/真实状态） | Hit 32.8%/39.9%，低于 soup 51.7% |
| EXP-009 | Rejected | 手工板感知 lead v1 | Hit 29.2%，坐标/相位不可靠 |
| EXP-010 | **Candidate** | 专用 lead head，oracle lead 监督 | **3×3 Hit 53.54%（+3.48pp，过 G1）** |
| EXP-011 | **Candidate** | Spin-gated lead head（gate 4 rad/s） | 3×3 Hit 51.22%；MuJoCo 55.85%，稳健候选 |

## 5. 候选模型与指标

### 5.1 0.5–5m，3 seeds × 3 episodes（同协议）

| 模型 | Hit | SpinOnly | SpinMove | HPS | Err | score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1175 | 49.62% | 34.74% | 30.53% | 9.79 | 4.10° | 65.02 |
| soup α=0.75 | 50.06% | 37.24% | 31.32% | 9.88 | **4.02°** | 66.86 |
| **Ungated lead head** | **53.54%** | **39.02%** | **33.26%** | **10.55** | 4.64° | **69.49** |
| **Gate4 lead head** | 51.22% | 38.47% | 32.93% | 10.07 | 4.44° | 67.01 |

细节：

- Ungated lead head 每 seed Hit：54.1 / 53.3 / 53.3；SpinMove 33.4 / 33.1 / 33.3。
- Gate4 每 seed Hit：51.5 / 50.1 / 52.1；Err 4.98 / 4.53 / 3.82。
- 对照 1175 3×2 曾为 Hit 49.28%、SpinMove 32.25%、Err 4.34°；与 3×3 有协议差异，不要混用。

### 5.2 MuJoCo 8 episodes/cell

| 模型 | 平均 Hit |
| --- | ---: |
| 1175 | 54.78% |
| soup α=0.75 | 54.38% |
| Ungated lead head | 53.64% |
| **Gate4 lead head** | **55.85%** |

关键单元（Hit）：

| 单元 | 1175 | Ungated | Gate4 |
| --- | ---: | ---: | ---: |
| Static × Static | 93.1% | 82.9% | 90.4% |
| Static × Spin | 34.1% | 35.8% | 38.5% |
| Static × SpinMove | 38.4% | 47.5% | 39.3% |
| Spin × Static | 93.9% | 80.4% | 94.8% |
| Spin × Spin | 48.8% | 56.2% | 57.7% |
| Spin × SpinMove | 30.9% | 34.3% | 35.1% |
| Move × Static | 71.5% | 66.2% | 68.8% |
| Move × Spin | 27.4% | 36.5% | 31.1% |
| Move × Move | 44.7% | 51.0% | 43.5% |
| SpinMove × Static | 74.8% | 64.4% | 72.3% |
| SpinMove × Spin | 39.4% | 43.3% | 41.1% |
| SpinMove × SpinMove | 27.9% | 29.1% | 29.5% |

**注意：8 episodes/cell 仍有 1–2pp 量级噪声，静态/整体差异未做显著性检验。**

### 5.2.1 20 episodes/cell（P0 追加）

| 模型 | 平均 Hit |
| --- | ---: |
| 1175 | 54.84% |
| **Gate4 lead head** | **55.76%** |
| Ungated lead head | 53.24% |

- Gate4 − 1175 = **+0.92pp**；按 16 个单元配对：均值 +0.91pp、sd 3.02、se 0.76、**t=1.21（p≈0.25，不显著）**；10/16 单元改善。
- **结构分化（不是单纯噪声）**：
  - target Spin/SpinMove 子集（8 单元）：均值 **+2.18pp**，sd 3.77，se 1.33，**t=1.63（仍不显著，但方向明确）**；
  - target Static/Move 子集（8 单元）：均值 **-0.35pp**（基本持平）；
  - 纯自旋大赢、复合移动/部分静态小幅回退，混合后稀释了整体 t。
- 因此不建议继续堆 MuJoCo 到 50ep；若要提高统计力，应只对 target Spin/SpinMove 子集做配对检验，或增加独立 run/种子，而不是盲目加 episodes。
- Gate4 静态基本盘：Static×Static 93.6 vs 94.7、Spin×Static 95.5 vs 95.2；动态：Static×Spin +6.5、Spin×Spin +4.8、Move×Spin +6.7、Spin×SpinMove +3.7；回退：Move×SpinMove -2.9、SpinMove×Static -2.0、SpinMove×SpinMove -1.7。
- **结论：Gate4 方向有利、静态安全，但仿真优势未统计显著。**

## 6. Lead head 细节

### 6.1 结构

- `lead_head`：输入 `obs_n + GRU feat + est_pred[:13] + 可见板特征`，隐藏 `[256,128]`，输出 2 维 lead（yaw/pitch）。
- 可见板特征：3 个槽位的 pnp 位置、法向（rot6d 前 3 维）、valid；60 维模型 14 维，78 维模型 21 维。
- Actor、GRU、estimator_head、normalizer 全部冻结，只训练 lead_head。
- 训练标签：仿真真实 lead `est_target[13:15]`（训练期 privileged label；部署期不可见）。
- 训练数据：0.5–5m Stage5，8192 envs × 100 steps = 819,200 samples；30 epochs；lr 3e-4。

### 6.2 Lead 误差

| 指标 | Estimator baseline | Lead head |
| --- | ---: | ---: |
| val yaw RMSE | 3.880° | **3.397°** |
| val pitch RMSE | 1.339° | **1.198°** |

### 6.3 Gate

- Gate4：`|est_pred[:,6]| * 12 > 4.0 rad/s` 时用 lead head，否则用 estimator lead。
- 目的：保留静态/平移目标的 estimator lead，避免 ungated 的 MuJoCo 静态回退。
- Gate 使用预测目标自旋，部署可观测；但阈值/噪声未做系统调参。

## 7. 产物与哈希

| 文件 | SHA-256 |
| --- | --- |
| `runs/l40s_v7/best_policy_platefix1175.pt` | `19085ff246ef5673deb16fe5f42e055394ba5d8fe599f0740761e0145c972400` |
| `runs/l40s_v7/actor_policy_platefix1175.onnx` | `44738d37eaed0cb9a6f613cddb1fbc89dfb3f2f64403307d9c91a6b96963dc44` |
| `runs/l40s_v8_exp006/soup_a0.75.pt` | `3b0245c96b85fe7f90044ba0aeb8da553bd2a126483612d8ae7de7d206ae2fcf` |
| `runs/l40s_v8_exp006/soup_a0.75.onnx` | `dea8597016f01e57c2fdfd6b9cf1ec31cf7f4342290cf9e1585f8cfd7ce0566c` |
| `runs/l40s_v8_exp010/lead_head.pt` | `d10f64ae7208ee4063091911d399c1dd1aba23ce5e3c3d95deac934bbb946a12` |
| `runs/l40s_v8_exp010/lead_head.onnx` | `8971b8868feb2b7a50a13d16e225edde5d917e1b99af2704ec9f29c8b6579c35` |
| `runs/l40s_v8_exp010/lead_head_top3pad.onnx`（ungated, 78 维） | `506a0c2992c01ab85e08d954217848bf07bd07c113b548450d7e564ca1c1f024` |
| `runs/l40s_v8_exp010/lead_head_gated4_top3pad.onnx`（gate4, 78 维） | `f6c4d20b47f3d7fe9c2d68185f7d7b28a088f755bdda448262aa73cf24efc07f` |

### 部署兼容

- 60 维 lead_head ONNX parity：`max_abs_diff=1.49e-06`。
- **Ungated** 78 维填充版（plate3 列置零）与 60 维模型在等价 obs 上：action/est/hidden 最大差 **0.0**。
- Gate4 78 维版单独导出，ONNX parity `4.77e-07`；**Gate4 60/78 逐点 parity 已完成：5 组随机 obs 的 action/est/hidden 最大差 0.0**。
- 当前 C++ `kActorObsDim=78`，可直接加载 78 维 ONNX；`tests/test_pipeline.py` PASS，C++ build PASS。
- 78 维填充版在 0.5–5m 复评为 54.9%（seed1234，2ep），与 60 维一致。

## 8. 复现命令

```bash
cd /home/cocla009/workspace/RL_aim

# G0
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_pipeline.py
cmake --build deploy_cpp/build -j4

# 0.5–5m 评估（.pt，含 lead head）
python -m verify.eval_deterministic \
  --model runs/l40s_v8_exp010/lead_head.pt \
  --episodes 3 --seed 1234 --dist_range 0.5 5.0 --use_lead_head \
  --out_json /tmp/leadhead_eval.json

# 0.5–5m 评估（78 维 ONNX）
python -m verify.eval_deterministic \
  --model runs/l40s_v8_exp010/lead_head_top3pad.onnx \
  --episodes 3 --seed 1234 --dist_range 0.5 5.0 \
  --out_json /tmp/leadhead_onnx_eval.json

# MuJoCo 8 episodes/cell
python -m verify.sim2sim_mujoco \
  --model runs/l40s_v8_exp010/lead_head_top3pad.onnx \
  --episodes_per_cell 8

# 训练 lead head（云端 L40；本地/云端把 --base 指向 soup 检查点）
python -m train.train_lead \
  --base runs/l40s_v8_exp006/soup_a0.75.pt \
  --train_cfg configs/train_config_exp007.yaml \
  --out runs/l40s_v8_exp010/lead_head.pt \
  --num_envs 8192 --steps 100 --epochs 30 --batch 8192 --lr 3e-4
```

## 9. 风险与未关闭问题

1. **MuJoCo 统计**：20ep 已完成；整体 t=1.21，target Spin/SpinMove 子集 t=1.63（+2.18pp），仍不显著。结论是结构分化，不是样本量不足；不建议继续堆 50ep。若需提高统计力，增加独立 run/种子或只对自旋子集做配对检验。
2. **Lead head 标签泄漏边界**：训练用真实 lead 标签（仿真 privileged），部署时 lead head 输入不含真实状态；但输入含 estimator 预测状态，存在分布偏移。需要确认这是否被视为合法监督学习。
3. **Err 回退**：Ungated lead head Err 4.64° vs soup 4.02°；虽然 Hit 提升，实机小目标/远边界可能受影响。Gate4 Err 4.44° 更稳。
4. **静态回退**：Ungated MuJoCo Static×Static 82.9% vs 1175 93.1%，Gate4 90.4%；如果实机静态占比高，ungated 可能不适合。
5. **评估协议不一致**：早期 Top-3/部分实验是 3×2，最终候选是 3×3；不要跨协议直接比较。
6. **未做 held-out 训练种子**：lead head 训练/验证来自同一批环境分布；需要独立种子/场景验证。
7. **未做真实 Sim2Real**：所有结论均为仿真；实机延迟、视觉噪声、弹道差异未验证。
8. **78 维填充**：虽然 parity 0.0，但长期维护两套 60/78 契约可能引入错误；需决定是否统一到 78 或恢复 60。
9. **Lead head 上限仍远**：oracle lead 69.6% vs ungated 53.5%，说明 lead 仍有约 16pp 空间；当前 lead head 只是第一步。

## 10. 评审建议的决策点

- **若以 0–5m sim Hit 为第一优先**：选 **Ungated lead head**（53.54%，过 G1），接受 Err +0.62° 和 MuJoCo 静态回退。
- **若以真实场景整体/静态稳健为第一优先**：选 **Gate4 lead head**（MuJoCo 55.85%，Err 4.44°），接受 sim Hit 只有 51.22%。
- **若要求同时满足 Hit 与静态**：当前没有候选同时满足；下一步应做更长 MuJoCo/实机，或改进 gate/lead head（例如更可靠的 spin 检测、按单元校准）。
- **若继续研究 lead**：oracle lead 仍有巨大空间，可考虑板感知监督、相位估计或更大 lead 模型；但需先确认当前 lead head 的合法性与实机迁移。

## 11. 当前状态

- **1175**：fallback，未替换。
- **soup α=0.75**：无 lead head 的中间候选。
- **Ungated lead head**：sim 0–5m 主候选（G1 通过），MuJoCo 静态有回退。
- **Gate4 lead head**：MuJoCo/稳健性候选，sim Hit 较低。
- **未部署任何新模型**；所有训练/评估进程已停止。

## 12. 外部评审意见与执行响应（2026-12-13 更新）

外部 AI 评审结论：**选 Gate4 作为主候选**，理由是 Ungated 在 MuJoCo 静态目标出现 10–13pp 系统性回退，实机不可接受；建议先补 20 episodes/cell MuJoCo，再做软门控/实机。

执行响应：

- **P0-1 Gate4 60/78 parity**：已完成，5 组随机 obs 的 action/est/hidden 最大差 **0.0**。
- **P0-2 20 episodes/cell MuJoCo**：已完成。1175 54.84%、Gate4 55.76%（+0.92pp，16 单元配对 t=1.21，不显著；10/16 改善）、Ungated 53.24%。Gate4 静态基本盘保住，动态提升；但不能宣称仿真显著超过 1175。
- **P1 软门控**：已实现 3–5 rad/s 线性混合（`lead_head_softgate_top3pad.onnx`），seed1234 3ep Hit 50.4%、SpinMove 32.8%，低于硬 Gate4 的 51.5%/33.0%；暂不作为 sim 主候选，保留作实机抗抖方案。
- **决定**：Gate4 继续作为进入实机验证的主候选；Ungated 保留为 sim Hit 上限参考；Soft gate 仅作实机 chatter 备选。1175 仍 fallback。
- **待办**：20ep 显著性已完成（整体不显著、自旋子集 t=1.63；不再堆 50ep）；P1 实机协议**暂停、不执行**，当前回到 RL 精度（见 `RL_ACCURACY_PROBLEM_BRIEF_2026-12-14.md`）。
