# ACCURACY_PLAN.md — 0–5m 精度主线

最后更新：2026-12-14（CST）  
状态：**v2s2 已锁定为最终 0–5m 方案；真长训练暂停；未部署、未上实机。**

## 1. 目标

- **硬性范围：0–5m**；5.5–8m/8m+ 仅参考。
- 最终目标：实机精度超过现有自瞄基线，并完成合法 Sim2Real。
- 安全红线：20 Hz、Option A 俯仰限位、24–25 m/s、100% 合法 Sim2Real、1175 仅 fallback。
- 不以聚合训练 Hit/HPS 作为验收。

## 2. 最终方案 v2s2

### 结构

- 基座：soup α=0.75（1175 与 EXP-005 权重插值）的 78 维 tri-plate actor；
- lead head：残差 `est_lead + head`，输入 `obs_n(78)+GRU feat(128)+est[:13]+可见板特征(21)`，MLP `[256,128]`；
- 最后一层零初始化；
- 推理静态衰减：`atten=clamp((|est[6]|*12-0.2)/(0.8-0.2),0,1)`，`final=est_lead+atten*head`；
- 无硬 gate；actor/GRU/estimator/normalizer 在 lead head 训练时冻结。

### 训练

- 0.5–5m Stage5，4×4 cell uniform，983k samples，40 epochs；
- 输入噪声：est[:13] σ=0.05、板特征 σ=0.02；
- Huber β=0.1；`|ω|<2 rad/s` residual L2；
- labels 为仿真真实 lead（训练期 privileged，推理只用可观测输入）。

### 验收结果

Stage5 0.5–5m，3 seeds × 3 episodes：

| 指标 | v2s2 | 1175 |
| --- | ---: | ---: |
| Hit | **56.18%** | 49.62% |
| SpinOnly | **43.31%** | 34.74% |
| SpinMove | **35.33%** | 30.53% |
| HPS | **11.08** | 9.79 |
| Err | **3.77°** | 4.10° |

MuJoCo 20 episodes/cell：

- v2s2 **57.44%** vs 1175 **54.84%**；
- 全单元 +2.60pp，配对 **t=4.33**；
- 静态子集 +0.23pp（t=0.51，非劣）；
- target Spin/SpinMove 子集 +3.41pp（t=3.50）。

产物：`runs/l40s_v8_exp013/lead_head_v2s2.onnx`（78 维，SHA `d4b5f60e…`）。  
1175 fallback：`runs/l40s_v8_exp006/1175_top3pad.onnx`。

## 3. 关键诊断

- `WHitRate ≈ HitRate`：散布/火控不是主瓶颈；
- LeadErr 最差 2.8–2.9°，静态 0.7°；
- Oracle lead 0–5m Hit **69.6%**、SpinMove 50.0%，仍有约 13pp 空间；
- v2s2 lead RMSE：3.387/1.173°（baseline 3.639/1.254°）。

## 4. 已排除方案

- Top-3 raw 直接喂 actor；
- 解析中心 lead；
- 手工板感知 lead v1；
- estimator-only；
- Gate4 / Soft gate 作为主方案；
- 只训 actor_head 的微调（EXP-014b 失败：56.8→55.5→54.9→49.0%）。

## 5. 当前不做 / 后续可选

- 不启动 1000–1600 iter 真长训练；
- 若继续提升：DAgger 重采 + lead head 重训 / 板相位建模；
- 若未来上实机：先完成相机标定/OpenVINO/78 维视觉核验，P1 协议当前暂停。

## 6. 历史

B-1A/F v9 审计、Top-3/Gate4/长训练评审：`archive/`；审计证据：`runs/l40s_v7/audit/post_f_pending/`。
