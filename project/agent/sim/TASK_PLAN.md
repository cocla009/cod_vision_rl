# TASK_PLAN.md — 0–5m 精度与 Sim2Real

最后更新：2026-12-14（CST）  
当前状态：**v2s2 已锁定为最终 0–5m 方案；真长训练暂停；未部署、未上实机。**

## 1. 目标与范围

- **硬性范围：0–5m**；5m 以外非硬性。
- 最终目标：实机精度超过现有自瞄基线，并完成合法 Sim2Real。
- 安全红线：20 Hz、Option A 俯仰限位、每发 24–25 m/s、Actor 仅真实可观测输入、1175 仅 fallback。
- 验收：Stage5 0.5–5m 3 seeds × 3 episodes + MuJoCo 20 episodes/cell；实机按 P1 协议（当前暂停）。

## 2. 已锁定方案 v2s2

- 78 维 tri-plate actor（soup α=0.75，1175 + EXP-005 插值）；
- 残差 plate-aware lead head：`est_lead + head`，真实 Top-3 板特征，输入噪声/Huber/静态 L2；
- 推理静态残差衰减 0.2–0.8 rad/s，无硬 gate；
- Stage5 3×3：Hit 56.18%、SpinOnly 43.31%、SpinMove 35.33%、Err 3.77°；
- MuJoCo 20ep：57.44% vs 1175 54.84%（+2.60pp，t=4.33），静态非劣；
- 产物：`runs/l40s_v8_exp013/lead_head_v2s2.onnx`；
- 1175 fallback：`runs/l40s_v8_exp006/1175_top3pad.onnx`。

## 3. 当前不做

- 不启动 1000–1600 iter 真长训练；
- 不再只训 actor_head / 不盲目长 PPO；
- 不使用 Top-3 raw、解析中心 lead、手工板感知 v1、Gate4/Soft gate 作为主方案；
- 不做 P1 实机测试、不部署任何新模型。

## 4. 可选后续（按优先级）

1. **DAgger 重采**：用 v2s2 策略采 0.5–5m 数据，重训 lead head；
2. **板相位/最佳板建模**：显式预测未来板位/相位，继续追 oracle lead 空间；
3. **若做 actor 微调**：必须冻结 backbone/normalizer/estimator/lead head，先小规模验证，且 eval 同时看 Stage5 + MuJoCo；EXP-014b 已证明只训 actor_head 不可行；
4. **实机**：先完成相机标定/OpenVINO/78 维视觉核验，再按 P1 协议；当前暂停。

## 5. 历史

B-1A/F v9、Top-3、Gate4、长训练评审：`sim/archive/`；审计证据：`runs/l40s_v7/audit/post_f_pending/`。
