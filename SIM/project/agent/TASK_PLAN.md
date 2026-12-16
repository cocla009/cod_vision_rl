# SIM 仿真任务计划

最后更新：2026-12-16（CST）  
当前基线与里程碑见 [进度](PROGRESS.md)。

## 1. 目标与范围

- **硬性范围：`0–5 m`**；`5 m` 以外作零样本 OOD 参考（ADR-016）。
- 安全红线：严格 `<= 20.0 Hz` 火控、Option A 底盘相对俯仰限位、每发 `[24.0, 25.0] m/s` 随机弹速、Actor 仅真实可观测 78 维输入、1 线程 CPU 推理 `< 1.0 ms`、`1175` 仅 fallback。
- 验收口径：Stage5 `0.5–5.0m` 3 seeds × 3 ep + 3-Seed 真实 35ms 闭环 Demo 套件（`C-09/C-10/C-11`）+ MuJoCo `20 ep/cell`。

## 2. 阶段现状

| 阶段 | 状态 | 说明 |
| --- | --- | --- |
| Phase 1：V3 Neural-Physics 突破（`v3.1 → v3.3`） | **完成并锁定（ADR-019）** | `v3.3` 将 Stage5 0–5m 从 `v2s2 56.18%` 推至 `87.94%`，MuJoCo 20ep 至 `80.92%`，成为现行正式仿真基线 |
| Phase 2：0–5m 专项与几何增强（`v3.4 → v3.6`） | **完成并归档** | 引入 `omega_vis`、45° 滞回、纯目标加速度/IMU、闭环 `p_hit_replay`、双板解析几何观测器 `G1` 与 $C_2$ 中心锚点 `G2` |
| Phase 3：V4 时序对齐与卡尔曼前端（`v4.0 → v4.1-fix`） | **完训并本地校验通过** | 落地 `P1a–P1d` + GPU 饱和引擎 + `2L GRU-320` + Kalata 卡尔曼 + `dt_aim_ff` + `Fire41`；`v3_final_ff12_tuned.onnx` 3-Seed 真实 35ms 闭环 **`90.6% (806/890)`**、Spin **`93.5% @ 17.2/s`**、CPU 1T **`0.632 ms`** |
| Phase 4 目录拆分 | 已迁移 | 协作文档独立维护，未执行功能回归 |
| Phase 6（延后）：V4 `P2` 14 维完整协方差 A2 vs A1 | **暂缓** | 规格已由 Codex 三轮审校定稿于 `V4_PHASE2_A2_EKF_SPEC_FOR_CODEX.md` |

## 3. 当前不做

- 不启动盲目长 PPO / 纯 `actor_head` 微调（EXP-014b 已证伪）；
- 暂不启动新一轮训练。
- 不覆盖任何历史归档模型（`v4.1(旧)`、`v4.0`、`v3.6–v3.2`、`v2s2`、`1175`）；

## 4. 历史

早期 `v2s2` / B-1A / F v9 / Top-3 / Gate4 / 长训练评审：`sim/archive/` 与 `runs/l40s_v7/audit/post_f_pending/`。
