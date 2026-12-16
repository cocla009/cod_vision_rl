# TASK_PLAN.md — RoboMaster RL 自动瞄准与火控仿真总计划

最后更新：2026-12-12 19:40（CST）

## 总体目标

构建面向 RoboMaster 步兵/哨兵（双 DM4310 v1.1 云台 + 海康 MV-CS016-10UC 6mm 相机 + 1 kHz 惯性系串级 PID）的端到端强化学习自动瞄准与火控系统，完整覆盖 **4×4 = 16 种己方×敌方运动组合**（静止 / 0~12 rad/s 恒速与正弦变速小陀螺 / 平移 / 复合）、**平地与 200~400mm 高地**、**步兵/哨兵/英雄三车型与正/长方形双半径 `(r1, r2)` 底盘**，保证 **严格 `<= 20 Hz` 射频上限 + 高命中率 + 高有效命中频次（HPS）**，并实现无缝 Sim2Real 迁移至 MOREFINE M9 Pro 纯 C++20 + OpenVINO 上位机。

---

## 当前主线：Accuracy-first Engineering Cycle（2026-12-12 起）

> B-1A/F v9 暂停为历史审计，不再阻塞工程实现；研究性 Confirmation 结论暂不宣称。安全红线不变（20 Hz、Option A、24–25 m/s、100% 合法 Sim2Real）。

- **Phase 0 诊断（1 周，不训练）**：距离分层（0–3/3–5.5/5.5–8m）、Top-K 覆盖（Top-1/2/3/4）、开火门控分解、Sim2Real 延迟/日志对比。
- **Phase 1 单点突破（2–3 周）**：根据诊断三选一——Top-3/4 观测重训、距离课程/开火奖励、belief/选板工程子集；每次只改一个变量。
- **Phase 2 Sim2Real 硬化（2–3 周）**：相机/云台/拨弹延迟系统辨识、域随机化、实机日志回放、小范围真机测试。
- **Phase 3 实机精度迭代**：标准化场景逐项打表，对比 v7 fallback/手动/其他自瞄，目标实机精度超过现有基线。
- **验收**：确定性 16 工况 + MuJoCo 4×4 + 实机标准场景；不以聚合训练 Hit/HPS 作为验收。

---

## 阶段拆解与验收标准

### 阶段 1：URDF 逆向标定与物理/感知仿真底座（已完成）
- [x] 解析 `果冻布丁总装配.urdf`，核验质量/惯量/质心/相机与 IMU 外参，确定 Option A 俯仰限位 `[-10.0°, +45.0°]` 硬 / `[-9.5°, +40.0°]` 软与 Yaw 连续旋转。
- [x] 实现 GPU 向量化模块：`DM4310GimbalSim`（1 kHz 串级 PID + 速度前馈 + 力矩-转速包线 + 背隙/摩擦/滑环）、`TargetAndEgoArena`（16 工况 + 地形 + 正/长方形底盘）、`BallisticsEngine`（3D 空气阻力 + 弹速 24~25 m/s 每发独立随机 + 4 板定向矩形求交）、`VirtualVisionPipeline`（CS016+6mm + Top-2 双板 + 异步变帧率 + 延迟 + PnP 退化）。
- [x] 通过 `tests/test_pipeline.py` 全部物理不变式校验。

### 阶段 2：非对称 GRU + 残差提前量 PPO 流水线与 5 阶段课程（已完成）
- [x] 持久化 GRU + 跳接 15 维 `EstimatorHead`（8× 加权监督 3D 弹道提前量与相对速度 `v_rel`）+ 残差提前量 Actor + 非对称 92 维 Critic。
- [x] 解耦 `est_optimizer`（防 KL 震荡）、分通道探索方差下限（`Std_fire >= 0.20` 防二值开关冻死）、晋级自动解冻与 `torch.compile` 加速（L40 达 `230k~340k FPS`）。
- [x] 5 阶段自适应双指标课程（同时考核 `HitRate` 与 `HPS` + 25% 低阶重放防遗忘）。

### 阶段 3：MuJoCo Sim2Sim 独立验证与交互黑匣子调试器（已完成）
- [x] 由 `robot_config.yaml` 自动生成 Z-up `rm_gimbal_clean.xml`，构建独立 1000 Hz MuJoCo 4×4（16 工况）Sim2Sim 验收基准。
- [x] 构建 Tkinter+PIL 双视角实时交互演练场（支持自车 `WASD` 云台相对驾驶、`Q/E` 小陀螺、空格/左键火控、3D 曳光弹与命中标记、以及自动 100 Hz JSONL 黑匣子日志）。

### 阶段 4：`v7` 终极双板模型云端 L40 训练与 Sim2Sim 终验（已完成，验收未通过）
- [x] `rsync` `v7`（60 维双板 + 全量 Bug 修复）代码到云端 L40（`120.209.70.195:30580`）。
- [x] 训练 `runs/l40s_v7`（32768 并发、1100 轮），tokens/权重已拉回；best 1175 fallback。
- [x] **验收结果：不通过**（详见 `TEST_RESULTS.md` 4~6）：
  - 确定性 16 工况（2 局/工况）：`Hit 46.8% / SpinHit 30.5% / HPS 9.2 / Err 3.90°`；
  - MuJoCo 4×4（4 局/工况）：`Hit 54.2% / HPS 10.8 / Err 2.04°`；`Static×Static 93.8%`，但 `Spin+Move×Spin+Move 18.8%`、`Move×Spin 26.4%`；
  - 训练聚合 `Hit 60.6%` 受 25% replay + 随机探索抬升，不能作为验收；
  - `MaxHz=20` 全部合规、Option A 限位正常；
  - **结论：1175 仅作 fallback，禁止部署；不再从 1950 盲续训。**

### 阶段 5：Belief-state POMDP 研究假设（F v8 = Major Revision；B-1A v9 待复核）
> 完整施工图见 [`BELIEF_POMDP_PLAN.md`](BELIEF_POMDP_PLAN.md)；唯一裁决 v1.8 见 [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md)；ADR-013 为可证伪假设，允许负结果。

- [~] **B-1A v9 证据审计（F v8 = Major Revision）**：Demo/资产已通过；F v8 P0 校准来源/顺序依赖/NaN/复杂度；v1.8 已排序、加 NaN/均值/预算；**P0 信任边界未实现**，`TRUST_BOUNDARY.md` 仅设计；v0.10 + protocol v1.8 + `test_protocol_rules_v7.log` 待 F v9。B0 仅协议修订/证据整理。
- [ ] **B-1B 简单基线/方法实验（暂停，独立研究周期）**：距离课程/遮挡增广/奖励/前端候选等；不得在本周期用来延长研究。
- [ ] **B0 协议/证据/仪表化（F v9 通过后）**：只做 Demo reset/`vis_plate2`/`ideal_in_top2`、距离分层、EKF baseline；完整方法比较暂停；EKF 前 N/A。
- [ ] **B1~B5（冻结）**：Belief 标签、BeliefHead、Belief-state Policy、Sim2Sim/Demo、C++/OpenVINO；B-1A 关闭且 B0 协议通过后才解冻；最终裁决只用 Confirmation + 协议第 4 节。

### 阶段 6：纯 C++20 实机接入与真机 Real2Sim 闭环（阻塞：等待阶段 5 B4/B5 达标）
- [ ] 在 MOREFINE M9 Pro 上启用 OpenVINO C++ 后端实测推理延迟（目标 `< 100 µs`）。
- [ ] 对接实车双板视觉检测线程与 MCU 1 kHz 串级 PID（含速度前馈）串口驱动。
- [ ] 靶场录包 `.rlaim` 回放核验，按需基于真机延迟/散布/摩擦实测微调 DR 范围。
