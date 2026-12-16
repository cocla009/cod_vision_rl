# 仿真工程决策（ADR）

> **当前有效：ADR-016（0–5m 硬指标）、ADR-019（Model A v3.3 最终仿真基线，含用户批准的 `75% 0.5–5.0m + 25% 5.0–8.0m` 训练配比与 80-ep 主口径/4-cell 双报统计协议）。** ADR-018（v3.2）与 ADR-017（v2s2）均已作为前代锁定基线只读归档，其禁止回退与实机部署暂停约束继续有效；ADR-014 是精度工程框架历史；ADR-015（Top-K）已废弃；ADR-013/B-1A 研究审计已暂停归档。历史决策保留在下方，仅作记录。

最后更新：2026-12-16（CST）

---

## ADR-001：URDF 坐标修正与 Option A 全局 360° 俯仰限位
- **决策**：将 SolidWorks Y-up URDF（`果冻布丁总装配.urdf`）旋转 `Rx(+90°)` 统一到标准 Z-up（`+X` 前、`+Y` 左、`+Z` 上、`+yaw` CCW、`+pitch` 向上）；Yaw 修正为无限连续旋转；Pitch 采用用户确认的 **Option A**：相对底盘硬限位 `[-10.0°, +45.0°]`、软限位 `[-9.5°, +40.0°]`（规避 `-11°` 拨盘底壁与 Yaw `15°~40°` 象限的橙色主控模块圆顶）。
- **禁止回退**：严禁放宽俯仰下限至 `< -10.0°` 或用惯性系绝对角代替底盘相对角限位（斜坡工况会打己方底盘）。

## ADR-002：固定 100 Hz 策略 + 1 kHz 真实 DM4310 串级 PID 速度前馈
- **决策**：策略严格固定 100 Hz 输出惯性系角增量 `[Δyaw, Δpitch]`（缩放 `0.20 / 0.15 rad`）与开火 logit；底层 `DM4310GimbalSim` 与 MuJoCo Sim2Sim 采用真实 RM 串级 PID 刚度（`Kp_yaw ∈ [90, 150]`, `Kd_yaw ∈ [5.0, 8.5]`, `Kp_pitch ∈ [45, 80]`, `Kd_pitch ∈ [1.5, 3.0]`）+ 基于连续 `yaw_des/pitch_des` 差分的 40ms 低通目标角速度前馈 `Kd * (omega_ff - omega)`（含 Option A 限位外推抑制）。
- **原因**：旧版 `Kp_yaw = 40` 无速度前馈（3 Hz 带宽）导致 0.4 rad/s 匀速追靶产生 `2.5°~3.5°` 稳态滞后，逼迫 Actor 学出脆弱的 `+5.99 * g_vel` 自举正反馈并在 6m 横移失速。
- **禁止回退**：严禁将 `Kp_yaw` 降回 `< 60` 或删除速度前馈 `omega_ff`。

## ADR-003：100% 合法 Sim2Real 残差提前量架构（Residual Lead Control）
- **决策**：`EstimatorHead` 接收跳接特征 `[obs_n, gru_feat]`（`60 + 128` 维），在 15 维监督目标中显式监督 100% 可观测的相对速度 `v_rel = tgt_v - ego_v` 与动作同量纲 3D 弹道提前量 `[lead_dyaw/0.20, lead_dpitch/0.15]`（施加 8× MSE 权重）；Actor 输出为 `clamp(est_lead.detach() + 0.35 * raw_residual, -1, 1)`，导出仍为单个纯真实传感器输入的 `actor_policy.onnx`。
- **原因**：纯端到端 PPO 在高速动靶 + 0.2s 换板跳变下会陷入 `cur_plate_dyaw == 0` 局部最优（`v3/v4/v5` 6m 横移全员 `0/7`）；残差结构将 3D 弹道解算交给凸监督学习，使 6m 横移瞄准误差直接从 `3.41°` 压至 `0.63°`。
- **禁止回退**：严禁去除 `est_lead.detach()` 残差底座或恢复旧 `/ 0.5` 稀释归一化；`est_lead` 必须 `.detach()` 避免高方差 PPO 梯度污染监督头。

## ADR-004：解耦监督优化器（防 KL 震荡）与分通道探索下限
- **决策**：PPO 5 个 epoch 仅优化 `pg_loss + v_loss - ent`，绝不中途改写 `estimator_head`（避免 `base_lead` 移动触发 `KL = 31.8`）；随后用独立 `est_optimizer` 以同步衰减学习率 `min(4e-4, max(1e-4, ppo_lr))` 温和更新 **1 epoch**；`log_std` 下限设为 `[-3.6, -3.6, -1.60]`（`Std_min ≈ (0.027, 0.027, 0.20)`），课程晋级时自动重新解冻至 `(0.06, 0.06, 0.30)`。
- **禁止回退**：严禁把 `est_optimizer` 固定在 `1e-3 × 2 epochs`（曾引发 Iter 460 `KL = 0.173` 反冲退化）；严禁把 `Std_fire` 下限降到 `< 0.15`（触发二值开火门梯度死亡）或抬到 `>= 0.35`（随机空弹压低训练 `Hit` 卡住晋级）。

## ADR-005：根治连续追踪云台双算 `fire_delay` 物理 Bug
- **决策**：`auto_aim_env.py`（及 `interactive_demo.py` / `sim2sim_mujoco.py`）计算瞬时理想瞄准参考 `compute_optimal_lead_target` 时传入 `zero_fd`（只提前 `ToF`），而实际射弹判定 `evaluate_shot_hit` 仍严格保留真实机械拨弹延迟 `fire_delay_s ∈ [28, 42] ms` 与云台角速度外推 `yaw0 + yaw_vel * fire_delay`。
- **原因**：连续追靶时云台在 35ms 拨弹延迟内自身已前进 `g_vel * fire_delay`（6m 处达 `+8.4 cm > 6.75 cm` 装甲板半宽）；参考角再加 `fire_delay` 等价于双算 `2 × 35ms`，导致连上帝视角 Oracle 在 6m 横移也仅命中 `29%`，修复后立刻跃升至 **`66%`**。
- **禁止回退**：严禁向 `compute_optimal_lead_target` 重新传入 `self.fire_delay_s`。

## ADR-006：防憋枪全距离开火平衡（`fire_miss_penalty_final = 3.2`）
- **决策**：`fire_hit_bonus = 8.0`、`fire_miss_penalty_final = 3.2`（300 轮退火）、`hesitation_penalty = 1.2`，对应盈亏平衡命中率 **`p* ≈ 25.8%`**；结合 3 尺度无死区瞄准奖励（`8.6° / 2.6° / 0.69°` 高斯 + `-1.5 * ang_err` 线性斜率）。
- **原因**：`miss_pen = 6.2`（`p* = 43.7%`）高于 5.5~8m 小装甲板带随机弹速+散布的物理命中上限（`35%~40%`），导致 `v6` 在 5.5~8m 即使瞄准 `0.36°` 圆心也 `0.0%` 开火。`25.8%` 使真盲区/换板（`< 10%`）依然停火，而 5.5~8m 与复合动靶果断高输出。
- **禁止回退**：严禁将 `fire_miss_penalty_final` 调回 `>= 5.5`。

## ADR-007：同帧监督对齐与 1 步 `prev_action` 对齐
- **决策**：`RMAutoAimEnv.step()` 在推进物理前先快照 `est_target_t` 返回给 `buf_est[t]`（严格配对 `obs_t`）；在调用 `_build_observations()` 构建 `obs_{t+1}` 之前更新 `prev_action = act`（严格 1 步滞后，与 MuJoCo / Demo / C++20 一致）。
- **禁止回退**：严禁返回推进物理后的 `self.est_target` 或在 `_build_observations()` 之后更新 `prev_action`。

## ADR-008：60 维双装甲板 Top-2 同时输入协议（`v7`）
- **决策**：前端对同一敌方 ID 所有可见装甲板按**正面性 `cos_inc` 降序**取前 2 块（排序口径由 ADR-012 更新），同时输入（`[0:18]` 板 1、`[18:36]` 板 2，每块含 `corners_norm(8) + pnp_pos/8(3) + pnp_rot6d(6) + valid(1)`；仅见 1 块时板 2 全清零且 `valid2 = 0`），总观测 `ACTOR_OBS_DIM = 60`、`CRITIC_OBS_DIM = 92`。
- **原因**：同时观察相邻两块垂直装甲板可在单帧直接几何约束长方形车体中心与 `(r1, r2, z1-z2)`，且在主板转至大偏角（PnP 易翻转）时无缝衔接次板，彻底消除切板盲区。

## ADR-009：面向正面优先的选板代价与精确变速积分
- **决策**：最优击打板代价函数为 `cost = -cos_inc + 0.04 * ang_err`（杜绝死磕 60° 侧板）；变速小陀螺采样约束 `|w0| <= w_max - amp` 保证 `predict_armors_at()` 解析正弦积分与 `step()` 100% 精确一致；`evaluate_shot_hit` 使用 `16/20` 步 RK2 提升远距碰撞精度。

## ADR-010：课程晋级门槛与 `miss_pen = 3.2` 奖励均衡对齐（2026-12-11 23:55）
- **背景**：`l40s_v7` 在 Stage 2 训练 470 轮，`Err = 1.43°~1.55°`、`HPS = 13.6/s`（历史最佳），但带训练噪声的 `Hit` 稳定在 `69%~70%`、`SPS = 19.4/s`。原因是 `miss_pen = 3.2`（`p* ≈ 25.8%`）下，开火头理性地对命中概率 > 26% 的帧都开火，而旧晋级门槛 `76%` 是按 `miss_pen = 6.2`（`p* ≈ 43.7%`）时代设定的，两者矛盾，导致永远卡在 Stage 2。
- **决策**：晋级门槛改为 Stage 2 `68% & 12.5 HPS`、Stage 3 `62% & 10.5 HPS`、Stage 4 `58% & 9.5 HPS`（命中率门槛下调，有效输出 HPS 门槛上调）。
- **禁止回退**：不得在 `miss_pen <= 3.5` 时把 Stage 2 门槛拉回 `>= 74%`，否则奖励均衡点达不到门槛，课程会卡死。

## ADR-011：Stage5 硬工况加权 + 确定性 16 工况评估选模（2026-12-12）
- **决策**：
  - Stage5 按 `[Static, Spin, Move, Spin+Move]` 加权采样：目标端 `[0.25, 0.30, 0.10, 0.35]`，自车端 `[0.25, 0.25, 0.15, 0.35]`，重点覆盖 Spin / Spin+Move，同时保留 25% 静态精度；
  - 每 25 个 Stage5 迭代，在独立 16 并发 eval env 上跑 **确定性 action-mean 16 工况**（3s/工况），按 `score = 100*Hit + 50*SpinHit + 2*HPS - 5*Err` 保存 `best_policy.pt`；
  - 续训恢复 `best_score` / `best_eval_score`；Stage5 续训启动时先评估 loaded checkpoint 作为 baseline，避免首轮覆盖旧 best；
  - 新增 `train/eval_deterministic.py`（训练内回调）与 `verify/eval_deterministic.py`（离线验收/模型对比）。
- **原因**：`l40s_v7` 聚合训练 `Hit 60.6%` 受 25% 早期 stage replay + 随机探索抬升；确定性 16 工况只有约 35% Hit。此前单环境 6s 评估的静态 `92.5%` 是单局偶然值，16 并发评估静态约 56%~60%，与 MuJoCo `52.9%` 一致，说明模型整体偏弱，而不是 Sim2Sim 静态 bug。
- **禁止回退**：禁止用聚合训练 `Hit/HPS` 作为部署验收；禁止移除确定性 eval 选模；Stage5 权重不得把 Static 权重降到 0（会进一步丢失静态精度）。

## ADR-012：Top-2 选板改为正面优先（`cos_inc`）（2026-12-12）
- **决策**：前端对同一敌方 ID 所有可见装甲板按正面性 `cos_inc = < -view_dir, armor_normal >` **降序**排列：最正对相机的板为 slot 1，次正对为 slot 2；像素中心距离仅作为 `cos_inc` 近似相等时的 tie-break。同步更新 `sim/virtual_vision.py`、`verify/sim2sim_mujoco.py`、`deploy_cpp` 视觉契约与设计文档；`v7` 模型需从 1150 重新精调。
- **原因**：2026-12-12 demo 黑匣子实测，Spin 模式下“离图像中心最近的板”与“弹道最优板”不一致 **79.5%**（2405/3026 帧），命中率仅 47.3%；Strafe 模式不一致仅 **7.1%**，命中率 69.3%。中心排序在小陀螺旋转、两板同时可见时 slot 频繁交换，模型无法判断该打哪块板；正面优先与弹道最优代价 `-cos_inc + 0.04*ang_err` 高度一致，且旋转时顺序稳定。
- **禁止回退**：不得把“按图像中心距离”恢复为主排序键；实车视觉前端必须按 PnP 法线计算 `cos_inc`（像素距离仅 tie-break）。

## ADR-013：Belief-state POMDP 研究假设（Revision 11，2026-12-12）
- **Revision 3（16:50）**：接受第二轮复审。唯一裁决规则迁移到 [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md)；删除三套互相冲突的 kill criteria；条件 Bayes 改为探索性诊断、不作硬门禁；B-1 拆为 **B-1A 最小证据审计（Go）** 与 **B-1B 方法实验（暂停）**；B1~B5 冻结。
- **Revision 4（17:30，F v1）**：Codex F 裁决 **Major Revision**，B-1A 不关闭。P0：Demo 分模式表跨不连续片段重复计数；已用逐帧增量修正为 **Static 88.6% / Spin 41.2% / Strafe 36.8%**（合计 1004/423/73.51s），旧 56.2/41.9/37.8 作废。P1：执行片段应为 5 个（行 1/701/812/1202/1702），资产索引/评估 ID 待补。P2：快照 vs 复算/实现状态已分离。协议 v1.1 增加 Confirmation registry/全排除/Spin 分组/功效不足规则；B0 暂停，B-1B/B1~B5 冻结，待 F v2。
- **Revision 5（17:40，F v2 Minor）**：F v2 = **Minor Revision**，P0 重复计数关闭，B-1A 暂不关闭。已修：零分母统一 N/A（mode 3 + 8/14 片段 JSON `null`）、首段时长 37.27s、撤回 Demo 模式优劣结论、registry 补完整 SHA/exec 片段/56.57 仅 ONNX/撤回“独立复测”；协议 v1.2 判定顺序 = **有效性 → 证据充足性 → CI vs MMD**，两臂共同纳入集合，空组 N/A，3 seeds 仅描述性。`test_protocol_rules_v1.log` 13/13、`test_pipeline_v3.log` PASS。B-1A 待 F v3；B0/B-1B/B1~B5 继续冻结。
- **Revision 6（17:55，F v3 Major）**：F v3 = **Major Revision**，B-1A 不关闭。新 P0：裁决函数允许 3 次描述性评估判 SUPPORTED；倒置/NaN/半宽不一致区间仍判 SUPPORTED；计划 10 次、执行 11 次仍判 SUPPORTED。已修：v1.3 `ConfirmationRecord` 资格门（data_role/prospective/registry/usage log/一次性访问/seed 列表/预算相等）；CI 有限/有序/非退化/越界/半宽一致校验；配对差功效（`s_d`、`delta_alt`，真差=MMD 时约 2.5%，不是 80%）；运行级共同集合；`paired_bootstrap.py` 生成 CI。`test_protocol_rules_v2.log` 27/27。B0 仅协议修订/证据整理；B1~B5 冻结；待 F v4。
- **Revision 7（18:20，F v4 Major）**：F v4 = **Major Revision**，B-1A 不关闭；F v3 反例已通过。新 P0：重复 seed 仍算独立、外部 CI/点差可来自另一批数据、`mmd_pp=1`/`alpha=0.20`/`target_power=0.50` 可覆盖协议。已修：v1.4 `decide_primary(runs, ConfirmationRecord)` 从同一批运行计算共同集合、逐运行点差与 CI；`planned_seeds`/`actual_run_seeds`/`actual_run_ids` 唯一且一致；每运行两臂 16 个唯一单元；协议常数固定（MMD=5、alpha=0.05、power=0.80、n_boot>=10,000、运行数>=2）；`paired_bootstrap_v2` 拒绝不合规参数。`test_protocol_rules_v3.log` 27/27。B0 仅协议修订/证据整理；B1~B5 冻结；待 F v5。
- **Revision 8（18:30，F v5 Major）**：F v5 = **Major Revision**，B-1A 不关闭；F v4 反例通过。新 P0：ID 集/seed 集分开比较导致互换 seed 仍 SUPPORTED；`hits>shots` 仍可判 SUPPORTED；2 次运行区间误支持 12.5%。已修：v1.5 `RunProvenance` 逐对 `(run_id, seed)` + 两臂资产/运行产物/usage log SHA；筛选前校验计数有限/非负/`hits<=shots`；`MIN_RUNS=8` + `CalibrationRecord`（false support<=0.025、coverage>=0.95、n_simulations>=10,000、artifact SHA）；非有限功效参数 INVALID；`paired_bootstrap_v3`。`test_protocol_rules_v4.log` 33/33。B0 仅协议修订/证据整理；B1~B5 冻结；待 F v6。
- **Revision 9（18:40，F v6 Major）**：F v6 = **Major Revision**，B-1A 不关闭；F v5 反例通过。新 P0：运行摘要未绑定 RunCells 内容/两臂资产；校准产物可自报；8 次运行分布误支持下界 12.16%。已修：v1.6 `run_content_sha256` + 模型/基线资产绑定；`CalibrationRecord` 记录 N/n_boot/seed/alpha/MMD/分布/false support 下界/artifact；`interval_calibration.py` 枚举 254 样本；数值范围/原因码；`test_protocol_rules_v5.log` 38/38。B0 仅协议修订/证据整理；B1~B5 冻结；待 F v7。
- **Revision 10（19:05，F v7 Major）**：F v7 = **Major Revision**，B-1A 不关闭；F v6 反例通过。新 P0：校准仍由调用方声明、仅换摘要可通过；8 次运行自报 2%/下界 0 仍 254 样本 SUPPORTED；运行/访问摘要来源未核验。已修：v1.7 校准由入口 `exact_false_support` 重算（离散分布/多重集）；校准/运行/访问摘要规范化绑定；`MIN_RUNS=12`（F 分布 N=12 4.38% 拒绝，对称三联 2.12% 通过）；数值边界；`test_protocol_rules_v6.log` 40/40。B0 仅协议修订/证据整理；B1~B5 冻结；待 F v8。
- **Revision 11（19:40，F v8 Major）**：F v8 独立复核 = **Major**，B-1A 不关闭；确认 P0（退化 `(5,5)` 分布可通过）与顺序依赖（同一批 12 条记录重排 INCONCLUSIVE→SUPPORTED）。已修：v1.8 排序后 bootstrap/校准；NaN/coverage/均值=MMD；枚举预算；类型/非法计数；冻结文件恢复 42/42；**P0 信任边界仍未实现**，`TRUST_BOUNDARY.md` 仅为设计。`test_protocol_rules_v7.log` 48/48。B0 仅协议修订/证据整理；B1~B5 冻结；待 F v9。
- **决策**：将 belief-state POMDP 作为**可证伪研究假设**（阶段 5；B-1A/B0~B5，B1~B5 冻结），不是已确定目标架构；保留 POMDP 研究问题，撤回未证实的“学习型表示充分性/架构必要性/最优性”声明。允许最终结论是“RL 替代 EKF 未获支持”。
- **架构假设**：
  - **Layer 1 Belief Updater**：整车刚体状态 + 运动模式 + 可见性/遮挡的 Bayes belief；结构化先验（WUST 式整车 EKF）+ IMM/粒子/多假设 + JPDA/Viterbi 关联 + 学习型观测/噪声（KalmanNet/DPF）；输出分布/多假设，不只点估计；
  - **Layer 2 Belief-state Policy**：在 belief 上做离散选板 + 多步未来板位 + 残差 yaw/pitch + 开火门控；训练期用特权 Critic/RMA，部署只输入真实传感器；
  - **Layer 3 Safety**：保持 100 Hz 策略 + 1 kHz PID + 20 Hz 硬门 + Option A 限位/NaN/看门狗。
- **监督口径**：用仿真真值（整车状态、多步未来板位、下一块最优板、可见性）训练；EKF 仅作 baseline/teacher/对照。蒸馏 EKF 通常会限制学生，但“不能超过教师”不是严格定理；GT 监督也不保证超过 EKF，必须独立实验。
- **理论声明分层**：
  - 精确 POMDP belief 是充分统计量：**定理**；
  - 有限维神经 `z_t=f_θ(h_t)` 保留全部决策信息：**未证明的经验假设**；
  - KF 在线性高斯下精确；**EKF 是局部线性化近似**，无全局最优保证；PF/IMM/JPDA 是近似；
  - 学习型 belief 超过具体工程 EKF：**可证伪假设**，需独立、分场景、统计显著对比。
- **B-1A 前置**：只做资产身份、历史日志、样本审计、统计协议、预注册、独立复核（1~3 天、零新增大模型训练）；B-1B 简单基线/方法实验暂停，作为独立研究周期；不得用“继续找简单方法”延长本周期。
- **原因**：
  - demo 73.5s 整体 `Hit 42.1%`（F 修正后逐帧增量：Static 88.6% / Spin 41.2% / Strafe 36.8%；旧 56.2/41.9/37.8 已作废）；模式 3 仅 4 帧、Strafe 占 54%、`use_dr=false`，不能称为“四模式均衡验证”；**分模式计数只作发生帧口径，不作模式优劣判断**；
  - Spin 下最优板在 Top-2 仅 **72.8%**、slot1 仅 **50.6%**——这是**当前 Top-2 候选覆盖统计，不是 EKF baseline**；EKF baseline 在 B0 前 N/A；
  - 1175 的 `64.42` 是**选择集最高分**，另行 2 局复测，独立性未验证 `61.03`/ONNX `58.58`（seed/原始文件未嵌入）；31 次未超只说明这一轮训练，不证明架构上限；
  - 在本次检索范围内，开源自瞄几乎全是传统 CV+PnP+EKF，未发现成熟的 RL 云台自瞄；有参考价值的工程实现包括 WUST 整车 EKF、JPDA+Viterbi、KalmanNet/DPF、DreamerV3/RSSM、RMA。
- **全流程**：见 [`BELIEF_POMDP_PLAN.md`](BELIEF_POMDP_PLAN.md)（B-1A 最小证据审计 Go；B-1B 方法实验暂停；B0 仅协议/仪表化；B1~B5 冻结）与唯一裁决 [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md) **v1.8**。
- **终止规则**：唯一版本见 [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md) **v1.8**。预算结束时四选一：**SUPPORTED / OPPOSED / INCONCLUSIVE / INVALID**；INCONCLUSIVE 也结束本周期；不得用“未显著失败”继续；不得在本周期改 MMD/主要终点/数据角色/门禁；条件 Bayes 只作探索性诊断，不作否决。
- **数据角色**：Development / Selection / Confirmation 分离；Confirmation 只用一次，访问需登记；被用于修改方案的 holdout 自动降级为 Selection。
- **禁止回退**：
  - 禁止在部署 Actor 输入中加入特权量；真值标签只允许训练期使用；
  - 禁止把“纯 PPO 加轮数”当作方案；B-1A/B2/B3 门禁未过不得进入下一阶段；
  - 禁止从已退化的 Iter 1950 盲续训；1175 仅作 fallback；
  - 禁止用聚合训练 `Hit/HPS` 或单次选模最高分作为验收；必须含独立 held-out、多 seed/CI、micro/macro、确定性 16 工况、5.5~8m、遮挡/换板、分模式 Demo；
  - 禁止用 Demo 分模式表判断模式优劣；禁止两臂不同纳入集合的均值差、把空组/零分母记 0、把 3 个评估 seed 当作 Confirmation；禁止把 56.57 关联到 PT；
  - 禁止把无效区间（倒置/NaN/退化/半宽不一致）、超预算执行或真差=MMD 的功效计划送入裁决；禁止把 3 次描述性评估补登记为 Confirmation；
  - 禁止重复 seed 作为独立运行、外部 CI/点差与运行数据脱钩、覆盖 MMD/alpha/power/n_boot、重复或缺失单元；
  - 禁止 ID/seed 分开比较、缺 `RunProvenance`、`hits>shots`、<8 运行或无校准记录进入确认裁决；
  - 禁止运行内容摘要/两臂资产不绑定、校准产物自报、8 次运行 12.16% 误支持下界通过；
  - 禁止校准/运行/访问仅换格式合法摘要、N<12、校准分布未重算；
  - 禁止依赖输入顺序、NaN/非有限校准、均值≠MMD 的校准、无独立锚的 registry 声明；
  - 不得借本 ADR 回退 ADR-001（Option A）、ADR-002（100 Hz/1 kHz）、20 Hz 火控、`[24,25] m/s` 随机弹速与 100% 合法 Sim2Real。

## ADR-014：Accuracy-first Engineering Cycle（2026-12-12）

- **决策**：项目主线从“B-1A 研究证据审计”切换为“**实机精度 + Sim2Real**”。B-1A/F v9 暂停为历史审计，不再作为 B0/B1~B5 的阻塞门；研究性 Confirmation 结论暂不宣称。
- **主目标**：在标准化场景（静止/小陀螺/横移/复合/远距/换板/遮挡）上提高实机 Hit/HPS、降低 Err 与 Sim2Real gap，最终实机精度超过现有自瞄基线。
- **验收指标**：
  - 离线：确定性 16 工况 macro/micro Hit、SpinOnly/SpinMove、HPS、Err；MuJoCo 4×4；
  - 实机：标准化场景 Hit/HPS/Err、20 Hz 合规、Option A 限位、延迟与安全门控；
  - 不以聚合训练 Hit/HPS 作为验收。
- **工作顺序**：Phase 0 诊断（距离分层、Top-K 覆盖、开火门控、Sim2Real 延迟）→ Phase 1 单点突破（观测候选/奖励课程/belief 子集三选一）→ Phase 2 Sim2Real 硬化（系统辨识、DR、实机日志）→ Phase 3 实机精度迭代。
- **解冻范围**：允许 B0 仪表化、EKF baseline、观测/候选、奖励/课程、belief 工程子集与实机部署前置工作；不要求先完成 F v9。B-1A 仍标记“未关闭/暂停”，但不再阻塞工程实现。
- **保留红线**：ADR-001 Option A、ADR-002 100 Hz/1 kHz、20 Hz 火控、24–25 m/s 随机弹速、100% 合法 Sim2Real、未通过实机安全验证前禁止部署；1175 仅 fallback。
- **研究声明**：本周期结果只作工程精度结论；若未来要发表“RL 优于 EKF”的确认性研究结论，再恢复 Confirmation/独立复核流程，不得复用本周期数据。

## ADR-015：观测候选从 Top-2 扩到 Top-K（已废弃，2026-12-14）

- **状态**：已被 ADR-017 取代。Top-3 raw、Top-4 均未作为最终方案；当前最终为 78 维 tri-plate + 残差 lead head。
- **历史决策**：允许评估 Top-3/Top-4 候选，作为 Spin 覆盖瓶颈的候选方案。

- **决策**：允许评估 Top-3/Top-4 候选，作为 Spin 覆盖瓶颈的候选方案；是否采用由 Phase 0 覆盖诊断与重训结果决定。
- **约束**：若采用，需同步 ONNX 输入维度、C++/OpenVINO 契约、60 维→新维度、仿真/实机视觉一致；未验证前不替换默认部署模型。
- **原因**：Spin 下弹道最优板在 Top-2 仅 72.8%，slot1 仅 50.6%；约 27% 帧最优板不在候选内，单靠 slot 选择无法解决。

## ADR-016：精度优先级限定 0–5m（2026-12-13）

- **决策（用户明确要求）**：**5m 以内必须准；5m 以外没有硬性要求**。0–5m 的 Hit/HPS/Err 是主验收指标；5.5–8m/8m+ 只作参考，不得为了远距牺牲 5m 内精度。
- **影响**：
  - G1 主指标改为 0–5m 确定性 16 工况（按距离截断）3 seeds × 2 episodes；
  - 距离加权实验 EXP-003（30% 5.5–8m）与目标相反，已停止；
  - 后续奖励/课程/观测/选板实验优先优化 0–5m，尤其是 Spin/SpinMove/换板/遮挡；
  - 1175 仍为 fallback；默认部署模型不变。
- **保留红线**：ADR-001 Option A、20 Hz 火控、24–25 m/s 随机弹速、100% 合法 Sim2Real；未过实机安全验证禁止部署。

## ADR-017：v2s2 最终 0–5m 方案（2026-12-14）

- **决策**：锁定 v2s2 为最终 0–5m 方案，不启动 1000–1600 iter 真长训练。
- **结构**：
  - 78 维 tri-plate actor（soup α=0.75，1175 + EXP-005 插值）；
  - 残差 plate-aware lead head：`est_lead + head`，输入 78 obs + GRU feat + est[:13] + 真实 Top-3 板特征；
  - 最后一层零初始化；训练用输入噪声/Huber/静态 L2；
  - 推理静态残差衰减 0.2–0.8 rad/s；无硬 gate。
- **指标**：Stage5 3×3 Hit 56.18%、SpinOnly 43.31%、SpinMove 35.33%、Err 3.77°；MuJoCo 20ep 57.44%（+2.60pp vs 1175，t=4.33），静态子集 +0.23pp（t=0.51，未检出显著差异；原标“非劣”，未拒绝零假设不构成正式非劣性证明）。
- **产物**：`runs/l40s_v8_exp013/lead_head_v2s2.onnx`（78 维）；1175 fallback `1175_top3pad.onnx`。
- **禁止回退/重复**：
  - 不用 Top-3 raw、解析中心 lead、手工板感知 v1、Gate4/Soft gate 作为主方案；
  - 不在未冻结 backbone/normalizer/estimator/lead head 时做 actor 微调；
  - PPO 训练若使用 lead head，rollout 与 `evaluate_sequence` 必须同时启用；
  - 不部署、不上实机，P1 协议暂停。
- **后续可选**：DAgger 重采 + lead head 重训 / 板相位建模；需重新走实验门禁。

## ADR-018：Model A v3.2 升级为 0–5m 最终仿真基线（2026-12-14）

- **状态**：**已生效（仿真基线）**；本决策不构成实机部署授权，P1 实机协议暂停状态不变。
- **决策**：采用 **Model A v3.2（Neural-Physics 4-Plate Hybrid）** 替代 `v2s2` 作为最新 0–5m 仿真基线；`v2s2` 与 `1175_top3pad.onnx` 保持只读归档不覆盖。
- **ADR-016 例外批准（用户 2026-12-14 审批）**：允许在 `v3.2` 闭环微调阶段混入 **`10%` 的 `5.0–7.5 m` 边界保护样本**（主体仍 `90%` `0.5–5.0 m`），用于消除 MuJoCo `0.8–7.5 m` 远距外推退化；实测同时提升了 `0.5–5.0 m` 主指标。
- **验收口径（用户 2026-12-14 冻结）**：
  - 低转速/非旋转（Static / Move 目标）保持高 HPS（Stage5 NonSpHPS $\ge 14.43\text{/s}$）；
  - 高转速（Spin / SpinMove 目标）允许降频换高 Hit%，但最差 Spin 单元 `MinSpHPS > 3.0/s`；
  - MuJoCo `target=Static` 正式单侧非劣边界 $\delta_{\text{NI}} = 1.5\text{pp}$（95% 置信下界 $> -1.5\text{pp}$）。
- **核心实测结果**：
  - Stage5 `0.5–5.0 m`（3×3）：Hit **83.75%**（+27.57pp vs v2s2）、SpinOnly **72.80%**、SpinMove **68.84%**、NonSpHPS **15.02/s**、MinSpHPS **4.50/s**；
  - MuJoCo `20 ep/cell`（`0.8–7.5 m`）：Hit **78.76%** vs v2s2 57.45%（**+21.32pp，t=6.53**）、Spin **+31.86pp（t=22.32）**、MinSpHPS **3.07/s**、Static 80 回合配对均值 **+3.03pp**（单侧 95% 下界 **`-1.42pp > -1.5pp`** ✅；`≤5m` 51 回合均值 **+8.53pp，t=+3.67** ✅）；
  - 工程红线：ONNX 10 步循环差 `5.10e-06`、单线程 CPU ORT `0.386 ms`、MaxHz `20.0`、Pitch `[-9.55°, +29.21°]`、C++ 动态 `h_dim` 编译通过、`tests/test_pipeline.py` & `tests/test_v3_pipeline.py` 全过。
- **产物**：`runs/v3_model_a_v32/v3_final.onnx`（SHA `5055786bfe3b5c46116c8c42e54612c610da404df016c314701a7879e693ffaa`）。

## ADR-019：Model A v3.3 升级为最新仿真基线（2026-12-14）

- **状态**：**已生效（仿真基线）**；本决策不构成实机部署授权，P1 实机协议暂停状态不变。
- **决策**：采用云端 NVIDIA L40 训练并完成三重验收的 **Model A v3.3** 替代 `v3.2` 作为最新仿真基线；`runs/v3_model_a_v32/`、`runs/l40s_v8_exp013/lead_head_v2s2.onnx` 与 `runs/l40s_v8_exp006/1175_top3pad.onnx` 全部只读保留不覆盖。
- **用户批准的冻结条款（`V32_DEMO_DIAGNOSIS_AND_V33_PROPOSAL.md` C-08/C-09/C-10）**：
  - `C-08` 统计口径：MuJoCo `target=Static` 双报 **80 回合配对（主口径，单侧 95% 下界 $> -1.5\text{pp}$）** 与 **4 单元配对（副口径）**；
  - `C-09` 范围例外：V3.3 训练距离配比批准为 **`75% 0.5–5.0 m + 25% 5.0–8.0 m`**，同时维持 `0.5–5.0 m` Stage5 3×3 不得低于 `v3.2` 的主验收约束；
  - `C-10` 算力规模：云端 L40 每轮 `12,288` 条 × 300 步（4 轮共 `1,475 万`帧，全序列 BPTT + 3 轮闭环 DAgger）。
- **核心架构与训练升级**：
  - **陀螺仪补偿帧间视觉速度差分**（`compute_vis_diff_sequence`，8 维 cache 并入 `h_in/h_out`，`flat_hidden=520`，100% 合法 Sim2Real，无世界 Yaw，自车旋转静态误差 `0.0000 m/s`）；
  - **距离自适应开火阈值** $\tau(\hat d) = \text{clip}(\tau_{\text{near}} - s \cdot \max(\hat d - d_0, 0), \tau_{\min}, \tau_{\text{near}})$，零重训扫描锁定 `(tau_near=0.68, d0=4.2, slope=0.120, tau_min=0.24)`；
  - **急转课程 + 难例加权 + $\omega$ 动力学一致性**：40% 环境注入密集 180° 急转折返、高加速度帧 `2.5×` 加权（`l_ar 0.3→1.5`、`l_w 2.5→5.0`）、相邻帧 $\Delta\omega/\Delta t \approx \dot\omega$ 一致性损失。
- **核心实测结果（全部留档于 `runs/v3_model_a_v33/`）**：
  - **Stage5 `0.5–5.0 m`（3×3）**：Hit **87.94%**（+4.19pp vs v3.2 / +31.76pp vs v2s2）、SpinOnly **83.78%**（+10.98pp）、SpinMove **73.30%**（+4.46pp）、NonSpHPS **16.07/s**、MinSpHPS **6.15/s**、AllHPS **12.02/s**、Err **3.48°**；
  - **Stage5 `5.0–8.0 m`（3×2）**：Hit **70.77%**、AllHPS **9.91/s**、NonSpHPS **14.15/s**、SpinOnly **57.07%**、SpinMove **52.51%**、MinSpHPS **4.53/s**、Err **1.18°**；
  - **MuJoCo `20 ep/cell`（`0.8–7.5 m`）**：Hit **80.92%**、NonSpHPS **16.80/s**、MinSpHPS **5.83/s**（vs v3.2 3.07/s）、MaxHz **20.0**、Pitch **`[-9.5°, +29.8°]`**；
    - 配对 vs `v3.2`（78.76%）：**+2.16pp（t=1.50）**；Static 80-ep **`+7.50pp`（95% 下界 `+3.82pp > -1.5pp` ✅）**；Static 4-cell **`+3.76pp`（95% 下界 `-0.35pp > -1.5pp` ✅）**；
    - 配对 vs `v2s2`（57.45%）：**+23.48pp（t=8.52）**；Spin **+31.92pp（t=17.50）**；Static 80-ep **`+10.54pp`（95% 下界 `+7.01pp > -1.5pp` ✅）**；Static 4-cell **`+10.72pp`（95% 下界 `-1.05pp > -1.5pp` ✅）**；
  - **固定种子 C-13 Demo 复测（3 seeds，`use_dr=True / False`）**：
    - `Spin_4.5m_7.5rad`：`|w_err|` `0.27 / 0.23 rad/s`（vs v3.2 `0.50 / 0.49`）、Hit **`70.1% / 64.5%`**（vs v3.2 `55.8% / 55.1%`）、HPS `7.98 / 6.93/s`；
    - `Strafe_SharpTurns`（~5.9m）：Hit **`59.5% / 57.4%`**（HPS `11.15 / 10.88/s`）、急转 `revP90` **`0.91° / 1.23°`**（vs v3.2 `1.86° / 1.50°`）、yaw 偏置 `-0.04°`；
    - `SpinStrafe_5_8m`：20s **`141.3 / 133.7 发`**（vs v3.2 `13.7 / 9.7 发`）、HPS **`2.28 / 2.13/s`**（vs v3.2 `0.22 / 0.18/s`）；
  - **工程校验**：ONNX 10 步循环差 **`1.94e-06`**（`< 1e-5`）、单线程 CPU ORT 空载延迟 **`0.344 ms`**（P95 `0.373 ms`、P99 `0.395 ms < 0.5 ms`）、C++ 动态 `h_dim=520` 编译通过、`tests/test_pipeline.py` & `tests/test_v3_pipeline.py` 全过。
- **产物**：`runs/v3_model_a_v33/v3_final.onnx`（4.83 MB 单文件，SHA `4637a14007a15f2fdbb51b32db73f8bebdbf4f713c7b3fc4935192e74098943c`）。

---

## 预训练范围与算力授权记录：V3.4 提案前置决策（2026-12-14 22:52 CST）

- **性质说明**：本条为 **V3.4 提案（`V33_DEMO_DIAGNOSIS_AND_V34_PROPOSAL.md`）的前置范围/算力/火控偏好审批记录**，**不是**新基线生效 ADR；当前生效仿真基线仍为 `ADR-019`（Model A v3.3），P1 实机协议暂停状态不变，V3.4 尚未修改网络/训练代码、尚未启动训练。
- **用户批复原文（2026-12-14 22:52 CST）**：`1.我希望的是更聚焦0-5m,可以给到100%的权重(暂时不考虑远距离了)。2.那就直接从云端训练。3.按照你的推荐。`
- **对应冻结条目**：
  - `C-13`（训练距离配比）：`100% 0.5–5.0 m`（严格回归 `ADR-016`，暂不考虑 `>5m` 远距权重）；
  - `C-14`（训练算力与起训方式）：云端 NVIDIA L40 从头 4 轮训练（`12,288` 条/轮 × 300 步 × 4 轮）；
  - `C-15`（火控保守度偏好）：采纳推荐方案 A（`tau_min >= 0.45`，严控低胜率空弹，并严格保留 `ADR-018` `C-06` 的 `NonSpHPS >= 14.43/s` 与 `MinSpHPS > 3.0/s` 不做修订）。

---

## 预训练范围与算力授权记录：V3.5 提案前置决策（2026-12-15 01:55 CST）

- **性质说明**：本条为 **V3.5（`M1–M5`）前置范围与算力审批记录**，**不是**新基线生效 ADR；当前生效仿真基线维持 `ADR-019`（Model A v3.3），`runs/v3_model_a_v34/` 保留只读归档，P1 实机协议暂停状态不变。
- **用户批复原文（2026-12-15 01:55 CST）**：`1.100%0-5m。2.云端在线。3.没听懂啥意思按照你理解的来。等你做完代码更新，要到云端进行长时间训练的时候(我希望这个可以较长时间的训练)，我希望你告诉我，并给我一个大致训练时间，我会给云端定时关闭`（此前批复采纳方向 2 `M5` 物理预测步与异方差不确定性，不采纳人工守窗预瞄方向 1）。
- **对应冻结条目**：
  - `C-13`（训练距离配比）：`100% 0.5–5.0 m`（严格遵守 `ADR-016`，MuJoCo 评估继续双报全段 `0.8–7.5m` 与域内 `<=5.0m`）；
  - `C-14`（训练算力与规模）：云端 NVIDIA L40 从头长周期训练（5 轮 × `16,384` 条/轮 × 300 步，Round 0 + 4 轮闭环 DAgger，约 `2,458 万`帧，并在启动首轮后向用户汇报实测 ETA 供定时关机）；
  - `C-15`（V3.4 处置）：暂维持 `ADR-019` (`v3.3`) 为当前生效基线，保留 `v3.4` 只读归档，待 V3.5 完整验收后统一升级；
  - 架构纳入：`M1`（纯目标加速度 `a_tgt_L` + 水平系去重力 `a_imu_L`）、`M2`（闭环轨迹回放 `p_hit_replay`）、`M3`（正面性门控迟滞 `front_gate` + 训推一致）、`M4`（`E:Move/E:SM` 与变速陀螺强化）、`M5`（零参数水平系物理预测-新息前置滤波 `vis_kin_prior` + 梯度解耦异方差不确定性 $\hat\sigma_t$）。

---

## 候选工程迭代与防回退硬红线记录：V3.6 → V4.0 → V4.1-fix（2026-12-15 ~ 2026-12-16）

- **性质说明**：本节汇总 V3.6 / V4.0 / V4.1-fix 期间已实测验证的关键架构决策与排雷红线；**当前正式锁定仿真基线仍维持 `ADR-019`（Model A v3.3）**（尚未正式签署 ADR-020），P1 实机协议保持暂停，所有历史模型只读归档。
- **已验证架构与数学红线（禁止回退）**：
  1. **V3.6 几何观测与中心锚点（`G1 + G2 + G3`）**：双板解析几何观测器 + $C_2$ 无割线自洽中心锚点显著消除长方形底盘 `{0,2}/{1,3}` 命中断崖（`Pair{0,2} +18.6pp`）。
  2. **V4.0 时序与不变性底座（`P1a + P1b + P1c + P1d` + GPU 饱和引擎）**：5 槽位先读后写曝光对齐环 + 正面度加权全板四阶矩 $m_4$（含 `~m4_now_ok` 同步清零防 2× 失步）+ 平滑 Singer $B_\tau(0.18)$ + $C_2$ 商空间无割线损失 + BF16/FP32 物理隔离与因果预计算（`4.91×` 实测提速，预计算等价差 `0.00e+00`）。
  3. **V4.1-fix 反塌缩双红线（已写入 `tests/test_v3_pipeline.py` 永久单测）**：
     - **严禁在 `obs_embed` 与 `state_head` 中加入 `nn.Dropout`**（`head_dropout=0.05` 仅允许用于 `unc_head / residual_head / fire_head`）；逐帧随机 Dropout 会被相邻帧差分 `loss_w_dyn (dw/0.01)` 放大 `100×` 并导致 `omega` 权重塌缩至 `0.0006`（见 `runs/v4_model_a_v41/` 留档反例）。
     - **`loss_w_dyn` 必须保持量纲归一化**（`(dw_pred/0.01 - omega_dot)/40.0`、`(dw_pred - dw_gt)/12.0`），严禁恢复未归一化形式（会形成 `1,200×` 梯度墙锁死早期转速学习）。
  4. **V4.1-fix Kalata 耦合卡尔曼前端**：采用量纲一致的 Kalata 稳态耦合增益（$\beta=\alpha^2/(2-\alpha), \gamma\propto\beta^2/(2\alpha)$）+ 首帧冷启与长丢帧重初始化（Stage5 128-env DR：`v_err -61.5%`, `w_err -40.8%`）。
  5. **解析伺服滞后前馈 `dt_aim_ff` 的开环/闭环标定分离**：Stage5 开环 `evaluate_shot_hit` 因线性外推出膛角标出 `25ms`，但真实 1000 Hz DM4310 闭环在 35ms 触发期内持续跟踪，实测单峰物理最优为 **`12ms`**（`Spin 95.9%`, `Strafe +12.7pp` vs `25ms`）；该参数已设计为 ONNX 内单标量（重力降落严格保持 `tof`），上实车后只需按实车云台滞后 5 秒零重训重导即可精确对齐。
- **架构重构意向（2026-12-16 14:39 CST，待执行）**：用户要求在下一次模型优化前，先将 `RL_aim` 拆分为完全独立的 `REAL/` 与 `SIM/` 两个目录，并用当前 `v4.1-fix`（`v3_final_ff12_tuned.onnx`）推进实车验证准备。

## 2026-12-16 文档归属

仿真项目以本目录的五份记录为准。协作入口位于 [AGENTS.md](../../AGENTS.md)。历史记录保留当时的目录名，仓库根目录不再维护进度副本。
