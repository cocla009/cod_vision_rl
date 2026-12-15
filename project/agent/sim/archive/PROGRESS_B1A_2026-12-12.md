# 仿真任务进度

最后更新：2026-12-12 19:40（CST）

---

## 1. 总体里程碑完成度

| 阶段 / 迭代 | 状态 | 核心交付物 / 权重 | 验收状态 |
| --- | --- | --- | --- |
| **M0：架构设计与 URDF 标定** | 已完成 | `RL_AutoAim_Design_Doc.md` (V1.8)、`configs/robot_config.yaml`、`docs/urdf_clearance_check.png` | 解析 `果冻布丁总装配.urdf`（10 links / 103 meshes），确认 Option A 俯仰限位 `[-10°, +45°]` 硬 / `[-9.5°, +40°]` 软，Yaw 无限连续旋转 |
| **M1：GPU 仿真器 + 课程 + PPO + ONNX + MuJoCo 基线** | 已完成 | `sim/*.py`、`train/*.py`、`verify/{build_clean_mjcf,sim2sim_mujoco,interactive_demo,plot_training}.py`、`tests/test_pipeline.py` | 4×4 全 16 工况、平地/高地(200~400mm)、正/长方形双半径 `(r1,r2)/(z1,z2)`、CS016+6mm 虚拟视觉与 DM4310 1kHz 动力学全部打通 |
| **M2：`l40s_v3`（首次全 5 阶段收敛 + MuJoCo Sim2Sim 修复）** | 已归档 | `runs/l40s_v3/{best_policy.pt,actor_policy.onnx}` | 修复 PPO KL 锁死与 MuJoCo 底盘失重 Bug；静止靶 MuJoCo 达 `99.0% / 15.6~19.4 HPS / 0.25°~0.35°`，但小陀螺憋枪、高速动靶滞后 `4.9°` |
| **M3：`l40s_v4`（正面选板 + L40 32768 并发提速）** | 已归档 | `runs/l40s_v4/actor_policy.onnx` | 32768 并发 + `--compile` 提速至 `240k FPS`；纯小陀螺 `8 rad/s` 由 `0.8 → 10.4 HPS`，但复合 `Spin+Strafe` 仍滞后 `-5.93°` |
| **M4：`l40s_v5`（显式提前量监督 + 3 尺度无死区奖励 + 交互日志）** | 已归档 | `runs/l40s_v5/actor_policy.onnx`、`verify/interactive_demo.py`（含 100Hz JSONL 黑匣子日志） | `FPS` 破 `339k`；但通过用户真实交互日志回归抓出 3 大深层根因：软 PD 缺速度前馈、Actor 仅 `0.113×` 利用提前量、`est_lead` 权重被稀释 |
| **M5：`l40s_v6`（残差提前量 + 真实串级 PID 前馈）** | 已归档（瞄准大突破） | `runs/l40s_v6/actor_policy.onnx`（Iter 900 Stage 5） | **Stage 5 误差压进 `1.97°`**；6m 横移误差从 `3.41° → 0.63°`、交互日志平均误差从 `2.18° → 0.95°`；但暴露出双算 `fire_delay` 与 `miss_pen=6.2` 致 `>5.5m` 憋枪 |
| **M6：`v7` 终极双板完全体（正面优先 1175 best，仍禁止部署）** | **best Iter 1175 / score 64.42；800 轮续训 15:28 结束，后续 31 次 eval 未超** | `best_policy_platefix1175.pt` / `actor_policy_platefix1175.onnx`、完整 `train_platefix.log` / `metrics_platefix.jsonl` 已拉回；中心排序 1150 备份保留 | 新排序 16 工况 `.pt 46.8% / 30.5% / 9.2 / 3.90° / 61.03`；MuJoCo 4×4 `54.2% / 10.8 / 2.04°`；`Static×Static 93.8%`，但 `Spin+Move×Spin+Move 18.8%`、`Move×Spin 26.4%`；仍禁止部署 |
| **M7：Belief-state POMDP 研究假设（Revision 11，B-1A F v8=Major Revision）** | **暂停为历史审计；B-1A 未关闭；不再阻塞工程实现** | `AUDIT_REPORT_v0.10.md`、`RESEARCH_PROTOCOL_v1.8.md`、`TRUST_BOUNDARY.md` | F v8 独立 Major；P0 信任边界未实现；F v9 暂停 |
| **M8：Accuracy-first Engineering Cycle（2026-12-12 起）** | **进行中：Phase 0 诊断（Demo 距离/门控 + Top-K 覆盖已完成；云端不可达）** | `TASK_PLAN.md` ADR-014/015；`accuracy_diagnostics.py`/`.log`；`topk_coverage.py`/`.log`；§18 | Demo：5.5–8m Hit 35.3%、8m+ 4.2%；Top-2 82.5%、Top-3 92.3%、Top-4 100%；下一步 Stage5 远距/Move 加权或 Top-3 观测 |

---

## 2. 已解决的关键 P0 / P1 问题清单（按时间倒序）

### 2.1 云端 `l40s_v7` 卡 Stage 2 根因与恢复（2026-12-12 凌晨）
1. **[P0] 云端 `l40s_v7` 误用旧晋级门槛，白跑至 Iter 700**：
   - **根因**：2026-12-11 23:13 启动的进程读取的是远端 20:56 的旧 `configs/train_config.yaml`（Stage2 `0.76/12.0`、Stage3 `0.70/9.0`、Stage4 `0.66/8.0`）；本地新门槛 23:53 才修改。`train.py:46-47` 只在启动时读取 YAML，运行中修改/同步文件不会热加载。旧门槛 76% 高于 `miss_pen=3.2` 的理性开火均衡点（`Hit ~70%`），导致 Iter 165 晋级 Stage2 后永远无法晋级。
   - **修复**：00:15 备份并同步新配置（`train_config.yaml.bak_20261212_0015`）；00:17 停止旧进程，从 `ckpt_00600.pt` 以 `--resume --iterations 500` 续训；~Iter 621 确认晋级 Stage3，Iter 630 首条 Stage3 指标 `Err 2.01° / Hit 20.4% / HPS 4.1`。
   - **教训**：配置修改后必须重启训练进程；`--resume` 的 `--iterations` 是新增轮数（分母 = `start_iter + num_iters`）；续训首轮课程统计窗口清空，`Hit=0%` 属正常。
2. **[P0] 前台 SSH 训练被断网 SIGHUP 杀死（Iter 711）**：
   - **根因**：续训命令直接跑在交互式 SSH 会话前台，2026-12-12 00:24 左右网络中断导致会话关闭，训练进程收到 SIGHUP 退出；`metrics.jsonl` 最后记录 Iter 711，`best_policy.pt`（Iter 710 / Stage4）与 `ckpt_00700.pt` 已落盘，仅损失约 1 轮。
   - **修复**：00:32 用 `tmux` 会话 `rl_aim` 从 `best_policy.pt`（iter 710, stage 3）以 `--resume --iterations 390` 重新拉起；Iter 720 已恢复到 `Hit 24.0% / HPS 4.8`，窗口预热中。
   - **教训**：所有云训练必须用 `tmux`/`nohup` 守护，禁止前台 SSH 运行；重连后先用 `tmux ls` + `ps` 确认进程。
3. **[P1] `best_policy` 选择与最终模型**：
   - 训练在 Iter 1060 达到 Stage5 最优（`Hit 60.6% / HPS 12.01 / Err 1.87°`），最终 Iter 1100 为 `54.6% / 10.8 / 2.25°`，因此导出的 `actor_policy.onnx` 是 1060 版；`ckpt_01100.pt` 保留用于追加精调。
   - **注意**：续训时 `best_score` 会重置，`best_policy.pt` 会被续训首轮覆盖，最终以训练后期指标回升后的 best 为准。

### 2.2 `v7` Stage5 动态靶验收缺口（2026-12-12 凌晨）
1. **[P0] 训练聚合 Hit 60.6% 不能代表 Stage5 动态性能**：
   - 训练 `Hit/HPS` 是 25% 早期阶段 replay + 随机探索的聚合值；新 16 并发确定性 eval（3s/工况）ONNX 为 `Hit 36.4% / SpinHit 25.4% / HPS 7.1 / Err 3.92°`，`.pt` 1060 为 `34.0 / 26.1 / 6.7 / 4.10`，`ckpt_01100` 为 `34.3 / 29.0 / 6.8 / 3.82`。
   - MuJoCo 4×4（4 ep/cell）平均 `Hit 38.9% / HPS 7.7 / Err 2.63°`；`MaxHz=20.0` 全部合规、俯仰限位正常；静态四单元 `46.8%~61.4%`，与 MuJoCo `52.9%` 一致。
   - **更正**：此前单环境 6s 的静态 `92.5%` 是单局偶然值，**没有确认的 Sim2Sim 静态 gap**；模型整体（含静态）偏弱，当前 `actor_policy.onnx` 禁止部署。
2. **[P0] `best_policy` 选择口径错误 + 续训覆盖**：
   - `best_score` 使用聚合 `Hit/HPS` + replay 指标，容易选出“回放/静态好、动态差”的 checkpoint；本次 best Iter 1060 的 60.6% 即被高估。
   - **已修复**：新增 `train/eval_deterministic.py`，Stage5 每 25 轮跑确定性 16 工况，按 `score=100*Hit+50*SpinHit+2*HPS-5*Err` 选 best；检查点保存 `best_score`/`best_eval_score` 并在续训恢复；Stage5 续训先跑 baseline 防首轮覆盖。
3. **[P1] 评估样本量不足导致误判**：
   - 之前 1 环境 × 6s 的静态 `92.5%` 与 16 并发 × 3s 的 `~56%~60%` 差距是抽样噪声；后续统一用 16 并发 eval，禁止再用单局结果下结论。
4. **[P0] 双板中心排序导致 Spin 选板错位（已修复，ADR-012）**：
   - **证据**：Spin demo 中心排序 `vis_plate != ideal_plate` **79.5%**（2405/3026 帧），命中 47.3%；Strafe 仅 7.1%，命中 69.3%。新排序与弹道最优板一致率：总体 **69.6%**、Spin **50.2%**、非 Spin **93.9%**。
   - **修复**：`sim/virtual_vision.py` / `verify/sim2sim_mujoco.py` 改为按 `cos_inc` 降序（像素距离仅 tie-break）；`deploy_cpp` 契约、`RL_AutoAim_Design_Doc.md` V1.8、`real/HANDOFF` / `real/DECISIONS` 同步；`tests/test_pipeline.py` PASS。
   - **状态**：中心排序 1150 已备份为 `best_policy_center1150.pt` / `actor_policy_center1150.onnx`；云端从 1150 续 800 轮正面优先重训（tmux `rl_aim_platefix`），新排序 baseline score 58.10。

### 2.3 `v7` 全仓深度 Review 与双板 Top-2 升级（2026-12-11 晚）
1. **[P0] 连续追踪云台双算 `fire_delay`（`+8.4 cm` 过提前）**：
   - **根因**：`auto_aim_env.py` 给 `compute_optimal_lead_target` 传了 `fire_delay = 35ms`，但 `evaluate_shot_hit` 与真实物理在 35ms 拨弹期间云台本身持续按 `g_vel` 转动，把 `fire_delay` 叠加了两次；连上帝视角 Oracle 在 6m 横移下都只打中 `29%`。
   - **修复**：`compute_optimal_lead_target` 改传 `zero_fd`（`evaluate_shot_hit` 仍完整仿真 35ms 机械延迟），6m 横移 Oracle 命中率立刻从 **`29% → 66%`**，`Demo AI=2` 从 `37% → 52%`。
2. **[P0] `est_target` 监督标签错位 1 帧（`t+1` 配给了 `obs_t`）**：
   - **根因**：`env.step(act)` 先推进物理并覆写 `self.est_target` 再返回，导致 `EstimatorHead(obs_t)` 被教成预测云台动完后的残余误差而非 `t` 时刻真实提前量。
   - **修复**：在 `step()` 最顶部先快照 `est_target_t = self.est_target.clone()`，冒烟 `EstRMSE` 立即从 `0.491 → 0.398`。
3. **[P0] `prev_action` 在训练中滞后 2 步、在部署/仿真中滞后 1 步（Sim2Real 错位）**：
   - **修复**：在 `auto_aim_env.py` 中先算完 `r_smooth` 并立即更新 `prev_action = act`，再调用 `_build_observations()`，四端严格对齐。
4. **[P0] `v6` 在 `> 5.5m` 远距离死锁圆心（`0.36°`）却 `0.0%` 开火憋枪**：
   - **根因**：`fire_miss_penalty_final = 6.2` 对应盈亏平衡 `p* = 43.7%`，高于 6~8m 小装甲板随机弹速+散布下的物理命中上限（`~35%~40%`）。
   - **修复**：`fire_miss_penalty_final: 6.2 → 3.2`（`p* ≈ 25.8%`），兼顾盲区停火与全距离积极输出。
5. **[P1] `est_optimizer` 与 PPO 抢 `GRU` 引发 `KL = 0.173` 震荡 + `Std_fire = 0.35` 噪声偏大**：
   - **修复**：`est_optimizer` 改为每轮 1 epoch 且 `lr = min(4e-4, max(1e-4, ppo_lr))`；`Std_fire` 下限收紧至 `0.20`。
6. **[P1] 双装甲板 Top-2 同时输入（60 维）+ 其余 4 项细节修复**：
   - 全栈升级至 60 维双板观测（离 `(cx, cy)` 最近的两块同 ID 装甲板）；修复变速小陀螺 `|w0|+amp > 12` 解析积分截断偏差、斜坡工况底盘相对 Option A 俯仰软限位、提高 `evaluate_shot_hit` 碰撞步数至 `16/20`、对齐 `dr=0` 散布为 `0.14°`。

### 2.4 `v6` 残差提前量与真实串级 PID（2026-12-11 晚）
1. **[P0] 6m 横移 `v3/v4/v5` 全员 `0/7`（`3.4°~4.9°` 滞后）**：
   - **根因**：旧 `DM4310GimbalSim` 的 `Kp_yaw=40` 带宽仅 3 Hz 且无速度前馈，产生 `3°` 匀速拖尾；线性回归证实 `v5` Actor 仅以 `0.113×` 使用 `est_lead` 且被 `+0.115 * cur_plate` 往回拽。
   - **修复**：升级至真实 RM 串级 PID 刚度（`Kp_yaw: 90~150`）+ 40ms LPF 速度前馈；采用 `clamp(est_lead.detach() + 0.35 * raw_res, -1, 1)` 残差提前量架构 + 监督相对速度 `v_rel`。`v6` 6m 横移瞄准误差从 `3.41° → 0.63°`。

### 2.5 `v1 ~ v5` 历史已解决 P0 问题（2026-12-10 ~ 2026-12-11）
- PPO `old_lp` 截断不匹配与 `actor_norm` 提前更新导致 `KL = 0.29` / `LR = 1e-5` 锁死（已修复）。
- 课程残余旧回合触发 `Stage 1 → Stage 3` 跳级（已通过 `self.env_stage` 过滤修复）。
- 近距弹道俯仰角多减枪管长度（0.85m 偏高 9cm）与过大外参/散布 DR（已修复，Stage 1 Oracle `86.4% → 98.8%`）。
- 选板代价偏爱 60° 侧板（已改为 `-cos_inc + 0.04 * ang_err`）。
- MuJoCo Sim2Sim 无驱动底盘自由落体导致加速度计读 `0`（已加刚性位置伺服，静止靶 `22% → 99%`）。
- OpenCV headless 窗口报错（已重写 `interactive_demo.py` 为原生 `tkinter + PIL` + 3D 曳光弹 + 100Hz JSONL 日志）。

---

## 3. 当前新任务：Belief-state POMDP 研究假设（Revision 3，2026-12-12）

- **唯一裁决**：见 [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md)；B-1A 证据审计 Go，B-1B/B0 方法比较/B1~B5 冻结；施工图见 [`BELIEF_POMDP_PLAN.md`](BELIEF_POMDP_PLAN.md)；ADR-013 为可证伪假设。
- **第二轮复审（2026-12-12 16:50）**：接受并修正：
  - 三套 kill criteria → 唯一四选一（SUPPORTED/OPPOSED/INCONCLUSIVE/INVALID）；INCONCLUSIVE 也结束周期；
  - 条件 Bayes 硬门禁 → 仅探索性诊断，不作否决；
  - held-out 反复用于决策 → Development/Selection/Confirmation 数据角色 + 使用登记；
  - `metrics_platefix.jsonl` 2501 条/1950 unique/551 重复 iteration；iteration 不作全局主键，需 run_id/segment；
  - 1175 后续 31 次 eval 正确范围 **28.63~57.68**（最高 57.68）；
  - 61.03/58.58 改为“另行复测，seed/原始文件/独立性待核实”；
  - 3 seeds 改为最低描述性，不作确认性统计证据；SpinOnly/SpinMove 分离、零分母规则预注册；
  - 资产默认 1175、registry 修正；`ckpt_01950.pt` 本地实际存在。
- **当前策略**：**只做 B-1A 最小证据审计**（A~F，1~3 天、零训练）；B-1B 简单基线/方法实验暂停；B0 只做协议/仪表化；B1~B5 冻结；1175 仅 fallback；禁止从 1950 盲续训；允许负结果。
- **F 复核结果（17:30）**：Codex **Major Revision，B-1A 不关闭**；P0 = Demo 分模式跨片段重复计数；P1 = 3 个排序区间不是 5 个执行片段、资产索引/评估 ID 不足；P2 = 快照 vs 复算/实现状态冲突。
  - **P0 修正**：`audit_b1a_v2.py` 用逐帧累计增量；正确分模式 **Static 88.6% / Spin 41.2% / Strafe 36.8%**（旧 56.2/41.9/37.8 作废）；合计 1004 发/423 中/73.51s，严格对账；mode 3 仅 4 帧/0 发。
  - **P1 修正**：5 个执行片段（原始行 1/701/812/1202/1702）；重复 551 = 100（exec1/2）+1（iter 711）+450（exec4/5）；`iteration` 非全局主键。
  - 1175 之后 31 次 eval 范围 **28.63~57.68**；1175 的 64.42 是选择集最高分；61.03/58.58 原始 log 已归档，seed/run_id/独立性待核实。
  - `ckpt_01200/01400/01600` metadata 62.3277 → exec04 stage5；`ckpt_01950` 64.4164 → exec05 platefix。
  - **v0.3 报告 + protocol v1.1 + test_pipeline_v2.log 已生成，待 F v2**；B0 方法比较/B-1B/B1~B5 冻结。
- **F v2 复核结果（17:28）**：Codex **Minor Revision**；P0 重复计数关闭，B-1A 暂不关闭。剩余：空值/时间口径、撤回 Demo 模式优劣、registry 索引、协议版本与裁决优先级。
  - **已修**：`demo_audit_v3.json` 零分母（mode 3 + 8/14 片段）统一 `null`、首段 37.27s；`MODEL_REGISTRY.md` 补全 SHA/exec 片段/56.57 仅 ONNX/撤回“独立复测”；protocol v1.2 判定顺序=有效性→证据充足性→CI vs MMD、两臂共同纳入集合、空组 N/A、3 seeds 仅描述性。
  - **验证**：`test_protocol_rules_v1.log` **13/13 PASS**；`test_pipeline_v3.log` **ALL PASSED**；C++20 编译通过；v3 JSON 字节复现（3.12.16）。
  - **v0.4 + protocol v1.2 + v3 JSON/test logs 已生成，待 F v3**；B-1A 未关闭；B0 方法比较/B-1B/B1~B5 冻结。
- **F v3 复核结果（17:50）**：Codex **Major Revision**；Demo 空值/时间/归属与本地资产身份通过；新 P0 = 裁决资格（3 次描述性评估）、区间合法性（倒置/NaN/半宽不一致）、预算（10 计划/11 执行）；P2 = 运行级交集/配对功效/版本。
  - **已修**：v1.3 `ConfirmationRecord` 资格门（data_role/registry/usage log/一次性访问/seed/预算相等）；CI 有限/有序/非退化/越界/半宽一致；配对差功效（真差=MMD 约 2.5%）；运行级共同集合；历史表 1 位小数/528；措辞统一“另行复测，独立性未验证”。
  - **验证**：`test_protocol_rules_v2.log` **27/27 PASS**（含 `paired_bootstrap.py` 可复现）；v4 JSON 字节复现（3.12.16）。
  - **v0.5 + protocol v1.3 + v4 JSON 已生成，待 F v4**；B-1A 不关闭；B0 仅协议修订/证据整理；B1~B5 冻结。
- **F v4 复核结果（18:13）**：Codex **Major Revision**；F v3 反例通过；新 P0 = seed 资格/数据-区间绑定/参数一致性；P1 = 运行交集/重采样；P2 = 引用勘误。
  - **已修**：v1.4 `decide_primary(runs, ConfirmationRecord)` 从同一批运行计算共同集合、逐运行点差与 CI；planned/actual seeds 唯一一致；每运行两臂 16 个唯一单元；协议常数固定（MMD=5、alpha=0.05、power=0.80、n_boot>=10,000、运行数>=2）；`paired_bootstrap_v2` 拒绝不合规参数；TEST_RESULTS 哈希/§4.4 引用修正。
  - **验证**：`test_protocol_rules_v3.log` **27/27 PASS**。
  - **v0.6 + protocol v1.4 + v5 已生成，待 F v5**；B-1A 不关闭；B0 仅协议修订/证据整理；B1~B5 冻结。
- **F v5 复核结果（18:22）**：Codex **Major Revision**；F v4 反例通过；新 P0 = ID/seed 互换、`hits>shots`、2 次运行区间误支持 12.5%。
  - **已修**：v1.5 `RunProvenance` 逐对 `(run_id, seed)` + 两臂资产/运行产物/usage log SHA；筛选前计数有限/非负/`hits<=shots`；`MIN_RUNS=8` + `CalibrationRecord`（false support<=0.025、coverage>=0.95）；非有限功效参数 INVALID；`paired_bootstrap_v3`；TEST_RESULTS 第 479 行勘误。
  - **验证**：`test_protocol_rules_v4.log` **33/33 PASS**。
  - **v0.7 + protocol v1.5 + v6 已生成，待 F v6**；B-1A 不关闭；B0 仅协议修订/证据整理；B1~B5 冻结。
- **F v6 复核结果（18:34）**：Codex **Major Revision**；F v5 反例通过；新 P0 = 运行内容/资产未绑定、校准产物可自报、8 次运行分布误支持下界 12.16%。
  - **已修**：v1.6 `run_content_sha256` + 模型/基线资产绑定；`CalibrationRecord` 记录 N/n_boot/seed/alpha/MMD/分布/false support 下界/artifact；`interval_calibration.py` 枚举 254 样本；数值范围/原因码。
  - **验证**：`test_protocol_rules_v5.log` **38/38 PASS**。
  - **v0.8 + protocol v1.6 + v7 已生成，待 F v7**；B-1A 不关闭；B0 仅协议修订/证据整理；B1~B5 冻结。
- **F v7 复核结果（18:45）**：**Major Revision**；F v6 反例通过；新 P0 = 校准自报/8 次运行/摘要来源。
  - **已修**：v1.7 校准由入口 `exact_false_support` 重算（离散分布/多重集）；校准/运行/访问摘要规范化绑定；`MIN_RUNS=12`；数值边界。
  - **验证**：`test_protocol_rules_v6.log` **40/40 PASS**。
  - **v0.9 + protocol v1.7 + v8 已生成，待 F v8**；B-1A 不关闭；B0 仅协议修订/证据整理；B1~B5 冻结。
- **F v8 独立复核（20:20）**：**Major Revision**；确认 P0 退化 `(5,5)` 分布；新增顺序依赖（12 条记录重排 INCONCLUSIVE→SUPPORTED）；P1 数字字符串/非法计数/NaN/复杂度。
  - **已修**：v1.8 排序后 bootstrap/校准；NaN/coverage/均值=MMD；枚举预算；类型/非法计数；冻结文件恢复 42/42；`test_protocol_rules_v7.log` **48/48 PASS**。
  - **P0 信任边界未实现**；`TRUST_BOUNDARY.md` 仅设计；B-1A 不关闭；B0 仅协议修订/证据整理；B1~B5 冻结；待 F v9。

---

## 4. 剩余待办 / 阻塞项

- [x] 云端 `l40s_v7` 已于 01:07 完成 1100 轮；Stage3→4→5 全部晋级，best = Iter 1060 Stage5（聚合训练 `Hit 60.6% / HPS 12.01 / Err 1.87°`）。
- [x] `actor_policy.onnx` / `best_policy.pt` / `ckpt_01100.pt` / `train.log` / `metrics.jsonl` 已拉回本地，SHA256 与远端一致。
- [x] 完成 MuJoCo 4×4 与 16 并发确定性 16 工况验收：**未通过**（ONNX `Hit 36.4% / SpinHit 25.4% / Err 3.92°`；MuJoCo `38.9% / 7.7 HPS / 2.63°`）。
- [x] 已实现 `train/eval_deterministic.py`、`verify/eval_deterministic.py`、Stage5 硬工况加权、`best_score`/`best_eval_score` 续训恢复；`tests/test_pipeline.py` PASS。
- [x] Stage5 精调完成（500 轮 / 4108s）：best = Iter 1150，单次 score 62.33；16 并发 × 2 局稳健复测 score 57.05，优于 1200/1400/1600。
- [x] 对 1150 新 ONNX 跑 MuJoCo 4×4：平均 `Hit 48.9% / HPS 9.8 / Err 2.04°`；静态-static 87.5%，Spin+Move 23.8%~34.6%。
- [x] 正面优先选板代码/文档/C++ 契约/回归测试完成（ADR-012，`tests/test_pipeline.py` PASS）。
- [x] 云端正面优先重训：best = Iter 1175 / score 64.42；16 工况 `.pt score 61.03`，MuJoCo 4×4 `Hit 54.2% / HPS 10.8 / Err 2.04°`；模型已拉回本地。
- [x] 正面优先 800 轮续训收尾（2026-12-12 15:28）：Iter 1200~1950 共 31 次 eval 未超过 1175（最高 57.68），最终 1950 score 33.36；best 仍 1175，最终权重不采用；完整 `train_platefix.log` / `metrics_platefix.jsonl` 已拉回本地。
- [~] B-1A：F v1 Major → F v2 Minor → F v3 Major → F v4 Major → F v5 Major → F v6 Major → F v7 Major → F v8 Major；Demo/资产已通过；F v8 的 P0 信任边界仍未实现，顺序/NaN/工作量已由 v1.8 修复；**v0.10 + protocol v1.8 + v9 待 F v9**；61.03/58.58 的 seed/run_id/独立性、云端 SHA 仍 OPEN；B-1A 未关闭。
- [ ] B-1B（暂停）：距离课程/遮挡增广/奖励/前端候选等简单基线/方法实验；作为独立研究周期，不得延长本周期。
- [ ] B0（B-1A 后）：仅协议/证据/仪表化（Demo reset/vis_plate2/ideal_in_top2、距离分层、EKF baseline）；完整方法比较暂停；EKF 前 N/A。
- [ ] B1~B5（冻结）：Belief 标签/BeliefHead/Belief-state Policy/Sim2Sim/C++；B-1A 关闭且 B0 协议通过后解冻；最终裁决只用 Confirmation + 协议第 4 节。
