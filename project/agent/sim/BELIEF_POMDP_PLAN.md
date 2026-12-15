# BELIEF_POMDP_PLAN.md — Belief-state POMDP 全流程实现计划

> **已归档/暂停（2026-12-12）。当前主线不是本文件。** 主线为 [`ACCURACY_PLAN.md`](ACCURACY_PLAN.md)（精度优先 + Sim2Real）。本计划归档到 `archive/BELIEF_POMDP_PLAN_2026-12-12.md`；审计证据在 `runs/l40s_v7/audit/post_f_pending/`。B-1A 未关闭，但不再阻塞当前工程实现。

最后更新：2026-12-12 17:00（CST）
状态：**研究假设 / Revision 11（F v8 Major 后修订）；B-1A 审计中（F v9 待复核）；P0 信任边界未实现；B0 仅协议修订/证据整理；B-1B/B1~B5 冻结；允许负结果**
唯一裁决规则：[`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md)
关联：[ADR-013](DECISIONS.md) · [TASK_PLAN.md](TASK_PLAN.md) · [HANDOFF.md](HANDOFF.md) · [PROGRESS.md](PROGRESS.md) · [TEST_RESULTS.md](TEST_RESULTS.md)

> 本文件是“用 belief-state POMDP 替代 v7 纯 PPO + 手工选板”这一**研究假设**的施工图，不是已确定架构。
> Revision 2 撤回“学习型网络学到充分 belief”“架构必要性”“72.8% 是 EKF baseline”等未证实表述。
> **Revision 3（第二轮复审）**：唯一裁决迁移到 `RESEARCH_PROTOCOL.md`；删除三套冲突 kill criteria；条件 Bayes 改为探索性、不作硬门禁；B-1 拆为 **B-1A 最小证据审计（Go）** 与 **B-1B 方法实验（暂停）**；B1~B5 冻结；Confirmation 数据角色与 holdout 使用登记。
> 现有 `runs/l40s_v7/actor_policy_platefix1175.onnx` 仅作为 fallback/对照，**禁止部署**。模型资产见 [`runs/l40s_v7/MODEL_REGISTRY.md`](../../../runs/l40s_v7/MODEL_REGISTRY.md)。

---

## 0. 目标与非目标

### 目标
- 把自动瞄准/火控建模为 **POMDP**：目标整车状态、运动模式、装甲板可见性都是隐变量；
- 用 **Bayes belief updater + belief-state policy** 替代“手工 EKF + 手工选板 + 端到端 PPO”；
- 部署端仍然**只允许真实传感器输入**（PnP 角点/位姿、IMU、编码器、上一发弹速）；
- 在 16 工况、5.5~8m 远距、遮挡/换板、急转/反向、小陀螺+横移下达到可部署指标。

### 非目标
- 不是“继续给 v7 加 PPO 轮数”；
- 不是“部署一个手工 EKF”；
- 不是“把 EKF 输出当最终标签”（这会限制学生模型，但“不能超过教师”不是严格定理，需实测）；
- 不在本阶段改 Option A 限位、20 Hz 火控或随机弹速红线。

### 0.1 理论声明分层（Revision 2，必须区分）

| 声明 | 证据等级 | 说明 |
| --- | --- | --- |
| 精确 POMDP belief `b_t=P(s_t|h_t)` 是充分统计量，最优策略可写为 `π*(b_t)` | **定理** | 适用于精确 belief / 有限时域；不自动推广到任意神经表示 |
| 任意有限维 `z_t=f_θ(h_t)` 保留决策所需全部信息 | **未证明的经验假设** | 辅助任务准确率高 ≠ 表示充分；存在反例 |
| EKF/KF/PF/IMM/JPDA 是 belief 的近似 | **近似方法** | KF 在线性高斯下精确；EKF 是局部线性化；PF/IMM/JPDA 是近似 |
| 学习型 belief + policy 能超过具体工程 EKF | **可证伪假设** | 需独立、分场景、统计显著的对比；不能从理论直接推出 |
| 当前 v7 的隐式 estimator 已接近充分 belief | **未证明** | 只是存在这种可能性 |

> 本计划不再使用“理论最优 = 当前方案”的表述；只说“精确 Bayes belief/policy 是理论目标，当前所有网络都是近似，必须用实验验证”。

### 0.2 外部复审采纳记录（2026-12-12）

| 复审点 | 处理 |
| --- | --- |
| P0-1 belief 充分性 ≠ 学习型表示充分 | 新增 0.1 分层；撤回“网络学到充分 belief”表述 |
| P0-2 72.8% 不是 EKF baseline | 全文改为“当前 Top-2 候选覆盖”；EKF baseline 在 B0 前 N/A |
| P0-3 标签存在 ≠ 可学 | B2 增加条件 Bayes/不可约误差探针；门禁改为条件化/相对 |
| P0-4 选模偏差 | 新增 4.2；区分选择集/独立 held-out；多 seed/CI |
| P0-5 循环论证/无终止条件 | 新增 4.4 kill criteria；允许负结果 |
| P1-1 Demo 样本不均衡 | B-1A/B0 增加模式/片段统计、单模式 reset、固定 seed |
| P1-2 micro/macro 混用 | 新增 4.1；输出两套指标并注明 |
| P1-3 样本独立性 | 4.1 明确独立轨迹/seed/CI，不把单帧当独立样本 |
| P1-4 条件统计 | 4.1 注明 `HIT v_cm` 条件均值；补 MISS 位置日志 |
| P1-5 泄漏/不可辨识/因果混淆 | B1 增加泄漏审计；特权监督合法但不保证可辨识 |
| P1-6 Sim2Sim ≠ Sim2Real | B5 增加外部有效性/安全证据限制 |
| P2-1 EKF 定位 | 0.1/1.2 改为“KF 精确、EKF 局部线性化近似” |
| P2-2 架构层级混用 | 0.1 与 B2 分开表示/滤波/关联/策略层级 |
| P2-3 蒸馏上界过强 | 1.2 改为“通常受限，但不是严格定理” |
| P2-4 资产/文档冲突 | 新增 MODEL_REGISTRY；修正 28~48 等日志描述 |

### 0.3 第二轮复审与 Revision 3（状态：Acknowledged / Specified / Implemented / Verified）

> 注意：以下“已修”仅指文档/协议层面；代码、复测原始文件、run_id 等仍待 B-1A 关闭。

| 第二轮问题 | 本轮处理 | 状态 |
| --- | --- | --- |
| 三套 kill criteria 冲突 | 唯一裁决迁移到 `RESEARCH_PROTOCOL.md` 四选一 | Specified |
| 条件 Bayes 被硬门禁化 | 改为探索性诊断；不作否决；不要求 90%/95% 绝对门槛 | Specified |
| held-out 反复用于决策 | 新增 Development/Selection/Confirmation 数据角色与 usage log | Specified |
| 72.8% 仍被当显著性基准 | 改为历史描述性结果；不再用于显著性比较 | Specified |
| B-1 依赖倒置/范围过大 | 拆 B-1A 最小审计（A~F，14~19h）与 B-1B 方法实验（暂停） | Specified |
| 61.03/58.58 独立性不足 | 改为“另行复测，seed/原始文件/独立性待核实” | Acknowledged |
| 3 seeds 被赋予过高统计意义 | 改为最低描述性要求；确认性需功效分析/更多 seed | Specified |
| 指标分组/零分母 | 协议新增 SpinOnly/SpinMove 分离与 `shots<50` 排除规则 | Specified |
| 551 个重复 iteration | B-1A 工作包 B；iteration 不作全局主键；需 run_id/segment | Acknowledged |
| 28~48 / 33~58 均错误 | 正确范围 **28.63~57.68**（31 次，最高 57.68） | Implemented（文档） |
| 过度声称“没有开源/最好/硬瓶颈” | 改为“本次检索范围内/观察到的瓶颈/有参考价值” | Implemented（文档） |
| 顶层导航仍写 B0~B5 | 改为 B-1A 证据审计/研究假设，B1~B5 冻结 | Specified |

---

## 1. 为什么立项（当前证据）

### 1.1 v7 的实测问题
- Demo 73.5s：整体 `Hit 42.1%`；F 修正后逐帧增量分模式 `Static 88.6% / Spin 41.2% / Strafe 36.8%`（旧 56.2/41.9/37.8 作废）；
- 中心排序 Spin 下 `vis_plate != ideal_plate` **79.5%**；正面优先后仍约 **32%** 总体、Spin slot1 **99.9%**；
- 训练环境 Stage5：弹道最优板在 slot1 仅 **69.9%**、在 Top-2 仅 **83.4%**；Spin 下分别 **50.6% / 72.8%**。**注意：这是当前 Top-2 候选覆盖统计，不是 EKF baseline；EKF baseline 尚未测量（B0 前 N/A）**；
- HE 远距 `ideal_err` 0.6~1.8°，HIT `v_cm` 偏高 1.83cm，`MISS_EXPIRE` 占 57.9%；
- Demo 73s 跨 4 个 AI 模式，切模式不重置 GRU，训练/eval 却是 3~6s 单模式，评估分布不一致。

### 1.2 理论判断
- 精确 POMDP belief 是充分统计量，最优策略是 `π*(b_t)`；但**有限维神经表示不自动具有充分性**，必须用实验验证；
- KF 在线性高斯下精确；**EKF 是局部线性化近似**，没有全局最优保证；PF/IMM/JPDA 是处理非线性、多模态、遮挡/关联的近似；
- 把 EKF 输出当标签通常是蒸馏/受教师限制，但“学生不能超过教师”不是严格定理；拿**仿真真值 + 多步未来板位 + 下游命中**当监督是更有希望的研究假设，但**不保证**超过某个工程 EKF；一切以独立实验为准；
- v7 已有 `EstimatorHead`（整车中心/速度/yaw rate/几何/lead）和 GRU，是“隐式 belief policy”的雏形；缺的是**显式多步 belief、选板头、遮挡/换板增广、非对称/自适应训练**。

### 1.3 开源现状（结论）
- 在本次检索范围内，RoboMaster 开源自瞄几乎全是“传统 CV + PnP + EKF + 弹道”；未发现成熟的“RL 云台自瞄”开源实现；
- 有参考价值的整车 EKF 工程实现：WUST-RM/awakening（13 维整车状态、单板深度差、SO(3) 误差状态）；
- 有参考价值的遮挡/关联工作：JPDA-InEKF + Viterbi（论文报告 98.5% ID）；
- 学习型滤波/ belief RL 的成熟组件：KalmanNet、Differentiable Particle Filters、DreamerV3/RSSM、RMA/非对称 Actor-Critic；
- 理论目标是 **精确 Bayes belief + belief-state policy**；它只提供研究上限/参照，不证明当前神经实现能达到；工程上把这些组件组合成 RM 自瞄的**待验证方案**。

---

## 2. 目标架构

```text
观测 o_t (Top-2 PnP/IMU/编码器/上一发弹速)
        │
        ▼
┌───────────────────────────────┐
│ Layer 1: Belief Updater       │
│  - 结构化整车刚体先验          │
│  - IMM/粒子/多假设             │
│  - JPDA/Viterbi 关联          │
│  - 学习型观测/噪声 (KalmanNet) │
│  输出 b_t: 整车状态/模式/可见性 │
└───────────────────────────────┘
        │ b_t（分布/多假设）
        ▼
┌───────────────────────────────┐
│ Layer 2: Belief-state Policy  │
│  - 离散选板头 (4 类)           │
│  - 多步未来板位预测            │
│  - 残差 yaw/pitch + 开火门控   │
│  - 特权 Critic / RMA 自适应    │
└───────────────────────────────┘
        │ action [Δyaw, Δpitch, fire]
        ▼
┌───────────────────────────────┐
│ Layer 3: Safety / Real-time   │
│  100Hz 策略 + 1kHz PID + 20Hz │
│  Option A 限位 + NaN/超时回退  │
└───────────────────────────────┘
```

**部署合法性**：Layer 1 的输入只能是真实传感器；真值标签只在训练期使用；部署 ONNX 不接收特权量。

---

## 3. 全流程阶段

### Phase B-1A：最小证据审计（Go，1~3 天，零新增大模型训练）

**目标**：只审计现有材料，证明证据链可追溯、指标定义一致、研究协议冻结；**不做方法性能实验**。

工作包（对应 `RESEARCH_PROTOCOL.md` §6）：
- **A 资产身份**：本地全部权重/ONNX（含默认、别名、历史）的 SHA256、iteration、run_id/segment、来源一致；
- **B 历史日志**：32 次选模 eval、2501 条 metrics、551 个重复 iteration；区训练运行/segment；iteration 不作全局主键；正确范围 **28.63~57.68**；
- **C 样本审计**：Demo 7352 帧/14 片段；模式/片段构成、条件统计、独立性声明；
- **D 统计协议**：统计单位、分母、缺失值、SpinOnly/SpinMove 分组、零分母规则、CI 对象；
- **E 预注册**：冻结 `RESEARCH_PROTOCOL.md` v1.8（主假设/终点/MMD/数据角色/预算/终止唯一；v1.0~v1.7 为历史快照）；
- **F 独立复核**：对原始文件复核 A~D；未核实项明确标记，不得用文档互相引用当证据。

**门禁 B-1A**：
- 551 个重复 iteration 已归因到具体 run/segment；
- 后续 eval 正确范围 28.63~57.68（31 次，最高 57.68）；
- 61.03/58.58 的 seed/原始文件/独立性状态明确；无证据则标“待核实”，不得称独立复测；
- 资产 registry 含 run_id、完整 SHA、独立评估 run_id（缺失 N/A）；
- 唯一判定规则已冻结；未过 B-1A，不得进入 B1~B5。

### Phase B-1B：简单基线/方法实验（暂停，独立研究周期）

- 距离课程、遮挡增广、奖励/开火门限、Top-3/预测邻板候选等，属于**方法实验**，不是证据审计；
- 只有在 B-1A 关闭、协议冻结后，作为**下一研究周期**立项；
- 不得用“继续找简单方法”延长本周期；简单方法未达目标不能推出“必须 belief 重构”。

---

### Phase B0：协议/证据/仪表化（B-1A 后；完整方法比较暂停）

**目标**：先把“公平的评估”和“较强的传统工程基线”建立起来，不再用错误口径训练。

任务：
1. **修 Demo 评估**
   - `verify/interactive_demo.py`：按 `7/8/9/0` 切 AI 模式时自动 `runner.reset()`；日志增加 `vis_plate2`、`ideal_in_top2`、`ideal_plate`、目标真值 `center/yaw/yaw_rate`；
   - 增加 `--ai_mode`、`--distance`（默认 5.7m）参数，支持单模式短会话；
   - 修 headless 脚本的 `control_who` bug（当前写 `man_tgt_*` 但仍在 EGO AI 分支，导致脚本目标运动失效）。
2. **距离分层评估**
   - `verify/eval_deterministic.py` 增加 `--dist_lo/--dist_hi`、`--distance_bins`，输出 5.5~8m 分箱指标；
   - 输出 `ideal_in_slot1`、`ideal_in_top2`、`vis_plate2`。
3. **WUST 式整车 EKF baseline**
   - 新增 `sim/belief_ekf.py`：状态 `[cx,vx,cy,vy,cz,vz, yaw, yaw_rate, log_r1, log_r2, z1, z2]`；
   - 观测：可见板 PnP 位置/法线；单板深度差约束；马氏门控 + 最近邻（B0），JPDA/Viterbi 作为 B0.2 增强；
   - 预测四板，按 `-cos_inc + 0.04*ang_err` 选 best + neighbor；
   - 新增 `verify/eval_belief.py`：状态 RMSE、选板准确率、`ideal_in_top2`、5.7m 命中（可用简单 PID/弹道控制）；
   - 新增 `tests/test_belief.py` 基本不变式。
4. **记录 fallback**
   - 1175 模型、center1150、1060 的 16 工况/5.7m/分模式结果入 `TEST_RESULTS.md`。

**门禁 B0**：
- EKF baseline 与 1175 fallback 在同一评估器下可复现；
- Demo 单模式短会话（切模式自动 reset）可复现；
- 形成 `ideal_in_top2` 覆盖率表（当前 Top-2 候选覆盖 Spin **72.8%** 作为起点；**这不是 EKF baseline，EKF baseline 在 B0 前 N/A**）。

---

### Phase B1：Belief 监督协议与数据增广（2~3 天）

**目标**：让训练数据包含“整车状态 + 未来多步板位 + 下一块板 + 可见性”，但**不改变部署观测**。

任务：
1. 新增 `sim/belief_targets.py` / 扩展 `sim/auto_aim_env.py`：
   - 当前整车状态：目标中心（ego/camera）、yaw、yaw_rate、vx/vy、r1/r2、z1/z2；
   - 未来多步板位：`t+50/100/200/350ms` 的四块板位置（或 best/neighbor 两板）；
   - 下一块最优板分类（4 类）+ 可见性/遮挡标签；
   - 训练期真值标签，部署不输入。
2. 训练 buffer / `train/train.py` 增加 belief targets；`train/networks.py` 预留 `BeliefHead` 接口；
3. 增广：随机掉板/遮挡、PnP 翻转、相机 FPS/延迟抖动、mid-episode 目标模式切换、5.5~8m 远距加权；
4. 配置：`configs/train_config.yaml` 新增 `belief:` 段（loss 权重、horizons、occlusion_prob、far_range_weight）。
5. 观测协议默认 **B1a：保持 60 维**，belief 只作为内部监督/输出；只有 B2 证明需要时才走 B1b（显式加 EKF 状态维度）。

**门禁 B1**：
- `tests/test_belief.py` 通过；标签 shape/归一化/无 NaN；固定 seed 可复现；
- 部署观测仍为 60 维（B1a），C++ 不需要改观测契约；
- 数据增广确实产生“单板/遮挡/换板/远距”样本。

---

### Phase B2：学习型 Belief Estimator（2~4 天）

**目标**：让模型在板不可见时也能预测整车状态/下一块板，`ideal_in_predicted_top2` 超过 EKF baseline。

任务：
1. `train/networks.py` 新增/扩展 `BeliefHead`：
   - `state` 12 维；`future_plate`（4 板 × 4 horizons × 3 或 best/neighbor × 4 × 3）；
   - `next_plate_logits` 4；`visibility_logits` 4；保留 `lead_dyaw/dpitch`；
   - 可选 MDN（K=3~5）输出 yaw/状态混合分布，表达多模态。
2. 新增 `train/pretrain_belief.py`（或 `train.py --pretrain_belief`）：
   - 纯监督预训练；多步 MSE + lead MSE + next-plate CE + visibility BCE + 运动一致性（Δyaw/Δt、Δcenter/Δt）；
   - 使用 on-policy/随机策略 rollout 数据，覆盖遮挡/换板/急转。
3. `train/train.py` 接入预训练权重，PPO 期间保留 belief 辅助损失（独立 `est_optimizer`，低 LR）。
4. `verify/eval_belief.py`：状态 RMSE、yaw/yaw_rate 误差、5.7m lead 误差、next-plate acc、`ideal_in_predicted_top2`。
5. 与 EKF baseline 分场景对比：干净/遮挡/PnP 翻转/急转/远距。

**门禁 B2（工程门禁，预注册，非确认性）**：
- 在 Development/Selection 数据上，`ideal_in_predicted_top2` 相对**冻结基线**达到预注册的工程 MMD（具体数值在 B-1A 后写死；不得看结果后改）；
- next-plate acc / 5.7m lead 作为次要工程指标，阈值预注册；
- **条件 Bayes/不可约误差只作探索性诊断**：报告估计方法、假设、误差范围；**不作硬门禁、不作否决条件**；72.8% 仅作历史描述，不作显著性比较；
- 与 EKF 使用相同观测/动作/预算；EKF 结果在 B0 才可用，B2 前 N/A；
- 未过 B2 或结果 INCONCLUSIVE：**停止本周期**；不得用“再加一个 seed/再改结构/再找简单方法”延长；
- 最终研究裁决只用 Confirmation 数据 + `RESEARCH_PROTOCOL.md` 第 4 节，不用 B2 工程门禁替代。

---

### Phase B3：Belief-state Policy（3~5 天）

**目标**：策略在 belief 上做选板/瞄准/开火，突破“看不见最优板”的 ceiling。

任务：
1. `train/networks.py` Actor 输入改为 `[obs_n, gru_feat, belief_state, selection_embedding]`；base lead 来自预测 best plate，residual 只做微调；开火门控独立；
2. 训练：PPO + 非对称 Critic（训练期特权状态）+ RMA 风格 history adaptation（可选）；
3. 课程：Static → Spin → Strafe → Spin+Move；遮挡/换板/急转/反向；5.5~8m 远距；mid-episode 模式切换；
4. 选模：沿用 `train/eval_deterministic.py` 的 16 工况 + 新增 belief/选板指标；
5. 若 PPO 仍平台：再评估 DreamerV3/RSSM 或 model-based imagination，而不是继续加轮数。

**门禁 B3**：
- 16 工况均值 `Hit >= 65%`；`Static >= 95%`；Spin `>= 60%`；Spin+Move `>= 45%`；
- `HPS >= 12`；`Err` 静态 `< 0.5°`、动态 `< 1.5°`；
- `ideal_in_predicted_top2` 达到 B2 的条件化门禁；无憋枪（SPS ~20）；
- 至少 3 个独立训练 seed / held-out 场景报告均值与置信区间；不得用单个选模最高分作为泛化结论；
- 未达标：回到 B2/B3 或按 kill criterion 停止，不得直接部署。

---

### Phase B4：Sim2Sim 与 Demo 验收（2 天）

任务：
- `verify/sim2sim_mujoco.py` 4×4（4 ep/工况）；
- 5.7m / 6m 横移、`Spin 8 + Strafe 2.0`、远距 5.5~8m；
- Demo 单模式短会话（自动 reset）+ 分模式统计；
- 检查 `MaxHz=20`、Option A 限位、`.rlaim`/JSONL 日志。

**门禁 B4**：
- MuJoCo 4×4 均值 `Hit >= 65%`、`Static >= 95%`、Spin+Move `>= 45%`；
- 6m 横移/复合 RL 门控 `HPS >= 10`、`Hit >= 50%`、无憋枪；
- Demo 两块板不混乱、落点不系统性偏高/偏低、换模式无残留隐状态；
- 仍不达标：禁止进入 B5。

---

### Phase B5：C++20 + OpenVINO 部署（3~5 天）

任务：
1. 若 B1a：观测仍 60 维；扩展 `kEstPredDim`/ONNX 输出（state/selection/lead），`.rlaim` 记录；
2. `deploy_cpp` 视觉前端继续按 ADR-012 正面优先 Top-2；如需 EKF/belief 预测板，前端仅提供可见板，模型内部预测；
3. `rl_policy`/`main.cpp` 接入新 ONNX；OpenVINO 1-thread latency；数值一致性 `<1e-5`；
4. 安全：20Hz、Option A、NaN/超时回退；100Hz 抖动；
5. 实车 `.rlaim` 录包/回放/Real2Sim 精调。

**门禁 B5**：
- M9 Pro 推理 P99 `<100 µs`；与 Python `max_abs_diff <1e-5`；
- 实车断弹台架跟踪、20Hz 硬门、限位、黑匣子回放通过；
- 才允许靶场实弹。

---

## 4. 验收指标与 Go/No-Go

| Gate | 指标 | 目标 |
| --- | --- | --- |
| B-1A | 资产/指标/Demo/选模偏差/协议 | 只审计现有材料、零训练；全部可追溯；否则停止 |
| B0 | EKF baseline / Demo 单模式 | 仅协议/仪表化；EKF 之前一律 N/A；完整方法比较暂停 |
| B2 | `ideal_in_predicted_top2` | 预注册工程 MMD（B-1A 后写死），相对冻结基线；条件 Bayes 仅探索性、不作门禁；72.8% 仅历史描述 |
| B2 | next-plate / 5.7m lead | 预注册工程阈值；与 EKF 同观测/预算；不替代最终确认 |
| B3 | 16 工况均值 Hit | `>= 65%`（预注册工程门禁）；3 seeds 仅最低描述性；确认性只用 Confirmation+协议 |
| B3 | Static Hit | `>= 95%` |
| B3 | Spin / Spin+Move Hit | `>= 60% / >= 45%` |
| B3 | HPS | `>= 12` |
| B3 | Err | 静态 `<0.5°`，动态 `<1.5°` |
| B4 | MuJoCo 4×4 | 同 B3；`MaxHz=20`；分场景/分距离 |
| B4 | 6m 横移/复合 | `HPS>=10`、`Hit>=50%`、无憋枪 |
| B5 | 推理/一致性 | `<100 µs`、`<1e-5`（均非最坏情况保证） |
| B5 | 实车安全 | 限位/20Hz/NaN/看门狗/回放；有限测试≠安全证明 |

> 所有门禁均为**研究假设的 go/no-go**，不是“最优性”证明；允许负结果。

### 4.1 指标定义（Revision 3）

- **micro**：`total hits / total shots`（`train/eval_deterministic.py` 当前实现）；受高样本/易工况权重影响；
- **macro**：16 格各自 `hit_i` 的算术平均；与 MuJoCo 表汇总一致；
- 文档必须注明用哪一种；“16 工况均值”默认指 macro，训练选模用 micro/score；
- **分组**：历史 `SpinHit` = 目标模式 1+3 合并；B3/B4 必须同时报告 **SpinOnly（mode 1）** 与 **SpinMove（mode 3）**，不得用合并值替代单模式结论；
- **零分母**：预注册规则为 `shots_i < 50` 的单元排除并报告排除数量；不得静默记 0；macro 分母只含纳入单元；规则必须在看结果前冻结；
- **CI 对象**：区分训练 seed 间、评估 seed 间、单元集合平均、对未知工况总体的泛化区间；报告时注明是哪一种；
- **3 seeds**：最低描述性要求，不构成确认性统计证据；确认性声明需预先功效分析或更多独立评估运行；
- 单帧是自相关样本，不能按独立样本算显著性；报告 **独立轨迹数、独立 seed 数、CI**；
- `HIT v_cm` 是**条件于命中**的统计，不能代表全部射击的总体偏差；需要记录 MISS 位置。

### 4.2 选模偏差

- 1175 的 `64.42` 是选择集最高分；另行 2 局复测 `61.03`（`.pt`）/`58.58`（ONNX），**seed/原始文件/独立性待核实**；
- 31 次未超只说明**这一轮训练**没有超过选模最高分，不证明架构上限；
- 后续必须分开 **selection set / held-out test set**；报告多 seed 均值/CI，禁止用单次最高分作泛化结论。

### 4.3 资产溯源

- 所有结果必须写 `文件名 + SHA256 + iteration + 选板口径 + 评估集`；
- 见 `runs/l40s_v7/MODEL_REGISTRY.md`；本地默认 `actor_policy.onnx` 已于 2026-12-12 17:00 切换为 1175（`44738d37…`），center1150 保留为 `actor_policy_center1150.onnx`（`d8c51ff9…`）。

### 4.4 终止规则（唯一版本）

唯一版本见 [`RESEARCH_PROTOCOL.md`](RESEARCH_PROTOCOL.md) §4，本文件不再保留第二套 kill criteria：

- 预算结束时四选一：**SUPPORTED / OPPOSED / INCONCLUSIVE / INVALID**；
- **INCONCLUSIVE 也结束本周期**；不得用“未显著失败 / 不差于 / 不劣于 / 再加 seed / 再改结构”继续；
- 不得在本周期修改 MMD、主要终点、数据角色或工程门禁；修改只对下一研究周期生效；
- 条件 Bayes/不可约误差只作探索性诊断，不作否决；
- 判定人：未参与主要方法选择的独立复核者；Confirmation 数据只用一次并登记访问。

> 工程门禁（B2/B3/B4）只决定资源分配，不等于研究假设的确认性证据；最终裁决只用 Confirmation + 协议第 4 节。

---

## 5. 文件与接口清单

| 文件 | 作用 | 阶段 |
| --- | --- | --- |
| `sim/belief_ekf.py`（新） | WUST 式整车 EKF baseline | B0 |
| `sim/belief_targets.py` / `sim/auto_aim_env.py` | 整车/未来板位/选板/可见性标签 | B1 |
| `train/networks.py` | `BeliefHead`、selection head、MDN/uncertainty | B2 |
| `train/pretrain_belief.py`（新） | 监督预训练 | B2 |
| `train/train.py` | PPO + belief 辅助损失 + 选模 | B2/B3 |
| `verify/eval_belief.py`（新） | 状态/选板/覆盖率评估 | B0/B2 |
| `verify/eval_deterministic.py` | 距离分层、覆盖率、16 工况 | B0 |
| `verify/interactive_demo.py` | 切模式 reset、`vis_plate2`/`ideal_in_top2`、单模式 | B0 |
| `verify/sim2sim_mujoco.py` | 4×4 / 6m 验收 | B4 |
| `deploy_cpp/include/types.hpp` / `src/main.cpp` | `kEstPredDim`/日志/观测契约 | B5 |
| `configs/train_config.yaml` | `belief:` loss/增广/远距权重 | B1/B2 |

---

## 6. 常用命令（占位，B0 实现后补全）

```bash
# B0: EKF baseline/覆盖率
python -m verify.eval_belief --model ekf --episodes 2 --dist_lo 5.5 --dist_hi 8.0
python -m verify.eval_deterministic --model runs/l40s_v7/actor_policy_platefix1175.onnx \
  --episodes 2 --dist_lo 5.5 --dist_hi 8.0

# B0: Demo 单模式（切模式自动 reset；建议 5.7m）
python -m verify.interactive_demo --model runs/l40s_v7/actor_policy_platefix1175.onnx \
  --ai_mode 8 --distance 5.7

# B2: 监督预训练（示例）
python -m train.pretrain_belief --robot_cfg configs/robot_config.yaml \
  --train_cfg configs/train_config.yaml --num_envs 32768 --steps 20000000 \
  --out runs/belief_pretrain.pt

# B3: 云端 PPO（tmux 守护）
tmux new-session -d -s rl_belief 'cd /root/workspace/aim_ws/RL_aim && \
  /opt/conda/envs/rl_aim/bin/python -u -m train.train \
  --robot_cfg configs/robot_config.yaml --train_cfg configs/train_config.yaml \
  --num_envs 32768 --iterations 1000 --compile --eval_interval 25 \
  --resume runs/belief_pretrain.pt --out_dir runs/l40s_belief 2>&1 | \
  tee -a runs/l40s_belief/train.log'
```

---

## 7. 风险与回退

| 风险 | 影响 | 回退/对策 |
| --- | --- | --- |
| 学习型 belief 在仿真里打不过 EKF | B2 gate 失败 | 保留 1175 fallback；EKF 作为 teacher/baseline；混合/可微滤波 |
| 观测/ONNX 维度改动大 | C++/训练双改 | 优先 B1a（60 维不变，仅扩展 est 输出） |
| 训练不收敛/模式崩塌 | 时间成本 | 先监督预训练再 PPO；RSSM/Dreamer 作为备选 |
| 远距精度不足 | B3/B4 失败 | 5.5~8m 加权、增加长距 eval、lead 监督加权 |
| 换板/遮挡回归 | Demo 体验差 | 遮挡/掉板增广、选板头、belief 多假设 |
| 实车延迟/噪声 | B5 失败 | RMA/DR、C++ 滤波、实车 Real2Sim |
| 安全红线 | 事故 | SafetyGuard、20Hz、限位、NaN/看门狗 |

---

## 8. 开源与理论参考

- [WUST-RM/awakening](https://github.com/WUST-RM/awakening) / [estimation.md](https://github.com/WUST-RM/awakening/blob/main/docs/algorithm/estimation.md)：整车 EKF（13 维、SO(3) 误差状态、单板深度差）。
- [fateryu/rm_auto_aim](https://github.com/fateryu/rm_auto_aim)：ROS2 armor tracker（匀加速 EKF、Q 平移/旋转相关）。
- [JPDA-InEKF 论文](https://keji.hebust.edu.cn/hbgykj/article/pdf/k202605008)：JPDA+Viterbi 遮挡/关联（98.5% ID）。
- [RMVL](https://cv-rmvl.github.io/docs/1.1.0/d1/dfb/intro.html)：detector/compensator/predictor/decider 模块化。
- [KalmanNet](https://github.com/KalmanNet/KalmanNet_TSP)：可微 Kalman 增益。
- [Differentiable Particle Filters](https://github.com/lu-rbo/differentiable-particle-filters) / [DiffPF](https://github.com/ZiyuNUS/DiffPF)：可微粒子滤波。
- [DreamerV3](https://github.com/danijar/dreamerv3)：RSSM/belief-state world model。
- [RMA](https://github.com/antonilo/rl_locomotion) / [privileged training notes](https://github.com/ImChong/Robotics_Notebooks/blob/main/wiki/concepts/privileged-training.md)：特权训练/sim2real。
- [MIT POMDP belief notes](https://underactuated.mit.edu/belief.html)：belief 是充分统计量。
- [Particle filter tutorial](https://ieeexplore.ieee.org/document/1031865)：非线性/非高斯 Bayes 滤波。
- [HITSZcjh/rmua_rl](https://github.com/HITSZcjh/rmua_rl)、[RMUC-OfflineRL](https://github.com/Harkerbest/RMUC-OfflineRL)：RM 场景 RL 参考（非云台自瞄）。
- [NTU RL for autonomous combat](https://dr.ntu.edu.sg/entities/publication/7f5bae43-de36-4751-a684-493e744461ac)：纯 RL 在仿真未超过传统法的参考。
- Tedrake, *Planning Under Uncertainty*（[MIT underactuated](https://underactuated.mit.edu/belief.html)）：精确 belief 的充分性；不能推出任意 GRU 表示充分。
- CMU, *Extended Kalman Filter Lecture Notes*：EKF 是局部线性化近似，无全局最优保证。
- Cawley & Talbot, 2010, *On Over-fitting in Model Selection*：选模最高分存在乐观偏差。
- Agarwal et al., NeurIPS 2021, *Deep RL at the Edge of the Statistical Precipice*：少量运行/点估计的统计局限。
- Ross, Gordon & Bagnell, AISTATS 2011：序列决策中的分布偏移；DAgger 不解决不可辨识性。

---

## 9. 当前下一步（只做 B-1A）

1. **A 资产身份**：补齐 `MODEL_REGISTRY.md`（默认文件、别名、历史 checkpoint、run_id/segment、独立评估 run_id/缺失标记）；
2. **B 历史日志**：归因 `metrics_platefix.jsonl` 的 551 个重复 iteration 到具体 run/segment；确认 31 次 eval 正确范围 **28.63~57.68**；61.03/58.58 的 seed/原始文件/独立性标“待核实”；
3. **C 样本审计**：Demo 7352 帧/14 片段；模式/条件统计/独立性声明；
4. **D 统计协议**：micro/macro、SpinOnly/SpinMove、零分母、CI 对象、3 seeds 描述性；
5. **E 预注册**：冻结 `RESEARCH_PROTOCOL.md` v1.8；**F 独立复核**；
6. **B-1A 关闭后再谈 B0 协议/仪表化**；B-1B 简单基线/方法实验与 B1~B5 暂停；不提前开 PPO。
