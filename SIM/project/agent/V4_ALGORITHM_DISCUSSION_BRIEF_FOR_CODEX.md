# V4 核心算法架构探讨文档（面向 Codex 深度技术讨论）

> **文档定位**：架构研究讨论稿（Discussion Brief / Proposal，非已批准实施规范）。
> **范围边界**：聚焦于 **部分可观测序列状态估计（POMDP State Estimation）+ 物理先验神经滤波 + 时滞执行器闭环控制** 的算法模块设计；不修改当前生效仿真基线（`ADR-019` / `v3.3`），不构成任何实机部署授权（P1 实机协议保持暂停）。
> **证据分级**：`[已观察事实]` = 已有评测/日志记录；`[代码实现事实]` = 仓库源码直接核验；`[理论推断]` = 基于控制与估计理论的推导；`[待探讨设计]` = 供 Codex 评估、反驳与优化的候选方案。

---

## 1. 背景：当前 Model A v3.5 / v3.6 已做到了什么，瓶颈卡在哪里？

### 1.1 当前架构概览 `[代码实现事实]`

当前主线架构（`train/v3_networks.py`, `train/v3_losses.py`, `train/train_v3.py`）是 **神经-物理混合序列策略（Model A）**，严格满足 100% 合法 Sim2Real 与实机部署硬约束：
- **输入**：`78` 维传感器观测（`100 Hz`，云台本体/相机坐标系，含最多 3 块同时可见目标板的位姿与法向 `obs[8:60]`、视觉帧更新标志、IMU 重力向量/陀螺仪/比力加速度、上一发状态；**零世界系绝对偏航角、零特权输入**）。
- **实时约束**：导出单步无状态算子 ONNX（输入 `obs [1,78], h_in [1,1,flat_h]`，输出 `action_mean [1,3], est_pred [1,15], h_out [1,1,flat_h]`），部署于无独显上位机（Intel i7-13620H，OpenVINO / ORT 单线程推理当前实测 **`0.382 ms` / 步**，硬预算 `< 1.0 ms`）。
- **核心流水线（v3.5 已完训 / v3.6 正在 Colab A100 训练）**：
  1. **特征与预滤波**：将 3 块可见板坐标/法向 + 去重力 IMU 加速度旋至瞬时水平系 $L(t) = R_z(-\psi_{\text{gimbal}}) W$（`build_level_geo_features`）；`v3.6` 新增单帧双板解析几何特征 `(r1_vis, r2_vis, dz_vis)`（`G1`）。
  2. **时间编码**：`compute_vis_diff_sequence` 维护 `16` 维陀螺仪补偿显式缓存（帧间速度/角速度差分 + 零参数固定增益 `alpha-beta` 滤波 `kin_prior`），拼接后送入 **2 层 GRU-256**（`h_gru ∈ R^512`，`flat_h = 528`）。
  3. **物理状态解码**：`state_head` 从 `[feat, x_in]` 直接单步回归目标的 16 维连续刚体状态（中心位置 $p_c$、相对速度 $v_{\text{rel}}$、纯目标加速度 $a_{\text{tgt}}$、$C_2$ 对称双倍角相位 $(\sin 2\phi, \cos 2\phi)$、角速度/角加速度/三阶导 $(\omega, \dot\omega, \ddot\omega)$、长方形双半径 $(r_A, r_B)$ 与高低差 $\Delta z$）。`v3.6` 升级为 $C_2$ 自洽中心锚点（`G2`）。
  4. **可微物理外推 + 残差 + 概率门控**：`differentiable_4plate_ballistics` 在 ONNX 图内求解 4 板未来拦截角与入选评分，`.detach()` 后分别送入有界残差头 `residual_head`、异方差不确定性头 `unc_head`（同样 `.detach()`）以及标定命中概率头 `fire_head`（`v3.5` 起使用真实闭环轨迹回放 Monte Carlo 标签 `p_hit_replay` 训练）。

### 1.2 实测性能与剩余天花板 `[已观察事实]`

以已完训归档的 **Model A v3.5** 为例（`runs/v3_model_a_v35/`，全量 `2,458 万` 帧 BPTT + 4 轮闭环 DAgger，100% 0.5–5.0m）：
- **3-Seed 真实 35ms 时滞闭环评测（`verify/eval_v34_demo_suite.py`, `use_dr=True`, 真实 3D 飞行弹丸）**：
  - `Static`: **`99.7%`** | `Strafe`: **`92.3%` @ 17.0 HPS** | `Spin`: **`84.1%` @ 8.4 HPS**
  - **`Spin + Strafe`（最难复合动态）**: **`70.8%` @ 3.8 HPS**
  - 6 秒短回合 8 难例闭环（`0.8–5.0m`, `use_dr=True`）：`E:Static + T:SpinMove` 仅 **`53.6%` @ 1.7 HPS**。
- **Stage5 0.5–5.0m（3×3）**：`AllHit = 90.87%`，但总体指向误差仍卡在 **`Err = 3.44°`**（相比纯 Oracle 上限仍有显著跟踪/瞬态误差空间）。
- **人工交互日志暴露的核心现象**：即使 `v3.6` 正在修补长方形双板几何差（`G1+G2`）和旋转边缘开火阈值（`G3`），模型在 **高速自旋 + 急转变速 + 切板瞬态 + 自身机动叠加** 下的估计精度与闭环协同，仍受制于底层架构本身。

---

## 2. 为什么我选定这个方向作为最值得探讨的 #1 核心议题？

> **核心命题**：
> **从“隐式黑盒 GRU 单步回归 + 固定增益单板预滤波 + 割裂的开环点估计控制”，演进为“$SO(2)$ 等变可微神经滤波（Learned-Gain Kalman / Neural-IMM）+ 多板置换不变观测融合 + 执行器与不确定性感知的闭环预测控制”。**

在 `v3.3 → v3.6` 连续四版中，我们已经把特征工程（`vis_diff / omega_vis / a_imu_L / dual_geom`）、训练数据分布（急转/切模态/自身机动/Spin+Strafe 课程）、损失函数（闭环 `p_hit_replay`、6× 几何监督、异方差 NLL）几乎挖到了当前骨架的极限。继续加启发式特征或拉长训练的边际收益已经急剧递减。

源码审计揭示了当前架构中 **4 个结构性瓶颈（且彼此高度耦合）**，它们才是阻碍 `Spin+Strafe` 突破 85%+ 和指向误差突破 `< 2.0°` 的根因 `[代码实现事实 + 理论推断]`：

### 瓶颈 B1：隐状态记忆不具备 $SO(2)$ 旋转等变性（Frame-Rotation Drift）
- **源码位置**：`train/v3_networks.py:L778–812`
- **事实**：每步输入观测表达在**瞬时云台水平系 $L(t) = R_z(-\psi_t) W$** 中。当自车小陀螺（高达 $\pm 12\text{ rad/s}$）或云台高速切板甩动时，坐标系每 `10 ms` 旋转 $\Delta\psi_t = \omega_{z,L}\Delta t$（单步可达 $7^\circ$–$15^\circ$）。
- **问题**：目前只有 `compute_vis_diff_sequence` 里的 `16` 维 `cache`（`L559–567`）做了精确的陀螺仪反向旋转 $R_z(-\Delta\psi_t)$；而承载全部长期运动记忆的 **512 维 GRU 隐状态 `h_gru` 从未旋转过**。
- **后果** `[理论推断]`：GRU 被迫用黑盒非线性权重在隐空间里“硬背”三维矢量的连续旋转操作。一旦遇到 **自车机动/陀螺 + 目标自旋变速平移** 的组合，隐空间的表征旋转误差与目标运动预测误差耦合放大。

### 瓶颈 B2：固定增益、只吃 Plate 1 的预滤波与多板槽位跳变
- **源码位置**：`train/v3_networks.py:L545–595`, `L208–225`, `L814–833`
- **事实**：
  1. `kin_prior` 使用**硬编码标量增益**（位置 `0.45`、速度 `0.30`、角速度 `0.35`），且**只消费 Plate 1**（完全丢弃同时可见的 Plate 2 / Plate 3 的时序更新信息！），丢目标 `> 0.25s` 后粗暴清零。
  2. `decode_physical_state`（`L209–220`）把中心位置锚定在瞬时带噪的 Plate 1（`p1_L - r_cur * n1_horiz`）再加回归残差，而没有把当前帧**同时观测到的 1–3 块板**统一与 4 板刚体预测模型做几何数据关联与联合更新。
  3. 观测向量 `obs[8:60]` 按固定槽位（Slot 1 / 2 / 3）排列，目标旋转切板时 Slot 1 和 Slot 2 会发生**离散交换**，导致槽位敏感的 MLP/GRU 输入出现阶跃跳变。

### 瓶颈 B3：单一滤波动态假设 vs 多模态剧烈机动（且不确定性未参与滤波）
- **源码位置**：`train/v3_networks.py:L864–876`
- **事实**：目标会在 `Static` / `Constant-Vel Strafe` / `Sharp-Turn Accel` / `Sinusoidal Variable-Speed Spin` 之间瞬时切换。当前 `unc_head` 虽然预测了 4 维异方差不确定性 `log_sigma`，但在 `L869` 被 `.detach()` 彻底隔离——它只能作为下游 `residual_head` / `fire_head` 的只读特征，**无法反向调节状态估计的滤波增益或过程噪声 $Q_t$**。
- **问题** `[理论推断]`：单一时序网络面临经典的 **偏差-方差两难（Bias-Variance Tradeoff）**：想要静止和匀速段极低抖动需要极小增益 $K_t$；想要急转弯和模式切换零滞后需要瞬间放大增益 $K_t$ 并重置加速度假设。传统控制界用 **IMM（交互多模型）** 或 **自适应 $Q_t/R_t$ 卡尔曼滤波** 解决该矛盾，而我们目前既没有显式多模型混合，也没有增益自适应。

### 瓶颈 B4：开环点估计控制与闭环时滞执行器动力学割裂
- **源码位置**：`train/v3_networks.py:L834–916`
- **事实**：
  1. `differentiable_4plate_ballistics` 只使用**单点状态估计 $\hat x_t$**，忽略了后验不确定性 $\Sigma_t$，也完全不建模 **35ms 触发至出膛延迟** 和 **1 kHz DM4310 电机力矩/速度饱和动态**。
  2. `L893` 和 `L900` 在进入 `residual_head` 和 `fire_head` 前对物理预测输出执行了 `.detach()`。
  3. 切板提前量（`beta_lookahead=0.25`）、45° 滞回门控（`front_gate(0.48, 0.16)`）、转速火控补偿（`spin_boost=0.07`）全部是**手工经验超参**，而非基于“云台未来 35ms 实际可达轨迹 + 状态后验分布 $\mathcal{N}(\hat x_t, \Sigma_t)$”联合优化出的最优决策。

---

## 3. 候选演进方案（V4 架构设计空间，供 Codex 评判与重构）`[待探讨设计]`

以下给出 3 个不同复杂度的候选模块路线（其中 **方案 A 与 B 是状态估计层互斥替代，方案 C 与 A/B 正交可叠加**），所有方案均要求保持 ONNX 单步图可导出且 i7-13620H 单线程 CPU 推理 `< 1.0 ms`。

### 方案 A（核心推荐）：$SO(2)$ 等变可微神经滤波层（KalmanNet / Differentiable Neural-IMM）+ 多板置换不变关联

把“状态记忆”的主体从黑盒 GRU 迁回 **显式物理状态空间 + 紧致神经增益网络**：

1. **显式状态与协方差进 `h_in / h_out`**：
   - 物理状态 $\hat x_t \in \mathbb{R}^{16}$（与现有 `state_vec` 同物理语义：$p_c, v_{\text{rel}}, a_{\text{tgt}}, \sin 2\phi, \cos 2\phi, \omega, \dot\omega, \ddot\omega, r_A, r_B, \Delta z$），加紧致对角/块对角不确定度（或小维度隐特征 $z_t \in \mathbb{R}^{64}$），总 `flat_h` 甚至可比当前 `528` 更小。
2. **严格 $SO(2)$ 等变预测步（零参数精确物理）**：
   - 每步先用陀螺仪 $\Delta\psi_t = \omega_{z,L}\Delta t$ 对矢量分量 $(p_c, v_{\text{rel}}, a_{\text{tgt}})$ 和相位 $(\sin 2\phi, \cos 2\phi)$ 做精确刚体旋转 $R_z(-\Delta\psi_t)$（相位角旋转 $-2\Delta\psi_t$），并融入去重力 IMU 加速度修正相对速度；
   - 再按刚体动力学前推 $\Delta t = 0.01\text{s}$ 得到先验 $\hat x_{t|t-1}$。**旋转等变性由数学结构 100% 保证，无需网络去“背”。**
3. **多板置换不变软关联（Permutation-Invariant Multi-Plate Innovation）**：
   - 用先验 $\hat x_{t|t-1}$ 解析投影出 4 块预测板 $\{(\hat p_j, \hat n_j)\}_{j=0}^3$；
   - 对当前帧所有可见观测板 $k \in \{1,2,3\}$（仅用 `valid_k > 0.5` 的板），计算观测 $z_k=(p_k, n_k)$ 与 4 块预测板的几何代价矩阵 $C_{kj} = \|p_k - \hat p_j\|^2 / \sigma_p^2 + (1 - n_k^\top \hat n_j) / \sigma_n^2$；
   - 通过 **低温 Softmin / 贪心最近邻掩码** 将每块可见板无歧义地匹配到对应物理板 $j^*(k)$，汇总得到 **与观测槽位顺序完全无关** 的多板新息向量 $y_t$（彻底消灭 Slot 1/2 交换跳变，且同时利用双板/三板联合约束中心与半径！）。
4. **学习型自适应增益 $K_t$ / 神经 IMM 混合**：
   - **子路线 A1（KalmanNet 风格，无矩阵求逆）**：用一个小 GRU（如 1L-128，输入新息 $y_t$、前步更新量 $\Delta\hat x_{t-1}$、观测几何 `cos_inc / dist / dual_ok`、IMU 激励）直接输出状态更新增益矩阵 $K_t$（按物理块稀疏化，如平移块、旋转块、几何块），执行 $\hat x_{t|t} = \hat x_{t|t-1} + K_t y_t$。
   - **子路线 A2（可微 EKF-IMM 风格）**：显式维护 $M=3$ 个运动模态先验（`Static/CV`、`Sharp-Accel`、`Var-Spin`），神经网络输出自适应过程噪声 $Q_t$、观测噪声 $R_t$ 和模态转移权重 $\mu_t \in \Delta^3$，用闭式 $3\times 3$ 矩阵求逆或序列标量更新做精确 Kalman Update（顺带天然产出**严格标定的后验协方差 $\Sigma_t$**！）。
5. **端到端序列 BPTT 训练**：
   - 全 300 步展开反向传播，直接最小化当前及多步未来（`0.05s–0.30s`）4 板位置/法向误差；让网络自己学会在“静止时极度平滑、急转/切模态时瞬间拉大增益、PnP 大斜角时自动降权”。

### 方案 B（纯神经对照）：$SO(2)$ 等变矢量隐状态 GRU/SSM + 多板 Set/Cross-Attention 编码器

如果担心显式卡尔曼滤波结构在极端非线性或强遮挡下表达力受限，保留神经隐状态主干但修补其两处结构缺陷：
1. **显式旋转的矢量隐通道**：将 `h_gru` 拆分为标量不变通道 $h_{\text{inv}} \in \mathbb{R}^{128}$ 与 2D 水平矢量通道 $h_{\text{vec}} \in \mathbb{R}^{64 \times 2}$；每步递归前对 $h_{\text{vec}}$ 施加精确 $R_z(-\Delta\psi_t)$，从结构上强制满足 $SO(2)$ 等变性。
2. **多板置换不变编码器（DeepSets / 1-Layer Cross-Attention）**：用 4 块预测板作为 Query，当前帧可见的 1–3 块板作为 Key/Value 做单层轻量 Cross-Attention，替代直接按槽位拼接 `obs[8:60]`。

### 方案 C（与 A/B 正交的下游控制层）：执行器感知 + 协方差驱动的解析闭环决策

针对瓶颈 B4，替换当前的启发式选板和开火逻辑：
1. **可微 35ms 伺服代理（Differentiable Actuator Lookahead）**：在 ONNX 选板/瞄准层内嵌入 4 步（`4 × 10ms`）简化 DM4310 二阶限速限矩动力学，直接计算从当前云台状态 $(q_t, \dot q_t)$ 到候选板 $j$ 的 **实际出膛时刻指向角 $(q_{\text{exit}}, \dot q_{\text{exit}})$**，从而自然决定何时提前放弃即将消失的板、转向迎面来的板（不再需要手工调 `beta_lookahead` 和 `front_gate`）。
2. **基于后验协方差 $\Sigma_t$ 的解析高斯命中积分**：把状态不确定度 $\Sigma_t$ 经一阶雅可比投影到目标板局部 $(u, v)$ 平面（叠加已知弹速随机散布 $[24,25]\text{ m/s}$），闭式计算期望命中概率 $P_{\text{gauss}}(\text{hit} \mid j)$，既可作为选板目标函数 $\arg\max_j P(\text{hit} \mid j)$，也可作为 `fire_head` 的物理先验 logit（用残差修正替代从零拟合，并消除手工 `spin_boost`）。

---

## 4. 最希望与 Codex 深入探讨的 6 个核心问题

请 Codex 围绕以下 6 个具体技术问题给出严格评判、数学建议或更优替代方案：

1. **滤波范式抉择（A1 KalmanNet vs A2 可微 EKF-IMM vs B 等变神经隐状态）**：
   - 在 **100 Hz 采样、`300 步` 序列 BPTT、单步 `< 1.0 ms` CPU ONNX 推理** 的硬约束下，**A1（黑盒学增益 $K_t$）** 和 **A2（显式协方差 + 神经学 $Q_t, R_t$ 与 IMM 权重）** 哪个泛化更强、梯度更稳？
   - A2 在 300 步 BPTT 中经过协方差更新 $P_{t|t} = (I - K_t H_t) P_{t|t-1} (I - K_t H_t)^\top + K_t R_t K_t^\top$ 时，是否容易出现梯度爆炸或数值奇异？如果采用对角/块对角近似或 Joseph 形式 + 序列标量更新，精度损失大吗？
2. **多板数据关联的梯度与冷启动问题**：
   - 在观测板 $k \in \{1,2,3\}$ 与 4 块预测板做匹配时，**冷启动前 5–10 帧**或**遮挡重捕瞬间**先验 $\hat x_{t|t-1}$ 本身可能错位 $90^\circ / 180^\circ$，此时基于先验的软关联会不会“锁死在错相位上”？
   - 应该采用“前向单帧几何初始化 + 置信度门控重置”，还是用 **4-假设并行粒子/多分支（仅 $C_2$ 的 2 个相位假设）** 来彻底消除 $90^\circ$ 相位错锁？
3. **$C_2$ 长方形刚体状态的流形参数化**：
   - 当前用 $(\sin 2\phi, \cos 2\phi)$ 消除 $180^\circ$ 跳变，但相邻 $90^\circ$ 切板在长方形底盘（$r_A \neq r_B, z_A \neq z_B$）上仍存在 Pair A/B 身份辨识问题（单板可见时无法从单帧区分当前是 Pair A 还是 Pair B，必须靠双板瞬时或时序记忆维持）。在滤波状态里应该如何参数化 $(r_A, r_B, \Delta z, \phi)$ 才能在单板/双板交替可见时既无分支割线、又能平滑收敛？
4. **去除 `.detach()` 的端到端联合训练风险**：
   - 目前为了防止 `residual_head` 捷径破坏物理状态估计，我们在 `v3_networks.py:L869/878/893/900` 做了 4 处 `.detach()`。如果引入方案 A/C，让闭环跟踪误差或命中概率梯度穿过不确定性 $\Sigma_t$ 和执行器代理回传到滤波增益网络，**怎样设计损失权重或两阶段课程（Stage 1 滤波预训练 → Stage 2 联合微调）** 才能既拿到端到端闭环收益、又不破坏物理状态的可解释性与标定性？
5. **纯监督 DAgger vs 闭环策略优化（如可微仿真 BPTT / PPO 混合）**：
   - 此前我们在纯 60/78 维 GRU 上做无监督长 PPO 曾导致策略退化（EXP-014b），而序列 BPTT + 4 轮闭环 DAgger 将 Hit 从 `56.2%` 拉升到了 `90%+`。但 DAgger 本质上仍在模仿“我们人工构造的 Oracle 选板与 `p_hit_replay` 标签”。
   - 对于 **选板时机（提前甩枪迎板 vs 继续打当前板）** 这种强时序耦合的闭环决策，是否有比“手工 `beta_lookahead` + 监督模仿”更优的训练范式（例如：冻结滤波主干，只用极短视野可微物理 Rollout 或 Contextual Bandit / 轻量 Actor-Critic 优化 4 板离散选择 + 触发策略）？
6. **最小可证伪消融路线（Minimal Ablation Plan）**：
   - 如果只能先做 **1 个改动最小、收益预期最大、且 100% 向后兼容 `deploy_cpp/` 接口** 的 MVP 实验验证 V4 方向，Codex 认为应该最先验证哪一个子模块（例如：先只把 `kin_prior` 换成“多板关联 + 学习增益卡尔曼层”喂给现网，还是直接用可微滤波替代整个 GRU `state_head`）？期望在哪些指标上看到可证伪提升？

---

## 5. 附：关键源码索引（供 Codex 直接对照阅读）

| 文件 | 关键行号 | 内容 |
| --- | --- | --- |
| `train/v3_networks.py` | `L177–258` | `decode_physical_state`（含 `G2` $C_2$ 中心锚点） |
| `train/v3_networks.py` | `L261–397` | `predict_4plates_in_level_frame` & `differentiable_4plate_ballistics` |
| `train/v3_networks.py` | `L470–609` | `compute_vis_diff_sequence`（`16` 维缓存 + 固定增益 `kin_prior`） |
| `train/v3_networks.py` | `L768–952` | `V3NeuralPhysicsPolicy.forward_sequence`（GRU + 4 处 `.detach()` + 自适应阈值） |
| `train/v3_losses.py` | `L113–229` | `compute_replay_hit_prob`（闭环轨迹回放 MC `P(hit)`） |
| `train/v3_losses.py` | `L232–425` | `extract_step_gt_labels` & `compute_model_a_loss` |
| `project/agent/sim/TEST_RESULTS.md` | `L7–29` | V3.5 全套实测指标（3-Seed 闭环 / Stage5 / MuJoCo / CPU 延迟） |
