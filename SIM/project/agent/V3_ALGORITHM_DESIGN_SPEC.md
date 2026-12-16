# RoboMaster V3 算法设计候选方案与研究假设（Proposal）

> **文档状态**：**已实施并形成 ADR-018（历史架构规格留档）** — 本规格书于 v1.2 勘误版终审通过后已按计划完成实现、消融实验及双基准验收，最终产出并锁定 `Model A v3.2`（`runs/v3_model_a_v32/v3_final.onnx`，详见 `HANDOFF.md` 与 `DECISIONS.md` ADR-018）；本文保留作为原始 V3 设计与冻结条款溯源记录。现行 `v2s2` 与 `1175` fallback 均保持只读未改，P1 实机协议保持暂停。  
> **修订记录**：
> - **v1.1（2026-12-14）**：依据初审 R-01 至 R-07，统一四级证据体系、修正统计表述、对齐 `ADR-016` 距离范围、拆分历史实验表、补充独立部署授权边界声明。
> - **v1.2（2026-12-14）**：依据复审 R-08 至 R-12，① 修正 `EXP-005` 评价协议为 `3 seeds × 2 episodes`（并同步修正 `EXPERIMENTS.md:L26`）；② 补全 `HANDOFF.md:L43-L50` 与 `archive/EXPERIMENTS_FULL_2026-12-14.md:L130` 单种子诊断来源；③ 同步统一 `HANDOFF.md:L45`、`PROGRESS.md:L17`、`EXPERIMENTS.md:L16`、`TEST_RESULTS.md:L10`、`DECISIONS.md:L151` 五份有效文档的静态子集统计措辞；④ 第 7.2 节按 `已冻结 / 候选 / 待决策 / 历史参考` 明确划分条款状态；⑤ 清理全文残留的绝对化/无条件强断言并全篇贯彻四级证据标签。
> - **v1.2 勘误（2026-12-14）**：依据终审剩余两项关闭条件，修正 `EXP-007`（随机种子标为“未记录”）、`EXP-009`（来源改为 `L148` 并注明单种子）两处溯源（R-05），并将第 7.2 节中“全量验证与构建门槛（已冻结，`AGENTS.md §3`）”与“ONNX 数值一致性阈值（候选）”拆分为独立行（R-11）。

## 证据分级声明（全文适用）

为严格区分已有记录与未经验证的推断，本文对各章节与核心论断统一标注四类证据状态：
- **`[已观察事实]`**：有仓库代码行或原始实验归档直接支撑。
- **`[理论推断]`**：在明确列出的数学/物理假设下推出的结论，尚未经闭环实验验证。
- **`[待验证假设]`**：基于代码或理论提出的性能归因或改进猜想，需由第 7 节消融实验证伪或证实。
- **`[已验证结论]`**：具备可追溯双基准实验与完整统计记录的结论（本 Proposal 尚未产生新的此类结论）。

---

## 0. 项目背景与历史基线溯源（`[已观察事实]`）

### 0.1 硬件与部署环境（`[已观察事实]`）
- **载体**：RoboMaster 步兵 / 哨兵（17mm 弹丸），双轴达妙 DM4310 v1.1 云台；
- **相机**：海康 MV-CS016-10UC + 6mm 镜头（60~200+ Hz 异步视觉，无硬件时间同步）；
- **下位机控制**：1000 Hz 惯性系角度-角速度串级 PID + 速度前馈；
- **上位机计算**：MOREFINE M9 Pro（Intel i7-13620H，无独显），纯 C++20 + Intel OpenVINO Runtime（`deploy_cpp/`），100 Hz 策略控制循环（`dt = 0.01s`）；注：实机 OpenVINO 加载与 M9 Pro 实测延迟尚未验证（见 `project/agent/sim/HANDOFF.md:L61`）。

### 0.2 当前核心基线记录（`[已观察事实]`）

| 模型 / 基线 | 原始来源 | 评价口径（注意区分协议差异） | Hit% | SpinOnly | SpinMove | HPS | Err | 原始记录说明 |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `1175_top3pad`（fallback） | `HANDOFF.md:L31-L37`, `PROGRESS.md:L12` | Stage5 0.5–5m（3 seeds × 3 ep） | 49.62% | 34.74% | 30.53% | 9.79/s | 4.10° | 78 维补零 fallback，禁止部署 |
| `1175_top3pad`（fallback） | `HANDOFF.md:L43` | MuJoCo 20 ep/cell | 54.84% | — | — | — | — | 跨引擎对照基线 |
| `v2s2`（当前锁定） | `HANDOFF.md:L31-L37`, `EXPERIMENTS.md:L15` | Stage5 0.5–5m（3 seeds × 3 ep） | **56.18%** | **43.31%** | **35.33%** | **11.08/s** | **3.77°** | 78 维 tri-plate + 残差 lead head + 0.2–0.8 静态衰减 |
| `v2s2`（当前锁定） | `HANDOFF.md:L43-L50`, `TEST_RESULTS.md:L10` | MuJoCo 20 ep/cell | **57.44%** | — | — | — | — | 总体 +2.60pp vs 1175（配对 t=4.33）；Spin/SpinMove 子集 +3.41pp（t=3.50）；`target=Static` 子集 +0.23pp（t=0.51，未检出显著差异；*统计注：未拒绝零假设不构成正式非劣性证明，此处作历史描述性记录*） |
| Oracle Lead（单种子诊断） | `archive/EXPERIMENTS_FULL_2026-12-14.md:L130`（摘要见 `PROGRESS.md:L10`） | **Stage5 0.5–5m（`soup α=0.75`，仅 `seed1234` 单随机种子诊断）** | 69.6% | 56.1% | 50.0% | 13.7/s | 2.40° | 将预测 lead 替换为真实 lead 的单种子诊断实验（非 3×3 统一验收口径；未做开火窗口门控） |

### 0.3 历史已淘汰 / 归档路线独立溯源表（`[已观察事实]`）

| 实验 / 路线 | 原始来源 | 评价口径 | 实测结果 | 原始结论与状态 |
| --- | --- | --- | --- | --- |
| Top-3 raw 直接喂 actor | `archive/EXPERIMENTS_FULL_2026-12-14.md:L87-L90`, `PROGRESS.md:L11`, `EXPERIMENTS.md:L24` | Stage5 0.5–5m（3 seeds × 2 ep） | Hit 48.25±0.21%（低于 1175 的 49.28±0.68%） | Rejected（仅 SpinOnly +1.17pp） |
| 5.5–8m 距离加权（EXP-003） | `DECISIONS.md:L138`（ADR-016）, `EXPERIMENTS.md:L25` | 30% 5.5–8m 训练权重 | 与 0–5m 优先目标相反 | Stopped |
| 0–5m 难例 4×4 cell 加权（EXP-005） | `archive/EXPERIMENTS_FULL_2026-12-14.md:L87-L88,L101,L106`, `EXPERIMENTS.md:L26` | **Stage5 0.5–5m（3 seeds × 2 ep）** | Hit 49.57±0.66%（+0.29pp vs 1175 49.28%，单元互有胜负） | Rejected（保留权重供插值诊断） |
| estimator-only（EXP-007） | `archive/EXPERIMENTS_FULL_2026-12-14.md:L131`, `EXPERIMENTS.md:L27` | Stage5 0.5–5m（随机种子未记录） | Hit 50.5%（低于 soup 51.7%）、Err 5.17° | Rejected |
| 解析“车体中心” lead（EXP-008） | `archive/EXPERIMENTS_FULL_2026-12-14.md:L138-L143`, `EXPERIMENTS.md:L28` | Stage5 0.5–5m（`seed1234` 单种子） | 预测中心 32.8% / 真实中心 39.9%（低于 soup 51.7%） | Rejected |
| 手工板感知 lead v1（EXP-009） | `archive/EXPERIMENTS_FULL_2026-12-14.md:L148`, `EXPERIMENTS.md:L29` | Stage5 0.5–5m（`soup α=0.75`，`seed1234` 单种子） | Hit 29.2%、SpinOnly 19.3%、SpinMove 15.5%、Err 7.14° | Rejected |
| 专用 lead head v1（ungated） | `PROGRESS.md:L15`, `EXPERIMENTS.md:L30` | Stage5 / MuJoCo | Stage5 53.54%；MuJoCo 静态回退 | Rejected |
| 硬 Gate4 | `PROGRESS.md:L16`, `EXPERIMENTS.md:L30` | Stage5 / MuJoCo | Stage5 51.22%；MuJoCo 55.76%（+0.92pp，t=1.21 不显著） | 备选归档（不作主方案） |
| Soft gate | `PROGRESS.md:L16`, `EXPERIMENTS.md:L30` | Stage5（仅 `seed1234` 单种子） | Stage5 50.4%（sim Hit 更低） | 备选归档（不作主方案） |
| v2 无静态衰减 | `EXPERIMENTS.md:L31` | Stage5 / MuJoCo | Stage5 57.90%、MuJoCo 56.68%，但静态回退 3–5pp | 被 v2s2 替代 |
| EXP-014b `actor_head` 微调 | `PROGRESS.md:L18`, `EXPERIMENTS.md:L32` | 训练内 eval 追踪 | baseline 56.8% → 55.5% → 54.9% → 49.0% | Rejected，已停止并回退 v2s2 |

---

## 1. 任务范围、决策对齐与 Sim2Real 契约（`[已观察事实]` / 已冻结红线）

- **现行有效范围决策（`DECISIONS.md:L133-L141` ADR-016 / `HANDOFF.md:L67`）**：**0–5m 是硬指标，5m 以外非硬性，不得为 5.5–8m/8m+ 增加训练权重。** 本 Proposal 主体严格遵守 ADR-016，训练与验收全部聚焦 `0.5–5.0 m`。
- **现行工程与 Sim2Real 红线（`ADR-001` / `ADR-002` / `ADR-017` / `AGENTS.md`）**：
  1. **输入锁定为 78 维真实传感器观测**（`sim/auto_aim_env.py:L254-L279`）：
     - `[0:18]` Plate 1（最正可见同 ID 装甲板，按 `cos_inc` 降序）：`corners_norm[8], pnp_pos/8[3], pnp_rot6d[6], valid[1]`
     - `[18:36]` Plate 2：同上 18 维
     - `[36:54]` Plate 3：同上 18 维
     - `[54:60]` 视觉元信息：`is_new_frame[1], vision_age_norm[1], armor_size[1], cls_onehot[3]`
     - `[60:72]` IMU & 编码器：`g_body[3], gyro*0.2[3], accel*0.1[3], pitch_enc[1], sin(yaw_enc)[1], cos(yaw_enc)[1]`
     - `[72:78]` 火控与历史动作：`v_prev_norm[1], fire_ready[1], cooldown_rem[1], prev_action[3]`
     - 推理期严禁使用任何世界绝对 Yaw 与特权真值（特权真值仅用于训练期损失计算）。
  2. **输出保持 3 维** `action = [Δyaw_norm, Δpitch_norm, fire_logit] ∈ [-1, 1]^3`：
     - `yaw_des = wrap(yaw_cur + act_scale_yaw * Δyaw_norm)`
     - `pitch_des = clamp(pitch_cur + act_scale_pitch * Δpitch_norm, ego_pitch + soft_min, ego_pitch + soft_max)`（Option A 限位：硬 `[-10.0°, +45.0°]` / 软 `[-9.5°, +40.0°]`）
     - `fire = (fire_logit > thresh) & (cooldown == 0)`，严格 `<= 20.0 Hz`（最小发射间隔 `50 ms` = `5` 步）。
  3. **随机弹速约束**：每发 17mm 弹丸出膛初速独立随机采样于 `[24.0, 25.0] m/s`，仅上一发弹丸出膛后可从裁判系统观测 `v_prev`。
  4. **部署接口契约**：单 ONNX 文件 `(obs[1, 78], h_in) -> (action_mean[1, 3], est_pred[1, 15], h_out)`；若修改 GRU 层数或隐层宽度，需同步更新 `deploy_cpp/include/types.hpp` 中的隐状态维度并通过全量本地校验。

---

## 2. 针对 `v2s2` 的代码观察与待验证瓶颈假设

> **方法论声明**：本节严格区分 **`[已观察事实]`（代码实现与已有日志）** 与 **`[待验证假设]`（瓶颈归因猜想）**。仅靠代码审计无法确立因果关系或各项因素的贡献排序；所有假设均须由第 7 节消融实验检验。

1. **假设 H1（离散切板回归误差假设）**
   - `[已观察事实]`：`sim/ballistics.py:L112-L122` 在算出 4 块板提前角后通过 `argmin(-cos_inc + 0.04*ang_err)` 选出单一 `(best_dyaw, best_dpitch)`；`train/train_lead.py:L128` 以无状态 2 维 MLP `lead_head` 配合 Huber 损失直接回归该目标；`EXPERIMENTS.md:L14` 记录 `v2s2` 验证集 lead RMSE 为 `3.387° / 1.173°`。
   - `[待验证假设]`：在高速小陀螺切板边界，目标提前角存在较大阶跃跳变；单峰回归器在该区域倾向于输出条件期望（两板加权平均），可能是 yaw RMSE 较高与 Spin/SpinMove 失准的重要影响因素之一。
2. **假设 H2（冻结旧主干表征与容量受限假设）**
   - `[已观察事实]`：`train/train_lead.py:L100-L108` 冻结了由旧 60 维 `soup α=0.75` 转换而来的 `actor_norm / obs_embed / GRU(128)`，仅训练 `lead_head`；`Plate 3`（`obs[36:54]`）未参与过该 GRU 权重训练。
   - `[待验证假设]`：端到端使用 78 维原生序列训练更高容量时序编码器（如 GRU-256），可能提升三板时空融合及复杂复合机动（如 `SpinMove×SpinMove`）的状态估计精度。
3. **假设 H3（正弦变速小陀螺高阶角加速度缺失假设）**
   - `[已观察事实]`：`sim/auto_aim_env.py:L304-L310` 中 `est_target` 仅包含瞬时角速度 `tgt_yaw_vel`（$\omega$），未显式监督角加速度 $\dot\omega$ 或高阶项；`sim/target_arena.py:L236,L317-L325,L388-L399` 对 50% 小陀螺样本采用正弦变速旋转。
   - `[待验证假设]`：在 `ToF ≈ 0.1–0.2s` 期间，缺少 $\dot\omega$ 建模会引入相位滞后（条件误差估算见 5.2 节）；显式预测高阶项或多步未来板位置预期可降低变速小陀螺误差。
4. **假设 H4（纯平移工况被静态衰减误关闭假设）**
   - `[已观察事实]`：`train/networks.py:L190-L198` 与 `L385-L393` 仅依据 `spin = est_pred[:, 6].abs() * 12.0` 计算 `0.2–0.8 rad/s` 衰减系数 `atten`。当敌方纯平移（`ω = 0, v > 0`）且估计器输出 `spin ≈ 0` 时，`atten = 0`，`lead_head` 残差被置零。
   - `[待验证假设]`：将静态正则/门控改为考虑总相对运动量（而非仅 `|ω|`），预期可改善纯平移相关单元的提前量精度。
5. **假设 H5（Off-Policy 采样偏差、旧 `actor_head` 偏置与盲泼开火假设）**
   - `[已观察事实]`：`train/train_lead.py:L121` 使用 `use_lead_head=False` 采集长度 `120` 步（`1.2s`）的轨迹；推理时 `train/networks.py:L408-L414` 仍将冻结旧 `actor_head` 输出的 `0.35 * raw_act` 叠加于 `lead_head` 输出之上；`v2s2` Stage5 HPS 为 `11.08/s`、Hit `56.18%`（对应平均射频约 `19.7/s`，接近 20Hz 上限）。
   - `[待验证假设]`：通过多轮闭环 DAgger（4s 长序列）、移除旧 `actor_head` 历史偏置并引入校准命中概率开火头 `P(hit)`，预期可改善闭环分布偏移并减少切板/大入射角瞬间的无效空枪。

---

## 3. 候选数学框架：无绝对 Yaw 的重力对齐水平坐标系 $\mathcal{L}(t)$（`[理论推断]`）

本节在明确列出的假设 A1–A3 下，提出基于 IMU 重力向量构造瞬时水平坐标系 $\mathcal{L}(t)$ 的数学框架。

### 显式前置假设
- **假设 A1（姿态重力向量可用性）**：输入 `obs[60:63]` 的 $\mathbf{g}_b$ 满足仿真 `sim/math_utils.py:L20-L74` 定义，即 $R_{wb} = R_z(\text{yaw}) R_y(-\text{elev}) R_x(\text{roll})$ 且 $\mathbf{g}_b = -R_{wb}[2,:] = [-\sin(\text{elev}), -\cos(\text{elev})\sin(\text{roll}), -\cos(\text{elev})\cos(\text{roll})]^T$（实机需依赖下位机姿态滤波准确度，存在滤波误差风险）。
- **假设 A2（仿真水平板模型）**：在当前仿真 `sim/target_arena.py:L408-L414` 中，敌车 4 块装甲板在世界水平面旋转且法向 $n_z = 0$（实车装甲板后倾角偏差见第 8 节 #5）。
- **假设 A3（短时常速/匀加速近似）**：在弹丸飞行时间 $\Delta t = \text{ToF} \in [0.02, 0.22]\text{ s}$ 内，近似认为自身底盘加速度与敌车变向误差可并入短时相对加速度项 $\mathbf{a}_{\text{rel}}$ 及残差补偿。

### 坐标系变换与可观性推导（`[理论推断]`，在假设 A1–A3 下成立）
1. **俯仰与横滚恢复**（在 Option A 俯仰限位 `elev ∈ [-10°, +45°]` 下 $\cos(\text{elev}) > 0.707$，数值上远离 $\pm 90^\circ$ 万向节奇点）：
   $$\text{elev} = \arcsin\big(\text{clamp}(-g_{b,x},\ -0.999,\ 0.999)\big), \qquad \text{roll} = \text{atan2}(-g_{b,y},\ -g_{b,z})$$
2. **体坐标系 $\mathcal{B}$ 到水平系 $\mathcal{L}(t)$ 的旋转矩阵**：
   $$R_{\mathcal{L}\mathcal{B}} = R_y(-\text{elev})\,R_x(\text{roll}) = R_z(-\text{yaw}_{\text{gimbal}}(t))\,R_{wb}(t)$$
3. **相对速度可观性**：在假设 A1–A3 及 `sim/ballistics.py:L79` 的速度继承方程下：
   $$\mathbf{r}_k(\Delta t) = \mathbf{p}_{\text{armor},k}(t+\Delta t) - \mathbf{p}_{\text{pivot}}(t) - \mathbf{v}_{\text{ego}}\Delta t \approx \underbrace{\big(\mathbf{p}_c(t) - \mathbf{p}_{\text{pivot}}(t)\big)}_{\mathbf{p}_{c,\mathcal{L}}(t)} + \underbrace{(\mathbf{v}_{\text{tgt}} - \mathbf{v}_{\text{ego}})}_{\mathbf{v}_{\text{rel},\mathcal{L}}(t)}\Delta t + \tfrac{1}{2}\mathbf{a}_{\text{rel},\mathcal{L}}\Delta t^2 + \mathbf{d}_k\big(\theta_{\mathcal{L}}(t+\Delta t)\big)$$
   在该近似模型下，单独不可观的绝对 $\mathbf{v}_{\text{ego}}$ 与 $\mathbf{v}_{\text{tgt}}$ 合并为相对速度 $\mathbf{v}_{\text{rel},\mathcal{L}}$；在时刻 $t$ 冻结的瞬时惯性参考系 $\mathcal{L}(t)$ 中，当前云台 Yaw 为 $0$，重力为 $[0, 0, -9.81]^T$，敌车旋转角运动即为惯性角运动 $(\omega, \dot\omega, \ddot\omega)$。

---

## 4. 候选网络架构与对照方案（`[待验证假设]`）

### 4.1 候选主方案（Model A）：Neural-Physics 4-Plate Hybrid

```
obs_t [78] ──► RunningNorm + (可选消融) L系几何预变换特征
                    │
                    ▼
          时序编码器：1-Layer / 2-Layer GRU (hidden=256) ◄──► h_{t-1} / h_t
                    │ (feat_t [256])
       ┌────────────┼──────────────────────────────┐
       ▼            ▼                              ▼
[1. 连续物理状态头]  [2. 有界动力学残差头]        [3. 校准开火概率头]
  StateHead(MLP)     ResidualHead(MLP)            FireProbHead(MLP)
  输出 17 维连续状态  输出 δa ∈ [-δ_max, +δ_max]   输出 logit_hit -> p̂_hit ∈ (0,1)
       │            │                              │
       ▼            │                              │
[内置可微 3D 四板弹道层] (零参数, ONNX 原生)         │
  展开4板 -> 4步迭代气阻ToF -> 选板                 │
  输出 (dyaw_phys, dpitch_phys, 4板特征)           │
       │            │                              │
       └──────►  (+) ◄─── 残差补偿 (phys detach)   │
                  │                                ▼
                  ▼                      fire_logit = f(p̂_hit, τ)
       action = [clamp(dyaw/s_y), clamp(dpitch/s_p), fire_logit]
```

#### 模块 1：连续整车物理状态头（17 维，候选设计）
在 $\mathcal{L}(t)$ 系下预测当前策略时刻 $t$ 的状态（目标是由 GRU 隐式融合视觉延迟 `vis_delay + vision_age`）：
1. 车体中心相对云台 pitch 转轴位置：$\hat{\mathbf{p}}_c \in \mathbb{R}^3$（米）；
2. 相对线速度 $\hat{\mathbf{v}}_{\text{rel}} \in \mathbb{R}^3$（m/s）与水平相对线加速度 $\hat{\mathbf{a}}_{\text{rel},xy} \in \mathbb{R}^2$（裁剪至 `[-5, 5] m/s²`）；
3. 周期对称底盘相位：$(\hat{s}_2, \hat{c}_2) = \text{L2Norm}(\text{raw}_{2\text{d}}) = (\sin 2\phi, \cos 2\phi)$，恢复 $\hat\phi = \frac{1}{2}\text{atan2}(\hat{s}_2, \hat{c}_2) \in [-\frac{\pi}{2}, \frac{\pi}{2})$；
4. 旋转动力学：$(\hat\omega, \hat{\dot\omega}, \hat{\ddot\omega}) \in \mathbb{R}^3$（有界映射至 `[-13, 13] rad/s`, `[-40, 40] rad/s²`, `[-300, 300] rad/s³`；二阶 vs 三阶作为显式消融项）；
5. 对称几何：双半径 $(\hat r_A, \hat r_B) \in [0.16, 0.42]\text{ m}$（Sigmoid 映射）与半高度差 $\hat{\Delta z}_{\text{half}} = \frac{z_A - z_B}{2} \in [-0.08, +0.08]\text{ m}$（Tanh 映射）。

#### 模块 2：ONNX 内置可微 3D 四板弹道层（零参数，候选设计）
在假设 A1–A3 下，对 $k \in \{0, 1, 2, 3\}$ 并行计算：
1. **有界相位外推**（截断 $\Delta t_{\text{eff}} = \min(\Delta t_k, 0.25)$）：
   $$\hat\theta_k(\Delta t_k) = \hat\phi + k\frac{\pi}{2} + \hat\omega\,\Delta t_k + \frac{1}{2}\hat{\dot\omega}\,\Delta t_{\text{eff}}^2 + \frac{1}{6}\hat{\ddot\omega}\,\Delta t_{\text{eff}}^3$$
   $k \in \{0, 2\}$ 取 $(\hat r_A, +\hat{\Delta z}_{\text{half}})$，$k \in \{1, 3\}$ 取 $(\hat r_B, -\hat{\Delta z}_{\text{half}})$；生成 3D 板心 $\hat{\mathbf{p}}_k(\Delta t_k)$ 与法向 $\hat{\mathbf{n}}_k(\Delta t_k) = [\cos\hat\theta_k, \sin\hat\theta_k, 0]^T$。
2. **4 次定点迭代含气阻弹道解算**（形式同 `sim/ballistics.py:L39-L85`，标称 $v_{\text{nom}} = 24.5\text{ m/s}$，$k_d = 0.019\text{ m}^{-1}$，$L_{\text{muzzle}} = 0.236\text{ m}$）：
   $$r_h = \max\!\left(\sqrt{\hat p_{k,x}^2 + \hat p_{k,y}^2},\ 0.15\right),\quad \text{elev}_k = \text{atan2}\!\left(\hat p_{k,z} + \tfrac{1}{2}g\,\text{ToF}_k^2,\ r_h\right)$$
   $$x_{\text{flight}} = \max(r_h - L_{\text{muzzle}}\cos\text{elev}_k,\ 0.05),\quad \text{ToF}_k \leftarrow \frac{\exp(\text{clamp}(k_d x_{\text{flight}}, 10^{-5}, 2.0)) - 1}{k_d \cdot \max(v_{\text{nom}}\cos\text{elev}_k,\ 10.0)}$$
3. **4 板提前角与入射角**：
   $$\Delta\text{yaw}_k = \text{atan2}(\hat p_{k,y},\ \hat p_{k,x}), \quad \Delta\text{pitch}_k = \text{clamp}(\text{elev}_k, \text{pitch}_{\min}, \text{pitch}_{\max}) - \text{elev}_{\text{cur}}, \quad \cos\alpha_k = -\frac{\hat{\mathbf{p}}_k \cdot \hat{\mathbf{n}}_k}{\|\hat{\mathbf{p}}_k\|}$$
4. **选板规则（含入窗预瞄消融项）**：
   - 基线选板（$\beta = 0$，形式同 `sim/ballistics.py:L112`）：
     $$c_k^{\text{base}} = -\cos\alpha_k(\text{ToF}_k) + 0.04\sqrt{\Delta\text{yaw}_k^2 + \Delta\text{pitch}_k^2} + 10\cdot\mathbb{I}(\cos\alpha_k \le \cos 65^\circ)$$
   - 入窗预瞄候选（$\beta \in [0, 0.5]$，前瞻 $\delta t_{\text{slew}} \approx 0.03\text{ s}$）：
     $$c_k = -(1-\beta)\cos\alpha_k(\text{ToF}_k) - \beta\cos\alpha_k(\text{ToF}_k + \delta t_{\text{slew}}) + 0.04\,\text{ang\_err}_k + 10\cdot\mathbb{I}(\cos\alpha_k \le \cos 65^\circ)$$
   - 推理期取 $k^* = \arg\min_k c_k$ 输出 $(\Delta\text{yaw}_{\text{phys}}, \Delta\text{pitch}_{\text{phys}})$，预期可缓解单峰回归在切板边界的均值化问题。

#### 模块 3：有界动力学残差头（ResidualHead，候选设计）
- 输入：`[feat_t, obs_n, state_pred, selected_plate_phys(4), all4_plate_feats(16)]`
- 输出：$[\delta_{\text{yaw}}, \delta_{\text{pitch}}] = \delta_{\max} \odot \tanh(\text{MLP}(\cdot))$，候选上界 $\delta_{\max} = [0.05\text{ rad}(\approx 2.86^\circ),\ 0.035\text{ rad}(\approx 2.0^\circ)]$。
- 目标：吸收未知 `action_delay`、外参误差、伺服滞后与气阻偏差；通过 `detach()` 截断流向物理层的梯度以降低捷径耦合风险；以总运动量平滑正则替代仅看 $|\omega|$ 的硬截断衰减。

#### 模块 4：校准命中概率开火头（Calibrated `P(hit)` Head，候选设计）
- 输入：`[feat_t, obs_n, state_pred, selected_plate_phys(4), final_aim(2)]`
- 输出：$\hat p_{\text{hit}} = \sigma(\text{logit}_{\text{hit}}) \in (0, 1)$；映射到动作通道 2：$\text{fire\_logit} = \text{clamp}(\text{logit}_{\text{hit}} - \text{logit}(\tau), -1, 1)$，通过推理期阈值 $\tau$ 扫描 Hit–HPS 权衡曲线。

### 4.2 候选对照方案（Model B）：Pure-Neural 4-Plate Multi-Head + Selector（`[待验证假设]`）
- 与 Model A 共享相同的 78 维 GRU-256 主干、BPTT、DAgger 数据流与 `P(hit)` 头；
- 用纯神经多板头替换物理弹道层：直接输出 4 块候选板提前角 $\hat{\mathbf{L}} \in \mathbb{R}^{4 \times 2}$ + 预测入射角 $\widehat{\cos\alpha}_k$ + 选板 logits $\hat{\mathbf{q}} \in \mathbb{R}^4$，通过序列一致 $C_4$ 循环匹配损失监督，推理期以 `argmax(q)` 选板。
- 用途：作为可证伪对照组，检验内置物理弹道层是否相对纯神经多板头具有真实统计优势。

---

## 5. 对称性匹配、外推误差分析与 MC 软标签（`[理论推断]`）

### 5.1 正方形（$C_4$）与长方形（$C_2$）序列一致循环匹配损失（`[理论推断]`）
- **问题分析**：在仿真理想针孔模型且无装甲板个体 ID 区分的假设下，正方形敌车（$r_1=r_2, z_1=z_2$）旋转 $\pi/2$ 后的单帧与序列视觉观测不可区分，却对应相反的 $(\sin 2\theta, \cos 2\theta)$ 标签；若直接按仿真 `tgt_yaw` 监督，期望最优解在等概率歧义下趋近 $(0,0)$；若按 `r1 > r2` 硬排序，则在 $r_1 \approx r_2$ 附近存在不连续跳变。
- **候选解法（Sequence-Consistent $C_4$ Cyclic Matching）**：
  - 在刚体 4 板循环群模型下，预测 4 板与真值 4 板间存在 4 种等价循环偏移 $s \in \{0, 1, 2, 3\}$。在整条序列层面选取最小循环偏移 $s^*$（目标是在序列内保持相位标识时间一致，并在 $r_1 \to r_2$ 过渡区保持损失函数连续）：
    $$s^* = \arg\min_{s \in \{0,1,2,3\}} \frac{1}{T}\sum_{t=1}^{T}\sum_{j=0}^{3} \Big(\mathcal{H}_\delta\big(\hat{\mathbf{p}}_{t,j} - \mathbf{p}^{\text{gt}}_{t,(j+s)\bmod 4}\big) + \lambda_n \big(1 - \hat{\mathbf{n}}_{t,j}\cdot \mathbf{n}^{\text{gt}}_{t,(j+s)\bmod 4}\big)\Big)$$
  - 在 $s^*$ 下同步计算：当前 4 板几何损失 $\mathcal{L}_{\text{cur4}}$、多步未来（$\tau \in \{0.06, 0.14, 0.22\}\text{ s}$ 与各板 $\text{ToF}$）4 板轨迹损失 $\mathcal{L}_{\text{fut4}}$、以及无对称歧义物理量的辅助 Huber 损失 $\mathcal{L}_{\text{kin}}$。

### 5.2 正弦变速小陀螺外推截断误差上界（`[理论推断]`，理想无噪情形）
在仿真纯正弦调速模型且理想无噪的极端 5m 工况（$A = 4\text{ rad/s}, f = 1.2\text{ Hz}, \Omega = 7.54\text{ rad/s}, \text{ToF} = 0.18\text{ s}$）下，泰勒截断误差上界估算为：
- 一阶 $\omega$：$\frac{1}{2}A\Omega\,\text{ToF}^2 \approx 28^\circ$；
- 二阶 $(\omega, \dot\omega)$：$\frac{1}{6}A\Omega^2\,\text{ToF}^3 \approx 12.6^\circ$；
- 三阶 $(\omega, \dot\omega, \ddot\omega)$：$\frac{1}{24}A\Omega^3\,\text{ToF}^4 \approx 4.3^\circ$。
- *适用限制*：以上仅为无噪截断误差上界；含 PnP 噪声环境下高阶导数信噪比可能下降，二阶 vs 三阶须由第 7 节受控消融实测判定。

### 5.3 视张角归一化瞄准损失与 `P(hit)` MC 软标签（`[待验证假设]`）
- **视张角归一化 Huber 损失**：以装甲板当前视张角 $\theta_w = w_{\text{armor}}/d,\ \theta_h = h_{\text{armor}}/d$ 对最终瞄准角误差做归一化，预期可平衡近远距离命中灵敏度差异。
- **`P(hit)` 软标签**：采样阶段每步并行执行 $K = 8$ 次 `ballistics.evaluate_shot_hit`（独立抽样 $v_{\text{shot}} \sim U[24, 25]\text{ m/s}$ + `spread_std_rad` + `fire_delay_s`），得到期望命中率估计 $p_{\text{hit},t}^* \in \{0, 1/8, \dots, 1\}$，以 Soft-BCE 训练 `FireProbHead` 并在验证集检验 ECE 校准误差。

---

## 6. 训练流水线、范围对齐与 DAgger 方案（`[待验证假设]`）

### 6.1 联合损失与序列 BPTT（`[待验证假设]`）
$$\mathcal{L}_{\text{total}} = w_1\mathcal{L}_{\text{cur4}} + w_2\mathcal{L}_{\text{fut4}} + w_3\mathcal{L}_{\text{kin}} + w_4\mathcal{L}_{\text{aim\_norm}} + w_5\mathcal{L}_{\text{res\_reg}} + w_6\mathcal{L}_{\text{fire}}$$
- 候选配置：轨迹长度 $T = 400$ 步（`4.0s`），前 `warmup = 15` 步降权/mask；采用全长或 `100` 步分段 TBPTT + AdamW + Cosine LR + 梯度裁剪。

### 6.2 距离范围策略（对齐 `ADR-016`）与多轮 DAgger（`[待验证假设]`）
- **主实验距离分布（`[已冻结]`，遵守 `ADR-016` / `HANDOFF.md:L67`）**：主体采样于 `0.5–5.0 m`，4×4 机动矩阵均匀分布，开启完整 Stage5 DR。
- **经审批的 `5.0–7.5 m` 边界保护微调例外（`[已冻结]`，用户 2026-12-14 批准）**：允许在 V3.2 边界保护微调中混入 **`10%` 的 `5.0–7.5 m`** 样本（主体仍为 `90%` `0.5–5.0 m`），仅用于消除 MuJoCo `0.8–7.5 m` 跨引擎测试中 `6.5–7.5 m` 未训外推区的静态掉分，不得降低 `0.5–5.0 m` 主验收指标。
- **DAgger 迭代（`[候选]`，Round 0 → Round 3）**：
  - **Round 0**：以 `Oracle Lead + 轻微高斯瞄准扰动 (σ = 0.03~0.08)` 采集 4s 轨迹预训练 Model A & Model B；
  - **Round 1 ~ 3**：以当前模型自身闭环控云台采集新轨迹（候选配比：混入 `20%` 探索扰动 + `30%` 历史回放），重新标注真值与 $K=8$ MC `P(hit)` 标签并迭代更新。

---

## 7. 消融实验计划、验收条款治理表与授权边界

### 7.1 消融实验清单（用于检验第 2 节假设 H1–H5）
1. **Oracle 上限拆解（`[候选]`）**：在 Stage5 `0.5–5.0 m` 统一 3×3 协议下对比「盲泼 Oracle」vs「Oracle + 真值 $p_{\text{hit}}^* > \tau$」vs「Oracle + 入窗预瞄（$\beta > 0$）」（消除此前 Oracle 仅 `seed1234` 单种子的口径差异）；
2. **架构对照（`[候选]`）**：Model A（Neural-Physics）vs Model B（Pure-Neural 4-Plate Multi-Head），同时消融 `1-Layer GRU(256)` vs `2-Layer GRU(256)` 与「二阶 $(\omega,\dot\omega)$ vs 三阶 $(\omega,\dot\omega,\ddot\omega)$」；
3. **选板消融（`[候选]`）**：$\beta = 0$ vs $\beta > 0$（`t + ToF + 30ms`）；
4. **Hit–HPS 帕累托曲线（`[候选]`）**：扫描 $\tau \in [0.25, 0.70]$ 输出完整 `Hit% / HPS / SPS` 曲线与 ECE 校准曲线。

### 7.2 仿真验收条款与决策状态表（替代 `v2s2` 门禁）

条款状态定义：**`已冻结`**（现行有效工程/红线决策，不可违背）；**`候选`**（本 Proposal 提议，冻结前可微调）；**`待决策`**（需用户正式拍板确认）；**`历史参考`**（仅供追溯对照）。

| 条款项 | 内容 | 条款状态 | 依据 / 说明 |
| --- | --- | :---: | --- |
| 安全与物理红线 | 严格 `<= 20.0 Hz` 火控、Option A 俯仰硬/软限位、每发 `24–25 m/s` 随机弹速、78 维合法 Sim2Real 输入 | **已冻结** | `AGENTS.md`, `ADR-001`, `ADR-002`, `ADR-017` |
| 产物保护红线 | 不覆盖 `v2s2`（`lead_head_v2s2.onnx`）与 `1175` fallback（`1175_top3pad.onnx`） | **已冻结** | `HANDOFF.md:L52-L63`, `ADR-017` |
| 全量验证与构建门槛 | `tests/test_pipeline.py` PASS；`cmake --build deploy_cpp/build -j4` PASS | **已冻结** | `AGENTS.md §3`（L39–L50） |
| ONNX 数值一致性阈值 | ONNX vs PyTorch `max_abs_diff < 1e-5` | **候选** | 本 Proposal 提议阈值（`AGENTS.md §3` 未指定具体数值上限；现行 `v2s2` 实测 `1.07e-06` 见 `HANDOFF.md:L60`） |
| 双基准统一评测协议 | Stage5 `0.5–5.0 m`（3 seeds × 3 ep）+ MuJoCo `20 ep/cell` | **已冻结** | `HANDOFF.md:L71`, `ADR-016` |
| Stage5 0–5m 精度门槛 | 总体 Hit%、SpinOnly、SpinMove 均高于 `v2s2`（`56.18% / 43.31% / 35.33%`） | **候选** | 历史基线见 `HANDOFF.md:L31-L37` |
| MuJoCo 跨引擎门槛 | 16 单元配对均值显著高于 `v2s2`（`57.44%`，配对 t 检验 $p < 0.01$） | **候选** | 历史基线见 `HANDOFF.md:L43-L46` |
| Static 子集正式非劣门槛 | MuJoCo `target=Static` 4 单元配对均值差单侧 95% 置信下界 $> -1.5\text{pp}$（$\delta_{\text{NI}} = 1.5\text{pp}$） | **已冻结** | 用户授权确定 $\delta_{\text{NI}} = 1.5\text{pp}$，采用正式单侧非劣检验 |
| 分层 Hit–HPS 权衡工作点 | **低转速/非旋转（Static / Move 目标）HPS 必须维持高输出**（不低于 `v2s2` 同期低转速 HPS）；**高转速（SpinOnly / SpinMove 目标）允许降低 HPS 换取高 Hit%，但须严格满足 `HPS > 3.0/s`** | **已冻结** | 用户 2026-12-14 正式确认主验收口径 |
| M9 Pro CPU 延迟参考线 | 未来在真实 i7-13620H + OpenVINO 环境下单步推理目标 `< 0.5 ms` | **候选** | 当前尚未在真实 M9 Pro 实测（`HANDOFF.md:L61`） |
| 历史单种子 Oracle 基线 | `soup α=0.75` `seed1234` 盲泼 Oracle Hit 69.6% / SpinMove 50.0% | **历史参考** | `archive/EXPERIMENTS_FULL_2026-12-14.md:L130` |

### 7.3 部署授权边界声明（`[已冻结]`）
> **本规格书的评审通过、仿真验收通过或工程构建通过，均不构成实机部署授权。当前 P1 实机协议暂停状态、未部署/未上实机状态、未通过实机安全验证前禁止部署的红线以及 `1175` 仅作为 fallback 的约束保持不变。**

---

## 8. 主动暴露的 6 个潜在风险点（`[待验证假设]` / 待实验核查）

1. **视觉异步延迟与 IMU 时间起点对齐**：`obs_t` 含 `10–40 ms` 旧视觉帧 + 当前 100Hz IMU。隐式去延迟在极端变帧率或连续丢帧时可能引入相位偏置；需评估是否应在前端做显式 IMU 旋转补偿。
2. **$\ddot\omega$ 的噪声敏感性**：在含 PnP 噪声与异步采样抖动下，三阶导数可能信噪比过低甚至导致外推过冲，需由第 7.1 节二阶 vs 三阶消融实测判定。
3. **残差头与闭环伺服滞后**：单步监督（含 1 步超前标签）未必能充分补偿 `action_delay` 与 DM4310 闭环相位滞后；若闭环仍有明显滞后，需评估多步可微云台 rollout 或受控极小步长残差微调。
4. **临界角（45°）硬 `argmin` 选板抖动**：两块板 `cos_inc` 接近时硬 `argmin` 可能帧间抖动；需测试入窗预瞄项 $\beta$ 是否足以抑制抖动，或是否需引入显式选板滞回状态。
5. **实机装甲板倾角（Sim2Real Gap）**：实车步兵装甲板常见约 `15°` 后倾角，而当前仿真 `sim/target_arena.py:L414` 假设竖直板（$n_z = 0$）。物理层固定 $n_z = 0$ 在未来实机迁移时可能引入系统偏差，后续 Sim2Real 硬化阶段需考虑参数化倾角 $\gamma_{\text{armor}}$。
6. **C++ 隐状态契约与真实 CPU 延迟**：现行 `deploy_cpp/include/types.hpp` 定义 `kGruHidden = 128`（单层）、`kEstPredDim = 15`。升级为 `GRU(256)`（1 层或 2 层）需同步变更 C++ 隐状态张量形状，并在真实 i7-13620H + OpenVINO 上实测延迟后方可确认收益/开销比。
