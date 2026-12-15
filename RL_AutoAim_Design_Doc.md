# RoboMaster 强化学习自动瞄准与火控系统（RL Auto-Aim & Fire Control）工程规格书

> **2026-12-14 覆盖说明：本文 V1.8 是历史设计规格，不是当前实现说明。** 当前实现为 **78 维 tri-plate Actor + v2s2 残差 lead head**；文中 38/60 维观测、Top-2 前端、旧训练命令等已过时。当前断点、指标、接口与部署状态以 [`project/agent/sim/HANDOFF.md`](project/agent/sim/HANDOFF.md) / [`project/agent/sim/ACCURACY_PLAN.md`](project/agent/sim/ACCURACY_PLAN.md) 为准。

> **文档版本**：V1.8（已完整解析 `果冻布丁总装配.urdf`，自动提取惯量/质心/外参/3D 弹道净空与 Pitch 限位并落盘至 `configs/robot_config.yaml`；V1.8 起 Top-2 选板改为正面性 `cos_inc` 优先，见 ADR-012）  
> **状态**：历史设计规格；当前实现状态见上述覆盖说明。
> **核心目标**：面向 RoboMaster 实战，打造覆盖 **“自身 4 种运动 × 目标 4 种运动 × 3 种敌方车型（步兵/英雄/哨兵）”** 的端到端强化学习自瞄与开火决策系统，借鉴宇树（Unitree）关节底层控制与非对称训练范式，全链路面向 **Sim2Real** 无缝迁移。

---

## 1. 系统硬件基准与总体架构

### 1.1 已确定的硬件与作战边界
| 项目 | 确定规格 | 对仿真与算法设计的关键影响 |
| :--- | :--- | :--- |
| **己方机型与底盘** | 步兵 / 哨兵（17mm）；**全向轮底盘**：最大平移 $2.5\text{ m/s}$、最大加减速 $2.0\text{ m/s}^2$；小陀螺 **$0\sim 12\text{ rad/s}$**（$0.5\text{ s}$ 拉满，$\alpha_{\max}=24\text{ rad/s}^2$，含**正弦变速小陀螺**）；边转边走无硬功率限幅 | 仿真直接拉满 $2.5\text{ m/s} + 12\text{ rad/s}$ 全包络（天然覆盖赛场功率限幅子集）；机身加减速点头/颠簸倾角由动力学自动拟合 |
| **敌方目标** | 步兵（17mm 小装甲板）、英雄（42mm 大装甲板）、哨兵（17mm 小装甲板）；含正方形/长方形双半径 $(r_1, r_2)$ 及**定速/正弦变速小陀螺（$0\sim 12\text{ rad/s}$）** | 专门攻克传统常速 EKF 最怕的**正弦变速小陀螺**；持续隐状态 GRU 联合辅助估计头跟踪角加速度与双半径几何指纹 |
| **弹速特性** | 裁判系统仅回传**上一发弹速**；实弹速度每发在 **$24.0\sim 25.0\text{ m/s}$** 间随机波动 | 观测加入 `v_prev`（仅在实弹发射后更新）；每发弹丸独立在 $[24.0, 25.0]\text{ m/s}$ 随机采样，迫使策略保留弹道裕度 |
| **云台执行器** | Yaw / Pitch 均为 **达妙 DM4310 v1.1（DM-J4310-2EC）** | 24V 供电，**10:1 行星减速比**，额定扭矩 $3.0\text{ N}\cdot\text{m}$、峰值 $7.0\text{ N}\cdot\text{m}$，额定转速 $120\text{ rpm}$ ($12.57\text{ rad/s}$)、空载 $200\text{ rpm}$ ($20.94\text{ rad/s}$)；自带双磁绝对编码器 |
| **底层控制** | 下位机 MCU 运行 **1 kHz 基于 IMU 的角度-角速度串级 PID** | 上位机下发**惯性系目标角 / 角增量**；底层负责高频抗扰与 Pitch 重力前馈 |
| **工业相机与镜头** | **海康 MV-CS016-10UC**（IMX273 全局快门，**1440×1080 无 ROI**，像元 $3.45\,\mu\text{m}$，最高 249.1 FPS）+ **6mm 镜头** | 标称内参：$f_x=f_y \approx \mathbf{1739.1\text{ px}},\ c_x=720,\ c_y=540$；视场角 **$\text{HFOV}\approx 45.0^\circ,\ \text{VFOV}\approx 34.5^\circ$**。训练对焦距做 $\pm 5\%$ 域随机化；因观测用归一化像面坐标，实车标定后零重训直接替换内参 |
| **传感器输入** | 两块装甲板 4 角点（最正对相机 + 次正对）、PnP 位姿、装甲板 ID & 大小类型、云台 IMU（四元数/角速度/三轴加速度）、**云台相对底盘编码器（Yaw/Pitch）**、上一发弹速 | **无硬件时间同步**；引入编码器后可隐式差分求得底盘自旋角速度 $\omega_{\text{chassis}}$ 与精确 Pitch 限位裕度 |
| **训练算力** | **NVIDIA L40S 48GB VRAM** + 24 vCPU + 120 GB RAM（云端按时计费） | 极强 FP32/TF32 吞吐与大显存，单卡可开 **8192~16384 并行环境**，全流程训练仅需 **20~45 分钟**，试错成本极低 |
| **对抗场地** | 程序化随机生成：**平地（$0\text{ mm}$）+ 高地（$200\sim 400\text{ mm}$）** | 原生覆盖**平打平、高打低、低打高、高打高**四种高度差对抗与坡度变化 |
| **上位机平台** | **MOREFINE M9 Pro（Intel i7-13620H，10核16线程，DDR4，2.5G网口，无独显）** | 极强 CPU 单核/多核性能，非常适合 **OpenVINO + C++20 确定性多线程部署** |
| **策略输出** | 云台惯性系瞄准控制量（`Δyaw, Δpitch`）+ **开火决策（`fire`，硬上限 $\le 20\text{ Hz}$）** | 瞄准与击发联合优化：在 $\le 20\text{ Hz}$ 弹频约束下兼顾**高总打弹/有效命中输出**与**高命中率**，严防“为保命中率憋枪不打” |

### 1.2 机器人 URDF 精确解析结果（`果冻布丁总装配.urdf`）

已对 URDF 的 10 个 Link、9 个 Joint 与 103 个 STL 网格完成运动学、惯量聚合与 360° 3D 弹道净空/碰撞扫描，结构化参数已落盘至 [robot_config.yaml](file:///home/cocla009/workspace/RL_aim/configs/robot_config.yaml)，侧视碰撞验证图见 [urdf_clearance_check.png](file:///home/cocla009/workspace/RL_aim/docs/urdf_clearance_check.png)。

1. **坐标系与关节符号修正（极关键！）**：
   - 原 URDF 为 SolidWorks 默认 **Y-Up** 导出（`base_link` 的 $+Y$ 朝上，轮底高度 $-77.6\text{ mm}$），仿真统一旋转 $R_x(+90^\circ)$ 转至标准 **Z-Up** 世界系；
   - `yaw_joint` 原导出为错误限位 `revolute [0, 1]`，已按要求修正为 **无限位 `continuous`**；且原 URDF 中 `+yaw_joint` 为顺时针向右、`+pich_joint` 为低头向下，仿真层统一做符号反转映射到标准惯性系（$+yaw$ 向左、$+pitch$ 向上）；
   - `camera_link`（海康 CS016）、`speed_link`（测速模块 SM01 / 枪口）、`link_1`（C 板 IMU）原导出为 `continuous`，实车均与 `pich_link` 刚性固连，仿真中修正为 **`fixed`** 并聚合并入 Pitch 惯量。

2. **精确质量、惯量与高度参数**：
   - **整车总重**：$16.404\text{ kg}$；Pitch 转轴离地高度 **$287.6\text{ mm}$**；Yaw 转轴离地高度 $94.7\text{ mm}$；
   - **Pitch 运动组件聚合**（`pich_link + C板 + 相机 + SM01`）：总质量 **$1.3575\text{ kg}$**、绕轴转动惯量 **$J_{\text{pitch}} = 0.01561\text{ kg}\cdot\text{m}^2$**、质心前偏 $+45.1\text{ mm}$ $\implies$ 水平静重力矩 **$+0.601\text{ N}\cdot\text{m}$**（约占 DM4310 额定扭矩 20%，下位机与仿真均加入重力前馈）；
   - **Yaw 运动组件聚合**（`yaw_link + Pitch 组件`）：总质量 **$5.4371\text{ kg}$**、绕轴转动惯量 **$J_{\text{yaw}} = 0.10747\text{ kg}\cdot\text{m}^2$**（对应 DM4310 峰值角加速度 $\sim 65\text{ rad/s}^2$）。

3. **枪口、相机与 IMU 精确外参（在 `pich_link` 局部系：`+X` 枪口前、`+Y` 左、`+Z` 上）**：
   - **枪口（`speed_link` SM01 + `n_17小弹丸` 轴线验证）**：出口位于 $[+236.0,\ +35.0,\ 0.0]\text{ mm}$（严格对齐 Yaw 中心轴）；
   - **海康 CS016 相机（`camera_link`）**：镜头前端 $[+189.8,\ -17.0,\ -9.7]\text{ mm}$，相对枪管中心线 **偏右 $52.4\text{ mm}$、偏下 $9.7\text{ mm}$**；
   - **C 板 IMU（`link_1`）**：中心位于 $[-45.5,\ +35.1,\ +3.1]\text{ mm}$（位于枪管轴线上、Pitch 转轴后方 $45.5\text{ mm}$）——仿真需计入此杠杆臂产生的角加速度/向心加速度耦合项。

4. **3D 网格 + 17mm 弹丸全 360° Pitch 限位扫描结果（极其重要的发现！）**：
   - **上仰角（Elevation Up）**：刚体扫描至 $+52^\circ$ 仍距 `大pich连杆1` 约 $9.8\text{ mm}$ 无硬碰；考虑 `折叠pich弹链` 与走线余量，推荐实战 **软限位 $+40^\circ$ / 硬限位 $+45^\circ$**；
   - **下俯角（Depression Down）存在两处物理瓶颈**：
     1. **机械瓶颈**：`n_2006三摩擦发射` 在 **`-11° ~ -12°`** 处逼近 `yaw_link` 的 `拨盘底部壁面1`（间隙 $<1.2\text{ mm}$）；
     2. **自击底盘瓶颈**：底盘一角凸起的橙色 **`主控模块`（裁判系统主控，离地高 $235.2\text{ mm}$）** 在 `yaw ∈ [15°, 40°]` 扇区内，在 **`-10° ~ -11°`** 处既会与 SM01 测速模块干涉、又会被 17mm 弹丸直接击中！而在其余 $330^\circ$ 扇区内，弹道可安全下压至 **`-19° ~ -31°`**。
   - **待确认**：因此全 360° 绝对安全下俯限位为 **`-9.5°`（硬限位 `-10.5°`）**；若实车拨盘壁面有避让且愿意采用**“随 `yaw_enc` 变化的防自击限位（仅在橙色主控模块 $30^\circ$ 扇区内收紧至 $-9.5^\circ$，其余方向放开至 $-18.5^\circ$）”**，将大幅增强近距离**高打低**能力。

### 1.3 解耦式固定频控架构（解决“无硬件同步 + 视觉帧率不固定”）

由于当前链路没有硬件曝光同步，且视觉端通信频率在 60Hz 左右波动（去掉传统滤波换成 RL 后频率会上升但仍可能随目标数/曝光波动），**严禁把 RL 策略直接塞进变帧率视觉回调里运行**（否则策略隐含的时间步长 $\Delta t$ 混乱，Sim2Real 必然崩溃）。

**推荐采用“异步采集 + 固定 100 Hz 确定性策略控制”架构**：

```mermaid
flowchart LR
    subgraph MCU["下位机 MCU (1000 Hz)"]
        IMU["IMU (q, ω, a)\n+ DM4310 编码器\n+ 裁判系统 v_prev"]
        PID["1 kHz 惯性系串级 PID\n+ DM4310 CAN 驱动\n+ 拨弹盘火控"]
    end

    subgraph NUC["上位机 i7-13620H (C++20 / ROS2)"]
        T1["线程1: 串口/USB 接收\n(500~1000 Hz)\n打单调时钟戳入环形缓冲"]
        T2["线程2: 相机采集 + 识别 + PnP\n(60~150 Hz 变帧率)\n选距画面中心最近装甲板\n输出带时间戳的视觉包"]
        T3["线程3: RL 策略控制主循环\n(严格固定 100 Hz / dt=10ms)\n对齐最新状态 + 计算 vision_age"]
        Safety["安全护栏\n限幅 / 变化率限制 / 看门狗 / 降级"]
    end

    IMU -- "USB-CDC / CAN" --> T1
    T1 --> T3
    T2 --> T3
    T3 --> Safety
    Safety -- "q_des(yaw, pitch) + fire" --> PID
```

**为什么选固定 100 Hz（$dt = 10\text{ ms}$）？**
- 即使相机当前仅 60 Hz（帧间隔 ~16.7 ms），100 Hz 控制环仍能基于最新高频 IMU（1 kHz）和视觉包年龄 `vision_age` 持续做惯性外推与平滑控制；
- 后期若升级相机帧率到 120~200 Hz，无需重新训练 RL 策略，因为策略步长始终锁死在 $10\text{ ms}$；
- 在 i7-13620H 单颗性能核（P-core）上，RL 推理仅需 **$< 0.25\text{ ms}$**，100 Hz 仅占单核不到 3% CPU。

---

## 2. 开源链路延迟估算与异步建模基准

结合 RoboMaster 开源社区（如 `rm_vision`、`rm_auto_aim`、`sp_vision` 等）在 NUC + 工业相机 + USB 串口架构下的实测数据，去掉传统 EKF 滤波、换成轻量 RL 推理后的端到端延迟拆解如下：

| 链路环节 | 估算耗时（典型值） | 仿真随机化覆盖范围 | 说明 |
| :--- | :---: | :---: | :--- |
| **1. 相机曝光（半曝光中心）** | $1.0\sim 3.0\text{ ms}$ | $0.5\sim 4.0\text{ ms}$ | RM 战场通常手动低曝光（$1\sim 5\text{ ms}$）防灯条拖影 |
| **2. 相机读出 + USB3.0 传输** | $3.0\sim 6.0\text{ ms}$ | $2.0\sim 8.0\text{ ms}$ | 含驱动缓存；务必设置抓图缓冲深度为 1（只取最新帧） |
| **3. 装甲板检测 + 角点 + PnP** | $3.0\sim 8.0\text{ ms}$ | $2.0\sim 12.0\text{ ms}$ | i7-13620H 跑 OpenVINO 轻量检测网络 + 传统灯条/角点提取 |
| **4. 异步等待与无硬同步偏差** | $0\sim 16.7\text{ ms}$ | 动态仿真（45~120Hz变帧率 + $\pm 8\text{ ms}$ 时偏） | 相机与 100 Hz RL 循环、IMU 之间的相位差 |
| **小计：视觉观测总延迟 $\Delta t_{\text{vis}}$** | **$\approx 12\sim 28\text{ ms}$** | **$10\sim 40\text{ ms}$** | 策略输入显式包含软件测算的 `vision_age` |
| **5. RL 推理 + USB/串口发包** | $1.5\sim 4.0\text{ ms}$ | $1.0\sim 6.0\text{ ms}$ | RL 推理 $<0.3\text{ ms}$；USB-CDC 建议 1ms 轮询或高速串口 $\ge 921600$ |
| **6. 下位机接收 + CAN 下发 DM4310** | $1.0\sim 3.0\text{ ms}$ | $1.0\sim 5.0\text{ ms}$ | 1kHz PID 周期 + 1Mbps CAN 帧传输 |
| **小计：控制指令延迟 $\Delta t_{\text{act}}$** | **$\approx 3\sim 7\text{ ms}$** | **$2\sim 12\text{ ms}$** | 不含电机机械惯性响应（由动力学模型直接模拟） |
| **7. 拨弹盘发弹机械延迟 $\Delta t_{\text{fire}}$** | **$25\sim 55\text{ ms}$** | **$20\sim 70\text{ ms}$** | 从 MCU 收到 `fire=1` 到弹丸实际离开摩擦轮枪口的时间 |

> [!IMPORTANT]
> **Sim2Real 关键落点**：以上延迟合计导致“从光打到 CMOS 到弹丸飞出枪口”存在 **$40\sim 100\text{ ms}$** 的系统总延迟（还不算弹丸在空中飞行的 $20\sim 360\text{ ms}$）。仿真器中必须使用**独立异步环形缓冲区**模拟 $\Delta t_{\text{vis}}$、$\Delta t_{\text{act}}$ 和 $\Delta t_{\text{fire}}$，并在每回合做大范围随机化，实车部署后无需精确死磕毫秒级标定也能稳健命中。

---

## 3. 强化学习 MDP 精确设计

采用 **非对称 Actor-Critic（Asymmetric Actor-Critic）+ 时序状态估计器（EstimatorNet）**。

### 3.1 Actor 观测空间 $\mathbf{o}_t$（单帧约 38 维 + **跨全回合持续隐状态 GRU**）

> **历史说明**：当前实现为 **78 维 tri-plate Actor**（plate1/2/3 + lead head 特征），本节 38 维描述不再代表当前代码；以 [`project/agent/sim/HANDOFF.md`](project/agent/sim/HANDOFF.md) 为准。

| 模块 | 物理量 | 维度 | 工程细节与归一化 |
| :--- | :--- | :---: | :--- |
| **视觉 4 角点** | 归一化像平面角点 $(x_i, y_i)_{i=1..4}$ | 8 | $[(u_i-c_x)/f_x,\ (v_i-c_y)/f_y]$，与分辨率/内参解耦 |
| **PnP 相对位置** | 装甲板在云台/相机系坐标 $\mathbf{p}_{\text{cam}}$ | 3 | 缩放至 $[-1,1]$（如除以 $8.0\text{ m}$） |
| **PnP 相对姿态** | 装甲板旋转矩阵前两列（6D 旋转） | 6 | 彻底消除欧拉角万向锁与四元数符号翻转 |
| **目标属性与时效** | `valid`, `is_new_frame`, `vision_age`, `armor_size`, `target_type` | 7 | `valid` $\in \{0,1\}$；`is_new_frame` 指示本步是否收到新视觉帧；`vision_age` $\in [0,1]$（按 $0.2\text{ s}$ 归一化）；`armor_size`（0=小, 1=大）；`target_type`（3维 one-hot：步兵/英雄/哨兵） |
| **云台 IMU 姿态** | 重力在云台系投影 $\mathbf{g}_{\text{body}}$ | 3 | **不输入绝对世界 Yaw**，保证场地朝向旋转不变性 |
| **云台 IMU 动态** | 角速度 $\boldsymbol{\omega}_{\text{imu}}$ + 三轴加速度 $\mathbf{a}_{\text{imu}}$ | 6 | $\boldsymbol{\omega} \times 0.2$，$\mathbf{a} \times 0.1$ |
| **相对底盘编码器** | `pitch_enc`, `sin(yaw_enc)`, `cos(yaw_enc)` | 3 | `pitch_enc` 感知机械限位；`sin/cos(yaw_enc)` 避免 $\pm\pi$ 跳变，且历史序列联合 $\omega_z$ 可精确推算**自身底盘小陀螺转速** |
| **弹速与火控状态** | `v_prev`, `fire_ready`, `cooldown_rem` | 3 | `v_prev` 归一化 $(v_{\text{prev}} - 24.5)/1.0$；`fire_ready` $\in \{0,1\}$ 指示 $50\text{ ms}$ 冷却是否就绪；`cooldown_rem` $\in [0,1]$ 指示距下一发允许发射的剩余冷却比例（帮助策略精准卡 20Hz 节奏瞄准击发） |
| **上一步动作** | $\mathbf{a}_{t-1} = [\Delta\psi_{t-1}, \Delta\theta_{t-1}, \text{fire}_{t-1}]$ | 3 | 抑制延迟震荡与高频抖动 |

> [!TIP]
> **为什么时序网络必须使用“持续隐状态 GRU”，而非仅靠短窗口（如 20 帧）？**  
> 1. **识别长方形底盘双半径 $(r_1, r_2)$ 与高低板 $(z_1, z_2)$**：当敌方长方形底盘以中低速小陀螺（如 $2\sim 4\text{ rad/s}$）旋转时，相邻两块不同半径的装甲板切换一次需要 **$0.4\sim 0.8\text{ s}$（40~80 步）**，固定 0.2s 的短滑动窗口根本看不到完整的一对 $(r_1, r_2)$！采用**全回合持续传递的 GRU 隐状态 $\mathbf{h}_t$**（仅在切换目标或回合重置时清零），只要敌车转过 2 块相邻装甲板，策略就能把该车的 $(r_1, r_2, \Delta z)$ 几何指纹**长期记忆在隐状态中**，后续切板直接一步到位预测下一块板的深度与切向线速度。  
> 2. **自身匀速水平移动速度估计**：结合 3 轴加速度历史（起停加减速脉冲）+ 云台相对底盘编码器 + 目标视觉轨迹。在训练期，于 GRU 隐状态上挂载**辅助状态估计头（Estimator Head）**，用 Critic 真值显式监督预测 $[\hat{\mathbf{p}}_{\text{center}}, \hat{\mathbf{v}}_{\text{tgt}}, \hat{\omega}_{\text{tgt}}, \hat{\mathbf{v}}_{\text{ego}}, \hat{r}_{\text{curr}}, \hat{r}_{\text{other}}, \hat{\Delta z}]$。

### 3.2 Critic 特权观测 $\mathbf{s}_t^{\text{priv}}$（仅训练期使用）
拼接 Actor 观测 + 以下仿真器上帝视角真值：
- 敌方底盘中心精确 3D 位置、线速度 $\vec{v}_{\text{tgt}}$、加速度、小陀螺角速度 $\omega_{\text{tgt}}$、**正方形/长方形双半径 $(r_1, r_2)$、高低板高度 $(z_1, z_2)$、当前观测板所属对标记 `pair_id` $\in \{0,1\}$** 与四块装甲板精确位姿；
- 己方底盘精确线速度 $\vec{v}_{\text{ego}}$、底盘小陀螺角速度 $\omega_{\text{ego}}$、DM4310 真实输出力矩与反电动势裕度；
- 当前回合随机化的真实延迟 $(\Delta t_{\text{vis}}, \Delta t_{\text{act}}, \Delta t_{\text{fire}})$、空气阻力系数 $k_d$、相机外参扰动；
- 仿真器实时算出的**理想提前瞄准角误差** $(\Delta\psi^*, \Delta\theta^*)$ 与**当前若立即开火的解析命中概率/脱靶距离**。

### 3.3 动作空间 $\mathbf{a}_t$（3 维）
1. **Yaw 惯性系目标角增量** $a_{\psi} \in [-1, 1]$：
   $$\psi_{\text{des}} = \psi_{\text{imu}} + k_{\psi} \cdot a_{\psi}, \qquad k_{\psi} = 0.35\text{ rad}\ (\approx 20^\circ)$$
2. **Pitch 惯性系目标角增量** $a_{\theta} \in [-1, 1]$：
   $$\theta_{\text{des}} = \text{clip}\big(\theta_{\text{imu}} + k_{\theta} \cdot a_{\theta},\ \theta_{\min}^{\text{urdf}} + \delta,\ \theta_{\max}^{\text{urdf}} - \delta\big), \qquad k_{\theta} = 0.25\text{ rad}\ (\approx 14^\circ)$$
   （下发给下位机 1 kHz 串级 PID，同时保留安全缓冲角 $\delta = 2^\circ$，确保绝不撞击机身）。
3. **开火决策量** $a_{\text{fire}} \in [-1, 1]$ 与 **$\le 20\text{ Hz}$ 弹频硬约束**：
   - 在固定 $100\text{ Hz}$（$dt = 10\text{ ms}$）控制循环下，**$20\text{ Hz}$ 硬上限对应最小发弹间隔 $T_{\text{cooldown}} = 50\text{ ms}$（严格 $\ge 5$ 个 RL 控制步）**；
   - 当且仅当 $a_{\text{fire}} > 0$ **且** 冷却计时器归零（`fire_ready == 1`）时，才触发一次有效发弹 `fire = 1` 并立即重置 $50\text{ ms}$ 冷却（冷却期内的 `fire` 请求被动作掩码屏蔽，且在实车安全护栏与 MCU 端同样做 $50\text{ ms}$ 硬件级节流，确保**物理弹频绝对不超过 $20\text{ Hz}$**）。

### 3.4 瞄准 + 开火联合奖励函数（防憋枪 + 高总打弹输出 + 高命中率）

> [!IMPORTANT]
> **为什么不能直接奖励“命中率（Hits / Shots）”？**  
> 如果把回合命中率作为奖励，策略会迅速学出经典的 Reward Hacking：**整局只打 1 发必中弹，拿到 100% 命中率后全程憋枪不打！**  
> 本方案通过 **“加性净命中收益（Additive Net-Hit Return）+ 必中窗口憋枪惩罚 + 脱靶惩罚退火”** 三重机制，在数学上同时推高**总有效打弹量（DPS）**与**命中率**。

**1. 发射瞬间解析弹道信用分配（Immediate Ballistic Credit Assignment）**：  
当策略在 `fire_ready == 1` 时输出 `fire = 1`：
- 独立采样本发弹丸初速 $v_{\text{curr}} \sim \mathcal{U}(24.0, 25.0)\text{ m/s}$ + 随机散布角（$\sigma_{\text{spread}} = 0.3^\circ\sim 0.6^\circ$）；
- 计算经拨弹延迟 $\Delta t_{\text{fire}}$ 出膛后的三维含空气阻力弹道（计入自身平动初速继承 $\mathbf{v}_{\text{ego}}$），立刻判定是否命中敌方 4 块旋转/平移装甲板中的任一块（且入射角 $<65^\circ$），并在当前步即时结算奖励（同时在物理世界保留弹丸出膛事件以延迟更新 `v_prev`）。

**2. 加性净收益数学机制（同时追求“多打”与“打准”）**：  
单发开火的期望奖励为：
$$\mathbb{E}[r_{\text{shot}}] = p \cdot R_{\text{hit}} - (1 - p) \cdot R_{\text{miss}}$$
其中盈亏平衡命中概率阈值为 $p^* = \frac{R_{\text{miss}}}{R_{\text{hit}} + R_{\text{miss}}}$。例如取 $R_{\text{hit}} = +6.0$、$R_{\text{miss}} = -3.5$（对应 $p^* \approx 36.8\%$），考察一个 $5\text{ s}$ 回合（20 Hz 上限最多打 100 发）：
- **憋枪保守策略**（只打 5 发，全中，命中率 100%）：火控总分 $= 5 \times 6.0 = \mathbf{+30.0}$（分数极低，被淘汰）
- **无脑乱扫策略**（20 Hz 扫满 100 发，命中 20 发，命中率 20%）：火控总分 $= 20 \times 6.0 - 80 \times 3.5 = \mathbf{-160.0}$（重罚，被淘汰）
- **高输出高精准策略**（抓窗口打 75 发，命中 55 发，命中率 73.3%）：火控总分 $= 55 \times 6.0 - 20 \times 3.5 = \mathbf{+260.0}$（**绝对占优！**）

只要策略处于 $p > p^*$ 的有效窗口内，**每多打 1 发（直至贴近 20 Hz 上限）都能获得严格递增的累积回报**，从而同时最大化**总打弹量/有效命中数**与**高命中率**。

**3. 防止训练初期“永远不开火”局部最优（Exploration Collapse）**：
- **必中窗口憋枪惩罚（Hesitation Penalty）**：每当 `fire_ready == 1` 且仿真器特权弹道判定**“此时开火能命中（`would_hit == True`）”**，但策略却选择 `fire = 0` 时，直接施加机会成本惩罚 **$r_{\text{hesitate}} = -1.0$**，强迫策略只要套住目标就立刻按最高 20 Hz 节奏倾泻火力；
- **脱靶惩罚课程退火（Miss-Penalty Annealing）**：训练初期云台尚未学会瞄准时，先设较轻的脱靶惩罚（$R_{\text{miss}}: 0.5 \to 3.5$ 随训练进度平滑退火），鼓励策略早期大胆试射积累命中反馈，避免 PPO 过早把开火概率压死到 0。

**4. 总奖励函数组成**：
$$R_t = r_{\text{aim}} + r_{\text{fire}} + r_{\text{hesitate}} + r_{\text{fov}} + r_{\text{smooth}} + r_{\text{hw}}$$

| 奖励项 | 公式与含义 | 设计目的 |
| :--- | :--- | :--- |
| **多尺度提前量跟踪 $r_{\text{aim}}$** | $w_1 e^{-e_{\text{ang}}^2 / (2\cdot 0.15^2)} + w_2 e^{-e_{\text{ang}}^2 / (2\cdot 0.015^2)}$（相对最优可命中未来装甲板） | 引导快速拉枪（粗尺度）与 8m 高精度锁点（细尺度），自动涌现反小陀螺锁中心/切板 |
| **加性开火收益 $r_{\text{fire}}$** | `fire_ready==1` 且触发开火：命中得 **$+6.0$**，脱靶扣 **$-3.5$**（初期从 $-0.5$ 退火至 $-3.5$） | **既防乱扫、又驱动高发弹量**：在命中率 $>p^*$ 区间内，打得越快越多总分越高（上限 20 Hz） |
| **必中窗口憋枪惩罚 $r_{\text{hesitate}}$** | `fire_ready==1` 且特权弹道 `would_hit==True` 但策略未开火时：扣 **$-1.0$** | 彻底杜绝“为刷 100% 命中率只打几发”的憋枪作弊行为 |
| **视野保持 $r_{\text{fov}}$** | 目标整车中心超出相机 FOV 边缘时扣分 | 防止云台大幅甩动丢图 |
| **动作与控制平滑 $r_{\text{smooth}}$** | $-w_{r}\|\mathbf{a}_t - \mathbf{a}_{t-1}\|^2 - w_{a}\|\mathbf{a}_t - 2\mathbf{a}_{t-1} + \mathbf{a}_{t-2}\|^2$ | 抑制 100 Hz 策略输出高频抖动，提升静态锁点稳定性 |
| **DM4310 硬件安全 $r_{\text{hw}}$** | $-w_\tau (\tau_{\text{yaw}}^2 + \tau_{\text{pitch}}^2) - w_{\text{lim}} \cdot \text{soft\_limit}(\theta_{\text{enc}})$ | 防止 DM4310 过热/过流冲击行星减速器，远离 Pitch 硬限位 |

---

## 4. DM4310 v1.1、异形双半径底盘与“最近画面中心选板”的 Sim2Real 专项建模

针对您给出的具体硬件、视觉与敌方构型，必须在仿真中精准复现以下三大特性：

### 4.1 达妙 DM4310 v1.1 动力学模型（24V 供电 + 10:1 行星减速器）
在仿真器底层以 **1000 Hz（每 RL 步长 10 个子步）** 模拟下位机串级 PID 与 DM4310 执行器：
1. **外特性转矩-转速包络（极其关键！）**：
   - 24V 下额定扭矩 $3.0\text{ N}\cdot\text{m}$、峰值截断 $7.0\text{ N}\cdot\text{m}$；
   - 当电机相对转速 $|\dot{q}_{\text{rel}}| = |\omega_{\text{gimbal}} - \omega_{\text{chassis}}|$ 接近额定转速 $12.57\text{ rad/s}$ 并向空载转速 $20.94\text{ rad/s}$ 攀升时，受反电动势影响最大可用加速力矩线性衰减：
     $$\tau_{\max}(\dot{q}_{\text{rel}}) = \text{clip}\!\left(\tau_{\text{peak}} \cdot \frac{\omega_{\text{no\_load}} - \text{sign}(\tau)\dot{q}_{\text{rel}}}{\omega_{\text{no\_load}} - \omega_{\text{rated}}},\ 0,\ \tau_{\text{peak}}\right)$$
   - **实战意义**：自身以 $8\sim 12\text{ rad/s}$ 小陀螺时，Yaw 轴 DM4310 相对转速正好工作在高速衰减区！仿真中建出该包络，策略才能学会在自身高转速下不超调、不失步。
2. **10:1 行星减速器非理想效应**：
   - 注入库仑静摩擦 + 粘性阻尼 + **微小齿隙背隙（Backlash $\pm 0.1^\circ\sim 0.3^\circ$）**；
   - 注入自身小陀螺时的滑环与轴承耦合力矩扰动；
   - 后续获取您的 URDF 后，直接读取真实云台质量、质心偏置（Pitch 重力矩）与转动惯量张量，并在 $\pm 30\%$ 范围内域随机化。

### 4.2 敌方正方形 / 长方形底盘（双半径 $r_1, r_2$ 中心对称）几何建模
在 RoboMaster 实战中，敌方机器人底盘可能是正方形（四板等距 $r_1 = r_2$），也可能是长方形（前后板距中心 $r_1$、左右板距中心 $r_2$，相对两板关于底盘中心对称，且常伴随高低装甲板差 $\Delta z = z_2 - z_1$）。

**数学建模**：设敌方底盘中心位置 $\mathbf{p}_c = (x_c, y_c, z_c)$、朝向角 $\phi_c(t)$，则第 $k \in \{0, 1, 2, 3\}$ 块装甲板的相位为 $\phi_k = \phi_c + k\frac{\pi}{2}$，位置与外法向量为：
$$\mathbf{p}_k = \mathbf{p}_c + \begin{bmatrix} r_k \cos\phi_k \\ r_k \sin\phi_k \\ \delta z_k \end{bmatrix}, \quad \mathbf{n}_k = \begin{bmatrix} \cos\phi_k \\ \sin\phi_k \\ 0 \end{bmatrix}, \quad \text{其中 } (r_k, \delta z_k) = \begin{cases} (r_1, z_1), & k \in \{0, 2\}\text{（前后对称对）} \\ (r_2, z_2), & k \in \{1, 3\}\text{（左右对称对）} \end{cases}$$

**仿真采样策略（每回合随机化）**：
- 以 **40% 概率**生成正方形底盘（$r_1 = r_2$），以 **60% 概率**生成长方形双半径底盘（$r_1 \neq r_2$），避免策略过拟合单一半径假定；
- 按三类敌方车型的物理尺寸分布独立采样：

| 敌方车型 | 装甲板规格 | 双半径采样范围 $(r_1, r_2)$ | 长宽比限制 $r_{\max}/r_{\min}$ | 高低板高度差 $|z_1 - z_2|$ |
| :--- | :---: | :---: | :---: | :---: |
| **步兵（Infantry）** | 小装甲板 $135\times 125\text{ mm}$ | $[0.18,\ 0.32]\text{ m}$ | $1.0\sim 1.55$ | $0\sim 0.08\text{ m}$ |
| **哨兵（Sentry）** | 小装甲板 $135\times 125\text{ mm}$ | $[0.20,\ 0.34]\text{ m}$ | $1.0\sim 1.50$ | $0\sim 0.08\text{ m}$ |
| **英雄（Hero）** | 大装甲板 $230\times 127\text{ mm}$ | $[0.24,\ 0.40]\text{ m}$ | $1.0\sim 1.55$ | $0\sim 0.10\text{ m}$ |

> **对瞄准与开火的关键影响**：长方形底盘小陀螺旋转时，四块装甲板轨迹构成**两个同心圆**。当从 $r_1$ 板切换到 $r_2$ 板时，会同时发生**径向深度跳变 $\Delta d \approx r_2 - r_1$（改变弹丸飞行时间与下坠）**、**切向线速度跳变 $\omega_c(r_2 - r_1)$（改变 Yaw 提前量）**及**高度跳变 $\Delta z$（改变 Pitch）**。得益于持续隐状态 GRU 与辅助估计头对 $(r_{\text{curr}}, r_{\text{other}}, \Delta z)$ 的显式学习，策略在观察过相邻两块板后即可精准预判下一块板的落点并无缝衔接 20 Hz 开火窗口。

### 4.3 精确复现“正面优先 Top-2 装甲板”前端逻辑

> **历史说明**：当前实现已改为 **78 维 tri-plate（slot1/2/3）**；Top-2 前端描述仅作历史参考。当前契约见 [`project/agent/sim/HANDOFF.md`](project/agent/sim/HANDOFF.md) 与 `deploy_cpp/include/types.hpp`。
在虚拟视觉模块中，严格按实车规则生成观测：
1. 将敌方 4 块装甲板投影到归一化像平面；
2. 剔除背面不可见（法向夹角 $> 65^\circ\sim 75^\circ$，带随机阈值）及超出 FOV 的装甲板；
3. 计算所有可见装甲板的正面性 $\cos_{\text{inc}} = \langle -\hat{\mathbf{v}}_{\text{view}}, \hat{\mathbf{n}}_{\text{armor}}\rangle$，按 $\cos_{\text{inc}}$ **降序**排列：最正对相机的板为 slot 1，次正对的板为 slot 2；像素中心距离仅作为 $\cos_{\text{inc}}$ 近似相等时的 tie-break。这样小陀螺旋转、两块板同时可见时 slot 顺序不会随画面中心跳变（ADR-012）；
4. 给该装甲板的 4 个角点注入与距离和相对角速度相关的像素抖动噪声，再用**批处理 PnP（IPPE/SQPnP）**从加噪角点反算 $(\mathbf{p}_{\text{cam}}, \mathbf{R}_{\text{cam}})$，原汁原味复现大偏角 PnP 翻转跳变与距离平方深度误差；
5. 按异步随机帧率（45~120 Hz）更新视觉包并注入随机丢帧（0~8%）。

### 4.4 己方全向轮底盘、正弦变速小陀螺与程序化随机地形建模
1. **己方全向轮运动与自主拟合机身倾角**：
   - 全向轮各向同性平移：$v_{\text{ego}} \in [0, 2.5]\text{ m/s}$，$a_{\text{ego}} \in [0, 2.0]\text{ m/s}^2$（仿真叠加轻微全向轮滚子振动与侧滑扰动）；
   - 自身与敌方小陀螺均支持 **定速小陀螺** 与 **正弦变速小陀螺**：
     $$\omega(t) = \text{clip}\!\left(\omega_0 + A \sin(2\pi f t + \phi),\ -12,\ +12\right)\ \text{rad/s}, \quad f \in [0.3, 1.5]\text{ Hz},\ A \in [1.0, 5.0]\text{ rad/s}$$
     己方小陀螺最大角加速度 $\alpha_{\text{ego, max}} = 12 / 0.5 = 24.0\text{ rad/s}^2$，边转边走不做人工功率裁剪，直接覆盖满包络极限工况；
   - **机身微倾角自动拟合**：根据水平加速度自动叠加悬挂点头/侧倾（$\theta_{\text{squat}} \approx k_a \cdot a_{\text{ego}}$，满加速约 $\pm 1.5^\circ\sim 3.0^\circ$）+ 全向轮路面微小颠簸（$\pm 1^\circ\sim 2^\circ$）+ 上下坡过渡倾斜（$\pm 8^\circ\sim 12^\circ$），由 IMU 重力投影自然反馈给策略。
2. **平地（0 mm）与高地（200~400 mm）程序化随机地形**：
   - **高度基准**：平地海拔固定为 $z = 0\text{ mm}$，高地海拔每回合随机采样 $z_{\text{high}} \in [200, 400]\text{ mm}$；
   - **四类海拔对抗分布**：
     - **平地 vs 平地（35%）**：$z_{\text{ego}} = 0,\ z_{\text{tgt}} = 0$；
     - **高打低（25%）**：$z_{\text{ego}} \in [0.20, 0.40]\text{ m},\ z_{\text{tgt}} = 0$（考验大俯角下限位防撞与斜向下抛物线弹道）；
     - **低打高（25%）**：$z_{\text{ego}} = 0,\ z_{\text{tgt}} \in [0.20, 0.40]\text{ m}$（考验大仰角重力下坠加重与抬头 Pitch 力矩）；
     - **高地 vs 高地 / 坡道过渡（15%）**：双方位于不等高高地（$z_{\text{ego}}, z_{\text{tgt}} \in [0.20, 0.40]\text{ m}$）或叠加底盘爬坡倾斜。
   - **关键物理耦合**：近距离（$0.5\sim 1.5\text{ m}$）叠加 $400\text{ mm}$ 高度差时，Pitch 视线角偏移可达 $\pm 15^\circ\sim 38^\circ$，仿真严格使用 URDF 提取的 Pitch 机械限位并计算**高/低视角下装甲板法向垂直夹角变化**对 PnP 误差和可视性的真实影响。

---

## 5. 4×4 全工况 × 3 车型 × 高低地课程学习方案

涵盖 **自身 4 种运动 × 目标 4 种运动（16 种组合）**，且每个工况下随机生成敌方车型（步兵 50% / 哨兵 30% / 英雄 20%）、正方形/长方形底盘与平地/高地高度差（$0\text{ mm}$ vs $200\sim 400\text{ mm}$），距离覆盖 **$0.5\text{ m}\sim 8.0\text{ m}$**，目标转速 **$0\sim 12\text{ rad/s}$**，目标水平移速 **$0\sim 3\text{ m/s}$**。

| 阶段 | 解锁工况 | 核心训练目标 | 双重硬晋级判据（命中率 AND 有效输出） |
| :--- | :--- | :--- | :--- |
| **Stage 1** | 自身静止 × 目标静止（0.5~8m，3车型） | 学会坐标系映射、Pitch 重力/弹道下坠补偿、24~25m/s 弹速裕度与贴近 20 Hz 满频连发 | 命中率 $\ge 85\%$ **且** 有效命中频次 $\ge 14\text{ 发/秒}$ |
| **Stage 2** | 自身静止 × (目标小陀螺 / 目标平移) | 学会速度/角速度估计、提前量预测、最近中心切板应对与高速小陀螺窗口期高射频输出 | 命中率 $\ge 70\%$ **且** 有效命中频次 $\ge 9\text{ 发/秒}$ |
| **Stage 3** | 自身静止 × 目标复合 + 自身单向机动（自旋或平移）× 目标静止 | 学会底盘-云台 DM4310 耦合抗扰、利用编码器感知自旋、起停加速度估计自身平移 | 命中率 $\ge 65\%$ **且** 有效命中频次 $\ge 8\text{ 发/秒}$ |
| **Stage 4** | 自身单向机动 × 目标动态（小陀螺 / 平移） | 掌握双车相对运动合成、弹丸初速继承补偿与双陀螺耦合高输出打击 | 命中率 $\ge 60\%$ **且** 有效命中频次 $\ge 7\text{ 发/秒}$ |
| **Stage 5** | 自身复合机动（自旋+平移）× 目标全工况（含变速小陀螺、折返急停） | 全域大乱斗 + 全量域随机化（延迟/噪声/外参/动力学），保留 25% 低阶工况回放防遗忘 | 综合命中率 $\ge 55\%$、窗口弹频利用率达标 **且** MuJoCo Sim2Sim 零样本通过 |

---

## 6. 训练框架与上位机软件架构推荐（核心建议）

### 6.1 仿真与训练技术栈推荐：**PyTorch/Warp GPU 向量化仿真 + MuJoCo Sim2Sim 验收**

| 层级 | 推荐选型 | 推荐理由 |
| :--- | :--- | :--- |
| **主训练仿真器** | **自研 PyTorch GPU 向量化物理仿真器**（基于您提供的 URDF 参数，针对 **L40S 48GB** 优化） | 1. 在 **L40S 48GB** 上可轻松拉满 **8192~16384 并行环境（开启 TF32/BF16）**，采样吞吐达 **20万+ FPS**，全 16 工况 + 高低地完整训练预计仅需 **20~45 分钟**（单次云端训练成本仅约 ¥2~¥5）；<br>2. 可零摩擦深度定制 **DM4310 转矩-转速包络、1000Hz 串级 PID、每发 24~25m/s 随机三维空气阻力弹道、海康 CS016 批处理 PnP、以及异步无硬同步环形延迟缓冲**；<br>3. 工程代码轻量清晰（无 Isaac Sim 数十 GB 云端镜像下载和显存开销），极度适配按小时计费的 L40S 算力租用。 |
| **强化学习算法库** | **RSL-RL（ETH / 宇树官方同款 PPO 框架）** 轻量改造 | 原生支持非对称 Actor-Critic、循环网络（GRU）与高并发 GPU 向量化环境，社区极度成熟，与宇树开源部署生态一致。 |
| **Sim2Sim 验收器** | **MuJoCo（直接加载您的真实机器人 URDF）** | 在上真机前，把训练好的 ONNX 策略放到 **完全独立物理引擎（MuJoCo）** 的真实 URDF 模型里跑全 16 工况验收，彻底排查自研仿真器的坐标系、符号、惯量或限位潜在 Bug！ |

*(注：如果您团队已有现成 Isaac Lab 环境和高端显存显卡，我们也可以把同一套 MDP 封装成 Isaac Lab Task；但从开发效率与 RM 弹道/视觉定制自由度来看，**PyTorch GPU 主训 + MuJoCo URDF 验真** 是性价比与成功率最高的组合。)*

### 6.2 上位机（MOREFINE M9 Pro / i7-13620H）纯 C++20 极致性能部署架构（已锁定）

面向 **Intel i7-13620H（6 性能核 P-Core + 4 能效核 E-Core + Intel 核显）**，彻底摒弃 ROS/DDS 中间件，构建**单进程、无锁并发、微秒级抖动的纯 C++20 部署引擎**：

| 线程 | 绑定核心 & 调度策略 | 运行周期 | 职责与零拷贝设计 |
| :--- | :--- | :---: | :--- |
| **Thread 1：串口/USB 收发** | 独立 **P-Core #0** (`SCHED_FIFO`, prio 90) | 事件驱动 (~1000 Hz) | 非阻塞 `epoll` / USB-CDC 读入 IMU、DM4310 编码器与 `v_prev`，以 `CLOCK_MONOTONIC_RAW` 打戳写入原子无锁双缓冲（Seqlock / Atomic Swap） |
| **Thread 2：RL 策略主控制** | 独立 **P-Core #1** (`SCHED_FIFO`, prio 95) | 严格 **100 Hz** (`clock_nanosleep` 绝对时间) | 读取最新 IMU/编码器 + 最新视觉包及 `vision_age`，经 **OpenVINO C++ Runtime（单线程绑定本核，FP32/FP16 $<0.20\text{ ms}$）** 推进 GRU 隐状态并输出 `(Δyaw, Δpitch, fire)`；经 **50ms ($\le 20\text{Hz}$) 硬限频与安全护栏** 立即触发下发 |
| **Thread 3：海康相机采集** | **P-Core #2** (`SCHED_FIFO`, prio 80) | 相机硬件帧率 (60~200+ Hz) | 海康 MVS SDK 零拷贝回调，缓冲队列深度严格设为 1（丢弃旧帧，永不堆积延迟） |
| **Thread 4：装甲板识别 + PnP** | **P-Core #3~5 + Intel iGPU** (OpenVINO Async) | 紧跟采集帧 | OpenVINO 推理装甲板检测 + 4 角点提取 + 最近画面中心筛选 + PnP 解算，原子发布带采集时间戳的视觉包 |
| **Thread 5：黑匣子异步录包** | **E-Core** (`SCHED_OTHER` 低优先级) | 批量落盘 | 通过 SPSC 无锁环形队列异步记录每帧 `(t, corners, pnp, imu, enc, v_prev, action)` 为紧凑二进制 `.rlaim` 日志（零阻塞主环），配套 Python 离线回放与 Real2Sim 标定脚本 |

**工程收益**：单二进制编译（仅依赖 OpenCV + OpenVINO + 海康 MVS SDK）、开机 `systemd` 秒级自启、100 Hz 控制周期抖动 $<50\,\mu\text{s}$、完全免疫赛场网络环境干扰。

---

## 7. 下一步行动清单（等待您的 URDF 到位）

所有算法、物理、相机、算力与纯 C++20 部署架构已全部锁定，仅待 URDF 就位：
1. **机器人 URDF（导入中）**：就位后立即自动解析 Pitch 机械限位、Yaw/Pitch 云台惯量与质心、相机/IMU/枪口相对外参，生成 `robot_config.yaml`；
2. **启动核心代码搭建**：
   - `sim/`：针对 L40S 48GB 的 PyTorch GPU 向量化仿真器（含 DM4310 外特性、1000Hz 串级 PID、双半径正弦小陀螺、高低地 0~400mm、CS016 批处理 PnP、异步延迟缓冲、20Hz 防憋枪火控）；
   - `train/`：RSL-RL 持续隐状态 GRU + 辅助状态估计头 + 5 阶段双重指标课程训练与 ONNX/OpenVINO 导出；
   - `verify/`：基于真实 URDF 的 MuJoCo Sim2Sim 独立验证脚本；
   - `deploy_cpp/`：纯 C++20 无锁多线程 + OpenVINO 100Hz 推理控制与安全护栏骨架代码 + Python 黑匣子回放工具。
