# 数学形式化说明：部分可观测序列状态估计、可微抛体动力学与释放时机控制

> **问题域**：本文档将仿真环境中的一个离散时间部分可观测决策问题写成标准数学形式：一个二轴指向平台（方位/俯仰）在异步含噪视觉与惯性观测下，估计一个具有 $C_4$（或 $C_2$）旋转对称性的刚体目标的连续状态，预测未来多块矩形平面标记的空间位置，求解带空气阻力的三维抛体交会轨迹，并输出小幅角度增量与一个二值释放触发决策。
> **说明**：文中所有变量、随机采样与物理过程均定义在仿真器内部；用于算法研究、监督学习与闭环评估。不涉及任何实机部署内容。
> **记号**：时间离散化为 $t \in \mathbb{N}$，策略步长 $\Delta t = 0.01\text{ s}$（100 Hz 决策，20 Hz 释放上限）；所有向量默认为列向量；$\odot$ 为逐元素乘积；$\sigma(\cdot)$ 为 sigmoid；$\operatorname{clip}$ 为区间截断；$\mathcal{U}[a,b]$ 为均匀分布。

---

## 1. 系统总览

系统由四部分组成：

1. **观测映射** $o_t = \mathcal{O}(x_t, \eta_t) \in \mathbb{R}^{78}$，仅依赖真实可观测传感器量（相机解算的平面板位姿、惯性测量、编码器、历史动作），不含任何绝对全局方位角与隐藏真值；
2. **序列状态估计器** $(\hat s_t, h_t) = F_\theta(h_{t-1}, o_t)$，其中 $h_t \in \mathbb{R}^{2\times 256}$ 为 GRU 隐状态，外部缓存并入后 $H_t \in \mathbb{R}^{528}$；
3. **可微抛体动力学与选板层** $(\Delta\hat\psi_t, \Delta\hat\theta_t) = \mathcal{B}(\hat s_t)$，零参数、解析可微；
4. **有界残差修正与校准触发头** $a_t = (\Delta\psi^{\text{act}}_t, \Delta\theta^{\text{act}}_t, \ell_t) \in [-1,1]^3$，其中 $\ell_t$ 与校准命中概率 $\hat p_t$ 和自适应阈值 $\tau(\hat d_t)$ 比较得到释放事件 $u_t \in \{0,1\}$。

整体是 **部分可观测马尔可夫决策过程（POMDP）的监督 + 模仿学习 + 闭环 DAgger 求解**。

---

## 2. 坐标系与重力对齐水平系 $\mathcal{L}(t)$

设世界（惯性）系 $\mathcal{W}$ 为 $Z$ 轴向上的右手系。体坐标系 $\mathcal{B}$（固连于指向平台基座）到世界系的姿态为
$$R_{wb} = R_z(\psi)\,R_y(-\varepsilon)\,R_x(\rho),$$
其中 $\psi$ 为偏航（**输入中不提供**），$\varepsilon$ 为俯仰，$\rho$ 为横滚。

输入中的比力气相 $g_b \in \mathbb{R}^3$ 满足
$$g_b = -R_{wb}^{\top} e_3 = [-\sin\varepsilon,\; -\cos\varepsilon\sin\rho,\; -\cos\varepsilon\cos\rho]^{\top}.$$
由于机械俯仰约束 $\varepsilon \in [-10^\circ, +45^\circ]$ 保证 $\cos\varepsilon > 0.707$，远离万向节奇异点，故可恢复
$$\varepsilon = \arcsin\!\big(\operatorname{clip}(-g_{b,x}, -0.999, 0.999)\big), \qquad \rho = \operatorname{atan2}(-g_{b,y}, -g_{b,z}).$$

定义**瞬时重力对齐水平系** $\mathcal{L}(t)$：
$$R_{\mathcal{L}\mathcal{B}}(t) = R_y(-\varepsilon)\,R_x(\rho) = R_z(-\psi_{\text{gimbal}}(t))\,R_{wb}(t).$$
在 $\mathcal{L}(t)$ 中：当前指向角偏航为 $0$，重力为 $[0,0,-9.81]^\top$，目标的旋转角运动等价于惯性角运动。该构造**不需要绝对偏航角**，仅用可观测重力向量与编码器俯仰角，保证与真实传感器接口一致。

对任意体坐标向量 $v_b$，其水平系表示为 $v_{\mathcal{L}} = R_{\mathcal{L}\mathcal{B}} v_b$。

---

## 3. 观测向量 $o_t \in \mathbb{R}^{78}$

78 维观测由三块候选矩形平面标记（按正面性降序）、视觉元信息、惯性/编码器和历史动作构成：

| 切片 | 维度 | 内容 |
|---|---:|---|
| $[0:18)$ | 18 | 平面板 1：归一化四角点 $8$；PnP 位置 $/8$ 得 $3$；PnP 旋转 6D 表示 $6$；有效位 $1$ |
| $[18:36)$ | 18 | 平面板 2（同结构） |
| $[36:54)$ | 18 | 平面板 3（同结构） |
| $[54:60)$ | 6 | 是否新视觉帧 $1$；视觉时延归一化 $1$；板尺寸 $1$；类别 one-hot $3$ |
| $[60:72)$ | 12 | 重力向量 $g_b$ $3$；角速度 $/0.2$ $3$；比力 $/0.1$ $3$；俯仰编码器 $1$；$\sin,\cos$ 偏航编码器 $2$ |
| $[72:78)$ | 6 | 上一发初速归一化 $v_{\text{prev}}$ $1$；可释放标志 $1$；冷却剩余 $1$；上一步动作 $3$ |

每块可见板给出其中心 $\mathbf{p}_k\in\mathbb{R}^3$ 与单位法向 $\mathbf{n}_k\in\mathbb{R}^3$（相机系经外参平移 $\mathbf{c}_0=(0.1650,-0.0174,-0.0097)$ 与旋转 $R_{\mathcal{L}\mathcal{B}}$ 变换至 $\mathcal{L}(t)$）：
$$\mathbf{p}_{k,\mathcal{L}} = R_{\mathcal{L}\mathcal{B}}\,(\mathbf{p}_{k,\text{cam}} + \mathbf{c}_0), \qquad \mathbf{n}_{k,\mathcal{L}} = R_{\mathcal{L}\mathcal{B}}\,\mathbf{n}_{k,\text{cam}}.$$
三块板的正面性排序按 $\cos\alpha_k = \langle -\hat{\mathbf{p}}_k, \mathbf{n}_k\rangle$ 降序（像素距离仅作近似相等的平局判定）。

### 3.1 零参数水平系几何预编码
由三块板构造 21 维几何特征：
$$\phi_{\text{geo}} = \big[\,\{\operatorname{valid}_k\cdot \mathbf{p}_{k,\mathcal{L}}/8,\;\operatorname{valid}_k\cdot\mathbf{n}_{k,\mathcal{L}}\}_{k=1}^{3},\; \operatorname{gyro}_{\mathcal{L}}\,\big] \in \mathbb{R}^{21}.$$
可选扩展（v3.5 M1）加入去重力水平比力加速度 3 维：
$$\mathbf{a}_{\text{imu},\mathcal{L}} = \operatorname{clip}\!\Big(\frac{R_{\mathcal{L}\mathcal{B}}\,\mathbf{a}_{b}-[0,0,9.81]^\top}{5},-2,2\Big)\in\mathbb{R}^{3}.$$
可选扩展（v3.6 G1）加入单帧双板矩形几何精确观测量 4 维。设两块相邻垂直板的中心差 $\mathbf{d}_{12} = \mathbf{p}_{1,\mathcal{L}}-\mathbf{p}_{2,\mathcal{L}}$，几何约束为
$$\mathbf{d}_{12} = r_1\,\mathbf{n}_{1,xy} - r_2\,\mathbf{n}_{2,xy} + [0,0,z_1-z_2]^\top,$$
记 $c = \mathbf{n}_{1,xy}^\top \mathbf{n}_{2,xy}\approx 0$，$b_1=\mathbf{d}_{12,xy}^\top\mathbf{n}_{1,xy}$，$b_2=-\mathbf{d}_{12,xy}^\top\mathbf{n}_{2,xy}$，则闭式解
$$r_{1,\text{vis}} = \operatorname{clip}\!\Big(\frac{b_1 + c\,b_2}{1-c^2},0.14,0.45\Big),\quad
r_{2,\text{vis}} = \operatorname{clip}\!\Big(\frac{b_2 + c\,b_1}{1-c^2},0.14,0.45\Big),\quad
\Delta z_{\text{vis}} = \operatorname{clip}(p_{1,z}-p_{2,z},-0.16,0.16).$$
当两块板同时有效、$|c|<0.45$ 且法向水平分量模长 $>0.25$ 时标记 $\text{dual\_ok}=1$，否则置零。该观测量完全由单帧合法观测解析得到，零额外参数。加上该 4 维后预编码为 28 维。

---

## 4. 目标状态与动力学模型

目标是安置在一个旋转对称刚体上的 4 块竖直矩形板，几何由双半径 $(r_A,r_B)$ 与半高差 $\Delta z_{\text{half}}$ 参数化（正方形：$r_A=r_B,\Delta z=0$；长方形：两对板交替）。

### 4.1 连续隐状态
在 $\mathcal{L}(t)$ 中，真实状态向量取
$$s_t = \big(\mathbf{p}_c(t),\; \mathbf{v}_{\text{rel}}(t),\; \mathbf{a}_{\text{rel},xy}(t),\; \phi(t),\; \omega(t),\; \dot\omega(t),\; \ddot\omega(t),\; r_A,\; r_B,\; \Delta z_{\text{half}}\big),$$
其中 $\mathbf{v}_{\text{rel}} = \mathbf{v}_{\text{tgt}}-\mathbf{v}_{\text{ego}}$，$\mathbf{a}_{\text{rel}}$ 为相对加速度；旋转相位 $\phi$ 以 $C_2$ 周期表示 $(\sin 2\phi,\cos 2\phi)$，规避 $\phi$ 与 $\phi+\pi$ 的 $C_4$ 对称歧义。

旋转相位外推采用三阶泰勒（截断 $\Delta t_{\text{eff}}=\min(\Delta t,0.25)$）：
$$\hat\theta_k(\Delta t) = \hat\phi + k\tfrac{\pi}{2} + \hat\omega\,\Delta t + \tfrac{1}{2}\hat{\dot\omega}\,\Delta t_{\text{eff}}^2 + \tfrac{1}{6}\hat{\ddot\omega}\,\Delta t_{\text{eff}}^3,\quad k\in\{0,1,2,3\}.$$
板中心与法向：
$$\mathbf{p}_k(\Delta t) = \hat{\mathbf{p}}_c + \Delta t\,\hat{\mathbf{v}}_{\text{rel}} + \tfrac{1}{2}\operatorname{clip}(\Delta t,0,\Delta t_{\text{acc}})^2 \hat{\mathbf{a}}_{\text{rel}} + r_k[\cos\hat\theta_k,\sin\hat\theta_k,0]^\top + [0,0,z_k]^\top,$$
$$\mathbf{n}_k = [\cos\hat\theta_k,\sin\hat\theta_k,0]^\top,$$
其中 $k\in\{0,2\}$ 取 $(r_A,+\Delta z_{\text{half}})$，$k\in\{1,3\}$ 取 $(r_B,-\Delta z_{\text{half}})$。$C_2$ 相位自洽中心锚点（v3.6 G2）由预测的 $(r_A,r_B,\Delta z_{\text{half}})$ 反解当前可见板对应的车体中心，避免相位分支跳变。

### 4.2 三维抛体动力学（含气阻）
出膛初速每发独立随机：
$$v_0 \sim \mathcal{U}[24.0, 25.0]\text{ m/s},$$
仅上一发的 $v_{\text{prev}}$ 可观测。抛体运动方程（点质量 + 线性/指数气阻模型，$k_d=0.019\text{ m}^{-1}$，枪口偏移 $L_{\text{muzzle}}=0.236\text{ m}$，释放机械延迟 $\delta t_{\text{slew}}\in[0.028,0.042]\text{ s}$）：
$$\mathbf{r}(s) = \mathbf{p}_{\text{launch}} + \mathbf{u}\,s,$$
其中沿视线距离 $s$ 与时间 $\text{ToF}$ 的定点迭代关系为
$$\text{ToF} \leftarrow \frac{\exp\!\big(\operatorname{clip}(k_d x_{\text{flight}},10^{-5},2.0)\big)-1}{k_d\, \max(v_0\cos\text{elev},10)}, \qquad
\text{elev} = \operatorname{atan2}\!\Big(p_z + \tfrac{1}{2}g\,\text{ToF}^2,\; \max(r_h,0.15)\Big),$$
$$r_h = \sqrt{p_x^2+p_y^2},\qquad x_{\text{flight}}=\max(r_h - L_{\text{muzzle}}\cos\text{elev},0.05).$$
做 4 次定点迭代得到各板飞行时间 $\text{ToF}_k$；平台指向角为
$$\Delta\psi_k = \operatorname{atan2}(p_{k,y},p_{k,x}),\qquad \Delta\theta_k = \operatorname{clip}(\text{elev}_k,\theta_{\min},\theta_{\max}) - \theta_{\text{cur}},$$
命中判定：在到达板平面时刻，抛体中心落入矩形板面与法向朝向条件的联合区域内，即
$$\text{hit}_t = \mathbb{1}\!\Big(\|\,\mathbf{r}(\text{ToF}+\delta t_{\text{slew}}) - \mathbf{p}_{k}(\text{ToF}+\delta t_{\text{slew}})\,\|_{\text{rect}} \le w_{\text{half}}, h_{\text{half}} \;\wedge\; \cos\alpha_k(\text{ToF}) > 0\Big).$$

### 4.3 选板代价（可微，含入窗预瞄与正面门控迟滞）
对每块板计算
$$\cos\alpha_k = -\frac{\mathbf{p}_k(\text{ToF}_k)\cdot \mathbf{n}_k(\text{ToF}_k)}{\|\mathbf{p}_k(\text{ToF}_k)\|},\qquad
\text{ang\_err}_k = \sqrt{\Delta\psi_k^2+\Delta\theta_k^2},$$
选板代价（$\beta=0.25$，$\delta t_{\text{slew}}=0.03$）：
$$c_k = -(1-\beta)\cos\alpha_k(\text{ToF}_k) - \beta\cos\alpha_k(\text{ToF}_k+\delta t_{\text{slew}}) + 0.04\,\text{ang\_err}_k + 10\cdot\mathbb{1}(\cos\alpha_k\le\cos 65^\circ).$$
正面性门控迟滞（v3.5 M3）：
$$\text{front\_gate}_k = \operatorname{clip}\!\Big(\frac{\cos\alpha_k - 0.48}{0.16},0,1\Big),\quad
\text{slow\_w} = \operatorname{clip}\!\Big(1-\frac{|\omega|}{2.5},0,1\Big),$$
$$\text{hyst\_bonus}_k = 0.26\,\text{slow\_w}\,\text{front\_gate}_k\,\exp\!\Big(-\big(\tfrac{\text{ang\_err}_k}{0.055}\big)^2\Big),$$
最终代价 $c_k^{\text{final}} = -\!\cos\alpha_k^{\text{score}} + 0.04\,\text{ang\_err}_k - \text{hyst\_bonus}_k$，取 $k^\star=\arg\min_k c_k^{\text{final}}$，输出 $(\Delta\psi_{\text{phys}},\Delta\theta_{\text{phys}})$ 与 4 板特征（16 维）。

---

## 5. 网络结构

### 5.1 主干
- 输入归一化：运行统计（均值/方差）逐维标准化 $o_t$；
- 预编码：78 维观测拼接零参数几何特征 $\phi_{\text{geo}}$（21/24/28 维）后输入时序编码器；
- 视觉缓存（合法性约束：仅由可观测帧差与陀螺构造）：陀螺补偿帧间视觉速度差分 `vis_diff`（8 维）与角速度差分 $\omega_{\text{vis}}$（5 维），以及零参数物理预测–新息前置滤波 `vis_kin_prior`（8–16 维），它们作为外部缓存与 GRU 隐状态一起打包进 $H_t \in \mathbb{R}^{528}$；
- 时序编码器：2 层 GRU，隐层宽 256，前向递推 $h_t = \operatorname{GRU}(\tilde x_t, h_{t-1})$。

### 5.2 四个输出头
1. **连续物理状态头** $\text{StateHead}:\mathbb{R}^{256}\to\mathbb{R}^{19}$，解码为
   $$\hat{\mathbf{p}}_c = \mathbf{p}_{1,\text{anchor}} + 0.5\tanh(\text{raw}_{0:3}),\quad
   \hat{\mathbf{v}}_{\text{rel}} = 3\tanh(\text{raw}_{3:6}),\quad
   \hat{\mathbf{a}}_{\text{rel},xy} = 5\tanh(\text{raw}_{6:8}),$$
   $$(\hat s_2,\hat c_2) = \frac{\text{raw}_{8:10}}{\|\text{raw}_{8:10}\|+\epsilon},\;
   \hat\omega = 13\tanh(\text{raw}_{10}),\; \hat{\dot\omega}=45\tanh(\text{raw}_{11}),\; \hat{\ddot\omega}=320\tanh(\text{raw}_{12}),$$
   $$\hat r_A,\hat r_B = 0.16+0.26\,\sigma(\text{raw}_{13:15}),\quad
   \hat{\Delta z}_{\text{half}} = 0.08\tanh(\text{raw}_{15}),\quad
   \hat{\mathbf{p}}_{c,\text{free}} = \mathbf{p}_{1,\text{anchor}} + 0.5\tanh(\text{raw}_{16:19}).$$
   其中 $\hat{\mathbf{p}}_{c,\text{free}}$ 为有效板缺失（丢帧）时的自主推算分支；$\mathbf{p}_{1,\text{anchor}}$ 为可见板 1 锚点，v3.6 G2 下用自洽预测 $(r_A,r_B,\Delta z_{\text{half}})$ 构造。
2. **有界残差修正头** $\text{ResidualHead}$：
   $$(\delta\psi,\delta\theta) = \delta_{\max}\odot\tanh\big(\text{MLP}([\tilde h_t, o_t^n, \hat s_t, \text{phys}_4, \text{plates}_{16}])\big),\quad \delta_{\max}=[0.05,0.035]\text{ rad},$$
   全运动量平滑门控残差（消除仅按 $|\omega|$ 的硬截断），物理层在前向中对梯度 detach。
3. **校准命中概率头** $\text{FireProbHead}$：
   $$\hat p_{\text{hit}} = \sigma(\text{logit}_\ell),\qquad \ell_t = \operatorname{clip}\!\big(\text{logit}_\ell - \log\operatorname{it}(\tau(\hat d_t)),-1,1\big),$$
   距离自适应阈值（v3.5 固化参数 $\tau_{\text{near}}=0.72, d_0=5.0, s=0.05, \tau_{\min}=0.45$；v3.6 增加随旋转强度增强项 $+0.07\,w_\omega$）：
   $$\tau(\hat d) = \operatorname{clip}\!\big(\tau_{\text{near}} - s\cdot\max(\hat d-d_0,0) + \gamma\, w_\omega,\; \tau_{\min},\; \tau_{\text{near}}\big),$$
   $$w_\omega = \operatorname{clip}\!\Big(\frac{|\hat\omega|}{2.5},0,1\Big).$$
4. **异方差不确定性头**（v3.5 M5，与状态头梯度解耦）：
   $$\log\hat\sigma_t = \operatorname{clip}\big(\text{UncHead}(\tilde h_t), -2.5, 1.5\big),\quad \hat\sigma_t = (\sigma_p,\sigma_v,\sigma_a,\sigma_\omega)\in\mathbb{R}^4,$$
   以 $\hat\sigma/\text{scale}$ 标量特征回灌残差/触发头，均值梯度 detach，用异方差高斯 NLL 监督。

### 5.3 动作与约束
网络输出三维均值，高斯行为策略采样得
$$a_t = (\Delta\tilde\psi,\Delta\tilde\theta,\tilde\ell)\in[-1,1]^3,$$
执行映射：
$$\psi_{\text{des}} = \operatorname{wrap}(\psi_{\text{enc}} + 0.20\,\Delta\tilde\psi),\qquad
\theta_{\text{des}} = \operatorname{clip}(\theta_{\text{enc}}+0.15\,\Delta\tilde\theta,\; \theta_{\text{ego}}+[-9.5^\circ,+40.0^\circ]),$$
$$u_t = \mathbb{1}\big(\tilde\ell > 0 \;\wedge\; \text{cooldown}=0\big),\qquad \text{cooldown}\ge 0.05\text{ s} \;\Rightarrow\; \text{释放频率}\le 20\text{ Hz}.$$
俯仰硬限位 $[-10^\circ,+45^\circ]$（相对底盘），偏航连续无界。内环为 1 kHz 角度-角速度串级 PID + 速度前馈。

---

## 6. 监督目标与联合损失

真值仅在训练期使用（标准模仿/特权监督设置）。训练使用全序列 BPTT（轨迹 $T=300$ 步、批量 $\text{batch\_seqs}=128$）。

### 6.1 序列一致 $C_4$ 循环匹配
由于目标具有 4 块等价板的循环对称性，整条轨迹上选择最优循环偏移
$$s^\star = \arg\min_{s\in\{0,1,2,3\}}\frac{1}{T}\sum_{t=1}^{T}\sum_{j=0}^{3}
\Big[\mathcal{H}_\delta\big(\hat{\mathbf{p}}_{t,j}-\mathbf{p}^{\text{gt}}_{t,(j+s)\bmod 4}\big)
+\lambda_n\big(1-\hat{\mathbf{n}}_{t,j}\cdot\mathbf{n}^{\text{gt}}_{t,(j+s)\bmod 4}\big)\Big],$$
此后所有 4 板量按 $s^\star$ 对齐。

### 6.2 各分项损失
$$\mathcal{L}_{\text{total}} = w_1\mathcal{L}_{\text{cur4}} + w_2\mathcal{L}_{\text{fut4}} + w_3\mathcal{L}_{\text{kin}} + w_4\mathcal{L}_{\text{aim}} + w_5\mathcal{L}_{\text{res}} + w_6\mathcal{L}_{\text{fire}} + w_7\mathcal{L}_{\text{unc}},$$
取权 $(1.0,1.2,1.0,0.6,1.0,0.8,0.15)$。

- **当前 4 板几何损失** $\mathcal{L}_{\text{cur4}} = 4\cdot\text{Huber}(\hat{\mathbf{p}}_{t},\mathbf{p}^{\text{gt}}_t;\delta=0.15) + 0.5\cdot(1-\hat{\mathbf{n}}\cdot\mathbf{n}^{\text{gt}})$，含高加速度难例加权（$\|\mathbf{a}_{\text{rel},xy}\|>1.5\text{ m/s}^2$ 时 $2.5\times$）与模式突变后 $0.5\text{s}$ 瞬态 $2.0\times$。
- **多步未来 4 板损失** $\mathcal{L}_{\text{fut4}}$ 在 $\tau\in\{0.06,0.14,0.22\}\text{ s}$ 及各板 ToF 时刻监督展开轨迹；
- **动力学损失** $\mathcal{L}_{\text{kin}}$：$\mathbf{p}_c$、$\mathbf{p}_{c,\text{free}}$、$\mathbf{v}_{\text{rel}}$、$\mathbf{a}_{\text{rel}}$、$\omega,\dot\omega,\ddot\omega$ 的归一化 Huber，加相邻帧动力学一致性
  $$\mathcal{L}_{\omega\text{-dyn}} = 0.05\cdot\operatorname{Huber}\!\Big(\frac{\omega_{t+1}-\omega_t}{0.01}-\hat{\dot\omega}_t\Big) + 4.0\cdot\operatorname{Huber}\!\Big(\frac{\omega^{\text{gt}}_{t+1}-\omega^{\text{gt}}_t}{0.01}-\dot\omega^{\text{gt}}_t\Big),$$
  几何参数紧致矩形约束 $r_A,r_B$、$|r_A-r_B|$、$\Delta z_{\text{half}}$ 的加权 Huber（v3.6 加权收紧）。
- **视张角归一化瞄准损失** $\mathcal{L}_{\text{aim}}$：以当前板视张角 $\theta_w=w_{\text{plate}}/d,\ \theta_h=h_{\text{plate}}/d$ 归一化最终指向角误差的 Huber；
- **残差正则** $\mathcal{L}_{\text{res}}$：对残差平方按运动量分母加权，防止残差通道偷学主物理项；
- **触发 BCE** $\mathcal{L}_{\text{fire}}$：以软标签 $p^\star_{\text{hit},t}\in\{0,1/K,\dots,1\}$ 的二元交叉熵（$K=8$ 蒙特卡洛并行采样 $v_0\sim\mathcal{U}[24,25]$、散布 $\sigma_{\text{sp}}=0.14^\circ$、释放延迟抖动 $\pm 4\text{ms}$）；v3.5 M2 升级为**闭环轨迹回放**软标签：从记录的未来帧 $t+\delta t$ 读取实际出膛姿态与目标 4 板未来轨迹求交，尾部 $45$ 步置 mask 0；并对急转帧 $|\mathbf{a}_{\text{tgt}}|>1.5$ 与高反向角速度帧施加 $2.0\times$ 权重；
- **异方差 NLL**：
  $$\mathcal{L}_{\text{unc}} = \frac{1}{2}\Big(\frac{(y-\hat y)^2}{\hat\sigma^2} + 2\log\hat\sigma\Big)$$
  对 $(p,v,a,\omega)$ 各分量取均值（均值 detach）。

---

## 7. 训练数据与 DAgger 流程

- **采样分布**：100% 距离 $d\in[0.5,5.0]\text{ m}$；4×4 运动组合（目标静止/旋转/平移/复合 × 自车静止/旋转/平移/复合），自车平移类占比 60%，中段模式突变课程占比 40%，急转折返课程占比 40%，复合旋转目标占比 30%；
- **闭环 DAgger**：共 5 轮（Round 0 + 4 轮闭环重采），每轮 $2048\times 8 = 16{,}384$ 条长度 300 步轨迹（总计约 $2.46\times 10^7$ 帧）；Round 0 以 20% Oracle 混合 + 高斯扰动 $\sigma_{\text{aim}}=0.04$ 预热，后续轮次以当前策略自身闭环采数据并混入 20% 探索；
- **优化**：AdamW（$lr=10^{-3}$，weight decay $10^{-4}$，余弦退火），Round 0 35 epochs、DAgger 轮 25 epochs，全长 BPTT + 梯度裁剪；
- **导出**：单 ONNX 文件，接口
  $$(o_t[1,78], H_{\text{in}}[1,1,528]) \mapsto (\bar a_t[1,3], \hat e_t[1,15], H_{\text{out}}[1,1,528]),$$
  PyTorch 与 ONNX 10 步循环最大绝对误差 < $10^{-5}$（实测 $2.1\times 10^{-6}$），单线程 CPU 空载单步推理约 0.38 ms（P99 < 0.5 ms）。

---

## 8. 评估指标（纯函数定义）

在固定随机种子与相同初始条件下，对闭环轨迹统计：
- **命中率** $\text{Hit} = \dfrac{N_{\text{hit}}}{N_{\text{release}}}$；
- **有效释放频率** $\text{HPS} = \dfrac{N_{\text{hit}}}{T_{\text{episode}}}$（次/秒），**释放频率** $\text{SPS} = \dfrac{N_{\text{release}}}{T_{\text{episode}}}$；
- **指向误差** $\text{Err} = \dfrac{1}{T}\sum_t \operatorname{deg}\big(\operatorname{ang}(\Delta\psi_t,\Delta\theta_t)\big)$；
- **校准误差** $\text{ECE} = \sum_{m}\frac{|B_m|}{N}\big|\text{acc}(B_m)-\text{conf}(B_m)\big|$，用于检验 $\hat p_{\text{hit}}$ 与经验命中率的校准；
- **配对非劣性检验**：对每单元配对差值 $d_i$ 做单侧 $t$ 检验 / 自助法置信下界，判定 $\text{CI}_{95\%,\text{lower}} > -\delta_{\text{NI}}$（$\delta_{\text{NI}}=1.5\text{pp}$）。

评估口径包括：
1. 开环分布评估：距离 $0.5\text{–}5.0\text{ m}$，3 随机种子 × 3 回合，按目标/自车运动模式分层（Static/Spin/Move/Spin+Move）；
2. 高精度物理引擎（1000 Hz 刚体动力学）Sim2Sim 评估：$0.8\text{–}7.5\text{ m}$，20 回合/单元 × 16 单元，同步校验释放频率上限 $\le 20\text{ Hz}$ 与俯仰角范围；
3. 闭环确定性测试：真实 35 ms 动作延迟、三维飞行抛体、固定种子 Demo 套件（45° 静止抗抖动、模式突变瞬态、$0\text{–}5\text{ m}$ 四模式综合）。

---

## 9. 关键设计不变式

1. **观测合法性**：推理输入 $o_t$ 仅含 78 维真实传感器量及由其解析构造的零参数特征/缓存；所有真值（全局偏航、真实目标状态、未来轨迹）只用于训练期损失；
2. **无绝对偏航依赖**：全部内部几何表示在重力对齐瞬时系 $\mathcal{L}(t)$ 中，仅由 $g_b$ 与俯仰/偏航编码器的相对量构造；
3. **对称性一致性**：$C_4$ 循环匹配损失 + $C_2$ 相位参数化 + 序列级循环偏移选择，消除等概率多峰歧义；
4. **约束硬编码**：俯仰软/硬限位与最小释放间隔在动作层强制截断/门控，不由网络自由学习；
5. **梯度解耦**：可微物理层输入对残差头 detach；不确定性头的均值对状态头 detach，避免方差监督污染主估计。
