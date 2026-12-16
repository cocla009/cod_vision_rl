# 仿真交接与当前断点

> 2026-12-16 已完成目录迁移。本文档位于 `SIM/project/agent/`。以下命令保留迁移前的路径，未在新目录验证。

最后更新：2026-12-16 14:35（CST）  
当前主线：**0–5m 精度**。当前正式生效仿真基线仍为 **Model A v3.3（ADR-019）**；**`v4.1-fix` 已在云端 NVIDIA L40 完成 7 轮满血训练（`5,161 万`帧，`220 ep`）并全部拉回本地只读归档于 `runs/v4_model_a_v41_fix/`（4 份核心文件 SHA-256 100% 逐字节一致，单线程 CPU ORT `0.632 ms / P99 0.756 ms < 1.0 ms`）**——另针对用户实操反馈定位出两项零重训标量失配（① 开环 Stage5 `evaluate_shot_hit` 标出的 `dt_aim_ff=25ms` 在真实 1000Hz DM4310 闭环里过超前约 `13ms`，真实物理最优为 **`12ms`**；② 自动导出的 `tau=0.75 / d0=3.5 / sb=0.06` 在 `3.5–4.5m` 把 `Spin+Strafe` 阈值抬至 `0.75–0.81` 导致 `2.5–3.9s` 卡弹死寂），已基于同一权重零重训另导 **`runs/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx`**（`ff=12ms, tau=0.73, d0=3.2, sl=0.06, min=0.50, sb=0.01`，SHA `e9fae7ad…`，ONNX 差 `2.13e-06`），3-Seed 真实 35ms 闭环 Demo 套件（`use_dr=True`）全面创项目历史新高：**`C-09 99.7% / 0 跳变 / Err 0.22°`**、**`C-10 91.7% (|w_err| 0.18/0.06)`**、**`C-11 90.6% (806/890)`**（总命中发数 `+11.6%` vs V4.0 `722` / `+34.1%` vs V3.6 `601`，其中 **`Static 99.8%@19.8/s`、`Spin 93.5%@17.2/s`（+13.6pp & +42.1% HPS vs V4.0）、`Strafe 89.3%@16.4/s`、`SpinStrafe 74.0%@6.9/s`（彻底消灭长卡弹且 HPS 反超 V4.0）**）；历史 `v4.1(旧)`、`v4.0`、`v3.6`、`v3.5`、`v3.4`、`v3.3`、`v3.2`、`v2s2`、`1175` 及原版 `v41_fix/v3_final.onnx` 均只读保留未覆盖；Sim2Real / P1 实机协议保持暂停。

## 0. 2026-12-15 活跃断点与 V4 讨论结论（防遗忘必读）

### 0.1 已归档候选版本（均只读保留，未覆盖 `v3.3` / `v3.2` / `v2s2` / `1175`）
- **Model A v3.4**（`runs/v3_model_a_v34/v3_final.onnx`）：100% 0.5–5m，`omega_vis` + 45° 滞回 + 切模态课程；全段 Static 80-ep 非劣主检未通过（`-3.09pp`），归档保留。
- **Model A v3.5**（`runs/v3_model_a_v35/v3_final.onnx`，SHA `0dc463af…`，`flat_h=528`，单线程 CPU ORT **`0.382 ms`**）：新增 `M1–M5`（纯目标弹道加速度 + 去重力 IMU 水平加速度 + 真实闭环轨迹回放 `p_hit_replay` + 前向门控滞回 `0.48/0.16` + 运动学先验 `kin_prior` + 异方差不确定性头 + `ego_move_frac=0.60`）。
  - 3-Seed 真实 35ms 闭环 Demo 套件（`use_dr=True`）：**`90.3% (636/704)`**（+6.7pp vs v3.4 / +9.7pp vs v3.3），`Static 99.7%`、`Strafe 92.3% @ 17.0 HPS`、`Spin 84.1% @ 8.4 HPS`（+24.4pp vs v3.4）、`Spin+Strafe 70.8% @ 3.8 HPS`；
  - Stage5 `0.5–5.0m`（3×3）：`AllHit 90.87%`、`NonSpHPS 14.54/s`、`MinSpHPS 4.83/s`、`Err 3.44°`；
  - MuJoCo `20 ep/cell`（`0.8–7.5m`）：`85.98%`（+5.06pp vs v3.3，`t=2.98`，`MinSpHPS 3.52/s`）；Static 80-ep 因 5 个 `>5m` OOD 回合 `0/0` 发未过。
  - **人工实测日志归档**（`runs/demo_logs/archive/session_2026-12-15_120406_v35_0_5m.jsonl`，SHA `2c140c57…`）暴露两大残余短板：① 长方形底盘 `{0,2}`（43.1%）与 `{1,3}`（78.3%）存在 `35.2pp` 命中断崖及 `{1,3}` 偏高 `+5 cm`；② 旋转靶低置信度边缘（`act[2] ∈ [0, 0.2)`）仅 51.7% 命中。

### 0.2 已完训归档最新候选：Model A v3.6（`G1 + G2 + G3`，`runs/v3_model_a_v36/v3_final.onnx`）
- **改动已合入本地并通过全量回归**（已推送至 `git@github.com:cocla009/cod_vision_rl.git` `main` 分支 `8ca8f5b`）：`G1` 双板解析几何观测器 + `6×` 几何监督、`G2` $C_2$ 自洽中心锚点、`G3` 转速自适应阈值 `spin_boost=0.07` + `spin_move_tgt_frac=0.30`。
- **实测汇总（固化黄金工作点 `tau=0.68, d0=5.0, slope=0.05, tau_min=0.45, spin_boost=0.07`，SHA `6227eead…`，ONNX 差 `1.58e-06`，单线程 CPU ORT `0.453 ms` / Max `0.969 ms`）**：
  - 3-Seed 真实 35ms 闭环（`use_dr=True`）：`Static 99.8%`、**`Spin 87.8% @ 8.1/s`**（+3.4pp vs V3.5）、**`SpinStrafe 82.9% @ 3.1/s`**（+12.4pp vs V3.5 且 `>3.0/s`）、`C-10 ModeSwitch 89.6% / |w_err| 0.13`、**长方形 `{0,2}` 板 `71.5%`（+18.6pp vs V3.5 `52.9%`！）**；
  - Stage5 `0.5–5.0m`（3×3）：Hit **`90.15%`**、SpOnly `84.14%`、SpMove `81.18%`、NonSpHPS `14.91/s`、MinSpHPS `4.46/s`（`tau=0.70` 可达 `91.13%`，`tau=0.75` 可达 `93.45%`）；
  - MuJoCo `20 ep/cell`（`0.8–7.5m` 配对 vs `v3.3`）：**`85.03%`**（**`+4.11pp`, `t=2.61`**；Spin **`+8.20pp`, `t=3.65`**；`NonSpHPS 15.01/s`、`MinSpHPS 3.75/s`、`MaxHz 20.0`、`Pitch [-9.6°, +32.8°]`；Static 80-ep 均值 **`+0.51pp`**, 95%L `-1.78pp`；4-cell 95%L `-1.27pp` PASS ✅）；
  - **人工实测日志归档**（`runs/demo_logs/archive/session_2026-12-15_202848_v36_0_5m.jsonl`，SHA `c2363271…`，`119.46s` 全动态目标）：总命中 **`84.55% (854/1010)`**（Strafe `90.1%/89.2%`、Spin `79.1%`、Spin+Strafe `78.0%`）；同时定位出 4–5m 变速小陀螺移动的 16 次偶发空窗（`0.68–3.49s`）系 `d0=5.0` 导致远端阈值平顶 `0.75` 所致，已在 V4.0 中调整为 `tau=0.68, d0=3.0, slope=0.09, tau_min=0.45, spin_boost=0.05`（反事实回放将 `>=1s` 空窗 `10→2`、最大空窗 `3.49s→1.11s`）。

### 0.2b 已完训归档 V4 系列候选：Model A v4.0 与 Model A v4.1-fix（均只读保留，未覆盖 `v3.3–v3.6`）
- **Model A v4.0（`P1a + P1b + P1c + P1d` + GPU 饱和引擎，`runs/v4_model_a_v40/`）**：
  - 核心改动：`verify/verify_v4_p0.py`（`P0` 实测 PASS：`dup=9.67%`、`ooo=0.40%`、`k∈{1..4}`、`obs[55]` 反归一化误差 `0.00e+00s`、急转 `k=3` 误差 `0.593 m → 1.20e-07 m`）、`train/v3_networks.py`（`P1a` 5 槽位先读后写曝光姿态/偏航对齐环 + 枢轴相机外参 + IMU 向心杆臂消除 + `kin_prior` 自车加速度扣除；`P1b` 正面度加权全板四阶矩 $m_4$；`P1c` 平滑 Singer $B_\tau(0.18)$；`precompute_causal_features()` + BF16/FP32 物理隔离）、`train/v3_losses.py`（`P1d` 统一循环匹配 + $C_2$ 商空间无割线不变量损失）、`train/train_v3.py`（`--use_bf16 1 --gpu_resident 1 --precompute_causal 1`，本地 GPU 实测 `4.91×` 提速）。
  - 完训与验收（Colab A100-80GB 11 轮 `1.08 亿`帧 `395 ep`，`flat_h=548`, `params=1,322,586`，SHA `f2ec8337…`，ONNX 10 步差 `4.11e-06`，单线程 CPU ORT **`0.520 ms / P99 0.642 ms`**）：Stage5 `0.5–5.0m` (3×3 `tau=0.75`) AllHit `87.97%` / AllHPS `11.81` / NonSpHPS `15.76` / SpOnly `82.40%` / SpMove `77.28%` / MinSpHPS `5.83` / Err `3.34°`；`5.0–8.0m` OOD (3×2) AllHit **`74.73%`** / MinSpHPS `3.61` / Err **`1.21°`**；3-Seed 真实 35ms 闭环 Demo（`use_dr=True`）：`C-09 98.5% / 19.30/s / Err 3.88°`、`C-10 Strafe 94.3% (|w_err| 0.08)`、`C-11` 总命中 **`722/817 (88.4%)`**（`Strafe 91.9%@16.6/s`、`Spin 79.9%@12.1/s`、`SpinStrafe 78.2%@6.2/s`）。
- **Model A v4.1 首次过夜运行（`runs/v4_model_a_v41/`，只读留档失败对照）**：
  - 因 `obs_embed` / `state_head` 逐帧 `nn.Dropout(0.05)` 被 `loss_w_dyn (dw/0.01)` 放大 `100×` 且未归一化的 `loss_w_dyn` 形成 `1,200×` 梯度墙（`grad_norm=1119`），导致 `omega` 权重塌缩至 `0.0006`；仅保留作排雷反例，严禁部署。
- **Model A v4.1-fix（当前最新最强候选、拟上实车验证，`runs/v4_model_a_v41_fix/`）**：
  - **6 大物理与架构升级 + 两大反塌缩修复**：`2L GRU-320`（`params=2,000,410, flat_h=685`）+ 距离自适应 **Kalata 耦合稳态卡尔曼前端**（Stage5 128-env DR：`p_err -9.4%`, `v_err -61.5%`, `w_err -40.8%`）+ **解析云台伺服滞后前馈 `dt_aim_ff`**（重力降落严格保持 `tof`，默认 `0.0` 向后兼容）+ 端到端 4 板可微弹道损失 + `Fire41`（`all4_feats + 角宽余量 + LOS 跟踪率对齐 + Brier + k_mc=16`）+ `head_dropout=0.05`（严格禁用于 `obs_embed`/`state_head`，已写入 `tests/test_v3_pipeline.py` 永久防回归断言）+ 归一化 `loss_w_dyn` + `EMA 0.995`（带步数 warmup）/`lrd=0.82`。
  - **云端 NVIDIA L40 46GB 7 轮满血完训与本地校验**：`24,576` 条/轮 × 300 步 × 7 轮 = `5,161 万`帧（`40+6×30=220 ep`），`val kin` 单调降至 `0.340`、`omega/w_dot/w_ddot` 全程零塌缩；4 份核心产物本地 SHA-256 100% 逐字节匹配云端（另存 `v3_r4.pt` 作历史低 `Err 2.44°` 备份）；单线程 CPU ORT **`mean=0.632 ms | P99=0.756 ms | max=0.812 ms < 1.0 ms`** ✅。
  - **原版归档 `v3_final.onnx`**（`ff=25ms, tau=0.75`, SHA `80747638…`, ONNX 10 步差 `2.21e-06`）：Stage5 `0.5–5.0m` (3×3) **`AllHit 88.60% / AllHPS 12.15 / NonSpHPS 15.59 / SpOnly 85.99% / SpMove 78.77% / MinSpHPS 6.25 / Err 3.19°`**；零样本 `5.0–8.0m` OOD **`76.51% / Err 1.11°`**；同权重零重训 `tau=0.78/0.80/0.82` 可推至 `90.25% / 91.31% / 92.63%`。
  - **真实 35ms 闭环零重训校准版 `v3_final_ff12_tuned.onnx`**（`ff=12ms, tau=0.73, d0=3.2, sl=0.06, min=0.50, sb=0.01`, SHA `e9fae7ad…`, ONNX 10 步差 `2.13e-06`）：修正开环 Stage5 高估伺服滞后 `13ms` 及 `3.5–4.5m` 移动小陀螺高门槛卡弹后，3-Seed `use_dr=True` Demo 套件全项目历史新高——**`C-09 0.0 跳变 / 99.7% / Err 0.22°`**、**`C-10 91.7% (|w_err| 0.18/0.06)`**、**`C-11 90.6% (806/890)`**（`Static 99.8%@19.8/s`、`Spin 93.5%@17.2/s`、`Strafe 89.3%@16.4/s`、`SpinStrafe 74.0%@6.9/s`）；用户实测合规审计 `MaxHz=20.0Hz`、俯仰 `[-8.37°, +1.03°]` 全部清白。

### 0.3 V4 架构研究与 Codex 三轮深度审校定稿（`P0` 已获放行，待 V3.6 验收后按序实施）
- **相关文档**：
  - 首轮讨论稿：`project/agent/sim/V4_ALGORITHM_DISCUSSION_BRIEF_FOR_CODEX.md`
  - Codex 三轮审校与数值/流枚举验证：`/home/cocla009/workspace/codex_RL/V4_SECTION4_REVIEW.md`、`V4_PHASE2_A2_EKF_REVIEW.md`、`V4_PHASE2_V1_1_FINAL_REVIEW.md`、`verify_v4_math.py`、`verify_v4_v11_review.py`（均本地实测 PASS）
  - **实施基线定稿（v1.2，已闭环 B-01/B-02/B-03 & S-01–S-04）**：`project/agent/sim/V4_PHASE2_A2_EKF_SPEC_FOR_CODEX.md`
- **必须牢记的 8 条数学与工程硬定论（禁止回退或再踩坑）**：
  1. **曝光延迟精确契约（关闭 B-01，`7,776` 流全枚举验证一致）**：`sim/virtual_vision.py:L312-338, L354` 中 `obs[55]*0.20` 含 `10–50 ms`（整数延迟 $1 \le k \le 5$）曝光延迟，现网 `v3_networks.py:L778, L818` 用当前 $R_{LB}(t)$ 旋转曝光帧导致坐标系错位。**最终定稿架构**：双时钟（持久时钟 $c$、最新曝光 $\ell$）+ 过渡区间记录缓冲（每格 `s` 存 $(s-1,s]$ 完整过渡记录含 $R_{LB}(s)$ 与预旋起点加速度 $\tilde a_{e,s} = U_s a_{e,L(s-1)}$，彻底修复 `gap=6,k=5` 左端点缺失）+ 严格整数延迟 $1 \le k \le 5$ + 契约 $c'=e\text{ if accept else }\max(c,t-5)$、只提交 $(c,c']$ 的 $m=c'-c$ 步、只读输出 $(c',t]$ 的 $d=t-c'$ 步（绝不用被拒包 `k` 或 `vision_age` 决定 `d`，无副作用约束覆盖 $\hat x/P/\text{GRU}/\text{新息}/m_4$ 全部持久状态）。
  2. **绝不做对角/分块协方差投影**：Codex 反例证明清零交叉协方差会让单板不可观方向 $\mathrm{Var}(p)$ 在 100 步后假塌缩至 `0.0104`（真值 `0.5025`）。A2 **必须保留完整对称协方差**。
  3. **FP32 300 步 BPTT 数值红线（关闭 B-02）**：离线始终保留 **FP64/FP32 QR 平方根递推**作金标准参考，ONNX 候选为 **U2 + 未展开 Joseph**；固定 14 维输入/参数/离散决策，逐 300 步窗逐组检验 $D=\|g_{32}-g_{64}\|_2 \le 10^{-7}+10^{-3}\|g_{64}\|_2$、零 NaN/Inf 及 $S,P$ 正主元（PSD $Q$ 豁免），任意窗口失败即淘汰协方差形式切平方根；$\log s_{\text{trans}}, \log s_{\text{spin}}$ 明确缩放噪声标准差 $\sqrt{q}$。
  4. **精确掩码、去重表与混合评分边界（关闭 B-03）**：无效行先填有限值再边际化 $H'=MH,\;\nu'=M\nu,\;R'=MRM^\top+(I-M)$；有效槽位压紧查去重常量表 `4 / 12 / 24`；离线精确联合评分须保留全部 $2^K(\le 8)$ 镜像分支至整帧结束（避免提前压回单高斯导致 `0.01869 vs 0.01567` 换序偏差）；在线软通胀路径明确标近似、单测换序差异、固定先验试算且仅提交获胜候选一次、槽位无关并列跳过。
  5. **首版 14 维阻尼二阶 + 双路独立噪声倍率（S-01）**：`15` 名义 + `105` 三角协方差（连续阻尼 $\lambda>0$），`P2 flat_h = 302`；15 维三阶以同局部相位分支 $2\mathbb E[e_2\Delta\hat\phi]>\mathbb E[(\Delta\hat\phi)^2]$ 在 `0.14/0.22s` 配对裁决；用受约束 A1 在 i7-13620H 单线程 10 万步 `< 1.0 ms` 下实测对照。
  6. **首帧（1/2/3 板）零双计初始化、重捕默认规则与镜像先验（S-02/S-03）**：单面 $P_0=J\Sigma J^\top$、双面传 $(\delta A)\rho$ + $\kappa_2(A)$ 门控、三板单次联合更新；失锁重捕默认重置运动仅留几何边际并重新传播中心-几何交叉项；重复包幂等比较同一步“重复包 vs 无包”；大斜角 `M_C=diag(1,-1,1)` 翻转先验 $\pi_1$ 禁读待评分法向观测入射角。
  7. **物理修补（Singer + 商空间 + 四阶矩）**：`P1c` 用总 MSE + 分桶回归容差（$\le 2\%$）决定 Singer 采用（不设无解的双严降门槛）；损失用统一循环匹配 + 商空间不变量 $(r, u^4, du^2, bu^2)$；四阶矩 $m_4 = N_t^{-1}\sum_k n_{tk}^4$ 若已转至同一水平轴绝不重复乘 $e^{4i\Delta\psi}$。
  8. **严格推进顺序与 GPU 满载底座**：V3.6 完训验收后直接启动 **`P0`（只读时序/乱序/参考点解析核对）→ `P1a`（仅曝光对齐，`flat_h=575`）→ `P1b`（四阶矩）→ `P1c`（Singer）→ `P1d`（商空间损失）→ `P2`（14 维完整协方差 A2 vs A1）**；且从 `P1a` 起强制启用 V4 训练加速底座（无参数因果前处理单轮 GPU 预计算 + 整轮常驻显存 + `batch_seqs=512` + `num_envs=4096/8192` + BF16 神经网络主干 / FP32 严格隔离 `14×14` 协方差与 QR + `P2` `torch.compile`），拉满 A100/L40 利用率至 `85–95%`。

## 1. 当前锁定基线状态（ADR-019）

**Model A v3.3（云端 L40 12k-traj DAgger + 陀螺仪补偿视觉速度差分 `flat_h=520` + 距离自适应 $\tau(\hat d)$ + 急转/难例加权）已通过 Stage5 `0.5–5.0m` (3×3)、Stage5 `5.0–8.0m` (3×2)、MuJoCo `20 ep/cell`（配对 vs `v3.2` & `v2s2`）与固定种子 C-13 Demo 复测全部验收，升级锁定为最新仿真基线（ADR-019）**；`v3.2`、`v2s2` 与 `1175` fallback 原封保留只读不动；**P1 实机协议保持暂停，未部署、未上实机**。

## 2. 最新锁定仿真方案：Model A v3.3（`runs/v3_model_a_v33/v3_final.onnx`）

### 结构（在 `V3_ALGORITHM_DESIGN_SPEC.md` v1.2 上按 `V32_DEMO_DIAGNOSIS_AND_V33_PROPOSAL.md` 升级）

- **100% 合法 Sim2Real 78 维 tri-plate 输入 + 陀螺仪补偿视觉速度差分**：零世界绝对 Yaw；IMU `g_body` 构造 $\mathcal{L}(t)$ 与 21 维水平几何预特征；`compute_vis_diff_sequence` 将 8 维视觉缓存并入 `h_in/h_out`（`flat_hidden = 520`），每步以 $R_z(-\text{gyro}_{z,\mathcal{L}}\cdot 0.01)$ 旋转消除自车旋转/甩枪污染（静态误差 `0.0000 m/s`）；
- **原生 2 层残差 GRU-256 + 19 维连续 4 板状态头 + 奇偶一致 $C_4$ 损失**：含视觉 Plate 1 锚点有界修正、`p_c_free` 丢帧推算、三阶正弦变速 $(\omega, \dot\omega, \ddot\omega)$、高加速度 `2.5×` 难例加权及相邻帧 $\omega$ 动力学一致性损失；
- **ONNX 内置可微 3D 四板弹道层**（$\beta = 0.25, \delta t_{\text{slew}} = 0.03\text{ s}$）+ **全运动量平滑门控有界残差头** + **距离自适应校准 `P(hit)` 开火头**（零重训扫描锁定 `tau_near=0.68, d0=4.2, slope=0.120, tau_min=0.24`）；
- **训练流水线**：云端 NVIDIA L40 `12,288` 条/轮 × 300 步 × 4 轮（Round 0 + 3 轮闭环 DAgger，约 `1,475 万`帧，`75% 0.5–5.0m + 25% 5.0–8.0m`、`40%` 密集 180° 急转课程）。

### 核心指标对比

Stage5 `0.5–5.0 m`（3 seeds × 3 episodes）与 `5.0–8.0 m`（3 seeds × 2 episodes）：

| 指标 | **Model A v3.3 (`ADR-019`)** | Model A v3.2 (`ADR-018`) | v2s2（前基线） | 1175（fallback） |
| --- | ---: | ---: | ---: | ---: |
| `0.5–5.0m` AllHit | **87.94%**（+4.19pp vs v3.2） | 83.75% | 56.18% | 49.62% |
| `0.5–5.0m` SpinOnly | **83.78%**（+10.98pp） | 72.80% | 43.31% | 34.74% |
| `0.5–5.0m` SpinMove | **73.30%**（+4.46pp） | 68.84% | 35.33% | 30.53% |
| `0.5–5.0m` NonSpHPS（≥14.43） | **16.07/s** ✅ | 15.02/s ✅ | 14.43/s | — |
| `0.5–5.0m` MinSpHPS（>3.0） | **6.15/s** ✅ | 4.50/s ✅ | 6.36/s | — |
| `0.5–5.0m` AllHPS / Err | **12.02/s / 3.48°** | 10.61/s / 4.08° | 11.08/s / 3.77° | 9.79/s / 4.10° |
| `5.0–8.0m` AllHit / AllHPS / MinSpHPS | **70.77% / 9.91/s / 4.53/s** | — | — | — |

MuJoCo 独立 1000 Hz 物理 `20 episodes/cell`（`0.8–7.5 m`，配对同种子）：

| 指标 | **Model A v3.3** | vs `v3.2`（78.76%） | vs `v2s2`（57.45%） |
| --- | ---: | ---: | ---: |
| 16 单元平均 Hit | **80.92%** | **+2.16pp（t=1.50）** ✅ | **+23.48pp（t=8.52）** ✅ |
| target Spin/SpinMove（8 单元） | — | +0.06pp（t=0.02） | **+31.92pp（t=17.50）** ✅ |
| target=Static 80-ep 主口径（95%L > -1.5pp） | — | **+7.50pp（95%L +3.82pp）** ✅ | **+10.54pp（95%L +7.01pp）** ✅ |
| target=Static 4-cell 副口径 | — | **+3.76pp（95%L -0.35pp）** ✅ | **+10.72pp（95%L -1.05pp）** ✅ |
| NonSpHPS / MinSpHPS / 安全红线 | **16.80/s / 5.83/s**；MaxHz 20.0；Pitch `[-9.5°, +29.8°]` | 全部 PASS ✅ | 全部 PASS ✅ |

### 产物

| 文件 | 说明 | SHA-256 |
| --- | --- | --- |
| `runs/v3_model_a_v33/v3_final.onnx` | **最新锁定 78 维 ONNX（单文件 4.83MB，`h_dim=520`，自适应 $\tau$ 已烘焙）** | `4637a14007a15f2fdbb51b32db73f8bebdbf4f713c7b3fc4935192e74098943c` |
| `runs/v3_model_a_v33/v3_final.pt` | V3.3 PyTorch 权重（支持零重训重导任意 $\tau(\hat d)$ 曲线 ONNX） | — |
| `runs/v3_model_a_v32/v3_final.onnx` | 上一代锁定 78 维 ONNX（归档保留，只读，`h_dim=512`） | `5055786bfe3b5c46116c8c42e54612c610da404df016c314701a7879e693ffaa` |
| `runs/l40s_v8_exp013/lead_head_v2s2.onnx` | 早期锁定 78 维 ONNX（归档保留，只读） | `d4b5f60ed740e3a06f6147c660607bc95d8cbbc51c2e88ff853da632f5e90ae8` |
| `runs/l40s_v8_exp006/1175_top3pad.onnx` | 1175 fallback，78 维填充（只读，禁止部署） | `eb18475420e16029514357037e95839b908bf3079c0621bb6345c27518179e12` |

- V3.3 ONNX 10 步循环数值一致：`max_abs_diff = 1.94e-06`（`< 1e-5`）；单线程 CPU ONNXRuntime 空载实测耗时 **`0.344 ms`**（P95 `0.373 ms`、P99 `0.395 ms < 0.5 ms`）；
- C++ `deploy_cpp/src/rl_policy.cpp` 动态读取 ONNX `h_in` 维度（无缝兼容 128/256/512/520 维模型）；真实 OpenVINO 加载与 M9 Pro 实测延迟仍待实机阶段验证；
- `tests/test_pipeline.py` PASS；`tests/test_v3_pipeline.py` PASS；`cmake --build deploy_cpp/build -j4` PASS；
- **未部署、未上实机**；1175 仅 fallback；P1 实机协议暂停。

## 3. 关键决策与红线

- **0–5m 是硬指标**；5m 以外非硬性（ADR-016）。不要再为 5.5–8m/8m+ 增加训练权重。
- 安全红线：严格 `<=20 Hz` 火控、Option A 俯仰硬/软限位、每发 24–25 m/s 随机弹速、Actor 仅真实可观测输入、100% 合法 Sim2Real。
- 1175 仅 fallback，禁止部署；未通过实机安全验证前不部署任何模型。
- 专用 lead head 使用训练期 privileged label 是合法的；推理输入不含真实状态，只含可观测 obs + estimator 预测。
- 0–5m 验收统一用 Stage5 3 seeds × 3 episodes + MuJoCo 20 episodes/cell；不再无限增加 MuJoCo episodes。
- **不要再尝试**：
  - Top-3 raw 直接喂 actor；
  - 解析“目标中心 lead”；
  - 手工板感知 lead v1；
  - estimator-only；
  - 硬 Gate4 / Soft gate 作为主方案；
  - 只训 actor_head 的微调（EXP-014b 已失败：Hit 56.8→55.5→54.9→49.0%）。
- **长训练暂停**：不启动 1000–1600 iter 盲目长 PPO。若继续提升，优先 DAgger 重采 + lead head 重训 / 板相位建模，而不是只训 actor_head。

## 4. 关键代码与接口

- `train/v3_networks.py`（当前 V3/V4 主干）：
  - `V3NeuralPhysicsPolicy`（支持 `v3.2–v4.1-fix` 全代配置向后兼容加载与导出）；
  - `compute_vis_diff_sequence` / `precompute_causal_features`（`P1a` 曝光对齐 + `P1b` 全板四阶矩 $m_4$ + `Kalata` 2 阶卡尔曼前端）；
  - `solve_4plate_ballistics`（内置 ONNX 4 步迭代空气阻力弹道层 + `Singer` $B_\tau$ + 可选 `dt_aim_ff` 伺服滞后前馈）；
  - `fire_head`（`Fire41` + 距离/转速自适应阈值 $\tau(\hat d, |\hat\omega|)$，零重训可改标量导出 ONNX）。
- `train/v3_losses.py`：`extract_step_gt_labels`、`compute_replay_hit_prob`、`compute_v3_losses`（`P1d` $C_2$ 商空间损失 + 归一化 `loss_w_dyn` + 端到端 4 板弹道损失 + `Fire41` BCE/Brier）。
- `train/train_v3.py`：全序列 BPTT + 闭环 DAgger + BF16/GPU-Resident/Precomp 引擎 + EMA warmup + Stage5 帕累托评估 + ONNX 导出（含 10 步循环 parity 检验）。
- `tests/test_v3_pipeline.py` & `tests/test_pipeline.py`：全链路物理/数值/ONNX/防塌缩回归测试。
- `verify/interactive_demo.py` & `verify/eval_v34_demo_suite.py`：真实 35ms 机械延迟 + 1000 Hz DM4310 + 3D 飞行弹丸交互式闭环 Demo 与固定 3-Seed `C-09/C-10/C-11` 套件。
- `verify/sim2sim_mujoco.py` & `verify/eval_deterministic.py`：独立 MuJoCo 1000 Hz 物理引擎与 Stage5 16 工况评估。
- `deploy_cpp/`：纯 C++20 + Intel OpenVINO 运行时（`RLPolicyRunner` 动态读取 ONNX `h_in` 维度，`128/256/512/520/528/548/685` 无缝兼容）；`deploy_cpp/tools/replay_log.py`（78 维 `.rlaim` 格式 `<Iqf78f3f15fffBB`，`410 B/条`）。
- 历史 PPO/LeadHead 脚本（`train/networks.py`、`train/train_lead.py`、`train/train.py`、`train/ppo.py`）仅保留向后兼容 `v2s2` / `1175`。

## 5. 常用命令

```bash
cd /home/cocla009/workspace/RL_aim

# 全量回归验证（修改代码后必跑）
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_v3_pipeline.py
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_pipeline.py
cmake --build deploy_cpp/build -j4

# 交互式真实 35ms 闭环 Demo（V4.1-fix 校准版）
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m verify.interactive_demo \
  --model runs/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx \
  --min_dist 0.8 --max_dist 5.0 --use_dr \
  --log_out runs/demo_logs/v41_fix_ff12_tuned.jsonl

# 固定 3-Seed 闭环 Demo 套件（C-09 / C-10 / C-11）
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m verify.eval_v34_demo_suite \
  --models runs/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx

# MuJoCo 20ep（独立 1000 Hz 物理）
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m verify.sim2sim_mujoco \
  --model runs/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx \
  --episodes_per_cell 20

# .rlaim 78 维回放
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python deploy_cpp/tools/replay_log.py /tmp/test_78.rlaim
```

## 6. 已排雷（不要重复）

- **严禁**在 `obs_embed` 或 `state_head` 中加入 `nn.Dropout`：逐帧随机置零会被 `loss_w_dyn (dw/0.01)` 放大 `100×` 并导致 `omega` 权重彻底塌缩（见 `runs/v4_model_a_v41/` 反例，`tests/test_v3_pipeline.py` 已加永久防回归断言）。
- **严禁**取消 `loss_w_dyn` 的归一化（`/40.0`, `/12.0`）：未归一化会产生 `1,200×` 梯度墙锁死早期转速学习。
- **不要**把 Stage5 开环 `evaluate_shot_hit` 标出的 `dt_aim_ff`（`25ms`）直接套用于真实 1000 Hz 闭环（真实闭环最优约 `12ms`；实车需按真实云台滞后零重训重导）。
- **不要**在 `estimator_loss_coef=0` 时只冻结 lead head、却不冻结 GRU/obs_embed/normalizer（历史 `v2s2`/EXP-014b 教训）。
- **不要**用 60 维 C++ 部署当前模型；全系列现行模型均严格为 78 维 tri-plate。
- **不要**用 `--oracle_lead` / 解析中心 lead / 手工板感知作为部署方案；它们仅是诊断。

## 7. TODO / 下一步（2026-12-16 断点）

- [x] Model A v3.3 锁定为现行正式仿真基线（ADR-019）；
- [x] Model A v4.1-fix 云端 L40 7 轮满血完训并拉回本地（SHA 校验通过、1T CPU `0.632 ms`）；
- [x] 定位并零重训修复真实闭环 `dt_aim_ff=12ms` + 去卡弹火控曲线（`v3_final_ff12_tuned.onnx`，3-Seed 闭环 `90.6% (806/890)`）；
- [x] 已完成 `REAL/` 与 `SIM/` 目录迁移，未执行功能回归。
- [ ] **实车前置核验**（详见 `REAL/project/agent/HANDOFF.md`）：M9 Pro `-DUSE_OPENVINO=ON` 加载 `h_dim=685` 一致性与延迟实测、相机内外参 & `obs[55]` 真实曝光延迟核验、IMU 轴向/去重力核验、实车云台滞后 `dt_aim_ff` 标定；
- [ ] **可选裁决**：是否跑完 `v4.1-fix` 完整 MuJoCo `20 ep/cell` 并由用户正式批复升级 ADR-020；
- [ ] **后续仿真研究（暂停至实车首轮验证后）**：`P2` 14 维完整对称协方差 A2 vs A1 消融（定稿规格见 `V4_PHASE2_A2_EKF_SPEC_FOR_CODEX.md`）。

## 8. 历史归档

- B-1A/F v9 审计、Confirmation 协议、信任边界：`archive/` 与 `runs/l40s_v7/audit/post_f_pending/`；不再作为当前主线。
- 旧长距离/Top-K 计划、Gate4/Ungated 评审、长训练评审：`archive/`；当前只保留 0–5m 主指标。
- 早期实验完整记录：`archive/EXPERIMENTS_FULL_2026-12-14.md`；现行 V3/V4 实验摘要见 `EXPERIMENTS.md`。
