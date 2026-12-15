# 仿真实验记录（当前摘要）

最后更新：2026-12-14（CST）  
完整历史见 `archive/EXPERIMENTS_FULL_2026-12-14.md`。  
当前生效基线：**V3 Model A v3.3（ADR-019）**；**V3.4 候选**（`runs/v3_model_a_v34/`）已完成三重验收，待用户按 `C-07` 确认升级为 ADR-020；前代基线 `v3.2` 与 `v2s2` 归档保留；不启动真长 PPO。

## 0.0 V3.4 候选实验（2026-12-15，待裁决升级 ADR-020）

| 项目 | 内容 |
| --- | --- |
| 改动 | 严格 `100% 0.5–5.0m` 云端 L40 从头 4 轮（`12,288` 条/轮，`1,475 万`帧）+ `M1` 45° 低速迟滞（`gain=0.26, sigma=0.055`）+ `M2` 陀螺补偿角速度视觉差分 $\omega_{\text{vis}}$（`flat_h=520`, `in_dim=104`）+ `M3` 40% 回合中途模式突变课程（突变期解除 `loss_w_dyn` 并 2× 加权）+ `M4` ±4ms 抖动 `p_hit_mc` 校准与克制火控 $\tau=(0.72, 5.0, 0.05, 0.45)$ |
| Stage5 3×3 (`0.5–5.0 m`) | Hit **`92.62%`**（+4.68pp vs v3.3 / +36.44pp vs v2s2）、SpinOnly **`89.54%`**、SpinMove **`86.25%`**、NonSpHPS **`15.81`**、MinSpHPS **`5.04`**、AllHPS `11.39`、Err `3.58°` |
| MuJoCo 20ep (`0.8–7.5 m`) | **`87.37%`**、NonSpHPS **`16.33`**、MinSpHPS **`3.20`**；vs v2s2 **`+29.92pp`（t=7.21）**、Spin **`+44.76pp`（t=35.35）**、Static 80ep `+9.28pp`（95%L `+5.70pp` ✅）；vs v3.3 **`+6.44pp`（t=3.37）**、Spin **`+12.84pp`（t=6.71）**、域内 `<=5m` Static 51ep `95.43% vs 95.52%`（95%L `-1.28pp > -1.5pp` ✅）、域外 `>5m` Static 29ep `84.40% vs 87.71%` |
| Demo 复测 (`C-09/10/11`) | `C-09` 45° 静止 `0.0` 跳变 / `99.8%` Hit（v3.3 `88.5%`）；`C-10` 模式突变 `SpinTr 0.47` / `StrafeTr 0.16` / `AllHit 83.7%`（v3.3 `2.85 / 3.99 / 71.3%`）；`C-11` `0–5m` `83.6%`（`SpinStrafe 69.5%` vs `55.9%`） |
| 产物与性能 | `runs/v3_model_a_v34/v3_final.onnx`（SHA `cbb7bee7…`）；10 步 ONNX parity **`2.25e-06`**；单线程 CPU ORT 空载 **`0.348 ms`** |

## 0. 现行锁定方案：V3 Model A v3.3（2026-12-14，ADR-019）

| 项目 | 内容 |
| --- | --- |
| 改动 | 在 v3.2 架构上增加：① 陀螺仪补偿帧间视觉速度差分（8 维 cache 并入 `h_in/h_out`，`flat_h=520`）；② 距离自适应开火阈值 $\tau(\hat d)$（零重训扫描锁定 `tau_near=0.68, d0=4.2, slope=0.120, tau_min=0.24`）；③ 40% 密集 180° 急转课程 + 高加速度 `2.5×` 难例加权（`l_ar 0.3→1.5`, `l_w 2.5→5.0`）+ $\omega$ 相邻帧动力学一致性损失；④ 云端 L40 `12,288` 条/轮 × 4 轮（`1,475 万`帧，`75% 0.5–5.0m + 25% 5.0–8.0m`） |
| Stage5 3×3 (`0.5–5.0 m`) | Hit **87.94%**（+4.19pp vs v3.2 / +31.76pp vs v2s2）、SpinOnly **83.78%**、SpinMove **73.30%**、NonSpHPS **16.07**、MinSpHPS **6.15**、AllHPS **12.02**、Err **3.48°** |
| Stage5 3×2 (`5.0–8.0 m`) | Hit **70.77%**、AllHPS **9.91**、NonSpHPS **14.15**、SpinOnly **57.07%**、SpinMove **52.51%**、MinSpHPS **4.53**、Err **1.18°** |
| MuJoCo 20ep (`0.8–7.5 m`) | **80.92%**、NonSpHPS **16.80**、MinSpHPS **5.83**；vs v3.2 **+2.16pp（t=1.50）**（Static 80ep `+7.50pp` 95%L `+3.82pp` ✅；4-cell `+3.76pp` 95%L `-0.35pp` ✅）；vs v2s2 **+23.48pp（t=8.52）**、Spin **+31.92pp（t=17.50）**（Static 80ep `+10.54pp` 95%L `+7.01pp` ✅；4-cell `+10.72pp` 95%L `-1.05pp` ✅） |
| C-13 Demo 复测（3 seeds） | `use_dr=True`：`Spin_4.5m` **70.1%** / `|w_err|` **0.27**（v3.2 `55.8% / 0.50`）、`Strafe` 急转 `revP90` **0.91°**（v3.2 `1.86°`）& `biasY -0.04°`、`SpinStrafe_5_8m` **141.3 发 / 2.28 HPS**（v3.2 `13.7 发 / 0.22 HPS`）；`use_dr=False`：`Spin_4.5m` 64.5% / 0.23、`Strafe` `revP90` 1.23°、`SpinStrafe_5_8m` 133.7 发 / 2.13 HPS |
| 产物与性能 | `runs/v3_model_a_v33/v3_final.onnx`（SHA `4637a140…`）；10 步 ONNX parity **`1.94e-06`**；单线程 CPU ORT 空载 **`0.344 ms`**（P99 `0.395 ms`） |

## 0.1 上一代锁定基线（归档）：V3 Model A v3.2（2026-12-14，ADR-018）

| 项目 | 内容 |
| --- | --- |
| 改动 | 78 维原生 2L GRU-256 + Level-Frame $\mathcal{L}(t)$ 19 维连续 4 板状态（含 `p_c_free` + 三阶正弦变速）+ ONNX 内置可微 3D 弹道层（$\beta=0.25$）+ 全运动量平滑门控残差 + 闭环在线校准 `P(hit)`（$\tau=0.50$）；3 轮 `0.5–5m` DAgger + 2 轮 `90% 0.5–5m + 10% 5–7.5m` 边界保护微调 |
| Stage5 3×3 (`0.5–5.0 m`) | Hit **83.75%**（+27.57pp vs v2s2）、SpinOnly **72.80%**、SpinMove **68.84%**、NonSpHPS **15.02**、MinSpHPS **4.50**、AllHPS 10.61、Err 4.08° |
| MuJoCo 20ep (`0.8–7.5 m`) | **78.76%** vs v2s2 57.45%（**+21.32pp，t=6.53**）；Spin **+31.86pp（t=22.32）**；MinSpHPS **3.07**；Static 80ep 均值 +3.03pp（95% 下界 **-1.42pp > -1.5pp** ✅）；`≤5m` 51ep 均值 +8.53pp（t=+3.67，4/4 全胜） |
| 消融对照（3×3 `tau=0.50`） | Model B 纯神经 4-Plate：Hit 77.80% / NonSpHPS 13.35❌ / MinSpHPS 1.88❌ / Err 5.64°（Reject）；Model A 二阶变速：Hit 79.15% / SpinOnly 67.36% / SpinMove 61.98% / MinSpHPS 4.50（弱于三阶） |
| 产物与性能 | `runs/v3_model_a_v32/v3_final.onnx`（SHA `5055786b…`）；10 步 ONNX parity `5.10e-06`；单线程 CPU ORT `0.386 ms` |

## 1. 上一代锁定基线（归档）：EXP-013 v2s2

| 项目 | 内容 |
| --- | --- |
| 改动 | 78 维真实 Top-3；残差 lead head；输入噪声/Huber/静态 L2；0.2–0.8 rad/s 静态残差衰减；无硬 gate |
| 基座 | soup α=0.75（1175 + EXP-005 插值） |
| 数据 | 0.5–5m Stage5，4×4 uniform，983k samples，40 epochs |
| val lead RMSE | 3.387/1.173°（baseline 3.639/1.254°） |
| Stage5 3×3 | Hit **56.18%**、SpinOnly 43.31%、SpinMove 35.33%、HPS 11.08、Err 3.77° |
| MuJoCo 20ep | **57.44%** vs 1175 54.84%（+2.60pp，t=4.33）；Static 子集 +0.23pp（t=0.51，未检出显著差异；原标“非劣”，不构成正式非劣性证明） |
| 产物 | `runs/l40s_v8_exp013/lead_head_v2s2.onnx` |

## 2. 主要失败/淘汰记录

| 实验 | 结论 |
| --- | --- |
| Stage5 Move 加权 | 两次 Eval 未超 1175，Reject |
| Top-3 raw 直接喂 actor | 0–5m 3×2 Hit 48.25%，Reject |
| 5.5–8m 距离加权 | 用户改为 0–5m 优先，Stopped |
| 0–5m 难例 4×4 cell 加权（EXP-005） | 3 seeds × 2 episodes Hit 49.57%（见 `archive/EXPERIMENTS_FULL_2026-12-14.md:L101,L106`），单元互有胜负，Reject |
| estimator-only | LeadErr 未降、Err 5.17°，Reject |
| 解析中心 lead | 32.8%/39.9%，低于 soup，Reject |
| 手工板感知 lead v1 | Hit 29.2%，Reject |
| lead head v1 ungated / Gate4 / Soft gate | Stage5 53.54 / 51.22 / 50.4%（Soft gate 仅 seed1234）；MuJoCo 静态或 sim Hit 不足 |
| v2 无衰减 | Stage5 57.90%，MuJoCo 56.68%，但静态回退 3–5pp |
| EXP-014b actor_head 微调 | baseline 56.8→55.5→54.9→49.0%，Reject；v2s2 收尾 |

## 3. 当前状态

- **V3 Model A v3.3 锁定（ADR-019）**；`v3.2`、`v2s2` 与 `1175` fallback 均只读保留；
- 不启动盲目长 PPO；
- 未部署、未上实机（P1 实机协议暂停）。
