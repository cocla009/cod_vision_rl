# 仿真测试与验证结果记录

> 2026-12-16 目录迁移仅核验文件完整性，未执行功能回归。历史记录保留原路径。

> **当前生效仿真基线：V3 Model A v3.3（ADR-019）；最新最强实车候选：V4 Model A v4.1-fix（`runs/v4_model_a_v41_fix/`，含零重训真实闭环校准版 `v3_final_ff12_tuned.onnx`）；`V4.0`、`V3.6`、`V3.5`、`V3.4` 均已完训并只读归档。** §0.00000 为 V4.1-fix 实测；§0.0000 为 V4.0 实测；§0.000 为 V3.6 实测；§0.00 为 V3.5 实测；§0.0 为 V3.4 实测；§0 为现行 `v3.3` 验收；§0.1 为前代 `v3.2`；§0.2 为早期 `v2s2`；§1–§18 为历史记录。

最后更新：2026-12-16 14:45（CST）

## 0.00000 V4.1-fix 候选模型云端 L40 完训与本地多套件验收记录（2026-12-16）

- **训练配置与产物（`runs/v4_model_a_v41_fix/`，云端 NVIDIA L40 46GB，7 轮 `24,576` 条/轮 × 300 步 = `5,161 万`帧，`40+6×30=220 ep`，`2L GRU-320, params=2,000,410, flat_h=685`，`dt_aim_ff=0.025s + Kalata-KF + Fire41(k_mc=16) + 零 obs/state_head Dropout + 归一化 loss_w_dyn`）**：
  - 本地 4 份核心产物与云端 SHA-256 100% 逐字节一致（另保留 `v3_r4.pt` 作历史低 `Err 2.44°` 备份）：
    - `v3_final.onnx`（`7.86 MB`，自动固化 `tau=0.75`，ONNX 10 步差 **`2.21e-06`**）：`8074763805f08cff51b3c3412d7c4880c564ebb0d1a220af8fbcf552afeb5d68`
    - `v3_final.pt`（`7.7 MB`）：`eddd92dd615e3dd134f10db58f6e45d2ed7f49cb130514288523e0ae6393c70d`
    - `v3_summary.json`（`65 KB`）：`f0e9ad2803e6debb1aeb9f7e35fd4b81f0626184caccb09f90284a4a6d57fcb7`
    - `train.log`（`16 KB`）：`96be33b3e0b8b19ae6e8d0204ed676d6de9eba30c8ffb83349cf12edb6e3cd8a`
  - **空载单线程 CPU ORT 延迟（1,000 步）**：**`mean = 0.632 ms | P50 = 0.623 ms | P95 = 0.687 ms | P99 = 0.756 ms | max = 0.812 ms < 1.0 ms`** ✅。
  - **收敛与反塌缩健康度**：`val kin` 7 轮单调下降 `0.416 → 0.340`、`fut4 0.032 → 0.022`、`cur4 0.019 → 0.013`、`fireMAE 0.252`；`omega / w_dot / w_ddot` 权重全程健康零塌缩。
- **Stage5 `0.5–5.0m`（3×3 统一验收口径，`v3_summary.json`）**：
  - `tau=0.70`：`AllHit 86.31% | AllHPS 12.81 | NonSpHPS 15.86 | Static 94.16% | Move 87.92% | SpOnly 83.50% (11.32/s) | SpMove 74.50% (8.22/s) | MinSpHPS 7.43 | Err 3.21°`
  - **`tau=0.75`（`v3_final.onnx` 固化工作点）**：**`AllHit 88.60%`（vs V4.0 `87.97%` / V3.3 `87.94%`）| `AllHPS 12.15`（vs V4.0 `11.81`）| `NonSpHPS 15.59` | `Static 94.91%` | `Move 89.06%` | `SpOnly 85.99% (10.34/s)`（+3.59pp vs V4.0）| `SpMove 78.77% (7.07/s)`（+1.49pp vs V4.0 / +5.47pp vs V3.3）| `MinSpHPS 6.25`（vs V4.0 `5.83`）| `Err 3.19°`（vs V4.0 `3.34°` / V3.3 `3.48°`）**。
  - **高命中区零重训帕累托扫描（`seed1234×2`，基于同一 `v3_final.pt`）**：
    - `tau=0.75`：`AllHit 88.47% | AllHPS 12.35 | NonSpHPS 15.41 | SpOnly 85.11% (10.38) | SpMove 79.84% (8.22) | MinSpHPS 6.90 | Err 2.79°`
    - **`tau=0.78`**：**`AllHit 90.25% | AllHPS 11.79 | NonSpHPS 15.10 | SpOnly 86.97% (9.65) | SpMove 82.74% (7.29) | MinSpHPS 6.04 | Err 2.82°`**
    - **`tau=0.80`**：**`AllHit 91.31% | AllHPS 11.30 | NonSpHPS 14.80 | SpOnly 88.00% (9.01) | SpMove 85.02% (6.59) | MinSpHPS 5.36 | Err 2.84°`**
    - **`tau=0.82`**：**`AllHit 92.63% | AllHPS 10.77 | NonSpHPS 14.44 | SpOnly 89.82% (8.30) | SpMove 87.63% (5.90) | MinSpHPS 4.68 | Err 2.83°`**
- **Stage5 `5.0–8.0m` 零样本远距 OOD（3×2，0% 远距训练数据，`tau=0.75`）**：
  - **`AllHit 76.51%`**（vs V4.0 `74.73%` / V3.6 `73.88%` / V3.3 `71.11%`）| `AllHPS 8.60` | `NonSpHPS 12.62` | `SpOnly 66.83% (5.15)` | `SpMove 66.05% (4.01)` | `MinSpHPS 3.09` | **`Err 1.11°`**。
- **固定种子 3-Seed 真实 35ms 闭环 Demo 套件（`verify/eval_v34_demo_suite.py`，seeds `[42, 123, 456]`）**：
  - `use_dr=True`：
    - `C-09`（45° 静止 `3.9m`）：跳变 **`0.0`** / Hit **`100.0%`** / HPS **`19.63`** / Err **`0.21°`**（vs V4.0 `2.0 / 98.5% / 19.30 / 3.88°`）；
    - `C-10`（模式突变）：`SpinTr |w_err|` **`0.21`**、`StrafeTr |w_err|` **`0.05`**（vs V4.0 `0.08`）、`Hit(St/Sp/Sr/All) = 97.6% / 93.2% / 83.1% / 90.7%`**（总 Hit +1.4pp vs V4.0 `89.3%`）；
    - `C-11`（`0–5m` 四模式）：总命中 **`91.1% (720/790)`**（vs V4.0 `88.4% (722/817)` +2.7pp 且有效命中持平；vs V3.6 `89.5% (601/671)` +1.6pp 且输出 +19.8%），分模式 **`Static 100.0% (19.9/s)`**、**`Spin 94.5% (16.4/s)`**（**+14.6pp 且 +35.5% HPS** vs V4.0 `79.9% (12.1/s)`）、**`SpinStrafe 78.7% (3.8/s)`**（vs V4.0 `78.2% (6.2/s)`）、`Strafe 84.2% (14.5/s)`（vs V4.0 `91.9% (16.6/s)`，急折返 Strafe 略受 `dt_aim_ff=25ms` 加速度前馈过冲影响，待后续观察）。
  - `use_dr=False`：`C-09` `0.0 / 99.7% / 19.67 / 0.36°`、`C-10` `0.27 / 0.04 / All 91.9% (Sp 94.9%)`、`C-11` **`90.8% (726/799)`**（`Static 100.0%@20.0/s`、`Spin 94.3%@16.6/s`、`Strafe 84.9%@14.0/s`、`SpinStrafe 75.1%@4.4/s`）。
- **用户实操反馈复现诊断与零重训标量校准（`v3_final_ff12_tuned.onnx`，SHA `e9fae7ad928cbd8c…`，ONNX 差 `2.13e-06`，原 `v3_final.onnx` 只读保留）**：
  - 实操复现 5 工况（15s, `use_dr=True`, seed=42）：原版 `v3_final.onnx`（`ff=25ms, tau=0.75, d0=3.5, sl=0.06, sb=0.06`）在 `Spin+Strafe` 出现 `maxGap = 2.52s (ego=St) / 3.87s (ego=Mv)` 卡弹空窗（`HPS 3.2/2.3`）；`dt_aim_ff` 同权重消融（`0ms / 12ms / 25ms`）证实真实 1000Hz DM4310 闭环精确物理峰值为 **`dt_aim_ff = 12ms`**（`Spin 83.2% → 95.9% → 92.1%`，`Strafe 83.4% → 85.8% → 73.1%`；因 Stage5 `evaluate_shot_hit` 采用线性外推出膛角而非真实 35ms 闭环跟踪，造成开环标定多高估 `~13ms`）。
  - 零重训校准版 `v3_final_ff12_tuned.onnx`（`ff=12ms, tau=0.73, d0=3.2, sl=0.06, min=0.50, sb=0.01`）3-Seed `use_dr=True` Demo 套件实测：
    - `C-09`：跳变 **`0.0`** / Hit **`99.7%`** / HPS **`19.67`** / Err **`0.22°`**；
    - `C-10`：`SpinTr |w_err|` **`0.18`**、`StrafeTr |w_err|` **`0.06`**、**`Hit(St/Sp/Sr/All) = 97.3% / 93.0% / 86.0% / 91.7%`**（刷新全项目最高纪录）；
    - `C-11`：总命中 **`90.6% (806/890)`**（历史首次同时突破 90% 命中 + 800+ 总命中发数；比 V4.0 `722/817` 多 `+84` 发且 `+2.2pp`，比 V3.6 `601/671` 多 `+205` 发），分模式 **`Static 99.8% (19.8/s)`**、**`Spin 93.5% (17.2/s)`**（+13.6pp & +42.1% HPS vs V4.0）、**`Strafe 89.3% (16.4/s)`**、**`SpinStrafe 74.0% (6.9/s)`**（彻底消除长卡弹，5 工况实测 `maxGap 2.52s→0.70s / 3.87s→1.25s`）。
  - **用户人工实操合规审计（`runs/demo_logs/v41_fix_ff12_tuned.jsonl`，`use_dr=True`）**：ONNX 计算图严格仅含 `obs[1,78] + h_in[1,1,685]`（零特权量）；首轮 `36.90s` 实测 `496/560 (88.57%) / HPS 13.44/s`（复测 `25.34s` 全动态 `239/291 = 82.13%`）；最小发弹间隔 `50.0 ms`（`MaxHz = 20.0 Hz`）、俯仰范围 `[-8.37°, +1.03°]`，全部安全红线 PASS ✅。

## 0.0000 V4.0 候选模型本地验收与 V4.1 Kalata-Kalman 修复回归记录（2026-12-16）

- **V4.0 产物与校验（`runs/v4_model_a_v40/`，100% SHA-256 匹配 Colab）**：
  - `v3_final.onnx`（`5.24 MB`, `flat_h=548`, SHA `f2ec8337ff8e7c65…`, ONNX 10 步差 `4.11e-06`）；单核 CPU ORT 推理 **`mean = 0.520 ms | P95 = 0.552 ms | P99 = 0.642 ms | Max = 0.833 ms < 1.0 ms`** ✅。
  - Stage5 `0.5–5.0m`（3×3，`tau=0.75`）：`AllHit = 87.97% | AllHPS = 11.81 | NonSpHPS = 15.76 | SpOnly = 82.40% | SpMove = 77.28% | MinSpHPS = 5.83 | Err = 3.34°`。
  - Stage5 `5.0–8.0m` OOD（3×2，0% 远距训练数据）：`AllHit = 74.73% | AllHPS = 8.68 | NonSpHPS = 12.62 | MinSpHPS = 3.61 | Err = 1.21°`。
- **3-Seed 真实 35ms 闭环 Demo 套件对比（`verify/eval_v34_demo_suite.py`，`V4.0` vs `V3.6`，seeds `[42, 123, 456]`）**：
  - `use_dr=True`：
    - `C-09`（45° 静止 `3.9m`）：`V4.0` 跳变 **`2.0`** / Hit **`98.5%`** / HPS **`19.30`** / Err **`3.88°`** vs `V3.6` `2.3 / 96.8% / 18.63 / 4.61°`（全项反超）；
    - `C-10`（模式突变）：`V4.0` `SpinTr |w_err| 0.21`、`StrafeTr |w_err|` **`0.08`**（vs `V3.6 0.30`）、`Strafe` Hit **`94.3%`**（+6.7pp vs `V3.6 87.6%`）、总 Hit `89.3%`；
    - `C-11`（`0–5m` 四模式）：`V4.0` 总命中 **`722/817 (88.4%)`**（较 `V3.6 601/671` **有效输出 +20.1%**），分模式 `Static 99.7% (19.8/s)`、**`Strafe 91.9% (16.6/s)`**（+7.7pp vs `V3.6 84.2%`）、**`Spin 79.9% (12.1/s)`**（+49.4% HPS vs `V3.6 8.1/s`）、**`SpinStrafe 78.2% (6.2/s)`**（+0.7pp 且 **HPS 翻倍 `3.1→6.2/s`**，彻底解决移动小陀螺卡弹）。
  - `use_dr=False`：`V4.0` `C-09` 0 跳变 `99.0% / 19.60/s`、`C-10` 总 Hit `90.6%`（`Strafe 94.5%`）、`C-11` 总命中 **`721/804 (89.6%)`**（`Strafe 94.5% @ 17.1/s`、`Spin 85.6% @ 11.4/s`、`SpinStrafe 71.0% @ 6.4/s`）。
- **V4.1 Review 修复后全量验证（Kalata 耦合物理量纲 Kalman + EMA warmup + Colab 包 `4b501c9f…`）**：
  - Stage5 128-env DR 零参数先验实测（`seed=42`）：`p_err 0.0735→0.0666 m (-9.4%)`、`v_err 1.0522→0.4052 m/s (-61.5%)`、`a_err 3.555→0.288 m/s²`、`w_err 1.280→0.758 rad/s (-40.8%)`、`al_err 4.44→2.87 rad/s²`、`w_slow_res corr = +0.447`；
  - `tests/test_v3_pipeline.py` PASS（`precomp_diff=0.00e+00`, `ONNX_diff=9.54e-07`, `flat_h=685`）；`tests/test_pipeline.py` PASS（`Pitch=[-10.00, 42.48] deg, MaxHz=20.0`）；`cmake --build deploy_cpp/build -j4` PASS；本地 GPU BF16+EMA 冒烟 PASS（`total 39.6→4.30`）。

## 0.000 V3.6 候选模型全套评估记录（2026-12-15，尚待用户体验裁决）

- **配置**：`100% 0.5–5.0m` Google Colab Pro `NVIDIA A100-SXM4-80GB` 5 轮长周期训练（`16,384` 条/轮 × 300 步 × 5 轮 = `2,458 万`帧，`135` epochs），在 V3.5 `M1–M5` 上新增 **`G1` 双板解析几何观测器** + `6×` 几何精度监督、**`G2` $C_2$ 无割线自洽中心锚点**（$w_A = \cos^2(\angle(n_1, \hat\phi))$）、**`G3` ONNX 原生转速自适应火控阈值**（`spin_boost=0.07`）与 `spin_move_tgt_frac=0.30`；固化黄金工作点 $\tau_{\text{near}}=0.68, d_0=5.0, s=0.05, \tau_{\min}=0.45, \Delta\tau_{\text{spin}}=0.07$。
- **固定种子 3-Seed 真实 35ms 闭环 Demo 套件 + 长方形 `{0,2}/{1,3}` 拆对审计（`use_dr=True`，真实 3D 飞行弹丸，seeds `[42, 123, 456]`）**：
  - `V3.6_R4 (0.68, b=0.07)`（已固化为 `runs/v3_model_a_v36/v3_final.onnx`）：
    - `C-09`（45° 静止 `3.9m`）：跳变 `2.3` 次、Hit `96.8%`；
    - `C-10`（模式突变）：`SpinTr |w_err|` **`0.13 rad/s`**（vs V3.5 `0.18`、V3.3 `2.85`）、总 Hit **`89.6%`**（vs V3.5 `87.0%`，**+2.6pp**）；
    - `C-11`（`0–5m` 四模式）：总 Hit `89.5% (601/671)`，其中 `Static` **`99.8%`**、**`Spin 87.8% @ 8.1/s`**（+3.4pp vs V3.5 `84.4% @ 8.4/s`）、**`SpinStrafe 82.9% @ 3.1/s`**（**+12.4pp** vs V3.5 `70.5% @ 3.8/s`，闭环仍稳守 `>3.0/s`）；
    - **长方形底盘 `{0,2}` vs `{1,3}` 拆对**：`Pair {0,2}` **`71.5% (88/123)`**（**+18.6pp** vs V3.5 `52.9%`！）、`Pair {1,3}` `94.5% (276/292)`，双板命中断崖由 `+43.1pp` 压至 **`+23.0pp`**（几乎腰斩）。
  - 同权重零重训高命中工作点参考：`(0.70, b=0.07)` 达 `C-11 91.3%`（`Spin 86.8%@7.0`、`SpinStrafe 82.3%@2.3`、`C-10 90.5% / 0.12 rad/s`）；`(0.70, b=0.10)` 达 `C-11 92.3%`（`Spin 89.1%@5.3`、`SpinStrafe 86.5%@2.0`）。
- **Stage5 `0.5–5.0 m`（3×3，GPU 批量口径）**：
  - 固化工作点 `(0.68, b=0.07)`：Hit **`90.15%`**、AllHPS `10.62/s`、NonSpHPS **`14.91/s`**（≥14.43 ✅）、SpOnly **`84.14%`**、SpMove **`81.18%`**、MinSpHPS **`4.46/s`**（>3.0 ✅）、Err `3.54°`；
  - 帕累托表参考（`b=0.07`）：`tau=0.70` 达 **`91.13%`**（`SpOnly 85.31%`、`SpMove 83.06%`、`NonSpHPS 14.70`、`MinSpHPS 4.22`）；`tau=0.75` 达 **`93.45%`**；`5.0–8.0m` 域外（`tau=0.60`）`73.88% / Err 1.25°`。
- **MuJoCo `20 ep/cell`（`0.8–7.5 m`，配对 vs `v3.3`，归档 `runs/v3_model_a_v36/mujoco_20ep_vs_v33.json`）**：
  - 16 单元平均 Hit **`85.03%`** vs `v3.3` `80.92%`（**`+4.11pp`, `t=2.61`** ✅）；
  - Spin/SpinMove 8 单元：**`+8.20pp`（`t=3.65`** ✅）；
  - `NonSpHPS` **`15.01/s`**（≥14.43 ✅）、`MinSpHPS` **`3.75/s`**（>3.0 ✅，优于 V3.5 `3.52/s`）、`MaxHz 20.0`、`Pitch [-9.6°, +32.8°]`（全部安全红线 PASS ✅）；
  - Static 非劣检验（`0% >5m` 训练）：80-ep 主口径均值 **`+0.51pp`**（高于 `v3.3`；95% 单侧下界 `-1.78pp`，较 V3.5 `-10.17pp` 与 V3.4 `-3.09pp` 大幅收窄，距 `-1.5pp` 仅差 `0.28pp`），4 单元副口径 `-0.16pp`（95% 下界 **`-1.27pp > -1.5pp` PASS** ✅）。
- **产物与延迟**：
  - `runs/v3_model_a_v36/v3_final.onnx`（`5.2 MB`，`flat_h=528`，SHA-256 `6227eead1ed8424e013e7583666154e992cd6e59b1413e76d4551f247d1491c0`）；
  - ONNX 10 步循环差 **`1.58e-06`**（`<1e-5` ✅）；单线程 CPU ORT 5,000 步实测 **`mean = 0.453 ms | P95 = 0.489 ms | P99 = 0.514 ms | Max = 0.969 ms < 1.0 ms`** ✅；
  - 归档保留：`v3_final.pt`、`v3_r3.pt`、`v3_final_tau060_raw.onnx`、`v3_summary.json`、`train.log`、`mujoco_20ep_vs_v33.json`；既有 `v3.5/v3.4/v3.3/v3.2/v2s2/1175` 原封未改；P1 实机协议保持暂停。

## 0.00 V3.5 候选模型全套评估记录（2026-12-15，尚待用户体验裁决）

- **配置**：`100% 0.5–5.0m` 云端 NVIDIA L40 5 轮长周期训练（`16,384` 条/轮 × 300 步 × 5 轮 = `2,458 万`帧，`135` epochs）+ `M1` 纯目标加速度解耦 `a_tgt_L` & 水平系去重力 `a_imu_L` + `M2` 闭环轨迹回放 `p_hit_replay` + `M3` 正面性门控迟滞 `front_gate=(0.48, 0.16)` + `M4` `E:Move/E:SM` 60% 课程 + `M5` 零参数物理预测-新息前置 `vis_kin_prior`（`flat_h=528`）& 梯度解耦异方差不确定性 $\hat\sigma_t$；固化自适应火控 $\tau=(0.72, d_0=5.0, s=0.05, \tau_{\min}=0.45)$。
- **固定种子 3-Seed 闭环 Demo 套件（`verify/eval_v34_demo_suite.py`，真实 35ms 延迟 + 3D 飞行弹丸，seeds `[42, 123, 456]`）**：
  - `use_dr=True`：
    - `C-09`（45° 静止 `3.9m`）：跳变 **`0.7` 次**（`<=2` ✅）、Hit **`99.7%`**（HPS `19.57/s`）；
    - `C-10`（`Static→Spin→Strafe` 模式突变）：`SpinTr |w_err|` **`0.18 rad/s`**（vs `v3.4` `0.47`、`v3.3` `2.85`）、`StrafeTr |w_err|` `0.39`、总 Hit **`87.0%`**（vs `v3.4` `83.7%`、`v3.3` `71.3%`）；
    - `C-11`（`0–5m` 四模式）：总 Hit **`90.3%`（`636/704`）**（**+6.7pp vs `v3.4` `83.6%` / +9.7pp vs `v3.3` `80.6%`**），分模式 `Static 99.7% (19.8/s)`、**`Spin 84.1% (8.4/s)`**（vs `v3.4` `59.7% / 5.7/s`，**+24.4pp 且 +47% HPS**）、**`Strafe 92.3% (17.0/s)`**（vs `v3.4` `88.3% / 16.0/s`）、`SpinStrafe 70.8% (3.8/s)`；
  - `use_dr=False`：`C-09` `0.0` 次 / `99.7%`；`C-10` `0.22 / 0.33` / `84.7%`；`C-11` 总 Hit **`88.3%`**（`Spin 78.8% / 9.6/s`、`Strafe 92.7% / 17.2/s`、`SpinStrafe 70.8% / 5.0/s`）。
- **真实 35ms 闭环 3D 弹丸 8 硬工况对照（`0.8–5.0m`，`use_dr=True`，3 seeds × 6s/格）**：
  - `V3.5` 总计 **`87.0%`（`1418/1629`）** vs `V3.4` `87.2%`（`1372/1573`，V3.5 多命中 `+46` 发）vs `V3.3` `79.8%`（`1435/1798`）；
  - 分项亮点：`E:St T:Sp` **`81.4% (9.7/s)`**（vs `V3.4` `70.6% / 7.1`）、`E:Mv T:St` **`99.1% (18.4/s)`**（vs `97.9%`）、`E:Mv T:Sp` **`80.7% (9.8/s)`**（vs `80.4% / 7.5`）、`E:Mv T:Mv` **`88.8% (15.4/s)`**（vs `85.7%`）；短板：`E:St T:SM` `53.6% (1.7/s)` 低于 `V3.4` `73.3% (3.5/s)`。
- **Stage5 `0.5–5.0 m`（3×3，开环 `evaluate_shot_hit` 口径）**：Hit **`90.87%`**、AllHPS `10.65/s`、NonSpHPS **`14.54/s`**（≥14.43 ✅）、SpOnly `83.63%`、SpMove `80.87%`、MinSpHPS **`4.83/s`**（>3.0 ✅）、**Err `3.44°`**（≤3.48° ✅，优于 `v3.3` `3.48°` 与 `v3.4` `3.58°`）；`5.0–8.0m` 域外（`tau=0.60`）达 **`74.26%`**（`SpMove 60.79%`，优于 `v3.3` `70.77%`）。
- **MuJoCo `20 ep/cell`（`0.8–7.5 m`，开环 `evaluate_shot_hit` 口径，配对 vs `v3.3`）**：Hit **`85.98%`**（`+5.06pp` vs `v3.3`，`t=2.98`；Spin `+7.92pp`，`t=2.62`；`MinSpHPS 3.52/s` > 3.0 ✅；`MaxHz 20.0`；`Pitch [-9.5°, +39.0°]`）：
  - `E:Move` 显著改善：`E:Mv T:St` **`91.8%`**（+5.9pp vs `v3.4` `85.9%`）、`E:Mv T:Mv` **`89.0%`**（+8.5pp vs `v3.4` `80.6%`）、`E:Mv T:SM` **`73.8% / 3.52 HPS`**（vs `v3.4` `72.7% / 3.20`）；
  - Static 检验局限：因 `100% 0–5m` 训练 + `slope=0.05` 在 `5` 个远距 Static 回合出现 `0` 发射，导致全段 80-ep Static `-5.51pp`（95% 下界 `-10.17pp`，未过 `-1.5pp`；4 单元副口径 `+1.20pp`，下界 `-1.75pp`；域内 `<=5.0m` 51 回合 `93.10%` vs `v3.3` `95.52%`，下界 `-4.94pp`）。
- **产物与全量工程校验（2026-12-15 12:02 CST）**：
  - `runs/v3_model_a_v35/v3_final.onnx`（`5.39 MB` 单文件，`flat_h=528`，SHA `0dc463afad0dc8868f683396bb27ce2a97902f7a93833adee90a3fa4a786a820`）；
  - ONNX 10 步循环差 **`3.16e-06`**（`<1e-5` ✅）；单线程 CPU ORT 空载 **`0.382 ms`**（P50 `0.379 ms`、P95 `0.396 ms`、P99 `0.419 ms < 0.50 ms` ✅）；
  - `tests/test_v3_pipeline.py` **PASS**（含 `V3.5 M1+M3 / M2+M5` 与 `ModelA_V35_Full ONNX_diff=1.42e-06 flat_h=528`）；`tests/test_pipeline.py` **PASS**（`Pitch=[-10.00, 42.37] deg`、`MaxShots/1s=20`、ONNX `1.94e-07`、MuJoCo `MaxHz=20.0`）；`cmake --build deploy_cpp/build -j4` **PASS**（`rm_rl_aim`）；
  - 归档评估证据：`runs/v3_model_a_v35/demo_suite_v35.json`、`runs/v3_model_a_v35/mujoco_20ep_vs_v33.json`；既有 `v3.4/v3.3/v3.2/v2s2/1175` 原封未改。
- **部署边界**：P1 实机协议保持暂停，未部署、未上实机。

## 0.0 V3.4 候选模型三套评估记录（2026-12-15，尚待用户裁决）

- **配置**：`100% 0.5–5.0m` 云端 L40 4 轮（`12,288` 条/轮，`1,475 万`帧）+ `M1` 45° 低速迟滞（`gain=0.26, sigma=0.055`）+ `M2` 陀螺补偿角速度差分 $\omega_{\text{vis}}$（`flat_h=520`, `in_dim=104`）+ `M3` 40% 回合中途模式突变课程 + `M4` 含 ±4ms 抖动 `p_hit_mc` 校准与严控火控 $\tau=(0.72, d_0=5.0, s=0.05, \tau_{\min}=0.45)$。
- **Stage5 `0.5–5.0 m`（3 seeds × 3 episodes）**：Hit **`92.62%`**（+4.68pp vs v3.3 / +36.44pp vs v2s2）、SpinOnly **`89.54%`**（+5.76pp）、SpinMove **`86.25%`**（+12.95pp）、NonSpHPS **`15.81/s`**（≥14.43 ✅）、MinSpHPS **`5.04/s`**（>3.0 ✅）、AllHPS `11.39/s`、Err `3.58°`（未达原 V3.4 候选 `C-08` `Err <= 3.48°` 子项）。
- **MuJoCo `20 episodes/cell`（`0.8–7.5 m`，配对同种子）**：Hit **`87.37%`**、NonSpHPS **`16.33/s`**、MinSpHPS **`3.20/s`**（>3.0 ✅）、MaxHz **`20.0`**、Pitch **`[-9.6°, +27.2°]`**：
  - 配对 vs `v2s2`（57.45%）：All **`+29.92pp`（t=7.21）**、Spin **`+44.76pp`（t=35.35）**；Static 80-ep **`+9.28pp`（95%下界 `+5.70pp > -1.5pp` ✅）**、4-cell **`+9.92pp`（95%下界 `-1.42pp > -1.5pp` ✅）**；
  - 配对 vs `v3.3`（80.92%）：All **`+6.44pp`（t=3.37）**、Spin **`+12.84pp`（t=6.71）**；训练域内 `<=5.0m` Static（51 回合）**`95.43%` vs `95.52%`（均值 `-0.09pp`，95%下界 `-1.28pp > -1.5pp` ✅）**；域外 `>5.0m` Static（29 回合）`84.40%` vs `87.71%`（`-3.31pp`，导致全段 80-ep Static 主口径下界 `-3.09pp` 未过 `-1.5pp`、4 单元副口径下界 `-2.22pp` 亦未达该边界；未通过非劣性检验不构成已证明显著劣化，待用户按 `C-07` 裁决）。
- **固定种子 C-09 / C-10 / C-11 Demo 复测（`verify/eval_v34_demo_suite.py`，3 seeds `[42, 123, 456]`）**：
  - `C-09`（45° 静止 `3.9m`）：`use_dr=False/True` 跳变 **`0.0 / 0.0` 次**（`<=2` ✅）、Hit **`100.0% / 99.8%`**（vs `v3.3` `96.8% / 88.5%` ✅）；
  - `C-10`（`Static→Spin→Strafe` 模式突变）：`use_dr=True` `SpinTr |w_err|` **`0.47`**（vs `v3.3` `2.85` ✅）、`StrafeTr |w_err|` **`0.16`**（vs `v3.3` `3.99` ✅）、总 Hit **`83.7%`**（vs `v3.3` `71.3%`，**+12.4pp**，切 Strafe 后 `63.9% → 86.2%`）；`use_dr=False` `0.32 / 0.16`，总 Hit **`85.2%`**；
  - `C-11`（`0–5m` 四模式）：`use_dr=True` 总 Hit **`83.6%`**（+3.0pp vs `v3.3` `80.6%`，未达原 V3.4 候选 `+4.0pp` 目标；`SpinStrafe` `55.9% → 69.5%` +13.6pp、`Strafe 88.3%`、`Static 100.0%`）；`use_dr=False` **`83.4%`**（+3.5pp vs `79.9%`）。
- **产物与工程校验**：`runs/v3_model_a_v34/v3_final.onnx`（4.84 MB 单文件，SHA `cbb7bee703cd83bb244fbee01e5ee406390ec689fef26b5ab393092e3172209a`）；ONNX 10 步循环差 **`2.25e-06`**；单线程 CPU ORT 空载 **`0.348 ms`**（P95 `0.371 ms`、P99 `0.425 ms < 0.5 ms` ✅）；`tests/test_v3_pipeline.py` PASS（`omega_vis` `+0.0000/+7.500`、45° 迟滞 `no=1->hyst=0`）；`tests/test_pipeline.py` PASS；`cmake --build deploy_cpp/build -j4` PASS；`v3.3/v3.2/v2s2/1175` 哈希均完好未改。
- **交互演示脚本 X11 组合键修改后自动化工程回归记录（2026-12-15 01:33 CST）**：
  - 对应代码快照：`verify/interactive_demo.py`（SHA `de62648a109d3ab12c305266a335d061513710a901cdda01c8f1ce3bba5fed65`，mtime `2026-12-15 01:28:47`，针对 Linux X11 下 `WASD + Space` 同按场景修改为 `pressed_keys` + 35ms 去抖 `<KeyRelease>`）；
  - `/home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_pipeline.py`：**PASS**（`Pitch=[-10.00, 42.68] deg`、`MaxShots/1s=20`、ONNX `max_abs_diff=2.98e-07`、MuJoCo `Pitch=[-5.2, 2.7] deg`、`MaxHz=20.0`）；
  - `/home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_v3_pipeline.py`：**PASS**（`ModelA_V34_Full ONNX_diff=7.75e-07 flat_h=520`、`omega_vis=+0.0000/+7.500`、`45deg_hyst no=1->hyst=0`）；
  - `cmake --build deploy_cpp/build -j4`：**PASS**（`[100%] Built target rm_rl_aim`）；
  - **覆盖边界说明**：上述自动化工程回归不覆盖真实 Linux X11 图形界面下 `WASD + Space` 同时长按的端到端交互复现，该交互现象是否已消失尚待用户实机 X11 GUI 复测确认；
  - 独立归档 V3.4 演示日志（录制于脚本修改前 `01:24:46`）：`runs/demo_logs/archive/session_2026-12-15_012446_v34_0_5m.jsonl`（SHA `1ffa40353297679e0964330bf143788fd0206f6c71be08f67dc7d5f234bd477c`，`9,728` 行，`698/840 = 83.1%`，关联模型 `runs/v3_model_a_v34/v3_final.onnx`）。
- **部署边界**：P1 实机协议保持暂停，未部署、未上实机。

## 0. 现行锁定基线验收：V3 Model A v3.3（2026-12-14，ADR-019）

- **Stage5 `0.5–5.0 m`（3 seeds × 3 episodes，自适应 $\tau=(0.68, 4.2, 0.120, 0.24)$）**：Hit **87.94%**（+4.19pp vs v3.2 / +31.76pp vs v2s2）、SpinOnly **83.78%**（+10.98pp）、SpinMove **73.30%**（+4.46pp）、NonSpHPS **16.07/s**（≥14.43 ✅）、MinSpHPS **6.15/s**（>3.0 ✅）、AllHPS **12.02/s**、Err **3.48°**（-0.60°）。
- **Stage5 `5.0–8.0 m` 远距（3 seeds × 2 episodes）**：Hit **70.77%**、AllHPS **9.91/s**、NonSpHPS **14.15/s**、SpinOnly **57.07%**、SpinMove **52.51%**、MinSpHPS **4.53/s**、Err **1.18°**。
- **MuJoCo `20 episodes/cell`（`0.8–7.5 m`，配对同种子）**：Hit **80.92%**、NonSpHPS **16.80/s**、MinSpHPS **5.83/s**（>3.0 ✅）、MaxHz **20.0**、Pitch **`[-9.5°, +29.8°]`**：
  - 配对 vs `v3.2`（78.76%）：All **+2.16pp（t=1.50）**；Static 80-ep 主口径 **+7.50pp（95% 下界 `+3.82pp > -1.5pp` ✅）**；Static 4-cell 副口径 **+3.76pp（95% 下界 `-0.35pp > -1.5pp` ✅）**；
  - 配对 vs `v2s2`（57.45%）：All **+23.48pp（t=8.52）**、Spin **+31.92pp（t=17.50）**；Static 80-ep 主口径 **+10.54pp（95% 下界 `+7.01pp > -1.5pp` ✅）**；Static 4-cell 副口径 **+10.72pp（95% 下界 `-1.05pp > -1.5pp` ✅）**。
- **固定种子 C-13 Demo 复测（`verify/eval_demo_replay.py`，3 seeds `[42, 123, 456]`）**：
  - `use_dr=True`：`Static_4.5m` 100.0%（19.77 HPS）、`Spin_4.5m_7.5rad` **70.1%**（7.98 HPS，`|w_err|=0.27` vs v3.2 `55.8% / 0.50`）、`Strafe_SharpTurns` 59.5%（11.15 HPS，`revP90=0.91°` vs v3.2 `1.86°`，`biasY=-0.04°`）、`SpinStrafe_5_8m` **141.3 发 / 2.28 HPS**（vs v3.2 `13.7 发 / 0.22 HPS`）；
  - `use_dr=False`：`Static_4.5m` 100.0%、`Spin_4.5m_7.5rad` 64.5%（`|w_err|=0.23` vs v3.2 `55.1% / 0.49`）、`Strafe_SharpTurns` 57.4%（`revP90=1.23°` vs v3.2 `1.50°`）、`SpinStrafe_5_8m` **133.7 发 / 2.13 HPS**（vs v3.2 `9.7 发 / 0.18 HPS`）。
- **产物与工程校验**：`runs/v3_model_a_v33/v3_final.onnx`（4.83 MB 单文件，SHA `4637a14007a15f2fdbb51b32db73f8bebdbf4f713c7b3fc4935192e74098943c`）；ONNX 10 步循环 parity **`1.94e-06`**；单线程 CPU ORT 空载 **`0.344 ms`**（P95 `0.373 ms`、P99 `0.395 ms`）；`tests/test_v3_pipeline.py` PASS（含陀螺补偿 `vis_diff` 误差 `0.0000 m/s`）；`tests/test_pipeline.py` PASS；`cmake --build deploy_cpp/build -j4` PASS。
- **部署边界**：P1 实机协议保持暂停，未部署、未上实机；`v3.2`、`v2s2` 与 `1175` fallback 原封保留。
- **交互演示脚本 `0.8–5.0m` 区间调整后回归记录（2026-12-14 22:53 CST）**：
  - 对应代码快照：`verify/interactive_demo.py`（SHA `7b728c44ff416d7a1b50da9898ee891274514dff776415cf4bd4f04cc6ffb2f7`）、`verify/eval_demo_replay.py`（SHA `0e45d3803b6ba8d6a0cc465e975eb52b97cc4e6d46547b2c618f5695516395ee`）；
  - `/home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_pipeline.py`：**PASS**（`Pitch=[-10.00, 42.88] deg`、`MaxShots/1s=20`、ONNX `max_abs_diff=2.98e-07`、MuJoCo `Pitch=[-5.6, 4.4] deg`、`MaxHz=20.0`）；
  - `cmake --build deploy_cpp/build -j4`：**PASS**（`[100%] Built target rm_rl_aim`）；
  - 独立归档演示日志：`runs/demo_logs/archive/session_2026-12-14_211348_v33_0_5m.jsonl`（SHA `2288b5b0dff45dc68fa535d6fe0904da7bc4e888efa631cda41b5e69b19079cf`，关联模型 `runs/v3_model_a_v33/v3_final.onnx`）。

## 0.1 上一代锁定基线验收（归档）：V3 Model A v3.2（2026-12-14，ADR-018）

- **Stage5 0.5–5.0 m（3 seeds × 3 episodes，$\tau=0.50$）**：Hit **83.75%**（+27.57pp vs v2s2）、SpinOnly **72.80%**、SpinMove **68.84%**、NonSpHPS **15.02/s**（≥14.43 ✅）、MinSpHPS **4.50/s**（>3.0 ✅）、AllHPS 10.61/s、Err 4.08°。（完整帕累托：$\tau=0.40$ 77.45%/11.32 HPS；$\tau=0.60$ 88.90%/SpinMove 78.36%/MinSpHPS 3.22。）
- **MuJoCo 20 episodes/cell（`0.8–7.5 m`，配对同种子 vs `v2s2`）**：**78.76%** vs v2s2 **57.45%**（**+21.32pp，16 单元配对 t = 6.53**）；Spin/SpinMove 8 单元 **+31.86pp（t = 22.32）**；MinSpHPS **3.07/s**（>3.0 ✅）；MaxHz **20.0**、Pitch **`[-9.55°, +29.21°]`**。
- **MuJoCo Static 单侧非劣检验（$\delta_{\text{NI}} = 1.5\text{pp}$）**：全段 80 配对回合均值 **+3.03pp**（SE=2.68pp，单侧 95% 下界 **`-1.42pp > -1.5pp`** ✅）；`≤5m` 51 配对回合均值 **+8.53pp**（t=+3.67，单侧 95% 下界 **`+4.66pp`** ✅，4/4 静态单元全胜）。
- **产物与工程校验**：`runs/v3_model_a_v32/v3_final.onnx`（4.9 MB 单文件，SHA `5055786bfe3b5c46116c8c42e54612c610da404df016c314701a7879e693ffaa`）；ONNX 10 步循环 parity `5.10e-06`；单线程 CPU ORT `0.386 ms`；`tests/test_v3_pipeline.py` PASS；`tests/test_pipeline.py` PASS；`cmake --build deploy_cpp/build -j4` PASS（已支持动态 `h_dim`）。
- **部署边界**：P1 实机协议保持暂停，未部署、未上实机；`v2s2` 与 `1175` fallback 原封保留。

## 0.2 早期基线验收（归档）：v2s2（2026-12-14）

- Stage5 0.5–5m 3 seeds × 3 episodes：Hit **56.18%**、SpinOnly 43.31%、SpinMove 35.33%、HPS 11.08、Err 3.77°。
- MuJoCo 20 episodes/cell：**57.44%** vs 1175 **54.84%**（+2.60pp，16 单元配对 t=4.33）；静态子集 +0.23pp（t=0.51，未检出显著差异；原标“非劣”，未拒绝零假设不构成正式非劣性证明）。
- 产物：`runs/l40s_v8_exp013/lead_head_v2s2.onnx`（78 维，SHA `d4b5f60e…`）；1175 fallback `runs/l40s_v8_exp006/1175_top3pad.onnx`。
- ONNX parity：`max_abs_diff=1.07e-06`；C++ build PASS；`tests/test_pipeline.py` PASS。
- EXP-014b actor_head 微调失败（56.8→55.5→54.9→49.0%），已停止；不启动真长训练。
- 未部署、未上实机；1175 仅 fallback。

---

## 1. `v7`（60 维双板 Top-2 + 全仓 6 项 Bug 修复）本地全量验收（2026-12-11 21:11）

- **全量管道单测**（`/home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_pipeline.py`）：
  - `[PASS] Invariants OK | Pitch=[-10.00, 42.73] deg | MaxShots/1s=20 (<=20Hz) | v_std=0.291`
  - `[ONNX] Exported & verified | max_abs_diff=2.09e-07`
  - `[PASS] Smoke PPO + ONNX + MuJoCo Sim2Sim OK | EstRMSE=0.514 | MuJoCo Pitch=[-4.4,1.8] deg | MaxHz=20.0`
  - 结果：**ALL PYTHON + GPU + ONNX + MUJOCO TESTS PASSED**。
- **双板 Top-2 几何专项断言**：
  - `0°` 正面：`obs.shape == (2, 60)`，`valid1 = 1, valid2 = 0`，槽 2 `[18:35]` 全零；
  - `45°` 斜面：`valid1 = 1, valid2 = 1`，两槽为不同相邻装甲板（`plates 2 & 1`）→ **PASS**。
- **`est_target` 同帧对齐消融**（修复前 vs 修复后同 2-iter 冒烟测试）：`EstRMSE` 由 `0.491 → 0.398`。
- **2026-12-12 11:25 回归**：完成 eval 选模 / Stage5 加权 / `best_score` 恢复改造后重跑 `tests/test_pipeline.py`，`ALL PYTHON + GPU + ONNX + MUJOCO TESTS PASSED`（`MaxShots/1s=20`、ONNX `2.09e-07`、MuJoCo `MaxHz=20.0`）。

---

## 2. 双算 `fire_delay` 根治验证 — 上帝视角 Oracle 对照实测（2026-12-11 20:56）

在 `InteractivePlayground`（20 Hz 强制连发，真实 3D 空气阻力弹丸 + 35ms 机械延迟 + 0.14° 散布 + 24~25 m/s 随机弹速）中对比修复前后：

| 测试工况 | 修复前（双算 `fire_delay`） | 修复后（`zero_fd` 瞬时领先） | 变化 |
| --- | --- | --- | --- |
| `Static 3.5m` | `97.0%` (`19.4 HPS`) | **`97.0%` (`19.4 HPS`)** | 持平 |
| **`Strafe 6.0m @ 2.4m/s`** | `29.0%` (`5.8 HPS`) | **`66.0%` (`13.2 HPS`)** | **`+37.0%`（翻倍！）** |
| `Spin 8.0 rad/s @ 3.5m` | `72.0%` (`14.4 HPS`) | **`76.0%` (`15.2 HPS`)** | `+4.0%` |
| `Spin 8 + Strafe 2.0 @ 4.0m` | `70.0%` (`14.0 HPS`) | `67.0%` (`13.4 HPS`) | 持平 |
| **`Demo AI=2`（随机急刹变向）** | `37.0%` (`7.4 HPS`) | **`52.0%` (`10.4 HPS`)** | **`+15.0%`** |
| `Demo AI=3`（变速陀螺+横移） | `39.0%` (`7.8 HPS`) | **`42.0%` (`8.4 HPS`)** | `+3.0%` |

---

## 3. 历史版本演进横向实测对比（`v3 → v4 → v5 → v6`）

### 3.1 云端 L40 `Stage5_Full16_FullDR` 终极阶段训练指标
| 版本 | 并发 / 速度 | `Stage 5 Err` | `Stage 5 Hit`（带训练噪） | `Stage 5 HPS` | 备注 |
| --- | --- | --- | --- | --- | --- |
| `l40s_v3` | 8192 / `55k FPS` | `3.77° ~ 4.34°` | `71% ~ 76%` | `6.0 ~ 7.7 /s` | 爱憋枪，动靶滞后大 |
| `l40s_v4` | 32768 / `239k FPS` | `~3.2°` | `71% ~ 76%` | `9.8 ~ 10.1 /s` | 小陀螺大幅改善，复合动仍滞后 |
| `l40s_v5` | 32768 / `310k FPS` | `2.57° ~ 3.02°` | `66.4% ~ 68.4%` | `9.1 ~ 9.9 /s` | 软 PD 缺前馈导致 6m 横移失速 |
| `l40s_v6` (Iter 900) | 32768 / `231k FPS` | **`1.97°`** | **`75.5%`** (带 `0.35` 噪) | **`9.8 /s`** | 首次压进 2°；待用 `v7` 消除 >5.5m 憋枪与双算延迟 |

### 3.2 `6.0m @ 2.4m/s` 纯匀速横移杀手测试（本地 `InteractivePlayground`）
| 版本 | 瞄准误差 `Err` | 平均滞后 `MeanIdDyaw` | RL 自主开火 | 强制连发 (`G`) |
| --- | --- | --- | --- | --- |
| `l40s_v3` | `4.91°` | `+4.90°` | `0/6 (0%)` | — |
| `l40s_v4` | `4.16°` | `+4.15°` | `0/8 (0%)` | — |
| `l40s_v5` | `3.41°` | `+3.41°` | `0/7 (0%)` | — |
| `l40s_v6` (Iter 900) | **`0.63° ~ 0.68°`** | 滞后清零 | `0/0`（被 `miss_pen=6.2` 憋死） | `35/100 (7.0 HPS)`（含双算 `fire_delay`） |

### 3.3 用户亲测 `interactive_demo` 黑匣子日志对比（`AI Mode 2` 随机横移）
- **`l40s_v5`（2026-12-11 18:56，24.76s）**：`IdealErr = 2.18° (max 7.34°)`，`Hit = 25.3% (21/83)`，`RL_fire = 13.9%`。回归揭露 `act_yaw ≈ +0.113*est_lead + 5.993*g_vel + 0.115*cur_plate`。
- **`l40s_v6` RL 门控（2026-12-11 20:47，27.04s）**：`IdealErr = 0.95° (p50 0.78°)`，`Hit = 62.5% (55/88)`；但 `>5.5m` 456 帧死锁圆心（`0.36°`）却 `0.0%` 开火。
- **`l40s_v6` 强制连发 `G`（2026-12-11 20:51，17.90s）**：`IdealErr = 0.93° (p50 0.71°)`，`Hit = 39.5% (122/309)`；反查出双算 `fire_delay`（与旧 Oracle 仅 `37%` 吻合）。

---

## 4. `v7` 云端训练完成与本地验收（2026-12-12 01:15）

### 4.1 云端训练结果
- 01:07 完成 1100 轮（续训 390 轮，2076 s），Stage1→2→3→4→5 全部晋级。
- `best_policy.pt` = **Iter 1060 / Stage5**：聚合训练指标 `Hit 60.6% / HPS 12.01 / Err 1.87°`；最终 Iter 1100 为 `Hit 54.6% / HPS 10.8 / Err 2.25°`。
- `actor_policy.onnx` 来自 Iter 1060，导出校验 `max_abs_diff=3.58e-07`；`best_policy.pt` / `ckpt_01100.pt` / `train.log` / `metrics.jsonl` 已拉回本地，SHA256 与远端一致。

### 4.2 MuJoCo Sim2Sim 4×4（4 episodes/cell，ONNX 确定性）
| Ego × Target | HitRate | HPS | SPS | MaxHz | Err(deg) | PitchRange(deg) |
| --- | --- | --- | --- | --- | --- | --- |
| Static × Static | 52.9% | 10.6 | 20.0 | 20.0 | 1.51 | [-4.9, +5.1] |
| Static × Spin | 27.6% | 5.5 | 19.9 | 20.0 | 5.34 | [-8.5, +1.6] |
| Static × Move | 51.7% | 10.2 | 19.7 | 20.0 | 1.23 | [-7.9, +0.6] |
| Static × Spin+Move | 31.2% | 6.2 | 20.0 | 20.0 | 2.46 | [-8.5, +4.3] |
| Spin × Static | 82.5% | 16.5 | 20.0 | 20.0 | 0.65 | [-2.2, +5.9] |
| Spin × Spin | 45.0% | 8.9 | 19.8 | 20.0 | 4.97 | [-9.4, +23.0] |
| Spin × Move | 61.7% | 12.3 | 20.0 | 20.0 | 1.18 | [-9.5, +3.2] |
| Spin × Spin+Move | 22.6% | 4.4 | 19.6 | 20.0 | 2.37 | [-9.5, +3.5] |
| Move × Static | 39.2% | 7.8 | 19.8 | 20.0 | 1.44 | [-6.7, +3.7] |
| Move × Spin | 21.9% | 4.3 | 19.8 | 20.0 | 2.16 | [-3.9, +5.5] |
| Move × Move | 35.6% | 6.9 | 19.4 | 20.0 | 2.16 | [-2.6, +10.3] |
| Move × Spin+Move | 29.6% | 5.9 | 20.0 | 20.0 | 2.35 | [-8.1, +7.6] |
| Spin+Move × Static | 44.2% | 8.8 | 20.0 | 20.0 | 7.88 | [-9.5, +2.6] |
| Spin+Move × Spin | 28.5% | 5.6 | 19.6 | 20.0 | 1.69 | [-5.7, +1.0] |
| Spin+Move × Move | 29.5% | 5.6 | 18.9 | 20.0 | 1.25 | [-3.3, +6.2] |
| Spin+Move × Spin+Move | 19.4% | 3.8 | 19.8 | 20.0 | 3.45 | [-8.2, +4.2] |

- 汇总：平均 `Hit 38.9% / HPS 7.7 / Err 2.63°`；`MaxHz` 全部 `20.0`，俯仰范围合规。
- 静态单元 `E0T0 = 52.9%`；Spin 目标单元 `19.4%~45.0%`，`E0T1` 误差 `5.34°`。

### 4.3 训练环境 deterministic 16 工况对照（16 并发 × 3s/工况，ONNX）
| Ego × Target | HitRate | HPS | SPS | Err(deg) |
| --- | --- | --- | --- | --- |
| Static × Static | 60.2% | 11.6 | 19.3 | 1.32 |
| Static × Spin | 25.7% | 5.1 | 19.8 | 4.10 |
| Static × Move | 43.2% | 8.4 | 19.3 | 1.77 |
| Static × Spin+Move | 26.3% | 5.1 | 19.5 | 3.40 |
| Spin × Static | 58.8% | 11.5 | 19.5 | 1.73 |
| Spin × Spin | 29.6% | 5.9 | 19.9 | 5.15 |
| Spin × Move | 38.7% | 7.5 | 19.2 | 2.24 |
| Spin × Spin+Move | 22.5% | 4.4 | 19.6 | 4.45 |
| Move × Static | 61.4% | 12.1 | 19.7 | 4.52 |
| Move × Spin | 28.5% | 5.6 | 19.8 | 4.15 |
| Move × Move | 36.7% | 7.2 | 19.6 | 4.23 |
| Move × Spin+Move | 23.4% | 4.6 | 19.7 | 3.34 |
| Spin+Move × Static | 46.8% | 8.6 | 18.4 | 10.74 |
| Spin+Move × Spin | 20.8% | 4.1 | 19.8 | 5.72 |
| Spin+Move × Move | 35.0% | 6.9 | 19.8 | 1.94 |
| Spin+Move × Spin+Move | 26.3% | 5.2 | 19.8 | 3.97 |

- 汇总：`Hit 36.4% / SpinHit 25.4% / HPS 7.1 / SPS 19.6 / Err 3.92° / score 43.70`；静态四个单元 `46.8%~61.4%`，Spin 目标单元 `20.8%~29.6%`。
- 同口径 `.pt` 1060：`Hit 34.0% / SpinHit 26.1% / HPS 6.7 / Err 4.10° / score 39.82`；`ckpt_01100`：`34.3% / 29.0% / 6.8 / 3.82° / 43.27`。差异在环境 RNG 噪声内，1100 的 Spin 略好，选它作为精调起点。
- **更正**：此前 1 环境 × 6s 的静态 `92.5%` 是单局偶然值；16 并发评估静态约 `56%~60%`，与 MuJoCo `52.9%` 一致，**没有证据表明存在大的 Sim2Sim 静态迁移差**，主要问题是模型整体（含静态）偏弱。

### 4.4 验收结论
- **不通过**：确定性 16 工况 `Hit ~36% / SpinHit ~25% / Err ~4°`，远低于部署要求；当前 checkpoint 禁止进入实机。
- 训练聚合 `Hit 60.6%` 受 25% 早期阶段 replay 与随机探索抬升，不能作为验收口径；必须用 `verify/eval_deterministic.py` 的确定性 16 工况评估。
- 已实施：`train/eval_deterministic.py`（训练内每 25 轮评估选模）、`verify/eval_deterministic.py`（离线验收）、Stage5 硬工况加权、`best_score` 续训恢复；`tests/test_pipeline.py` 已通过。待云端开机后从 `ckpt_01100.pt` 跑 500 轮精调。
- 6m 横移 + `Spin 8 + Strafe 2.0` 与 interactive demo 暂缓，待精调达标后再测。

---

## 5. `l40s_v7` Stage5 精调结果（2026-12-12 12:53）

### 5.1 训练
- 从 `ckpt_01100.pt` 续 500 轮（总 1600），耗时 4108 s；`best_policy.pt` = **Iter 1150 / score 62.33**（单次 eval）。
- 最终 Iter 1600 聚合训练指标：`Hit 54.3% / HPS 10.8 / Err 2.06° / KL 0.0073`。
- 旧 1060 best 已备份为 `best_policy_iter1060.pt` / `actor_policy_iter1060.onnx`。

### 5.2 稳健 16 工况复测（16 并发 × 2 局/工况，`.pt`）
| Checkpoint | Hit | SpinHit | HPS | Err(deg) | score |
| --- | --- | --- | --- | --- | --- |
| **Iter 1150 (best)** | **42.3%** | **31.3%** | **8.4** | **3.53** | **57.05** |
| Iter 1200 | 37.6% | 28.4% | 7.4 | 4.43 | 44.50 |
| Iter 1400 | 37.5% | 28.5% | 7.3 | 3.94 | 46.65 |
| Iter 1600 | 35.0% | 26.8% | 6.9 | 3.95 | 42.45 |

1150 在稳健复测中仍是最优，确认单次 eval 的 62.33 不是纯噪声；但后续 checkpoint 没有继续提升。

### 5.3 ONNX 一致性
- `actor_policy.onnx`（来自 1150）16 并发 × 2 局：`Hit 43.3% / SpinHit 31.2% / HPS 8.6 / Err 4.51° / score 53.43`，与 `.pt` 在 RNG 噪声内一致。

### 5.4 当前 1150 的 16 工况分布（`.pt`，2 局）
- 静态目标：`E0T0 68.9% / E1T0 65.7% / E2T0 49.6% / E3T0 60.7%`；
- Spin 目标：`38.1% / 34.7% / 30.6% / 27.8%`；
- Spin+Move：`32.1% / 33.5% / 25.7% / 27.5%`；
- 最差误差：`E0T3 9.54°`、`E3T1 7.00°`。

### 5.5 MuJoCo Sim2Sim 4×4（4 局/工况，ONNX 1150）
| Ego × Target | HitRate | HPS | SPS | MaxHz | Err(deg) | PitchRange(deg) |
| --- | --- | --- | --- | --- | --- | --- |
| Static × Static | 87.5% | 17.5 | 20.0 | 20.0 | 0.53 | [-4.9, +4.7] |
| Static × Spin | 22.3% | 4.4 | 19.8 | 20.0 | 5.07 | [-8.5, +1.4] |
| Static × Move | 68.6% | 13.7 | 19.9 | 20.0 | 0.84 | [-7.9, +0.6] |
| Static × Spin+Move | 34.6% | 6.9 | 20.0 | 20.0 | 2.17 | [-8.6, +4.2] |
| Spin × Static | 89.6% | 17.9 | 20.0 | 20.0 | 0.41 | [-2.2, +5.8] |
| Spin × Spin | 62.5% | 12.5 | 20.0 | 20.0 | 3.99 | [-9.4, +22.1] |
| Spin × Move | 60.0% | 12.0 | 20.0 | 20.0 | 0.89 | [-9.5, +3.1] |
| Spin × Spin+Move | 25.3% | 4.9 | 19.4 | 20.0 | 2.27 | [-9.5, +3.5] |
| Move × Static | 52.5% | 10.5 | 20.0 | 20.0 | 1.03 | [-6.7, +3.2] |
| Move × Spin | 24.3% | 4.8 | 19.9 | 20.0 | 1.82 | [-3.9, +5.4] |
| Move × Move | 52.9% | 10.6 | 20.0 | 20.0 | 1.67 | [-2.6, +10.2] |
| Move × Spin+Move | 32.5% | 6.5 | 20.0 | 20.0 | 2.01 | [-7.9, +7.8] |
| Spin+Move × Static | 65.4% | 13.1 | 20.0 | 20.0 | 4.34 | [-9.5, +2.3] |
| Spin+Move × Spin | 30.1% | 6.0 | 19.9 | 20.0 | 1.57 | [-5.7, +0.5] |
| Spin+Move × Move | 50.8% | 10.2 | 20.0 | 20.0 | 0.98 | [-3.3, +6.1] |
| Spin+Move × Spin+Move | 23.8% | 4.8 | 19.9 | 20.0 | 3.05 | [-8.2, +4.2] |

- 汇总：平均 `Hit 48.9% / HPS 9.8 / Err 2.04°`；`MaxHz=20.0` 全部合规、俯仰限位正常；
- 静态-static 从旧模型的 `52.9%` 提升到 **`87.5%`**，`Spin × Static` 达 `89.6%`；
- 短板仍是 `Static × Spin 22.3%`、`Spin+Move × Spin+Move 23.8%`、`Move × Spin 24.3%`、`Spin × Spin+Move 25.3%`。

### 5.6 结论
- 精调把稳健训练环境 `Hit` 从旧 1060 的 `36.4%` 提到 `42.3%`、`SpinHit 25.4% → 31.3%`；MuJoCo 平均 `Hit 38.9% → 48.9%`，静态-static `52.9% → 87.5%`，方向正确；
- 但静态-static 仍低于 `>=95%`，Spin+Move 仅 `23.8%~34.6%`，远未达到部署要求；当前 1150 仍禁止上实机；
- 历史记录，不再作为当前下一步；当前最终方案见 §0 v2s2。

---

## 6. 正面优先选板修复（ADR-012，2026-12-12 13:45）

### 6.1 诊断证据（用户 Demo 黑匣子）
- 30.26s Spin 会话：`vis_plate`（中心最近）≠ `ideal_plate`（弹道最优）**2405/3026 = 79.5%** 帧；命中 106/224 = 47.3%；HIT 板分布 3:41、1:36、0:16、2:13；`cur_plate_dpitch` 均值 **-2.81°**。
- 15s Strafe 会话：不一致仅 **107/1500 = 7.1%**；命中 208/300 = 69.3%；`cur_plate_dpitch` 均值 -1.94°。
- 结论：Spin 下“离图像中心最近”的 slot 1 频繁不是最优板，模型在两块板之间跳变；Strafe 下两板顺序稳定，命中率明显更高。
- HIT 的 `v_cm` 在 Spin 下均值 `+2.18cm`（相对命中板向上），Strafe 下 `+0.51cm`；用户看到的“打低”主要是选错板后的脱靶/落地，而不是简单俯仰符号反了。

### 6.2 修改
- `sim/virtual_vision.py`：Top-2 由 `dist_center_sq` 改为 `-cos_inc + 1e-8 * dist_center_sq`，正面性优先、中心距离仅 tie-break。
- `verify/sim2sim_mujoco.py`：同步改为 `(-cos_inc, d2)` 排序。
- `deploy_cpp/include/types.hpp` / `src/main.cpp`、`real/HANDOFF.md`、`real/DECISIONS.md`、`RL_AutoAim_Design_Doc.md` V1.8 同步更新；新增 ADR-012。
- 新排序与弹道最优板一致率：总体 **69.6%**、Spin 目标 **50.2%**、非 Spin **93.9%**（中心排序 Spin 约 20.5%）。

### 6.3 回归
- `tests/test_pipeline.py`：**ALL PYTHON + GPU + ONNX + MUJOCO TESTS PASSED**（MaxShots/1s=20、ONNX `2.01e-07`、MuJoCo `MaxHz=20.0`）。

### 6.4 重训
- 中心排序 1150 已备份：`best_policy_center1150.pt` / `actor_policy_center1150.onnx`。
- 重置 `best_score` / `best_eval_score` 后从 1150 续 800 轮（tmux `rl_aim_platefix`，`--eval_interval 25`）。
- 新排序 baseline：`Hit 43.5% / SpinHit 31.3% / HPS 8.6 / Err 3.64° / score 58.10`；只有后续 eval 超过 58.10 才会覆盖 `best_policy.pt`。
- 重训 best = **Iter 1175 / score 64.42**；本地 2 局复测：`.pt` `Hit 46.8% / SpinHit 30.5% / HPS 9.2 / Err 3.90° / score 61.03`，ONNX `45.7% / 31.0% / 9.0 / 4.13° / score 58.58`；中心排序 1150 在新排序口径下为 `42.6% / 30.8% / 8.4 / 3.64° / score 56.57`。

### 6.5 MuJoCo 4×4（4 局/工况，platefix 1175 ONNX）
| Ego × Target | HitRate | HPS | SPS | MaxHz | Err(deg) | PitchRange(deg) |
| --- | --- | --- | --- | --- | --- | --- |
| Static × Static | 93.8% | 18.8 | 20.0 | 20.0 | 0.40 | [-4.9, +4.6] |
| Static × Spin | 33.2% | 6.6 | 19.8 | 20.0 | 4.84 | [-8.6, +1.4] |
| Static × Move | 78.3% | 15.7 | 20.0 | 20.0 | 0.70 | [-7.0, +0.7] |
| Static × Spin+Move | 35.0% | 7.0 | 20.0 | 20.0 | 2.05 | [-8.0, +3.9] |
| Spin × Static | 95.0% | 19.0 | 20.0 | 20.0 | 0.30 | [-2.2, +5.8] |
| Spin × Spin | 59.6% | 11.9 | 20.0 | 20.0 | 3.93 | [-9.2, +16.4] |
| Spin × Move | 70.4% | 14.1 | 20.0 | 20.0 | 0.70 | [-9.5, +3.1] |
| Spin × Spin+Move | 29.2% | 5.5 | 18.8 | 20.0 | 2.07 | [-9.5, +3.8] |
| Move × Static | 70.0% | 14.0 | 20.0 | 20.0 | 0.88 | [-6.7, +3.2] |
| Move × Spin | 26.4% | 5.2 | 19.9 | 20.0 | 1.67 | [-3.9, +5.6] |
| Move × Move | 56.2% | 11.2 | 20.0 | 20.0 | 1.60 | [-2.6, +10.1] |
| Move × Spin+Move | 40.4% | 8.1 | 20.0 | 20.0 | 1.83 | [-5.9, +7.9] |
| Spin+Move × Static | 71.2% | 14.2 | 20.0 | 20.0 | 6.18 | [-9.5, +2.4] |
| Spin+Move × Spin | 30.1% | 6.0 | 19.9 | 20.0 | 1.61 | [-5.7, +0.8] |
| Spin+Move × Move | 60.0% | 12.0 | 20.0 | 20.0 | 0.97 | [-3.3, +5.8] |
| Spin+Move × Spin+Move | 18.8% | 3.8 | 20.0 | 20.0 | 2.96 | [-6.5, +3.9] |

- 汇总：平均 `Hit 54.2% / HPS 10.8 / Err 2.04°`；`MaxHz=20.0` 全部合规、俯仰限位正常。
- 对比中心排序 1150：平均 `Hit 48.9% → 54.2%`、`HPS 9.8 → 10.8`；`Static×Static 87.5% → 93.8%`、`Static×Spin 22.3% → 33.2%`、`Move×Static 52.5% → 70.0%`。
- 仍然最差：`Spin+Move×Spin+Move 18.8%`、`Move×Spin 26.4%`、`Spin×Spin+Move 29.2%`、`Spin+Move×Spin 30.1%`。

### 6.6 结论
- 正面优先 + 1175 重训把 MuJoCo 平均 Hit 从 48.9% 提到 **54.2%**，Static×Static 接近验收线（93.8%），方向正确；
- 但 `Spin+Move×Spin+Move` 反而略降（23.8% → 18.8%），Spin 系仍是主要短板；当前 1175 仍**不能部署**；
- 历史建议，不再执行；当前最终方案见 §0 v2s2。

---

## 7. 正面优先 800 轮续训收尾（2026-12-12 15:28）

### 7.1 训练完成
- 从中心排序 1150 续 800 轮（总 Iter 1950）；`15:28:33` 正常结束，耗时 `6656.4 s`，`[Done] Finished 800 iters`。
- best 仍为 **Iter 1175 / score 64.42**；`[Done] Exporting best_policy.pt -> ONNX`（`max_abs_diff=3.58e-07`），当前 `actor_policy.onnx` 即 1175 版。
- 最终 Iter 1950 聚合训练指标：`Hit 56.8% / HPS 11.2 / SPS 19.6 / Err 2.13° / KL 0.0089`。

### 7.2 Iter 1175 之后的确定性 eval（节选，全部 31 次见 `train_platefix.log`）
| Iter | Hit | SpinHit | HPS | Err(deg) | score |
| --- | --- | --- | --- | --- | --- |
| 1150 baseline | 43.5% | 31.3% | 8.6 | 3.64 | 58.10 |
| **1175 (best)** | **47.3%** | **32.1%** | **9.3** | **3.52** | **64.42** |
| 1200 | 43.3% | 30.4% | 8.6 | 3.59 | 57.68 |
| 1275 | 40.7% | 29.1% | 8.0 | 2.94 | 56.55 |
| 1850 | 39.1% | 28.2% | 7.6 | 3.21 | 52.33 |
| 1925 | 34.0% | 26.1% | 6.5 | 3.72 | 41.34 |
| 1950 | 32.0% | 25.6% | 6.2 | 4.77 | 33.36 |

- Iter 1200~1950 共 31 次 eval，无一次超过 1175 的 64.42；最高为 1200 的 57.68，也低于 1150 baseline 58.10。
- 最终 Iter 1950 聚合 `Hit 56.8%` 与同轮确定性 eval `Hit 32.0%` 差距明显，再次证明聚合训练指标（含 25% 早期 stage replay + 随机探索）不能作为验收口径。

### 7.3 资产核对
- 远端 `best_policy.pt` SHA256 `19085ff246ef5673deb16fe5f42e055394ba5d8fe599f0740761e0145c972400` = 本地 `best_policy_platefix1175.pt`。
- 远端 `actor_policy.onnx` SHA256 `44738d37eaed0cb9a6f613cddb1fbc89dfb3f2f64403307d9c91a6b96963dc44` = 本地 `actor_policy_platefix1175.onnx`。
- `train_platefix.log`（691 行，SHA256 `d46d1dc1…`）与 `metrics.jsonl`（2501 行，SHA256 `a77dd1f2…`）已拉回本地 `train_platefix.log` / `metrics_platefix.jsonl`，与远端一致。
- `ckpt_01950.pt` 已拉回本地（已退化，不采用）。

### 7.4 结论
- 800 轮续训在 1175 之后持续退化，最终权重不替换 1175；**禁止从 1950 继续续训**。
- 下一轮不再“从 1175 盲加 PPO 轮数”；按 ADR-013 进入 **Belief-state POMDP B0**；1175 仅作 fallback。当前 1175 仍禁止部署。

---

## 8. Demo/选板覆盖诊断 → Belief-state POMDP 立项（2026-12-12 16:00）

### 8.1 用户 Demo 黑匣子（`runs/demo_logs/session_latest.jsonl`，model=platefix_final）
- 73.52 s、7352 帧、1004 发、423 中，整体 `42.1%`；
- 分模式（**F P0 修正后，逐帧增量**）：Static（ai=0）`88.6%`、Spin（ai=1）`41.2%`、Strafe（ai=2）`36.8%`；旧表 `56.2/41.9/37.8%` 因跨不连续片段取首末差而作废，详见 `audit/post_f_pending/AUDIT_REPORT_v0.3.md`；
- `vis_plate != ideal_plate`：总体 `2356/7352 = 32.0%`，Spin **99.9%**，Strafe 5.5%；
- HIT `v_cm` 均值 **+1.83cm（偏高）**，PLANE_PASS **+4.48cm（偏高）**，`MISS_EXPIRE` 581（57.9%）；
- `cur_plate_dpitch` 均值 **-2.89°**，`ideal_dpitch` 均值 -0.24°；
- 73.5s 跨 4 个 AI 模式（0/1/2/3），切模式未 reset GRU；训练/eval 是 3~6s 单模式，评估分布不一致。

### 8.2 候选板覆盖（训练环境 Stage5，正面优先 Top-2）
- 弹道最优板在 slot1：总体 **69.9%**、Spin **50.6%**；
- 弹道最优板在 Top-2：总体 **83.4%**、Spin **72.8%**；
- 即 Spin 下约 **27.2%** 的帧最优板不在 Top-2，单靠“选 slot1/slot2”无法解决。

### 8.3 结论
- 当前 v7 是“隐式 belief policy”：有 `EstimatorHead`/GRU，但没有显式多步 belief、选板头、遮挡/换板增广；Top-2 覆盖和远距精度是**观察到的瓶颈**（不是已证明的唯一根因）；
- 正面优先（ADR-012）改善了排序稳定性，但不能突破 Top-2 候选覆盖；
- **Belief-state POMDP 已降级为可证伪研究假设**（ADR-013 Revision 2）：belief updater + belief-state policy + safety；EKF 仅 baseline/teacher，不用 EKF 输出当最终标签；
- 全流程 B-1A/B0~B5 见 [`BELIEF_POMDP_PLAN.md`](BELIEF_POMDP_PLAN.md)；B1~B5 冻结；B-1A/B2 门禁未过前不开 PPO。

### 8.4 外部红队复审修正（2026-12-12 16:10 / 第二轮 16:50）

- **72.8%**：是当前 Top-2 候选覆盖（训练环境），不是 EKF baseline；EKF baseline 在 B0 前 N/A。
- **Demo 样本构成**：73.5s 中 Static 1214 帧、Spin 2134、Strafe 4000、SinSpin+Strafe **仅 4 帧**；Strafe 占 54.4%，`use_dr=false`；不能称为“四模式均衡验证”。后续每模式单独 5~10s、自动 reset、固定 seed。
- **条件统计**：`HIT v_cm` 是条件于命中的均值；`MISS_EXPIRE` 占 57.9%，不能由 HIT 条件均值推断全部射击的总体偏差；需记录 MISS 位置。
- **选模偏差**：1175 的 `64.42` 是选择集最高分；另行 2 局复测 `61.03`（`.pt`）/`58.58`（ONNX），**seed/原始文件/独立性待核实**。31 次未超只说明这一轮训练，不证明架构上限。
- **指标定义**：`eval_deterministic` 当前总体比率是 micro（total hits/shots）；文档“16 工况均值”可能是 macro；后续输出两套并注明。样本独立性：单帧自相关，不能当独立样本；需报告独立轨迹/seed/CI。`SpinHit` 历史合并 mode 1+3；B3/B4 需分开 SpinOnly/SpinMove；零分母 `shots_i<50` 预注册排除。
- **重复 iteration / run 身份**：`metrics_platefix.jsonl` 2501 条、1950 unique iteration、**551 个重复 iteration**；含多个训练片段，`iteration` 不是全局主键。`ckpt_01200.pt` 内部 `best_eval_score=62.3277`，更接近 stage5 运行，不能仅凭文件名归属 platefix。需 run_id/segment/独立评估 run_id；见 `MODEL_REGISTRY.md`。
- **3 seeds**：最低描述性要求，不构成确认性统计证据；3 seeds 的 CI 很宽，确认性声明需功效分析/更多独立运行。
- **1950 资产**：`ckpt_01950.pt` 本地实际存在；此前“仅保留在云端”表述错误，已更正。
- **资产 SHA**：本地默认 `actor_policy.onnx` 曾为 center1150（`d8c51ff9…`），而 `platefix1175`/`final` 为 `44738d37…`；已于 17:00 将默认切到 1175，center1150 备份；新增 `runs/l40s_v7/MODEL_REGISTRY.md`。
- **日志描述**：HANDOFF 曾写“后续 eval 28~48”，实际为 **28.63~57.68**（31 次，最高 57.68、含 56.55/38.78 等）；已更正。
- **理论表述**：精确 POMDP belief 的充分性是定理；有限神经表示不自动充分；KF 在线性高斯下精确，EKF 是局部线性化近似；蒸馏上界不是严格定理。
- **结论**：第二轮复审后，唯一裁决迁移到 `RESEARCH_PROTOCOL.md`（SUPPORTED/OPPOSED/INCONCLUSIVE/INVALID）；B-1 拆为 B-1A 最小证据审计（Go）与 B-1B 方法实验（暂停）；B1~B5 冻结；允许负结果。

---

## 9. B-1A 最小证据审计（2026-12-12 17:00，A~D 第一遍）

完整报告与原始 JSON：`runs/l40s_v7/audit/AUDIT_REPORT.md`、`audit_b1a.py`、`asset_audit.json`、`history_audit.json`、`demo_audit.json`、`metrics_audit.json`。

### 9.1 资产与片段
- `metrics_platefix.jsonl`：2501 条 / 1950 unique iteration / **551 重复**；3 个片段：
  - `v7_initial_1_700`（Stage1/2，700 条）；
  - `v7_stage5_601_1600`（1001 条，1000 unique，段内 1 重复）；
  - `v7_platefix_1151_1950`（800 条）。
- 重复来源：601~700 重叠 100 + 1151~1600 重叠 450 + 段内 1 = 551。
- 本地 `ckpt_01200/01400/01600` 的 `best_eval_score=62.3277` → **stage5** 片段；`ckpt_01950` = platefix（64.4164）；`best_policy` 1175 = platefix（64.4164）；center1150 = stage5（62.3277）。
- ONNX I/O：`obs[1,60] + h_in[1,1,128]` → `action_mean[1,3] + est_pred[1,15] + h_out[1,1,128]`；5 个 ONNX。

### 9.2 历史 eval
- `train_platefix.log` 共 33 条 `[Eval]`（含 baseline）；1175 之后 31 条。
- 1175 之后 range **28.63~57.68**（最高 57.68），均未超 64.42。
- `61.03` / `58.58` 的**原始逐格 log 已找到并归档**到 `audit/historical_eval_logs/`；但 seed/run_id/model SHA 未嵌入，模型关联由文件名/mtime 推断，独立性与可复现性待核实。
- **新增固定 seed 评估**（seed 1234、2 局×16 并发，带模型 SHA/run_id/JSON）：
  - 1175 ONNX：micro/macro **45.7/45.6%**，SpinOnly **33.3/33.2%**，SpinMove **27.6/27.6%**，HPS 9.0，Err 4.52°，score 56.39；
  - center1150 ONNX：**43.4/43.3%**，SpinOnly **32.0/31.9%**，SpinMove **28.2/28.2%**，HPS 8.6，Err 4.14°，score 54.86。
  - JSON：`audit/eval_1175_seed1234.json` / `audit/eval_center1150_seed1234.json`；**不是历史 61.03/58.58 的证据**，也不是 Confirmation。

### 9.3 Demo 样本
- 7352 帧 / 73.51s / **14 个连续片段**；`use_dr=false`。
- 模式构成：Static 1214、Spin 2134、Strafe 4000、SinSpin+Strafe **4**；Strafe 占 54.4%。
- 423 HIT / 581 MISS_EXPIRE / 1714 PLANE_PASS；HIT `v_cm` -3.5~6.9cm。
- mode 3 仅 4 帧，不能参与四模式均衡结论。

### 9.4 指标口径
- `eval_deterministic` 已实现 micro/macro、SpinOnly/SpinMove、`--seed`/`--run_id`、JSON 元数据；仍无 CI 输出。
- 33 张 eval 表的 micro/macro 差异示例：baseline 43.5/43.48；1175 47.3/47.2；1200 43.3/43.28。
- 协议 v1.2 草案已写入 macro 主终点、SpinOnly/SpinMove 分离、`shots_i<50` 排除、全排除 INVALID、3 seeds 仅描述性；空组/零分母 N/A，不用 0.0。

### 9.5 B-1A 状态
- A~D 第一遍完成；E 协议 v1.0→v1.1→v1.2；代码层 `--seed`/`--run_id`/micro-macro/SpinOnly/SpinMove/JSON 已实现，`tests/test_pipeline.py` PASS；**F v1 = Major Revision（17:30），F v2 = Minor Revision（17:28）**。
- **B-1A 未关闭**：v0.4 + protocol v1.2 + v3 JSON/test log 待 F v3；61.03/58.58 的 seed/run_id/独立性待核实；云端 SHA OPEN。
- **B0 方法比较/B-1B/B1~B5 冻结；不训练、不上实机。**

---

## 10. Codex F 复核与 v0.3 修订（2026-12-12 17:30）

Codex 裁决：**Major Revision，B-1A 不关闭**；F 核实 21/21 freeze 与 manifest；无方法优劣结论。

### 10.1 P0：Demo 分模式表重复计数（已修）
旧表跨不连续片段取首末累计差，合计 127.68s/1,384 发/581 中，超过整场 73.51s/1,004/423。现改为**逐帧累计增量**：

| AI 模式 | 帧数 | 时长 | shots | hits | Hit |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 Static | 1214 | 12.14s | 88 | 78 | **88.64%** |
| 1 Spin | 2134 | 21.34s | 187 | 77 | **41.18%** |
| 2 Strafe | 4000 | 39.99s | 729 | 268 | **36.76%** |
| 3 SinSpin+Strafe | 4 | 0.04s | 0 | 0 | N/A |
| **合计** | 7352 | **73.51s** | **1004** | **423** | **42.13%** |

- 旧 `56.2/41.9/37.8%` 作废；SUM 严格对账。
- **撤回任何模式优劣结论**：逐帧增量只把计数增量归到发生帧的 `ai`；归档 impact 事件没有逐项关联 ID，总量对账不证明分子/分母逐项同组。F v2 已确认该归属边界；后续不得再写“主要短板是 Spin/Strafe”一类比较结论。

### 10.2 P1：执行片段与资产索引（部分修）
- `metrics_platefix.jsonl` 是 **5 个执行片段**（原始行 1/701/812/1202/1702），不是 3 个排序区间；
- 重复 551 = exec1/2 的 601–700（100）+ exec2/3 的 iter 711（1）+ exec4/5 的 1151–1600（450）；
- `MODEL_REGISTRY.md` 需补完整 SHA/片段/独立评估 ID（缺失 N/A）；云端 checkpoint SHA 仍 OPEN。

### 10.3 P2：快照 vs 复算（已修）
- A 静态核验；B~D 由 `audit_b1a_v2.py` 复算；
- `test_pipeline_v2.log` 已保存，**ALL PASSED**；
- `AUDIT_REPORT_v0.3` 明确“代码指标已实现；Demo 距离/EKF 等 B0 仪表化暂停”；
- `run_id` 与模型文件名分开，JSON 含 `model_sha256`；
- 历史 JSON 不再带目录相关的 `search_hits`。

### 10.4 结论
- v0.3 + protocol v1.1 + v2 JSON/test log 已准备，**待 F v2**；
- **B-1A 不关闭；B0 暂停；B-1B/B1~B5 冻结；1175 仅 fallback。**

---

## 11. F v2 Minor Revision 修订与 v3 验证（2026-12-12 17:40）

### 11.1 F v2 裁决

- Codex F v2：**Minor Revision；P0 重复计数已关闭；B-1A 暂不关闭**。
- 剩余项：空值/时间口径；Demo 归属边界/撤回模式比较；registry 索引；协议版本与裁决优先级（功效顺序、纳入集合、3 seeds 描述性）。
- 原文：`runs/l40s_v7/audit/post_f_pending/F_REVIEW_v2.md`（SHA `61acf6f4…`，`F_REVIEW_v2.sha256` 19/19 匹配）。

### 11.2 已完成的修订

- **空值**：`demo_audit_v3.json` 中 mode 3 与 8/14 个零分母片段的 `hit_rate_pct` 均为 `null`，shots/hits 保留；不再写 0.0。
- **时间**：首段 `first_t=0.01`、`last_t=37.28`、`duration=37.27s`；整场 73.51s = 73.52 − 0.01。
- **归属边界**：`demo_audit_v3.json` 增加 `attribution_boundary`；§10.1 的模式比较结论已撤回。
- **registry**：补全 4 个前缀 SHA；`ckpt_01100` 区分 exec3 产出/exec4 读入；`ckpt_01200/01400/01600` 改用 exec4 片段名；56.57 明确仅 ONNX 有证据；撤回“独立复测”措辞。
- **协议 v1.2**：判定顺序改为有效性 → 证据充足性 → CI vs MMD；两臂共同纳入集合；空组 N/A；功效 `N_req`/CI 方法/半宽/截止；3 seeds 仅描述性；污染 INVALID。
- **评估代码**：`train/eval_deterministic.py` / `verify/eval_deterministic.py` 增加 `*_included` 组端点与 `*_included_cells`/`*_excluded_cells`；空组返回 `None`；零分母 per-cell 输出 `null`。

### 11.3 v3 验证结果

| 验证 | 结果 |
| --- | --- |
| `audit_b1a_v3.py` | 2501 条 / 1950 unique / 551 重复；5 片段；Demo 1004/423/73.51；8 片段 + mode 3 null |
| 重跑 v3 JSON | 字节一致（Python 3.12.16） |
| `test_protocol_rules.py` | **13/13 PASS**（全排除、4-mode 覆盖不足、15 格部分覆盖、空组、功效冲突、端点相等、CI 过宽、污染） |
| `tests/test_pipeline.py` | **ALL PYTHON + GPU + ONNX + MUJOCO TESTS PASSED**（ONNX 1.49e-07，MaxHz 20.0） |
| `cmake --build deploy_cpp/build -j4` | 通过（`rm_rl_aim`） |

- 证据：`test_protocol_rules_v1.log`（`ce867740…`）、`test_pipeline_v3.log`（`d08e3991…`）、`build_cpp_v3.log`（`aff6e7e0…`）、`AUDIT_REPORT_v0.4.md`、`RESEARCH_PROTOCOL_v1.2.md`（`88ea19c5…`）。
- **B-1A 仍未关闭**：F v3 = Major Revision；v0.5 + protocol v1.3 + v4 JSON/test log 待 F v4；61.03/58.58 的 seed/run_id/独立性、云端 checkpoint SHA 仍 OPEN；B0 仅协议修订/证据整理；B1~B5 冻结。

---

## 12. F v3 Major Revision 修订与 v4 验证（2026-12-12 17:55）

### 12.1 F v3 裁决

- Codex F v3：**Major Revision；B-1A 不关闭**。
- Demo 空值/时间/归属与本地资产身份已通过；新 P0：
  1. 3 次描述性评估可被判 SUPPORTED（资格）；
  2. 倒置/NaN/半宽不一致区间仍可判 SUPPORTED（区间）；
  3. 计划 10 次、执行 11 次仍可判 SUPPORTED（预算）。
- P1：措辞“非独立”仍超过证据；P2：运行级交集未定义、功效公式用两独立组、TEST_RESULTS 哈希勘误。

### 12.2 已完成的修订

- **资格**：`protocol_rules_v2.ConfirmationRecord` 要求 `data_role=confirmation`、registry/usage log/一次性访问、identity/seed 列表完整、`used_for_selection=false`；3 个描述性评估 seed 一律 INVALID。
- **区间**：缺失/非有限/倒置/退化/越界/半宽不一致 → INVALID；CI 方法须事前登记。
- **预算**：`executed == planned`；`>` → INVALID，`<` → INCONCLUSIVE；usage log/一次性访问进资格门。
- **功效**：改用配对差 `s_d` + 备择差 `delta_alt`，计算“CI 下界 > MMD”的功效；`delta_alt == MMD` 时约 2.5%，不是 80%。
- **交集**：运行级 two-arm common set 必须全部相同；登记 common set 与数据不一致 → INVALID；单臂 included 字段不替代两臂登记。
- **勘误**：历史 33 张表 528 个百分比确认为 **1 位小数**；`TEST_RESULTS` 的 v3 哈希改为实际值；措辞统一“另行复测，独立性未验证”。

### 12.3 v4 验证结果

| 验证 | 结果 |
| --- | --- |
| `audit_b1a_v4.py` | 2501/1950/551；5 片段；Demo 1004/423/73.51；33 表/528 百分比/1 位小数 |
| `test_protocol_rules_v2.py` | **27/27 PASS**（资格/回溯、倒置/NaN/半宽、预算超执行、真差=MMD 功效、运行级交集、CI 生成器可复现） |
| v4 JSON | 与 v3 计数一致；metrics 精度元数据更新 |
| 全链路 | v3 已 PASS；本轮仅审计本地规则，未改仿真/训练/部署代码 |

- 证据：`test_protocol_rules_v2.log`（`e13001ca…`）、`audit_b1a_v4.log`（`962a39fc…`）、`metrics_audit_v4.json`（`6daaa490…`）、`protocol_rules_v2.py`（`3460a8c8…`）、`RESEARCH_PROTOCOL_v1.3.md`（`6aa0e982…`）。
- **B-1A 不关闭**：待 F v4；61.03/58.58 的 seed/run_id/独立性、云端 checkpoint SHA 仍 OPEN；B0 仅协议修订/证据整理；B1~B5 冻结。

---

## 13. F v4 Major Revision 修订与 v1.4 验证（2026-12-12 18:20）

### 13.1 F v4 裁决

- Codex F v4：**Major Revision；B-1A 不关闭**。
- F v3 的三项 P0 反例（描述性评估、倒置/NaN/半宽、预算超执行）已通过。
- 新 P0：
  1. **seed 资格**：8 次运行 seed 全为 1234 仍可判 SUPPORTED；需区分计划 seed 与实际运行；
  2. **数据与区间**：外部 CI 与点差可来自另一批数据；裁决需从同一批登记运行计算共同集合、点差与 CI；
  3. **参数一致性**：另传 `mmd_pp=1`、`alpha=0.20`、`target_power=0.50` 仍可通过；协议常数不可覆盖。
- P1：`decide_primary` 只接收调用方 `run_common_sets_identical`，不能从运行明细核验交集；重复单元仍可判 SUPPORTED；`n_boot=20` 仍返回区间。
- P2：TEST_RESULTS 第 443 行三处 v4 前缀哈希过期；协议 §4.5 引用应为 §4.4。

### 13.2 已完成的修订

- **入口绑定**：`decide_primary(runs, ConfirmationRecord)` 从同一批运行计算共同集合、逐运行点差、配对 bootstrap CI，再裁决；不再接受外部 CI/点差/`mmd_pp`。
- **seed 计划**：`planned_seeds` / `actual_run_seeds` / `actual_run_ids` 唯一、数量一致、实际为计划子集；全额执行集合相等；重复 seed → INVALID。
- **运行单元**：每运行两臂各 16 个唯一单元；重复/缺失 → INVALID。
- **参数固定**：MMD=5.0、alpha=0.05、power=0.80、`n_boot>=10,000`、运行数>=2；覆盖 → INVALID。
- **CI 同源**：`paired_bootstrap_v2` 只接受 >=2 运行、>=10,000 次、alpha=0.05；`decide_primary` 用同一 `n_boot`/seed 调用。
- **勘误**：TEST_RESULTS 三处哈希改为 `e13001ca`/`3460a8c8`/`6aa0e982`；协议引用改为 §4.4。

### 13.3 v1.4 验证结果

| 验证 | 结果 |
| --- | --- |
| `test_protocol_rules_v3.py` | **27/27 PASS**（seed 重复、外部 CI、参数覆盖、重复单元、共同集合、预算、功效、CI 生成） |
| `paired_bootstrap_v2.py` | 拒绝 <2 运行、<10,000 次、alpha≠0.05 |
| `RESEARCH_PROTOCOL_v1.4.md` | 唯一入口/常数固定/运行级交集 |
| v4 JSON | 沿用；未改审计数据 |

- 证据：`test_protocol_rules_v3.log`（`d402e27a…`）、`protocol_rules_v3.py`（`3f16b2d9…`）、`paired_bootstrap_v2.py`（`695f195e…`）、`RESEARCH_PROTOCOL_v1.4.md`（`610683f0…`）。
- **B-1A 不关闭**：待 F v5；61.03/58.58 的 seed/run_id/独立性、云端 checkpoint SHA 仍 OPEN；B0 仅协议修订/证据整理；B1~B5 冻结。

---

## 14. F v5 Major Revision 修订与 v1.5 验证（2026-12-12 18:30）

### 14.1 F v5 裁决

- Codex F v5：**Major Revision；B-1A 不关闭**。
- F v4 的资格/同源/参数/单元反例已通过。
- 新 P0：
  1. **运行身份**：分别比较 ID 集与 seed 集，互换 r0/r1 seed 仍可判 SUPPORTED；需逐对 `(run_id, seed)` 与 provenance。
  2. **计数有效性**：`hits=104/105`、`shots=100` 仍可判 SUPPORTED；需在筛选前拒绝非有限/负值/`hits>shots`。
  3. **区间校准**：计划 2 次运行时，差值 {4,4.5,5.5,6} 的单向误支持 2/16=12.5%，超过名义 2.5%；需至少 8 次运行并证明校准。
- P1：非有限 `paired_sd_pp=inf` 抛 OverflowError；2 次运行的 bootstrap 覆盖率不足。
- P2：TEST_RESULTS 第 479 行 `protocol_rules_v3.py` 前缀仍为 `55e9bb09`，实际 `3f16b2d9`。

### 14.2 已完成的修订

- **运行身份**：`RunProvenance(run_id, seed, learned_asset_sha256, baseline_asset_sha256, run_artifact_sha256, usage_log_sha256)`；`decide_primary` 逐对比较 `(run_id, seed)`，互换 seed → INVALID。
- **计数校验**：筛选前检查每格有限、非负、`hits <= shots`；非法 → INVALID。
- **最小运行数与校准**：`MIN_RUNS=8`；`CalibrationRecord` 必须与计划 N 匹配、`n_simulations>=10,000`、false support<=0.025、coverage>=0.95、artifact SHA 合法；否则 INVALID。
- **非有限参数**：`PowerPlan.valid` 检查有限性；`inf`/NaN → INVALID，不再抛异常。
- **勘误**：TEST_RESULTS 第 479 行改为 `3f16b2d9`；协议功效引用 §4.4。

### 14.3 v1.5 验证结果

| 验证 | 结果 |
| --- | --- |
| `test_protocol_rules_v4.py` | **33/33 PASS**（seed 互换、provenance、hits>shots、校准缺失/不达标、非有限计划、运行数/预算/功效） |
| `paired_bootstrap_v3.py` | 拒绝 <8 运行、<10,000 次、alpha≠0.05、非有限差值 |
| v4 JSON | 沿用；未改审计数据 |

- 证据：`test_protocol_rules_v4.log`（`26f977d6…`）、`protocol_rules_v4.py`（`c11c72d6…`）、`paired_bootstrap_v3.py`（`8ac056c1…`）、`RESEARCH_PROTOCOL_v1.5.md`（`f691f32b…`）。
- **B-1A 不关闭**：待 F v6；61.03/58.58 的 seed/run_id/独立性、云端 checkpoint SHA 仍 OPEN；B0 仅协议修订/证据整理；B1~B5 冻结。

---

## 15. F v6 Major Revision 修订与 v1.6 验证（2026-12-12 18:40）

### 15.1 F v6 裁决

- Codex F v6：**Major Revision；B-1A 不关闭**。
- F v5 反例已通过；新 P0：
  1. **运行产物**：摘要未与 `RunCells` 内容绑定；同登记/ID/seed/摘要下，负向计数判 OPPOSED、正向判 SUPPORTED；换掉两臂资产摘要也可通过。
  2. **校准产物**：调用方自报比率/模拟数/摘要；改 bootstrap 为 20,000 次并换 seed，沿用同一校准记录仍 SUPPORTED。
  3. **8 次运行**：分布 0/6/7（3/13、5/13、5/13）下，254 个高样本均 SUPPORTED，误支持下界 **12.16%**。
- P1：`n_boot=inf` 抛 TypeError；`paired_sd_pp=1e200` 平方溢出。
- P2：缺校准原因码不可达（`calibration_missing` vs `calibration_invalid`）。

### 15.2 已完成的修订

- **内容/资产绑定**：`RunProvenance.run_content_sha256` 由两臂计数规范化计算；`learned/baseline_asset_sha256` 必须等于 `model_sha256`/`baseline_model_sha256`；不一致 → INVALID。
- **校准产物**：`CalibrationRecord` 记录 N/n_boot/seed/alpha/MMD/方法/分布/false support 下界/coverage/artifact SHA；与 plan 不一致 → INVALID；缺校准 → `calibration_missing`。
- **8 次运行反例**：新增 `interval_calibration.py`；`test_eight_run_false_support_lower_bound` 枚举 254 个样本，全部 SUPPORTED，下界 12.16% > 0.025；该分布的校准记录被拒绝。
- **数值范围**：`n_boot` 整数且 [10,000, 1,000,000]；`s_d`/`delta_alt` 有上限；`inf`/`1e200` → INVALID，无异常。
- **勘误**：原因码可达；TEST_RESULTS 第 479 行保持 `3f16b2d9`。

### 15.3 v1.6 验证结果

| 验证 | 结果 |
| --- | --- |
| `test_protocol_rules_v5.py` | **38/38 PASS**（内容摘要、资产绑定、校准参数/下界、8 次运行 254 样本、数值异常） |
| 254 个 {6,7} 样本 | 全部 SUPPORTED；误支持下界 12.16% |
| `n_boot=inf` / `sd=1e200` | INVALID，无异常 |
| v4 JSON | 沿用；未改审计数据 |

- 证据：`test_protocol_rules_v5.log`（`63f1b63b…`）、`protocol_rules_v5.py`（`ea6c984c…`）、`interval_calibration.py`（`d2fa2dc9…`）、`RESEARCH_PROTOCOL_v1.6.md`（`0f3f9d01…`）。
- **B-1A 不关闭**：待 F v7；61.03/58.58 的 seed/run_id/独立性、云端 checkpoint SHA 仍 OPEN；B0 仅协议修订/证据整理；B1~B5 冻结。

---

## 16. F v7 Major Revision 修订与 v1.7 验证（2026-12-12 19:05）

### 16.1 F v7 裁决

- Codex F v7：**Major Revision；B-1A 不关闭**。
- F v6 反例通过；新 P0：
  1. **校准产物仍由调用方声明**：仅换格式合法摘要仍 SUPPORTED；入口未读取/重算产物。
  2. **8 次运行误支持仍可触发**：自报 2%/下界 0 时 254 样本全部 SUPPORTED；显式 12.16% 才是 INVALID。
  3. **运行产物/访问日志来源未核验**：换格式合法摘要仍 SUPPORTED。
- P1：`n_simulations=inf`/`10000.5` 通过；非数字 alpha 抛 ValueError。

### 16.2 已完成的修订

- **校准重算**：`CalibrationRecord` 携带离散分布 values/probabilities；`valid(plan)` 调用 `interval_calibration.exact_false_support` 枚举全部多重集重算误支持率；报告值偏差>1e-6 → INVALID。
- **校准摘要**：`artifact_sha256` 必须等于校准字段规范化摘要；换摘要 → INVALID。
- **运行/访问摘要**：`run_artifact_sha256 == run_content_sha256`；`usage_log_sha256` == 运行身份规范化摘要；换摘要 → INVALID。
- **N>=12**：8 次运行计划 INVALID；F v6 分布 N=12 精确误支持约 4.38% → INVALID；对称三联分布 N=12 约 2.12% → 可通过。
- **数值校验**：`n_simulations`/`n_boot` 整数与上限；非数字 alpha → INVALID；`s_d`/`delta_alt` 上限。

### 16.3 v1.7 验证结果

| 验证 | 结果 |
| --- | --- |
| `test_protocol_rules_v6.py` | **40/40 PASS**（校准重算/摘要、运行/访问摘要、N>=12、数值异常） |
| F v6 8 次运行分布 N=12 | 精确误支持 4.38% → INVALID |
| 对称三联分布 N=12 | 精确误支持 2.12% → 可通过 |
| 换校准/运行/访问摘要 | INVALID |
| `n_simulations=inf`/`10000.5` | INVALID |

- 证据：`test_protocol_rules_v6.log`（`d7ddfec4…`）、`protocol_rules_v6.py`（`c20c4c3c…`）、`paired_bootstrap_v4.py`（`a12ae05b…`）、`interval_calibration.py`（`6dcdd703…`）、`RESEARCH_PROTOCOL_v1.7.md`（`5845d432…`）。
- **B-1A 不关闭**：待 F v8；61.03/58.58 的 seed/run_id/独立性、云端 checkpoint SHA 仍 OPEN；B0 仅协议修订/证据整理；B1~B5 冻结。

---

## 17. F v8 独立复核与 v1.8 修订（2026-12-12 19:40）

### 17.1 F v8 裁决

- Codex F v8：**Major Revision；B-1A 不关闭**。
- 确认自审 P0：退化校准分布 `(5,5)` 可通过；实际 12 次运行差值 7.5 SUPPORTED。
- 新增顺序反例：同一批 12 条记录（4.5×1、5×5、5.5×6）重排后 INCONCLUSIVE → SUPPORTED。
- P1：数字字符串、非法计数、NaN/coverage、均值 4、枚举组合爆炸。
- 冻结清单：工作目录 41/42，原因是 `interval_calibration.py` 被 v1.8 草稿改动；快照目录仍 42/42。

### 17.2 已完成的修订

- **顺序无关**：`decide_primary` 与 `exact_false_support` 对运行差/多重集排序；正序/倒序 CI/状态一致。
- **P1**：`PowerPlan` 只接受数值类型；非法计数先校验；NaN/coverage/均值=MMD；`null_centered` 必须 true；枚举预算 `multisets*n_boot<=2e8`、N<=64；校准缓存。
- **冻结完整性**：恢复 `interval_calibration.py` 到 F v8 冻结内容；v1.8 使用 `interval_calibration_v2.py`；F v8 清单恢复 42/42。
- **P0**：`TRUST_BOUNDARY.md` 设计 registry/独立锚/usage log hash chain；**未实现**，P0 仍开放。

### 17.3 v1.8 验证结果

| 验证 | 结果 |
| --- | --- |
| `test_protocol_rules_v7.py` | **48/48 PASS** |
| 正序/倒序 12 条记录 | CI/状态一致 |
| 退化分布 `(5,5)` | 仍 SUPPORTED（P0 未关闭） |
| 均值 4 分布 | INVALID |
| NaN alpha/false/coverage | INVALID |
| N=36×5×10k | 工作量超限 INVALID |

- 证据：`test_protocol_rules_v7.log`（`1decc012…`）、`protocol_rules_v7.py`（`ffaf85a7…`）、`interval_calibration_v2.py`（`a6e2a100…`）、`RESEARCH_PROTOCOL_v1.8.md`（`42092690…`）、`TRUST_BOUNDARY.md`（`b41d9688…`）。
- **B-1A 不关闭**：P0 信任边界未实现；待 F v9/独立复核；61.03/58.58 的 seed/run_id/独立性、云端 checkpoint SHA 仍 OPEN；B0 仅协议修订/证据整理；B1~B5 冻结。

---

## 18. 历史：Accuracy-first Phase 0 诊断（2026-12-12 20:00，Demo 日志）

来源：`runs/demo_logs/session_latest.jsonl`（7352 帧、1004 发、423 中）；脚本 `runs/l40s_v7/audit/accuracy_diagnostics.py`；报告 `accuracy_diagnostics.log`。**发生帧统计，不作模式优劣结论。**

### 18.1 距离分层

| 距离 | 帧数 | shots | hits | Hit | shots/frame | trig% | fire_q% | Err° | plate mismatch% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3–5.5m | 4100 | 456 | 237 | 51.97% | 0.111 | 54.8 | 11.1 | 1.29 | 53.6 |
| 5.5–8m | 3134 | 524 | 185 | 35.31% | 0.167 | 83.5 | 16.8 | 0.91 | 5.0 |
| 8m+ | 118 | 24 | 1 | 4.17% | 0.203 | 100.0 | 19.5 | 1.12 | 0.0 |

### 18.2 结论

- **长距是主短板**：5.5–8m 仅 35.3%，8m+ 4.2%；5.5–8m 触发率 83.5% 但命中 35.3%，说明不是憋枪，而是远距弹道/散布/瞄准精度。
- **Spin 板选择问题仍在**：ai=1 在 3–5.5m 的 `vis_plate != ideal_plate` 为 99.9%，与既有 Top-2 覆盖 72.8% 一致。
- 下一诊断：Top-3/4 覆盖上界、确定性 16 工况距离分层、Sim2Real 延迟；然后决定第一轮训练改观测/课程/门控。

### 18.3 Top-K 候选覆盖（`topk_coverage.py`，400 步 × 256 envs）

随机小幅云台动作、Stage5 环境；按与策略相同的正面性 `cos_inc` 排序；统计弹道最优板是否在 Top-K。

| K | 覆盖 |
| ---: | ---: |
| Top-1 | 66.60% |
| Top-2 | 82.47% |
| Top-3 | 92.29% |
| Top-4 | 100.00% |

按目标模式：

| 模式 | 样本 | Top-1 | Top-2 | Top-3 | Top-4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 Static | 18767 | 94.23% | 97.56% | 98.79% | 100% |
| 1 Spin | 20796 | 47.56% | 71.71% | 87.58% | 100% |
| 2 Move | 8527 | 93.23% | 97.68% | 99.38% | 100% |
| 3 Spin+Move | 19745 | 48.89% | 72.88% | 88.02% | 100% |

按距离：

| 距离 | 样本 | Top-1 | Top-2 | Top-3 | Top-4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–3m | 18917 | 82.89% | 93.98% | 97.48% | 100% |
| 3–5.5m | 24730 | 60.99% | 79.58% | 91.55% | 100% |
| 5.5–8m | 23116 | 60.32% | 77.25% | 89.20% | 100% |
| 8m+ | 1072 | 44.12% | 58.49% | 84.70% | 100% |

- **Top-3 是明显杠杆**：总体 +9.8pp，Spin +15.9pp，Spin+Move +15.1pp，5.5–8m +12.0pp；Top-4 覆盖 100% 但输入维度/训练成本更高。
- 随机动作是近似诊断，不是策略分布；用于排序候选方案，不作最终精度结论。
- 历史记录，不再作为当前下一步；0–5m v2s2 已锁定，真长训练暂停。

---

## TASK-029 P2 Real2Sim 底座自检（2026-12-18）

环境：`~/miniconda3/envs/airplan_SIM/bin/python`。

- **语法检查**：`py_compile` 通过（`SIM/sim/auto_aim_env.py`、`SIM/sim/dm4310_gimbal.py`、`SIM/verify/eval_real2sim_diag.py`、`SIM/tests/test_real2sim_foundation.py`、`SIM/tests/test_v3_pipeline.py`）。
- **新增单测** `SIM/tests/test_real2sim_foundation.py`：4/4 PASS
  - 配置漂移：`v3_ballistics_cfg.DEFAULT_BALLISTICS_CFG` / `v3_networks.py` / `v3_losses.py` 共享常量一致；
  - 1 ms 子步通信延迟：`action_delay_ms=[4.0,4.0]` 时前 4 子步旧指令，第 5 子步（t=4 ms，idx=4）切新指令；
  - 非对称静摩擦（`+0.173 / -0.134 N·m`）与 15 Hz 加计 LPF：50 Hz 振动 RMS `2.000 → 0.878`（0.44x），`g_body` 逐位不变；
  - 1 kHz 频域诊断：合成 `0.9 Hz / 10.9 Hz` 峰值提取 `0.897 / 10.897 Hz`，带能量 `0.498 / 0.125`，互相关滞后 `7.00 ms`。
- **离线诊断冒烟**：`SIM/verify/eval_real2sim_diag.py --onnx REAL/model/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx --episodes 1 --ep-sec 2.0` 输出全部指标（hit_rate=0.773, hps=10.50, sps=13.59, mean_ang_err_deg=3.24, signed_yaw_err_mean_deg=-0.023, band_0p5_2hz_energy=0.070, peak_0p9hz_psd=0.083, band_6_20hz_energy=0.061, peak_10p9hz_psd=0.044, action_chatter_rms=0.092, est_lag_ms=32.54）。
- **回归**：`SIM/tests/test_pipeline.py` PASS；`SIM/tests/test_v3_pipeline.py` PASS（为支持从仓库根目录直接运行，仅将相对配置/归档路径改为基于脚本目录的绝对路径）；`ctest --test-dir REAL/build` 8/8 PASS。
