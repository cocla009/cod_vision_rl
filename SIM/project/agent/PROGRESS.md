# 仿真任务进度

最后更新：2026-12-16 14:45（CST）  
正式仿真基线为 **Model A v3.3（ADR-019）**，最新候选为 **v4.1-fix**。新一轮训练暂停，历史产物只读保留。

## 1. 已完成里程碑

| 项目 | 状态 | 结果 |
| --- | --- | --- |
| 历史诊断（Phase 0） | 完成 | WHit≈Hit，散布/火控不是主瓶颈；LeadErr 最差 2.8–2.9°；oracle lead 0–5m Hit 69.6% |
| Top-3 raw 观测 | Rejected | 0–5m 3×2 Hit 48.25%，低于 1175；只 SpinOnly 略好 |
| 0–5m 固定距离基准 | 完成 | 1175 3×3 Hit 49.62%；建立 3 seeds × 3 ep 协议 |
| 难例 4×4 cell 加权 | Rejected | Hit 49.57%（+0.29pp），单元互有胜负 |
| 权重插值 soup α=0.75 | 完成 | 3×3 Hit 50.06%、SpinOnly 37.24%、Err 4.02° |
| 专用 lead head v1 | Rejected | Stage5 Hit 53.54%，但 MuJoCo 静态回退 |
| Gate4 / Soft gate | 备选归档 | MuJoCo Gate4 55.76%（+0.92pp，t=1.21 不显著）；Soft gate sim Hit 更低 |
| v2s2 残差 lead head | 归档（早期基线） | Stage5 Hit 56.18%；MuJoCo 20ep 57.44%（+2.60pp vs 1175，t=4.33），Static 子集 +0.23pp（t=0.51，未检出显著差异） |
| EXP-014b actor_head 微调 | Rejected | baseline 56.8→55.5→54.9→**49.0%**；已停止 |
| V3 统一 3×3 上限拆解 | 完成 | 去旧 `actor_head` 后盲泼 Oracle 75.26%；$\beta=0.25$ 75.80%；加真值 `P(hit)≥0.50` 达 95.69% / HPS 16.13 |
| V3 Model B（纯神经 4-Plate 消融） | Rejected | Stage5 `tau=0.50` Hit 77.80%、NonSpHPS 13.35❌、MinSpHPS 1.88❌、Err 5.64°（全面劣于 Model A） |
| V3 Model A v3.1（二阶 vs 三阶变速） | 消融完成 | 三阶 $(\omega,\dot\omega,\ddot\omega)$ 全面胜过二阶（SpinOnly +1.97pp、SpinMove +1.87pp、MinSpHPS +0.51/s） |
| V3 Model A v3.2（10% 5–7.5m 保护） | 归档（前基线，ADR-018） | Stage5 3×3 Hit 83.75%（SpOnly 72.80%、SpMove 68.84%、NonSpHPS 15.02、MinSpHPS 4.50）；MuJoCo 20ep 78.76%（+21.32pp vs v2s2） |
| **V3 Model A v3.3（L40 12k DAgger + `vis_diff` + 自适应 $\tau(\hat d)$）** | **LOCKED (ADR-019)** | Stage5 `0.5–5.0m` 3×3 Hit **87.94%**（SpOnly **83.78%**、SpMove **73.30%**、NonSpHPS **16.07**、MinSpHPS **6.15**、Err **3.48°**）；`5.0–8.0m` 3×2 Hit **70.77%** / MinSpHPS **4.53**；MuJoCo 20ep **80.92%**（+2.16pp vs v3.2、+23.48pp vs v2s2，MinSpHPS **5.83**，Static 80ep & 4-cell 均 PASS ✅）；C-13 Demo `use_dr=True` `Spin_4.5m` 70.1% / `|w_err|` 0.27、`Strafe` `revP90` 0.91°、`SpinStrafe_5_8m` 141.3 发 / 2.28 HPS ✅ |
| V3 Model A v3.4（100% 0–5m + `omega_vis` + 45° 滞回 + 切模态） | 候选归档 | Stage5 3×3 Hit 90.96%、MuJoCo 20ep 83.92%；全段 Static 80-ep 非劣主检未通过（`-3.09pp`），只读归档保留 |
| V3 Model A v3.5（`M1–M5`：纯目标加速度 + `a_imu_L` + 闭环 `p_hit_replay` + 前向门控 `0.48/0.16` + `kin_prior` + `unc_head`） | 候选归档 | 3-Seed 真实 35ms 闭环 Demo **`90.3%`**（Static 99.7%、Strafe 92.3% @ 17.0、Spin **84.1% @ 8.4**、Spin+Strafe 70.8% @ 3.8）；Stage5 3×3 Hit **90.87%** / Err **3.44°** / MinSpHPS 4.83；MuJoCo 20ep **85.98%**（+5.06pp vs v3.3，CPU ORT **`0.382 ms`**）；人工实测日志暴露长方形 `{0,2}/{1,3}` 35.2pp 断崖与旋转边缘空弹 |
| V3 Model A v3.6（`G1+G2+G3`：双板几何观测器 + $C_2$ 自洽中心锚点 + 转速自适应阈值 `spin_boost=0.07` + `sm_tgt=0.30`） | **候选归档（待体验裁决）** | Colab A100 5 轮完训并全套本地验收（`tau=0.68, b=0.07`, SHA `6227eead…`, CPU ORT `0.453 ms`）：3-Seed 真实 35ms 闭环 `Spin` **87.8% @ 8.1/s**、`SpinStrafe` **82.9% @ 3.1/s**（+12.4pp vs V3.5）、长方形 `{0,2}` 板 **71.5%**（+18.6pp vs V3.5）；Stage5 3×3 Hit **90.15%** / NonSpHPS 14.91 / MinSpHPS 4.46（`tau=0.70` 91.13%）；MuJoCo 20ep **85.03%**（+4.11pp vs v3.3, Spin +8.20pp, MinSpHPS **3.75/s**, Static 80-ep 均值 +0.51pp / 4-cell PASS） |
| V4 状态估计架构研究（双时钟过渡区间曝光对齐 + 商空间不变量 + Singer $B_\tau$ + 14 维完整对称协方差 A2 / QR 平方根参考） | **v1.2 定稿，`P0` 通过** | 完成三轮 Codex 审校与 `verify/verify_v4_p0.py` 全量解析实测（`dup=9.67%`, `ooo=0.40%`, 延迟阶跃 `0.593m→1.2e-7m`, `Singer(0.18)` 全面胜出） |
| Model A v4.0（`P1a+P1b+P1c+P1d` + GPU 饱和引擎 + 调优火控曲线） | **候选归档（本地）** | A100-80GB 11 轮 `1.08 亿`帧（`runs/v4_model_a_v40/`，SHA `f2ec8337…`，CPU 1T `0.520 ms`）：Stage5 0.5–5m (3×3 `tau=0.75`) Hit `87.97%` / AllHPS `11.81` / MinSpHPS `5.83` / Err `3.34°`；5–8m OOD **`74.73%`** / Err `1.21°`；3-Seed 闭环 Demo `722/817 (88.4%)`（`Strafe 91.9%@16.6/s`、`Spin 79.9%@12.1/s`、`SpinStrafe 78.2%@6.2/s`） |
| Model A v4.1 首次过夜运行（`runs/v4_model_a_v41/`） | **Rejected（反例留档）** | `obs_embed/state_head` Dropout + 未归一化 `loss_w_dyn` 引发 `1,200×` 梯度墙致 `omega` 塌缩至 `0.0006`；已彻底修复并写入永久单测护栏 |
| **Model A v4.1-fix（`2L GRU-320` + Kalata 卡尔曼 + `dt_aim_ff` + `Fire41/k_mc=16` + 零主干 Dropout + 归一化 `loss_w_dyn`）** | **完训验收完成（仿真候选）** | 云端 L40 7 轮 `5,161 万`帧（`runs/v4_model_a_v41_fix/`，4 文件 SHA 100% 一致，`flat_h=685`，CPU 1T **`0.632 ms / P99 0.756 ms`**）：① `v3_final.onnx`（`ff=25ms, tau=0.75`, SHA `80747638…`）Stage5 3×3 Hit **`88.60%`** / AllHPS `12.15` / SpOnly **`85.99%`** / SpMove **`78.77%`** / MinSpHPS `6.25` / Err `3.19°`，5–8m OOD **`76.51% / 1.11°`**，零重训 `tau=0.78–0.82` 可达 `90.25%–92.63%`；② **`v3_final_ff12_tuned.onnx`**（零重训校准 `ff=12ms, tau=0.73, sb=0.01`, SHA `e9fae7ad…`）3-Seed 真实 35ms 闭环 Demo **`90.6% (806/890)`**（`C-09 99.7%/0 跳变/0.22°`、`C-10 91.7%`、`Spin 93.5%@17.2/s`、`Strafe 89.3%@16.4/s`、`SpinStrafe 74.0%@6.9/s`） |

## 2. 现行正式基线与最新候选

- **正式锁定基线（ADR-019）**：`runs/v3_model_a_v33/v3_final.onnx`（78 维，`h_dim=520`，SHA `4637a140…`，单线程 CPU ORT `0.344 ms`）；
- **最新候选**：`runs/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx`（78 维，`h_dim=685`，SHA `e9fae7ad…`，单线程 CPU ORT `0.632 ms`）；原版 `runs/v4_model_a_v41_fix/v3_final.onnx`（SHA `80747638…`）与 `v3_final.pt` / `v3_r4.pt` 一并只读保留；
- **历史归档（均只读不覆盖）**：`v4.1(旧)`、`v4.0`、`v3.6`、`v3.5`、`v3.4`、`v3.2`、`v2s2`；
- **1175 fallback**：`runs/l40s_v8_exp006/1175_top3pad.onnx`（只读，禁止部署）；

## 3. 当前状态

- 2026-12-16 已完成目录迁移，协作入口与五份项目记录均在本项目内维护。
- 新一轮训练及后续研究暂停。本次文档整理未执行功能回归。

## 4. 历史

B-1A/F v9 审计、Top-3/Gate4/长训练评审、早期实验详细记录：`archive/` 与 `runs/l40s_v7/audit/post_f_pending/`。
