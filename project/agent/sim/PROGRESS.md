# 仿真任务进度

最后更新：2026-12-14（CST）  
当前主线：**0–5m 精度（含批准的 V3.3 `25% 5–8m` 远距覆盖）**。最新锁定仿真方案 **Model A v3.3**（ADR-019）；`v3.2`、`v2s2` 归档保留；`1175` 仅 fallback；P1 实机协议暂停。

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

## 2. 最终方案

- 产物：`runs/v3_model_a_v33/v3_final.onnx`（78 维，`h_dim=520`，自适应 $\tau=(0.68, 4.2, 0.120, 0.24)$ 已烘焙，SHA `4637a140…`，单线程 CPU ORT `0.344 ms`）；
- 前基线归档：`runs/v3_model_a_v32/v3_final.onnx`、`runs/l40s_v8_exp013/lead_head_v2s2.onnx`（只读）；
- 1175 fallback：`runs/l40s_v8_exp006/1175_top3pad.onnx`（只读，禁止部署）；
- C++ `deploy_cpp` 支持动态读取 ONNX `h_in` 维度，同时兼容 128/256/512/520 维模型。

## 3. 阻塞/停止项

- 不启动 1000–1600 iter 真长训练；EXP-014b 已证明只训 actor_head 会退化。
- 若继续提升精度，优先 DAgger 重采 + lead head 重训 / 板相位建模；不盲目堆 PPO。
- P1 实机协议暂停；未部署、未上实机。

## 4. 历史

B-1A/F v9 审计、Top-3/Gate4/长训练评审、早期实验详细记录：`archive/` 与 `runs/l40s_v7/audit/post_f_pending/`。
