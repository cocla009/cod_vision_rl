# REAL/model/best — 当前最佳实车模型归档（Real2Sim v2.3）

- **归档日期**：2026-12-22
- **模型版本**：Real2Sim v2.3（`AI-TASK-6`，斜视角 IPPE PnP 非线性畸变 + 低双板率脱敏微调）
- **来源提交**：`77d683f`（训练权重来自 `SIM/runs/real2sim_20261222_v23_cloud/stage_b/v3_final.pt`）

## 目录清单

| 文件 | 说明 |
| :--- | :--- |
| `v3_real2sim_v23_ff72_22_cl35_50_tau060_aux.onnx` | **主力实车 ONNX**（`tau=0.60`，4 输出含 `aux_ff`，`h_dim=686`） |
| `v3_real2sim_v23_ff72_22_cl35_50_tau065_aux.onnx` | 备选稳健版 ONNX（`tau=0.65`，更严开火阈值） |
| `v3_final.pt` | PyTorch 完整权重（支持零重训重导任意标量） |
| `baked_scalars_v23_tau060_aux.yaml` | 主力 ONNX 图内烘焙标量完整记录 |
| `baked_scalars_v23_tau065_aux.yaml` | 备选 ONNX 图内烘焙标量完整记录 |
| `robot_calib_snapshot.yaml` | 归档时的主机标定与运行配置快照 |

## 关键参数快照

- **图内烘焙参数（`tau060_aux`）**：
  - `dt_aim_ff_yaw_ms: 72.0` / `dt_aim_ff_pitch_ms: 22.0`
  - `center_lock_rads: [3.5, 5.0]`，`v_deadband_ms: 0.75`，`no_acc: true`
  - `fire_delay_track_ms: warm=60.0 / cold=75.0 / warm_window=120.0`
  - `fire_tau: tau_near=0.60, d0_m=3.2, slope=0.025, tau_min=0.55, spin_boost=0.01`
  - `ballistics: v_nom_ms=23.5, air_drag_k=0.019, pitch_hard_deg=[-24.0, 28.0]`
  - `residual_limits_rad: yaw=0.07, pitch=0.035`
- **实车主机侧运行参数（`cod2` 实测）**：
  - `active_model: "real2sim_v23_tau60_aux"`
  - `tunables.fire_control.fire_logit_threshold: 0.0`
  - `tunables.aim_trim`（`cod2` 现场标定值）：`yaw_bias_rad: 0.0`，`pitch_bias_rad: 0.01`
  - `runtime.comms.protocol_version: 2`

## 实车黑匣子实测表现（2026-12-22）

- **静止/平移（`|w|<1.0`）**：`|dy|<=1.6°` 达 **97.3%–97.7%**，`|dy|<=2.2°` 达 **98.0%–98.6%**（17.7 Hz）
- **高速旋转（`|w|>=6.0`，实车 `-8.59 rad/s`）**：`est_omega std = 0.449 rad/s`，锁心 `act_yaw std = 0.33°`，`|dy|<=2.2°` 达 **75.4%**，`Pitch |dp|<=1.6°` 达 **97.2%**
- **中速旋转（`2.5~4.0 rad/s`）**：`|dy|<=2.2°` 达 **78.2%–82.1%**
- **仿真 3-seed 闭环（含斜角 PnP 畸变 + 78% 次板丢弃）**：`tau=0.75` `AllHit=91.61% / SpOnly=86.13% / SpMove=83.58%`
