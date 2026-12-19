# 06. 交给下一个 AI 执行的任务清单

> 更新日期：2026-12-19  
> **给下一位 AI 的入口提示**：开始任何修改前，请先读 [REAL/AGENTS.md](../AGENTS.md) 与 [REAL/project/agent/HANDOFF.md](../project/agent/HANDOFF.md)；若任务涉及 `SIM/` 目录，请同时遵守 `SIM/AGENTS.md` 并在两侧分别记录结果。

---

## 当前前置状态

- **TASK-001 ~ TASK-029 及 Pitch 物理限位对齐（`[-24.0°, +28.0°]`）已全部完成**：上位机 C++17 核心链路、安全链、Rerun 无阻塞、协议 v2 兼容层、分轴重导 CLI、短时遮挡接力、显式状态机、`gimbal_sysid` 限位对齐及 `SIM/` Real2Sim 底座均已通过测试（`ctest` 8/8 PASS、`calib_preflight_check` 0 errors、`SIM/tests/test_real2sim_foundation.py` 4/4 PASS）。
- **下一步触发条件**：将本机最新代码同步/推送到小电脑并重新编译，等待用户从实车带回 `sysid_report.yaml`、实弹测量笔记（`trigger_to_exit_delay_ms` / 弹速 / 2·4·6 m 落点）以及下位机 v2 联调结果。

---

## 待执行任务队列（按优先级顺序）

### AI-TASK-1：按实测残余滞后重导分轴 ONNX 并同步配置
- **触发条件**：用户提供 `sysid_report.yaml`（裸机基线或开启 v2 速度 FF 后的最终残余滞后）。
- **执行动作**：
  1. 严格遵循**反双重补偿原则**（视觉龄期不计入 `dt_aim_ff`；速度 FF 与 `ff_yaw / ff_pitch` 不叠加双重补偿），用 `SIM/train/export_v3_onnx_cli.py` 从 `REAL/model/v4_model_a_v41_fix/v3_final.pt` 零重训重导分轴 ONNX（注意传 `--pitch-min-deg -24.0 --pitch-max-deg 28.0` 对齐实车限位）：
     - 若 MCU 未上速度 FF：按裸残余滞后导出备选模型；
     - 若 MCU 已上速度 FF：按新残余滞后导出正式模型并开启 `--export-aux`（输出图内解析速度前馈 `aux_ff [1, 4]`）。
  2. 通过脚本自动完成的 10 步 PyTorch vs ONNXRuntime parity 校验（误差 `< 1e-4`）。
  3. 将 `--dump-baked-yaml` 的 `baked_scalars` 同步写入 `REAL/configs/robot_calib.yaml`，核对 `apply_model_cam_off_compensation` / `apply_model_r_imu_compensation` 避免双重补偿。
  4. 运行 `REAL/tools/sim_verify/verify_sim_closedloop.py` 核对 C++ vs SIM 闭环等价性（命中率偏差 `< 5%`、`FireMaxHz <= 20.0 Hz`）。

### AI-TASK-2：构建实车专属 Real2Sim 并发起慢旋选板消融
- **触发条件**：拿到 `sysid_report.yaml` + 实弹数据 + `.bbx` 回传包。
- **执行动作**：
  1. 将实测纯延迟、二阶带宽/阻尼、不对称静摩擦、真实 Pitch 限位（`[-24.0°, +28.0°]`）、15 Hz 加计 LPF 与实测弹速分布回填到 `SIM/configs/robot_config.yaml` / `train_config.yaml`（注意：已含通信延迟的闭环模型不得重复串联通信延迟）。
  2. 运行 `SIM/verify/eval_real2sim_diag.py` 输出基准诊断报告（命中率、HPS、带符号提前量误差、1 kHz `0.9 Hz` 与 `10.9 Hz` 频谱能量）。
  3. 在最终执行器滞后下，对慢速小陀螺选板参数（`slow_w_max` `0.8~1.2 rad/s`、`hyst_gain` `0.10~0.20`、`dt_slew_ms`、`beta_lookahead`）做扫参消融，以双向慢/中/快旋综合命中率与回切率为准选出最优配置。

### AI-TASK-3：根据 30–50 发实弹分布定型弹速策略
- **触发条件**：用户提供连续 30–50 发实测弹速序列与 2/4/6 m 落点数据。
- **执行动作**：
  1. 分析连发弹速是否存在显著时间相关性（掉速趋势）还是近似独立同分布：
     - 若独立同分布：仅用实测均值更新弹道常量，不盲目用上一发预测下一发；
     - 若存在可复现掉速：解析弹道分支接入带来源/时效检查的 `v_prev`，并确保送入 GRU 的 `obs[72]` 严格 clamp 在 `[-0.5, +0.5]` 防 OOD。
  2. 结合 2/4/6 m 实弹竖直/水平偏差，协助核对 `aim_trim`、`muzzle_fwd_true_m` 或空气阻力系数 `air_drag_k`。

### AI-TASK-4：按需分阶段 DAgger 监督微调（仅当物理域偏离显著时触发）
- **触发条件**：实测 `trigger_to_exit_delay_ms` 无法压回 `28~42 ms`，或实测弹速长期偏离 `24.5 m/s` 导致火控/残差在 Real2Sim 与实车上系统性失准。
- **执行动作**（注意 V3 为 `SIM/train/train_v3.py` + `v3_losses.py` 监督 DAgger，非 PPO 奖励微调）：
  1. **第 1 步（火控头）**：先校准可靠性曲线；仍偏离则在 Real2Sim 新闭环数据上单独微调火控头。
  2. **第 2 步（残差头）**：仅当存在持续有符号到位误差时微调残差头，并在更新残差后刷新火控标签。
  3. **第 3 步（骨干）**：仅在估计误差显著时解冻编码器/GRU，并监控旧域不退化。

### AI-TASK-5：按需评估 OpenVINO 异步推理与实车 `.bbx` 诊断
- **触发条件**：实车联调中若发现视觉端到端 P95/P99 延迟偏高、CPU 温升过大，或串口 `rx_ts_ns` 出现明显成批抖动。
- **执行动作**：
  1. 基于实车 `.bbx` 与 `blackbox_inspect` / `calib_latency` 定位瓶颈；
  2. 若确有收益，将 `VisionPipeline` 拆分为异步推理流水线（采集时分配 `frame_seq`，丢弃乱序迟到帧，串行更新 `TargetSelector`）；
  3. 若实测 USB/串口存在严重成批粘包抖动，在 `CommsManager` 中基于协议 v2 的 `mcu_ts_us` 实现最小延迟滑窗时钟偏置追踪，替代标称 1 kHz 回推。

---

## 每次任务结束必做收尾

1. 跑 `ctest --test-dir REAL/build --output-on-failure`（以及受影响的 `SIM/tests/`），确保全部通过；
2. 更新 `REAL/project/agent/HANDOFF.md`、`PROGRESS.md`、`TEST_RESULTS.md`（如有架构决策同步追加 `DECISIONS.md`）；
3. 保持 `REAL/docs/` 仅维持这 6 份人类文档，不新增零散 Markdown。
