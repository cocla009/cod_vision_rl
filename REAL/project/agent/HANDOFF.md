# REAL 实机部署交接（Handoff）

更新于：2026-12-20

## 1. 当前断点

- **AI-TASK-0 已完成（2026-12-20）**：`REAL/src/comms/protocol.hpp/.cpp` 新增 `to_v1_payload` / `pop_payload_compat`，`REAL/tools/` 下 `gimbal_sysid`、`comms_test_tool`、`calib_handeye`、`calib_imu_encoders` 均支持 v1/v2 双模；`gimbal_sysid` 支持 `--protocol 1|2` 与 v2 `--enable-ff`（正弦/扫频解析速度前馈，硬限幅 Yaw `±3.0` / Pitch `±2.0 rad/s`，`fire` 恒 0），`meta.json` / `tx_cmd.csv` 追加 v2 与 FF 字段；新增 comms/tools 单测回归，`ctest` 8/8 PASS（详见 `TEST_RESULTS.md`）。
- **上位机软件与 Real2Sim 底座全部就绪（TASK-001 ~ TASK-029 完成）**：
  - 6 大核心模块（`common` / `vision` / `comms` / `policy` / `control` / `telemetry`）、`real_aim_app` 100 Hz 主控及全部标定/辨识/可视化工具编译通过，`ctest` **8/8 PASS**。
  - 安全链修复（TASK-023）、Rerun 无阻塞修复（TASK-024）、协议 v2 兼容层 + 1 kHz IMU 历史队列 + `gimbal_sysid` 高频扫频（TASK-022/025）、分轴 `ff_yaw / ff_pitch` + 图内解析速度前馈导出 CLI（TASK-026）、有界短时盲跟与 PnP 消歧（TASK-027）、显式 `IDLE/AUTO_AIM` 状态机（TASK-028）及 `SIM/` Real2Sim 底座（TASK-029）均已完成并通过离线自检。
- **部署模型**：当前默认 `Model A v4.1-fix`（`model/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx`，78 维观测 / 685 维隐状态，单线程 CPU ORT `~0.63 ms`）；配置文件 `configs/robot_calib.yaml` 默认保持 `protocol_version: 1` 以向后兼容当前下位机。
- **文档已完成整理**：`REAL/docs/` 已清理旧文档并精简为 6 份编号文档；`REAL/project/agent/` 已独立建档，与 `SIM/project/agent/` 分离。

## 2. 当前阻塞点（裸机 SysID 已完成，等待下位机改造与实弹测量）

目前软件侧无阻塞 Bug（Pitch 限位 `[-24.0°, +28.0°]` 已对齐并推送至 `origin/main` `8ebd434`），且**已完成裸机全量 `gimbal_sysid` 采集与拟合**（`REAL/logs/sysid/sysid_real2sim_bare_20261219_172100/sysid_report.yaml`：Yaw 纯延迟 `34.3 ms` / `zeta=0.369` / 超调 `23.6%` / 死区 `0.35°` / 正弦滞后 `89~117 ms`；Pitch 纯延迟 `14.8 ms` / `zeta=0.470` / 正弦滞后 `8~14 ms`；高相干性实锤 `10.5 Hz` 机械结构谐振峰 `coh=0.957`）。下一步依赖两项输入：
1. **实车剩余采集数据**（见 [docs/04_MY_FIELD_TODO.md](../../docs/04_MY_FIELD_TODO.md)）：
   - `240 fps` 慢动作实测 `trigger_to_exit_delay_ms`、连续 30–50 发弹速分布、`2/4/6 m` 实弹落点与散布；
   - 下位机改造完成后复测 `gimbal_sysid --mode all --enable-hf --tag v2_ff_1p0` 拿到最终残余滞后；
   - 补齐 `configs/robot_calib.yaml` 中尚未标定为 `true` 的 `calibration_status` 项。
2. **下位机固件升级**（见 [docs/05_MCU_SYNC_SPEC.md](../../docs/05_MCU_SYNC_SPEC.md)）：
   - 落地不对称静摩擦前馈（`+0.173 / -0.134 N·m`）、速度环提阻尼重调（`Ki=0`，超调 `<5%`）、`10.5 Hz` 二阶 notch、协议 v2（CRC16-CCITT + 速度 FF 与 30 ms 衰减 + `fire_req_id` 单发去重 + 关闭旧差分低通前馈）。

## 3. 下一位 AI 接手步骤

1. 先确认用户是否已带回**实车 `sysid_report.yaml` / `.bbx` / 实弹笔记**或**下位机 v2 联调结果**；工具侧 v1/v2 双模已就绪，可直接用 `gimbal_sysid --protocol 2 --enable-ff` 做下位机 v2 复测。
2. 具体可执行的 AI 任务清单见 [docs/06_AI_NEXT_TASKS.md](../../docs/06_AI_NEXT_TASKS.md) 与 [TASK_PLAN.md](TASK_PLAN.md)，下一步为 `AI-TASK-1 ~ 5`（等待实车/下位机输入）。
3. 任何代码或配置改动完成后，务必执行 `ctest --test-dir REAL/build --output-on-failure` 并把实测结果追加到 [TEST_RESULTS.md](TEST_RESULTS.md)。
