# REAL 实机部署交接（Handoff）

更新于：2026-12-19

## 1. 当前断点

- **上位机软件与 Real2Sim 底座全部就绪（TASK-001 ~ TASK-029 完成）**：
  - 6 大核心模块（`common` / `vision` / `comms` / `policy` / `control` / `telemetry`）、`real_aim_app` 100 Hz 主控及全部标定/辨识/可视化工具编译通过，`ctest` **8/8 PASS**。
  - 安全链修复（TASK-023）、Rerun 无阻塞修复（TASK-024）、协议 v2 兼容层 + 1 kHz IMU 历史队列 + `gimbal_sysid` 高频扫频（TASK-022/025）、分轴 `ff_yaw / ff_pitch` + 图内解析速度前馈导出 CLI（TASK-026）、有界短时盲跟与 PnP 消歧（TASK-027）、显式 `IDLE/AUTO_AIM` 状态机（TASK-028）及 `SIM/` Real2Sim 底座（TASK-029）均已完成并通过离线自检。
- **部署模型**：当前默认 `Model A v4.1-fix`（`model/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx`，78 维观测 / 685 维隐状态，单线程 CPU ORT `~0.63 ms`）；配置文件 `configs/robot_calib.yaml` 默认保持 `protocol_version: 1` 以向后兼容当前下位机。
- **文档已完成整理**：`REAL/docs/` 已清理旧文档并精简为 6 份编号文档；`REAL/project/agent/` 已独立建档，与 `SIM/project/agent/` 分离。

## 2. 当前阻塞点（等待同步至小电脑 + 实车/下位机输入）

目前软件侧暂无阻塞 Bug（实车 Pitch 限位 `[-24.0°, +28.0°]` 已在本机 `robot_calib.yaml`、`gimbal_sysid.cpp` 与两处单测完成对齐并通过 `ctest` 8/8 与 `calib_preflight_check` 0 errors），只需将最新代码同步到小电脑重新编译即可开展实测：
1. **实车采集数据**（见 [docs/04_MY_FIELD_TODO.md](../../docs/04_MY_FIELD_TODO.md)）：
   - `gimbal_sysid --mode all --enable-hf` 实测数据与 `sysid_report.yaml`（核实真实纯延迟、二阶带宽/阻尼、`0.9 Hz` 振荡与 `10.9 Hz` 模态）；
   - `240 fps` 慢动作实测 `trigger_to_exit_delay_ms`、连续 30–50 发弹速分布、`2/4/6 m` 实弹落点与散布；
   - 补齐 `configs/robot_calib.yaml` 中尚未标定为 `true` 的 `calibration_status` 项。
2. **下位机固件升级**（见 [docs/05_MCU_SYNC_SPEC.md](../../docs/05_MCU_SYNC_SPEC.md)）：
   - 落地不对称静摩擦前馈（`+0.173 / -0.134 N·m`）、速度环重调（`Ki=0`）、协议 v2（CRC16-CCITT + 速度 FF 与 30 ms 衰减 + `fire_req_id` 单发去重 + 关闭旧差分低通前馈）。

## 3. 下一位 AI 接手步骤

1. 先确认用户是否已带回**实车 `sysid_report.yaml` / `.bbx` / 实弹笔记**或**下位机 v2 联调结果**。
2. 具体可执行的 AI 任务清单见 [docs/06_AI_NEXT_TASKS.md](../../docs/06_AI_NEXT_TASKS.md) 与 [TASK_PLAN.md](TASK_PLAN.md)。
3. 任何代码或配置改动完成后，务必执行 `ctest --test-dir REAL/build --output-on-failure` 并把实测结果追加到 [TEST_RESULTS.md](TEST_RESULTS.md)。
