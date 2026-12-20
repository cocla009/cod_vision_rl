# REAL 测试与验证记录

更新于：2026-12-20  
> 原则：仅记录实际执行过的测试与验证；未在实车执行过的项目明确标注在“未实车验证项”中。

## 1. 离线构建与单元测试汇总

| 日期 | 里程碑 / 范围 | 环境 | 结果 | 关键实测指标 |
| --- | --- | --- | --- | --- |
| 2026-12-16 | TASK-001 ~ TASK-004 核心六模块 + 真模型推理 | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, ORT 1.26.0, OpenVINO 2025.3.0 | `PASS (7/7)` | `v3_final_ff12_tuned.onnx` 200 步推理 avg `0.598 ms` / P99 `0.656 ms`；`yolov5.xml` 1440×1080 CPU avg `5.404 ms` |
| 2026-12-16 | TASK-005 ~ TASK-012 标定与诊断工具链 | 同上 + OpenCV 4.5.4 | `PASS (8/8)` | `calib_camera` 合成 RMS `0.210 px`；`calib_handeye` 旋转恢复误差 `0.0396°`；`calib_latency` 合成偏置误差 `< 0.01 ms`；1440×1080 实时棋盘格检测 `< 10 ms` |
| 2026-12-17 | TASK-013 ~ TASK-014 Rerun 推流与 3D 敌方建模 | 同上 + `py_compile` | `PASS (8/8)` | 本地回环 UDP 1 帧 + 3000 B JPEG 3 分片逐字节一致；`rerun_viewer.py --verify-bbx` 464 B 布局与 4 板重建误差 `< 1e-3` |
| 2026-12-18 | TASK-022 ~ TASK-028 安全链 / Rerun 无阻塞 / `gimbal_sysid` 高频 / 协议 v2 / 分轴重导 / 短时盲跟 / 状态机 | 同上 + `airplan_SIM` Python | `PASS (8/8)` | `ctest --test-dir REAL/build` 8/8 PASS；`export_v3_onnx_cli.py` 10 步 PyTorch vs ONNX parity 误差 `< 1e-4`；C++ vs SIM 闭环等价校验通过 |
| 2026-12-18 | TASK-029 Real2Sim 底座（跨 `SIM/`） | `~/miniconda3/envs/airplan_SIM/bin/python` + `ctest` | `PASS` | `SIM/tests/test_real2sim_foundation.py` 4/4 PASS（1 ms 子步延迟、非对称静摩擦、15 Hz 加计 LPF、1 kHz 频域峰值提取）；`eval_real2sim_diag.py` 烟雾跑通；`ctest` 8/8 PASS |
| 2026-12-19 | Pitch 物理限位对齐（`[-24.0°, +28.0°]`） | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, ORT 1.26.0, OpenVINO 2025.3.0 | `PASS (8/8)` | 更新 `robot_calib.yaml`、`gimbal_sysid.cpp`、`common_standalone_check.cpp`、`test_control_module.cpp`；编译 0 警告，`ctest` 8/8 PASS，`calib_preflight_check` `errors=0`（`safety.pitch Option-A bounds valid`） |
| 2026-12-19 | P0 上位机协议 v2 速度前馈 (`aux_ff`) 与 `fire_req_id` 全链路接线 | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, ORT 1.26.0, OpenVINO 2025.3.0 | `PASS (8/8)` | `OnnxRuntimeBackend` 支持 3/4 输出自动识别（3-out vs 4-out parity `0.00e+00`）；`PolicyRunner` 透传并限幅 `aux_ff`（`±3.0/±2.0 rad/s`）；`main.cpp` 接入 `send_command_with_ff` + 单调非零 `fire_req_id` + v2 状态日志；新增 `aux_ff_propagation_and_safety`、`v2_aux_dry_run` 与 `McuV2Status` 校验，`ctest` 8/8 PASS，`calib_preflight_check` `errors=0` |
| 2026-12-20 | AI-TASK-0：`REAL/tools/` 四大配套工具 v1/v2 双模适配（`gimbal_sysid`、`comms_test_tool`、`calib_handeye`、`calib_imu_encoders`） | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, ORT 1.26.0, OpenVINO 2025.3.0 | `PASS (8/8)` | 公共层新增 `to_v1_payload` / `pop_payload_compat`（`comms_manager.cpp` 私有投影替换）；`gimbal_sysid` 支持 `--protocol 1|2`、`--enable-ff` 正弦/扫频解析速度前馈（扫频段按乘积求导含 0.5 s 余弦窗及其导数，首尾前馈归零；硬限幅 Yaw `±3.0` / Pitch `±2.0 rad/s`，`fire` 恒 0，`meta.json` 与 `tx_cmd.csv` 补齐 v2/FF 字段）；`comms_test_tool` 支持 v2 收发、`fire_req_id` 递增、`crc` 诊断与 `[DIAG][CRC_ERROR]`；`calib_handeye` / `calib_imu_encoders` 支持 v2 解析与离线模拟帧；`cmake --build REAL/build` 0 错误，`ctest` 8/8 PASS；离线实测 `comms_test_tool --offline-demo --protocol 2 --duration-s 0.5`：`rx_frames_ok=221`、`rx_crc_errors=0`、`crc=0`、`status(fric=1 feed=1 ff=1)`、自检 PASS；`calib_imu_encoders --offline-demo --protocol 2 --mode static --duration-s 0.5`：`samples=500`、偏置读数正确；`gimbal_sysid --help` 含 `--protocol` / `--enable-ff`；`calib_preflight_check` `errors=0` |

## 2. 实车实测数据（裸机基线）

- **2026-12-19 裸机全量 `gimbal_sysid`（`REAL/logs/sysid/sysid_real2sim_bare_20261219_172100/sysid_report.yaml`，v1 协议）**：
  - **采集完整性**：`rx_hz=1000.32 Hz`、`tx_hz=100.00 Hz`，`eof_err=0`、`seq_gaps=0`、`non_finite=0`、`aborted=false`（全部 25 阶段完成）；静止抖动 Yaw `0.040°`、Pitch `0.023°`。
  - **Yaw 动力学**：二阶拟合 $R^2=0.9972$（RMSE `0.57°`），`pure_delay_ms=34.3 ms`（阶跃 `54.6 ms`），`wn=11.57 rad/s`、**`zeta=0.369`**（欠阻尼，阶跃超调 **`23.6%`**、调节时间 `977 ms`），`v_max=2.13 rad/s`，**`deadzone=0.35°`**；正弦 1.5 Hz 增益 `1.70×`，1.5~3.0 Hz 滞后 **`89~117 ms`**。
  - **Pitch 动力学**：二阶拟合 $R^2=0.9994$（RMSE `0.20°`），`pure_delay_ms=14.8 ms`（阶跃 `18.4 ms`），`wn=43.44 rad/s`、**`zeta=0.470`**（阶跃超调 `16.9%`、调节时间 `267 ms`），`v_max=5.53 rad/s`，`deadzone≈0°`；0.5~3.0 Hz 正弦滞后 **`8~14 ms`**（3.0 Hz 增益 `1.42×`）。
  - **1 kHz 机械模态实锤**：Yaw 扫频在 **`10.5 Hz`** 出现高相干性结构谐振峰（`coherence=0.957`，自由衰减 `10.0 Hz` / `zeta=0.021`）；Pitch 在 `6.6 Hz` 闭环增益峰 `+3.86 dB`，且在 `10.5 Hz` 存在耦合峰（`coherence=0.930`）。
- **前期摸底机械与传感器基线**：
  - 静摩擦约 `+0.173 / -0.134 N·m`；Pitch 物理限位（原始陀螺，2026-12-19 实车复核）抬头最高 `-28.0°` ~ 低头最低 `+24.0°`（标准系 `[-24.0°, +28.0°]`）。
  - 视觉与 IMU：相机 `~88 Hz`、曝光 `2000 µs`；IMU `1 kHz`、加速度计 `15 Hz` LPF；视觉龄期偏置初标 `vision_age_bias_ms: 7.206`。
  - 发弹与裁判系统：未接裁判系统时固定回报 `v_prev = 23.5 m/s`、`heat = 100`；拨弹盘 `20 Hz / 5400 RPM`。

## 3. 未实车验证项（待上车补齐）

- 海康真实相机在最新安全链与状态机下的长时间实车稳定性；
- 下位机改造后（静摩擦前馈 + 阻尼重调 + `10.5 Hz` notch + 协议 v2 速度 FF）的 `gimbal_sysid` 复测（当前仅完成 `gimbal_sysid` / `comms_test_tool` / `calib_handeye` / `calib_imu_encoders` 的 v2 离线/单测回归，未接实车）；
- 协议 v2（USB CDC / 高波特率）下位机联调、主机速度前馈 `0.5→1.0` 实车复测与 `fire_req_id` 单发去重实弹验证；
- `240 fps` 慢动作实测 `trigger_to_exit_delay_ms`、连续 30–50 发实弹弹速分布、2/4/6 m 分距落点与散布；
- `calib_preflight_check --strict` 全 10 项 `calibration_status: true` 通过。
