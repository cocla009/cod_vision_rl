# REAL 测试与验证记录

更新于：2026-12-19  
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

## 2. 实车前期摸底数据（用于当前基线）

- **串口与云台滞后基线**：Yaw 闭环总滞后约 `60~90 ms`（高动态可达 `90~100 ms`），Pitch 约 `30~40 ms`；外环 `kp=0.20` 接近稳定上限（`0.28` 出现 `0.9 Hz、±4~5°` 振荡）。
- **机械非理想特性**：实测不对称静摩擦约 `+0.173 / -0.134 N·m`，存在 `10.9 Hz` 机械模态；Pitch 物理限位（原始陀螺，2026-12-19 实车复核）抬头最高 `-28.0°` ~ 低头最低 `+24.0°`（标准系 `[-24.0°, +28.0°]`）。
- **视觉与 IMU**：相机 `~88 Hz`、曝光 `2000 µs`；IMU `1 kHz`、加速度计 `15 Hz` LPF；视觉龄期偏置初标 `vision_age_bias_ms: 7.206`。
- **发弹与裁判系统**：未接裁判系统时固定回报 `v_prev = 23.5 m/s`、`heat = 100`；拨弹盘 `20 Hz / 5400 RPM`。

## 3. 未实车验证项（待上车补齐）

- 海康真实相机在最新安全链与状态机下的长时间实车稳定性；
- `gimbal_sysid --mode all --enable-hf` 实车全量辨识与 `10.9 Hz` 模态相干性确认；
- 协议 v2（USB CDC / 高波特率）下位机联调、主机速度前馈 `0.5→1.0` 实车复测与 `fire_req_id` 单发去重实弹验证；
- `240 fps` 慢动作实测 `trigger_to_exit_delay_ms`、连续 30–50 发实弹弹速分布、2/4/6 m 分距落点与散布；
- `calib_preflight_check --strict` 全 10 项 `calibration_status: true` 通过。
