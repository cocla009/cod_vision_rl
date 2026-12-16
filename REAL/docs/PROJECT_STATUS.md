# REAL 项目状态、测试记录与关键决策

> 最后更新：2026-12-16  
> 本文件只记录**实际状态、实测结果与已拍板的关键决策**；目标设计见 [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)，当前待执行任务见 [CURRENT_TASK.md](CURRENT_TASK.md)。

---

## 1. 当前进度总览

| 阶段 / 模块 | 状态 | 备注 |
| --- | --- | --- |
| `configs/robot_calib.yaml` | `Verified` | schema v2，PyYAML 与 `real_common` 加载校验通过；各 `calibration_status` 项待实车标定 |
| `src/common/` (`real_common`) | `Verified` | TASK-001 完成：公共结构体 + 全量 `CalibConfig` 已抽离，零 OpenCV/OpenVINO/MVS 依赖 |
| `src/vision/` (`real_vision`) | `Verified` | TASK-001 + TASK-004 完成：OpenVINO 2025.3.0 C++ Runtime 已安装于 `/home/cocla009/tools/env/openvino`，`sp_vision_25` 权重落盘至 `model/vision/` 并逐行核验源码；`yolov5`/`yolo11` 真模型推理与 `tiny_resnet` 分类器自检通过，离线 9 项子测试全过（实车海康相机待装车实测） |
| `src/policy/` (`real_policy`) | `Verified` | TASK-002 完成：78 维观测拼装、ONNXRuntime 后端（已安装 ONNXRuntime 1.26.0 C++ SDK 于 `/home/cocla009/tools/env/onnxruntime`，真实 `v3_final_ff12_tuned.onnx` 200 步推理测试通过）/OpenVINO 备后端桩、685 维隐状态与 5 步发弹冷却；离线 6/6 子测试通过 |
| `src/control/` (`real_control`) | `Verified` | TASK-002 完成：动作解码/偏置/单拍限幅/Option A 俯仰限位、5 级安全门控、6 重火控门控与视觉丢失降级；离线 5/5 子测试通过 |
| `src/telemetry/` (`real_telemetry`) | `Verified` | TASK-002 完成：64 字节 `.bbx` 文件头、非阻塞有界环形队列、后台写盘线程、滑动窗口延迟统计与静默模式；离线 3/3 子测试通过 |
| `src/comms/` (`real_comms`) | `Verified` | TASK-003 完成：协议编解码/CRC16-CCITT、流式粘包断包解析、IMU 外参/去偏/缩放/向心差值补偿、四元数姿态与 `g_body`、编码器与弹速过滤、POSIX `termios` 串口与后台 RX/重连线程；离线 `comms_module` 6/6 子测试通过（仅链接 `real_common` + `Threads`） |
| `src/app/main.cpp` (`real_aim_app`) | `Verified` | TASK-003 完成：100 Hz 星型主控薄壳、命令行参数、信号安全退出、`--dry-run` 合成 MCU 流离线冒烟（退出码 0，摘要完整，30 拍 30 帧写入）；离线集成 `app_integration` 1/1 通过 |
| `tools/`（标定与诊断工具集） | `Verified` | TASK-005/006 完成：6 个命令行工具 `calib_preflight_check` / `calib_camera` / `calib_imu_encoders` / `calib_handeye_verify` / `blackbox_inspect` / `calib_latency`，按最小依赖链接并通过 `tools_module` 6/6 离线端到端测试 |

---

## 2. 验证与测试记录

> 原则：未亲自执行的验证不得标为通过；每条记录注明范围与当前限制。

| 日期 | 范围 | 环境 / 选项 | 结果 | 说明 |
| --- | --- | --- | --- | --- |
| 2026-12-16 | `configs/robot_calib.yaml` 语法与 ONNX 烘焙标量一致性 | Python `yaml.safe_load` + `onnx` | `PASS` | `v3_final_ff12_tuned.onnx` 输入 `[1,78]/[1,1,685]`、`opset 17`、`cam_off`/`fire_tau` 全部一致 |
| 2026-12-16 | TASK-001：`real_common` + `real_vision` 编译与 `ctest` | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, `REAL_VISION_WERROR=ON`, 自定义 `opencv_root` (`LD_LIBRARY_PATH`) | `PASS (2/2)` | 零警告编译通过；`common_standalone` PASS（无 OpenCV）；`vision_module` 7/7 子测试全过（角点外推误差 `5.36e-5%`、PnP 符号/15°倾角消除/Top-3/延迟/切换/退化输入）；未测项：海康真实相机与 OpenVINO YOLO 推理 |
| 2026-12-16 | TASK-002：`real_policy` + `real_control` + `real_telemetry` 编译与 `ctest` | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, `REAL_VISION_WERROR=ON`, 自定义 `opencv_root` (`LD_LIBRARY_PATH`)；ONNXRuntime 1.26.0 C++ SDK 安装于 `/home/cocla009/tools/env/onnxruntime` 并通过 `-DONNXRUNTIME_ROOT=...` 启用 `REAL_HAVE_ONNXRUNTIME` | `PASS (5/5)` | 零警告编译通过；`common_standalone` / `vision_module` / `policy_module` / `control_module` / `telemetry_module` 5/5 全过；`policy_module` 6/6（含真实 `v3_final_ff12_tuned.onnx` 200 步推理：全部输出有限、`h_out` 随步演化非零，延迟 avg=0.598 ms / P50=0.592 ms / P95=0.632 ms / P99=0.656 ms / Max=0.664 ms，均满足 <1.5 ms 预算）、`control_module` 5/5、`telemetry_module` 3/3；红线检查：三库互相零 include/零互链、不链接 OpenCV、`system_clock` 0 处；未测项：OpenVINO 备后端（当前为桩） |
| 2026-12-16 | TASK-003：`real_comms` + `real_aim_app` + 全链路集成 | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, `REAL_VISION_WERROR=ON`, ONNXRuntime 1.26.0 已启用, 自定义 `opencv_root` (`LD_LIBRARY_PATH`) | `PASS (7/7)` | 零警告编译；`vision_module` / `common_standalone` / `policy_module` / `control_module` / `telemetry_module` / `comms_module` / `app_integration` 7/7 全过；`comms_module` 6/6（CRC16 标准校验值 `0x29B1`、上行 72 B 载荷/80 B 帧与下行 16 B 载荷/24 B 帧（见 ADR-004）、粘包/断包/噪声恢复、IMU 外参/向心补偿误差 <1e-5、四元数与 `g_body` 符号、编码器/弹速过滤、MockTransport 异步回环与断线重连）；`app_integration` 1/1（30 拍全链路，30 帧合法 `HOST_TO_MCU` CRC 全过，`.bbx` 读回 30 帧帧号/时间戳单调递增）；`real_aim_app --dry-run --steps 30 --session-tag smoke` 退出码 0（ticks=30，policy ready=1，blackbox written=30/dropped=0，infer_ms P50=2.675/P99=5.478/Max=5.692，comms tx=31/rx_ok=278/CRC/EOF=0），测试日志已清理；红线：`real_comms` 零跨业务 include、不链 OpenCV/ORT，`system_clock` 0 处；未测项：物理串口实车联调、实车海康相机/OpenVINO YOLO |
| 2026-12-16 | TASK-004：OpenVINO Runtime + `sp_vision_25` 权重落地 + YOLO/Classifier 真模型推理 | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, `REAL_VISION_WERROR=ON`；ONNXRuntime 1.26.0 已启用；OpenVINO 2025.3.0 安装于 `/home/cocla009/tools/env/openvino` 并使用 `-DOpenVINO_DIR=.../runtime/cmake`；验收命令 LD_LIBRARY_PATH | `PASS (7/7)` | 零警告编译；CMake 输出 `real_vision: OpenVINO runtime found - YOLO backend enabled`；`vision_module` 9/9：Test 8 加载 `model/vision/yolov5.xml` 对 `sp_vision_25` demo 帧（commit `bd9f5e79...`，1440x1080）检出 1 块 BLUE/SENTRY/SMALL 装甲（conf=0.798），角点顺序 TL.x<TR.x、TL.y<BL.y 全通过，50 帧 1440x1080 CPU 延迟 `avg=5.404 ms / P50=5.424 / P95=5.793 / Max=6.085`（LATENCY 模式，≤12 ms 目标）；黑图无崩溃且输出有限；可选 `yolo11.xml` 检出 1 块且有限；Test 9 `tiny_resnet.onnx` 加载与单次推理通过（conf=0.999919/0.999862 有限）；`comms_module` / `app_integration` 等其余 6 项保持通过；`model/vision/SOURCES.md` 记录仓库/commit/大小/SHA256/输入输出与颜色类别索引表；红线：`real_common` 无 OpenCV/OpenVINO、`src/` 零 `system_clock`；未测项：实车海康相机采集与动态实车场景 |
| 2026-12-16 | TASK-005：`REAL/tools/` 5 个标定/诊断工具 + `tools_module` 离线测试 | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, `REAL_VISION_WERROR=ON`, ONNXRuntime 1.26.0, OpenVINO 2025.3.0 `-DOpenVINO_DIR=.../runtime/cmake`, 验收 LD_LIBRARY_PATH | `PASS (8/8)` | 零警告 clean rebuild；`ctest -V` 8/8 全过（`vision_module` 9/9、`common_standalone`、`policy_module` 6/6、`control_module` 5/5、`telemetry_module` 3/3、`comms_module` 6/6、`app_integration` 1/1、`tools_module` 5/5）；`tools_module`：preflight 默认退出0（10 TODO、无 ERROR）/`--strict` 退出1，`calib_camera` 合成 8 张棋盘格 RMS=0.210067 px、fx=906.031/fy=905.950（真值900，误差<5%），`calib_imu_encoders` static 离线反推 gyro_bias=[0.0123,-0.0045,0.0067]、accel_bias=[0.05,-0.08,0.12]、zero-offset 离线输出 yaw=0.1234/pitch=-0.0456，`calib_handeye_verify` 对 `sp_vision25_demo_frame100.jpg` 成功检出（自动蓝色）并输出 `p_body_m/cos_inc/n_body/t_body`，`blackbox_inspect` 复盘 40 帧（含 2 次间隔 50 ms 开火→fire_count=2、fire_avg_hz=20、min_interval=50 ms、epoch_switch=1）并导出 CSV 40 行；红线：`tools/` 与 `src/` 零 `system_clock`，各工具链接仅最小库（preflight=real_common、camera=real_common+OpenCV、imu=real_comms、handeye=real_vision、blackbox=real_telemetry）；测试临时文件已自动清理；未测项：实车相机/串口现场标定 |
| 2026-12-16 | TASK-006：`calib_latency` 全链路延迟标定工具 + 合成延迟测试 | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, `REAL_VISION_WERROR=ON`, ONNXRuntime 1.26.0, OpenVINO 2025.3.0, 验收 LD_LIBRARY_PATH | `PASS (8/8)` | 零警告 clean rebuild；`calib_latency` 仅链接 `real_telemetry`（传递 `real_common`），无 OpenCV/ORT/OpenVINO；`calib_latency` 支持 `--mode all|code|vision-imu|gimbal-cmd|fire`：code 统计 loop/infer/imu_age/vision_new_frame_age 分位与预算，vision-imu 互相关+抛物线插值反推 `vision_age_bias_ms`，gimbal-cmd 互相关总滞后+闭式一阶伺服拟合反推 `host_to_mcu_ms` 与 `tau_motor_ms`，fire 统计 cmd.fire→v_prev 变化间隔并提示 240fps 慢动作标定；合成 300 帧 @100Hz（含 ±18ms 视觉时间戳偏置、纯通信延迟 6ms + 电机 15ms、2 次开火延迟 60ms）反推实测 `vision_age_bias_ms=18.0002 ms`（真值 18.0，误差 0.0002 < 2.5 ms）、`host_to_mcu_ms=6 ms`（真值 6.0，误差 < 3.0 ms），`tools_module` 6/6 通过；全套 CTest 8/8 通过；红线：`tools/` 与 `src/` 零 `system_clock`，测试临时 `.bbx` 已清理；未测项：实车 240fps 慢动作发弹标定与实车云台激励录制 |
| 2026-12-16 | TASK-007：标定工具 4 项精度/契约缺陷修复与回归测试 | Linux GCC C++17, `ENABLE_HIK_CAMERA=OFF`, `REAL_VISION_WERROR=ON`, ONNXRuntime 1.26.0, OpenVINO 2025.3.0, 验收 LD_LIBRARY_PATH | `PASS (8/8)` | 零警告 clean rebuild；Fix1 `calib_camera` YAML 输出改为 `resolution_px: [W, H]`（回归断言含 `resolution_px:` 且无 `width_px:`）；Fix2 `calib_latency` 伺服拟合改用 `t_{k-1}-tau_d` 消除 1 拍因果偏置，互相关仅搜非负 lag 核对因果性（合成实测 `total_lag_ms=27.6115 > 0`）；Fix3 `vision-imu` 优先使用 `rx_ts_ns`（严格单调去重）避免 IMU 龄期偏置；Fix4 `calib_imu_encoders` `zero-offset` 改用 `sin/cos` 圆均值、`static` 反推 `accel_bias_ms2` 计入 `accel_scale` 逐元素除法；Fix5 `calib_handeye_verify` `true_p_m` 标注 `(relative to camera optical center)`；更新合成 300 帧严格因果序列（rx age=3ms、视觉时间戳偏置 +18ms、纯延迟 6ms/一阶 15ms、2 次开火 60ms）实测 `vision_age_bias_ms=18 ms`（真值 18.0 ms，误差 < 2.5 ms）、`host_to_mcu_ms=6 ms`（真值 6.0 ms，误差 < 2.5 ms）；`tools_module` 6/6、全 CTest 8/8 PASS；红线：`src/` 与 `tools/` 零 `system_clock`，工具最小链接未变；未测项：合成序列外的 ±π 编码器实车边界场景 |

---

## 3. 轻量级架构决策记录（ADR）

### REAL-ADR-001：星型 100 Hz 架构与纯结构体接口
- **状态**：`Accepted`（2026-12-16）
- **决策**：采用 `common/` + 5 个彼此零依赖业务库（`vision / comms / policy / control / telemetry`）+ 薄壳 `app/main.cpp`；模块间仅通过 `common/types.hpp` 中的值语义结构体通信。
- **依据**：便于人类一眼理解，也便于多会话/多 AI 并行开发单个模块而不互相破坏。
- **重新评估条件**：若未来单帧拷贝开销显著影响 100 Hz 实时性（当前结构体均 `< 2 KB`，拷贝 `< 1 µs`）。

### REAL-ADR-002：识别模块直接复用同济 `sp_vision_25` 模型，不做 EKF 跟踪
- **状态**：`Accepted`（2026-12-16）
- **决策**：直接复用 `sp_vision_25/assets/` 的 OpenVINO YOLO 4-KP 模型与 `tiny_resnet.onnx`，但去除 EKF，改为输出锁定 ID 的 Top-3 正面装甲板原始几何（经灯条→全板 `corners_norm` 外推与 15° 倾角水平投影）。
- **依据**：`Model A v4.1-fix` 已内置曝光对齐、四阶矩角速度与 Kalata-KF，外置 EKF 会引入相位滞后并与训练分布失配。
- **重新评估条件**：实车验证若发现 `sp_vision_25` 权重在特定光照下检出率不足，再考虑微调识别权重。

### REAL-ADR-003：`src/common/` 禁止依赖 OpenCV / 推理引擎 / 硬件 SDK
- **状态**：`Accepted`（2026-12-16）
- **决策**：将 `types.hpp`（公共结构体）与 `calib_config` 从 `src/vision/` 抽离至独立静态库 `real_common`，仅依赖标准库、`Eigen3`、`yaml-cpp`。
- **依据**：保证 `comms/`、`policy/`、`control/`、`telemetry/` 不必链接 OpenCV 即可独立编译测试，严格守住单向依赖红线 `C-01 / C-02`。

### REAL-ADR-004：`McuToHostPayload` 采用 72 B（总帧 80 B）
- **状态**：`Accepted`（2026-12-16）
- **决策**：按 `COMMS_MODULE_DESIGN.md` 中列出的全部字段（2B `seq` + 1B `enemy_color` + 1B `flags` + 17 × 4B `float`）定义紧凑上行载荷，`sizeof(McuToHostPayload) == 72`，帧长 = 8 B 帧封 + 载荷 = 80 B，并用 `static_assert` 锁定。
- **依据**：设计文档 / `CURRENT_TASK.md` 的文字写为 "60 字节、总帧 68 字节"，但同页结构体字段本身占用 72 字节（4 + 17×4 = 72）；`SensorCalibrator` 需要 `pitch_enc_raw_rad`、`v_prev_ms`、`heat_remaining` 等全部字段，无法压缩而不破坏功能，因此采用字段完整定义并以 `sizeof` 派生长度，避免头长度与实际载荷不一致。
- **重新评估条件**：若下位机固件需与旧版 60 B 协议兼容，需双方同步更新协议结构并重做 `comms_module` 测试。
