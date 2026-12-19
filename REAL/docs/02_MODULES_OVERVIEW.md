# 02. 所有模块汇总（`REAL/` 代码与工具清单）

> 更新日期：2026-12-19 ｜ 当前离线单测：`ctest` **8/8 PASS**

## 1. 六大核心业务库 + 主程序

| 模块目录 | CMake 目标 | 核心职责 | 当前状态 |
| --- | --- | --- | --- |
| `src/common/` | `real_common` | 纯值语义数据包（`VisionPacket` / `RobotState` / `PolicyOutput` / `GimbalCommand` / `BlackBoxFrame`）与 `robot_calib.yaml` 解析；零 OpenCV/推理/硬件依赖 | Verified |
| `src/vision/` | `real_vision` | 海康 MVS 相机驱动、OpenVINO YOLOv5/YOLO11 4-KP 检测、亚像素灯条 PCA 精修、`tiny_resnet.onnx` 分类兜底、去畸变 + 全板外推 + IPPE PnP + 重力约束 1-DoF 优化 + 同 ID 双板 90° 消歧 + 无锁换色 + 节流调试快照 | Verified（海康待实车长测） |
| `src/comms/` | `real_comms` | 协议 v1（74 B / 18 B，默认兼容）与 v2（90 B / 34 B，CRC16 + 速度 FF + `fire_req_id`）流式解包、IMU 外参/去偏/向心补偿、15 Hz 加计 LPF、1 kHz IMU 历史队列曝光插值、编码器/弹速过滤、POSIX 串口与断线重连 | Verified（v2 待下位机联调） |
| `src/policy/` | `real_policy` | 78 维 `obs` 拼装与缩放、ONNXRuntime 单线程推理、685 维隐状态维护、显式 `inference_valid`、5 步发弹冷却、有界短时遮挡接力（`0~50 ms` 持帧 → `50~250 ms` 相对衰减盲跟禁火 → `>300 ms` 清状态） | Verified |
| `src/control/` | `real_control` | 惯性系增量解码、`aim_trim`、单拍步长限幅、Option A 相对底盘俯仰软/硬限位、单源视觉年龄、20 Hz 发弹硬锁、热量/颜色/视觉独立门控、5 级安全降级 | Verified |
| `src/telemetry/` | `real_telemetry` | 无锁 SPSC `.bbx` 黑匣子异步落盘、滑动窗口延迟分位统计、零阻塞覆写槽 `RerunBridge` UDP 分片推流 | Verified |
| `src/app/main.cpp` | `real_aim_app` | 100 Hz 星型主循环、显式 `IDLE / AUTO_AIM` 状态机、发送前截止期复核；支持真机、`--no-camera`、`--dry-run`、`--virtual-mcu + --video`、Rerun 推流与 `SIGINT` 安全释放 | Verified |

## 2. 配套工具集（`REAL/tools/`，C++ 可执行文件均在 `REAL/build/`）

| 分类 | 工具名称 | 用途 |
| --- | --- | --- |
| **标定与体检**<br>`tools/calib/` | `calib_camera` | 相机内参/畸变两阶段标定（实时质量评估 HUD + 离线计算） |
| | `calib_imu_encoders` | IMU 静态零偏、引导式 3 阶段方向符号核验、编码器机械零位标定 |
| | `calib_handeye` | 静止棋盘格 + IMU 四元数同步采集与手眼旋转 `R_pitch_from_camera` 求解 |
| | `calib_handeye_verify` | 静态已知距离装甲板测距、法向与 15° 倾角消除核验 |
| | `calib_latency` | 基于 `.bbx` 分解全链路延迟、视觉-IMU 偏置（`vision_age_bias_ms`）与云台伺服滞后 |
| | `calib_preflight_check` | 上车前一键体检（文件、旋转矩阵正交性、安全限位、`--strict` 检查 10 项标定状态） |
| **通信联调**<br>`tools/comms/` | `comms_test_tool` | 串口双向收发测试、Hex 抓包与分层故障诊断（`OPEN_FAIL / RX_SILENCE / NO_SOF / EOF_ERROR / TX_ERROR`） |
| **系统辨识**<br>`tools/sysid/` | `gimbal_sysid` | 云台闭环激励信号发生器（阶跃、正弦、3~22 Hz 高频扫频 + 自由衰减）与 1 kHz 同步采样 |
| | `fit_gimbal_sysid.py` | 离线拟合 `sysid_report.yaml`（纯延迟、二阶带宽/阻尼、各频点滞后、1 kHz 模态 PSD/FRF） |
| **可视化复盘**<br>`tools/viz/` | `rerun_viewer.py` | 局域网跨机实时 2D/3D 调试看图（原图/识别图 + 曲线 + 3D 敌方建模）与 `.bbx` 离线回放 |
| | `blackbox_inspect` | `.bbx` 离线全链路诊断摘要（频率/抖动/延迟/开火间隔/热量）并导出 CSV |
| | `vision_debug_viewer` | 离线单图叠加灯条、外推全板框、`p_body` 与 Top-3 槽位检查 |
| **仿真等价**<br>`tools/sim_verify/` | `sim_closedloop_bridge` + `verify_sim_closedloop.py` | 用 `SIM/` 仿真环境直接驱动 REAL C++ 策略与护栏，核对逐拍观测/动作与闭环命中率一致性 |

## 3. 配置与模型资产

- **唯一配置源**：`REAL/configs/robot_calib.yaml`（模型选择、内参、外参、时序、安全限位、通信协议开关与 10 项 `calibration_status`）。
- **RL 策略模型**：`REAL/model/v4_model_a_v41_fix/`（`v3_final_ff12_tuned.onnx`、`v3_final.onnx`、`v3_final.pt`）。
- **视觉模型**：`REAL/model/vision/`（`yolov5.xml/.bin`、`yolo11.xml/.bin`、`tiny_resnet.onnx`，溯源见 `SOURCES.md`）。
