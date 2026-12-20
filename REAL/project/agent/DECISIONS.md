# REAL 实机部署架构决策记录（ADR）

更新于：2026-12-20

### REAL-ADR-001：星型 100 Hz 架构与纯结构体接口
- **状态**：`Accepted`（2026-12-16）
- **决策**：采用 `common/` + 5 个彼此零依赖业务库（`vision / comms / policy / control / telemetry`）+ 薄壳 `app/main.cpp`；模块间仅通过 `common/types.hpp` 中的值语义结构体通信。
- **依据**：结构清晰、易于独立单测与多会话并行维护；结构体 `< 2 KB`，拷贝开销 `< 1 µs`。

### REAL-ADR-002：识别复用同济 `sp_vision_25` 权重，不做外置 EKF
- **状态**：`Accepted`（2026-12-16）
- **决策**：复用 `sp_vision_25` 的 OpenVINO YOLOv5/YOLO11 4-KP 与 `tiny_resnet.onnx`，去掉外置 EKF，直接输出锁定 ID 的 Top-3 正面装甲板几何（全板外推 + 15° 倾角投影 + 同 ID 双板 90° 消歧）。
- **依据**：`Model A v4.1-fix` 已内置曝光对齐与 Kalata-KF，外置 EKF 会引入相位滞后并与训练分布失配。

### REAL-ADR-003：`src/common/` 零重依赖隔离
- **状态**：`Accepted`（2026-12-16）
- **决策**：`real_common` 仅依赖 C++17 STL、`Eigen3`、`yaml-cpp`，严禁依赖 OpenCV / OpenVINO / ONNXRuntime / MVS。
- **依据**：确保 `comms`、`policy`、`control`、`telemetry` 可独立编译与单测。

### REAL-ADR-004：串口协议演进（v1 极简帧默认兼容 + v2 CRC16 扩帧）
- **状态**：`Accepted`（2026-12-16 v1；2026-12-18 扩展 v2）
- **决策**：
  - **v1（默认，`protocol_version: 1`）**：`0xA5 + payload + 0x5A`（上行 74 B，下行 18 B），保证与现有下位机 100% 兼容。
  - **v2（`protocol_version: 2`）**：`0xA5 + version(0x02) + len + payload + CRC16-CCITT + 0x5A`（上行 90 B，下行 34 B），一次性补齐 CRC16、主机速度前馈、`fire_req_id` 单发去重、发弹确认、`status_flags` 与 `mcu_ts_us`。
- **带宽约束**：v2 上行 `90 B × 1000 Hz = 90 kB/s` 会占满 `921600 8N1` UART 的 `97.7%`，切换 v2 1 kHz 时优先使用 **USB CDC**。

### REAL-ADR-005：反双重补偿原则（延迟与前馈唯一预算）
- **状态**：`Accepted`（2026-12-18）
- **决策**：全链路延迟预算遵循 $T_{\text{total}} = T_{\text{comm}} + T_{\text{ZOH}} + T_{\text{servo\_residual}}$：
  1. 视觉龄期仅由 ONNX 内 `use_exp_align` 处理，绝不计入 `dt_aim_ff`；
  2. 曝光时刻插值的 `g_body` 仅用于 PnP 重力约束，绝不对送入 ONNX 的坐标做二次旋转；
  3. 协议 v2 主机解析速度前馈与下位机旧 F407 差分低通前馈**严格互斥**；
  4. 分轴 `ff_yaw / ff_pitch` 仅按当前生效方案实测的**残余滞后**重导，严禁与速度前馈叠加双重补偿。

### REAL-ADR-006：单源视觉年龄、显式 `inference_valid` 与有界短时遮挡接力
- **状态**：`Accepted`（2026-12-18）
- **决策**：
  - 所有视觉超时与开火门控统一从**最后一次有效曝光时刻**计算，88 Hz 对 100 Hz 的正常帧间复用不得刷新超时时钟；
  - `PolicyOutput` 增加显式 `inference_valid` 标志，禁止用零动作兼任有效标志；
  - 遮挡分段处理：`0~50 ms` 持帧 → `50~250 ms` 有界相对衰减盲跟（全程禁火）→ `>300 ms` 清零隐状态与锁存；取消原 1 s 线性盲推方案。

### REAL-ADR-007：Pitch 物理限位对齐实车包络（2026-12-19 修订）
- **状态**：`Accepted & Implemented`（2026-12-18 初版；2026-12-19 按最新实测修订并落盘验证）
- **决策**：根据最新实车确认（原始陀螺抬头最高 `-28.0°` ~ 低头最低 `+24.0°`），标准系 Option A 软/硬限位统一直接对齐为 **`[-24.0°, +28.0°]`**（取代旧的软 `[-24.0°, +28.0°]` / 硬 `[-26.5°, +30.5°]`），同步收紧 `robot_calib.yaml`、`gimbal_sysid.cpp` 与单元测试。

### REAL-ADR-009：配套工具协议 v1/v2 双模与系统辨识速度前馈注入
- **状态**：`Accepted & Implemented`（2026-12-20）
- **决策**：在 `protocol.hpp/.cpp` 提供公共 `to_v1_payload`（无损投影 v2 前缀 `0..71`）与 `pop_payload_compat`（按 `parser.protocol_version()` 统一弹出 v1/v2 帧），所有直接操作 `StreamParser` / `encode_tx_frame*` 的配套工具（`gimbal_sysid`、`comms_test_tool`、`calib_handeye`、`calib_imu_encoders`）默认读配置 `runtime.comms.protocol_version` 并支持 `--protocol 1|2` 覆盖，保持 v1 向后兼容。`gimbal_sysid --enable-ff` 仅在 v2 生效，对正弦/扫频段下发解析速度前馈并硬限幅 Yaw `±3.0 rad/s` / Pitch `±2.0 rad/s`（仅乘 `tx_*_sign`，不加角度偏置、不 wrap），阶跃/静止/自由衰减段 FF 恒 0，`fire` 永为 0。

### REAL-ADR-008：实车调优边界（零重训重导 vs 分阶段 DAgger）
- **状态**：`Accepted`（2026-12-18）
- **决策**：分轴 `ff_yaw / ff_pitch`、前瞻/迟滞常量、解析速度前馈输出通过冻结权重重导 ONNX（`export_v3_onnx_cli.py`）完成；仅当 `trigger_to_exit_delay_ms` 或实测弹速长期偏离训练域导致火控/残差系统性失准时，才在 Real2Sim 上执行分阶段 DAgger 监督微调（`train_v3.py` + `v3_losses.py`，非 PPO 奖励微调）。
