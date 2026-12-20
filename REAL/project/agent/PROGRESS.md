# REAL 实机部署进度总览

更新于：2026-12-20

## 1. 模块现状总览

| 模块 / 产物 | 状态 | 当前说明 |
| --- | --- | --- |
| `configs/robot_calib.yaml` | `Verified (部分待实车标定)` | schema v2；Pitch 软/硬限位已对齐实车物理极限 `[-24.0°, +28.0°]`（`gimbal_sysid.cpp` 与单测同步通过）；相机/外参/IMU/编码器/视觉龄期偏置已初标，其余项待实车补标 |
| `src/common/` (`real_common`) | `Verified` | 纯值语义数据包 + YAML 解析，零 OpenCV/OpenVINO/ORT/MVS 依赖 |
| `src/vision/` (`real_vision`) | `Verified (海康待实车)` | OpenVINO YOLOv5/YOLO11 4-KP + 亚像素 PCA 精修 + `tiny_resnet` + IPPE PnP + 1-DoF 重力约束 + 同 ID 双板 90° 消歧 + 无锁换色 + 节流调试快照 |
| `src/comms/` (`real_comms`) | `Verified (v2 待下位机)` | 协议 v1/v2 双模（默认 v1）、CRC16-CCITT、1 kHz IMU 历史队列曝光插值、15 Hz 加计 LPF、POSIX 串口与断线重连 |
| `src/policy/` (`real_policy`) | `Verified` | 78 维 `obs` 拼装 + ORT 单线程推理（`~0.63 ms`）+ 685 维隐状态 + 显式 `inference_valid` + 有界短时盲跟（`0~50 / 50~250 / >300 ms`） |
| `src/control/` (`real_control`) | `Verified` | 惯性系增量解码 + Option A 相对底盘俯仰限位 + 单源视觉年龄 + 20 Hz 硬锁 + 热量/颜色/视觉独立火控门控 + 5 级安全降级 |
| `src/telemetry/` (`real_telemetry`) | `Verified` | 无锁 SPSC `.bbx` 黑匣子落盘 + 延迟分位统计 + 零阻塞覆写槽 `RerunBridge` UDP 分片推流 |
| `src/app/main.cpp` (`real_aim_app`) | `Verified` | 100 Hz 星型主循环、显式 `IDLE / AUTO_AIM` 状态机、发送前截止期复核、支持真机 / `--dry-run` / `--virtual-mcu + --video` / `--rerun-addr` |
| `tools/` 工具集 | `Verified (v2 离线，待实车)` | 覆盖 `calib/`、`comms/`、`sysid/`（含高频扫频与 v2 解析速度前馈）、`viz/`（Rerun/黑匣子/视觉叠加）、`sim_verify/`（与 SIM 闭环等价校验）；四大串口配套工具已支持 v1/v2 双模 |

## 2. 已完成里程碑

| 编号 | 内容 | 状态 |
| --- | --- | --- |
| TASK-001 ~ TASK-004 | `real_common` / `real_vision`（含 OpenVINO + `sp_vision_25` 权重）/ `real_policy`（含 ORT 1.26.0）/ `real_control` / `real_telemetry` / `real_comms` / `real_aim_app` 全链路落地 | 完成 |
| TASK-005 ~ TASK-012 | 标定与诊断工具链（`calib_camera` 两阶段、`calib_handeye`、`calib_imu_encoders` 引导向导、`calib_latency`、`comms_test_tool`、`calib_preflight_check`、`blackbox_inspect`） | 完成 |
| TASK-013 ~ TASK-014 | Rerun 实时 UDP 推流、3D 敌方车体建模与 `.bbx` 离线回放 | 完成 |
| TASK-022 | 合入并验证 `gimbal_sysid` 云台自动系统辨识工具与拟合脚本 | 完成 |
| TASK-023 | P0-1 安全链漏洞清零：单源视觉年龄、超时解耦、显式 `inference_valid`、无锁换色、Pitch 限位压入物理包络 | 完成 |
| TASK-024 | P0-3 Rerun 实时可视化修复：覆写槽零阻塞、快照节流去深拷贝、会话重置与单调时间轴 | 完成 |
| TASK-025 | P0-2 底座：`gimbal_sysid` 高频扫频扩展、曝光时间戳统一、1 kHz IMU 队列、协议 v2（CRC16 + 速度 FF + `fire_req_id`）兼容层 | 完成 |
| TASK-026 | P1-1 软件底座：共享弹道常量单源化、分轴 `ff_yaw / ff_pitch`、图内解析速度前馈 + 诊断输出、`export_v3_onnx_cli.py`（10 步 parity 校验） | 完成 |
| TASK-027 | P1-2 软件底座：有界短时遮挡接力（`0~50 / 50~250 / >300 ms`）+ 正对区 PnP 多解与双板 90° 联合消歧 | 完成 |
| TASK-028 | P1-3 运行时加固：显式 `IDLE / AUTO_AIM` 状态机与发送前截止期复核 | 完成 |
| TASK-029 | P2 Real2Sim 底座（跨 `SIM/`）：1 ms 子步通信延迟、非对称静摩擦、15 Hz 加计 LPF 钩子、配置漂移单测与 `eval_real2sim_diag.py` 1 kHz 频域诊断 | 完成 |
| AI-TASK-0 | `REAL/tools/` 四大配套工具（`gimbal_sysid` / `comms_test_tool` / `calib_handeye` / `calib_imu_encoders`）v1/v2 双模适配 + 公共 `to_v1_payload` / `pop_payload_compat` 抽象 + 单测回归 | 完成 |

## 3. 待推进阶段（依赖实车 / 下位机）

- **阶段 A（实车基础采集）**：完成 `gimbal_sysid` 裸机基线、240 fps 出膛延迟、30–50 发弹速分布与 2/4/6 m 实弹落点采集。
- **阶段 B（下位机联动与协议 v2 切换）**：下位机落地静摩擦前馈 + 速度环重调 + 协议 v2，切 `protocol_version: 2` 后复测 `gimbal_sysid` 拿到最终残余滞后。
- **阶段 C（ONNX 重导与 Real2Sim 闭环迭代）**：按最终残余滞后重导分轴 ONNX、回填真实 plant 参数跑 `eval_real2sim_diag.py`，按需执行分阶段 DAgger 微调与实弹验收。
