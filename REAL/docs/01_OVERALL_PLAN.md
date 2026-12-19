# 01. 整体项目方案（REAL 实机自瞄系统）

> 更新日期：2026-12-19 ｜ 唯一配置源：[robot_calib.yaml](../configs/robot_calib.yaml)

## 1. 系统定位

`REAL` 是 RoboMaster 神经物理融合自瞄策略（`Model A v4.1-fix`）的 **C++17 实机部署工程**。

- **部署模型**：`model/v4_model_a_v41_fix/v3_final_ff12_tuned.onnx`（78 维观测、685 维隐状态 = `2×320` GRU + `45` 维物理/Kalata-KF 缓存，单线程 CPU 推理 `~0.63 ms`）。
- **核心思想**：**不做外置视觉 EKF**，识别端直接输出锁定目标 Top-3 装甲板几何，由神经网络内部的曝光对齐环 + Kalata-KF 完成目标运动估计、四板弹道解算与开火概率判断；主机侧负责 100 Hz 确定性调度、安全护栏与下位机通信。

## 2. 总体架构（100 Hz 星型解耦）

```mermaid
flowchart LR
    subgraph IN["后台输入线程（自由频率，绝不阻塞主循环）"]
        VIS["vision/\n海康相机 + OpenVINO YOLO 4-KP + IPPE PnP\n50~120 Hz"]
        RX["comms/ (RX)\n1 kHz 串口/USB + 1 kHz IMU 历史队列"]
    end

    subgraph MAIN["主控制线程（严格 100 Hz / 10 ms）"]
        POL["policy/\n78维观测拼装 + ORT 推理 (~0.63 ms)\n有界短时遮挡接力"]
        CTL["control/\n惯性系增量解码 + Option A 限位\n20 Hz 硬锁 / 热量 / 5 级安全降级"]
    end

    subgraph OUT["输出与旁路"]
        TX["comms/ (TX)\n下发云台目标角 / 速度FF / 开火"]
        LOG["telemetry/\n无锁 .bbx 黑匣子 + Rerun UDP 推流"]
    end

    VIS -- "VisionPacket" --> POL
    RX -- "RobotState" --> POL
    RX -. "曝光时刻插值 g_body / 敌方颜色" .-> VIS
    POL -- "PolicyOutput" --> CTL
    RX -- "RobotState" --> CTL
    CTL -- "GimbalCommand" --> TX
    CTL -. "BlackBoxFrame" .-> LOG
```

## 3. 统一坐标系与设计铁律

1. **唯一标准坐标系（Z-up `pitch_link` body 系）**：`+X` 枪口前、`+Y` 云台左、`+Z` 向上；`+yaw` 俯视逆时针（向左），`+pitch` 枪口抬头向上。所有原始相机/IMU/编码器坐标系变换都在 `vision/` 和 `comms/` 内部消化，进入主循环后全系统只认这一套坐标。
2. **模块零互链**：`vision` / `comms` / `policy` / `control` / `telemetry` 五个业务库彼此零 `#include`，仅通过 `common/types.hpp` 中的纯值结构体通信。
3. **反双重补偿原则**：
   - 视觉龄期仅由 ONNX 内 `use_exp_align` 处理，绝不计入 `dt_aim_ff`；
   - 曝光时刻插值的 `g_body` 仅用于 PnP 重力约束，绝不对送入 ONNX 的坐标二次旋转；
   - 主机解析速度前馈（协议 v2）与下位机旧差分低通前馈**严格互斥**；
   - 分轴 `ff_yaw / ff_pitch` 仅按当前生效方案实测的**残余滞后**重导。
4. **安全红线**：
   - Pitch 采用 Option A 相对底盘限位：实车物理限位为原始陀螺抬头 `-28.0°` ~ 低头 `+24.0°`（标准系软/硬限位已统一对齐为 **`[-24.0°, +28.0°]`**）；
   - 严格 `≤ 20.0 Hz` 发弹硬锁（`50 ms` 间隔）+ 协议 v2 `fire_req_id` 单发去重；
   - 视觉丢失/超时、推理无效、颜色未知或热量不足时一律立刻禁火。

## 4. 实车当前性能基线与优化目标

| 指标 | 当前实车基线 | 目标 |
| --- | --- | --- |
| 主循环 / 策略推理 | 100 Hz / `~0.63 ms`（已达标） | 稳定 100 Hz，推理 `< 1.5 ms` |
| 视觉 YOLO 推理（CPU） | `~5.4 ms`（1440×1080，已达标） | `≤ 12 ms` |
| Yaw 闭环跟踪滞后 | `60~90 ms`（`kp=0.28` 时 `0.9 Hz` 振荡） | 下位机静摩擦 + 协议 v2 速度 FF 后压至 **`15~35 ms`** |
| Pitch 闭环跟踪滞后 | `30~40 ms` | 压至 **`10~20 ms`** |
| 机械非理想特性 | 静摩擦 `+0.173 / -0.134 N·m`；`10.9 Hz` 模态 | 下位机补偿静摩擦；先扫频确认 `10.9 Hz` 来源再决定是否加 notch |
