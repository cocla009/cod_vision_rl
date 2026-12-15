# 实机 C++20 工程决策（ADR）

最后更新：2026-12-14（CST）  
当前契约：**78 维 tri-plate（plate1/2/3）**；60 维 v7 仅历史。未部署；P1 暂停。

---

## R-ADR-001：纯 C++20 单体架构 + Intel OpenVINO C++ Runtime（放弃 ROS 2 / Python 推理）
- **决策**：在 MOREFINE M9 Pro（Intel i7-13620H，无独显）上采用零中间件的纯 C++20 多线程单体程序，使用 OpenVINO C++ Runtime（`LATENCY` 模式、单线程绑死 P-Core）直接推理静态 shape 的 `actor_policy.onnx`。
- **原因**：用户明确追求极致性能与确定性低延迟；消除 ROS 2 序列化/进程通信抖动与 Python GIL，单步推理压进几十微秒级。

## R-ADR-002：5 线程 P/E 核隔离 + `SCHED_FIFO` + `clock_nanosleep(TIMER_ABSTIME)`
- **决策**：Thread 1（P-Core #0, FIFO 90）收 1 kHz MCU/IMU；Thread 2（P-Core #1, FIFO 95）跑严格 100.0 Hz RL 控制环与 `SafetyGuard`；Thread 3/4（P-Core #2~5 + iGPU）跑 CS016 采图与双板检测/PnP；Thread 5（E-Core, `SCHED_OTHER`）通过无锁 `SpscRingBuffer` 异步写 `.rlaim` 二进制黑匣子日志，确保磁盘 I/O 绝不阻塞控制线程。

## R-ADR-003：78 维 tri-plate 输入严格排序与坐标系契约

- **决策**：视觉前端对同一敌方 ID 的所有可见装甲板按**正面性 `cos_inc` 降序**写 slot1/slot2/slot3；slot1 最正对相机，像素中心距离仅 tie-break；不足 3 块时对应 `valid=0`、字段清零。坐标系必须为 `+X` 前、`+Y` 左、`+Z` 上，角点顺序 `TL, TR, BR, BL`。
- **原因**：与 `sim/virtual_vision.py` / `sim/auto_aim_env.py` 的 78 维布局严格 1:1；v2s2 的 lead head 使用真实 plate3 特征，不能用 60 维 Top-2 路径。
- **当前状态**：C++ `kActorObsDim=78`；历史 60 维描述已废弃。

## R-ADR-004：底盘相对 Option A 软限位与硬件级 20 Hz 发弹硬门
- **决策**：`SafetyGuard` 独立于神经网络做最后一道硬裁决——(1) 利用 `chassis_pitch = cur_pitch - imu.pitch_enc_rad` 将目标俯仰严格钳位在底盘相对 `[-9.5°, +40.0°]`；(2) `kMinFireIntervalNs = 50_000_000` 物理锁死 `<= 20.0 Hz`；(3) `25 ms` IMU 看门狗与 NaN 拦截自动触发安全回退模式（`fire = 0`，保持当前姿态）。

## R-ADR-005：下位机 1 kHz 串级 PID 必须配套速度前馈
- **决策**：上位机继续只下发标准 100 Hz 惯性系目标角 `yaw_des / pitch_des`（不增加复杂控制律耦合），但下位机 1 kHz 串级 PID 需开启基于连续目标角一阶滤波差分的速度前馈 `omega_ff`，与 `DM4310GimbalSim` 的 40ms LPF 前馈模型保持一致，防止高速移动靶产生 `2°~3°` 稳态拖尾。
