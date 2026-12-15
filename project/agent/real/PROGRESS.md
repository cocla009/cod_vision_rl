# 实机 C++20 部署任务进度

最后更新：2026-12-14（CST）  
状态：**未部署；P1 实机测试暂停**。

## 1. 模块完成度

| 模块 | 文件 | 状态 | 验收 |
| --- | --- | --- | --- |
| R1：78 维 tri-plate 数据/黑匣子 | `deploy_cpp/include/types.hpp` | 已完成 | `kActorObsDim=78`；`BlackBoxRecord` 410 B；VisionPacket plate1/2/3 |
| R2：无锁并发 | `deploy_cpp/include/spsc_ring_buffer.hpp` | 已完成 | `SpscRingBuffer` / `LatestSlot` 集成 |
| R3：安全门控 | `deploy_cpp/include/safety_guard.hpp` | 已完成 | Option A 底盘相对软限位、<=20 Hz、NaN 拦截、25 ms IMU 看门狗 |
| R4：OpenVINO 推理 | `deploy_cpp/include/rl_policy.hpp`, `src/rl_policy.cpp` | 骨架完成 | 支持 `USE_OPENVINO` 与 dry-run；未做 M9 Pro 真实基准 |
| R5：100 Hz 主循环 | `deploy_cpp/src/main.cpp` | 骨架完成 | 100 Hz、78 维打包；待接真实串口/相机驱动 |
| R6：`.rlaim` 回放 | `deploy_cpp/tools/replay_log.py` | 已完成 | 78 维 `<Iqf78f3f15fffBB>`；30 条 bench 回放 PASS |
| R7：实车 OpenVINO + 视觉/MCU | `main.cpp` Thread 1/3/4 | 暂停 | P1 暂停；需真实 OpenVINO、相机标定、78 维视觉前端 |

## 2. 当前状态

- v2s2（78 维）是仿真最终候选，但**未在实机验证**；
- 1175 fallback 为 `1175_top3pad.onnx`（78 维填充）；
- P1 实机协议/录包字段已准备，但**不执行**；
- 未部署、未实弹、未接真实机器人。

## 3. 若恢复实机

按 `HANDOFF.md` 顺序：OpenVINO 真实推理 → 相机标定/78 维视觉 → bench 无弹 → P1 静态/平移/小陀螺。
