# TASK_PLAN.md — 纯 C++20 实机部署（P1 暂停）

最后更新：2026-12-14（CST）  
状态：未部署；P1 实机测试暂停；当前只保留 78 维运行时与未来验证流程。

## 总体目标

在 MOREFINE M9 Pro（i7-13620H，无独显）上，以纯 C++20 + Intel OpenVINO Runtime 运行 78 维 v2s2/1175 tri-plate 模型，严格 100 Hz 控制、<=20 Hz 火控、Option A 限位，并提供 `.rlaim` 黑匣子。

## 当前状态

- R-Stage 1：78 维数据契约、78 维黑匣子回放、C++ build、dry-run bench 已完成；
- R-Stage 2：M9 Pro 真实 OpenVINO ONNX 一致性/延迟未测；
- R-Stage 3：海康 CS016 采图 + 三块板排序/PnP 未接；
- R-Stage 4：MCU 1 kHz 串口/串级 PID 未接；
- R-Stage 5：实车 P1 暂停，未实弹。

## 恢复条件

1. 确认仿真 v2s2 为最终候选（已锁定）；
2. M9 Pro `-DUSE_OPENVINO=ON` 加载 `lead_head_v2s2.onnx`，与 Python onnxruntime 数值一致、p99 <100 µs；
3. 相机内参/外参、78 维 tri-plate 排序、PnP 轴转换核验；
4. bench 无弹通过后，按 `P1_REAL_TEST_PROTOCOL.md` 执行（当前暂停）。

## 红线

- Option A 限位、20 Hz、24–25 m/s 随机弹速、100% 合法 Sim2Real；
- 安全门禁未过不部署；1175 仅 fallback。
