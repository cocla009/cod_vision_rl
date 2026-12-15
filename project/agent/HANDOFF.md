# HANDOFF 入口

最后更新：2026-12-14（CST）

- [仿真](sim/HANDOFF.md) · 78 维 tri-plate、**Model A v3.3（Neural-Physics 4-Plate + 2L GRU-256 + 陀螺补偿视觉差分 `flat_h=520` + 距离自适应 $\tau(\hat d)$ + L40 12k-traj DAgger）**、Stage5/MuJoCo/Demo 三重评估、训练与诊断脚本。
- [实机](real/HANDOFF.md) · 纯 C++20 + OpenVINO、78 维契约（`RLPolicyRunner` 已支持动态读取 `h_in` 维度：128/256/512/520）、安全门控、黑匣子回放。
- **当前主线：0–5m 精度（含批准的 V3.3 `25% 5–8m` 远距覆盖）。** 最终仿真方案已升级锁定为 **Model A v3.3**（`runs/v3_model_a_v33/v3_final.onnx`，ADR-019）；`v3.2`、`v2s2` 保留归档；`1175` 仅 fallback；未部署、未上实机。
- **P1 实机协议已暂停**：`real/P1_REAL_TEST_PROTOCOL.md` / `P1_LOG_FIELDS.md` 仅作未来参考，不执行。
- **历史归档**：旧 B-1A/F v9 研究审计、Top-3 分支、Gate4/Ungated 评审、长训练评审均在 `sim/archive/` 与 `runs/l40s_v7/audit/post_f_pending/`，不再阻塞当前工程。
- **红线不变**：20 Hz、Option A 限位、24–25 m/s、100% 合法 Sim2Real；未通过实机安全验证前禁止部署。

新会话先读对应目录的 `HANDOFF.md`，再读 `PROGRESS.md`；当前状态以 `sim/HANDOFF.md` 为准。
