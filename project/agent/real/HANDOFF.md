# 实机 C++20 部署交接与当前断点

最后更新：2026-12-14（CST）  
状态：**未部署；P1 实机测试暂停**。仿真最终方案 v2s2 已锁定，但尚未做真实 OpenVINO/相机/实车验证。

## 1. 当前基线

- **上位机**：MOREFINE M9 Pro（Intel i7-13620H，无独显，Ubuntu），纯 C++20 + Intel OpenVINO Runtime（`deploy_cpp/`）。
- **相机**：海康 MV-CS016-10UC + 6mm，标称 `fx=fy=1739.13, cx=720, cy=540`；上车前必须棋盘格实测替换。
- **执行机构**：双 DM4310 v1.1；Yaw 连续，Pitch Option A 硬限位 `[-10°,+45°]`、软限位 `[-9.5°,+40°]`；下位机 1 kHz 惯性系串级 PID + 目标角速度前馈。
- **当前 C++ 契约**：`kActorObsDim=78`、`kEstPredDim=15`、`kActionDim=3`、`kGruHidden=128`；`VisionPacket` 含 plate1/2/3；`BlackBoxRecord` 78 维，410 B/条；`replay_log.py` 格式 `<Iqf78f3f15fffBB`。
- **候选模型**：`runs/l40s_v8_exp013/lead_head_v2s2.onnx`（78 维，SHA `d4b5f60e…`）；未部署。
- **fallback**：`runs/l40s_v8_exp006/1175_top3pad.onnx`（78 维填充，SHA `eb184754…`）；未部署。

## 2. 视觉前端硬性要求

1. 同一敌方 ID 的可见装甲板按 `cos_inc` 降序填 slot1/slot2/slot3；slot1 最正对相机，像素中心距离仅 tie-break；不足 3 块时对应 `valid=0`、字段清零。
2. 角点顺序严格 `TL, TR, BR, BL`；PnP 坐标系 `+X 前 / +Y 左 / +Z 上`；海康 OpenCV 系需转换 `x_rl=z_cv, y_rl=-x_cv, z_rl=-y_cv`。
3. 标定真实内参并复核 IMU 轴向：静止 `accel≈[0,0,+9.81]`、`g_body≈[0,0,-1]`。
4. 下位机 1 kHz 串级 PID 必须启用目标角速度前馈（40ms LPF 差分），否则匀速/小陀螺会有稳态拖尾。

## 3. 当前不做

- **P1 实机测试暂停**：`P1_REAL_TEST_PROTOCOL.md` / `P1_LOG_FIELDS.md` 仅作未来参考，不执行；未实弹、未上机器人。
- 不部署 v2s2 或 1175；1175 仅 fallback。
- 不在 60 维路径上继续开发；v2s2 依赖真实 Top-3，必须 78 维。

## 4. 若恢复实机验证的顺序

1. 在 M9 Pro 以 `-DUSE_OPENVINO=ON` 构建，加载 78 维 v2s2 ONNX，核对数值一致性与 p99 推理延迟；
2. 完成相机内参/外参、视觉 tri-plate 排序、PnP 轴转换核验；
3. 先 `--bench` 无弹/断弹，再按 P1 协议静态 1/3/5m、平移、小陀螺；
4. 重点记录：`est_pred[6]` 转速噪声、lead head 输出、gate/静态衰减行为、20 Hz、俯仰限位、fallback；
5. 安全门禁全过前，不替换 fallback、不部署。

## 5. 回归命令

```bash
cd /home/cocla009/workspace/RL_aim
cmake -S deploy_cpp -B deploy_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build deploy_cpp/build -j4

./deploy_cpp/build/rm_rl_aim --bench 30 --log /tmp/test_78.rlaim
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python deploy_cpp/tools/replay_log.py /tmp/test_78.rlaim
```

## 6. 历史

- 2026-12-11 的 60 维 v7 描述已废弃；当前以 78 维为准。
- B-1A/F v9、Belief-POMDP、Gate4 等历史：归档在 `project/agent/sim/archive/` 与 `runs/l40s_v7/audit/post_f_pending/`。
