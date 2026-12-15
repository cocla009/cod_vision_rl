# AGENTS.md — RoboMaster 强化学习自动瞄准与火控项目指南

> 本文件位于仓库根目录，每次在新对话中打开本工作区时都会自动加载。
> **任何接手本仓库的 Agent 在修改代码前，先从 `project/agent/HANDOFF.md` 选择工作范围，再依次读取对应目录的 `HANDOFF.md` 和 `PROGRESS.md`。跨两条线的任务分别读取两套。**

## 0. 当前主线（2026-12-14 起，优先于历史计划）

**0–5m 精度 + Sim2Real**：目标是让模型更准并最终实机精度超过现有自瞄基线。当前最终方案与断点见 [`project/agent/sim/HANDOFF.md`](project/agent/sim/HANDOFF.md)；计划见 [`project/agent/sim/ACCURACY_PLAN.md`](project/agent/sim/ACCURACY_PLAN.md)。

- **最新锁定仿真方案 Model A v3.3（ADR-019）**：78 维原生 2L GRU-256 + 陀螺仪补偿帧间视觉速度差分（8 维 cache 并入 `h_in/h_out`，`flat_h=520`）+ Level-Frame 4 板连续状态 + ONNX 可微 3D 弹道层（$\beta=0.25$）+ 全运动量平滑门控残差 + 距离自适应校准 `P(hit)`（$\tau(\hat d)$：`tau_near=0.68, d0=4.2, slope=0.12, min=0.24`），云端 L40 `12,288` 条/轮 × 4 轮（`75% 0.5–5.0m + 25% 5.0–8.0m`、`40%` 急转课程、高加速度 `2.5×` 加权与 $\omega$ 动力学一致性损失）；Stage5 0.5–5.0m（3×3）Hit **87.94%**（+4.19pp vs v3.2 / +31.76pp vs v2s2）、SpinOnly **83.78%**、SpinMove **73.30%**、NonSpHPS **16.07/s**、MinSpHPS **6.15/s**、Err **3.48°**；Stage5 5.0–8.0m（3×2）Hit **70.77%**、MinSpHPS **4.53/s**；MuJoCo 20ep **80.92%**（+2.16pp vs v3.2，MinSpHPS **5.83/s**；+23.48pp vs v2s2，t=8.52；Static 80-ep 下界 `+3.82pp / +7.01pp > -1.5pp`）；产物 `runs/v3_model_a_v33/v3_final.onnx`（`v3.2`、`v2s2`、`1175` 均归档保留，不覆盖）。
- **盲目长 PPO 暂停**：EXP-014b actor_head 微调失败（Hit 56.8→49.0%），不再盲目长 PPO；后续迭代走序列 BPTT + 闭环 DAgger。
- **P1 实机协议暂停**：未部署、未上实机；1175 仅 fallback。
- 旧 B-1A/F v9 研究审计、Top-3/Gate4/长训练评审已**归档**（`project/agent/sim/archive/`、`runs/l40s_v7/audit/post_f_pending/`），不再阻塞工程实现；B-1A 未关闭，但当前不宣称 Confirmation 研究结论。
- 安全红线不变：20 Hz、Option A 限位、24–25 m/s、100% 合法 Sim2Real；1175 仅 fallback，禁止部署。

## 1. 会话恢复与状态持久化协议（强制）

仿真与训练交接位于 `project/agent/sim/`，实机纯 C++20 部署交接位于 `project/agent/real/`。每个目录均维护以下 5 份文件，`project/agent/` 顶层同名文件提供导航入口：

| 文件 | 职责 | 何时读写 |
| --- | --- | --- |
| `HANDOFF.md` | 当前断点、下一步动作、关键路径与常用命令 | 新会话开始必读，每次重要阶段结束更新 |
| `PROGRESS.md` | 里程碑完成度、已解决的 P0/P1 问题与阻塞项 | 完成子里程碑或修复关键 bug 后更新 |
| `TASK_PLAN.md` | 总体路线、阶段拆分与验收标准 | 方案变更或新增阶段时更新 |
| `DECISIONS.md` | 关键架构、物理与奖励工程决策（含禁止回退红线） | 做出重要设计或参数决策后追加 |
| `TEST_RESULTS.md` | 已执行的测试命令与实测指标证据 | 每次回归或云端训练拉回验证后追加 |

## 2. 项目范围与关键环境

- **本地工作目录**：`/home/cocla009/workspace/RL_aim`
- **本地 Python 环境**：`/home/cocla009/miniconda3/envs/airplan_SIM/bin/python`（Python 3.12、PyTorch+CUDA、MuJoCo 3.12、ONNX/ONNXRuntime、OpenCV-headless、Tkinter+PIL）
- **云端训练服务器（NVIDIA L40 46GB）**：
  - SSH：`ssh -p 30580 root@120.209.70.195`（已配置免密）
  - 远端代码路径：`/root/workspace/aim_ws/RL_aim`
  - 远端 Conda 环境：`rl_aim`（Python 3.11）
- **实车上位机**：MOREFINE M9 Pro（Intel i7-13620H，无独显），采用 **纯 C++20 + Intel OpenVINO Runtime**（位于 `deploy_cpp/`）。
- **核心设计文档**：[RL_AutoAim_Design_Doc.md](RL_AutoAim_Design_Doc.md)（V1.8，历史设计参考）与 [configs/robot_config.yaml](configs/robot_config.yaml)（由真实 URDF `果冻布丁总装配.urdf` 解析标定）。**当前实际状态以 `project/agent/sim/HANDOFF.md` / `ACCURACY_PLAN.md` 为准。**

## 3. 绝对不可违背的工程红线

1. **Option A 俯仰机械限位**：全局 360° 安全范围硬限位 `[-10.0°, +45.0°]`、软限位 `[-9.5°, +40.0°]`（相对底盘俯仰角），Yaw 无限连续旋转。
2. **严格 `<= 20.0 Hz` 火控硬上限**：最小发射间隔 `50 ms`（`5 × 10ms` 步），既要高命中率又要高有效输出（HPS），严禁为刷命中率而憋枪。
3. **100% 合法 Sim2Real**：Actor 输入严格仅限真实传感器（当前为 **78 维 tri-plate**，观测含 plate1/2/3；60 维 v7 仅历史），每发 17mm 弹丸初速独立随机在 `[24.0, 25.0] m/s`、仅可观测上一发 `v_prev`。
4. **修改任何仿真/网络/部署代码后必须通过全量验证**：
   ```bash
   cd /home/cocla009/workspace/RL_aim
   /home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_pipeline.py
   cmake --build deploy_cpp/build -j4
   ```
5. **所有云端命令直接填入真实 SSH 与路径**（`ssh -p 30580 root@120.209.70.195` 与 `/root/workspace/aim_ws/RL_aim`），禁止使用占位符。
