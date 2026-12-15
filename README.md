# RoboMaster 强化学习自动瞄准与火控系统（RL Auto-Aim）

> **当前状态（2026-12-14）**：仿真最终方案 **v2s2** 已锁定（78 维 tri-plate + 残差 plate-aware lead head + 0.2–0.8 rad/s 静态残差衰减）。  
> 0–5m Stage5 3×3：Hit **56.18%**、SpinOnly 43.31%、SpinMove 35.33%、Err **3.77°**；  
> MuJoCo 20ep：**57.44%** vs 1175 fallback **54.84%**（+2.60pp，t=4.33）。  
> **未部署、未上实机；1175 仅 fallback；P1 实机协议暂停。**  
> 当前断点、代码接口和下一步以 [`project/agent/sim/HANDOFF.md`](project/agent/sim/HANDOFF.md) 为准。

## 项目范围

- 0–5m 为硬性精度范围；5m 以外非硬性。
- 4×4 运动组合、平地/高地、三车型；严格 `<=20 Hz` 火控、Option A 俯仰限位、每发 24–25 m/s 随机弹速。
- 当前实现：**78 维 tri-plate Actor**（plate1/2/3）+ 残差 lead head；C++ `kActorObsDim=78`，`.rlaim` 黑匣子 410 B/条。
- 历史 B-1A/F v9 审计、Top-3/Gate4/长训练评审已归档，不再作为当前主线。

## 目录结构（当前）

```text
RL_aim/
├── configs/                 # robot_config.yaml + 训练/实验配置（v2s2 lead head 使用 train_config_exp007.yaml + train_lead 参数）
├── sim/                     # 78 维 tri-plate 环境、弹道、视觉、课程、诊断
├── train/                   # PPO、GRU/lead head、ONNX 导出、lead head 训练、60→78 转换
├── verify/                  # 确定性 16 工况评估、MuJoCo 4×4 Sim2Sim
├── deploy_cpp/              # 纯 C++20 + OpenVINO 运行时、78 维契约、安全门控
├── tests/test_pipeline.py   # 全链路测试（限位、20Hz、随机弹速、PPO、ONNX、MuJoCo）
└── project/agent/           # 当前交接/计划/决策/实验/测试证据
```

## 快速使用

### 1. 环境

- 本地 Python：`/home/cocla009/miniconda3/envs/airplan_SIM/bin/python`
- 云端 L40：`ssh -p 30580 root@120.209.70.195`，远端路径 `/root/workspace/aim_ws/RL_aim`
- 实车上位机：MOREFINE M9 Pro（i7-13620H），纯 C++20 + OpenVINO。

### 2. 全链路验证

```bash
cd /home/cocla009/workspace/RL_aim
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python tests/test_pipeline.py
cmake --build deploy_cpp/build -j4
```

### 3. v2s2 0–5m 评估

ONNX 已烘焙 lead head + 静态衰减，**不要**再加 `--use_lead_head`：

```bash
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m verify.eval_deterministic \
  --model runs/l40s_v8_exp013/lead_head_v2s2.onnx \
  --episodes 3 --seed 1234 --dist_range 0.5 5.0 \
  --out_json /tmp/v2s2_eval.json
```

### 4. MuJoCo 20 episodes/cell

```bash
/home/cocla009/miniconda3/envs/airplan_SIM/bin/python -m verify.sim2sim_mujoco \
  --model runs/l40s_v8_exp013/lead_head_v2s2.onnx \
  --episodes_per_cell 20
```

### 5. 实机 C++ 构建（离线 dry-run；真实 OpenVINO 需在 M9 Pro 上开启）

```bash
cd deploy_cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
./build/rm_rl_aim --model ../runs/l40s_v8_exp013/lead_head_v2s2.onnx --bench 30 --log /tmp/test_78.rlaim
python tools/replay_log.py /tmp/test_78.rlaim
```

## 文档入口

- 当前断点：[`project/agent/sim/HANDOFF.md`](project/agent/sim/HANDOFF.md)
- 当前计划：[`project/agent/sim/ACCURACY_PLAN.md`](project/agent/sim/ACCURACY_PLAN.md)
- 实验摘要：[`project/agent/sim/EXPERIMENTS.md`](project/agent/sim/EXPERIMENTS.md)
- 实机交接：[`project/agent/real/HANDOFF.md`](project/agent/real/HANDOFF.md)
- **历史设计规格**：[`RL_AutoAim_Design_Doc.md`](RL_AutoAim_Design_Doc.md)（V1.8，部分观测/训练描述已被 78 维 v2s2 取代）
- 历史归档：`project/agent/sim/archive/`、`runs/l40s_v7/audit/post_f_pending/`
