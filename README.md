# RL_aim — RoboMaster 端到端神经物理自瞄系统（Real2Sim ↔ Real）

本仓库包含完整的 **Real2Sim 仿真训练（`SIM/`）** 与 **实机 C++ 部署（`REAL/`）** 双仓闭环工程，采用 **Neural-Physics（2×320 GRU + 暴露时刻对齐 KF + 可微 4 板空气阻力弹道 + 残差/火控头，686 维隐状态 + 4 输出 `aux_ff`）** 架构。

---

## 一、目录与文档入口

- **[SIM/](SIM/)**：仿真环境、两阶段 DAgger 训练、ONNX 导出、闭环评测与黑匣子体检工具。
  - AI 协作入口：[SIM/AGENTS.md](SIM/AGENTS.md) · [SIM/project/agent/HANDOFF.md](SIM/project/agent/HANDOFF.md)
- **[REAL/](REAL/)**：实机 C++17 视觉检测（OpenVINO YOLO + SJTU 风格混合重投影 PnP）、ONNXRuntime 推理（100 Hz，单线程 ~0.7 ms）、协议 v1/v2 串口通信、安全护栏与黑匣子记录。
  - AI 协作入口：[REAL/AGENTS.md](REAL/AGENTS.md) · [REAL/project/agent/HANDOFF.md](REAL/project/agent/HANDOFF.md)
  - 详细编译与工具手册：[REAL/README.md](REAL/README.md)
  - **当前最佳实车模型归档**：[REAL/model/best/](REAL/model/best/)（含主力/备选 ONNX、`.pt` 权重、烘焙标量与实车指标）
  - **精简人类文档（`REAL/docs/`）**：
    1. [整体项目方案](REAL/docs/01_OVERALL_PLAN.md)
    2. [所有模块汇总](REAL/docs/02_MODULES_OVERVIEW.md)
    3. [整个项目开发流程](REAL/docs/03_DEV_WORKFLOW.md)
    4. [目前需要人工实操的事情](REAL/docs/04_MY_FIELD_TODO.md)
    5. [需要同步给下位机的总规格](REAL/docs/05_MCU_SYNC_SPEC.md)
    6. [交给下一个 AI 的任务清单](REAL/docs/06_AI_NEXT_TASKS.md)

---

## 二、完整端到端开发与迭代闭环

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Step 1 硬件标定 & 云台扫频辨识 (REAL/tools/calib + sysid)               │
│       │  换电机/改机械/调电控 PID 时跑一次                                │
│       ▼                                                                 │
│  Step 2 物理参数写入 Real2Sim 配置 (SIM/configs/)                        │
│       ▼                                                                 │
│  Step 3 两阶段闭环 DAgger 训练 (Stage A 全模块 + Stage B 火控/残差校准)   │
│       ▼                                                                 │
│  Step 4 ONNX 导出 + 10 步 PyTorch/ORT Parity 校验 + 闭环诊断             │
│       ▼                                                                 │
│  Step 5 小电脑编译 / ctest / preflight / 上车实测 (自动录 .bbx 黑匣子)    │
│       ▼                                                                 │
│  Step 6 黑匣子一键体检 (bbx_to_real2sim_sysid.py) ──► 零重训微调 or 下一轮 │
└─────────────────────────────────────────────────────────────────────────┘
```

### Step 1：硬件标定与云台动力学辨识（仅在硬件/电控变动时执行）
- **相机内参、手眼外参、IMU/编码器零点与极性**：使用 `REAL/build/` 下的 `calib_camera`、`calib_handeye`、`calib_imu_encoders` 写入 `REAL/configs/robot_calib.yaml`。
- **云台二阶动力学辨识**（全程禁火 `fire=0`，测电机 $\omega_n, \zeta, k_p, k_d$、不对称静摩擦、纯滞后与最大转速）：
  ```bash
  cd REAL
  ./build/gimbal_sysid --config configs/robot_calib.yaml --protocol 2 --enable-ff
  python3 tools/sysid/fit_gimbal_sysid.py logs/sysid/<session_dir>
  ```

### Step 2：Real2Sim 物理域对齐与自检
- 将实测云台动力学、Pitch 物理限位（`[-24°, +28°]`）、实测弹速分布、双板同时可见率与斜角 PnP 畸变 DR 同步至：
  - `SIM/configs/robot_config_real2sim_20261220.yaml`
  - `SIM/configs/train_config_real2sim_20261220.yaml`
- 训练前必跑全量单测（确保前向、反向、ONNX 图、预计算完全一致）：
  ```bash
  cd SIM
  python3 tests/test_real2sim_foundation.py
  python3 tests/test_v3_pipeline.py
  ```

### Step 3：两阶段闭环 DAgger 训练（本地或云端 RTX 4090）
- **Stage A（全模块 DAgger）**：解冻全网，带探索噪声/Oracle 退火，在完整 DR（含斜角 PnP 畸变、低双板率、高低双半径长方形靶、急停折返与模式切换）下训练；
- **Stage B（纯 on-policy 火控/残差校准）**：冻结骨干与物理估计头，零噪声/零 Oracle 仅精调 `fire_residual`；
- 一键启动脚本（自动按显存适配 batch/env，从 `REAL/model/best/v3_final.pt` 热启动）：
  ```bash
  bash SIM/train/launch_real2sim_v24_cloud.sh
  ```

### Step 4：零重训 ONNX 导出与 10 步 Parity 校验
无需重训即可调整烘焙物理标量（弹速 `v_bullet_nom`、分轴前馈 `ff_yaw/ff_pitch`、冷/热击发延迟、锁心区间 `center_lock`、非对称离场角 `leaving_angle_deg`、火控阈值 `fire_tau`），导出时自动验证 10 步循环推理 PyTorch vs ONNXRuntime 误差 `< 1e-4`：
```bash
cd SIM
PYTHONPATH=. python3 -u -m train.export_v3_onnx_cli \
  --ckpt ../REAL/model/best/v3_final.pt \
  --out ../REAL/model/real2sim_v24/v3_real2sim_v24_ff50_22_cl26_40_lv30_tau060_aux.onnx \
  --fire-tau 0.60 --fire-tau-slope 0.025 --fire-tau-min 0.55 \
  --ff-yaw-ms 50.0 --ff-pitch-ms 22.0 --v-bullet-nom 24.0 \
  --center-lock-lo 2.6 --center-lock-hi 4.0 \
  --center-lock-v-deadband 0.75 --center-lock-no-acc \
  --leaving-angle-deg 30.0 --use-kf-jump-unlock \
  --dt-fire-warm-ms 52.0 --dt-fire-cold-ms 67.0 --fire-warm-window-ms 120.0 \
  --dump-baked-yaml ../REAL/model/real2sim_v24/baked_scalars_v24_tau060_aux.yaml \
  --export-aux --parity-steps 10
```

### Step 5：实机编译、校验与上车运行
1. **编译与单元测试（8/8 PASS）**：
   ```bash
   cd REAL
   cmake -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j"$(nproc)"
   ctest --test-dir build --output-on-failure
   ./build/calib_preflight_check --config configs/robot_calib.yaml
   ```
2. **上车运行自瞄主程序**（自动记录 100 Hz `.bbx` 黑匣子至 `REAL/logs/blackbox/`）：
   ```bash
   cd REAL
   source /opt/intel/openvino_2023/setupvars.sh
   ./build/real_aim_app --config configs/robot_calib.yaml
   # 需可视化画面时追加 --debug-view
   ```
   > **现场标定红线**：同步仓库到实车小电脑时，**切勿覆盖小电脑本地已实测调准的 `tunables.aim_trim`**（如 `yaw_bias_rad / pitch_bias_rad`）。

### Step 6：日常打靶黑匣子一键体检（数据飞轮）
每次实车打靶结束后，直接对录制的 `.bbx` 运行自动物理体检（1 秒出报告），与 `gimbal_sysid` 互补：
```bash
python3 SIM/tools/bbx_to_real2sim_sysid.py REAL/logs/blackbox/blackbox_*.bbx
```
- **两种辨识工具的分工**：
  - `REAL/tools/sysid/gimbal_sysid`：停自瞄、禁火扫频，测**云台电机动力学**（换硬件/调电控 PID 时跑）；
  - `SIM/tools/bbx_to_real2sim_sysid.py`：零额外实验，直接从日常打靶 `.bbx` 测**真实弹速分布 `v_prev`、双板同时可见率、靶车高低板差 `Z spread` 与高速旋转零偏击发延迟 `dt_fire`**。
- **决策闭环**：
  - 若仅弹速/延迟/选板阈值轻微偏移 → 直接执行 **Step 4 零重训重导**；
  - 若感知畸变、双高度分布或状态估计策略升级 → 回填参数执行 **Step 3 Real2Sim 微调**，验收全面超越 [REAL/model/best/](REAL/model/best/) 后再更新 `best/` 归档与上线。
