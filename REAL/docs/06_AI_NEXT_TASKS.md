# 06. 交给下一个 AI 执行的任务清单

> 更新日期：2026-12-22  
> **给下一位 AI 的入口提示**：开始任何修改前，请先读 [REAL/AGENTS.md](../AGENTS.md) 与 [REAL/project/agent/HANDOFF.md](../project/agent/HANDOFF.md)；若任务涉及 `SIM/` 目录，请同时遵守 `SIM/AGENTS.md` 并在两侧分别记录结果。

---

## 当前前置状态

- **主程序与策略侧协议 v2 已全链路打通**：TASK-001 ~ TASK-029、Pitch 物理限位对齐（`[-24.0°, +28.0°]`）、`OnnxRuntimeBackend` 4 输出 `aux_ff` 支持、`PolicyRunner` 限幅透传、`CommsManager` `McuV2Status` 锁存以及 `main.cpp` 的 `send_command_with_ff` + 单调非零 `fire_req_id` 已全部完成并通过测试（`ctest` 8/8 PASS、`calib_preflight_check` 0 errors、`SIM/tests/test_real2sim_foundation.py` 4/4 PASS）。
- **当前唯一立即可执行的软件任务**：**`AI-TASK-0`**（将 `REAL/tools/` 下 4 个仍硬编码 v1 的配套标定/辨识/联调工具升级为 v1/v2 双模支持）；完成后再等待实车回传 `sysid_v2_ff_1p0` 报告与实弹数据，推进 `AI-TASK-1 ~ 5`。

---

## 待执行任务队列（按优先级顺序）

### AI-TASK-0（已完成 2026-12-20）：`REAL/tools/` 四大配套工具适配协议 v1 / v2
- **触发条件**：**立即可执行（无实车阻塞）**。当前下位机正全面切向协议 v2，而 `REAL/tools/` 下 4 个直接操作 `StreamParser` / `encode_tx_frame` 的工具仍硬编码 v1，无法解析 v2 帧。
- **工程红线**：保持 v1 向后兼容；严禁使用 `std::chrono::system_clock`（统一 `steady_clock`）；严禁破坏 `real_common` 零依赖边界；`gimbal_sysid` 中 `fire` 永为 `0`。
- **执行动作**：
  1. **公共层抽象（`REAL/src/comms/protocol.hpp/.cpp` & `comms_manager.cpp`）**：
     - 新增公共辅助函数：
       - `McuToHostPayload to_v1_payload(const McuToHostPayloadV2& v2);`（无损投影偏移 `0..71` 前缀，并替换 `comms_manager.cpp` 中私有 `v1_payload_from_v2`）；
       - `bool pop_payload_compat(StreamParser& parser, McuToHostPayload& out_v1, McuToHostPayloadV2* out_v2 = nullptr);`（按 `parser.protocol_version()` 统一弹出 v1 或 v2 帧，v2 模式下可选返回完整 `out_v2`）。
  2. **工具 A：`REAL/tools/sysid/gimbal_sysid.cpp`（最关键）**：
     - CLI 新增 `--protocol <1|2>`（默认读 `cfg.runtime.comms.protocol_version`）与 `--enable-ff`（仅 v2 有效，默认 `false`，用于对比测试关/开速度 FF 的闭环残余滞后）。
     - **RX 线程（`rx_thread_main`）**：调用 `parser.set_protocol_version(protocol_version)`，改用 `pop_payload_compat(parser, payload, &payload_v2)`；`SharedRxState` 与 `meta.yaml` / 终端摘要补充记录 `rx_crc_errors`、`protocol_version` 及最新 v2 `status_flags / error_code`。
     - **TX 发送器（`TxSender`）**：
       - `fire` 硬锁为 `0`；扩展 `send(...)` 接收 `yaw_rate_ff_rads / pitch_rate_ff_rads / ff_valid`；
       - v1 保持 `encode_tx_frame`；v2 构造 `HostToMcuPayloadV2` 并调用 `encode_tx_frame_v2`：`flags = ff_valid ? kHostFlagFfValid : 0`、`fire_req_id = 0`、`host_ts_us = monotonic_now_ns()/1000`；速度前馈仅乘符号 `tx_yaw_sign / tx_pitch_sign`（不加角度偏置、不 wrap）并硬限幅至 **Yaw `±3.0 rad/s` / Pitch `±2.0 rad/s`**。
       - `--enable-ff` 开启且 `control_active == true` 时：正弦段（$A\sin(2\pi f t)$）下发解析导数 $A\cdot 2\pi f\cos(2\pi f t)$，高频扫频段（$A\sin(\phi(t))$）下发 $A\cdot 2\pi f_{\text{inst}}(t)\cos(\phi(t))$，置 `ff_valid = true`；阶跃 / 静止 / 自由衰减段保持 `v_ff = 0.0`、`ff_valid = false`。
       - `tx_cmd.csv` 末尾追加 `yaw_rate_ff_rads,pitch_rate_ff_rads,ff_valid` 列，确保 `REAL/tools/sysid/fit_gimbal_sysid.py` 按列名解析完全向后兼容。
  3. **工具 B：`REAL/tools/comms/comms_test_tool.cpp`**：
     - CLI 新增 `--protocol <1|2>`、`--tx-yaw-ff <rads>`、`--tx-pitch-ff <rads>`、`--tx-ff-valid <0|1>`；
     - `RawOnes` 帧长随版本切换（v1 `18 B` / v2 `34 B`）；v2 发送 `HostToMcuPayloadV2`（每次 `fire == 1` 自动递增非零 `fire_req_id`，正确置 `kHostFlagFfValid / kHostFlagFireEdge`）；
     - RX 使用 `parser.set_protocol_version` + `pop_payload_compat`，诊断增加 `crc=<rx_crc_errors>` 与 `[DIAG][CRC_ERROR]`，v2 打印 `mcu_ts_us / status(fric,feed,ff) / ack_id / shots / err`；`--offline-demo` 按版本生成对应 v1/v2 模拟帧。
  4. **工具 C：`REAL/tools/calib/calib_handeye.cpp`**：
     - CLI 新增 `--protocol <1|2>`（默认读配置）；`StreamParser` 设版本并改用 `pop_payload_compat(parser, payload)`。
  5. **工具 D：`REAL/tools/calib/calib_imu_encoders.cpp`**：
     - CLI 新增 `--protocol <1|2>`（默认读配置）；静态采集与引导核验两处 `StreamParser` 均设版本并改用 `pop_payload_compat(parser, payload)`；`--offline-demo` 同步按版本编码 v1/v2 模拟帧。
- **验收标准**：
  1. 在 `REAL/tests/test_comms_module.cpp` 增加 `to_v1_payload` 与 `pop_payload_compat`（v1/v2）单测；
  2. 在 `REAL/tests/test_tools_module.cpp` 增加 v2 离线回归用例：`comms_test_tool --offline-demo --protocol 2 --duration-s 0.5`（含 `crc=0` 与 v2 字段检查）、`calib_imu_encoders --offline-demo --protocol 2 --mode static --duration-s 0.5`、`gimbal_sysid --help`（含 `--protocol` / `--enable-ff`）；
  3. `cmake --build REAL/build -j"$(nproc)"` 零错误，**`ctest --test-dir REAL/build --output-on-failure` 8/8 PASS**；
  4. 将实测结果追加到 `REAL/project/agent/TEST_RESULTS.md`。

### AI-TASK-1：按实测残余滞后重导分轴 ONNX 并同步配置
- **触发条件**：用户提供 `sysid_report.yaml`（裸机基线或开启 v2 速度 FF 后的最终残余滞后）。
- **执行动作**：
  1. 严格遵循**反双重补偿原则**（视觉龄期不计入 `dt_aim_ff`；速度 FF 与 `ff_yaw / ff_pitch` 不叠加双重补偿），用 `SIM/train/export_v3_onnx_cli.py` 从 `REAL/model/v4_model_a_v41_fix/v3_final.pt` 零重训重导分轴 ONNX（注意传 `--pitch-min-deg -24.0 --pitch-max-deg 28.0` 对齐实车限位）：
     - 若 MCU 未上速度 FF：按裸残余滞后导出备选模型；
     - 若 MCU 已上速度 FF：按新残余滞后导出正式模型并开启 `--export-aux`（输出图内解析速度前馈 `aux_ff [1, 4]`）。
  2. 通过脚本自动完成的 10 步 PyTorch vs ONNXRuntime parity 校验（误差 `< 1e-4`）。
  3. 将 `--dump-baked-yaml` 的 `baked_scalars` 同步写入 `REAL/configs/robot_calib.yaml`，核对 `apply_model_cam_off_compensation` / `apply_model_r_imu_compensation` 避免双重补偿。
  4. 运行 `REAL/tools/sim_verify/verify_sim_closedloop.py` 核对 C++ vs SIM 闭环等价性（命中率偏差 `< 5%`、`FireMaxHz <= 20.0 Hz`）。

### AI-TASK-2：构建实车专属 Real2Sim 并发起慢旋选板消融
- **触发条件**：拿到 `sysid_report.yaml` + 实弹数据 + `.bbx` 回传包。
- **执行动作**：
  1. 将实测纯延迟、二阶带宽/阻尼、不对称静摩擦、真实 Pitch 限位（`[-24.0°, +28.0°]`）、15 Hz 加计 LPF 与实测弹速分布回填到 `SIM/configs/robot_config.yaml` / `train_config.yaml`（注意：已含通信延迟的闭环模型不得重复串联通信延迟）。
  2. 运行 `SIM/verify/eval_real2sim_diag.py` 输出基准诊断报告（命中率、HPS、带符号提前量误差、1 kHz `0.9 Hz` 与 `10.9 Hz` 频谱能量）。
  3. 在最终执行器滞后下，对慢速小陀螺选板参数（`slow_w_max` `0.8~1.2 rad/s`、`hyst_gain` `0.10~0.20`、`dt_slew_ms`、`beta_lookahead`）做扫参消融，以双向慢/中/快旋综合命中率与回切率为准选出最优配置。

### AI-TASK-3：根据 30–50 发实弹分布定型弹速策略
- **触发条件**：用户提供连续 30–50 发实测弹速序列与 2/4/6 m 落点数据。
- **执行动作**：
  1. 分析连发弹速是否存在显著时间相关性（掉速趋势）还是近似独立同分布：
     - 若独立同分布：仅用实测均值更新弹道常量，不盲目用上一发预测下一发；
     - 若存在可复现掉速：解析弹道分支接入带来源/时效检查的 `v_prev`，并确保送入 GRU 的 `obs[72]` 严格 clamp 在 `[-0.5, +0.5]` 防 OOD。
  2. 结合 2/4/6 m 实弹竖直/水平偏差，协助核对 `aim_trim`、`muzzle_fwd_true_m` 或空气阻力系数 `air_drag_k`。

### AI-TASK-4：按需分阶段 DAgger 监督微调（仅当物理域偏离显著时触发）
- **触发条件**：实测 `trigger_to_exit_delay_ms` 无法压回 `28~42 ms`，或实测弹速长期偏离 `24.5 m/s` 导致火控/残差在 Real2Sim 与实车上系统性失准。
- **执行动作**（注意 V3 为 `SIM/train/train_v3.py` + `v3_losses.py` 监督 DAgger，非 PPO 奖励微调）：
  1. **第 1 步（火控头）**：先校准可靠性曲线；仍偏离则在 Real2Sim 新闭环数据上单独微调火控头。
  2. **第 2 步（残差头）**：仅当存在持续有符号到位误差时微调残差头，并在更新残差后刷新火控标签。
  3. **第 3 步（骨干）**：仅在估计误差显著时解冻编码器/GRU，并监控旧域不退化。

### AI-TASK-5：按需评估 OpenVINO 异步推理与实车 `.bbx` 诊断
- **触发条件**：实车联调中若发现视觉端到端 P95/P99 延迟偏高、CPU 温升过大，或串口 `rx_ts_ns` 出现明显成批抖动。
- **执行动作**：
  1. 基于实车 `.bbx` 与 `blackbox_inspect` / `calib_latency` 定位瓶颈；
  2. 若确有收益，将 `VisionPipeline` 拆分为异步推理流水线（采集时分配 `frame_seq`，丢弃乱序迟到帧，串行更新 `TargetSelector`）；
  3. 若实测 USB/串口存在严重成批粘包抖动，在 `CommsManager` 中基于协议 v2 的 `mcu_ts_us` 实现最小延迟滑窗时钟偏置追踪，替代标称 1 kHz 回推。

### AI-TASK-6（已完成 2026-12-22）：实车单板斜角 PnP 法向畸变建模 + 高速 `omega` 平滑精调（Real2Sim v2.3，彻底消除旋转靶时机抖动）
- **验收实测结果（2026-12-22 实车黑匣子 `bbx_r6.bbx` 离线回放，真实转速 `-7.16 rad/s`，`n=1761` 稳态高速帧）**：
  - `est_omega` 均值：`-7.66 → -7.12 rad/s`（相对真值 `-7.16` 偏差仅 `0.04 rad/s`）；
  - `est_omega std`：**`1.000 → 0.295 rad/s`**（下降 70.5%，`P5–P95` 锯齿跨度由 `3.06` 缩窄至 `0.84 rad/s`）；
  - 高速旋转开火精度（`tau=0.60, fire_logit_threshold=0.00`）：`@70ms+tof` 命中窗口 `|dy|<=1.6°` 从 `62.1% → 69.0%`，`|dy|<=2.2°` 从 `72.0% → 85.2%`（+13.2 pp），均值 `+0.02°`，`std` 从 `2.09° → 1.61°`。
- **背景与实测证据（2026-12-22 `.bbx` 诊断）**：
  - 实车高速恒速旋转靶（连续 40 次装甲板过中心周期 `219.4 ± 8.1 ms`，真实转速恒定 `-7.16 rad/s`）中，单板 IPPE PnP 在斜角存在系统性非线性法向畸变（进场偏快、离场偏慢），且双板同时可见率仅约 15%。
  - 导致当前 3 阶变加速估计头输出的 `est_omega` 每块板在 `-5.5 ~ -10.0 rad/s` 间周期性锯齿震荡，在 `~170 ms` 弹道+击发窗口内引起约 `±45 ms` 开火时机散射。
- **执行动作**：
  1. 在 `SIM/sim/virtual_vision.py` 中引入与实车黑盒匹配的**单板斜角 PnP 法向非线性畸变与长宽比半径遮挡分布 DR**（模拟单板进场/离场角速度畸变与低双板率）；
  2. 在 `SIM/train/v3_networks.py` 的 `kalman_prior` / 状态估计分支中收紧 `omega` 过程噪声 `Q_w`（或增加高速一阶因果低通），压制单板锯齿震荡，目标实车恒速靶 `est_omega` 稳死在 `±0.2 rad/s` 内（对齐并超越同济 EKF 稳定性）；
  3. 同步增强双半径长方形低双板率下的 `r_A / r_B` 单板运动辨识与实测冷/热击发延迟标定，在 4090 上做 30–60 分钟 Real2Sim v2.3 精调并用实车 `.bbx` 回放闭环验收。

### AI-TASK-7（已完成 2026-12-23）：Real2Sim v2.4 整体精度优化（消除旋转超前偏置、慢旋换板脱靶、Yaw 突变滞后与高低板 Pitch 劈裂）
- **验收实测结果（2026-12-23 实车黑匣子 `bbx_1112` & `bbx_1368` & `bbx_r6` 离线回放 + 仿真 3-seed 闭环，`real2sim_v24_tau65_aux`）**：
  - 仿真 3-seed 闭环：`tau=0.75` 达 **`AllHit=92.02% / SpMove=84.42%`**（R4 最高 `92.42%`），ONNX 10 步 parity `2.03e-06`；
  - `bbx_1112`：`Static/Tr <=2.2°: 97.4% → 98.5%`（`std 1.32° → 0.49°`）、`SlowSpin <=2.2°: 75.0% → 86.4%`（`+11.4 pp`，`<=1.6°: 56.9% → 68.2%`）、`MidSpin <=2.2°: 85.6% → 88.9%`、`HighSpin <=2.2°: 72.9% → 78.5%`；
  - `bbx_1368`：`SlowSpin mean: +0.89° → +0.05°`（消除前沿偏置）、`MidSpin <=2.2°: 78.4% → 83.8%`、`High/Low Pitch split: 1.09° → 0.94°`、`YawJump |act0|: 0.33 → 0.40`（叠加主机侧 `safety_guard` 25° 饱和拉枪加速）。
- **背景与实测证据（2026-12-22 v2.3 实车黑匣子 `blackbox_1112757070844.bbx` & `blackbox_1368922652637.bbx` + 实测视频诊断）**：
  - 静止/平移已达 `|dy|<=1.6°: 97.3%~97.7%`（17.7 Hz），高速旋转实车锁心 `act_yaw std = 0.33°`、`est_omega std = 0.449 rad/s`、`Pitch |dp|<=1.6° = 97.2%`；当前最佳模型已归档至 `REAL/model/best/`。
  - **4 个待消除核心瓶颈**：
    1. **全转速段系统性旋转前沿超前（Over-Lead）**：静止基准 `-0.40°`，但旋转后全转速段均向旋转前方边缘偏移 `+0.7°~+1.0°`（由 `ff_yaw=72ms` 叠加 v2 `aux_ff`、`dt_fire_warm/cold=60/75ms` 偏早 ~10ms、烘焙弹速 `23.5` 低于实测中位数 `24.0 m/s` 三者同向叠加引起）；
    2. **慢/中旋（`1.0~4.0 rad/s`）换板追离场板太晚**：`SlowSpin PLATE-SWITCH` 均值偏 `+2.14°~+3.30°`，`|dy|<=1.6°` 骤降至 `23.4%~33.3%`（因有效选板角 `cos_inc_65` 放宽至 65° 且 `center_lock=[3.5, 5.0]` 偏高）；
    3. **Yaw 突变/换目标响应偏慢**：KF 马氏距离门控 `gate_p = clamp(3.0 / maha_p, 0.25, 1.0)` 把真实大跳变误当离群点压制 100~200ms，且主机侧 `yaw_scale_rad=0.20`（`11.46°`）在 >15° 跳变时饱和限速；
    4. **高低装甲板 `1.12°` Pitch 劈裂**：10% 低双板率下 `est_dz` 塌缩近 0（实测 `-0.011` vs 真实 `7.4cm`），导致高板偏低 `-0.30°`、低板偏高 `+0.82°`。
- **5 阶段执行计划**：
  1. **Stage 1（零重训离线摸底）**：基于 `REAL/model/best/v3_final.pt` 对齐实测弹速 `v_nom=24.0 m/s`，在 `bbx_1112` + `bbx_1368` 上离线扫参 `ff_yaw`（`45/52/60ms`）、`dt_fire`（`warm 48~55ms / cold 63~70ms`）与 `center_lock`（`[2.5, 3.8]` vs `[3.0, 4.5]`），锁定使慢/中/高速旋均值归零的最优物理标量组合。
  2. **Stage 2（Yaw 突变响应加速）**：
     - `REAL/src/control/safety_guard.cpp`：新增大角度饱和快速拉枪（Slew Boost）——小角度（`<10°`）完全不变以保留丝滑平移，仅当 `|act[0]| >= 0.92` 且原始视觉偏角同向 `>10°` 时平滑放开单拍拉枪步长至 `25°`（同步补单测）；
     - `SIM/train/v3_networks.py`：在 `compute_v4_causal_sequence` 中新增连续 2 帧同向大创新（`maha_p > 3.5`）快速解锁，放宽 `gate_p` 并拉升 `P_pos`，将突变收敛压至 `<80ms`。
  3. **Stage 3（慢/中旋切板 + 高低板高度差记忆强化）**：
     - `SIM/train/v3_networks.py`：收紧有效选板/开火斜角（`65° → 48°~50°`）并应用 Stage 1 最优 `center_lock` 与延迟/弹速参数；
     - `SIM/sim/target_arena.py` & `SIM/train/v3_losses.py`：提高双高度长方形靶占比（`50% → 65%`）与 `dz_max`（`0.08 → 0.11m`），强化 `dz_half_12` 监督权重，使 GRU 在 10% 低双板率下也能通过单板交替记住高低板差。
  4. **Stage 4（Real2Sim v2.4 云端精调）**：新建 `SIM/train/launch_real2sim_v24_cloud.sh`，从 `REAL/model/best/v3_final.pt` 热启动，在 RTX 4090 上执行 Stage A（6 轮全模块，加密 `1.5~4.0 rad/s` 慢中旋）+ Stage B（2 轮纯 on-policy `fire_residual`），导出 `tau=0.60 / 0.65` 两个 `*_aux.onnx`（保持 `flat_h=686` 零协议改动）。
  5. **Stage 5（实车黑匣子量化验收与部署）**：在 `bbx_1112` + `bbx_1368` 上离线对比 `best (v2.3)` vs `v2.4`，满足全部验收门槛后再推送 `origin/main` 与 `cod2`（严禁覆盖 `cod2` 现场标定 `aim_trim`）。
- **验收标准**：
  - `SlowSpin |dy|<=1.6°` 从 `56%` 提升至 `>= 72%`（`|dy|<=2.2° >= 80%`）；
  - `HighSpin |dy|<=2.2°` 从 `75%` 提升至 `>= 83%`，均值回归中心（`|mean| < 0.25°`）；
  - 高低板 Pitch 劈裂从 `1.12°` 收窄至 `< 0.50°`；
  - `|cam_yaw| > 10°` 大跳变收敛时间 `< 80ms`，且小角度平移保持 97%+ 精度与丝滑感；
  - `ctest` 8/8 PASS、`SIM` 全量单测 + ONNX 10 步 parity `< 1e-5`。

### AI-TASK-8（待执行，长期核心架构升级）：自适应转速/距离的最优切板与锁心策略学习（最大化 HPS × 命中率）
- **背景与核心洞察（2026-12-23 实车复盘）**：
  - 目前所有规则选板（包括同济的固定 `coming_angle/leaving_angle` 以及我们的固定 `leaving_angle_deg=30°` + `center_lock=[3.5, 5.0]`）都有本质天花板：最优切板时机并非固定常数，而是 **$(|\omega|, d, R_A/R_B, v_{\text{rel}}, \text{云台真实拉枪时间 } T_{\text{slew}})$** 的连续函数。
  - **追得太深**：切板时云台拉枪死区 $T_{\text{slew}}(\Delta\theta_{AB})$ 吃掉下一块板的正面黄金窗口，导致切过去打不了几发；
  - **切得太早**：在低转速（如 `1.0–1.5 rad/s`）时白白放弃当前板还能稳打的 2–4 发，甚至在临界转速（如 `2.6 rad/s`）反复横跳；
  - **纯监督 DAgger 的局限**：监督学习只能模仿教师脚本写死的 `cost_4` 规则，无法超越教师发现“输出 × 命中率”全局最优的切板时机。
- **双轨落地架构设计（零破坏现有高精度状态估计底座）**：
  1. **Phase A — 物理可微期望输出选板（Expected-HPS Value Selector，快速验证）**：
     - 在 `SIM/train/v3_networks.py` 中，对每块装甲板 $k\in\{0..3\}$ 在未来前瞻窗（如 `0~0.35s`）上积分计算**扣除云台实际拉枪耗时 $T_{\text{slew},k}$ 后的期望命中发数**：
       $$V_k = \sum_{m} \mathbb{I}\!\left(t_m \ge T_{\text{slew},k}(\Delta\psi_k)\right) \cdot \hat{P}_{\text{hit}}\!\left(\cos\theta_k(t_m), d_k(t_m)\right)$$
     - 天然满足：极低速晚切（不浪费当前板）、中速提前量随 $|\omega|$ 和近距离大跳角自动增大、高速因 $T_{\text{slew}}$ 超过过板周期自动平滑收敛到锁心，消除硬阈值跳变。
  2. **Phase B — 冻结物理估计底座 + 轻量级闭环 RL 切板/锁心决策头（`SwitchPolicyHead` + PPO）**：
     - **冻结**已验证高精度的神经物理状态估计器（GRU + KF + `PhysicsStateHead`，保护 `0.25 rad/s` 级 `omega` 与 `p_c/v_rel` 估计不退化）；
     - 新增极轻量级决策头（`<10K` 参数，保持 `flat_hidden=686` 零协议改动），输入 `(|\omega|, d, R_A, R_B, v_rel, 4板未来角/入射角, 当前云台角误差)`，输出连续的 **4 板选择概率/切板偏置 + 平滑锁心混合权重 $w_{\text{cl}}\in[0,1]$**；
     - 在 Real2Sim 全 DR 闭环环境中用 **PPO** 直接优化真实弹道奖励：
       $$R = w_{\text{hit}}\cdot \text{Hits} - w_{\text{miss}}\cdot \text{Misses} - w_{\text{slew}}\cdot \|\Delta u\|^2$$
     - 让模型自己在 `0~12 rad/s`、`0.5~8.0 m` 全域内学会“何时再打两发、何时提前切板、何时平滑锁心”，直接突破规则选板的 HPS × HitRate 帕累托前沿。
- **验收标准**：
  - 覆盖 `SlowSpin (1~2.5)`、`MidSpin (2.5~4.5)`、`HighSpin (5~12)` 及 `Spin+Move` 全转速段：在保持同等或更高命中率前提下，**综合 HPS 相比固定 `cl=[3.5,5.0]+lv=30°` 提升 `≥10%`**；
  - 任意临界转速（如 `2.5–3.5 rad/s`）无模式横跳或落点漂移；
  - 导出 ONNX 保持 `flat_h=686`、单线程推理 `< 1.0 ms`、10 步 parity `< 1e-5`。

### AI-TASK-9（部分已完成 / 持续跟进）：解决“挑板打/跳过低板”与跟板模式 Aim/Fire 时间线冲突
- **背景与实测证据（2026-12-23 `blackbox_2326548049241.bbx` 慢旋 & `blackbox_2414465762915.bbx` 高速旋 & `blackbox_2920397277575.bbx` 慢→快突变拆解）**：
  1. **高低双板严重挑板打**：慢旋中低板均 `2.40` 发/板而高板仅 `0.75` 发/板（4/12 块漏打）；高速旋中高板均 `0.82` 发/板而低板仅 `0.27` 发/板（**8/11 块即 73% 低板直接 0 发跳过**，因云台 Pitch 停在高板高度导致低板 `pit_err ≈ -3.0°`）。
  2. **跟板模式 Aim/Fire 时间线冲突**：慢旋跟板时瞄准头追 `t + tof + ff_yaw`，而火控头固定用 `t + tof + dt_fire_est` 评估；一旦为高速锁心上调 `dt_fire`（如 `80ms` vs `ff_yaw=60ms`），就会在慢旋注入 `20ms` 人工错位，导致慢旋频繁单发且偏超前。
  3. **持续高速锁心中心向落后侧（反旋转方向）漂移（`blackbox_2920397277575.bbx` `25.2–32.7s`）**：慢旋 200 发连发已稳在 `±0.15°`，但切入持续高速旋转后，单板斜角 PnP 法向偏置通过 `p_anc = p1 - R·n1` 持续把 `est_pc_yaw` 向**反旋转方向（落后侧）**拉偏（本轮右→左旋表现为右漂 `-0.12° → -0.60°`，若反向旋转则为左漂），把枪口 `gun - ctr` 拖偏至落后侧 `-0.98°`（而真实板中心 `cam_yaw1` 在前方 `+0.37°`），叠加 `est_w` 后期跌落 `-7.93 → -7.08`，导致高速旋越打越落后。
- **执行动作**：
  1. **【立即可改，已完成 2026-12-23】解耦跟板 vs 锁心火控时间线（`SIM/train/v3_networks.py`）**：在 `differentiable_4plate_ballistics` 中用锁心权重 `w_cl` 平滑混合火控评估提前量 `dt_fire_eff = (1 - w_cl) * ff_yaw + w_cl * dt_fire_est`，实测慢旋 200 发连发已稳在 `±0.15°`。
  2. **【待下次微调】单板交替双槽高低记忆（消除高速跳过 73% 低板）**：在状态估计前端/图内增加基于过中心单板交替观测的显式双槽 `(z_A, z_B)` 记忆，使高速旋转在 10% 低双板率下也能提前半拍精准切换高/低板 Pitch，实现四块板均匀连续打击。
  3. **【待下次微调】高速锁心中心无法向偏置锚定**：高速锁心阶段不再单纯依赖单板斜角法向反推 `p1 - R·n1`，改用近期过中心正面装甲板位置质心锚定水平中心 `p_c`，彻底消除持续高速旋转时云台越打越偏的问题。

---

## 每次任务结束必做收尾

1. 跑 `ctest --test-dir REAL/build --output-on-failure`（以及受影响的 `SIM/tests/`），确保全部通过；
2. 更新 `REAL/project/agent/HANDOFF.md`、`PROGRESS.md`、`TEST_RESULTS.md`（如有架构决策同步追加 `DECISIONS.md`）；
3. 保持 `REAL/docs/` 仅维持这 6 份人类文档，不新增零散 Markdown。
