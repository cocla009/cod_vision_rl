# REAL 实车标定与诊断工具集设计文档（`REAL/tools/`）

> **版本**：v1.0  
> **日期**：2026-12-16  
> **统一配置源**：[robot_calib.yaml](../configs/robot_calib.yaml) ｜ **总体架构**：[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)

---

## 1. 设计目标与工具总览

`REAL/tools/` 面向**实车装车标定、上场前自检、赛后黑匣子复盘**三大场景，围绕 [robot_calib.yaml](../configs/robot_calib.yaml#L49-L59) 中的全部 10 项 `calibration_status` 构建一套**极简、零外部脚本脆弱依赖、全 C++17 编译复用既有静态库**的命令行工具集。

| 工具可执行文件 | 源码文件 | 链接库 | 对应 `calibration_status` / 用途 | 当前状态 |
| --- | --- | --- | --- | --- |
| `vision_debug_viewer` | `tools/vision_debug_viewer.cpp` | `real_vision` | 离线/视频可视化叠加外推框、`p_body`、`cos_inc`、Top-3 槽位 | `Verified`（已有） |
| `calib_preflight_check` | `tools/calib_preflight_check.cpp` | `real_common` | **一键上车前体检**：校验 10 项标定状态、旋转矩阵正交性、模型文件、安全不变量与烘焙标量漂移 | `Verified` |
| `calib_camera` | `tools/calib_camera.cpp` | `real_common` + OpenCV | `camera`：棋盘格内参 `fx/fy/cx/cy` 与 5 参数畸变 `k1/k2/p1/p2/k3` 标定并输出可直接粘贴的 YAML 片段 | `Verified` |
| `calib_imu_encoders` | `tools/calib_imu_encoders.cpp` | `real_comms` | `extrinsics_imu` + `encoders`：静态零偏估计、方向符号核验（`+yaw CCW / +pitch UP / g_body`）、零位偏移标定 | `Verified` |
| `calib_handeye_verify` | `tools/calib_handeye_verify.cpp` | `real_vision` | `extrinsics_camera` + `aim_trim`：静态已知距离装甲板测距/法向/15° 倾角残差核验与微调建议 | `Verified` |
| `blackbox_inspect` | `tools/blackbox_inspect.cpp` | `real_telemetry` | `timing_vision` / `timing_action_fire` / `ballistics` / `fire_threshold`：`.bbx` 二进制解析、全链路统计报告与 CSV 导出 | `Verified` |
| `calib_latency` | `tools/calib_latency.cpp` | `real_telemetry` | `timing_vision` + `timing_action_fire` + `latency_trim`：代码/推理/串口/视觉内部延迟分解、视觉-IMU 时间戳偏置互相关标定、通信纯滞后与云台伺服跟踪延迟辨识 | `Verified` |

> **为什么 `blackbox_inspect` 采用 C++ 实现？**  
> `.bbx` 直接写入 `real_aim::BlackBoxFrame` 的原始二进制内存布局。用 C++ 工具直接包含 `common/types.hpp` 与 `telemetry/blackbox_format.hpp`，可在编译期 100% 保证结构对齐零偏差，同时通过 `--export-csv` 输出扁平 CSV 供任意 Python / Excel 脚本画图分析。

---

## 2. 推荐实车标定工作流（上电前到实弹）

```mermaid
flowchart LR
    S1["1. calib_camera\n棋盘格内参/畸变"] --> S2["2. calib_imu_encoders\nIMU 静态零偏 + 符号/编码器零位"]
    S2 --> S3["3. calib_handeye_verify\n静态 2m 装甲板外参/倾角/测距核验"]
    S3 --> S4["4. calib_preflight_check\n一键配置与安全红线体检"]
    S4 --> S5["5. real_aim_app\n实车静态 -> 低速 -> 高速联调"]
    S5 --> S6["6. blackbox_inspect\n延迟/帧率/20Hz火控/弹速复盘"]
```

---

## 3. 各工具详细规格

### 3.1 `calib_preflight_check`（一键上车前体检）

- **命令行**：
  ```bash
  calib_preflight_check --config <robot_calib.yaml> [--strict]
  ```
- **检查项（分 `ERROR` 与 `WARN` 两级）**：
  1. **YAML 可加载性与活动模型有效**：`load_calib_config()` 成功，`active_model()` 非空。
  2. **关键模型文件存在性**：`active_model->onnx_path`、`vision_detector.yolo.model_path`（及同名 `.bin`）、`traditional.classifier_model_path`（缺失报 `ERROR`）。
  3. **旋转矩阵合法性**：`R_pitch_from_camera` 与 `R_pitch_from_imu` 满足 $\|R^T R - I\|_F < 10^{-4}$ 且 $|\det(R) - 1| < 10^{-4}$（不满足报 `ERROR`）。
  4. **安全护栏不变量**：
     - `soft_min_deg >= hard_min_deg` 且 `soft_max_deg <= hard_max_deg` 且 `soft_min_deg < soft_max_deg`；
     - `fire.min_interval_ms >= 1000.0 / fire.max_hz - 1e-6`（且 `max_hz <= 20.0 + 1e-6`）；
     - `fire_logit_threshold` 落在 `threshold_bounds` 内；
     - `|aim_trim.yaw_bias_rad|`、`|aim_trim.pitch_bias_rad|` ≤ `deg2rad(max_abs_bias_deg)`（超限报 `WARN`）。
  5. **实测物理量 vs ONNX 烘焙标量漂移核对**：
     - `||cam_off_true_m - baked.cam_off_pivot_m|| > 0.05 m` → `WARN`；
     - `|muzzle_fwd_true_m - baked.ballistics.muzzle_fwd_m| > 0.03 m` → `WARN`（提示需零重训重导）；
     - `ballistics_measured.air_drag_k_1_per_m` 相对 `baked.ballistics.air_drag_k` 偏离 `> 15%` → `WARN`；
     - `timing.action_and_fire` 是否落在训练 DR 区间（`host_to_mcu_ms ∈ [3, 9]`，`trigger_to_exit_delay_ms ∈ [28, 42]`）→ 超出报 `WARN`。
  6. **10 项 `calibration_status` 逐项清单**：打印 `[OK]` / `[TODO]` 表格；默认模式未标定项记 `WARN`（退出码 `0`），加 `--strict` 时任意未标定项或 `ERROR` 均返回非零退出码 `1`。

---

### 3.2 `calib_camera`（棋盘格内参标定）

- **命令行**：
  ```bash
  calib_camera --images-dir <dir> --cols <inner_cols> --rows <inner_rows> \
               --square-mm <mm> [--config <robot_calib.yaml>] [--max-rms-px 0.5]
  ```
- **核心流程**：
  1. 扫描 `--images-dir` 下全部 `.png/.jpg/.jpeg/.bmp` 图像（按文件名排序）；
  2. 若指定 `--config`，核对图像分辨率与 `camera.resolution_px` 一致；
  3. 对每张图调用 `cv::findChessboardCorners`（`CALIB_CB_ADAPTIVE_THRESH | CALIB_CB_NORMALIZE_IMAGE | CALIB_CB_FAST_CHECK`）+ `cv::cornerSubPix`；
  4. 至少需要 `>= 5` 张有效棋盘格图像，调用 `cv::calibrateCamera`（OpenCV 5 参数 `plumb_bob`：`k1, k2, p1, p2, k3`）；
  5. 输出每张图检出结果、总 RMS 重投影误差（px）与可直接粘贴到 `robot_calib.yaml` `camera:` 节的标准 YAML 文本；若 `rms > max_rms_px` 打印明确警告并返回非零退出码。

---

### 3.3 `calib_imu_encoders`（IMU 零偏与编码器符号/零位标定）

- **命令行**：
  ```bash
  calib_imu_encoders --config <robot_calib.yaml> \
                     --mode <static|check-signs|zero-offset> \
                     [--duration-s 5.0] [--offline-demo]
  ```
- **三种模式**：
  1. **`static`（静止水平零偏标定）**：
     - 连续采集 `duration_s` 秒（至少 200 帧有效 `MCU_TO_HOST` 包），在应用 `bias=0, scale=1` 的原始读数上统计：
       - `gyro_raw` 均值（即建议 `gyro_bias_rads`）与标准差；
       - 经 `R_pitch_from_imu` 旋至 body 系后的比力均值与 `[0, 0, +9.81]` 差值，反旋回 IMU 系输出建议 `accel_bias_ms2`；
       - 校验 `g_body` 与 `[0, 0, -1]` 夹角（若 `> 2°` 提示检查 IMU 水平安装或 `R_pitch_from_imu`）；
     - 打印可直接粘贴到 `robot_calib.yaml` `extrinsics.imu_to_pitch_link:` 的 YAML 片段。
  2. **`check-signs`（方向符号核验）**：
     - 读取当前 `RobotState` 快照并打印实时 `yaw_imu_rad / pitch_imu_rad / g_body / yaw_enc_rad / pitch_enc_rad`，对照标准系约定自动给出符号自检提示（向左转 `+yaw`、向上抬头 `+pitch` 且 `g_body.x < 0`）。
  3. **`zero-offset`（编码器零位标定）**：
     - 云台手动摆正至机械水平正前方后采集 1 s 平均原始编码器角，输出建议 `yaw_zero_offset_rad` 与 `pitch_zero_offset_rad` YAML 片段。
- **离线可测（`--offline-demo`）**：
  - 注入合成带已知 `gyro_bias / accel_bias` 与编码器零偏的 `ByteTransport` 流，验证工具能准确反推出标定参数且退出码为 `0`（不触碰真实串口）。

---

### 3.4 `calib_handeye_verify`（静态装甲板外参、倾角与微调核验）

- **命令行**：
  ```bash
  calib_handeye_verify --config <robot_calib.yaml> --image <path> \
                       --true-dist-m <d> [--true-y-m 0.0] [--true-z-m 0.0] \
                       [--enemy-color <red|blue>]
  ```
- **核心流程**：
  1. 加载 `CalibConfig` 并构造 `real_vision::VisionPipeline(cfg.vision)`，设置敌方颜色（若命令行指定）；
  2. 对输入图像执行 `process_frame_debug(bgr, ts, g_body)`；
  3. 取最正对板 `plates[0]`（若无有效检测返回非零退出码并提示原因）：
     - 打印 `p_body_m` 与真值 `[true_dist_m, true_y_m, true_z_m]` 的三轴误差（mm）与水平/俯仰角误差（deg / rad）；
     - 打印 `n_body`、`t_body`、`cos_inc` 以及 `|dot(n_body, up_body)|`（验证 15° 倾角消除 `< 1e-4`）；
     - 若角误差在 `tunables.aim_trim.max_abs_bias_deg` 内，打印建议 `aim_trim` YAML 片段；若超出则警告**禁止用 `aim_trim` 掩盖，须先排查外参 `R_pitch_from_camera` 或内参**。

---

### 3.5 `blackbox_inspect`（黑匣子 `.bbx` 复盘分析与 CSV 导出）

- **命令行**：
  ```bash
  blackbox_inspect --input <file.bbx> [--config <robot_calib.yaml>] [--export-csv <out.csv>]
  ```
- **核心流程**：
  1. 读取并校验 64 字节 `BlackBoxFileHeader`（`magic == "RLAIMBB1"`、`version == 1`、`record_size == sizeof(real_aim::BlackBoxFrame)`）；
  2. 顺序读取全部 `BlackBoxFrame` 并计算打印诊断报告：
     - **基础信息**：总帧数、总时长（s）、有效主循环频率（Hz）、拍间间隔 `dt_ms`（`P50 / P95 / P99 / Max`）；
     - **策略推理**：`infer_ms`（`P50 / P95 / P99 / Max`）；
     - **视觉链路**：有效目标占比、`vision_age_ms`（`P50 / P95 / P99 / Max`）、新帧超 `new_frame_max_age_ms`（50 ms）帧数、超 `stale_timeout_ms`（500 ms）帧数、`target_epoch` 切换次数；
     - **控制与火控**：`control_active` 占比、总开火次数、实测平均射频（Hz）、最小相邻发弹间隔（ms，核对 `>= 50 ms` 硬锁）、`v_prev_ms` 最小/均值/最大、`heat_remaining` 最小值；
  3. 若指定 `--export-csv <out.csv>`，导出标准带表头 CSV（每帧一行：`tick,now_ns,frame_seq,vis_valid,vis_age_ms,p0_x,p0_y,p0_z,yaw_imu,pitch_imu,chassis_pitch,g_x,g_y,g_z,act0,act1,act2,infer_ms,fire_ready,control_active,yaw_cmd,pitch_cmd,fire,v_prev_ms,heat_remaining`）。

---

### 3.6 `calib_latency`（全链路延迟标定工具）

- **命令行**：
  ```bash
  calib_latency --input <file.bbx> [--config <robot_calib.yaml>] \
                [--mode <all|code|vision-imu|gimbal-cmd|fire>] [--max-lag-ms 150]
  ```
- **核心分析项**：
  1. **`code`（代码与传感器链路延迟分解）**：
     - 统计主循环拍间 `loop_dt_ms`（对比 `policy_period_ms = 10 ms`）、策略推理 `infer_ms`（预算 `< 1.5 ms`）、IMU 串口龄期 `now_ns - state.rx_ts_ns`（预算 `<< 50 ms`）、视觉新帧龄期 `now_ns - vis.exposure_ts_ns`（仅新帧，预算 P99 `<= 50 ms`）的 `P50 / P95 / P99 / Max`。
  2. **`vision-imu`（视觉-IMU 时间戳偏置标定 → `tunables.latency_trim.vision_age_bias_ms`）**：
     - 实车操作：静态装甲板置于视野内，操作手手动左右晃动云台 5–10 s 录制 `.bbx`。
     - 算法：提取解卷绕 IMU 偏航角 $x(t) = \text{unwrap}(\psi_{\text{imu}}(t))$ 与视觉新帧目标体坐标系方位角 $y(t_{\text{vis}}) = -\text{atan2}(p_{0,y}, p_{0,x})$；在 $\delta \in [-\text{max\_lag}, +\text{max\_lag}]$（1 ms 步进 + 抛物线亚采样插值）上最大化 $\Delta y(t_{\text{vis}})$ 与 $\Delta x(t_{\text{vis}} - \delta)$ 的皮尔逊相关系数，直接输出建议 `vision_age_bias_ms`（正值表示图像实际曝光早于 `exposure_ts_ns`）与 YAML 片段；若云台激励不足（`std(x) < 0.03 rad`）给出明确提示。
  3. **`gimbal-cmd`（通信纯滞后与云台伺服跟踪延迟辨识 → `host_to_mcu_ms` & 模型选型）**：
     - 实车操作：开启自瞄静态/低速跟踪录制 `.bbx`（`control_active == true`）。
     - 算法：对连续激活段，一方面用 `du(t)` 与 `dm(t + lag)` 互相关（1 ms 网格 + 抛物线插值）估计总跟踪滞后 `total_lag_ms`（对照 `baked.dt_aim_ff_ms`：`ff12_tuned = 12 ms` vs `raw_ff25 = 25 ms`）；另一方面对一阶伺服 + 纯传输滞后模型 $m_k - m_{k-1} \approx \alpha (u(t_k - \tau_d) - m_{k-1})$ 在 $\tau_d \in [0, 30]\text{ ms}$ 网格上做闭式最小二乘拟合，分离出纯通信/死区延迟 $\tau_d$（核对训练 DR `3~9 ms`）与电机等效时间常数。
  4. **`fire`（发弹链路参考核对 → `trigger_to_exit_delay_ms`）**：
     - 统计 `cmd.fire == true` 到下一次裁判系统 `v_prev_ms` 变化的间隔作为参考，并明确提示精确出膛延迟（训练 DR `28~42 ms`）须辅以 240 fps 手机慢动作拍摄标定。

---

## 4. 单元测试验收清单（`tests/test_tools_module.cpp`，CTest: `tools_module`）

所有工具必须在无真实相机、无真实串口的离线环境下通过自动化验证：
1. **`calib_preflight_check` 测试**：对默认 `REAL/configs/robot_calib.yaml` 运行返回退出码 `0`（报告 10 项 `[TODO]` 警告但无 `ERROR`）；加 `--strict` 返回非零（因为 10 项尚未实车标定）。
2. **`calib_camera` 合成棋盘格测试**：用 OpenCV 内存渲染 ≥ 6 张不同位姿的已知内参棋盘格图片到临时目录，运行 `calib_camera` 验证成功收敛、RMS `< 0.5 px` 且标定出的 `fx/fy` 与真值偏差 `< 5%`。
3. **`calib_imu_encoders` 离线标定测试**：运行 `--mode static --offline-demo` 与 `--mode zero-offset --offline-demo`，验证退出码 `0` 且输出合理 YAML 片段。
4. **`calib_handeye_verify` 真图测试**：对 `REAL/tests/data/sp_vision25_demo_frame100.jpg` 运行，验证成功检出目标并输出 `p_body_m`、`cos_inc`、`n_body` 报告（退出码 `0`）。
5. **`blackbox_inspect` 复盘与 CSV 导出测试**：先用 `BlackBoxLogger` 生成一个包含已知 40 帧（含 2 次间隔 50 ms 的开火事件）的临时 `.bbx`，运行 `blackbox_inspect --export-csv`，验证退出码 `0`、报告统计正确且生成的 CSV 行数 = 表头 + 40 行。
6. **`calib_latency` 合成延迟标定测试**：用 `BlackBoxLogger` 生成包含已知视觉时间戳偏移（如 `+18.0 ms`）与已知纯通信延迟 + 一阶云台响应（如 `tau_d = 6 ms`，一阶时间常数 `15 ms`）的 300 帧合成 `.bbx`，运行 `calib_latency --mode all`，验证反推的 `vision_age_bias_ms` 误差 `< 2.5 ms`、`host_to_mcu_ms` 误差 `< 3.0 ms`，且报告完整输出退出码 `0`。
