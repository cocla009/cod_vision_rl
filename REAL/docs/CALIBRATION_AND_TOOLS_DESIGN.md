# REAL 实车标定与诊断工具集设计文档（`REAL/tools/`）

> **版本**：v1.0  
> **日期**：2026-12-16  
> **统一配置源**：[robot_calib.yaml](../configs/robot_calib.yaml) ｜ **总体架构**：[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)

---

## 1. 设计目标与工具总览

`REAL/tools/` 面向**实车装车标定、上场前自检、赛后黑匣子复盘**三大场景，围绕 [robot_calib.yaml](../configs/robot_calib.yaml#L49-L59) 中的全部 10 项 `calibration_status` 构建一套**极简、零外部脚本脆弱依赖、全 C++17 编译复用既有静态库**的命令行工具集。

| 工具可执行文件 | 源码文件 | 链接库 | 对应 `calibration_status` / 用途 | 当前状态 |
| --- | --- | --- | --- | --- |
| `vision_debug_viewer` | `tools/viz/vision_debug_viewer.cpp` | `real_vision` | 离线/视频可视化叠加外推框、`p_body`、`cos_inc`、Top-3 槽位 | `Verified`（已有） |
| `calib_preflight_check` | `tools/calib/calib_preflight_check.cpp` | `real_common` | **一键上车前体检**：校验 10 项标定状态、旋转矩阵正交性、模型文件、安全不变量与烘焙标量漂移 | `Verified` |
| `calib_camera` | `tools/calib/calib_camera.cpp` + `tools/calib/calib_camera_quality.hpp/.cpp` | `real_vision` + OpenCV (`highgui`) | `camera`：两阶段工具——① 实时开相机评估每帧质量（`EXCELLENT/MEDIUM/POOR`）并按 `S` 保存原图；② 基于已保存多张图计算内参 `fx/fy/cx/cy` 与 5 参数畸变并输出 YAML | `Verified` |
| `calib_imu_encoders` | `tools/calib/calib_imu_encoders.cpp` | `real_comms` | `extrinsics_imu` + `encoders`：静态零偏估计、方向符号核验（`+yaw CCW / +pitch UP / g_body`）、零位偏移标定 | `Verified` |
| `calib_handeye` | `tools/calib/calib_handeye.cpp` + `tools/calib/calib_handeye_solver.hpp/.cpp` | `real_vision` + `real_comms` + OpenCV (`highgui`) | `extrinsics_camera`：**相机-云台手眼标定**——两阶段同步采集静止棋盘格图像 + IMU 四元数，闭式+SO(3)优化求解精确 `R_pitch_from_camera`（消除安装 Roll/Pitch/Yaw 偏角） | `Verified` |
| `calib_handeye_verify` | `tools/calib/calib_handeye_verify.cpp` | `real_vision` | `extrinsics_camera` + `aim_trim`：静态已知距离装甲板测距/法向/15° 倾角残差核验与微调建议 | `Verified` |
| `blackbox_inspect` | `tools/viz/blackbox_inspect.cpp` | `real_telemetry` | `timing_vision` / `timing_action_fire` / `ballistics` / `fire_threshold`：`.bbx` 二进制解析、全链路统计报告与 CSV 导出 | `Verified` |
| `calib_latency` | `tools/calib/calib_latency.cpp` | `real_telemetry` | `timing_vision` + `timing_action_fire` + `latency_trim`：代码/推理/串口/视觉内部延迟分解、视觉-IMU 时间戳偏置互相关标定、通信纯滞后与云台伺服跟踪延迟辨识 | `Verified` |
| `comms_test_tool` | `tools/comms/comms_test_tool.cpp` | `real_comms` | **串口双向通信联调与故障诊断**：持续打印解码后的下位机上行包、周期下发固定测试数据（如全 1 协议帧/原始字节）、分层精准诊断通信失败原因 | `Verified` |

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

### 3.2 `calib_camera`（实时交互采集质量评估 + 棋盘格内参标定）

工具分为**两个清晰阶段**（通过 `--mode` 切换，默认 `calibrate` 保持向后兼容）：

#### 阶段 1：实时开相机评估与按 `S` 保存（`--mode capture`）
- **命令行**：
  ```bash
  calib_camera --mode capture --images-dir <dir> \
               --cols <inner_cols> --rows <inner_rows> --square-mm <mm> \
               [--config <robot_calib.yaml>] \
               [--source <hik|v4l2|video>] [--camera-id 0] [--video <path>] \
               [--target-count 20]
  ```
- **数据源**：
  - `hik`（默认若编译开启 `ENABLE_HIK_CAMERA=ON`）：复用 `real_vision::CameraDriver` 实时抓取海康相机帧；
  - `v4l2`：通过 `cv::VideoCapture(camera_id)` 打开普通 USB 相机；
  - `video`：回放本地视频文件（便于无相机离线调试交互界面与质量评分）。
- **每帧实时质量评估（`calib_camera_quality.hpp/.cpp`，纯算法零 `highgui` 依赖，可离线单测）**：
  - 未检出完整棋盘格 → 判为 **`POOR`（差）**，`can_save = false`。
  - 检出棋盘格并经 `cornerSubPix` 精修后，综合 **4 项可解释指标** 评定等级 **`EXCELLENT`（优秀）/ `MEDIUM`（中等）/ `POOR`（差）**：
    1. **清晰度（Sharpness）**：棋盘格 ROI 拉普拉斯方差 `lap_var`（检测失焦与运动模糊）；
    2. **画面占比与边界安全（Coverage & Margin）**：棋盘格凸包/外接四边形面积占整图面积比（理想 `12% ~ 55%`，过小 `< 6%` 判差）及角点到图像边缘最小边距（防贴边截断）；
    3. **透视/倾角丰富度（Perspective / Skew）**：棋盘格对边长度比与长宽透视变形，避免全部正面平行导致焦距/主点退化；
    4. **相对已保存样本的新颖度（Novelty）与 3×3 九宫格覆盖**：用归一化中心 `(cx_n, cy_n)`、面积 `area_n`、倾角 `skew_n` 计算与所有已保存样本的最小特征距离；若与历史帧过于接近，直接标为 **`POOR (DUPLICATE)`**，防止重复保存废图。
- **图像实时叠加（HUD，全 ASCII 防 OpenCV 字体乱码）**：
  - 绘制棋盘格角点连线（`cv::drawChessboardCorners`）；
  - 顶部彩色状态栏：绿色 `EXCELLENT [READY - Press S]` / 黄色 `MEDIUM [OK - Press S]` / 红色 `POOR [SKIP - <reason>]`，并显示 4 项子指标数值；
  - 右上角绘制 **3×3 画面覆盖九宫格**（已覆盖格高亮）与计数 `Saved: k / target_count`；
  - 底部快捷键栏：`[S] Save  [F] Force Save  [C] Calibrate Now  [Q/ESC] Quit`。
- **按键交互**：
  - **`S` / `s`**：仅当 `EXCELLENT` 或 `MEDIUM` 时，将**未叠加 HUD 的原始干净帧**保存至 `<images-dir>/calib_0001.png`... 并更新历史样本池与九宫格；若为 `POOR` 则在终端/画面提示原因并拒绝保存；
  - **`F` / `f`**：仅检出棋盘格时允许强制保存当前帧；
  - **`C` / `c`**：若已保存 `>= 5` 张，立即结束采集并直接调用阶段 2 计算内参与畸变；
  - **`Q` / `q` / `ESC`**：退出采集。

#### 阶段 2：基于已保存多张图片计算内参与畸变（`--mode calibrate`，默认）
- **命令行**：
  ```bash
  calib_camera [--mode calibrate] --images-dir <dir> \
               --cols <inner_cols> --rows <inner_rows> --square-mm <mm> \
               [--config <robot_calib.yaml>] [--max-rms-px 0.5]
  ```
- **核心流程**：
  1. 扫描 `--images-dir` 下全部 `.png/.jpg/.jpeg/.bmp` 图像（按文件名排序），逐张检出棋盘格 + `cornerSubPix` 并打印单图质量等级；
  2. 若指定 `--config`，核对图像分辨率与 `camera.resolution_px` 一致；
  3. 至少需要 `>= 5` 张有效图，调用 `cv::calibrateCamera`（OpenCV 5 参数 `plumb_bob`：`k1, k2, p1, p2, k3`）；
  4. 打印每张图的单图重投影误差（方便剔除异常坏图）、总 RMS 重投影误差（px）与可直接粘贴到 `robot_calib.yaml` 的标准 YAML 片段（`resolution_px`、`intrinsics`、`distortion`）；若 `rms > max_rms_px` 打印警告并返回非零退出码。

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
  2. **`check-signs`（引导式 3 阶段交互符号核验向导）**：
     - 程序按状态机逐步提示操作手动作，并实时刷新当前转角，检测到转动幅度达标后自动进入下一步：
       - **Step 1/3（采集基准）**：提示保持云台水平对正前方静止，采集基准 `yaw_imu / pitch_imu / yaw_enc / pitch_enc / g_body`；
       - **Step 2/3（转 Yaw）**：提示将云台**向左（俯视逆时针 CCW）转动 ≥ 20°**，实时显示 `Δyaw_imu` 与 `Δyaw_enc`；检测到任一轴达到 `≥ 20°` 后自动判定 `yaw_imu` 与 `yaw_enc` 方向是否正确，并自动提示进入下一步；
       - **Step 3/3（转 Pitch）**：提示将枪管**向上抬头 ≥ 12°**，实时显示 `Δpitch_imu`、`Δpitch_enc` 与 `g_body.x`；检测到达到 `≥ 12°` 后自动判定 `pitch_imu`、`pitch_enc` 与 `g_body.x < 0` 一致性；
     - 结束后汇总全部结果；若编码器符号反向，直接打印修正后的 `yaw_sign_to_std_ccw` / `pitch_sign_to_std_elev_up` YAML 片段。支持 `--step-timeout-s`（默认 20 s）与 `--offline-demo`（自动模拟 3 阶段轨迹用于离线 CTest）。
  3. **`zero-offset`（编码器零位标定）**：
     - 确认符号正确后，手动将云台 Yaw 对正底盘正前方中轴线、并用水平仪将枪管 Pitch 调至绝对水平（0°），保持静止采样 2 s，用圆均值计算 `yaw_zero_offset_rad` 与算术均值计算 `pitch_zero_offset_rad` 输出 YAML 片段。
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

### 3.7 `comms_test_tool`（串口双向通信联调与故障诊断工具）

- **定位**：在执行任何串口标定或启动主程序前，独立验证上下位机物理链路、波特率、极简帧格式（`0xA5 + payload + 0x5A`，上行 74 B / 下行 18 B）与双向收发是否正常；通信失败时**精确定位到具体出错层级与原因**，避免黑盒排查。
- **命令行**：
  ```bash
  comms_test_tool --config <robot_calib.yaml> \
                  [--device /dev/ttyACM0] [--baud 921600] \
                  [--tx-pattern <ones|zeros|raw-ones|none>] [--tx-hz 50] \
                  [--tx-active <0|1>] [--tx-fire <0|1>] [--tx-yaw <rad>] [--tx-pitch <rad>] \
                  [--print-hz 10] [--raw-hex] [--duration-s 0] \
                  [--offline-demo] [--offline-fault <none|silence|no-sof|bad-eof>]
  ```
- **下行发送模式（`--tx-pattern`，默认 `ones`）**：
  1. `ones`（默认）：按极简 `HOST_TO_MCU` 18 字节协议帧封装（`SOF=0xA5` + 16 B 载荷 + `EOF=0x5A`），载荷默认全 1：`control_active=1`、`fire=1`、`yaw_cmd_rad=1.0f`、`pitch_cmd_rad=1.0f`、`reserved=0x01010101u`（`seq` 随发送递增；可通过 `--tx-active / --tx-fire / --tx-yaw / --tx-pitch` 单独覆盖某字段；启动时若 `fire=1` 打印安全警告提醒断摩擦轮/拨弹供电）；
  2. `zeros`：极简 18 字节协议帧，载荷全 0（`control_active=0, fire=0, yaw_cmd_rad=0, pitch_cmd_rad=0, reserved=0`），用于安全验证链路但不触发动作；
  3. `raw-ones`：不经协议封装，直接周期发送 18 字节固定全 `0x01` 原始字节流，用于下位机尚未接入协议解析时的最底层字节连通性测试；
  4. `none`：纯监听模式，只收不发。
- **上行接收打印（通信成功时）**：
  - 按 `--print-hz`（默认 `10` Hz；`0` 表示每包打印）持续刷新输出：
    - 链路统计：`RX ok / Hz`、`TX ok / err`、各类错误计数（`eof / seq_gap / non_finite`）；
    - 完整解包字段：`seq`、`enemy_color (RED/BLUE)`、`flags` 位展开（`aim/imu/quat`）、`quat_wxyz`、`yaw_imu / pitch_imu / chassis_pitch`（同时显示 rad 与 deg）、`gyro_raw`、`accel_raw`、`yaw_enc_raw / pitch_enc_raw`、`v_prev_ms`、`heat_remaining`；
    - 开启 `--raw-hex` 时同时打印最新 TX/RX 帧的十六进制字节流。
- **分层故障精准诊断（通信失败时）**：
  1. **串口打开失败（`OPEN_FAIL`）**：在打开前/失败后根据 `errno` 与配置精确指出原因：
     - 波特率不在 `SerialTransport` 支持列表；
     - `ENOENT`：设备节点不存在（提示检查 USB 线与 `ls /dev/ttyACM* /dev/ttyUSB*`）；
     - `EACCES`：无权限（提示 `sudo usermod -aG dialout $USER` 或检查权限）；
     - `EBUSY`：设备被占用（提示 `lsof` / `fuser`）；
     - 其他 `errno` 直接打印 `strerror(errno)`。
  2. **无字节到达（`RX_SILENCE`）**：串口已打开但连续 ≥ 1.0 s 收到 0 字节 → 提示检查 TX/RX 线序、共地、下位机上电与发送开关、或设备号。
  3. **有字节但无帧头（`NO_SOF`）**：持续收到原始字节但从未匹配到 `0xA5` → 提示检查波特率/8N1 配置与帧头定义，并输出前 32 字节 Hex Dump。
  4. **帧尾错误 / 帧长不匹配（`EOF_ERROR`）**：检测到 `0xA5` 并在收满 74 字节后，偏移 73 处的帧尾不是 `0x5A` → 提示检查下位机结构体大小（须 72 B 紧凑布局 `#pragma pack(1)`）、帧尾 `0x5A` 或线路干扰，并打印样本 Hex Dump。
  5. **发送失败（`TX_ERROR`）**：`write_all()` 返回失败 → 提示 USB 断开或串口挂起。
  6. **链路已通但数据告警**：持续监测 `seq` 跳号（`SEQ_GAP`）、`flags` 中 `imu_valid=0 / quat_valid=0` 以及 `NaN/Inf` 非有限数，明确区分“串口链路故障”与“下位机传感器未就绪”。

---

### 3.8 `calib_handeye`（相机-云台手眼旋转标定工具：`R_pitch_from_camera`）

- **定位**：在完成相机内参标定（Step 1）与 IMU 零偏/符号核验（Step 3）后，通过固定静止棋盘格 + 多角度转动云台同步采集图像与 IMU 四元数，精确求解相机到 `pitch_link` 的 3×3 旋转矩阵 `R_pitch_from_camera`，一次性消除支架加工/装配引入的 **Roll / Pitch / Yaw** 安装偏角（平移 `cam_off_true_m` 仍按 CAD/卡尺测量填入）。
- **数学原理（静止靶标 $AX=XB$ + SO(3) 一致性精修）**：
  - 静止棋盘格在世界系下的姿态 $R_{\text{world}\leftarrow\text{board}}$ 恒定：
    $$R_{\text{world}\leftarrow\text{board}} = R_{\text{world}\leftarrow\text{pitch}}^{(i)} \cdot X \cdot R_{\text{cam}\leftarrow\text{board}}^{(i)}, \quad X = R_{\text{pitch}\leftarrow\text{cam}}$$
  - 其中 $R_{\text{world}\leftarrow\text{pitch}}^{(i)} = R_{\text{world}\leftarrow\text{imu}}^{(i)} \cdot R_{\text{pitch}\leftarrow\text{imu}}^T$ 来自下位机四元数，$R_{\text{cam}\leftarrow\text{board}}^{(i)}$ 来自 `cv::solvePnP`；
  - 由所有样本对 $(i,j)$ 构造旋转方程 $A_{ij} X = X B_{ij}$，先用 **Park-Martin 闭式对数映射 SVD** 求得全局初值 $X_0 \in SO(3)$，再在李代数 $\mathfrak{so}(3)$ 上做 **Gauss-Newton 迭代精修**，直接最小化所有样本推算出的世界系棋盘格姿态与均值姿态的旋转残差 $\sum_i \|\log(R_{\text{mean}}^T R_{\text{world}\leftarrow\text{pitch}}^{(i)} X R_{\text{cam}\leftarrow\text{board}}^{(i)})\|^2$。
- **两阶段命令行**：
  ```bash
  # 阶段 1：实时同步采集（相机图像 + 串口 IMU 四元数，静止检测防运动模糊/时延误差）
  calib_handeye --mode capture \
                --source <hik|v4l2|video> [--camera-id 0] [--video <path>] \
                --data-dir <dir> --cols 9 --rows 6 --square-mm 25.0 \
                --config <robot_calib.yaml> [--device /dev/ttyACM0] [--baud 921600] \
                [--target-count 15] [--max-gyro-rads 0.05]

  # 阶段 2：离线标定计算（默认模式；读取 data-dir/samples.csv 与图片，输出 R_pitch_from_camera）
  calib_handeye --mode calibrate \
                --data-dir <dir> --cols 9 --rows 6 --square-mm 25.0 \
                --config <robot_calib.yaml> [--max-rot-rms-deg 1.0]
  ```
- **采集阶段（`--mode capture`）交互与防错**：
  - 实时检测棋盘格角点、实时接收串口 IMU 四元数（要求 `imu_valid=1`、`quat_valid=1` 且龄期 `< 100 ms`）、实时检测云台静止状态（`||gyro_raw|| < max_gyro_rads`）；
  - 画面 HUD 叠显：棋盘格状态、`IMU OK/STALE`、`STILL/MOVING`、相对已存样本的最小角度变化（建议每帧转动 `>= 5°`）、`[READY - Press S]` 与 `Saved: k / target`；
  - 按 `S` 保存干净原图 `sample_0001.png` 并在 `samples.csv` 追加一行（`image_file,qw,qx,qy,qz,yaw_imu,pitch_imu,flags`）；按 `F` 强制保存；采满 `>= 8` 张按 `C` 直接现场解算；按 `Q/ESC` 退出。
- **标定阶段（`--mode calibrate`）输出**：
  - 打印每张样本的棋盘格 PnP 重投影误差与手眼旋转残差 `[SAMPLE k] rot_err=... deg`；
  - 打印总体 `rot_rms_deg`、`rot_max_deg`（超过 `--max-rot-rms-deg` 返回退出码 `1`）；
  - 打印相对名义前视外参 `[[0,0,1],[-1,0,0],[0,-1,0]]` 的安装偏角 `(roll_deg, pitch_deg, yaw_deg)`；
  - 输出可直接粘贴至 `robot_calib.yaml` 的 `extrinsics.camera_to_pitch_link.R_pitch_from_camera` YAML 片段。
- **无 GUI 算法分离**：纯 Eigen3 求解器独立于 `tools/calib/calib_handeye_solver.hpp/.cpp`（零 OpenCV / highgui / comms 依赖），便于离线单元测试直接验证精度。

---

## 4. 单元测试验收清单（`tests/test_tools_module.cpp`，CTest: `tools_module`）

所有工具必须在无真实相机、无真实串口的离线环境下通过自动化验证：
1. **`calib_preflight_check` 测试**：对默认 `REAL/configs/robot_calib.yaml` 运行返回退出码 `0`（报告 10 项 `[TODO]` 警告但无 `ERROR`）；加 `--strict` 返回非零（因为 10 项尚未实车标定）。
2. **`calib_camera` 质量评估与合成棋盘格标定测试**：
   - **质量分级单测（无 GUI）**：调用 `calib_camera_quality` 对清晰适中棋盘格、重度高斯模糊图、过小占比图、完全重复姿态图及无棋盘格黑图分别评估，验证清晰新姿态判为 `EXCELLENT/MEDIUM`（`can_save=true`），重度模糊/过小/重复/无棋盘格判为 `POOR`（`can_save=false`）；
   - **端到端标定单测**：用 OpenCV 渲染 ≥ 6 张不同位姿的已知内参棋盘格图片到临时目录，运行 `calib_camera --mode calibrate` 验证成功收敛、RMS `< 0.5 px`、`fx/fy` 与真值偏差 `< 5%` 且输出包含 `resolution_px:`。
3. **`calib_imu_encoders` 离线标定测试**：运行 `--mode static --offline-demo` 与 `--mode zero-offset --offline-demo`，验证退出码 `0` 且输出合理 YAML 片段。
4. **`calib_handeye_verify` 真图测试**：对 `REAL/tests/data/sp_vision25_demo_frame100.jpg` 运行，验证成功检出目标并输出 `p_body_m`、`cos_inc`、`n_body` 报告（退出码 `0`）。
5. **`blackbox_inspect` 复盘与 CSV 导出测试**：先用 `BlackBoxLogger` 生成一个包含已知 40 帧（含 2 次间隔 50 ms 的开火事件）的临时 `.bbx`，运行 `blackbox_inspect --export-csv`，验证退出码 `0`、报告统计正确且生成的 CSV 行数 = 表头 + 40 行。
6. **`calib_latency` 合成延迟标定测试**：用 `BlackBoxLogger` 生成包含已知视觉时间戳偏移（如 `+18.0 ms`）与已知纯通信延迟 + 一阶云台响应（如 `tau_d = 6 ms`，一阶时间常数 `15 ms`）的 300 帧合成 `.bbx`，运行 `calib_latency --mode all`，验证反推的 `vision_age_bias_ms` 误差 `< 2.5 ms`、`host_to_mcu_ms` 误差 `< 3.0 ms`，且报告完整输出退出码 `0`。
7. **`comms_test_tool` 离线双向通信与故障诊断测试**：通过 `--offline-demo` 分别测试正常双向收发（验证解码输出 + TX 全 1 协议帧 18 B 自检通过、退出码 `0`）以及 3 种故障注入（`silence / no-sof / bad-eof`），验证每种故障均能精准输出对应的 `[DIAG][...]` 诊断标签并返回非零退出码 `1`。
8. **`calib_handeye` 求解器精度与端到端离线标定测试**：
   - **纯数学求解单测**：用已知真值 `R_pitch_from_camera`（名义外参叠加已知 Roll/Pitch/Yaw 安装偏角）+ 15 组覆盖 Yaw/Pitch 激励的合成四元数与加噪观测，调用 `solve_handeye_rotation()` 验证恢复误差 `< 0.25°`、正交误差 `< 1e-10`；
   - **端到端 CLI 单测**：渲染 10 张不同云台姿态下的静止棋盘格合成图像并写入 `samples.csv`，运行 `calib_handeye --mode calibrate` 验证退出码 `0`、`rot_rms_deg < 1.0`、输出含 `R_pitch_from_camera:` YAML 片段且反推角度与真值一致。
