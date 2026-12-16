# RL_aim REAL 实机自瞄部署系统

基于强化学习与神经物理融合模型（`Model A v4.1-fix`，78 维观测 / 685 维隐状态）的 RoboMaster 实机 C++17 自瞄部署工程。

- 详细架构设计：[docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md)
- 当前进度与实测记录：[docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md)
- 唯一配置与标定源：[configs/robot_calib.yaml](configs/robot_calib.yaml)

---

## 1. 整体项目架构

`REAL` 采用**以严格 100 Hz（10 ms）主循环为核心的星型架构**：
- **后台视觉线程（`vision/`，50–120 Hz）** 与 **后台通信线程（`comms/`，1000 Hz RX）** 各自完成硬件采集、去畸变、外参标定与坐标系变换，将干净的标准 **Z-up `pitch_link` body 系**（`+X` 前、`+Y` 左、`+Z` 上、`+yaw` CCW、`+pitch` 向上）快照写入最新帧信箱，永不阻塞主循环。
- **主控制线程（100 Hz）** 每 10 ms 从信箱取最新快照 → `policy/` 拼装 78 维 `obs` 并单线程执行 ONNX 推理（`~0.6 ms`）→ `control/` 执行惯性系增量解码、Option A 相对底盘俯仰限位、20 Hz 发弹硬锁与多级安全降级 → `comms/` 下发云台/开火指令 → `telemetry/` 异步写入黑匣子 `.bbx`。

```mermaid
flowchart LR
    subgraph BG_IN["后台输入线程（自由频率，永不阻塞主循环）"]
        VIS["vision/\nOpenVINO YOLO 4-KP + IPPE PnP\n50-120 Hz"]
        COM_RX["comms/ (RX)\n串口/USB-CDC + IMU/编码器标定\n1000 Hz"]
    end

    subgraph MAIN["主控制线程（严格 100 Hz / 10 ms）"]
        POL["policy/\n78维观测拼装 + ONNXRuntime\n685维隐状态 (~0.6 ms)"]
        CTL["control/\n增量解码 + Option A 限位\n20Hz硬锁 / 热量 / 看门狗降级"]
    end

    subgraph BG_OUT["输出与旁路"]
        COM_TX["comms/ (TX)\n下发云台/开火帧 (18 B)"]
        LOG["telemetry/\n非阻塞环形队列 -> .bbx 落盘"]
    end

    VIS -- "VisionPacket" --> POL
    COM_RX -- "RobotState" --> POL
    COM_RX -. "g_body / enemy_color" .-> VIS
    POL -- "PolicyOutput" --> CTL
    COM_RX -- "RobotState" --> CTL
    CTL -- "GimbalCommand" --> COM_TX
    CTL -. "BlackBoxFrame" .-> LOG
```

### 核心模块与目录结构

| 模块 / 目录 | CMake 目标 | 职责说明 |
| --- | --- | --- |
| `src/common/` | `real_common` | 纯值语义公共数据包（`VisionPacket` / `RobotState` / `PolicyOutput` / `GimbalCommand` / `BlackBoxFrame`）与 `robot_calib.yaml` 全量解析（零 OpenCV / 推理 / 硬件依赖） |
| `src/vision/` | `real_vision` | 海康 MVS 相机驱动、同济 `sp_vision_25` OpenVINO YOLOv5/YOLO11 4-KP 检测、传统灯条 + `tiny_resnet.onnx` 兜底、去畸变 + 全板外推 + IPPE PnP + 15° 倾角投影 + 同 ID Top-3 排序 |
| `src/policy/` | `real_policy` | 78 维 `obs` 拼装与缩放、视觉龄期与超时清零、ONNXRuntime 单线程推理、685 维隐状态维护与 5 步发弹冷却 |
| `src/control/` | `real_control` | 惯性系增量解码、`aim_trim`、单拍步长限幅、Option A 相对底盘俯仰限位、20 Hz 物理硬锁、热量保护与 5 级安全降级 |
| `src/comms/` | `real_comms` | 极简自定义二进制协议（`0xA5` + payload + `0x5A`，上行 74 B / 下行 18 B）、流式解包、IMU/编码器/弹速标定变换、Linux POSIX 串口与自动重连 |
| `src/telemetry/` | `real_telemetry` | 无锁 SPSC 环形队列（队列满即丢弃不阻塞主循环）、64 字节头定长二进制 `.bbx` 落盘与 `P50/P95/P99/Max` 延迟统计 |
| `src/app/main.cpp` | `real_aim_app` | 100 Hz 星型主控薄壳，负责串联 5 个业务库、信号安全退出与下发释放控制安全帧 |
| `tools/` | 7 个命令行工具 | 实车标定（内参/IMU/编码器/手眼/全链路延迟）、视觉可视化、上车前一键体检与黑匣子 `.bbx` 复盘分析工具集 |
| `configs/robot_calib.yaml` | — | 全系统唯一配置与标定文件（包含模型契约、内外参、安全限位与 10 项 `calibration_status`） |
| `model/` | — | RL 策略 ONNX（`model/v4_model_a_v41_fix/`）与视觉权重（`model/vision/`，含 `SOURCES.md` 溯源） |

> **工程依赖红线**：5 个业务子库（`vision` / `comms` / `policy` / `control` / `telemetry`）彼此零 `#include`、零互链，仅单向共同依赖 `real_common`。

---

## 2. 环境配置

### 2.1 系统基础依赖（Ubuntu 20.04 / 22.04 x86_64）

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake pkg-config git \
  libeigen3-dev libyaml-cpp-dev libopencv-dev
```

> 若系统未安装全局 OpenCV，也可使用独立目录（如 `/home/cocla009/tools/env/opencv_root`），在 `cmake` 时通过 `-DOpenCV_DIR=...` 指定。

### 2.2 安装 ONNXRuntime C++ SDK（RL 策略推理）

```bash
mkdir -p ~/tools/env/onnxruntime
# 从 https://github.com/microsoft/onnxruntime/releases 下载 Linux x64 tgz 后解压至 ~/tools/env/onnxruntime
# 确保目录内包含 include/onnxruntime_cxx_api.h 与 lib/libonnxruntime.so
```

### 2.3 安装 OpenVINO C++ Runtime（视觉 YOLO 推理）

```bash
mkdir -p ~/tools/env/openvino
# 从 Intel OpenVINO 官网下载 Linux x86_64 Runtime tgz 后解压至 ~/tools/env/openvino
# 确保目录内包含 runtime/cmake/OpenVINOConfig.cmake 与 runtime/lib/intel64/libopenvino.so
```

### 2.4 安装海康 MVS SDK（仅实车采集需要）

- 离线开发与测试无需安装 MVS（保持 `-DENABLE_HIK_CAMERA=OFF`）。
- 实车部署时从海康机器人官网下载 Linux x86_64 MVS SDK 安装至 `/opt/MVS`，并确认当前用户具备 USB / 串口权限：

```bash
sudo usermod -aG dialout $USER
# 注销重新登录后生效，确保 /dev/ttyACM0 或 /dev/ttyUSB0 可读写
```

### 2.5 编译项目

在仓库根目录 `/home/cocla009/workspace/RL_aim` 下执行：

```bash
# 1) 离线开发 / 无海康相机编译（开启 ONNXRuntime + OpenVINO + 零警告检查）
cmake -S REAL -B REAL/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_HIK_CAMERA=OFF \
  -DREAL_VISION_WERROR=ON \
  -DONNXRUNTIME_ROOT=/home/cocla009/tools/env/onnxruntime \
  -DOpenVINO_DIR=/home/cocla009/tools/env/openvino/runtime/cmake
cmake --build REAL/build -j
```

若使用独立 `opencv_root`，在 `cmake` 中追加 `-DOpenCV_DIR=/home/cocla009/tools/env/opencv_root/usr/lib/x86_64-linux-gnu/cmake/opencv4`。

```bash
# 2) 实车带海康相机编译（已安装 /opt/MVS）
cmake -S REAL -B REAL/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_HIK_CAMERA=ON \
  -DMVCAMERA_INCLUDE_DIR=/opt/MVS/include \
  -DMVCAMERA_LIBRARY=/opt/MVS/lib/64/libMvCameraControl.so \
  -DONNXRUNTIME_ROOT=/home/cocla009/tools/env/onnxruntime \
  -DOpenVINO_DIR=/home/cocla009/tools/env/openvino/runtime/cmake
cmake --build REAL/build -j
```

### 2.6 运行全套单元测试（验证环境就绪）

```bash
export LD_LIBRARY_PATH="/home/cocla009/tools/env/opencv_root/usr/lib/x86_64-linux-gnu:/home/cocla009/tools/env/openvino/runtime/lib/intel64:/home/cocla009/tools/env/onnxruntime/lib:${LD_LIBRARY_PATH:-}"

ctest --test-dir REAL/build --output-on-failure -V
```

正常输出应为 **8/8 全部 PASS**（`vision_module`、`common_standalone`、`policy_module`、`control_module`、`telemetry_module`、`comms_module`、`app_integration`、`tools_module`）。

---

## 3. 如何使用

> **环境变量提示**：若使用局部目录的 OpenCV / OpenVINO / ONNXRuntime，运行下述命令前请先 `export LD_LIBRARY_PATH`（同第 2.6 节），或写入 `~/.bashrc`。以下所有命令默认在仓库根目录执行。

### 3.1 标定（按顺序逐项完成 `robot_calib.yaml` 标定）

每完成一项标定，将工具输出的 YAML 数值填入 [configs/robot_calib.yaml](configs/robot_calib.yaml)，并把对应的 `meta.calibration_status.<item>` 改为 `true`。

#### Step 1：相机内参与畸变标定（`camera`，两阶段：实时采集评估 → 离线计算）

```bash
# 1.1 实时开相机采集与质量评估（画面实时显示 EXCELLENT/MEDIUM/POOR 与 3x3 覆盖九宫格）
#     - 当画面显示 EXCELLENT(优秀) 或 MEDIUM(中等) 时按 S 保存原始清晰帧至 calib_imgs/
#     - 采满 15~25 张后可按 C 直接现场计算，或按 Q 退出后用 1.2 单独计算
#     - --source 支持 hik（实车海康）/ v4l2（普通 USB 相机）/ video（本地视频回放）
./REAL/build/calib_camera \
  --mode capture --source hik \
  --images-dir calib_imgs \
  --cols 9 --rows 6 --square-mm 25.0 \
  --config REAL/configs/robot_calib.yaml \
  --target-count 20

# 1.2 根据已保存的多张图片计算相机内参与 5 参数畸变
./REAL/build/calib_camera \
  --mode calibrate \
  --images-dir calib_imgs \
  --cols 9 --rows 6 --square-mm 25.0 \
  --config REAL/configs/robot_calib.yaml \
  --max-rms-px 0.5
```

- 检查总重投影误差 `RMS < 0.5 px`（工具同时打印每张图的单图误差，便于剔除坏图），将输出的 `resolution_px`、`fx / fy / cx / cy` 与 `k1 / k2 / p1 / p2 / k3` 填入 `robot_calib.yaml` 的 `camera:` 节。

#### Step 2：串口双向通信验证与故障排查（`comms_test_tool`）

在进行 IMU / 编码器标定前，先用该工具确认上下位机串口物理连接、波特率（默认 `921600` bps）与极简帧格式（`0xA5 + payload + 0x5A`，上行 74 B / 下行 18 B）完全通畅：

```bash
# 2.1 双向联调（默认 50 Hz 发送全 1 的 18B HOST_TO_MCU 协议帧，10 Hz 打印解码后的 74B MCU_TO_HOST 包）
#     ⚠️ 安全提示：--tx-pattern ones 默认 fire=1，上电联调请先断摩擦轮/拨弹供电；
#                  若只想测通信不触发开火，可追加 --tx-fire 0 或改用 --tx-pattern zeros
./REAL/build/comms_test_tool \
  --config REAL/configs/robot_calib.yaml \
  --tx-pattern ones --tx-hz 50 --print-hz 10

# 2.2 查看十六进制原始帧（用于和下位机逻辑分析仪 / 调试器逐字节对照）
./REAL/build/comms_test_tool \
  --config REAL/configs/robot_calib.yaml \
  --tx-pattern ones --tx-fire 0 --raw-hex

# 2.3 最底层字节通断测试（不封装协议，直接发 18 字节全 0x01）
./REAL/build/comms_test_tool \
  --config REAL/configs/robot_calib.yaml \
  --tx-pattern raw-ones --raw-hex

# 2.4 临时更换串口或波特率（无需修改 YAML）
./REAL/build/comms_test_tool \
  --config REAL/configs/robot_calib.yaml \
  --device /dev/ttyUSB0 --baud 921600 --tx-pattern zeros
```

- **正常现象**：终端持续刷新 `[RX OK] frames=... (Hz) | TX=... (err=0) | err(eof=0 gap=0 nan=0)`，并打印 `seq`、`enemy_color`、`flags(aim/imu/quat)`、`imu`、`quat_wxyz`、`gyro_raw`、`accel_raw`、`enc_raw`、`v_prev`、`heat`；按 `Ctrl+C` 优雅退出并打印最终统计摘要。
- **失败定位（工具会自动打印对应标签）**：
  - `[DIAG][OPEN_FAIL]`：波特率不支持 / 设备不存在（`ls /dev/ttyACM* /dev/ttyUSB*`）/ 权限不足（`sudo usermod -aG dialout $USER`）/ 串口被占用（`lsof`）；
  - `[DIAG][RX_SILENCE]`：串口已打开但 0 字节到达（查 TX/RX 反接、共地、下位机供电与发送开关）；
  - `[DIAG][NO_SOF]`：有字节但找不到 `0xA5` 帧头（查波特率/8N1/帧头定义，附首 32 B Hex Dump）；
  - `[DIAG][EOF_ERROR]`：找到 `0xA5` 但第 74 字节帧尾非 `0x5A`（查下位机结构体须 72 B `#pragma pack(1)` 及帧尾 `0x5A`）；
  - `[DIAG][TX_ERROR]`：下发失败（USB 线松动或串口挂起）。
- 无串口时可追加 `--offline-demo` 体验离线收发自检。

#### Step 3：IMU 零偏、坐标系符号与编码器零位标定（`extrinsics_imu` & `encoders`）

在 Step 2 确认串口双向通信无误后，按以下**具体物理动作**依次执行三步：

##### 3.1 IMU 静态零偏标定（`--mode static`）
- **实车动作**：
  1. 将整车放在**水平桌面/地面**上（严禁放在斜坡或晃动支架上）；
  2. **关闭摩擦轮、停止底盘运动、不要触碰云台与车体**，保持枪管水平完全静止；
  3. 执行以下命令并保持静止 5 秒直到结束：
  ```bash
  ./REAL/build/calib_imu_encoders \
    --config REAL/configs/robot_calib.yaml \
    --mode static --duration-s 5.0
  ```
- **核对与填写**：确认 `gyro_std < 0.01` 且 `angle_to_[0,0,-1] < 2°`（若 `> 2°`，先检查水平度或 `R_pitch_from_imu`）；将输出的 `gyro_bias_rads` 与 `accel_bias_ms2` 填入 `robot_calib.yaml` 的 `extrinsics.imu_to_pitch_link:`。

##### 3.2 方向符号核验（`--mode check-signs`，程序全程引导提示）
运行一次命令，**跟着终端实时提示做动作即可**（每步转够角度后程序会自动进入下一步）：

```bash
./REAL/build/calib_imu_encoders \
  --config REAL/configs/robot_calib.yaml \
  --mode check-signs --step-timeout-s 20.0
```

- **Step 1/3（采集基准）**：按提示保持云台水平对正前方静止约 0.5 秒，程序自动记录基准角度；
- **Step 2/3（转 Yaw）**：程序提示开始转 Yaw 后，从车尾朝枪口看将云台**向左（俯视逆时针 CCW）转动 ≥ 20°**；转够后程序自动校验 `yaw_imu` 与 `yaw_enc` 方向并自动提示进入下一步；
- **Step 3/3（转 Pitch）**：程序提示开始转 Pitch 后，将枪管**向上抬头 ≥ 12°**；抬够后程序自动校验 `pitch_imu`、`pitch_enc` 与 `g_body.x < 0`；
- **自动结论**：结束时程序直接给出每项 `[OK]` / `[FAIL]` 结论；若某轴编码器反向，会直接打印修正后的 `yaw_sign_to_std_ccw` / `pitch_sign_to_std_elev_up` YAML 片段。

##### 3.3 编码器机械零位标定（`--mode zero-offset`）
- **实车动作**：
  1. 在 3.2 确认编码器符号全部正确后，释放云台力矩（或手动微调）；
  2. 将云台 **Yaw 精确对正底盘正前方中轴线**，同时用手机水平仪/电子倾角仪把枪管 **Pitch 调至绝对水平（0°）**；
  3. 保持云台不动，执行以下命令采样 2 秒：
  ```bash
  ./REAL/build/calib_imu_encoders \
    --config REAL/configs/robot_calib.yaml \
    --mode zero-offset --duration-s 2.0
  ```
- **核对与填写**：将输出的 `yaw_zero_offset_rad` 与 `pitch_zero_offset_rad` 填入 `robot_calib.yaml` 的 `extrinsics.encoders:`；随后保持该零位再跑一次 `check-signs`，确认 `yaw_enc_rad ≈ 0`、`pitch_enc_rad ≈ 0`。

> 无串口时上述命令均可追加 `--offline-demo` 参数体验离线模拟输出。

#### Step 4：相机-云台手眼标定（`calib_handeye`，精确求解 `R_pitch_from_camera`）

将棋盘格**固定静止**在相机前方 1.0–2.0 m 处（贴在墙面或三脚架上，标定期间切勿移动棋盘格），同时连接相机与串口；通过转动云台（覆盖左右 Yaw ±25°、上下 Pitch ±15°）同步采集 12–20 组静止图像与 IMU 四元数，自动求解精确的 `R_pitch_from_camera`（一次性消除安装 Roll / Pitch / Yaw 偏角）：

```bash
# 4.1 实时同步采集（画面显示 BOARD/IMU/STILL 状态；每次转到一个新角度并稳住云台，看到 [READY - Press S] 按 S 保存）
#     - 采满 12~20 组后按 C 可直接现场解算，或按 Q 退出后用 4.2 离线解算
./REAL/build/calib_handeye \
  --mode capture --source hik \
  --data-dir handeye_data \
  --cols 9 --rows 6 --square-mm 25.0 \
  --config REAL/configs/robot_calib.yaml \
  --target-count 15

# 4.2 离线解算 R_pitch_from_camera
./REAL/build/calib_handeye \
  --mode calibrate \
  --data-dir handeye_data \
  --cols 9 --rows 6 --square-mm 25.0 \
  --config REAL/configs/robot_calib.yaml \
  --max-rot-rms-deg 1.0
```

- 检查旋转一致性残差 `rot_rms_deg < 1.0°`（理想 `< 0.5°`），将输出的 `R_pitch_from_camera` 填入 `robot_calib.yaml` 的 `extrinsics.camera_to_pitch_link:`；平移量 `cam_off_true_m` 按 CAD 图纸或卡尺实测填入。

#### Step 5：相机外参、15° 倾角与测距核验（`extrinsics_camera` & `aim_trim`）

将真实装甲板正对置于相机正前方已知距离（例如 `d = 2.0 m`），拍摄一张静态图（如 `static_2m.jpg`）：

```bash
# 5.1 静态测距、法向、15° 倾角消除与微调残差核验
./REAL/build/calib_handeye_verify \
  --config REAL/configs/robot_calib.yaml \
  --image static_2m.jpg \
  --true-dist-m 2.0 --true-y-m 0.0 --true-z-m 0.0 \
  --enemy-color blue

# 5.2 离线可视化叠加检查外推全板框、p_body、cos_inc 与 Top-3 槽位
./REAL/build/vision_debug_viewer \
  --input static_2m.jpg \
  --output debug_out.jpg \
  --config REAL/configs/robot_calib.yaml \
  --enemy-color blue
```

- 核对 `|dot(n_body, up_body)| < 1e-4`、`p_body_m ≈ [+2.0, 0.0, 0.0]`；若存在小角度静态残差（`< 2°`），建议结合实弹打静止靶填入 `tunables.aim_trim`。

#### Step 6：全链路延迟标定（`timing_vision`、`timing_action_fire` & `latency_trim`）

录制一段黑匣子 `.bbx`（① 装甲板静止、操作手手动左右晃动云台 5–10 秒；② 开启自瞄禁火跟踪目标 5–10 秒），执行：

```bash
# 全量延迟分解与标定（代码/推理/串口/视觉新帧龄期 + 视觉-IMU 时间戳偏置 + 通信纯滞后/云台伺服滞后）
./REAL/build/calib_latency \
  --input REAL/logs/blackbox/blackbox_calib_latency_<ts>.bbx \
  --config REAL/configs/robot_calib.yaml \
  --mode all
```

- 将反推出的 `vision_age_bias_ms` 填入 `tunables.latency_trim`，将 `host_to_mcu_ms` 填入 `timing.action_and_fire`（核对落在训练 DR `3~9 ms`），并按综合伺服跟踪滞后确认 `active_model` 选用 `ff12_tuned`（12 ms）还是 `raw_ff25`（25 ms）；
- 精确发弹出膛延迟 `trigger_to_exit_delay_ms`（训练 DR `28~42 ms`）建议辅以手机 240 fps 慢动作拍摄“击发指示灯亮 → 弹丸出枪口”填入。

#### Step 7：上车前一键体检（`calib_preflight_check`）

```bash
# 常规体检（允许尚未全部标定，检查文件、旋转矩阵正交性、安全护栏不变量与漂移）
./REAL/build/calib_preflight_check --config REAL/configs/robot_calib.yaml

# 严格上场前体检（要求全部 10 项 calibration_status 均为 true，否则返回非零退出码）
./REAL/build/calib_preflight_check --config REAL/configs/robot_calib.yaml --strict
```

---

### 3.2 启动与复盘

#### 1) 离线全链路冒烟测试（无相机、无串口）

```bash
./REAL/build/real_aim_app \
  --config REAL/configs/robot_calib.yaml \
  --dry-run --steps 100 --session-tag dry_smoke
```

#### 2) 仅串口 / 无相机静态联调（验证下位机通信与安全护栏）

```bash
./REAL/build/real_aim_app \
  --config REAL/configs/robot_calib.yaml \
  --no-camera --session-tag comms_test
```

#### 3) 实车完整启动（100 Hz 自瞄主循环）

> 首次上实车建议先在 `robot_calib.yaml` 中将 `tunables.fire_control.enabled: false` 禁火验证云台跟踪稳定，再开启火控。

```bash
./REAL/build/real_aim_app \
  --config REAL/configs/robot_calib.yaml \
  --session-tag field_run_01
```

- 按 `Ctrl+C`（`SIGINT`）优雅退出：程序会自动向下位机下发一帧 `control_active=false, fire=false` 安全释放包，刷新并关闭黑匣子日志，再停止视觉与串口线程。

#### 4) 赛后 / 调参黑匣子复盘（`blackbox_inspect`）

日志默认保存在 `REAL/logs/blackbox/blackbox_<tag>_<ts>.bbx`：

```bash
# 打印全链路诊断报告（主循环频率/抖动、推理延迟、视觉龄期、20Hz 发弹间隔、弹速与热量极值）
./REAL/build/blackbox_inspect \
  --input REAL/logs/blackbox/blackbox_field_run_01_<ts>.bbx \
  --config REAL/configs/robot_calib.yaml \
  --export-csv /tmp/field_run_01.csv
```

#### 5) Rerun 实时可视化与 3D 敌方建模调试（原图/识别图 + 实时曲线 + 3D 车体）

详细设计见 [RERUN_VISUALIZATION_DESIGN.md](docs/RERUN_VISUALIZATION_DESIGN.md)。支持**局域网跨机实时查看**（笔记本看小电脑，不影响 100 Hz 实时性）与 **`.bbx` 黑匣子离线全时间轴回放**：

```bash
# 1) 在看图端（笔记本/桌面端）安装依赖
pip install rerun-sdk numpy

# 2) 看图端启动实时监听（自动弹出 Rerun 窗口）
python3 REAL/tools/rerun_viewer.py --listen 0.0.0.0:9876

# 3) 小电脑启动主程序并开启 Rerun 异步推流（将 IP 替换为看图端局域网 IP；本机观看用 127.0.0.1）
./REAL/build/real_aim_app \
  --config REAL/configs/robot_calib.yaml \
  --session-tag field_run_01 \
  --rerun-addr 192.168.50.100:9876 \
  --rerun-img-hz 15

# 4) 离线回放任意 .bbx 黑匣子（完整曲线 + 3D 敌方车体建模 + 我方指向射线）
python3 REAL/tools/rerun_viewer.py \
  --bbx REAL/logs/blackbox/blackbox_field_run_01_<ts>.bbx
```

导出 CSV 后可直接用 Python / Excel 绘制云台跟踪曲线、视觉龄期分布与开火时序。

---

## 4. Real2Sim 反馈数据采集清单（用于反哺 SIM 调优与迭代）

当实车跑通联调后，为持续缩小 Sim2Real Gap、校准仿真域随机化（DR）区间、或进行**零重训重导 ONNX / 下一轮重训**，建议在实车测试时系统性采集以下 6 类反馈数据回传给 `SIM/`：

### 4.1 核心采集数据与对应 SIM 参数映射

| 优先级 | 数据类别 | 需获取的实车数据 / 指标 | 获取方式（复用现有工具） | 反哺 SIM 的目标参数（`SIM/configs/`） |
| :---: | --- | --- | --- | --- |
| **P0** | **云台动力学与伺服滞后** | `yaw_cmd / pitch_cmd` vs `yaw_imu / pitch_imu` 与 `gyro_body_rads` 时序（覆盖阶跃、正弦跟踪、小陀螺耦合）；`total_lag_ms`、`host_to_mcu_ms`、`tau_motor_ms` | 录制 `.bbx` + `calib_latency --mode gimbal-cmd` + `blackbox_inspect --export-csv` | `train_config.yaml`：`kp/kd`、`coulomb_friction`、`viscous_damping`、`backlash_rad`、`slip_ring_coupling_coeff`、`action_delay_ms`；以及 ONNX 烘焙 `dt_aim_ff_ms` |
| **P0** | **全链路时序与延迟分布** | `vision_new_frame_age_ms`（P50/P95/P99）、相机实测 FPS 与丢帧率、`vision_age_bias_ms`、`host_to_mcu_ms`、240 fps 慢动作实测 `trigger_to_exit_delay_ms` | `calib_latency --mode all` + `blackbox_inspect` + 手机 240 fps 慢动作拍“击发灯亮→弹丸出膛” | `train_config.yaml`：`vision_fps_range`（`[50,120]`）、`vision_delay_ms`（`[14,26]`）、`action_delay_ms`（`[3,9]`）、`fire_delay_ms`（`[28,42]`）、`vision_dropout_prob` |
| **P0** | **视觉 PnP 噪声与退化特性** | 不同距离（1.5/3/5/7 m）与小陀螺转速下的 `corners_norm`、`pnp_pos_norm`、`pnp_rot6d`、`valid` 序列；静态角点抖动 std、大偏角（`>45°`）PnP 翻转概率、实际可见极限角、双板同时可见率 | 不同距离/转速录制 `.bbx`（建议同步保存原始视频或 `vision_debug_viewer` 叠加视频以便核对漏检/误检） | `train_config.yaml`：`corner_noise_base_px`、`corner_noise_omega_gain`、`pnp_flip_angle_deg`、`pnp_flip_prob_max`、`visible_angle_limit_deg`、`extrinsic_rot/pos_err` |
| **P1** | **IMU 噪声与摩擦轮振动** | **摩擦轮关闭 vs 全速开启**两种静止水平工况下的 `gyro_body_rads` 与 `accel_sf_body_ms2` 均值/标准差、`g_body` 漂移、编码器噪声 std | `calib_imu_encoders --mode static` + 两种工况各录 10 s `.bbx` | `train_config.yaml`：`gyro_noise_std_rads`、`accel_noise_std_ms2`（重点核查摩擦轮高频振动是否超出 `[0.2, 1.5] m/s²`）、`encoder_noise_std_rad` |
| **P1** | **实弹弹道与火控命中闭环** | 裁判系统 `v_prev_ms` 实测分布；已知距离（2/4/6 m）定靶散布（1-sigma 角度）与实测弹道下坠（反推 `air_drag_k`）；实战/打靶每发 `action_mean[2]`、`est_pred` 与人工/裁判统计的真实命中率 `Hit%` / `HPS` | `blackbox_inspect` + 靶纸/裁判系统命中统计记录 | `train_config.yaml` & `ballistics.py`：`bullet_speed_range_ms`、`air_drag_k`、`muzzle_spread_deg`；以及 ONNX 烘焙 `fire_tau` 阈值曲线 |
| **P2** | **实装几何与标定终值** | 标定完成后的 `robot_calib.yaml` 全量文件（`cam_off_true_m`、`r_imu_true_m`、`muzzle_fwd_true_m`、实测 `fx/fy/cx/cy`、实际俯仰限位） | 完成 3.1 节标定并跑过 `calib_preflight_check --strict` | `SIM/configs/robot_config.yaml`（若实装外参/弹道偏离烘焙值较大，优先从 `.pt` 零重训重导 ONNX，再决定是否重训） |

### 4.2 推荐的 5 组标准实车采数工况（每次上车录包即可）

1. **工况 A（静止噪声对照，20 s）**：云台静止水平、面向静止装甲板（2–3 m），前 10 s 关摩擦轮、后 10 s 开摩擦轮 → 提取 IMU 振动噪声、静态角点/PnP 抖动。
2. **工况 B（视觉-IMU 时间对齐，10 s）**：装甲板静止，手动左右晃动云台（`±20°~30°`）→ 给 `calib_latency --mode vision-imu` 标定时间戳偏置。
3. **工况 C（云台伺服辨识，15 s）**：开启自瞄禁火，跟踪静止与慢速移动目标（含切换目标阶跃）→ 给 `calib_latency --mode gimbal-cmd` 辨识通信纯滞后与云台动力学。
4. **工况 D（高速小陀螺视觉退化，20 s）**：目标开启小陀螺（多档转速，2–5 m），禁火跟踪录制 `.bbx` + 原视频 → 提取大偏角 PnP 翻转、运动模糊角点噪声与掉帧分布。
5. **工况 E（实弹闭环打靶，30 s）**：开启火控对静止/移动/小陀螺靶实弹射击，记录裁判系统命中数与 `.bbx` → 校准弹速、散布、阻力系数与开火阈值 `fire_tau`。

### 4.3 回传归档包结构建议

每次实车测试回传给 `SIM/` 优化时，建议打包为如下目录：

```text
real2sim_YYYYMMDD_<robot_name>/
├── robot_calib.yaml              # 当次测试实际使用的完整标定配置
├── blackbox_*.bbx                # 各工况原始二进制黑匣子（A~E）
├── calib_latency_report.txt      # calib_latency --mode all 输出文本
├── blackbox_summary.txt          # blackbox_inspect 输出文本
├── demo_video.mp4                # （可选）工况 D/E 同步录制的视觉画面或手机 240fps 慢动作
└── notes.md                      # 场地光照、距离、实弹发数/命中数与异常现象简记
```
