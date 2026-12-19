# RL_aim REAL 实机自瞄部署系统

基于强化学习与神经物理融合模型（`Model A v4.1-fix`，78 维观测 / 685 维隐状态）的 RoboMaster 实机 C++17 自瞄部署工程。

- **AI 交接入口**：[AGENTS.md](AGENTS.md) ｜ [交接文档](project/agent/HANDOFF.md) ｜ [进度总览](project/agent/PROGRESS.md)
- **人类阅读文档（`docs/` 精简 6 份）**：
  1. [01_OVERALL_PLAN.md](docs/01_OVERALL_PLAN.md)（整体项目方案）
  2. [02_MODULES_OVERVIEW.md](docs/02_MODULES_OVERVIEW.md)（所有模块汇总）
  3. [03_DEV_WORKFLOW.md](docs/03_DEV_WORKFLOW.md)（整个项目开发流程）
  4. [04_MY_FIELD_TODO.md](docs/04_MY_FIELD_TODO.md)（目前需要人工实操的事情）
  5. [05_MCU_SYNC_SPEC.md](docs/05_MCU_SYNC_SPEC.md)（需要同步给下位机的总规格）
  6. [06_AI_NEXT_TASKS.md](docs/06_AI_NEXT_TASKS.md)（交给下一个 AI 的任务清单）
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
| `src/vision/` | `real_vision` | 海康 MVS 相机驱动、同济 `sp_vision_25` OpenVINO YOLOv5/YOLO11 4-KP 检测、`BGR2GRAY` 灯条白芯精修 + `tiny_resnet.onnx` 兜底、去畸变 + 全板外推 + IPPE PnP + IMU 重力约束 1-DoF Yaw 优化 + 同 ID Top-3 排序 |
| `src/policy/` | `real_policy` | 78 维 `obs` 拼装与缩放、视觉龄期与超时清零、ONNXRuntime 单线程推理、685 维隐状态维护与 5 步发弹冷却 |
| `src/control/` | `real_control` | 惯性系增量解码、`aim_trim`、单拍步长限幅、Option A 相对底盘俯仰限位、20 Hz 物理硬锁、热量保护与 5 级安全降级 |
| `src/comms/` | `real_comms` | 极简自定义二进制协议（`0xA5` + payload + `0x5A`，上行 74 B / 下行 18 B）、流式解包、IMU/编码器/弹速标定变换、Linux POSIX 串口与自动重连 |
| `src/telemetry/` | `real_telemetry` | 无锁 SPSC 环形队列（队列满即丢弃不阻塞主循环）、64 字节头定长二进制 `.bbx` 落盘、`P50/P95/P99/Max` 延迟统计与 Rerun UDP 异步推流桥（`RerunBridge`） |
| `src/app/main.cpp` | `real_aim_app` | 100 Hz 星型主控薄壳，支持真机、纯串口、离线 `--dry-run` 与 `--virtual-mcu + --video` 离线视频全链路调参模式 |
| `tools/` | C++ / Python 工具集 | 按职责分为 4 类子目录：`tools/calib/`（实车标定与上车体检）、`tools/comms/`（串口通信联调与诊断）、`tools/viz/`（Rerun/黑匣子/视觉可视化复盘）、`tools/sim_verify/`（`SIM/` 闭环等价性验证）；C++ 可执行目标输出仍统一在 `REAL/build/` |
| `configs/robot_calib.yaml` | — | 全系统唯一配置与标定文件（包含模型契约、内外参、安全限位与 10 项 `calibration_status`） |
| `model/` | — | RL 策略 ONNX（`model/v4_model_a_v41_fix/`）与视觉权重（`model/vision/`，含 `SOURCES.md` 溯源） |

> **工程依赖红线**：5 个业务子库（`vision` / `comms` / `policy` / `control` / `telemetry`）彼此零 `#include`、零互链，仅单向共同依赖 `real_common`。

---

## 2. 环境配置与通用编译部署

本章提供**与具体机器和用户名无关**的通用配置与编译流程，适用于开发机、实车工控机（MiniPC / NUC）以及无 `root` 权限的隔离环境。

### 2.1 依赖总览

| 依赖项 | 最低 / 推荐版本 | 必需性 | 用途 | CMake 自动发现 / 指定变量 |
| --- | --- | :---: | --- | --- |
| GCC / Clang + CMake | GCC ≥ 9 (C++17), CMake ≥ 3.16 | 必需 | 编译构建 | 系统默认 |
| Eigen3 & yaml-cpp | Eigen ≥ 3.3, yaml-cpp ≥ 0.6 | 必需 | 数学矩阵与 `robot_calib.yaml` 解析 | 系统 APT 自动发现 |
| OpenCV | 4.x（含 `calib3d/imgproc/videoio/highgui`） | 必需 | 视觉预处理、PnP 与标定工具 | 系统 APT 自动发现，或 `-DOpenCV_DIR=<path>` |
| ONNXRuntime C++ SDK | 1.18+（实测 `1.26.0`） | 必需（推理） | RL 策略 ONNX 单线程推理（缺失则退化为桩） | `-DONNXRUNTIME_ROOT=<path>` |
| OpenVINO C++ Runtime | 2023.3+（实测 `2025.3.0`） | 必需（视觉） | YOLO 4-KP 装甲板检测（缺失则退化为桩） | `-DOPENVINO_ROOT=<path>` 或 `-DOpenVINO_DIR=<path>` |
| 海康 MVS SDK | Linux 2.1+ | 仅实车相机 | 海康工业相机采集（离线开发可关） | `-DENABLE_HIK_CAMERA=ON` + `-DMVCAMERA_*` |
| Python 3 + `rerun-sdk` | Python ≥ 3.8, `rerun-sdk` | 可选（看图端） | Rerun 3D 可视化客户端（仅看图电脑需安装） | `pip install rerun-sdk` |

---

### 2.2 安装系统基础依赖与硬件权限（Ubuntu 20.04 / 22.04）

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake pkg-config git wget \
  libeigen3-dev libyaml-cpp-dev libopencv-dev
```

若本机需要连接下位机串口（`/dev/ttyACM*` 或 `/dev/ttyUSB*`），添加串口读写权限并**重新登录**：

```bash
sudo usermod -aG dialout "$USER"
```

> 若仅用于远程看图（运行 `REAL/tools/viz/rerun_viewer.py`），只需在看图端安装：`pip install rerun-sdk`。

---

### 2.3 安装第三方推理 SDK 与海康驱动

推荐统一规划一个第三方依赖根目录（例如 `export DEPS_ROOT="$HOME/deps"`，也可放在 `/opt/rl_aim_deps`；若 SDK 已通过包管理器装入系统 `/usr` 或 `/usr/local`，则可跳过对应小节）。

```bash
export DEPS_ROOT="${DEPS_ROOT:-$HOME/deps}"
mkdir -p "$DEPS_ROOT"
```

#### 1) ONNXRuntime C++ SDK（RL 策略推理）

从 [ONNXRuntime Releases](https://github.com/microsoft/onnxruntime/releases) 下载对应架构的 `onnxruntime-linux-x64-<ver>.tgz`（ARM64 请选 `aarch64`），解压至 `$DEPS_ROOT/onnxruntime`：

```bash
ORT_VER=1.20.1   # 按需替换为最新稳定版（实测 1.26.0 同样兼容）
wget -O /tmp/ort.tgz "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz"
mkdir -p "$DEPS_ROOT/onnxruntime"
tar -xzf /tmp/ort.tgz --strip-components=1 -C "$DEPS_ROOT/onnxruntime"
rm -f /tmp/ort.tgz

# 校验目录结构（应能看到以下两个文件）
ls "$DEPS_ROOT/onnxruntime/include/onnxruntime_cxx_api.h" "$DEPS_ROOT/onnxruntime/lib/libonnxruntime.so"
```

#### 2) OpenVINO C++ Runtime（视觉 YOLO 推理）

- **方式 A（推荐，解压即用，不污染系统）**：从 [Intel OpenVINO Archive](https://storage.openvinotoolkit.org/repositories/openvino/packages/) 下载对应 Ubuntu 版本的 `openvino_toolkit_ubuntu*_x86_64.tgz`，解压至 `$DEPS_ROOT/openvino`：
  ```bash
  mkdir -p "$DEPS_ROOT/openvino"
  tar -xzf /path/to/openvino_toolkit_*.tgz --strip-components=1 -C "$DEPS_ROOT/openvino"

  # 校验目录结构（应能看到以下两个文件）
  ls "$DEPS_ROOT/openvino/runtime/cmake/OpenVINOConfig.cmake" \
     "$DEPS_ROOT/openvino/runtime/lib/intel64/libopenvino.so"
  ```
- **方式 B（系统 APT 安装）**：按 Intel 官方文档通过 `apt install openvino` 安装后，CMake 会自动从系统路径发现，无需手动传 `-DOPENVINO_ROOT`。

#### 3) 海康 MVS SDK（仅实车海康相机需要）

- 离线开发、视频回放调参与单元测试无需安装 MVS（编译时保持 `-DENABLE_HIK_CAMERA=OFF`）。
- 实车部署时，从海康机器人官网下载 Linux MVS SDK 安装包（默认安装至 `/opt/MVS`）：
  - `x86_64` 工控机库路径为 `/opt/MVS/lib/64/libMvCameraControl.so`；
  - `aarch64`（如 Jetson）库路径为 `/opt/MVS/lib/aarch64/libMvCameraControl.so`；
  - 头文件目录均为 `/opt/MVS/include`。

---

### 2.4 配置通用环境变量（编译与运行共用）

建议在仓库根目录（或 `~/.bashrc`）保存如下环境变量模板，将路径改为本机实际位置。之后无论迁移到哪台电脑，只需改这几行即可，后续所有编译与运行命令**完全不用改**：

```bash
# 按本机实际安装位置修改（若依赖已装在系统默认路径，对应变量可留空）
export DEPS_ROOT="${DEPS_ROOT:-$HOME/deps}"
export ONNXRUNTIME_ROOT="$DEPS_ROOT/onnxruntime"
export OPENVINO_ROOT="$DEPS_ROOT/openvino"
export MVS_ROOT="/opt/MVS"
# 若系统未装 libopencv-dev 而使用独立 OpenCV，再取消下一行注释：
# export OPENCV_ROOT="$DEPS_ROOT/opencv"

# 拼接运行时动态库搜索路径（自动适配存在的目录）
for _d in \
  "${OPENCV_ROOT:+$OPENCV_ROOT/lib}" \
  "${OPENCV_ROOT:+$OPENCV_ROOT/usr/lib/x86_64-linux-gnu}" \
  "${OPENVINO_ROOT:+$OPENVINO_ROOT/runtime/lib/intel64}" \
  "${ONNXRUNTIME_ROOT:+$ONNXRUNTIME_ROOT/lib}" \
  "${MVS_ROOT:+$MVS_ROOT/lib/64}" \
  "${MVS_ROOT:+$MVS_ROOT/lib/aarch64}"; do
  [ -d "$_d" ] && export LD_LIBRARY_PATH="${_d}:${LD_LIBRARY_PATH:-}"
done
unset _d
```

> **提示**：可将上述片段写入 `~/.bashrc` 末尾，或保存为本地 `env.local.sh`（不要提交到 Git），每次打开终端执行 `source env.local.sh` 即可。

---

### 2.5 通用编译项目（适用于任意路径与机器）

在**任意位置的仓库根目录**下执行以下任一方案（前提：已按 2.4 节导出环境变量；若依赖装在系统默认路径，可省略对应的 `-D` 参数）：

#### 场景 A：离线开发 / 无海康相机编译（开发机、视频回放调参）

```bash
cmake -S REAL -B REAL/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_HIK_CAMERA=OFF \
  -DREAL_VISION_WERROR=ON \
  ${ONNXRUNTIME_ROOT:+-DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"} \
  ${OPENVINO_ROOT:+-DOPENVINO_ROOT="$OPENVINO_ROOT"} \
  ${OPENCV_ROOT:+-DOpenCV_DIR="$OPENCV_ROOT/lib/cmake/opencv4"}

cmake --build REAL/build -j"$(nproc)"
```

#### 场景 B：实车部署编译（启用海康 MVS 相机）

```bash
# x86_64 工控机使用 lib/64；ARM64/Jetson 请将 lib/64 改为 lib/aarch64
MVS_LIB_DIR="${MVS_ROOT:-/opt/MVS}/lib/64"

cmake -S REAL -B REAL/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_HIK_CAMERA=ON \
  -DMVCAMERA_INCLUDE_DIR="${MVS_ROOT:-/opt/MVS}/include" \
  -DMVCAMERA_LIBRARY="${MVS_LIB_DIR}/libMvCameraControl.so" \
  ${ONNXRUNTIME_ROOT:+-DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"} \
  ${OPENVINO_ROOT:+-DOPENVINO_ROOT="$OPENVINO_ROOT"} \
  ${OPENCV_ROOT:+-DOpenCV_DIR="$OPENCV_ROOT/lib/cmake/opencv4"}

cmake --build REAL/build -j"$(nproc)"
```

#### 编译后自检与常见问题排查

- **检查 CMake 摘要输出**：配置阶段应看到以下两条状态日志（说明推理与视觉真后端均已启用，未退化为 stub）：
  - `real_policy: ONNXRuntime found - REAL_HAVE_ONNXRUNTIME enabled`
  - `real_vision: OpenVINO runtime found - YOLO backend enabled`
- **常见排查**：
  - `OpenCVConfig.cmake not found`：安装 `libopencv-dev`，或用 `find "$OPENCV_ROOT" -name OpenCVConfig.cmake` 查出实际目录传给 `-DOpenCV_DIR=...`。
  - `OpenVINO not found`：确认 `$OPENVINO_ROOT/runtime/cmake/OpenVINOConfig.cmake` 存在，或直接改传 `-DOpenVINO_DIR=/实际/cmake/路径`。
  - 运行时报 `error while loading shared libraries: libopenvino.so / libonnxruntime.so / libMvCameraControl.so`：未加载 2.4 节的 `LD_LIBRARY_PATH`，执行 `ldd REAL/build/real_aim_app | grep "not found"` 即可定位缺失库目录。

---

### 2.6 运行全套单元测试（验证环境就绪）

确保已加载 2.4 节的 `LD_LIBRARY_PATH`，在仓库根目录执行：

```bash
ctest --test-dir REAL/build --output-on-failure -V
```

正常输出应为 **8/8 全部 PASS**（`vision_module`、`common_standalone`、`policy_module`、`control_module`、`telemetry_module`、`comms_module`、`app_integration`、`tools_module`）。

---

## 3. 如何使用

> **环境变量提示**：运行下述命令前请先加载第 2.4 节的环境变量（`source env.local.sh` 或已写入 `~/.bashrc`）。以下所有命令默认在仓库根目录执行。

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

支持**局域网跨机实时查看**（笔记本看小电脑，非阻塞排空 UDP 队列防积压、支持滚动内存上限不越跑越卡）与 **`.bbx` 黑匣子离线全时间轴回放**：

```bash
# 1) 在看图端（笔记本/桌面端）安装依赖
pip install rerun-sdk numpy

# 2) 看图端启动实时监听（推荐带 --ui-hz 20 渲染限频与 --memory-limit 256MB 滚动内存淘汰）
#    --theta-smooth 0.2 为 3D 敌方朝向圆周平滑系数（1.0 关闭平滑）
python3 REAL/tools/viz/rerun_viewer.py \
  --listen 0.0.0.0:9876 \
  --ui-hz 20 \
  --memory-limit 256MB \
  --theta-smooth 0.2

# 3) 小电脑启动主程序并开启 Rerun 异步推流（将 IP 替换为看图端局域网 IP；本机观看用 127.0.0.1）
#    推荐 --rerun-img-hz 6~10 兼顾清晰度与局域网流畅度
./REAL/build/real_aim_app \
  --config REAL/configs/robot_calib.yaml \
  --session-tag field_run_01 \
  --rerun-addr 192.168.50.51:9876 \
  --rerun-img-hz 8

# 4) 离线回放任意 .bbx 黑匣子（完整曲线 + 3D 敌方车体建模 + 我方指向射线）
python3 REAL/tools/viz/rerun_viewer.py \
  --bbx REAL/logs/blackbox/blackbox_field_run_01_<ts>.bbx \
  --memory-limit 512MB
```

- 看图端每 2 秒打印 `[STAT] rx_frames=... ui_frames=... dropped_frames=... raw_img=... det_img=... raw_chunks=... det_chunks=... incomplete_img=...`，便于一眼确认网络与分片重组状态。

#### 6) 离线视频回放 + 虚拟下位机全链路调参（无下位机 / 上车前调参）

没有下位机时，可用相机实拍视频配合内置 1000 Hz 虚拟下位机（`--virtual-mcu`）直接跑通完整 `VisionPipeline -> PolicyRunner -> SafetyGuard -> BlackBox + Rerun` 链路，在线调整 `robot_calib.yaml` 中的识别与模型参数：

```bash
# 终端 1：启动 Rerun 可视化
python3 REAL/tools/viz/rerun_viewer.py --listen 0.0.0.0:9876 --ui-hz 20 --memory-limit 256MB

# 终端 2：实拍视频 + 虚拟下位机驱动全链路（接真相机仅无下位机时去掉 --video 与 --video-loop）
./REAL/build/real_aim_app \
  --config REAL/configs/robot_calib.yaml \
  --virtual-mcu \
  --enemy-color red \
  --virtual-pitch-deg 0.0 \
  --video Video_20261217061617486.avi \
  --video-loop \
  --rerun-addr 127.0.0.1:9876 \
  --rerun-img-hz 10
```

- **常用参数说明**：
  - `--enemy-color red|blue`：虚拟下位机上报的敌方颜色；
  - `--virtual-pitch-deg <deg>`：模拟拍视频时相机的仰/俯角（保证 1-DoF PnP 重力约束正确）；
  - `--video-fps <hz>`：手动覆盖视频播放帧率（默认自动读取视频帧率）；不加 `--video-loop` 则播完自动保存 `.bbx` 并退出；
  - **推荐视觉调参基线**（对齐同济 `sp_vision`）：`camera.capture.exposure_us: 2500.0`、`vision_detector.yolo.score_threshold: 0.40`、`vision_detector.yolo.use_traditional_refine: true`。
- 若需单独测试真实串口收发或 `comms_test_tool`，可用 `socat -d -d pty,raw,echo=0,link=/tmp/ttyV0 pty,raw,echo=0,link=/tmp/ttyV1` 创建成对虚拟串口。

#### 7) C++ 部署栈 vs `SIM/` 仿真闭环等价性验证（上车前核验零隐藏 Bug）

直接用 `SIM/sim/auto_aim_env.py` 物理仿真驱动真实的 C++ `ObsAssembler + PolicyRunner + SafetyGuard`（经 `sim_closedloop_bridge`），逐拍核对 78 维观测/动作误差，并在 Stage 0/1/2/4 下对比 Python ONNX 与 REAL C++ 的闭环打靶命中率：

```bash
# 需先激活安装了 PyTorch + onnxruntime + pyyaml 的 SIM Python 环境（并已加载 2.4 节 LD_LIBRARY_PATH）
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -u REAL/tools/sim_verify/verify_sim_closedloop.py \
    --config REAL/configs/robot_calib.yaml \
    --bridge REAL/build/sim_closedloop_bridge \
    --stages 0,1,2,4 --episodes 4 --steps 500
```

- **通过标准**：Stage A 开环逐拍 `max |obs_cpp - obs_sim| < 1e-4`、`max |action| < 1e-4`、`max |est_pred| < 1e-4`；Stage B 闭环命中率偏差 `< 5.0%`（实测 `0.00%`）且 `FireMaxHz <= 20.0 Hz`。

导出 CSV 后可直接用 Python / Excel 绘制云台跟踪曲线、视觉龄期分布与开火时序。

---

## 4. Real2Sim 反馈数据采集清单（用于反哺 SIM 调优与迭代）

当实车跑通联调后，为持续缩小 Sim2Real Gap、校准仿真域随机化（DR）区间、或进行**零重训重导 ONNX / 下一轮重训**，建议在实车测试时系统性采集以下 6 类反馈数据回传给 `SIM/`：

### 4.1 核心采集数据与对应 SIM 参数映射

| 优先级 | 数据类别 | 需获取的实车数据 / 指标 | 对应采集工况与命令 | 反哺 SIM 的目标参数（`SIM/configs/`） |
| :---: | --- | --- | --- | --- |
| **P0** | **云台动力学与伺服滞后** | `yaw_cmd / pitch_cmd` vs `yaw_imu / pitch_imu` 与 `gyro_body_rads` 时序；`total_lag_ms`、`host_to_mcu_ms`、`tau_motor_ms` | 见 **4.2 工况 C**（`real_aim_app` 录 `.bbx` → `calib_latency --mode gimbal-cmd` + `blackbox_inspect --export-csv`） | `train_config.yaml`：`kp/kd`、`coulomb_friction`、`viscous_damping`、`backlash_rad`、`action_delay_ms`；ONNX 烘焙 `dt_aim_ff_ms` |
| **P0** | **全链路时序与延迟分布** | `vision_new_frame_age_ms`（P50/P95/P99）、相机 FPS、`vision_age_bias_ms`、`host_to_mcu_ms`、`trigger_to_exit_delay_ms` | 见 **4.2 工况 B + C**（`calib_latency --mode all`）+ 手机 240 fps 慢动作拍出膛 | `train_config.yaml`：`vision_fps_range`、`vision_delay_ms`、`action_delay_ms`、`fire_delay_ms`、`vision_dropout_prob` |
| **P0** | **视觉 PnP 噪声与退化特性** | 不同距离/转速下的 `pnp_x/y/z` 抖动 std、`pnp_yaw` 抖动 std、双板同时可见率、`est_omega` 波动 | 见 **4.2 工况 A + D**（`real_aim_app` 录 `.bbx` → Python 黑匣子统计命令） | `train_config.yaml`：`corner_noise_base_px`、`corner_noise_omega_gain`、`pnp_flip_angle_deg`、`pnp_flip_prob_max`、`visible_angle_limit_deg` |
| **P1** | **IMU 噪声与摩擦轮振动** | 摩擦轮**关闭 vs 开启**两种静止工况下的 `gyro_std`、`accel_std`、`g_body` 漂移 | 见 **4.2 工况 A**（`calib_imu_encoders --mode static` + `.bbx` 统计） | `train_config.yaml`：`gyro_noise_std_rads`、`accel_noise_std_ms2`、`encoder_noise_std_rad` |
| **P1** | **实弹弹道与火控命中闭环** | 裁判系统 `v_prev_ms` 实测分布、定靶散布与下坠、真实命中率 `Hit%` / `HPS` | 见 **4.2 工况 E**（开火录 `.bbx` → `blackbox_inspect` + 人工/裁判计命中） | `train_config.yaml` & `ballistics.py`：`bullet_speed_range_ms`、`air_drag_k`、`muzzle_spread_deg`；ONNX 烘焙 `fire_tau` |
| **P2** | **实装几何与标定终值** | 完整标定后的 `robot_calib.yaml`（内外参、枪口前伸量、俯仰限位） | 完成 3.1 节并执行 `calib_preflight_check --strict` | `SIM/configs/robot_config.yaml`（偏差大时优先从 `.pt` 零重训重导 ONNX） |

---

### 4.2 分步采集与提取命令手册（直接复制执行）

> **准备**：工况 A~D 均无需发弹，先在 `REAL/configs/robot_calib.yaml` 中将 `tunables.fire_control.enabled: false`（禁火）；工况 E 实弹测试时再改为 `true`。以下命令均在仓库根目录执行。

#### 工况 A：静止噪声与摩擦轮振动对照（获取 IMU 振动噪声 + 静态 PnP 抖动）
- **实车动作**：车体水平静止、正对 2–3 m 处静止装甲板。
- **第 1 步：分别在“关摩擦轮”和“开摩擦轮”下测 IMU 静止噪声（各 5 秒）**：
  ```bash
  # A1. 摩擦轮关闭（静止 5s，记录 gyro_std / accel_body_mean）
  ./REAL/build/calib_imu_encoders --config REAL/configs/robot_calib.yaml --mode static --duration-s 5.0

  # A2. 摩擦轮全速开启（保持静止 5s，对比 gyro_std / accel 振动增幅）
  ./REAL/build/calib_imu_encoders --config REAL/configs/robot_calib.yaml --mode static --duration-s 5.0
  ```
- **第 2 步：录 15 秒静止黑匣子并提取静态 PnP / 加计标准差**：
  ```bash
  # 录制 15 秒后按 Ctrl+C
  ./REAL/build/real_aim_app --config REAL/configs/robot_calib.yaml --session-tag r2s_A_static

  # 自动提取最新黑匣子的静止 PnP 测距/法向抖动与加计噪声
  BBX=$(ls -t REAL/logs/blackbox/blackbox_r2s_A_static_*.bbx | head -n 1)
  python3 - "$BBX" <<'PY'
  import math, statistics, sys
  sys.path.insert(0, "REAL/tools/viz")
  import rerun_viewer as rv
  _, frames = rv.read_bbx(sys.argv[1])
  px = [f["vision"]["plates"][0]["pnp_pos_norm"][0]*8 for f in frames if f["vision"]["plates"][0]["valid"]>0.5]
  yaw = [math.degrees(math.atan2(f["vision"]["plates"][0]["pnp_rot6d"][1], f["vision"]["plates"][0]["pnp_rot6d"][0])) for f in frames if f["vision"]["plates"][0]["valid"]>0.5]
  az = [f["robot_state"]["accel_sf_body_ms2"][2] for f in frames]
  print(f"pnp_x={statistics.mean(px):.4f}±{statistics.pstdev(px):.4f}m | pnp_yaw={statistics.mean(yaw):.2f}±{statistics.pstdev(yaw):.2f}deg | accel_z_std={statistics.pstdev(az):.4f}m/s^2")
  PY
  ```

#### 工况 B：视觉-IMU 时间戳对齐（获取 `vision_age_bias_ms`）
- **实车动作**：装甲板静止在 2–3 m 处，遥控器**不开自瞄跟随**，手动左右均匀晃动云台（`±20°~30°`，晃 10 秒）。
- **录制与提取**：
  ```bash
  # 晃动 10 秒后按 Ctrl+C
  ./REAL/build/real_aim_app --config REAL/configs/robot_calib.yaml --session-tag r2s_B_vis_imu

  # 提取 vision_age_bias_ms 与相关峰（corr > 0.90 有效）
  BBX=$(ls -t REAL/logs/blackbox/blackbox_r2s_B_vis_imu_*.bbx | head -n 1)
  ./REAL/build/calib_latency --input "$BBX" --config REAL/configs/robot_calib.yaml --mode vision-imu
  ```

#### 工况 C：云台伺服动力学与通信滞后辨识（获取 `total_lag_ms`、`host_to_mcu_ms`、`tau_motor_ms`）
- **实车动作**：开启自瞄跟踪（禁火），对着静止靶左右缓慢移动目标或切换目标（产生阶跃与跟踪曲线），持续 15 秒。
- **录制与提取**：
  ```bash
  # 跟踪 15 秒后按 Ctrl+C
  ./REAL/build/real_aim_app --config REAL/configs/robot_calib.yaml --session-tag r2s_C_gimbal

  # 一键分解全链路延迟 + 云台一阶伺服拟合 + 导出 CSV 时序曲线
  BBX=$(ls -t REAL/logs/blackbox/blackbox_r2s_C_gimbal_*.bbx | head -n 1)
  ./REAL/build/calib_latency --input "$BBX" --config REAL/configs/robot_calib.yaml --mode all | tee calib_latency_report.txt
  ./REAL/build/blackbox_inspect --input "$BBX" --config REAL/configs/robot_calib.yaml --export-csv r2s_C_gimbal.csv | tee blackbox_summary.txt
  ```

#### 工况 D：高速小陀螺视觉退化与双板检出率（获取旋转噪声与可见角）
- **实车动作**：敌方在 2–4 m 处开启匀速小陀螺（建议录 2 档不同转速，各 15–20 秒），我方禁火观测/跟踪。
- **录制与提取**：
  ```bash
  # 录制 20 秒后按 Ctrl+C
  ./REAL/build/real_aim_app --config REAL/configs/robot_calib.yaml --session-tag r2s_D_spin

  # 统计双板检出率、est_omega 均值/标准差与范围
  BBX=$(ls -t REAL/logs/blackbox/blackbox_r2s_D_spin_*.bbx | head -n 1)
  python3 - "$BBX" <<'PY'
  import statistics, sys
  sys.path.insert(0, "REAL/tools/viz")
  import rerun_viewer as rv
  _, frames = rv.read_bbx(sys.argv[1])
  n_p = [sum(1 for p in f["vision"]["plates"] if p["valid"]>0.5) for f in frames]
  oms = [rv.decode_enemy_model(f["policy_output"]["est_pred"])["omega"] for f in frames]
  print(f"frames={len(frames)} | plates==0: {100*n_p.count(0)/len(frames):.1f}% | plates>=2: {100*sum(x>=2 for x in n_p)/len(frames):.1f}% | est_omega: mean={statistics.mean(oms):+.2f} std={statistics.pstdev(oms):.2f} range=[{min(oms):+.2f},{max(oms):+.2f}]")
  PY
  ```

#### 工况 E：实弹弹道、出膛延迟与闭环命中统计（获取 `v_prev_ms`、`fire_delay_ms`、真实 `Hit%`）
- **实车动作**：
  1. 在 `robot_calib.yaml` 中开启 `tunables.fire_control.enabled: true`；
  2. 对静止/移动/小陀螺靶实弹射击 30 秒，人工或裁判系统记录**总发弹数与命中数**；
  3. 用手机 240 fps 慢动作视频侧面拍摄“击发指令灯亮 → 弹丸出枪口”，数出帧数 `N` 即得 `trigger_to_exit_delay_ms = N × (1000 / 240)`。
- **录制与提取**：
  ```bash
  # 实弹射击 30 秒后按 Ctrl+C
  ./REAL/build/real_aim_app --config REAL/configs/robot_calib.yaml --session-tag r2s_E_livefire

  # 提取弹速分布 v_prev_ms (min/mean/max)、发弹总数、最小发弹间隔与热量极值
  BBX=$(ls -t REAL/logs/blackbox/blackbox_r2s_E_livefire_*.bbx | head -n 1)
  ./REAL/build/blackbox_inspect --input "$BBX" --config REAL/configs/robot_calib.yaml --export-csv r2s_E_livefire.csv
  ```

#### 工况 F：归档标定终值（校验 `robot_calib.yaml` 完整性）
```bash
./REAL/build/calib_preflight_check --config REAL/configs/robot_calib.yaml --strict
```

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
