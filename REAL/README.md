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
        COM_TX["comms/ (TX)\n下发云台/开火帧 (24 B)"]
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
| `src/comms/` | `real_comms` | 自定义二进制协议（`0xA5 0x5A` + CRC16-CCITT + `0x0D 0x0A`，上行 80 B / 下行 24 B）、流式解包、IMU/编码器/弹速标定变换、Linux POSIX 串口与自动重连 |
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

#### Step 1：相机内参与畸变标定（`camera`）

拍摄 15–30 张不同角度、覆盖全画幅的棋盘格照片（`1440×1080`）放入目录（如 `calib_imgs/`），执行：

```bash
./REAL/build/calib_camera \
  --images-dir calib_imgs \
  --cols 9 --rows 6 --square-mm 25.0 \
  --config REAL/configs/robot_calib.yaml \
  --max-rms-px 0.5
```

- 检查重投影误差 `RMS < 0.5 px`，将输出的 `fx / fy / cx / cy` 与 `k1 / k2 / p1 / p2 / k3` 填入 `robot_calib.yaml` 的 `camera:` 节。

#### Step 2：IMU 零偏、坐标系符号与编码器零位标定（`extrinsics_imu` & `encoders`）

先确保下位机已通过串口连接（默认 `/dev/ttyACM0`，`921600` bps，按 [COMMS_MODULE_DESIGN.md](docs/COMMS_MODULE_DESIGN.md) 协议收发）：

```bash
# 2.1 云台静止水平放置，采样 5 秒标定 IMU 陀螺/加计零偏
./REAL/build/calib_imu_encoders \
  --config REAL/configs/robot_calib.yaml \
  --mode static --duration-s 5.0

# 2.2 核验方向符号（向左转云台 +yaw CCW，向上抬头 +pitch UP 且 g_body.x < 0）
./REAL/build/calib_imu_encoders \
  --config REAL/configs/robot_calib.yaml \
  --mode check-signs --duration-s 5.0

# 2.3 手动将云台摆正到机械水平正前方，标定编码器零位偏移
./REAL/build/calib_imu_encoders \
  --config REAL/configs/robot_calib.yaml \
  --mode zero-offset --duration-s 2.0
```

> 无串口时可加 `--offline-demo` 参数体验离线模拟输出。

#### Step 3：相机外参、15° 倾角与测距核验（`extrinsics_camera` & `aim_trim`）

将真实装甲板正对置于相机正前方已知距离（例如 `d = 2.0 m`），拍摄一张静态图（如 `static_2m.jpg`）：

```bash
# 3.1 静态测距、法向、15° 倾角消除与微调残差核验
./REAL/build/calib_handeye_verify \
  --config REAL/configs/robot_calib.yaml \
  --image static_2m.jpg \
  --true-dist-m 2.0 --true-y-m 0.0 --true-z-m 0.0 \
  --enemy-color blue

# 3.2 离线可视化叠加检查外推全板框、p_body、cos_inc 与 Top-3 槽位
./REAL/build/vision_debug_viewer \
  --input static_2m.jpg \
  --output debug_out.jpg \
  --config REAL/configs/robot_calib.yaml \
  --enemy-color blue
```

- 核对 `|dot(n_body, up_body)| < 1e-4`、`p_body_m ≈ [+2.0, 0.0, 0.0]`；若存在小角度静态残差（`< 2°`），按工具建议填入 `tunables.aim_trim`；若误差过大，先修正 `extrinsics.camera_to_pitch_link`。

#### Step 4：全链路延迟标定（`timing_vision`、`timing_action_fire` & `latency_trim`）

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

#### Step 5：上车前一键体检（`calib_preflight_check`）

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

导出 CSV 后可直接用 Python / Excel 绘制云台跟踪曲线、视觉龄期分布与开火时序。
