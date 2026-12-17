# REAL 实机自瞄系统工程架构文档

> **文档版本**：v1.1（2026-12-16）  
> **设计原则**：**整体简洁明了、人一眼能懂、内部可以复杂、对外接口极简**  
> **统一配置源**：[robot_calib.yaml](../configs/robot_calib.yaml)  
> **当前进度与测试记录**：见 [PROJECT_STATUS.md](PROJECT_STATUS.md) ｜ **当前执行任务**：见 [CURRENT_TASK.md](CURRENT_TASK.md)

---

## 0. 目标架构 vs 当前仓库状态

本文档描述 `REAL/` 的**目标架构**；各模块当前实际状态如下（状态定义：`Planned` 已规划 / `Implementing` 开发中 / `Implemented` 代码完成 / `Verified` 已通过离线或实机验证）：

| 模块 / 目录 | 当前状态 | 说明 |
| --- | --- | --- |
| `configs/robot_calib.yaml` | `Verified` | schema v2，PyYAML 与 `real_common` 加载校验通过 |
| `src/common/` (`real_common`) | `Verified` | 已抽离（零 OpenCV/OpenVINO/MVS 依赖），`common_standalone` PASS |
| `src/vision/` (`real_vision`) | `Verified` | TASK-001 + TASK-004 完成：已对齐 `real_common`，OpenVINO `yolov5`/`yolo11` + `tiny_resnet` 真模型推理通过（CPU ~5.1 ms），`vision_module` 9/9 PASS（海康相机待实车） |
| `src/policy/` (`real_policy`) | `Verified` | TASK-002 完成：78 维拼装 + ORT 真模型 200 步推理（avg `~0.63 ms`），`policy_module` 6/6 PASS |
| `src/control/` (`real_control`) | `Verified` | TASK-002 完成：增量解码 + Option A 限位 + 5 级安全降级 + 6 重火控，`control_module` 5/5 PASS |
| `src/telemetry/` (`real_telemetry`) | `Verified` | TASK-002 完成：非阻塞环形队列 + `.bbx` 异步落盘 + 延迟分位统计，`telemetry_module` 3/3 PASS |
| `src/comms/` (`real_comms`) | `Verified` | TASK-003 完成：自定二进制协议/CRC16/流式解包、IMU与编码器标定变换、POSIX 串口与异步重连，`comms_module` 6/6 PASS |
| `src/app/main.cpp` (`real_aim_app`) | `Verified` | TASK-003 完成：100 Hz 星型主控薄壳、`--dry-run` 冒烟与 `app_integration` 30 拍全链路闭环 PASS（待实车装车联调） |
| `tools/`（标定与诊断工具集） | `Verified` | TASK-005 + TASK-006 完成：7 工具齐备（`vision_debug_viewer` + `calib_preflight_check` / `calib_camera` / `calib_imu_encoders` / `calib_handeye_verify` / `calib_latency` / `blackbox_inspect`），`tools_module` 6/6 PASS |

> **文档维护规则**：精确 C++ 接口签名以源码头文件为准；本文档中的代码示例均为**概念伪代码**，用于表达职责与数据流；构建选项以 [CMakeLists.txt](../CMakeLists.txt) 实际声明为准。

---

## 1. 一句话看懂整个系统

`REAL` 是一个**以 100 Hz 主循环为核心的星型架构**：  
两个后台线程（**视觉**、**通信**）各自把原始传感器数据洗干净、转成统一坐标系后放进“最新帧信箱”；主循环每 10 ms 准时从信箱拿数据 → 喂给 **RL 策略** → 过一道 **安全护栏** → 发给下位机 → 顺手塞给 **黑匣子** 落盘。

```mermaid
flowchart LR
    subgraph BG_IN["后台输入线程（自由频率，绝不阻塞主循环）"]
        VIS["vision/\n视觉感知\n50-120 Hz"]
        COM_RX["comms/ (RX)\n串口/IMU/裁判\n1000 Hz"]
    end

    subgraph MAIN["主控制线程（严格 100 Hz / 10 ms 节拍）"]
        POL["policy/\n78维拼装 + ONNX\n(685维隐状态)"]
        CTL["control/\n增量解码 + 安全护栏\n(限位/20Hz/热量/降级)"]
    end

    subgraph BG_OUT["输出与旁路"]
        COM_TX["comms/ (TX)\n下发云台/开火指令"]
        LOG["telemetry/\n黑匣子异步落盘"]
    end

    VIS -- "VisionPacket\n(锁存最新)" --> POL
    COM_RX -- "RobotState\n(锁存最新)" --> POL
    COM_RX -. "g_body / enemy_color" .-> VIS
    POL -- "PolicyOutput" --> CTL
    COM_RX -- "RobotState" --> CTL
    CTL -- "GimbalCommand" --> COM_TX
    CTL -. "BlackBoxFrame\n(异步入队)" .-> LOG
```

### 主循环全景（概念伪代码）

```cpp
while (running) {
  const int64_t now_ns = monotonic_now_ns();
  const RobotState state = comms.get_latest_state();

  vision.update_g_body(state.g_body);
  vision.set_enemy_color(state.enemy_color);
  const VisionPacket vis = vision.get_latest_packet();

  if (should_reset_policy(vis, now_ns)) policy.reset();
  const PolicyOutput out = policy.step(vis, state, now_ns);
  const GimbalCommand cmd = guard.compute_command(out, state, vis, now_ns);

  comms.send_command(cmd);
  blackbox.record(BlackBoxFrame{now_ns, vis, state, out, cmd});
  sleep_until_next_10ms_tick();
}
```

---

## 2. 六大模块职责与极简对外接口

> **坐标系隔离约束**：硬件驱动、原始坐标系、协议字节流、畸变/外参标定全部消化在 `vision/` 和 `comms/` 内部。进入主循环（`policy/` 与 `control/`）之后，全系统只存在唯一的**标准 Z-up `pitch_link` body 系**（`+X` 前、`+Y` 左、`+Z` 上、`+yaw` CCW、`+pitch` 向上）。

| 模块（CMake 目标） | 内部实现职责（对外隐藏） | 对外暴露的极简接口（概念签名） |
| --- | --- | --- |
| **`common/`**<br>(`real_common`) | YAML 解析、字段校验、默认回退、路径解析 | `load_calib_config(yaml_path) -> CalibConfig` + 公共数据包结构体 |
| **`vision/`**<br>(`real_vision`) | 海康 MVS SDK、OpenVINO YOLO 4-KP / 传统灯条+CNN、去畸变、全板外推、`SOLVEPNP_IPPE`、15° 倾角投影、多目标锁定、Top-3 `cos_inc` 排序 | `start()` / `stop()`<br>`update_g_body(g)` / `set_enemy_color(c)`<br>`get_latest_packet() -> VisionPacket`<br>`process_frame(bgr, ts, g) -> VisionPacket` |
| **`comms/`**<br>(`real_comms`) | 串口/USB/CAN 异步收发、帧同步与 CRC 校验、断线重连、IMU 外参旋转/去偏/向心差值补偿、编码器符号与零偏、弹速异常过滤 | `start()` / `stop()`<br>`get_latest_state() -> RobotState`<br>`send_command(GimbalCommand)` |
| **`policy/`**<br>(`real_policy`) | 78 维 `obs` 拼装与缩放、685 维 `h_in/h_out` 维护、ONNXRuntime / OpenVINO 单线程推理、`prev_action` 与 5 步冷却跟踪 | `reset()`<br>`step(VisionPacket, RobotState, now_ns) -> PolicyOutput` |
| **`control/`**<br>(`real_control`) | 惯性系增量解码、`aim_trim`、Option A 相对底盘俯仰软/硬限位、单拍步长限幅、20 Hz 发弹硬锁、热量保护、NaN/超时降级 | `compute_command(PolicyOutput, RobotState, VisionPacket, now_ns) -> GimbalCommand` |
| **`telemetry/`**<br>(`real_telemetry`) | 有界异步队列、后台写盘线程、延迟/P99/帧率统计 | `start()` / `stop()`<br>`record(BlackBoxFrame)` |

---

## 3. 主控制链路的 4 个核心数据包（`common/types.hpp`）

主控制链路中，各模块之间**只通过值语义的纯数据结构通信**（旁路日志另外封装 `BlackBoxFrame`）：

1. **`VisionPacket`**（`vision/` → 主循环，详见 [VISION_MODULE_DESIGN.md](VISION_MODULE_DESIGN.md)）
   - `frame_seq`、`exposure_ts_ns`、`plates[3]`（每块 18 维 `PlateObs18`）、`armor_size`、`cls_onehot[3]`、`locked_id`、`target_epoch`、`has_valid_target`。
2. **`RobotState`**（`comms/` → 主循环，已完成全部外参/符号/去偏标定）
   - `rx_ts_ns`、`valid`
   - `yaw_imu_rad`、`pitch_imu_rad`、`chassis_pitch_tilt_rad`
   - `g_body[3]`、`gyro_body_rads[3]`、`accel_sf_body_ms2[3]`（比力，静止水平 `[0, 0, +9.81]`）
   - `yaw_enc_rad`、`pitch_enc_rad`
   - `v_prev_ms`、`heat_remaining`、`enemy_color`、`aim_enabled`。
3. **`PolicyOutput`**（`policy/` → `control/`）
   - `action_mean[3]`、`est_pred[15]`、`infer_ms`、`fire_ready`、`cooldown_steps`。
4. **`GimbalCommand`**（`control/` → `comms/`）
   - `control_active`、`yaw_cmd_rad`、`pitch_cmd_rad`、`fire`。
5. **旁路结构 `BlackBoxFrame`**（主循环 → `telemetry/`）：汇总 `now_ns` + 上述 4 个包，仅用于异步落盘。

---

## 4. 线程模型与实时性目标

系统规划 **4 个应用线程**（第三方推理引擎内部线程通过 `intra_op_threads: 1` 受控）：

| 线程 | 频率 | 职责 | 同步方式 |
| --- | --- | --- | --- |
| **Main Control** | **严格 100 Hz（10 ms）** | 读两个信箱 → `policy.step` → `guard` → `send_command` | `sleep_until` 定时；单拍预算 `< 2 ms`（ONNX `~0.63 ms`） |
| **Vision** | 50–120 Hz 自由运行 | 采图 → 检测 → PnP → 写 `VisionPacket` 信箱 | 单 `std::mutex` 拷贝值结构体（`< 1 µs`） |
| **Comms RX** | 1000 Hz 自由运行 | 串口读包 → 校验/标定 → 写 `RobotState` 信箱 | 单 `std::mutex` 拷贝值结构体（`< 1 µs`） |
| **Telemetry** | 后台低优先级 | 从有界环形队列取 `BlackBoxFrame` 落盘 | 队列满直接丢弃日志帧，永不阻塞主循环 |

---

## 5. 目标目录结构与构建约束

```text
REAL/
├── CMakeLists.txt              # 顶层构建：汇总子库与可选硬件开关
├── configs/
│   └── robot_calib.yaml        # 唯一标定与运行配置
├── model/
│   ├── v4_model_a_v41_fix/     # RL 策略 ONNX
│   └── vision/                 # 同济 sp_vision_25 识别模型
├── docs/
│   ├── SYSTEM_ARCHITECTURE.md  # [本文档] 目标架构与工程约束
│   ├── PROJECT_STATUS.md       # 当前进度、轻量 ADR 与实测记录
│   ├── CURRENT_TASK.md         # 当前交给实现 AI 的唯一执行指令
│   ├── VISION_MODULE_DESIGN.md # 1. 视觉识别模块设计
│   ├── POLICY_MODULE_DESIGN.md # 2. RL 推理模块设计
│   ├── CONTROL_SAFETY_DESIGN.md# 3. 动作解码、安全护栏与黑匣子设计
│   ├── COMMS_MODULE_DESIGN.md  # 4. 下位机通信、传感器标定与主控编排设计
│   └── CALIBRATION_AND_TOOLS_DESIGN.md # 5. 实车标定与黑匣子诊断工具集设计
├── src/
│   ├── common/                 # real_common：仅依赖 Eigen3 + yaml-cpp（零视觉/推理/硬件依赖）
│   ├── vision/                 # real_vision：仅依赖 real_common + OpenCV + 可选 OpenVINO/MVS
│   ├── comms/                  # real_comms：仅依赖 real_common
│   ├── policy/                 # real_policy：仅依赖 real_common + ORT/OpenVINO
│   ├── control/                # real_control：仅依赖 real_common
│   ├── telemetry/              # real_telemetry：仅依赖 real_common
│   └── app/                    # main.cpp（薄壳编排）
├── tests/                      # 各模块离线单元测试（CTest 统一运行）
└── tools/                      # 工具集（按职责分类）
    ├── calib/                  # 实车标定与上车体检
    ├── comms/                  # 串口通信联调与故障诊断
    ├── viz/                    # 可视化、调试与黑匣子复盘
    └── sim_verify/             # Sim2Real 闭环等价性验证
```

### 当前已声明的 CMake 构建选项（以 `REAL/CMakeLists.txt` 为准）
- `ENABLE_HIK_CAMERA`（默认 `OFF`）：关闭时不链接海康 MVS SDK，确保任意开发机可编译并通过离线测试。
- `REAL_VISION_WERROR`（默认 `OFF`）：开启后将编译警告视为错误（`-Werror`）。
- `ONNXRUNTIME_ROOT`（缓存路径，默认空）：可选指定 ONNXRuntime C++ SDK 根目录；探测成功时为 `real_policy` 启用 `REAL_HAVE_ONNXRUNTIME`，缺失时自动回退桩实现以保障离线单测。
- `OPENVINO_ROOT`（缓存路径，默认空）：可选指定 OpenVINO Runtime 根目录（含 `runtime/cmake`），或直接传 `-DOpenVINO_DIR=...`；探测成功时为 `real_vision` 启用 `REAL_HAVE_OPENVINO`。
- 后续模块新增的选项须先写入 `CMakeLists.txt`，再同步更新本文档。

---

## 6. 规划开发阶段

| 阶段 | 范围 | 验收目标（实际验证结果记录在 `PROJECT_STATUS.md`） |
| --- | --- | --- |
| **Phase 1：视觉与公共层** | `common/` + `vision/`（含从 `src/vision/` 抽离 `common/`） | `ENABLE_HIK_CAMERA=OFF` 零警告编译；`ctest` 中 `vision_module`（含 7 项测试函数）全过；离线可视化核验外推框与 `p_body`/`cos_inc` |
| **Phase 2：大脑与护栏** | `policy/` + `control/` + `telemetry/` | 加载 `v3_final_ff12_tuned.onnx` 离线闭环单测：单步 `< 1.0 ms`；Option A 限位 / 20 Hz / 热量 / NaN 降级 100% 触发 |
| **Phase 3：通信与装车** | `comms/` + `app/main.cpp` | 对接下位机协议并完成 `robot_calib.yaml` 逐项标定，实车静态 → 低速 → 高速分步联调 |

---

## 7. 可检查的工程约束（Code Review / CI 红线）

| 编号 | 约束内容 | 检查方法 |
| --- | --- | --- |
| **C-01** | **业务子库单向依赖**：`vision` / `comms` / `policy` / `control` / `telemetry` 彼此禁止互相 `target_link_libraries` 或 `#include`，只允许共同依赖 `real_common` | 检查 `CMakeLists.txt` 与头文件 `#include` |
| **C-02** | **公共层纯净性**：`src/common/` 禁止依赖 OpenCV、OpenVINO、ONNXRuntime 或硬件 SDK（仅允许标准库、`Eigen3`、`yaml-cpp`） | 检查 `real_common` 的 `target_link_libraries` 与 `#include` |
| **C-03** | **配置唯一源**：所有外参、阈值、路径、安全限位从 `CalibConfig` 读取，禁止在业务代码中硬编码可调参数 | 代码审查 |
| **C-04** | **统一单调时钟**：全系统时间戳一律使用 `std::chrono::steady_clock`（`int64_t` 纳秒），禁止使用 `system_clock` 计算龄期或间隔 | 代码审查 / grep `system_clock` |
| **C-05** | **100 Hz 主循环非阻塞**：主循环路径禁止阻塞等待硬件 I/O 或同步写磁盘 | 代码审查 |
| **C-06** | **无硬件离线可测**：每个业务模块必须附带可在 `ENABLE_HIK_CAMERA=OFF` 下运行的 CTest 单元测试 | 执行 `cmake --build` 与 `ctest --output-on-failure` |
