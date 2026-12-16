# REAL 下位机通信、传感器标定变换与主控编排设计文档（`src/comms/` & `src/app/`）

> **版本**：v1.0  
> **日期**：2026-12-16  
> **配置契约**：[robot_calib.yaml](../configs/robot_calib.yaml) ｜ **总体架构**：[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)

---

## 第一部分：下位机通信与传感器标定模块（`src/comms/`，`real_comms`）

### 1.1 模块定位与硬约束

`real_comms` 是主机与电控下位机（STM32 / C 板）之间的**唯一字节流边界**，负责两件事：
1. **RX 链路（后台线程，目标 1000 Hz）**：从串口 / USB-CDC 异步读取字节流 → 帧头/帧尾同步与 CRC16 校验 → **在模块内部完成全部 IMU 外参旋转、去偏缩放、向心加速度差值补偿、编码器符号与零偏、弹速异常过滤** → 写入 `RobotState` 最新帧信箱。
2. **TX 链路（主循环非阻塞调用，100 Hz）**：将 `GimbalCommand` 打包为二进制控制帧并带 CRC16 写入串口；断线时支持后台自动重连。

- **坐标系隔离红线**：离开 `real_comms` 进入主循环的 `RobotState`，必须已全部变换到**标准 Z-up `pitch_link` body 系**（`+X` 前、`+Y` 左、`+Z` 上、`+yaw` CCW、`+pitch` 向上）。
- **单向依赖（C-01）**：`real_comms` **只允许**依赖 `real_common` 与 POSIX/C++ 标准库（零 OpenCV / ORT / OpenVINO 依赖）。
- **单调时钟（C-04）**：`RobotState::rx_ts_ns` 一律在校验通过时刻以 `std::chrono::steady_clock` 打标。
- **无硬件离线可测（C-06）**：协议编解码、流式粘包/断包解析、标定变换与回环收发须通过抽象 `ByteTransport` 注入完成离线 CTest 单元测试。

```mermaid
flowchart LR
    MCU["下位机 MCU\n(UART / USB-CDC\n1000 Hz RX / 100 Hz TX)"] <--> TR["ByteTransport\n(SerialTransport / MockTransport)"]
    TR -->|"原始字节流"| PARSER["FrameCodec / StreamParser\n头帧 0xA5 0x5A + CRC16 + 尾帧 0x0D 0x0A"]
    PARSER -->|"McuToHostPayload"| CAL["SensorCalibrator\nIMU旋转/去偏/向心补偿\n编码器符号与零偏 + 弹速过滤"]
    CAL -->|"RobotState (body系)"| BOX["最新帧信箱\n(std::mutex, <1µs)"]
    CMD["GimbalCommand (100 Hz)"] --> ENC["FrameCodec::encode_tx"]
    ENC --> TR
```

---

### 1.2 自定二进制通信协议（小端序 Little-Endian）

协议采用极简定长二进制帧，STM32 下位机仅需 `memcpy` + 查表 CRC16 即可收发。

#### 通用帧封装格式

| 字节偏移 | 字段 | 类型 | 固定值 / 说明 |
| :---: | --- | --- | --- |
| `0` | `sof0` | `uint8_t` | `0xA5`（帧头字节 0） |
| `1` | `sof1` | `uint8_t` | `0x5A`（帧头字节 1） |
| `2` | `msg_id` | `uint8_t` | `0x01` = `MCU_TO_HOST`（状态上行）；`0x02` = `HOST_TO_MCU`（指令下行） |
| `3` | `payload_len` | `uint8_t` | 有效载荷字节数（`MCU_TO_HOST = 72`，`HOST_TO_MCU = 16`） |
| `4..4+L-1` | `payload` | `uint8_t[L]` | 小端序定长结构体（无隐式对齐填充） |
| `4+L..5+L` | `crc16` | `uint16_t` | **CRC16-CCITT**（poly `0x1021`, init `0xFFFF`, refIn/refOut=`false`, xorOut=`0x0000`），覆盖范围 `bytes[0 .. 4+L-1]`（含帧头与 payload） |
| `6+L` | `eof0` | `uint8_t` | `0x0D`（帧尾字节 0） |
| `7+L` | `eof1` | `uint8_t` | `0x0A`（帧尾字节 1） |

#### 上行载荷：`McuToHostPayload`（`msg_id = 0x01`，72 字节，总帧长 80 字节）

```cpp
#pragma pack(push, 1)
struct McuToHostPayload {
  uint16_t seq;                   // 下位机单调递增帧号
  uint8_t enemy_color;            // 0=RED, 1=BLUE（与 real_aim::Color 一致）
  uint8_t flags;                  // bit0: aim_enabled; bit1: imu_valid; bit2: quat_valid

  // 下位机 IMU 融合姿态四元数 [w, x, y, z]（IMU 系到世界 Z-up 系：R_world_from_imu）
  // 若 flags bit2==0，则回退使用下方 yaw_imu_rad / pitch_imu_rad
  float quat_wxyz[4];
  float yaw_imu_rad;              // 备用/直出惯性系 yaw (rad, +CCW)
  float pitch_imu_rad;            // 备用/直出惯性系 pitch (rad, +向上)
  float chassis_pitch_tilt_rad;   // 底盘俯仰倾角 (rad, 上坡/抬头为正，Option A 限位用)

  // IMU 原始测量值（IMU 传感器自身坐标系）
  float gyro_raw_rads[3];         // 角速度 (rad/s)
  float accel_raw_ms2[3];         // 比力加速度 (m/s^2，静止水平约 +9.81)

  // 云台编码器原始角度 (rad，经 encoders.sign 与 zero_offset 变换)
  float yaw_enc_raw_rad;
  float pitch_enc_raw_rad;

  // 裁判系统回传
  float v_prev_ms;                // 上一发弹速 (m/s，异常/未发射时可能为 0)
  float heat_remaining;           // 当前剩余枪口热量
};
#pragma pack(pop)
static_assert(sizeof(McuToHostPayload) == 72);
```

#### 下行载荷：`HostToMcuPayload`（`msg_id = 0x02`，16 字节，总帧长 24 字节）

```cpp
#pragma pack(push, 1)
struct HostToMcuPayload {
  uint16_t seq;                   // 主机单调递增指令帧号
  uint8_t control_active;         // 1=接管云台控制, 0=释放控制(下位机回退手动)
  uint8_t fire;                   // 1=触发单发/击发脉冲, 0=停火
  float yaw_cmd_rad;              // 惯性系目标 yaw (rad, [-pi, pi), +CCW)
  float pitch_cmd_rad;            // 惯性系目标 pitch (rad, +向上)
  uint32_t reserved;              // 保留置 0（便于后续扩展时间戳或模式位）
};
#pragma pack(pop)
static_assert(sizeof(HostToMcuPayload) == 16);
```

> **波特率余量核对**：`921600 bps`（8N1 约 `92.16 KB/s`）；上行 `80 B × 1000 Hz = 80 KB/s`，下行 `24 B × 100 Hz = 2.4 KB/s`（全双工独立方向），带宽满足要求；若使用 `usb_cdc`（虚拟串口）实际吞吐更高。

---

### 1.3 传感器标定与坐标系变换（`SensorCalibrator`）

严格遵循 [robot_calib.yaml 第 3 节](../configs/robot_calib.yaml#L193-L238) 的公式与顺序：

1. **IMU 陀螺与比力加速度去偏、缩放、外参旋转**：
   $$\omega_{\text{body}} = R_{\text{pitch}\leftarrow\text{imu}} \cdot \big((\omega_{\text{raw}} - b_\omega) \odot s_\omega\big)$$
   $$a_{\text{body}} = R_{\text{pitch}\leftarrow\text{imu}} \cdot \big((a_{\text{raw}} - b_a) \odot s_a\big)$$
2. **向心加速度杆臂差值补偿**（当 `apply_model_r_imu_compensation == true`）：
   - 读取 $\Delta r = r_{\text{imu,true}} - r_{\text{imu,baked}}$（后者来自 `active_model()->baked_scalars.r_imu_pitch_m`）；
   - 使用已修正的 $\omega_{\text{body}}$ 扣除向心差值：
     $$a_{\text{fed}} = a_{\text{body}} - \omega_{\text{body}} \times (\omega_{\text{body}} \times \Delta r)$$
3. **姿态角与单位重力向量 `g_body` 提取**：
   - 当 `flags & 0x04`（`quat_valid == 1`）且四元数范数 `> 1e-3` 时：
     - 归一化得 $R_{\text{world}\leftarrow\text{imu}}$，再右乘 $R_{\text{pitch}\leftarrow\text{imu}}^T$ 得 $R_{\text{world}\leftarrow\text{pitch}} = R_{\text{world}\leftarrow\text{imu}} \cdot R_{\text{pitch}\leftarrow\text{imu}}^T$；
     - **单位重力向量**：$g_{\text{body}} = R_{\text{world}\leftarrow\text{pitch}}^T \cdot [0, 0, -1]^T$（归一化，静止水平为 `[0, 0, -1]`）；
     - **惯性系云台姿态角**（Z-Y-X 航空欧拉约定，`+yaw` CCW，`+pitch` 向上）：
       - 设云台前向轴在世界系为 $f_w = R_{\text{world}\leftarrow\text{pitch}} \cdot [1, 0, 0]^T = [f_x, f_y, f_z]^T$；
       - `yaw_imu_rad = atan2(f_y, f_x)`；
       - `pitch_imu_rad = asin(clamp(f_z, -1, 1))`（抬头时 $f_z > 0 \Rightarrow \text{pitch} > 0$，与标准 Z-up body 系 100% 一致！）。
   - 当 `quat_valid == 0` 时：使用载荷中的 `yaw_imu_rad`、`pitch_imu_rad`（`wrap_pi` 处理），并按水平无滚转近似构造 $g_{\text{body}} = [-\sin\theta,\; 0,\; -\cos\theta]^T$（其中 $\theta = \text{pitch\_imu\_rad}$，抬头 $+\theta$ 时重力在 $+X$ 有 $-\sin\theta$ 分量，经手算验证：绕 $+Y$ 顺时针抬头对应 $R_y(-\theta)$，$R_y(-\theta)^T [0,0,-1]^T = [\sin\theta, 0, -\cos\theta]^T$ —— **注意符号！** 抬头时 `+X` 朝上，重力朝下，故重力在 `+X` 轴投影为 **负**，即 $g_{\text{body},x} = -\sin\theta$，验证无误：`pitch = +90°` 枪口竖直朝上时，`+X` 朝天，重力朝地，因此 $g_{\text{body}} = [-1, 0, 0]$！）。
4. **编码器符号与零偏变换**：
   - `yaw_enc_rad = wrap_pi(yaw_sign_to_std_ccw * (yaw_enc_raw_rad - yaw_zero_offset_rad))`
   - `pitch_enc_rad = pitch_sign_to_std_elev_up * (pitch_enc_raw_rad - pitch_zero_offset_rad)`
5. **裁判系统弹速异常过滤（`timing.referee`）**：
   - 维护内部状态 `last_valid_v_prev_ms_`（初值 `timing.referee.v_prev_init_ms = 24.5`）；
   - 若来包 `v_prev_ms` 有限且落在 `v_prev_valid_range_ms`（`[15.0, 30.0]`）内，更新 `last_valid_v_prev_ms_ = v_prev_ms`；否则保持上次合法值（防止裁判系统偶发 `0` 或毛刺污染 `obs[72]`）。
6. **有效性判定**：
   - 仅当 `flags & 0x02`（`imu_valid == 1`）且关键输出全部有限时置 `state.valid = true`，否则置 `false`（触发 `SafetyGuard` 的 `IMU_STALE` 降级）。

---

### 1.4 目录结构与对外极简接口

```text
REAL/src/comms/
├── protocol.hpp/.cpp           # 帧封装、CRC16-CCITT、流式解码器 StreamParser、encode_rx/encode_tx
├── sensor_calibrator.hpp/.cpp  # IMU 外参/去偏/向心补偿、四元数->yaw/pitch/g_body、编码器、弹速过滤
├── transport.hpp               # 抽象字节流接口 ByteTransport（open/close/read/write）
├── serial_transport.hpp/.cpp   # Linux POSIX termios 串口 / USB-CDC 实现（含非阻塞超时读）
└── comms_manager.hpp/.cpp      # 对外唯一入口：后台 RX 线程 + 断线重连 + RobotState 信箱 + send_command
```

```cpp
namespace real_comms {

struct CommsStats {
  uint64_t rx_frames_ok = 0;
  uint64_t rx_crc_errors = 0;
  uint64_t rx_eof_errors = 0;
  uint64_t tx_frames_sent = 0;
  uint64_t tx_errors = 0;
  uint64_t reconnect_count = 0;
};

class CommsManager {
 public:
  // 实车构造：按 config.runtime.comms 创建 SerialTransport
  explicit CommsManager(const real_aim::CalibConfig& config);

  // 依赖注入构造（供离线单元测试注入 Mock/Loopback Transport）
  CommsManager(const real_aim::CalibConfig& config,
               std::unique_ptr<ByteTransport> transport);

  ~CommsManager();
  CommsManager(const CommsManager&) = delete;
  CommsManager& operator=(const CommsManager&) = delete;

  // 打开传输层并启动后台 RX 线程（允许串口暂未插入时启动后台重连，或返回打开状态）
  bool start();
  void stop();

  // 100 Hz 主循环非阻塞读取最新已标定 RobotState（std::mutex 拷贝 < 1 µs）
  real_aim::RobotState get_latest_state() const;

  // 100 Hz 主循环非阻塞下发云台与开火指令
  bool send_command(const real_aim::GimbalCommand& cmd);

  CommsStats get_stats() const;
};

}  // namespace real_comms
```

---

## 第二部分：100 Hz 星型主控薄壳（`src/app/main.cpp`，`real_aim_app`）

### 2.1 职责与定位

`src/app/main.cpp` 是全系统的**唯一编排入口**，只负责组装 5 个业务库（`real_vision`、`real_comms`、`real_policy`、`real_control`、`real_telemetry`）并驱动严格 100 Hz（`timing.policy_period_ms = 10.0 ms`）主循环，**不包含任何算法逻辑**。

### 2.2 命令行参数

- `--config <path>`：配置文件路径（默认 `configs/robot_calib.yaml`）；
- `--no-camera`：不启动海康相机采集线程（用于静态串口/策略联调）；
- `--dry-run`：离线空跑模式（不打开真实串口和相机，注入合成状态运行指定步数，用于 CI/装车前冒烟验证）；
- `--steps <N>`：运行 `N` 拍后自动退出（默认 `0` = 持续运行直到 `SIGINT / SIGTERM`）；
- `--session-tag <tag>`：黑匣子日志会话标签。

### 2.3 主循环节拍与安全退出

1. **信号处理**：捕获 `SIGINT` / `SIGTERM`，置原子标志 `g_running = false`。
2. **100 Hz 节拍**：
   - 使用 `steady_clock::now()` 维护 `next_tick += period_ns`（10 ms）；
   - 若单拍偶发超时导致 `now > next_tick + period_ns`，将 `next_tick = now` 防止追赶风暴；
   - `std::this_thread::sleep_until(next_tick)`。
3. **单拍执行顺序**（严格对齐 [SYSTEM_ARCHITECTURE.md 第 1 节](SYSTEM_ARCHITECTURE.md#主循环全景概念伪代码)）：
   ```cpp
   const int64_t now_ns = monotonic_now_ns();
   const RobotState state = comms.get_latest_state();
   vision.update_g_body(state.g_body);
   vision.set_enemy_color(state.enemy_color);
   const VisionPacket vis = vision.get_latest_packet();

   const PolicyOutput out = policy.step(vis, state, now_ns);
   const GimbalCommand cmd = guard.compute_command(out, state, vis, now_ns);
   if (cmd.fire) {
     policy.notify_fire_executed();
   }

   comms.send_command(cmd);
   blackbox.record(BlackBoxFrame{now_ns, vis, state, out, cmd});
   ```
4. **优雅停机顺序**：
   - 退出主循环后，先向 `comms.send_command(GimbalCommand{false, 0, 0, false})` 下发一帧**释放控制 + 停火**安全包；
   - 依次调用 `blackbox.stop()` → `vision.stop()` → `comms.stop()`，并打印运行摘要（总拍数、推理延迟 P50/P99、黑匣子写入/丢帧、通信收发与 CRC 错误计数）。

---

## 第三部分：单元测试与集成验收清单

### 3.1 `tests/test_comms_module.cpp`（CTest: `comms_module`）
1. **协议编解码与 CRC16 单测**：验证 `MCU_TO_HOST`（80 B）与 `HOST_TO_MCU`（24 B）打包/解包字节级一致；篡改任意 1 字节 payload 或 CRC 后确认被拒且 `rx_crc_errors` 递增；篡改尾帧确认 `rx_eof_errors` 递增。
2. **流式粘包/断包/垃圾前缀恢复单测**：在两帧有效包前后注入随机噪声字节（含伪 `0xA5`）并按每次 1~7 字节碎片喂给 `StreamParser`，验证准确恢复全部有效帧。
3. **IMU 外参旋转、去偏缩放与向心差值补偿单测**：给定非单位 `R_pitch_from_imu`、非零 bias/scale、`gyro` 与 `r_imu_true != r_imu_baked`，解析核对 `gyro_body_rads` 与 `accel_sf_body_ms2` 误差 `< 1e-5`。
4. **四元数与欧拉角/重力向量符号单测**：分别输入水平静止、绕 Z 逆时针转 +30°（`+yaw`）、抬头 +20°（`+pitch`）四元数，验证 `yaw_imu_rad ≈ +30°`、`pitch_imu_rad ≈ +20°`、`g_body ≈ [-sin(20°), 0, -cos(20°)]`；同时验证 `quat_valid == 0` 时的回退一致性。
5. **编码器变换与弹速异常过滤单测**：验证 `sign` 与 `zero_offset` 变换及 `yaw_enc` `wrap_pi`；验证 `v_prev_ms = 0.0` 或 `99.0` 时保持上次合法弹速（首包异常回退 `24.5`）。
6. **`CommsManager` 异步线程回环单测**：注入内存回环 `MockTransport`，验证后台线程接收更新 `get_latest_state()`（带 `steady_clock` 时间戳）与 `send_command()` 下发字节流完整闭环。

### 3.2 `tests/test_app_integration.cpp`（CTest: `app_integration`）
- 串联真实 `real_vision`（离线合成检测输入）+ `real_comms`（`MockTransport` 喂入 1000 Hz 姿态流）+ `real_policy`（真实 ONNX 或 Mock）+ `real_control` + `real_telemetry`（临时目录 `.bbx` 落盘），闭环运行 30 拍，验证：
  - 全链路无崩溃、所有输出有限；
  - `comms` 成功收到 30 帧合法 `HOST_TO_MCU` 指令包（CRC16 全过）；
  - `.bbx` 文件可读回 30 帧且帧号/时间戳单调递增。
