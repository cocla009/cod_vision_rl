# REAL 动作解码、安全护栏与黑匣子设计文档（`src/control/` & `src/telemetry/`）

> **版本**：v1.0  
> **日期**：2026-12-16  
> **配置契约**：[robot_calib.yaml](../configs/robot_calib.yaml) ｜ **总体架构**：[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)  
> **仿真真值参考**：[auto_aim_env.py](../../SIM/sim/auto_aim_env.py#L360-L412)

---

## 第一部分：动作解码与安全护栏（`src/control/`，`real_control`）

### 1.1 模块定位与硬约束

`real_control` 是主控制链路的**最后一道安全防线**：把 `PolicyOutput` 解码为下位机可直接执行的惯性系云台目标角与开火指令（`GimbalCommand`），并在任何传感器异常、数值发散、超时或热量不足时强制降级。

- **单向依赖（C-01）**：`real_control` **只允许**依赖 `real_common`（零 OpenCV / ORT / 硬件 SDK 依赖）。
- **配置唯一源（C-03）**：所有缩放系数、限位、步长限幅、火控阈值、看门狗策略均从 `CalibConfig` 读取。
- **单调时钟（C-04）**：超时与发弹间隔判定一律使用 `int64_t now_ns`（`steady_clock` 纳秒）。

```mermaid
flowchart TD
    IN["PolicyOutput + RobotState + VisionPacket + now_ns"] --> G1{"1. NaN / Inf 检查\n(reject_on_nan)"}
    G1 -- "发现非有限数" --> D_NAN["触发 on_nan_or_timeout"]
    G1 -- "通过" --> G2{"2. aim_enabled ?"}
    G2 -- "false" --> D_REL["release_control\n(control_active=false, fire=false)"]
    G2 -- "true" --> G3{"3. IMU 有效且未超时?\n(<= 50 ms)"}
    G3 -- "超时/无效" --> D_IMU["触发 on_imu_stale"]
    G3 -- "通过" --> G4{"4. 看门狗超时?\n(step_dt / infer_ms > 100 ms)"}
    G4 -- "超时" --> D_NAN
    G4 -- "通过" --> G5{"5. 视觉连续丢失 > 500 ms?"}
    G5 -- "是" --> D_VIS["触发 on_vision_loss\n(默认 hold_and_cease_fire)"]
    G5 -- "否" --> DEC["6. 惯性系增量解码\n+ aim_trim + 单拍限幅\n+ Option A 相对底盘俯仰限位"]
    DEC --> FIRE["7. 火控多重门控\n(enabled / fire_ready / 20Hz硬锁 / 热量 / logit阈值)"]
    FIRE --> OUT["GimbalCommand"]
```

---

### 1.2 目录结构与对外极简接口

```text
REAL/src/control/
├── safety_guard.hpp
└── safety_guard.cpp
```

```cpp
namespace real_control {

enum class GuardStatus : uint8_t {
  OK = 0,
  AIM_DISABLED,
  REJECTED_NAN,
  IMU_STALE,
  WATCHDOG_TIMEOUT,
  VISION_LOSS_HOLD,
  VISION_LOSS_RELEASE,
};

class SafetyGuard {
 public:
  explicit SafetyGuard(const real_aim::CalibConfig& config);

  // 重置内部看门狗、视觉丢失计时与上次指令缓存（不重置 20 Hz 物理发弹硬锁计时）
  void reset();

  // 100 Hz 主循环单步调用：安全校验 + 增量解码 + 火控门控
  real_aim::GimbalCommand compute_command(const real_aim::PolicyOutput& out,
                                          const real_aim::RobotState& state,
                                          const real_aim::VisionPacket& vis,
                                          int64_t now_ns);

  GuardStatus last_status() const { return last_status_; }

 private:
  // ...
};

}  // namespace real_control
```

---

### 1.3 安全门控与降级策略（按严格优先级执行）

设 `release_control` 动作定义为：`{control_active = false, yaw_cmd_rad = safe_yaw, pitch_cmd_rad = safe_pitch, fire = false}`（其中 `safe_yaw/safe_pitch` 优先取当前有限 IMU 姿态，否则回退 `0.0f`）；  
设 `hold_and_cease_fire` 动作定义为：`{control_active = true, yaw_cmd_rad = hold_yaw, pitch_cmd_rad = hold_pitch, fire = false}`（优先保持上一拍合法输出，若尚无历史指令则保持当前 IMU 姿态经限位裁切后的角度）。

按以下 **5 级优先级** 依次检查，命中即提前返回：

1. **数值有限性检查（`safety.action.reject_on_nan == true`）**：
   - 检查 `out.action_mean[0..2]`、`out.infer_ms`、`state.yaw_imu_rad`、`state.pitch_imu_rad`、`state.chassis_pitch_tilt_rad`。
   - 任一非有限（`NaN` / `Inf`）→ 执行 `safety.watchdog.on_nan_or_timeout`（默认 `"release_control"`），状态记为 `REJECTED_NAN`。
2. **操作手自瞄使能开关（`state.aim_enabled`）**：
   - 若 `!state.aim_enabled` → 返回 `release_control`，状态记为 `AIM_DISABLED`，同时刷新 `last_step_ts_ns_ = now_ns`（防止切回自瞄首拍误触看门狗）。
3. **IMU 有效性及新鲜度（`timing.imu.stale_timeout_ms = 50.0`）**：
   - 若 `!state.valid` 或 `state.rx_ts_ns <= 0` 或 `(now_ns - state.rx_ts_ns) > timing.imu.stale_timeout_ms * 1e6` → 执行 `safety.watchdog.on_imu_stale`（默认 `"release_control"`），状态记为 `IMU_STALE`。
4. **控制周期 / 推理看门狗（`safety.watchdog.timeout_ms = 100.0`）**：
   - 若 `has_prev_step_ && (now_ns - last_step_ts_ns_) > timeout_ms * 1e6`，或 `out.infer_ms > timeout_ms` → 执行 `safety.watchdog.on_nan_or_timeout`，状态记为 `WATCHDOG_TIMEOUT`。
5. **视觉长时丢失降级（`timing.vision.stale_timeout_ms = 500.0`）**：
   - 短暂遮挡（`< 500 ms`）属于正常工况，交由 RL 策略内部 GRU/KF 惯性预测，**不触发降级**。
   - 当 `vis.frame_seq == 0`、`!vis.has_valid_target` 或 `(now_ns - vis.exposure_ts_ns) > stale_timeout_ms * 1e6` 持续时间达到 `stale_timeout_ms` 时：
     - 若 `safety.watchdog.on_vision_loss == "hold_and_cease_fire"` → 返回 `hold_and_cease_fire`（`VISION_LOSS_HOLD`）；
     - 若为 `"release_control"` → 返回 `release_control`（`VISION_LOSS_RELEASE`）。

---

### 1.4 惯性系增量解码与 Option A 限位

严格对齐 [SIM/sim/auto_aim_env.py](../../SIM/sim/auto_aim_env.py#L361-L366) 与 [robot_calib.yaml](../configs/robot_calib.yaml#L107-L115)：

1. **动作裁切**：
   $$a_i = \text{clamp}(\text{action\_mean}[i],\; -\text{clip\_abs},\; +\text{clip\_abs}),\quad i \in \{0, 1, 2\}$$
2. **静态微调偏置限幅（`tunables.aim_trim`）**：
   $$b_{\max} = \text{deg2rad}(\text{max\_abs\_bias\_deg})$$
   $$b_{\text{yaw}} = \text{clamp}(\text{yaw\_bias\_rad},\; -b_{\max},\; +b_{\max}),\quad b_{\text{pitch}} = \text{clamp}(\text{pitch\_bias\_rad},\; -b_{\max},\; +b_{\max})$$
3. **惯性系增量与单拍步长硬限幅（`safety.action.max_cmd_step_deg`）**：
   $$\Delta\psi = \text{clamp}(\text{yaw\_scale\_rad} \cdot a_0 + b_{\text{yaw}},\; -\Delta\psi_{\max},\; +\Delta\psi_{\max})$$
   $$\Delta\theta = \text{clamp}(\text{pitch\_scale\_rad} \cdot a_1 + b_{\text{pitch}},\; -\Delta\theta_{\max},\; +\Delta\theta_{\max})$$
4. **Yaw 连续归一化（`safety.yaw.continuous == true`）**：
   $$\psi_{\text{cmd}} = \text{wrap\_pi}(\psi_{\text{imu}} + \Delta\psi) \in [-\pi, +\pi)$$
5. **Option A 相对底盘俯仰软/硬限位（`safety.pitch`）**：
   - 基准倾角：若 `relative_to == "chassis_pitch_tilt"`，取 $\theta_{\text{base}} = \text{state.chassis\_pitch\_tilt\_rad}$；否则取 $0$。
   - 有效下界与上界（同时确保软限位永远收紧在硬限位之内）：
     $$\theta_{\min} = \theta_{\text{base}} + \max(\text{deg2rad}(\text{soft\_min\_deg}),\; \text{deg2rad}(\text{hard\_min\_deg}))$$
     $$\theta_{\max} = \theta_{\text{base}} + \min(\text{deg2rad}(\text{soft\_max\_deg}),\; \text{deg2rad}(\text{hard\_max\_deg}))$$
   - 目标俯仰角：
     $$\theta_{\text{cmd}} = \text{clamp}(\theta_{\text{imu}} + \Delta\theta,\; \theta_{\min},\; \theta_{\max})$$

---

### 1.5 火控多重门控（全部满足才允许 `cmd.fire = true`）

1. `tunables.fire_control.enabled == true`；
2. 当前处于正常激活态（`GuardStatus::OK` 且 `control_active == true`）；
3. `out.fire_ready == true`（策略冷却结束）；
4. **主机 20 Hz 物理硬锁（独立于 `policy/`）**：
   - `min_interval_ns = max(safety.fire.min_interval_ms, 1000.0 / safety.fire.max_hz) * 1e6`（默认 `50 ms`）；
   - 满足 `!has_fired_before_ || (now_ns - last_fire_ts_ns_) >= min_interval_ns`；
5. **裁判系统热量保护**：
   - `!timing.referee.heat_protection_enabled || state.heat_remaining >= static_cast<float>(timing.referee.heat_margin)`（默认剩余热量 `>= 20`）；
6. **开火 Logit 阈值**：
   - `thresh = clamp(fire_logit_threshold, threshold_bounds[0], threshold_bounds[1])`；
   - 满足 `a_2 > thresh`。

当上述 6 项全部通过时，置 `cmd.fire = true` 并更新 `last_fire_ts_ns_ = now_ns`、`has_fired_before_ = true`。

---

## 第二部分：黑匣子异步记录与延迟统计（`src/telemetry/`，`real_telemetry`）

### 2.1 模块定位与硬约束

`real_telemetry` 在后台低优先级线程异步落盘 100 Hz 主循环的完整 `BlackBoxFrame`，同时提供轻量延迟与丢帧统计，用于实车复盘、Sim2Real 对齐诊断与 P99 实时性审计。

- **单向依赖（C-01）**：`real_telemetry` **只允许**依赖 `real_common` 与 C++ 标准库。
- **永不阻塞主循环（C-05）**：`record(frame)` 仅做固定容量环形队列入队（微秒级）；**队列满时直接丢弃新帧并递增 `dropped_frames` 原子计数，绝不等待磁盘 I/O**。

### 2.2 目录结构与对外极简接口

```text
REAL/src/telemetry/
├── blackbox_format.hpp       # 二进制 .bbx 文件头与定长记录结构（POD，供 C++/Python 回放共用）
├── blackbox_logger.hpp
└── blackbox_logger.cpp
```

```cpp
namespace real_telemetry {

struct TelemetryStats {
  uint64_t frames_recorded = 0;   // record() 总调用次数
  uint64_t frames_written = 0;    // 实际写入磁盘帧数
  uint64_t frames_dropped = 0;    // 因队列满丢弃帧数
  float infer_ms_p50 = 0.0f;
  float infer_ms_p95 = 0.0f;
  float infer_ms_p99 = 0.0f;
  float infer_ms_max = 0.0f;
};

class BlackBoxLogger {
 public:
  explicit BlackBoxLogger(const real_aim::CalibConfig& config,
                          std::size_t ring_capacity = 2048);
  ~BlackBoxLogger();

  BlackBoxLogger(const BlackBoxLogger&) = delete;
  BlackBoxLogger& operator=(const BlackBoxLogger&) = delete;

  // 创建输出目录与 .bbx 文件并启动后台落盘线程；若 blackbox_log.enabled==false 返回 true 且进入静默模式
  bool start(const std::string& session_tag = "");

  // 刷新队列剩余帧、关闭文件并 join 后台线程（幂等）
  void stop();

  // 100 Hz 主循环调用：非阻塞入队；队列满时丢弃并递增 frames_dropped
  bool record(const real_aim::BlackBoxFrame& frame);

  TelemetryStats get_stats() const;
  std::string active_file_path() const;
};

}  // namespace real_telemetry
```

### 2.3 二进制 `.bbx` 文件格式设计

为避免 100 Hz 文本格式化开销，采用**定长二进制记录**（单帧约 ~460 字节，100 Hz 仅 `~46 KB/s` ≈ `2.7 MB/min`）：

1. **文件头（`BlackBoxFileHeader`，64 字节固定大小）**：
   - `char magic[8] = "RLAIMBB1";`
   - `uint32_t version = 1;`
   - `uint32_t record_size = sizeof(real_aim::BlackBoxFrame);`（加载校验结构对齐一致性）
   - `int64_t start_steady_ns;`
   - `uint8_t reserved[40];`
2. **记录体**：连续追加写入 `real_aim::BlackBoxFrame`（编译期 `static_assert(std::is_trivially_copyable_v<real_aim::BlackBoxFrame>)` 保证可直接 `ostream::write` 与跨语言解析）。
3. **刷盘策略**：后台线程每写入 `runtime.blackbox_log.flush_interval_steps`（默认 `100` 帧 = `1 s`）执行一次 `flush()`，兼顾掉电数据完整性与磁盘 I/O 效率。
4. **延迟统计**：使用固定容量滑动窗口（如最近 1000 帧 `infer_ms`）按需计算 `P50 / P95 / P99 / Max`，避免动态扩容。

---

## 第三部分：单元测试验收清单

### 3.1 `tests/test_control_module.cpp`（`control_module`）
1. **惯性系增量解码与 `wrap_pi` 单测**：验证正/负动作增量叠加 `yaw_imu` 与跨 `±π` 边界回绕；验证 `aim_trim` 生效且受 `max_abs_bias_deg` 限幅；验证 `max_cmd_step_deg` 单拍硬限幅生效。
2. **Option A 相对底盘俯仰限位单测**：分别测试底盘水平（`chassis_pitch_tilt = 0°`）与上坡/下坡（`±10°`）场景，验证 `pitch_cmd_rad` 严格落在 `[chassis_tilt + soft_min, chassis_tilt + soft_max]` 且不突破硬限位。
3. **20 Hz 发弹硬锁与热量保护单测**：连续 10 拍传入 `action_mean[2] = +1.0`、`fire_ready = true`，验证仅在第 0 拍与第 5 拍（间隔 `50 ms`）输出 `fire == true`；验证 `heat_remaining < heat_margin` 时强制 `fire == false`；验证 `fire_logit_threshold` 边界行为。
4. **NaN / Inf / IMU 超时 / 看门狗降级单测**：分别注入 `NaN` 动作、`valid=false` IMU、超过 `50 ms` 的过期 IMU、超过 `100 ms` 的步间超时，验证 100% 触发 `release_control`（`control_active == false, fire == false`）且输出全为有限数。
5. **视觉长时丢失降级单测**：验证视觉丢失 `< 500 ms` 时保持正常控制（交由策略预测），达到 `>= 500 ms` 时触发 `hold_and_cease_fire`（保持角度且强制 `fire == false`）；切换配置为 `release_control` 时验证释放控制。

### 3.2 `tests/test_telemetry_module.cpp`（`telemetry_module`）
1. **正常异步落盘与读回校验单测**：写入 250 帧已知序列 `BlackBoxFrame`，调用 `stop()` 后重新打开 `.bbx` 文件校验文件头 `magic / version / record_size` 与全部 250 帧字节级一致。
2. **有界队列满不阻塞单测**：构造小容量环形队列（如 `ring_capacity = 8`）高频灌入 200 帧，验证 `record()` 无阻塞、`frames_written + frames_dropped == frames_recorded`，且统计 `P50 / P95 / P99 / Max` 数值准确。
3. **关闭日志静默模式单测**：`blackbox_log.enabled = false` 时验证不创建文件、不崩溃、`record()` 正常返回。
