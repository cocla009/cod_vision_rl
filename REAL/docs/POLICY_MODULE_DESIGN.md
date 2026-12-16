# REAL 策略推理模块设计文档（`src/policy/`）

> **版本**：v1.0  
> **日期**：2026-12-16  
> **对接模型**：`Model A v4.1-fix`（`v3_final_ff12_tuned.onnx`，78 维观测 / 685 维隐状态，opset 17）  
> **配置契约**：[robot_calib.yaml](../configs/robot_calib.yaml) ｜ **总体架构**：[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)  
> **仿真真值参考**：[auto_aim_env.py](../../SIM/sim/auto_aim_env.py#L240-L435) ｜ [v3_networks.py](../../SIM/train/v3_networks.py#L1906-L1919)

---

## 1. 模块定位与职责边界

`real_policy` 是 100 Hz 主控制线程的**核心推理引擎**，负责把最新锁存的视觉包（`VisionPacket`）和机器人状态（`RobotState`）按仿真训练契约精确拼装为 78 维 `obs`，维护 685 维持久隐状态 `h_in / h_out` 与发弹冷却状态，调用单线程 ONNX 推理输出 `PolicyOutput`。

```mermaid
flowchart LR
    VIS["VisionPacket\n(锁存最新)"] --> ASM["ObsAssembler\n78维观测拼装与缩放\n+ 视觉龄期/超时清零"]
    ST["RobotState\n(锁存最新)"] --> ASM
    SM["状态维护\nframe_seq / target_epoch\ncooldown / prev_action"] --> ASM
    ASM -->|"obs [1, 78]"| BE["PolicyBackend\n(ORT / OpenVINO / Mock)"]
    H["h_state [1, 1, 685]\n(2x320 GRU + 45 缓存)"] -->|"h_in"| BE
    BE -->|"h_out (有限性检查后回灌)"| H
    BE -->|"action_mean[3], est_pred[15]"| OUT["PolicyOutput\n+ infer_ms / fire_ready / cooldown_steps"]
```

### 硬约束（对照 `SYSTEM_ARCHITECTURE.md`）
1. **单向依赖（C-01）**：`real_policy` **只允许**依赖 `real_common`（及可选推理引擎 ONNXRuntime / OpenVINO），严禁 `#include` 或链接 `real_vision`、`real_control`、`real_comms`、`real_telemetry`。
2. **禁止外部二次归一化**：`RunningObsNormalizer` 已烘焙在 ONNX 计算图内（`obs_normalizer_in_graph: true`），本模块只做 `robot_calib.yaml` 规定的物理量缩放，**绝不可**再做均值/方差标准化。
3. **无外部推理 SDK 可编译可测（C-06）**：当开发机未安装 ONNXRuntime / OpenVINO 时，`real_policy` 须通过抽象后端接口 + `MockPolicyBackend` 完成全套 78 维拼装、状态机与边界单测；安装 ORT 后自动启用真实 ONNX 推理与延迟基准测试。
4. **单调时钟（C-04）**：所有时间戳与耗时统计一律使用 `std::chrono::steady_clock`（`int64_t` 纳秒）。

---

## 2. 目录结构与对外极简接口

```text
REAL/src/policy/
├── obs_assembler.hpp/.cpp       # 78 维 obs 拼装、视觉龄期计算、超时清零、有限性清洗
├── policy_backend.hpp           # 抽象推理后端接口（零第三方头文件泄露）
├── ort_backend.hpp/.cpp         # 主后端：ONNXRuntime C++ API（REAL_HAVE_ONNXRUNTIME 条件编译）
├── openvino_backend.hpp/.cpp    # 备后端：OpenVINO Runtime（REAL_HAVE_OPENVINO 条件编译，可选）
└── policy_runner.hpp/.cpp       # 对外唯一入口：状态机 + 685 维隐状态 + 后端调度
```

### 对外 C++ 接口契约（`src/policy/policy_runner.hpp`）

```cpp
namespace real_policy {

class PolicyRunner {
 public:
  // 从 CalibConfig 构造并按 runtime.inference.backend 加载 active_model 的 ONNX
  explicit PolicyRunner(const real_aim::CalibConfig& config);

  // 依赖注入构造（供离线单元测试注入 MockPolicyBackend 或自定义后端）
  PolicyRunner(const real_aim::CalibConfig& config,
               std::unique_ptr<PolicyBackend> backend);

  ~PolicyRunner();
  PolicyRunner(const PolicyRunner&) = delete;
  PolicyRunner& operator=(const PolicyRunner&) = delete;

  // 显式初始化加载（若构造时延迟加载或需返回错误信息）
  bool initialize(std::string* error_msg = nullptr);
  bool is_ready() const;

  // 清零 685 维隐状态 h_state、prev_action、视觉追踪状态（不强制清零物理发弹冷却）
  void reset();

  // 仅清零 685 维隐状态 h_state（目标切换 / 视觉超时触发）
  void reset_hidden();

  // 100 Hz 主循环单步调用：拼装 obs -> 推理 -> 更新 h_state 与 prev_action
  real_aim::PolicyOutput step(const real_aim::VisionPacket& vis,
                              const real_aim::RobotState& state,
                              int64_t now_ns);

  // 供主循环在 control/ 实际下发 cmd.fire == true 后回调：
  // 启动与仿真 100% 一致的 5 步发弹冷却（详见第 4.2 节）
  void notify_fire_executed();

  // 诊断接口：返回最近一次拼装的 78 维观测与重置计数（供单测和调试）
  const std::array<float, 78>& last_obs() const;
  uint64_t hidden_reset_count() const;
};

}  // namespace real_policy
```

---

## 3. 78 维观测向量精确契约（`ObsAssembler`）

必须与 [SIM/sim/auto_aim_env.py](../../SIM/sim/auto_aim_env.py#L254-L279) 和 [robot_calib.yaml](../configs/robot_calib.yaml#L81-L106) **逐维、逐缩放系数 100% 一致**：

| 索引区间 | 维度 | 字段名 | 计算公式 / 来源 | 异常 / 边界处理 |
| --- | :---: | --- | --- | --- |
| `[0:18]` | 18 | `plate_1` | `vis.plates[0]`: `corners_norm(8)`, `pnp_pos_norm(3)`, `pnp_rot6d(6)`, `valid(1)` | 若视觉超时或 `!plates[0].is_valid()` 或含非有限数，整槽 18 维清零 |
| `[18:36]` | 18 | `plate_2` | `vis.plates[1]`（同上） | 同上 |
| `[36:54]` | 18 | `plate_3` | `vis.plates[2]`（同上） | 同上 |
| `[54]` | 1 | `is_new_frame` | 未超时且 `vis.frame_seq != 0 && vis.frame_seq != last_frame_seq_` 时为 `1.0f`，否则 `0.0f` | 视觉超时强制 `0.0f` |
| `[55]` | 1 | `vision_age_norm` | `clamp(vision_age_s / vision_age_norm_s, 0.0f, 1.0f)`（`vision_age_norm_s = 0.20`） | 视觉超时或 `frame_seq == 0` 置 `1.0f` |
| `[56]` | 1 | `armor_size` | `vis.armor_size`（`0.0f`=小板, `1.0f`=大板；图内 `Fire41` 直接使用） | 视觉超时保持 `0.0f` |
| `[57:60]` | 3 | `cls_onehot` | `vis.cls_onehot`（`[infantry, sentry, hero]`） | 视觉超时置 `[0, 0, 0]` |
| `[60:63]` | 3 | `g_body` | `state.g_body`（单位重力向量，静止水平 `[0, 0, -1]`） | 若非有限或范数 `< 1e-3`，回退 `[0, 0, -1]` |
| `[63:66]` | 3 | `gyro_obs` | `state.gyro_body_rads * gyro_obs_scale`（`0.2`，输入 `rad/s`） | 非有限则置 `0.0f` |
| `[66:69]` | 3 | `accel_obs` | `state.accel_sf_body_ms2 * accel_obs_scale`（`0.1`，比力，静止水平 `[0, 0, +0.981]`） | 非有限则置 `[0, 0, +0.981]` |
| `[69:72]` | 3 | `enc_vec` | `[state.pitch_enc_rad, sin(state.yaw_enc_rad), cos(state.yaw_enc_rad)]` | 非有限则置 `[0, 0, 1]` |
| `[72]` | 1 | `v_prev_norm` | `(v_prev_clamped - v_prev_center_ms) / v_prev_span_ms`（`(v - 24.5) / 1.0`） | 越出 `v_prev_valid_range_ms` 或非有限时回退 `v_prev_init_ms`（`24.5`） |
| `[73]` | 1 | `fire_ready` | `(cooldown_steps_ == 0) ? 1.0f : 0.0f` | — |
| `[74]` | 1 | `cooldown_rem` | `static_cast<float>(cooldown_steps_) / static_cast<float>(fire_cooldown_steps)`（分母 `5.0f`） | 限制在 `[0.0f, 1.0f]` |
| `[75:78]` | 3 | `prev_action` | 上一拍裁切到 `[-clip_abs, +clip_abs]` 后的 `action_mean[0..2]` | 首拍或 `reset()` 后全零 |

### 3.1 视觉龄期 `vision_age_s` 计算规则（严格对齐 `timing.vision.timestamp_source`）

设 `raw_age_s = (now_ns - vis.exposure_ts_ns) * 1e-9`、`bias_s = tunables.latency_trim.vision_age_bias_ms * 1e-3`：

1. **`"exposure_center"`（默认推荐）**：
   $$\text{vision\_age\_s} = \max(0.0,\; \text{raw\_age\_s} + \text{bias\_s})$$
   **红线**：严禁叠加 `fallback_exposure_half_ms` 或 `fallback_total_delay_ms`。
2. **`"capture_start"`**：
   $$\text{vision\_age\_s} = \max(0.0,\; \text{raw\_age\_s} + \text{fallback\_exposure\_half\_ms} \times 10^{-3} + \text{bias\_s})$$
3. **`"host_recv"`**：
   $$\text{vision\_age\_s} = \max(0.0,\; \text{fallback\_total\_delay\_ms} \times 10^{-3} + \text{bias\_s})$$

### 3.2 视觉超时判定（`stale_timeout_ms = 500.0`）

以下任一条件成立时视为**视觉超时（`vision_stale = true`）**：
- `vis.frame_seq == 0`（尚未收到任何视觉帧）；
- `vis.exposure_ts_ns <= 0`；
- `(now_ns - vis.exposure_ts_ns) > timing.vision.stale_timeout_ms * 1e6`。

视觉超时时，强制将 `obs[0:54]` 全部清零、`obs[54] = 0.0f`、`obs[55] = 1.0f`。

---

## 4. 状态维护与重置策略

### 4.1 685 维隐状态 `h_state` 的自动重置

`h_state` 包含 `[0:640]`（2×320 GRU）和 `[640:685]`（P1a 曝光对齐环 / 四阶矩角速度 / Kalata-KF 因果缓存），每拍将推理返回的 `h_out` 原样回灌下一拍 `h_in`。  
在**本次推理之前**检查以下重置条件（由 `runtime.state_machine` 控制）：

1. **目标 ID 切换重置（`h_reset_on_target_switch == true`）**：
   - 当 `has_seen_epoch_ && vis.target_epoch != last_target_epoch_` 时，立即调用 `reset_hidden()` 将 685 维 `h_state` 清零，并更新 `last_target_epoch_ = vis.target_epoch`（采用单调递增 `target_epoch` 而非单拍布尔脉冲，永不漏检）。
2. **视觉连续丢失重置（`h_reset_on_vision_loss_ms = 500.0`）**：
   - 定义当前有效视觉状态 `has_fresh_target = (!vision_stale) && vis.has_valid_target`。
   - 当 `has_fresh_target == true` 时，清除丢失计时起点 `vision_loss_start_ns_ = 0`、`loss_reset_done_ = false`。
   - 当 `has_fresh_target == false` 时：
     - 若 `vision_loss_start_ns_ == 0`，记录 `vision_loss_start_ns_ = now_ns`；
     - 若 `!loss_reset_done_` 且 `(now_ns - vision_loss_start_ns_) >= h_reset_on_vision_loss_ms * 1e6`，调用 `reset_hidden()` 并将 `loss_reset_done_ = true`（单次丢失期间只重置一次）。
3. **非有限数保护**：
   - 若推理输出的 `h_out` 含任意 `NaN / Inf`，**禁止回灌污染 `h_state_`**，立即将 `h_state_` 清零；同时将原始 `action_mean` 透传给 `control/` 触发 `reject_on_nan` 降级，避免隐式吞错。

### 4.2 发弹冷却（精确对齐仿真 5 步 / 20 Hz 节拍）

对照 [SIM/sim/auto_aim_env.py](../../SIM/sim/auto_aim_env.py#L401-L412) 的精确时序（`fire_cooldown_steps = 5`）：
- 仿真中第 `t` 步开火时先置 `fire_cooldown = 5`，同一步末尾立刻减 1 变为 `4`，因此：
  - 第 `t` 步观测：`cooldown = 0`（`fire_ready = 1.0`, `cooldown_rem = 0.0`）→ 开火！
  - 第 `t+1` 步观测：`cooldown = 4`（`fire_ready = 0.0`, `cooldown_rem = 0.8`）
  - 第 `t+2` 步观测：`cooldown = 3`（`fire_ready = 0.0`, `cooldown_rem = 0.6`）
  - 第 `t+3` 步观测：`cooldown = 2`（`fire_ready = 0.0`, `cooldown_rem = 0.4`）
  - 第 `t+4` 步观测：`cooldown = 1`（`fire_ready = 0.0`, `cooldown_rem = 0.2`）
  - 第 `t+5` 步观测：`cooldown = 0`（`fire_ready = 1.0`, `cooldown_rem = 0.0`）→ 允许再次开火（间隔 `5 × 10 ms = 50 ms = 20 Hz`）。

为满足 **C-01（`policy/` 与 `control/` 零互相依赖）** 且保证主循环极简，采用如下协作协议：
1. `PolicyRunner::step(...)` 内：
   - 使用当前 `cooldown_steps_` 填写 `obs[73]`、`obs[74]` 以及返回结构体 `out.fire_ready = (cooldown_steps_ == 0)`、`out.cooldown_steps = cooldown_steps_`；
   - 在 `step()` 返回前自动递减：`cooldown_steps_ = std::max(cooldown_steps_ - 1, 0)`。
2. 主循环随后调用 `guard.compute_command(out, state, vis, now_ns)`：
   - 仅当 `cmd.fire == true` 时，主循环调用 `policy.notify_fire_executed()`，将 `cooldown_steps_` 置为 `std::max(fire_cooldown_steps - 1, 0)`（即 `4`）。
3. **优点**：
   - 逐拍观测与 `SIM/sim/auto_aim_env.py` 100% 比特级一致；
   - 若被 `control/` 因热量/禁火/看门狗拦截，不会误启动冷却；
   - 即使单独测试 `PolicyRunner` 不调用 `notify_fire_executed()`，冷却也会自然归零不卡死。

---

## 5. ONNX 推理后端与性能预算

### 5.1 张量契约校验（加载时强校验）

`OnnxRuntimeBackend::load()` 加载 `config.resolve_path(active_model->onnx_path)` 后，必须校验模型元数据与 `model_contract.onnx` 一致，否则拒绝加载并报错：
- 输入名：`"obs"`（`float32`, `[1, 78]`）、`"h_in"`（`float32`, `[1, 1, 685]`）；
- 输出名：`"action_mean"`（`float32`, `[1, 3]`）、`"est_pred"`（`float32`, `[1, 15]`）、`"h_out"`（`float32`, `[1, 1, 685]`）。

### 5.2 ONNXRuntime 会话配置（零抖动低延迟）
- `SetIntraOpNumThreads(config.runtime.inference.intra_op_threads)`（默认 `1`，消除多线程唤醒抖动）；
- `SetInterOpNumThreads(1)`；
- `SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL)`；
- `SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL)`；
- **零堆分配热路径**：`obs`、`h_in`、`action_mean`、`est_pred`、`h_out` 全部预分配为成员变量缓冲区，使用 `Ort::Value::CreateTensor<float>` 绑定复用内存，单步推理不发生 `malloc/new`。
- 加载完成后执行 10 次全零输入预热（warmup），消除首拍 JIT/缓存冷启动尖峰。

### 5.3 CMake 条件探测规则
- 新增 CMake 缓存变量 `ONNXRUNTIME_ROOT`（可选，默认空），支持自动探测系统路径或官方预编译解压包：
  - 探测 `onnxruntime_cxx_api.h` 与 `libonnxruntime`；
  - 探测成功：定义 `REAL_HAVE_ONNXRUNTIME` 并链接 `onnxruntime`；
  - 探测失败：编译 `OnnxRuntimeBackend` 桩实现（`load()` 返回 `false` 并给出清晰安装提示），保证 `real_policy` 及离线单测正常编过。

### 5.4 性能目标
- 目标平台（x86_64 CPU 单线程）：单步 `infer_ms` **P50 < 0.8 ms，P99 < 1.5 ms**（留足 10 ms 周期余量）。

---

## 6. 单元测试验收清单（`tests/test_policy_module.cpp`）

1. **78 维观测拼装与缩放单测**：构造已知 `VisionPacket`（含 2 块有效板 + 第 3 槽空）与 `RobotState`，逐维核对 `obs[0:78]`，重点检查 `gyro * 0.2`、`accel * 0.1`、`[pitch_enc, sin(yaw_enc), cos(yaw_enc)]`、`(v_prev - 24.5) / 1.0`、`is_new_frame` 翻转（同 `frame_seq` 变 `0`、新 `frame_seq` 变 `1`）。
2. **视觉龄期与超时清零单测**：覆盖 `exposure_center` / `capture_start` / `host_recv` 三种模式及 `vision_age_bias_ms`；验证超过 `stale_timeout_ms`（500 ms）后 `obs[0:54]` 全零、`obs[54] == 0`、`obs[55] == 1.0`。
3. **隐状态重置单测**：验证 `target_epoch` 变化立即清零 `h_in`；验证视觉连续丢失 `< 500 ms` 不重置、`>= 500 ms` 恰好重置一次。
4. **5 步发弹冷却与 `prev_action` 单测**：模拟第 0 步触发 `notify_fire_executed()`，验证第 0..5 步 `obs[73]` 为 `[1,0,0,0,0,1]`、`obs[74]` 为 `[0.0, 0.8, 0.6, 0.4, 0.2, 0.0]`，且 `obs[75:78]` 等于上一拍裁切后的动作。
5. **非有限数防护单测**：注入含 `NaN/Inf` 的 `RobotState` / 后端输出，验证观测输入被安全清洗且隐状态不被 `NaN` 污染。
6. **真实 ONNX 推理与延迟单测（`#ifdef REAL_HAVE_ONNXRUNTIME`）**：加载 `v3_final_ff12_tuned.onnx` 连续运行 200 步，验证所有输出有限、`h_out` 随步演化非零、平均单步延迟 `< 1.5 ms`（并打印 P50/P95/Max）。
