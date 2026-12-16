# 下位机（STM32 / C 板）云台控制与通信对接算法规格书

> **适用对象**：电控下位机固件开发人员  
> **版本**：v1.0（2026-12-17）  
> **对齐基准**：仿真控制模型 [dm4310_gimbal.py](../../SIM/sim/dm4310_gimbal.py) ｜ 通信协议 [COMMS_MODULE_DESIGN.md](COMMS_MODULE_DESIGN.md)

---

## 1. 背景与核心性能目标

上位机 RL 自瞄策略在 100 Hz 闭环下输出**世界惯性系目标角**（`yaw_cmd_rad`、`pitch_cmd_rad`），训练时假设下位机为 **1 kHz 惯性系高带宽、临界阻尼、无过冲** 伺服。

实车黑匣子实测表明，若下位机伺服滞后过大（当前实测 `total_lag_ms ≈ 86 ms`、`tau_motor ≈ 304 ms`）或存在超调，会与上位机 100 Hz 策略形成 **~3 Hz 相位滞后震荡**（静止摆头、动态抖动）。

**下位机改造后的硬性验收指标**：
| 指标 | 当前实测 | 目标要求 | 验收工具 |
| --- | :---: | :---: | --- |
| 串口上行频率 / 误码 | 500 Hz / 0 误码 | `>= 500 Hz`（推荐 1000 Hz），`eof=0, gap=0` | `comms_test_tool` |
| **云台闭环总滞后** `total_lag_ms` | `86.1 ms` | **`<= 35 ms`（理想 `15–25 ms`）** | `calib_latency --mode gimbal-cmd` |
| **阶跃超调量** | 明显过冲反弹 | **`< 5%`（临界阻尼 $\zeta \approx 0.9$）** | 黑匣子阶跃曲线 |
| **IMU 静止 Yaw 漂移** | `~0.44°/s` | **`< 0.05°/s`**（上电静止校准陀螺零偏） | `calib_imu_encoders --mode static` |

---

## 2. 坐标系与通信协议速查

### 2.1 统一物理约定（所有角度单位均为弧度 `rad`）
- **坐标系（标准右手 Z-up）**：`+X` 枪口前、`+Y` 云台左、`+Z` 竖直向上；
- **Yaw**：俯视逆时针（向左转）为正（`+CCW`），范围 `[-π, π)`；
- **Pitch**：枪口向上抬头为正（`+UP`）；
- **重力方向**：静止水平时 `accel_raw ≈ [0, 0, +9.81] m/s²`，抬头 `+pitch` 时机体系重力分量 `g_body.x < 0`。

### 2.2 极简二进制帧封装（2 B 开销，无 CRC / 无 msg_id）
```text
[ 0xA5 (1B 帧头) ] + [ 小端紧凑结构体 payload (#pragma pack(1)) ] + [ 0x5A (1B 帧尾) ]
```
- **上行 `MCU -> HOST`**：总帧长 **74 B**（`1 + 72 + 1`），`McuToHostPayload` 定义见 [protocol.hpp](../src/comms/protocol.hpp#L20-L38)：
  - `seq`：每次发包 `seq++`（`uint16_t` 满 65535 自然回绕归 0）；
  - `flags`：**`bit0 = aim_enabled`**（自瞄开关，1=开启自瞄）、**`bit1 = imu_valid`**（必须为 1）、**`bit2 = quat_valid`**（四元数有效，必须为 1）；即常态 `0x06`，开自瞄 `0x07`；
  - `yaw_imu_rad / pitch_imu_rad`：必须为 **弧度（rad）**，严禁发角度（deg）；
  - `yaw_enc_raw_rad`（大小 Yaw 双轴哨兵）：推荐发送同向统一后的合成角 `wrap_pi(yaw_big_enc_rad + yaw_small_enc_rad)`（反映枪管相对底盘的真实总偏航角，小陀螺下连续无跳变）。
- **下行 `HOST -> MCU`**：总帧长 **18 B**（`1 + 16 + 1`）：
  ```c
  #pragma pack(push, 1)
  typedef struct {
    uint16_t seq;            // 上位机递增序号
    uint8_t  control_active; // 1=自瞄接管云台, 0=释放控制(切回手动)
    uint8_t  fire;           // 1=单发击发脉冲, 0=停火
    float    yaw_cmd_rad;    // 世界惯性系目标 yaw (rad, +CCW)
    float    pitch_cmd_rad;  // 世界惯性系目标 pitch (rad, +UP)
    uint32_t reserved;       // 保留字段
  } HostToMcuPayload_t;      // sizeof == 16
  #pragma pack(pop)
  ```

---

## 3. 自瞄核心控制算法（严格对齐仿真）

### 3.1 指令接收与安全门控（禁止重滤波 / 慢斜坡！）
> **最常见导致 80+ ms 滞后的坑**：切忌对上位机发来的 `yaw_cmd_rad / pitch_cmd_rad` 施加低通滤波或慢速斜坡规划（Ramp）。上位机已在 100 Hz 下完成单拍限幅与平滑，下位机只需直接跟踪目标角。

1. **看门狗与接管逻辑**：
   - 若超过 **`100 ms`** 未收到合法下行帧，或 `control_active == 0`，立刻停止自瞄控制与开火，平滑切回手动/巡逻模式（并将 `vel_ff` 清零，防止下次接管瞬间速度前馈突变）；
   - 收到新有效帧时，锁存 `yaw_des = yaw_cmd_rad`、`pitch_des = clamp(pitch_cmd_rad, PITCH_HARD_MIN, PITCH_HARD_MAX)`。

### 3.2 参考速度前馈（100 Hz，收到新包时更新一次）
仅靠纯位置环跟踪运动目标必然产生稳态相位滞后（`lag ≈ Kd / Kp`）。仿真下位机通过**对连续两帧目标角做带限幅与轻滤波的差分**生成速度前馈 `yaw_vel_ff / pitch_vel_ff`，彻底消除动态跟踪滞后：

```c
// 每次收到新的合法 HOST_TO_MCU 包（dt_ctrl ≈ 0.01f，可用实际间隔并限幅在 [0.005f, 0.05f]）
static float wrap_pi(float a) {
  while (a >  3.14159265f) a -= 6.28318530f;
  while (a < -3.14159265f) a += 6.28318530f;
  return a;
}

static float clampf(float x, float lo, float hi) {
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

void on_host_cmd_received(const HostToMcuPayload_t* cmd, float dt_ctrl) {
  if (!cmd->control_active) {
    aim_active = 0;
    yaw_vel_ff = 0.0f;
    pitch_vel_ff = 0.0f;
    has_prev_cmd = 0;
    return;
  }

  float yaw_des_new   = wrap_pi(cmd->yaw_cmd_rad);
  float pitch_des_new = clampf(cmd->pitch_cmd_rad, PITCH_HARD_MIN_RAD, PITCH_HARD_MAX_RAD);

  if (has_prev_cmd) {
    float dt = clampf(dt_ctrl, 0.005f, 0.05f);
    // 1. 目标角速度差分并限幅（防止目标切换瞬间过冲）
    float raw_yaw_ff   = clampf(wrap_pi(yaw_des_new - prev_yaw_des) / dt, -6.0f, 6.0f);
    float raw_pitch_ff = clampf((pitch_des_new - prev_pitch_des) / dt,    -3.0f, 3.0f);

    // 2. 轻度一阶低通（约 40 ms 时间常数，滤除视觉高频抖动但不拖慢动态）
    yaw_vel_ff   = 0.75f * yaw_vel_ff   + 0.25f * raw_yaw_ff;
    pitch_vel_ff = 0.75f * pitch_vel_ff + 0.25f * raw_pitch_ff;

    // 3. Pitch 软限位保护：接近限位时禁止前馈继续向外推
    if (pitch_des_new <= PITCH_SOFT_MIN_RAD + 0.02f && pitch_vel_ff < 0.0f) pitch_vel_ff = 0.0f;
    if (pitch_des_new >= PITCH_SOFT_MAX_RAD - 0.02f && pitch_vel_ff > 0.0f) pitch_vel_ff = 0.0f;
  } else {
    yaw_vel_ff = 0.0f;
    pitch_vel_ff = 0.0f;
    has_prev_cmd = 1;
  }

  yaw_des        = yaw_des_new;
  pitch_des      = pitch_des_new;
  prev_yaw_des   = yaw_des_new;
  prev_pitch_des = pitch_des_new;
  aim_active     = 1;
}
```

### 3.3 1 kHz 惯性系串级 PID + 重力前馈（控制主循环）
在 1 kHz 定时器中断中，使用 **IMU 惯性系姿态角**（`yaw_imu`, `pitch_imu`）与 **IMU 机体系角速度**（`gyro_z_body`, `gyro_y_body`）做位置-速度串级闭环：

```c
// 1 kHz 定时控制任务（单位：rad, rad/s）
void gimbal_ctrl_1khz(void) {
  if (!aim_active) return;

  // 1. 惯性系位置误差（Yaw 必须做最短弧度回绕！）
  float yaw_err   = wrap_pi(yaw_des - yaw_imu_rad);
  float pitch_err = pitch_des - pitch_imu_rad;

  // 2. 方案 A（推荐，与仿真 DM4310GimbalSim 一致）：力矩模式 PD + 速度前馈 + 重力前馈
  //    注意：Pitch 向上抬头为 +pitch 时，右手定则绕 +Y 顺时针为抬头，
  //    请确保 gyro_pitch_up_rads 与 +pitch 方向一致（抬头时为正）！
  float tau_yaw = KP_YAW * yaw_err + KD_YAW * (yaw_vel_ff - gyro_yaw_ccw_rads);

  float tau_pitch_grav = PITCH_GRAV_NM * cosf(pitch_imu_rad);  // 抵消枪管静态重力矩
  float tau_pitch = KP_PITCH * pitch_err
                  + KD_PITCH * (pitch_vel_ff - gyro_pitch_up_rads)
                  + tau_pitch_grav;

  // 2. 方案 B（若电控采用传统串级 PID：位置环输出目标角速度 -> 速度环输出电流/力矩）：
  //    float yaw_vel_ref   = KP_YAW_POS   * yaw_err   + yaw_vel_ff;   // 速度前馈直接加在速度环入口！
  //    float pitch_vel_ref = KP_PITCH_POS * pitch_err + pitch_vel_ff;
  //    current_yaw   = pid_vel_yaw(yaw_vel_ref   - gyro_yaw_ccw_rads);
  //    current_pitch = pid_vel_pitch(pitch_vel_ref - gyro_pitch_up_rads) + current_pitch_grav;
}
```

**调参物理原则（非常关键）**：
- **临界阻尼（$\zeta \approx 0.9$）**：在力矩模型下，$K_d \approx 2 \zeta \sqrt{J \cdot K_p}$。调参顺序：
  1. 先断开上位机，在下位机本地给 `yaw_des` 打 `±15°` 方波阶跃，用 VOFA+/Ozone 看 `yaw_imu` 响应曲线；
  2. 提高位置环刚度 `KP` 直到上升时间 `< 35 ms`；
  3. 同步增大速度环阻尼 `KD` 直到**超调 `< 5%`、无回弹震荡**；
  4. **位置环积分 `KI` 在自瞄模式下建议置 0（或极小限幅）**，因为 `KI` 会直接引入相位滞后和积分饱和震荡。

### 3.4 大小 Yaw 双轴哨兵的解耦配合建议
- **高频自瞄交给小 Yaw**：上位机 `yaw_cmd_rad` 直接驱动**小 Yaw 惯性系闭环**（小 Yaw 转动惯量极小，最容易做到 `< 20 ms` 响应）；
- **大 Yaw 仅做慢速居中跟随**：当小 Yaw 相对大 Yaw 偏离中位超过死区（如 `±15°`）时，大 Yaw 以低带宽/慢速平滑跟随，将小 Yaw 逐步拉回行程中心，**严禁大 Yaw 与小 Yaw 同时高增益抢追同一个 `yaw_cmd_rad`**（否则极易发生双轴耦合摆头）。

---

## 4. IMU 预处理建议（消除漂移与静态倾角偏置）

1. **上电静止陀螺仪校准**：上电静止 1–2 秒采集陀螺仪均值并扣除，可将 Yaw 静止漂移从 `0.44°/s` 压低至 `< 0.05°/s`；
2. **加速度计零偏**：若送入 Mahony/EKF 姿态融合前扣除了静态加计零偏，静止水平 `g_body` 倾角可从 `2.6°` 压至 `< 0.5°`（注意：若下位机扣除了加计零偏，上位机需重跑一次 `calib_imu_encoders --mode static` 更新 YAML，避免重复扣除）。

---

## 5. 联调量化验收流程

电控修改完成后，由上位机依次执行以下 3 条命令验收：

```bash
# 1) 通信链路与标志位验收（要求 eof=0, gap=0, flags=0x06/0x07, >=500Hz）
./REAL/build/comms_test_tool --config REAL/configs/robot_calib.yaml --tx-pattern zeros --duration-s 3.0

# 2) 方向符号验收（要求 5/5 全部 [OK]）
./REAL/build/calib_imu_encoders --config REAL/configs/robot_calib.yaml --mode check-signs

# 3) 闭环滞后验收（开云台跟随录一段 10s 黑匣子，要求 total_lag_ms <= 35 ms）
./REAL/build/calib_latency --input <最新.bbx> --config REAL/configs/robot_calib.yaml --mode gimbal-cmd
```

> 若因机械结构限制，实车调优后 `total_lag_ms` 稳定在 `25–45 ms`（无过冲、不震荡），请将 `calib_latency` 报告反馈给算法侧，算法侧可按实测滞后 5 秒零重训重导匹配 `dt_aim_ff` 的 ONNX 模型，完成最终 Sim2Real 闭环对齐。
