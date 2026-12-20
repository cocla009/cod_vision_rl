# 05. 下位机固件同步修改总规格（发给电控 / 下位机 AI）

> 更新日期：2026-12-19  
> **用途**：本文件是面向下位机（STM32 F407 / H723）开发者或下位机侧 AI 的**完整自包含文档**，直接把这一份发给下位机即可，无需再翻其他文件。  
> **上位机兼容说明**：上位机已完成 v1/v2 双协议实现（`REAL/src/comms/protocol.hpp/.cpp`、`comms_manager.cpp`），默认保持 `protocol_version: 1` 零改动兼容现有固件；待下位机就绪后，上位机改一行配置 `runtime.comms.protocol_version: 2` 即可切换。

---

## 0. 背景与改造目标

| 问题项 | 当前实测基线 | 改造目标 |
| --- | --- | --- |
| 闭环跟踪滞后 | **裸机 `gimbal_sysid` 实测（2026-12-19）**：Yaw 纯延迟 `34.3 ms`、1.5~3 Hz 正弦滞后 **`89~117 ms`**（1.5 Hz 增益 `1.70×`）；Pitch 纯延迟 `14.8 ms`、正弦滞后 **`8~14 ms`** | 接入主机解析速度前馈 + 控制修复后，Yaw 残余滞后压至 **`15~35 ms`** |
| 旧前馈缺陷 | 当前 F407 对 100 Hz 目标角差分 + 0.75/0.25 LPF 生成前馈，引入约 `20 ms` 滞后并放大跳变噪声 | 改用主机直接下发的 `yaw_rate_ff / pitch_rate_ff`，**并关闭旧差分低通前馈** |
| 机械与稳定性 | **裸机 `gimbal_sysid` 实测**：Yaw 严重欠阻尼（`wn=11.57 rad/s`, **`zeta=0.369`**，阶跃超调 **`23.6%`**、调节 `977 ms`、死区 **`0.35°`**，`v_max=2.13 rad/s`）；Pitch `zeta=0.470`（超调 `16.9%`）；不对称静摩擦 **`+0.173 / -0.134 N·m`**；1 kHz FRF 已实锤 **`10.5 Hz` 机械结构谐振峰**（`coherence=0.957`，自由衰减 `10.0 Hz`, `zeta=0.021`） | 落地不对称静摩擦前馈、速度环重调提高阻尼（`Ki=0`，目标超调 `<5%`）、在 1 kHz 速度环加入 **`10.5 Hz` 二阶 notch** |
| 通信可靠性 | 现行 v1 协议无版本号、无长度、无 CRC，单比特翻转会导致云台猛甩 | 升级至 **协议 v2（版本 + 长度 + CRC16-CCITT）** |
| 发射与裁判系统 | 短脉冲 `fire` 易漏发/双发；无发弹确认与机构就绪回报；未接裁判系统时弹速固定 `23.5`、热量固定 `100` | 落地 `fire_req_id` 严格单发去重、`last_fire_ack_id / shots_fired_count / status_flags` 回报、接入真实裁判系统数据 |

---

## 1. 协议 v2 帧结构与 CRC16-CCITT

### 1.1 基本约定与带宽硬约束
- **字节序与打包**：所有多字节整数与 IEEE-754 `float32` 均为 **小端序（little-endian）**；结构体 `#pragma pack(push, 1)` 紧打包，无填充。
- **带宽硬约束**：
  - Host → MCU：`34 B × 100 Hz ≈ 3.4 kB/s`；
  - MCU → Host：`90 B × 1000 Hz = 90 kB/s`，在 `921600 8N1` UART 上占满 **`97.7%`** 理论带宽，极易丢帧；
  - **要求**：切换 v2 1 kHz 上行前**优先使用 USB CDC**；若必须走 UART，须提高波特率或与上位机协商降上行频率。

### 1.2 帧格式

| 偏移 | 大小 | 字段 | 说明 |
| ---: | ---: | --- | --- |
| 0 | 1 | `SOF` | 固定 `0xA5` |
| 1 | 1 | `version` | 固定 `0x02` |
| 2 | 1 | `payload_len` | `payload` 字节数（`uint8`）：Host→MCU 为 **`28`**，MCU→Host 为 **`84`** |
| 3 | N | `payload` | 负载结构体 |
| 3+N | 2 | `crc16_le` | CRC16-CCITT，小端（低字节在前、高字节在后） |
| 5+N | 1 | `EOF` | 固定 `0x5A` |

- **整帧长度**：Host → MCU = **`34 B`**；MCU → Host = **`90 B`**。
- **CRC 覆盖范围**：偏移 `1 .. 2+N`（即 `version + payload_len + payload`，共 `2 + payload_len` 字节），不含 `SOF`、`crc16_le`、`EOF`。
- **CRC16-CCITT 参数**：多项式 `0x1021`、初值 `0xFFFF`、不反转（non-reflected）、异或输出 `0x0000`。
- **联调强制自检向量**：ASCII `"123456789"`（9 字节）必须算出 **`0x29B1`**。

```c
uint16_t crc16_ccitt(const uint8_t* data, size_t len) {
  uint16_t crc = 0xFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= (uint16_t)data[i] << 8;
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc & 0x8000u) ? (uint16_t)((crc << 1) ^ 0x1021u)
                            : (uint16_t)(crc << 1);
    }
  }
  return crc;
}
```

### 1.3 Host → MCU 负载 `HostToMcuPayloadV2`（28 字节）

| 偏移 | 大小 | 字段 | 类型 | 语义 |
| ---: | ---: | --- | --- | --- |
| 0 | 2 | `seq` | `uint16 LE` | 主机发送序号，每帧 +1，回绕 |
| 2 | 1 | `control_active` | `uint8` | `1`=允许云台跟踪；`0`=释放控制/保持安全 |
| 3 | 1 | `fire` | `uint8` | `1`=请求发射（须与 `fire_req_id` 联合去重） |
| 4 | 1 | `flags` | `uint8` | `bit0`: `ff_valid`；`bit1`: `fire_edge`；其余为 0 |
| 5 | 1 | `reserved` | `uint8` | 保留，MCU 忽略 |
| 6 | 2 | `fire_req_id` | `uint16 LE` | 单发请求唯一 ID（每次新请求递增分配） |
| 8 | 4 | `yaw_cmd_rad` | `float32` | 目标 yaw 角（rad，主机已施加 `tx_yaw_sign` 与偏置并 wrap 到 `[-pi, pi]`） |
| 12 | 4 | `pitch_cmd_rad` | `float32` | 目标 pitch 角（rad，主机已施加 `tx_pitch_sign` 与偏置，不 wrap） |
| 16 | 4 | `yaw_rate_ff_rads` | `float32` | Yaw 角速度前馈（rad/s）；主机已施加 `tx_yaw_sign`（**无偏置、不 wrap，MCU 勿二次反号**） |
| 20 | 4 | `pitch_rate_ff_rads` | `float32` | Pitch 角速度前馈（rad/s）；主机已施加 `tx_pitch_sign`（**无偏置、不 wrap，MCU 勿二次反号**） |
| 24 | 4 | `host_ts_us` | `uint32 LE` | 主机单调时钟微秒低 32 位 |

### 1.4 MCU → Host 负载 `McuToHostPayloadV2`（84 字节）

**偏移 `0 .. 71` 与现行 v1 逐字节完全一致**，末尾追加 `12 B` 扩展字段：

| 偏移 | 大小 | 字段 | 类型 | 语义 |
| ---: | ---: | --- | --- | --- |
| 0 | 2 | `seq` | `uint16 LE` | MCU 采样序号，每帧 +1（大跳变 >20 会触发主机重同步） |
| 2 | 1 | `enemy_color` | `uint8` | `0=RED`，`1=BLUE`，其它=未知/无效 |
| 3 | 1 | `flags` | `uint8` | `bit0`: `aim_enabled`；`bit1`: `imu_valid`；`bit2`: `quat_valid` |
| 4 | 16 | `quat_wxyz[4]` | `float32[4]` | `R_world_from_imu` 四元数 `[w, x, y, z]` |
| 20 | 4 | `yaw_imu_rad` | `float32` | IMU 融合 yaw（rad） |
| 24 | 4 | `pitch_imu_rad` | `float32` | IMU 融合 pitch（rad） |
| 28 | 4 | `chassis_pitch_tilt_rad` | `float32` | 底盘俯仰倾斜（rad） |
| 32 | 12 | `gyro_raw_rads[3]` | `float32[3]` | 原始陀螺仪（rad/s） |
| 44 | 12 | `accel_raw_ms2[3]` | `float32[3]` | 原始加速度计比力（m/s²） |
| 56 | 4 | `yaw_enc_raw_rad` | `float32` | 原始 yaw 编码器（rad） |
| 60 | 4 | `pitch_enc_raw_rad` | `float32` | 原始 pitch 编码器（rad） |
| 64 | 4 | `v_prev_ms` | `float32` | 裁判系统弹速（m/s） |
| 68 | 4 | `heat_remaining` | `float32` | 剩余热量 / 可发弹量 |
| **72** | **4** | **`mcu_ts_us`** | **`uint32 LE`** | **MCU 采样时刻微秒低 32 位** |
| **76** | **2** | **`status_flags`** | **`uint16 LE`** | **`bit0`: `friction_ready`；`bit1`: `feeder_ready`；`bit2`: `ff_active`** |
| **78** | **2** | **`last_fire_ack_id`** | **`uint16 LE`** | **最近一次已处理/应答的 `fire_req_id`** |
| **80** | **2** | **`shots_fired_count`** | **`uint16 LE`** | **累计确认实际发弹数（`uint16` 回绕）** |
| **82** | **2** | **`error_code`** | **`uint16 LE`** | **下位机错误码（`0`=无错误）** |

> 解析铁律：任何 `SOF` / `EOF` / `payload_len` / CRC16 校验失败的帧必须直接丢弃，绝不更新目标角、前馈或开火状态。

---

## 2. 速度前馈接入、互斥与安全护栏

1. **启用条件与互斥（强制）**：
   - 仅当 `control_active == 1`、`flags.bit0 (ff_valid) == 1` 且通信未超时时，启用主机 `yaw_rate_ff_rads / pitch_rate_ff_rads`，并将上行 `status_flags.bit2 (ff_active)` 置 `1`。
   - **必须关闭旧 F407 目标角差分 + 0.75/0.25 低通前馈**，严禁两套前馈叠加。
2. **增益与限幅**：
   - 符号已在主机转换好，MCU 勿二次反号；速度 FF 增益做成可调标量（联调时按 **`0.5 → 1.0`** 渐进放开）；
   - MCU 端保留硬限幅：**Yaw `±3.0 rad/s`、Pitch `±2.0 rad/s`**，拒绝 `NaN / Inf`；
   - **暂不启用加速度前馈**（保持 `J * target_accel = 0`）。
3. **超时平滑衰减（强制）**：
   - 若超过 **20~30 ms** 未收到新有效 v2 帧，或 `ff_valid == 0` / `control_active == 0`，速度 FF 必须在 **≤ 30 ms 内线性平滑衰减至 0** 并清零 `ff_active`；**绝不能**等到 `100 ms` 看门狗才清零。
4. **目标角接收保护**：
   - 对 `yaw_cmd_rad / pitch_cmd_rad` 做 `NaN / Inf` 校验；保留 Pitch 物理安全限位（原始陀螺抬头最高 **`-28.0°`** ~ 低头最低 **`+24.0°`**）；`control_active` 从 `0 → 1` 切入瞬间将内部目标角与当前 IMU 姿态重同步，防猛甩。

---

## 3. 云台底层控制修复（1 kHz 伺服）

1. **不对称静摩擦前馈**：按实测起动力矩（约 **`+0.173 N·m / -0.134 N·m`**）加入方向相关 Coulomb / Stribeck 补偿，消除实测 Yaw **`0.35°`** 死区与 `0.9 Hz` 粘滑极限环。
2. **速度环与外环重调（重点提阻尼）**：当前裸机实测 Yaw **`zeta=0.369`**（超调 `23.6%`）、Pitch **`zeta=0.470`**（超调 `16.9%`）；保持速度环 `Ki = 0`，配合静摩擦前馈重调 `Kp / Kd` 提高阻尼（目标 `zeta ≈ 0.7~0.9`、阶跃超调 **`< 5%`**）；外环 `kp = 0.20` 已近上限，**不要**硬拉 `kp` 压滞后，靠速度前馈解决动态滞后。
3. **`10.5 Hz` 机械谐振陷波（已实测确认）**：2026-12-19 裸机 1 kHz 高频扫频已高相干性实锤机械结构谐振峰位于 **`10.5 Hz`**（Yaw `coherence=0.957`、自由衰减 `10.0 Hz` / `zeta=0.021`，Pitch 亦有 `10.5 Hz` 耦合峰 `coherence=0.930`）；建议直接在 1 kHz 速度环加入中心频率 **`10.5 Hz`** 的二阶 notch（陷波）滤波器。

---

## 4. 发射去重、保持窗与裁判系统契约

1. **`fire_req_id` 严格单发去重（强制）**：
   - 遥控器扳机授权与主机开火同时有效才拨弹；
   - 对同一 `fire_req_id` 无论重复收到多少帧 `fire=1`，**只执行一次单发拨弹**；
   - 维护覆盖 ≥ 100 ms 的已处理 ID 短历史窗口（处理 `uint16` 回绕）；`fire_edge` 仅作兼容提示，去重以 `fire_req_id` 为准。
2. **发弹确认与机构状态**：无论接受或拒绝都在 `last_fire_ack_id` 回报最近处理的 `fire_req_id`；确认出弹后递增 `shots_fired_count`；如实上报 `friction_ready` 与 `feeder_ready`。
3. **拨弹保持窗契约**：`SHOOT_FEEDER_HOLD_TIMEOUT_MS`（约 `60~70 ms`）仅用于完成已接受的那一发拨弹，**绝不授权自动连发**。
4. **出膛延迟对齐**：若 240 fps 慢动作测出 `trigger_to_exit_delay_ms` 明显超出训练域 `28~42 ms`，优先在拨弹预压/起动侧收进该区间。
5. **裁判系统真实接入**：接入裁判系统后如实填充 `v_prev_ms`（实测弹速）与 `heat_remaining`（真实剩余热量）。

---

## 5. 分阶段联调验收 Checklist

- [ ] **阶段 1（保持 v1）**：落地静摩擦前馈 + 速度环重调（`Ki=0`，超调压至 `<5%`）+ `10.5 Hz` 二阶 notch，配合 `gimbal_sysid --mode all --enable-hf` 确认 `0.9 Hz` 振荡消失且 `10.5 Hz` 谐振峰受控。
- [ ] **阶段 2（刷 v2 禁火）**：CRC16 通过 `"123456789" -> 0x29B1`；确认物理链路带宽（优先 USB CDC）；上位机切 `protocol_version: 2` 后零 CRC 错包、`mcu_ts_us` 单调、`status_flags` 正常。
- [ ] **阶段 3（开速度 FF）**：确认旧差分 LPF 已关、`ff_active=1`、断帧 ≤ 30 ms 平滑归零；增益 `0.5 → 1.0` 后重跑 `gimbal_sysid`，Yaw 残余滞后降至 `15~35 ms` 且无高频振颤。
- [ ] **阶段 4（实弹验收）**：同一 `fire_req_id` 重复帧只出一发，`last_fire_ack_id` / `shots_fired_count` 与实际出弹一致，无双发/漏发，裁判系统弹速与热量真实更新。
