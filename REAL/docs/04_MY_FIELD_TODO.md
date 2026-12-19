# 04. 目前需要我实际做的事情（实车操作与采集清单）

> 更新日期：2026-12-19  
> 说明：目前上位机软件与仿真底座全部已就绪，**下一步推进完全依赖你在实车上采集真实数据并与下位机联调**。按以下顺序逐项执行即可。

---

## Step 0：小电脑同步、编译与上电前安全检查

在小电脑仓库根目录执行：

```bash
# 1. 同步最新 REAL/ 代码与 REAL/configs/robot_calib.yaml 后编译 + 单测
cmake --build REAL/build -j"$(nproc)"
ctest --test-dir REAL/build --output-on-failure

# 2. 上车前配置体检
./REAL/build/calib_preflight_check --config REAL/configs/robot_calib.yaml
```

**上电前人工核对**：
- 云台四周无遮挡、线缆无拉扯，随时可遥控器急停；
- 确认 `REAL/configs/robot_calib.yaml` 中：
  - 辨识阶段先设 `tunables.fire_control.enabled: false`（**禁火**）；
  - 下位机未刷 v2 前保持 `runtime.comms.protocol_version: 1`；
  - Pitch 软/硬限位已统一对齐实车物理极限 **`[-24.0°, +28.0°]`**（原始陀螺抬头 `-28.0°` ~ 低头 `+24.0°`）。

---

## Step 1：核对云台方向并采集“裸机”系统辨识基线（最优先）

### 1.1 不动电机先核对方向与串口（`--dry-run`）
```bash
./REAL/build/gimbal_sysid \
  --config REAL/configs/robot_calib.yaml \
  --device /dev/ttyACM0 \
  --dry-run
```
- 手动抬头：标准系 `pitch_std` 为**正**（最高趋近 `+28.0°`），原始 MCU 陀螺为**负**（最高趋近 `-28.0°`）；
- 手动低头：标准系 `pitch_std` 为**负**（最低趋近 `-24.0°`），原始 MCU 陀螺为**正**（最低趋近 `+24.0°`）；
- 串口频率稳定在 `500~1000 Hz`，无持续丢包或 NaN。

### 1.2 单轴 Pitch 小幅试跑（确认安全）
```bash
./REAL/build/gimbal_sysid \
  --config REAL/configs/robot_calib.yaml \
  --device /dev/ttyACM0 \
  --axis pitch --mode step \
  --pitch-up-max-deg 28.0 --pitch-down-max-deg 24.0 --pitch-center-deg 0.0 \
  --tag sanity_pitch
```

### 1.3 全量采集（阶跃 + 正弦 + 3~22 Hz 高频扫频 + 自由衰减）
```bash
./REAL/build/gimbal_sysid \
  --config REAL/configs/robot_calib.yaml \
  --device /dev/ttyACM0 \
  --mode all --enable-hf --axis both \
  --pitch-up-max-deg 28.0 --pitch-down-max-deg 24.0 --pitch-center-deg 0.0 \
  --hf-yaw-amp-deg 1.5 --hf-pitch-amp-deg 1.0 \
  --hf-f0-hz 3.0 --hf-f1-hz 22.0 --hf-duration-s 8.0 --hf-ringdown-s 2.0 \
  --output-dir REAL/logs/sysid --tag real2sim_bare
```

### 1.4 离线拟合生成 `sysid_report.yaml`（传回本地主机跑）
```bash
SYSID_DIR=$(ls -dt REAL/logs/sysid/sysid_real2sim_bare_* | head -n 1)
~/miniconda3/envs/airplan_SIM/bin/python REAL/tools/sysid/fit_gimbal_sysid.py \
  --input "$SYSID_DIR" --plot
```
> 把生成的 `sysid_report.yaml` 和图表留存，重点看 `pure_delay_ms`、各频点 `lag_ms`、`0.9 Hz` 能量和 `10.9 Hz` 峰值相干性。

---

## Step 2：补测 3 项硬物理实弹数据

在安全靶场环境下将 `tunables.fire_control.enabled: true`（或手动触发发射），完成以下 3 项并记在 `notes.md`：

1. **`trigger_to_exit_delay_ms`（手机 240 fps 慢动作）**：
   - 侧面拍摄“击发指示灯亮 / 拨弹起动 → 弹丸出枪口”，数出帧数 `N`：
     `trigger_to_exit_delay_ms = N × (1000 / 240)`（目标确认是否落在 `28~42 ms`）。
2. **连续 30–50 发弹速分布**：
   - 接裁判系统或测速仪，记录均值、标准差、最小/最大值、是否连发掉速、实测射频（Hz）。
3. **`2 m / 4 m / 6 m` 静止靶实弹落点与散布**：
   - 每个距离打 10–15 发，记录平均竖直偏差（cm）、平均水平偏差（cm）与散布直径（cm）；
   - 用尺子复核实装 `muzzle_fwd_true_m`（枪口相对俯仰转轴前伸量）与 `cam_off_true_m`。

---

## Step 3：补齐 `robot_calib.yaml` 尚未标定的项（按需）

目前 `camera` / `extrinsics_camera` / `extrinsics_imu` / `encoders` / `latency_trim` 已初标，其余项按需补齐并将 `meta.calibration_status.<item>` 改为 `true`：
- 静态测距核验（2 m 静止装甲板）：`./REAL/build/calib_handeye_verify --config REAL/configs/robot_calib.yaml --image static_2m.jpg --true-dist-m 2.0 --true-y-m 0.0 --true-z-m 0.0 --enemy-color blue`
- 视觉-IMU 延迟复核：`./REAL/build/calib_latency --input <bbx> --config REAL/configs/robot_calib.yaml --mode all`
- 最终严格体检：`./REAL/build/calib_preflight_check --config REAL/configs/robot_calib.yaml --strict`

---

## Step 4：与下位机联调协议 v2 并复测残余滞后

先把 [05_MCU_SYNC_SPEC.md](05_MCU_SYNC_SPEC.md) 发给电控同学 / 下位机 AI，待固件就绪后按顺序联调：
1. **阶段 1（保持 v1）**：下位机先上不对称静摩擦前馈 + 速度环重调 → 重跑 `gimbal_sysid --mode all --enable-hf --tag mcu_ctrl_fix`，确认 `0.9 Hz` 振荡消失。
2. **阶段 2（切 v2 禁火）**：改 `robot_calib.yaml` 中 `protocol_version: 2`、`fire_control.enabled: false` → 跑 `real_aim_app`，确认无 CRC 错误、无丢包、`friction_ready / feeder_ready / ff_active` 正常回报。
3. **阶段 3（速度 FF 复测）**：下位机速度 FF 增益 `0.5 → 1.0` → **重跑 `gimbal_sysid --mode all --enable-hf --tag v2_ff_1p0`** 并拟合，拿到最终残余滞后。
4. **回滚预案**：如 v2 出现丢包、CRC 错误或振颤，直接把 `protocol_version` 改回 `1` 即可瞬时回滚。

---

## Step 5：打包回传给下一个 AI

采集完后，把以下文件整理进一个目录（如 `REAL/logs/real2sim_YYYYMMDD/`）交给下一个 AI 继续重导 ONNX 与 Real2Sim 调优：
- 当前实车使用的 `robot_calib.yaml`；
- `sysid_real2sim_bare_*` 与 `sysid_v2_ff_1p0_*`（含 `sysid_report.yaml`）；
- 静止靶 / 小陀螺 / 实弹录制的 `blackbox_*.bbx`；
- `notes.md`（写明 `trigger_to_exit_delay_ms`、30–50 发弹速、2/4/6 m 落点偏差与散布、现场异常现象）。
