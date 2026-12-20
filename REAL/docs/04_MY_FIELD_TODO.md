# 04. 目前需要我实际做的事情（实车排查、联调与标定清单）

> 更新日期：2026-12-19（基于 `blackbox_field_run_01_1548945019212.bbx` 实车诊断更新）  
> 说明：**上位机 P0 代码已全部修复并通过 8/8 `ctest`**（`OnnxRuntimeBackend` 已支持 4 输出 `aux_ff`，`main.cpp` 已接通 `send_command_with_ff`、单调递增 `fire_req_id` 与 v2 状态日志）。  
> 下方列出**必须由你在实车/现场完成的任务**，严格按顺序执行即可。

---

## Step 0：小电脑同步代码、切性能模式并编译体检

在小电脑仓库根目录执行：

```bash
# 1. 拉取最新代码后编译 + 全量单测（须 8/8 PASS）
cmake --build REAL/build -j"$(nproc)"
ctest --test-dir REAL/build --output-on-failure

# 2. 上车前配置体检（确认 errors=0）
./REAL/build/calib_preflight_check --config REAL/configs/robot_calib.yaml

# 3. 解除小电脑 CPU 节能降频（黑匣子实测 infer_ms P50=2.52ms/Max=7.19ms，比基准慢 4 倍）
sudo cpupower frequency-set -g performance
```

---

## Step 1：先排查 2 项实车机械 / 硬件隐患（实锤自黑匣子与视频）

1. **排查拨弹盘与供弹通道卡弹**：
   - 视频 `01:52` 处出现需人工拨动才恢复出弹的现象，请检查拨弹轮、弹道限位与摩擦轮间隙，避免物理卡弹干扰火控验收。
2. **排查 Yaw 轴在 `yaw_enc = +26.4°` 处硬卡死**：
   - 黑匣子 `131.0~133.5 s`（平移最左侧）主机持续下发 `+12°` 步长指令，但 `yaw_imu` 纹丝不动卡死在 `-73.2°`（`yaw_enc = +26.4°`）长达 2.5 s。
   - 请检查底盘/下位机是否误加了 Yaw 软限位、或云台滑环/相机线缆在该角度发生物理拉扯卡滞。

---

## Step 2：下位机协议 v2 + 速度前馈联调（最核心，解决 `130~195 ms` 滞后与吞弹）

把 [05_MCU_SYNC_SPEC.md](05_MCU_SYNC_SPEC.md) 发给电控同学 / 下位机 AI。待下位机固件就绪后，按 3 个阶段联调：

### 阶段 2.1：切 v2 禁火验证链路与回传状态
修改 `REAL/configs/robot_calib.yaml`：
- `meta.active_model: "real2sim_ff65_15_aux"`
- `runtime.comms.protocol_version: 2`
- `tunables.fire_control.enabled: false`（**先禁火**）
- 若走 USB CDC，确认 `runtime.comms.transport` 与 `device`；**注意**：`921600` UART 在 v2 1 kHz 下占满 `97.7%` 带宽，务必优先用 USB CDC。

启动 `real_aim_app`，观察终端每秒 `[STATUS]` 日志：
- 启动行显示：`protocol_version=2`、`[INFO] policy ready (aux_ff=1)`；
- 运行中 `crc=0`、`eof=0`，且瞄准移动目标时 `v2 ff_tx=1 yaw_ff=<非零> mcu_ff=1 err=0`；
- **回滚预案**：若出现 CRC 错包或云台振颤，把 `protocol_version` 改回 `1`、`active_model` 改回 `real2sim_ff65_15` 即可瞬时回滚。

### 阶段 2.2：验证速度前馈增益 `0.5 → 1.0` 并复跑 `gimbal_sysid`
确认下位机已**关闭旧差分 LPF 前馈**，将下位机速度 FF 增益从 `0.5` 渐进放开至 `1.0`，然后复跑全量辨识：

```bash
./REAL/build/gimbal_sysid   --config REAL/configs/robot_calib.yaml   --device /dev/ttyACM0   --mode all --enable-hf --axis both   --pitch-up-max-deg 28.0 --pitch-down-max-deg 24.0 --pitch-center-deg 0.0   --hf-yaw-amp-deg 1.5 --hf-pitch-amp-deg 1.0   --hf-f0-hz 3.0 --hf-f1-hz 22.0 --hf-duration-s 8.0 --hf-ringdown-s 2.0   --output-dir REAL/logs/sysid --tag v2_ff_1p0
```

传回本地主机拟合：
```bash
SYSID_DIR=$(ls -dt REAL/logs/sysid/sysid_v2_ff_1p0_* | head -n 1)
~/miniconda3/envs/airplan_SIM/bin/python REAL/tools/sysid/fit_gimbal_sysid.py   --input "$SYSID_DIR" --plot
```
> **验收目标**：Yaw 闭环残余滞后从 `130~195 ms` 压回 **`15~35 ms`**，超调 `< 5%`，`10.5 Hz` 谐振峰受控。

### 阶段 2.3：验证 `fire_req_id` 单发去重与裁判系统
打开 `tunables.fire_control.enabled: true`，在安全靶场短点射与连发测试：
- 观察 `[STATUS]` 中 `ack=<递增>`、`shots=<与实际出弹数一致>`，确认不再出现“主机发令但下位机吞弹”或双发；
- 接入裁判系统后确认 `.bbx` 中 `v_prev_ms` 不再恒定为 `23.50 m/s`。

---

## Step 3：静止靶校准 `aim_trim` 与补测物理弹道

1. **3 m 静止靶归零 `aim_trim`**：
   - 当前 `robot_calib.yaml` 中 `aim_trim` 为 `yaw_bias_rad: +0.013963 (+0.80°)`、`pitch_bias_rad: +0.01 (+0.573°)`（且 `calibrated: false`），在 3 m 处 `0.80°` 即 `4.2 cm` 横移。
   - 对 3 m 静止装甲板连打 15–20 发，量取弹着点中心相对装甲板中心的平均水平/竖直偏差，调整 `yaw_bias_rad`（+向左）与 `pitch_bias_rad`（+向上）直到落点居中，并将 `tunables.aim_trim.calibrated` 与 `meta.calibration_status.aim_trim` 改为 `true`。
2. **补测 3 项硬物理数据（记入 `notes.md`）**：
   - 手机 `240 fps` 慢动作测 `trigger_to_exit_delay_ms`（冷发 vs 连发）；
   - 连续 30–50 发实弹弹速均值/标准差与是否掉速；
   - `2 m / 4 m / 6 m` 静止靶落点偏差与散布直径。

---

## Step 4：打包回传给 AI 重导最终 ONNX

拿到 `v2_ff_1p0` 后的真实残余滞后后，把以下文件回传，由 AI 用 `SIM/train/export_v3_onnx_cli.py --export-aux` 按**新的残余滞后**（预计 `dt_aim_ff_yaw ≈ 15~30 ms`，不再用 `65 ms`）零重训重导最终 `_aux.onnx`，彻底消除小陀螺前缘过提前：
- 当前实车 `REAL/configs/robot_calib.yaml`；
- `REAL/logs/sysid/sysid_v2_ff_1p0_*/sysid_report.yaml`；
- 开启 v2 后录制的静止靶 / 小陀螺 / 平移 `blackbox_*.bbx` 与 `notes.md`。
