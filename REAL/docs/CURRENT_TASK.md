# REAL 当前执行任务指令（供实现 AI 执行）

> **任务编号**：TASK-007  
> **任务名称**：修复 `REAL/tools/` 标定工具代码审查发现的 4 项精度/契约缺陷并补齐回归单测  
> **更新日期**：2026-12-16  
> **前置完成**：TASK-001 ~ TASK-006（8/8 CTest PASS）  
> **必读参考**：[CALIBRATION_AND_TOOLS_DESIGN.md](CALIBRATION_AND_TOOLS_DESIGN.md) ｜ [robot_calib.yaml](../configs/robot_calib.yaml)

---

## 1. 修复清单（严格逐项落实）

### Fix 1：`REAL/tools/calib_camera.cpp` —— 修正输出 YAML 键名
- **问题**：当前输出 `width_px:` / `height_px:`，但 `robot_calib.yaml` 与 `calib_config.cpp` 实际读取的是 `resolution_px: [W, H]`。
- **修改**：将 YAML 片段中的两行替换为：
  ```yaml
  camera:
    resolution_px: [1440, 1080]
  ```
  （保留 `intrinsics` 与 `distortion` 输出不变。）

### Fix 2：`REAL/tools/calib_latency.cpp` —— 修正伺服纯通信延迟 1 拍因果偏移
- **问题**：`main.cpp` 第 `k` 拍先读 `state`（`m[k]`）再发 `cmd`（`u[k]`），驱动云台从 `m[k-1]` 到 `m[k]` 的控制量来自 **`t_{k-1} - tau_d`** 而非 `t_k - tau_d`；原代码在 `seg.t[k] - tau_ns` 处插值会引入 `+10 ms` 因果偏置。
- **修改**：
  - 在 `analyze_gimbal_cmd` 的一阶伺服 + 纯传输滞后拟合循环中，改为在 **`seg.t[k - 1] - tau_ns`** 处插值 `u_delayed`；
  - 同步核对 `total_lag_ms` 互相关方向与因果性（`du` 发生在 `t_{k-1} -> t_k`，`dm` 响应滞后于 `du`）。

### Fix 3：`REAL/tools/calib_latency.cpp` —— `vision-imu` 优先使用 IMU 真实收包时间戳 `rx_ts_ns`
- **问题**：`analyze_vision_imu` 当前用主循环时间戳 `f.now_ns` 代表 `yaw_imu_rad` 的采样时刻，未扣除主循环读信箱时的 IMU 龄期（`now_ns - rx_ts_ns`），会导致 `vision_age_bias_ms` 系统性偏小。
- **修改**：
  - 构建 `x_times / x_raw` 时，若 `f.robot_state.rx_ts_ns > 0` 则使用 `f.robot_state.rx_ts_ns`（若相邻帧 `rx_ts_ns <= prev_t` 则跳过重复/非单调点以保证 `x_times` 严格递增）；仅当 `rx_ts_ns <= 0` 时回退 `f.now_ns`。

### Fix 4：`REAL/tools/calib_imu_encoders.cpp` —— 圆均值防 `±π` 翻车 & 计入 `accel_scale`
- **修改 A（`zero-offset`）**：在 `RawAccumulator` 中累计 `sin(yaw_enc_raw_rad)` 与 `cos(yaw_enc_raw_rad)`，用 `std::atan2(yaw_sin_sum, yaw_cos_sum)` 计算 `yaw_zero_offset_rad`，避免机械零位在 `±π` 附近时算术平均归零。
- **修改 B（`static`）**：计算 `accel_bias_suggestion` 时计入配置中的 `accel_scale`（对非零分量做逐元素除法，与 `SensorCalibrator` 的 `R * ((accel_raw - accel_bias) * accel_scale)` 严格互逆）：
  ```cpp
  // ideal_raw = (R^T * expected_body) / accel_scale; accel_bias = accel_mean_raw - ideal_raw
  ```

### Fix 5（清晰度微调）：`REAL/tools/calib_handeye_verify.cpp`
- 在打印 `true_p_m` 行中明确标注 `(relative to camera optical center)`，提醒现场测量真值距离以相机光心为原点而非俯仰转轴。

---

## 2. 回归测试更新（`REAL/tests/test_tools_module.cpp`）

1. **`tools/calib_camera`**：断言输出中包含 `resolution_px:`（且不含 `width_px:`）。
2. **`tools/calib_latency`**：
   - 合成 `.bbx` 严格按主循环因果顺序生成：第 `k` 拍先记录 `m[k]`（由 `t_{k-1} - 6 ms` 时刻的 `u` 经一阶伺服演化而来）及带真实非零 `imu_age = 3 ms` 的 `rx_ts_ns = now_ns - 3 ms`，再记录 `u[k]`；视觉 `exposure_ts_ns` 刻意标晚 `+18.0 ms`（相对真实曝光时刻）。
   - 断言反推的 `vision_age_bias_ms` 与 `+18.0 ms` 误差 `< 2.5 ms`、`host_to_mcu_ms` 与 `6.0 ms` 误差 `< 2.5 ms`。
3. **`tools/calib_imu_encoders`**：保持现有测试通过，并验证圆均值逻辑不破坏既有结果（可加边界检验）。

---

## 3. 验收标准

1. **红线检查**：`REAL/src/` 与 `REAL/tools/` 零 `system_clock`；各工具最小链接保持不变。
2. **零警告编译通过**：
   ```bash
   cmake -S REAL -B REAL/build -DENABLE_HIK_CAMERA=OFF -DREAL_VISION_WERROR=ON \
     -DOpenVINO_DIR=/home/cocla009/tools/env/openvino/runtime/cmake
   cmake --build REAL/build -j
   ```
3. **CTest 8/8 全部 PASS**：
   ```bash
   LD_LIBRARY_PATH="/home/cocla009/tools/env/opencv_root/usr/lib/x86_64-linux-gnu:/home/cocla009/tools/env/openvino/runtime/lib/intel64:${LD_LIBRARY_PATH:-}" \
     ctest --test-dir REAL/build --output-on-failure -V
   ```
4. 更新 `REAL/docs/PROJECT_STATUS.md` 补充 TASK-007 验证记录并汇报修改清单与实测输出。
