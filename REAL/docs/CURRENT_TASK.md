# REAL 当前执行任务指令（供实现 AI 执行）

> **任务编号**：TASK-014  
> **任务名称**：修复 Rerun 图像推流丢包不显示 & 3D 视图坐标系/敌方建模渲染缺陷  
> **更新日期**：2026-12-17  
> **前置完成**：TASK-001 ~ TASK-013（8/8 CTest PASS）  
> **必读参考**：[RERUN_VISUALIZATION_DESIGN.md](RERUN_VISUALIZATION_DESIGN.md) ｜ [rerun_bridge.cpp](../src/telemetry/rerun_bridge.cpp) ｜ [main.cpp](../src/app/main.cpp) ｜ [rerun_viewer.py](../tools/rerun_viewer.py)

---

## 1. 现场问题根因与修复目标

实车联调中暴露两个明确缺陷：
1. **Rerun 左侧仅有 `curves / world`，看不到 `camera/raw` 与 `camera/detected`**：
   - `RerunBridge::send_message` 对 30–40 个 JPEG UDP 分片零间隔突发发送，WiFi/局域网或小默认 `SO_RCVBUF` 只要丢 1 个分片就导致整图无法重组，且 `rerun_viewer.py` 无收包统计日志、无过期分片清理；
2. **3D 界面明显不对（场景歪斜、模型堆在原点/不清晰、旧观测残影）**：
   - `rerun_viewer.py` 未声明 `rr.ViewCoordinates.RIGHT_HAND_Z_UP`，Rerun 按默认坐标系渲染 Z-up 世界导致整个场景倒置/歪斜；
   - 无目标时仍把敌方模型画在 `[0,0,0]` 原点，且视觉观测板不清除旧帧残影；
   - 敌方底盘为不随 `theta0` 旋转的静态灰块，4 块装甲板仅为极细线框且缺少地面参考网格；
   - 新版 `rerun-sdk` 中 `set_time(..., timestamp=...)` 误将相对秒数当作 Unix 时间戳，应优先使用 `duration=`。

**工程红线**：
- **C-01 / C-02**：`real_telemetry` 保持零 OpenCV 依赖，`real_vision` 与 `real_telemetry` 保持零交叉依赖；
- **C-04**：严禁 `system_clock`；
- **C-06**：保持 8/8 CTest 全部通过，并补充图像分片接收/清理与 3D 几何验证。

---

## 2. 具体修改步骤

### Step 1：优化图像 UDP 分片抗丢包（`rerun_bridge.cpp` & `main.cpp`）
1. **`REAL/src/telemetry/rerun_bridge.cpp`**：
   - 在 `send_message()` 中，仅当 `total_chunks > 1`（图像分片）时，每个分片发送后做极短节流（`std::this_thread::sleep_for(std::chrono::microseconds(150))`），彻底消除局域网/WiFi 突发丢包（15 分片仅 ~2.2 ms，在独立后台线程中执行，对 100 Hz 主循环 0 影响）；
   - 将图像队列上限调整为 `2`（始终优先发最新图，避免旧图堆积）。
2. **`REAL/src/app/main.cpp`**：
   - 后台图传线程缩放宽度改为 `640 px`、JPEG 质量改为 `60`（单张 JPEG 约 10–18 KB，仅 9–15 个分片，大幅提升局域网图传成功率）。

### Step 2：修复 `REAL/tools/rerun_viewer.py` 图像接收、坐标系与 3D 车体渲染
1. **UDP 接收端增强（`run_listen`）**：
   - 设置接收缓冲区 `sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)`；
   - 定期清理 `pending` 中过期的未完整分片（例如保留最近 16 个 key，超时 `> 1.0 s` 的旧分片丢弃并计入 `incomplete_dropped`）；
   - 每 2 秒打印一行状态日志：`[STAT] frames=<n> raw_img=<n> det_img=<n> incomplete_img=<n>`，便于现场一眼确认图像是否到达；
   - `log_image()` 捕获异常并打印 `[WARN] log_image failed: ...`（不再静默吞错）。
2. **修复时间轴与 3D 坐标系（`RerunLogger`）**：
   - `set_time(seconds)`：按顺序兼容 `rr.set_time("time", duration=float(seconds))` → `rr.set_time_seconds("time", float(seconds))` → `rr.set_time("time", timestamp=float(seconds))`；
   - 在 `RerunLogger.__init__()` 中立即静态记录 Z-up 右手坐标系与地面参考网格：
     - `rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)`；
     - `world/ground_grid`：在 `z = 0` 平面绘制 `[-1, 6] m × [-3, 3] m`、间隔 `0.5 m` 的浅灰地面参考网格（`LineStrips3D`, `static=True`）。
3. **重做 3D 敌方车体与观测渲染（`log_frame`）**：
   - 判断当前是否有有效敌方状态：`has_enemy = frame["vision"]["has_valid_target"] or (norm(p_c_world) > 0.25)`；
   - 当无有效视觉观测板时，对 `world/vision_plates/boxes` 与 `world/vision_plates/normals` 发送空列表或 `rr.Clear(recursive=False)`，消除残影；
   - 当 `!has_enemy` 时，清空 `world/enemy_model`（`rr.Clear(recursive=True)`），不再在 `[0,0,0]` 原点堆放模型；
   - 当 `has_enemy` 时，渲染清晰的 3D 敌方车体：
     - **`world/enemy_model/chassis`**：随 `theta0` 同步绕 Z 轴旋转的 3D 中心车体方体（`Boxes3D`，尺寸按 `r_A * 0.75 × r_B * 0.75 × 0.16 m`，带 `quaternions` 旋转，半透明灰蓝）；
     - **`world/enemy_model/plates_4`**：用带朝向四元数的**实心 3D 装甲板**（`Boxes3D`，厚度 `0.025 m`、宽 `armor_w`、高 `armor_h`，按各板 `normal / tangent / vertical` 旋转矩阵转为 `[x, y, z, w]` 四元数；A 组亮品红、B 组青紫色）+ 保留 `world/enemy_model/plates_4_outline` 边框与 `world/enemy_model/plates_4_normals` 朝外法向短箭头；
     - **`world/enemy_model/center`**：红点 + 文字标签 `labels=["omega=%.2f rad/s" % geom["omega"]]`；
     - **`world/enemy_model/velocity`** 与 **`world/enemy_model/trail`**：速度矢量箭头与历史轨迹；
     - **`world/ego`**：原点三轴（红 X 前 / 绿 Y 左 / 蓝 Z 上）、枪口射线（蓝）、目标指令射线（绿）、开火射线（红，未开火时清空而非画零向量）。

---

## 3. 验收标准

1. **红线检查**：
   - `grep -rn "system_clock" REAL/src/ REAL/tools/` 零命中；
   - `real_telemetry` 零 OpenCV 依赖；`python3 -m py_compile REAL/tools/rerun_viewer.py` 通过。
2. **零警告编译通过**：
   ```bash
   cmake -S REAL -B REAL/build -DENABLE_HIK_CAMERA=OFF -DREAL_VISION_WERROR=ON \
     -DOpenVINO_DIR=/home/cocla009/tools/env/openvino/runtime/cmake
   cmake --build REAL/build -j
   ```
3. **CTest 8/8 全部 PASS**（`telemetry_module` 4/4 与 `tools_module` 9/9）：
   ```bash
   LD_LIBRARY_PATH="/home/cocla009/tools/env/opencv_root/usr/lib/x86_64-linux-gnu:/home/cocla009/tools/env/openvino/runtime/lib/intel64:${LD_LIBRARY_PATH:-}" \
     ctest --test-dir REAL/build --output-on-failure -V
   ```
4. 更新 `REAL/docs/PROJECT_STATUS.md` 补充 TASK-014 验证记录并汇报实测输出。
