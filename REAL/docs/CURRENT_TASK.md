# REAL 当前执行任务指令（供实现 AI 执行）

> **任务编号**：TASK-013  
> **任务名称**：Rerun 实时可视化与 3D 敌方车体建模调试系统（`RerunBridge` 异步 UDP 推流 + `VisionPipeline` 调试快照 + `REAL/tools/rerun_viewer.py`）  
> **更新日期**：2026-12-17  
> **前置完成**：TASK-001 ~ TASK-012（8/8 CTest PASS）  
> **必读参考**：[RERUN_VISUALIZATION_DESIGN.md](RERUN_VISUALIZATION_DESIGN.md) ｜ [types.hpp](../src/common/types.hpp) ｜ [blackbox_format.hpp](../src/telemetry/blackbox_format.hpp) ｜ [vision_pipeline.hpp](../src/vision/vision_pipeline.hpp) ｜ [main.cpp](../src/app/main.cpp)

---

## 1. 任务目标与工程红线

实现基于 **Rerun** 的实时远程/本地与离线 `.bbx` 可视化调试系统，覆盖 4 项核心能力：
1. **双路 2D 视觉画面**：实时展示**相机原图**（`camera/raw`）与**识别标注图**（`camera/detected`）；
2. **关键调试曲线**：实时绘制 Yaw/Pitch 跟踪误差、策略输出与火控、链路延迟、敌方状态（`omega / v_rel / r_A / r_B / dz`）；
3. **3D 敌方车体建模**：直接解码现有 ONNX 模型输出的 15 维 `PolicyOutput::est_pred`（零重训），在 3D 界面实时渲染我方云台指向/指令/开火射线、视觉实测 Top-3 装甲板、敌方中心与轨迹、速度矢量及完整 **4 块装甲板 3D 车体模型**；
4. **双模式运行**：支持局域网/本机实时 UDP 接收（`--listen`）与 `.bbx` 黑匣子离线全时间轴回放（`--bbx`）。

**工程红线**：
- **C-01 / C-02**：
  - `real_telemetry` 新增的 `RerunBridge` **仅依赖 `real_common` + POSIX Socket + C++17 STL（零 OpenCV 依赖）**；
  - `real_vision` 与 `real_telemetry` 保持零交叉 include / 零互链；JPEG 编码与图像标注在顶层 `src/app/main.cpp` 的独立后台线程中完成；
- **C-04**：严禁 `system_clock`，统一使用 `std::chrono::steady_clock`；
- **C-06**：`test_telemetry_module.cpp` 补充 `RerunBridge` 本地回环 UDP 单测，`test_tools_module.cpp` 补充 `rerun_viewer.py --verify-bbx` 离线字节布局与 3D 建模核验测试（即使测试机未安装 `rerun-sdk` 也能 100% 自动通过）。

---

## 2. 具体实现步骤

### Step 1：在 `REAL/src/telemetry/` 新增异步 UDP 推流组件 `rerun_bridge.hpp/.cpp`
1. 定义 24 字节紧凑分片包头（`#pragma pack(push, 1)` + `static_assert(sizeof(RerunPacketHeader) == 24)`）：
   ```cpp
   inline constexpr char kRerunMagic[4] = {'R', 'L', 'R', 'R'};
   inline constexpr uint8_t kRerunMsgBlackBoxFrame = 1;
   inline constexpr uint8_t kRerunMsgJpegImage = 2;
   inline constexpr uint8_t kRerunChanRawImage = 0;
   inline constexpr uint8_t kRerunChanDetectedImage = 1;
   inline constexpr std::size_t kRerunMaxChunkPayload = 1200;

   #pragma pack(push, 1)
   struct RerunPacketHeader {
     char magic[4];          // "RLRR"
     uint8_t msg_type;       // 1=BlackBoxFrame, 2=JpegImage
     uint8_t channel;        // 0=raw, 1=detected (telemetry=0)
     uint16_t chunk_idx;     // 0..total_chunks-1
     uint16_t total_chunks;  // >= 1
     uint16_t payload_len;   // <= 1200
     uint32_t seq_id;        // monotonic message id
     int64_t ts_ns;          // steady_clock ns
   };
   #pragma pack(pop)
   ```
2. 实现 `class RerunBridge`：
   - `bool start(const std::string& host, uint16_t port)` / `void stop()` / `bool is_running() const`；
   - `void push_frame(const real_aim::BlackBoxFrame& frame)`：非阻塞推入有界队列（队列上限如 256，满时丢弃最旧/当前并递增 `dropped_packets`）；
   - `void push_image_jpeg(uint8_t channel, int64_t ts_ns, std::vector<uint8_t> jpeg_bytes)`：非阻塞推入独立有界图像队列（上限如 4，满时覆盖/丢弃，避免积压延迟）；
   - 后台发送线程按 `kRerunMaxChunkPayload = 1200` 将大块数据分片，加上 24 B `RerunPacketHeader` 通过非阻塞 POSIX UDP `sendto()` 发送；
   - `RerunBridgeStats stats() const`（返回 `frames_sent / images_sent / udp_packets_sent / dropped_packets / send_errors`）。
3. 将 `src/telemetry/rerun_bridge.cpp` 加入 `REAL/CMakeLists.txt` 的 `real_telemetry` 库源码（确认 `real_telemetry` 仍仅链 `real_common` + `Threads`）。

### Step 2：在 `REAL/src/vision/vision_pipeline.hpp/.cpp` 增加默认关闭的调试快照接口
1. 新增结构体：
   ```cpp
   struct VisionDebugSnapshot {
     uint64_t frame_seq = 0;
     int64_t exposure_ts_ns = 0;
     cv::Mat raw_bgr;
     VisionFrameDebug debug;
   };
   ```
2. 在 `VisionPipeline` 中增加：
   - `void set_debug_capture_enabled(bool enabled)`（`std::atomic<bool> debug_capture_enabled_{false}`，**默认 `false`**）；
   - `bool get_latest_debug_snapshot(VisionDebugSnapshot& out) const`（若无快照返回 `false`；有快照时返回最新帧拷贝）；
3. 在 `capture_loop()` 与 `process_frame()` 中：**仅当 `debug_capture_enabled_.load(std::memory_order_relaxed)` 为 `true` 时**，才克隆 `bgr` 与 `VisionFrameDebug` 存入 `latest_debug_snapshot_`（默认关闭时零额外内存分配与零耗时）。

### Step 3：在 `REAL/src/app/main.cpp` 接入 `--rerun-addr` 与独立后台图传线程
1. 新增命令行参数（保持原有参数 100% 兼容）：
   - `--rerun-addr <host:port>`：默认空（关闭 Rerun 推流）；解析 `host:port`（如 `192.168.50.100:9876` 或 `127.0.0.1:9876`）；
   - `--rerun-img-hz <float>`：默认 `15.0`（图像推流帧率上限，范围 `0.0..60.0`，`0` 表示仅推曲线/3D 不推图像）。
2. 当 `--rerun-addr` 非空时：
   - 启动 `real_telemetry::RerunBridge`，启动失败仅打印 `[WARN]` 不影响主程序运行；
   - 在 100 Hz 主循环中，每拍将 `BlackBoxFrame` 非阻塞调用 `rerun_bridge.push_frame(bb_frame)`；
   - 若 `!opts.dry_run && !opts.no_camera && opts.rerun_img_hz > 0.0`：
     - 开启 `vision->set_debug_capture_enabled(true)`；
     - 启动独立后台图传线程（按 `1.0 / rerun_img_hz` 节流，检测 `snap.frame_seq != last_sent_seq`）：
       1. 若图像宽 `> 720`，按比例缩放到宽 `720`；
       2. 对原图执行 `cv::imencode(".jpg", raw_small, raw_jpg, {cv::IMWRITE_JPEG_QUALITY, 75})` → `rerun_bridge.push_image_jpeg(kRerunChanRawImage, snap.exposure_ts_ns, std::move(raw_jpg))`；
       3. 拷贝一份画上识别叠加（所有装甲板灯条/外推 4 角点框、锁定目标高亮绿色、ID/颜色/置信度、Top-3 槽位与 `p_body` 坐标文字）→ JPEG 编码 → `rerun_bridge.push_image_jpeg(kRerunChanDetectedImage, snap.exposure_ts_ns, std::move(det_jpg))`；
     - 优雅停机时先停止图传线程再停止 `RerunBridge`，并在 summary 中打印 `rerun: frames_sent=... images_sent=... dropped=...`。

### Step 4：新增 Python Rerun 可视化端 `REAL/tools/rerun_viewer.py`
1. **依赖与导入**：仅需 `numpy` 与 `rerun-sdk`（延迟导入 `rerun`，确保无 `rerun-sdk` 环境下 `--verify-bbx` 也能独立运行）；
2. **精确二进制解码**：
   - 使用 Python `struct` 精确解析 64 B `BlackBoxFileHeader` 与 464 B `BlackBoxFrame`（**请先用 C++ 核对 `sizeof(BlackBoxFrame)` 及每个嵌套成员的真实字节偏移**，确保与 x86_64 GCC 内存对齐 100% 字节级一致，绝不猜偏移！）；
   - 完整解码 `now_ns`、`vision`（`frame_seq / exposure_ts_ns / plates[3] / armor_size / cls_onehot / locked_id / target_epoch / has_valid_target`）、`robot_state`（`rx_ts_ns / valid / yaw_imu / pitch_imu / chassis_pitch / g_body / gyro / accel / enc / v_prev / heat / enemy_color / aim_enabled`）、`policy_output`（`action_mean[3] / est_pred[15] / infer_ms / fire_ready / cooldown_steps`）、`gimbal_command`（`control_active / yaw_cmd / pitch_cmd / fire`）。
3. **命令行模式**：
   ```bash
   python3 REAL/tools/rerun_viewer.py --listen 0.0.0.0:9876 [--save out.rrd] [--headless]
   python3 REAL/tools/rerun_viewer.py --bbx <file.bbx> [--save out.rrd] [--headless]
   python3 REAL/tools/rerun_viewer.py --verify-bbx <file.bbx>
   ```
4. **Rerun 可视化内容**（严格对齐 [RERUN_VISUALIZATION_DESIGN.md](RERUN_VISUALIZATION_DESIGN.md) §3）：
   - `camera/raw` 与 `camera/detected`：`rr.EncodedImage(contents=jpeg_bytes, media_type="image/jpeg")`；
   - 5 组实时曲线：`curves/yaw/*`、`curves/pitch/*`、`curves/policy/*`、`curves/timing/*`、`curves/enemy/*`（兼容新版 `rerun-sdk` 的 `rr.Scalars(...)` 或回退 `rr.Scalar(...)`）；
   - 3D 世界视图（`world/`，以 `R_world_from_pitch = Rz(yaw_imu) * Ry(-pitch_imu)` 旋至世界水平系）：
     - `world/ego`：原点坐标轴、当前枪口射线（蓝）、指令射线（绿）、开火射线（红）；
     - `world/vision_plates`：视觉实测 Top-3 装甲板 3D 矩形与法向箭头；
     - `world/enemy_model`：解码 `est_pred[15]` 还原 `p_c / v_rel / omega / r_A / r_B / dz`，渲染敌方旋转中心、近 100 帧中心轨迹 `LineStrips3D`、速度矢量 `Arrows3D`、中心底盘方体及 **4 块 3D 装甲板**（按 $\theta_0 + k\cdot 90^\circ$ 交替使用 `(r_A, 0)` 与 `(r_B, +dz)`，带 15° 倾角朝外）。
   - `--verify-bbx <file.bbx>`：不依赖 `rerun-sdk`，解码整个 `.bbx` 并打印首/末帧关键字段与反归一化后的 `enemy_model`（`p_c`, `v_rel`, `omega`, `r_A`, `r_B`, `dz` 与 4 块装甲板中心坐标），用于自动化测试。

### Step 5：单元测试（`test_telemetry_module.cpp` + `test_tools_module.cpp`）
1. **`REAL/tests/test_telemetry_module.cpp`（Test 4：`RerunBridge` 回环 UDP 测试）**：
   - 在本机 `127.0.0.1` 绑定一个临时随机空闲端口（`port = 0` + `getsockname`）作为接收 socket；
   - 启动 `RerunBridge`，发送 1 个已知 `BlackBoxFrame` 与 1 份 `3000 B` 合成 JPEG（跨 3 个 1200 B 分片）；
   - 接收并校验 `RerunPacketHeader`、`BlackBoxFrame` 逐字节一致、3 分片重组后的 3000 B 逐字节一致。
2. **`REAL/tests/test_tools_module.cpp`（Test 9：`rerun_viewer.py --verify-bbx` 字节布局与 3D 建模核验）**：
   - 用 `BlackBoxLogger` 写入包含已知非零字段（`yaw_imu`, `pitch_imu`, `yaw_cmd`, `pitch_cmd`, `plates[0]`, `est_pred[15]` 对应 `p_c=[2.0, 0.4, -0.1]`, `v_rel=[0.5, -1.0, 0.0]`, `omega=6.0`, `r_A=0.26`, `r_B=0.22`, `dz=0.04`）的临时 `.bbx`；
   - 调用 `python3 tools/rerun_viewer.py --verify-bbx <tmp.bbx>`，断言退出码 `0` 且输出中解码的 `p_c / v_rel / omega / r_A / r_B / dz / yaw_imu / yaw_cmd` 与真值误差 `< 1e-3`，且成功重建 4 块装甲板坐标；测试完毕清理临时文件。

---

## 3. 验收标准

1. **红线检查**：
   - `grep -rn "system_clock" REAL/src/ REAL/tools/` 零命中；
   - `real_telemetry` 零 OpenCV 依赖；`real_vision` 与 `real_telemetry` 零交叉依赖。
2. **零警告编译通过**：
   ```bash
   cmake -S REAL -B REAL/build -DENABLE_HIK_CAMERA=OFF -DREAL_VISION_WERROR=ON \
     -DOpenVINO_DIR=/home/cocla009/tools/env/openvino/runtime/cmake
   cmake --build REAL/build -j
   ```
3. **CTest 8/8 全部 PASS**（含 `telemetry_module` 4/4 与 `tools_module` 9/9）：
   ```bash
   LD_LIBRARY_PATH="/home/cocla009/tools/env/opencv_root/usr/lib/x86_64-linux-gnu:/home/cocla009/tools/env/openvino/runtime/lib/intel64:${LD_LIBRARY_PATH:-}" \
     ctest --test-dir REAL/build --output-on-failure -V
   ```
4. 更新 `REAL/docs/PROJECT_STATUS.md` 补充 TASK-013 验证记录并汇报实测输出。
