# REAL Rerun 实时可视化与 3D 敌方建模调试工具设计文档

> **版本**：v1.0  
> **日期**：2026-12-17  
> **统一配置源**：[robot_calib.yaml](../configs/robot_calib.yaml) ｜ **总体架构**：[SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md)

---

## 1. 设计目标与架构选型

面向实车联调与赛后复盘，提供基于 **Rerun** 的一体化实时/离线可视化调试系统，覆盖 4 大核心需求：
1. **双路 2D 视觉画面**：实时展示**相机原图**（`camera/raw`）与**识别标注图**（`camera/detected`，含 YOLO 框、灯条外推 4 角点、ID/置信度、`p_body`）；
2. **关键调试曲线**：实时绘制 Yaw/Pitch 跟踪与滞后误差、策略动作与火控门控、链路延迟、敌方转速/速度等 TimeSeries 曲线；
3. **3D 敌方车体实时建模**：**零重训模型**，直接解码 ONNX 输出的 15 维 `PolicyOutput::est_pred` 在 3D 视图中渲染敌方旋转中心、运动轨迹、速度矢量及完整 4 块装甲板车体模型，并与视觉 PnP 观测板、我方枪口/指令射线同屏对照；
4. **100 Hz 实时性零侵入**：采用 **“小电脑轻量异步 UDP 推流 + 远程/本地 Python Rerun Viewer”** 分离架构：
   - C++ 主程序不链接重型 `rerun_cpp_sdk`（零 Arrow 编译负担）；
   - 推流默认关闭（零开销）；开启 `--rerun-addr <ip:port>` 时由独立后台线程非阻塞发包，队满丢帧，**绝不阻塞 100 Hz 主控制循环**；
   - 支持**局域网跨机观看**（小电脑跑主程序，笔记本跑 `rerun_viewer.py`），也支持**离线直接打开 `.bbx` 黑匣子文件**全时间轴拖动回放。

```mermaid
flowchart LR
    subgraph MiniPC["实车小电脑 (real_aim_app)"]
        VIS["VisionPipeline\n可选 debug 快照 (默认关)"] -->|"15 Hz 后台 JPEG 编码"| RB["RerunBridge\n(real_telemetry, 纯 POSIX UDP)"]
        LOOP["100 Hz 主循环\nBlackBoxFrame (464 B)"] -->|"非阻塞入队"| RB
    end
    RB -->|"MTU 安全分片 UDP\n(≤1200 B/包)"| PY["REAL/tools/viz/rerun_viewer.py\n(--listen / --bbx)"]
    BBX[".bbx 黑匣子文件"] -.->|"离线回放"| PY
    PY --> RR["Rerun Viewer\n(2D原图/识别图 + 实时曲线 + 3D敌方建模)"]
```

---

## 2. 轻量 UDP 推流协议（MTU 安全分片）

为避免大 JPEG 包在 WiFi 局域网下因 IP 分片丢包，统一采用 **24 字节定长包头 + 最多 1200 字节载荷**（小端序 `#pragma pack(1)`）：

| 偏移 | 字段 | 类型 | 说明 |
| :---: | --- | --- | --- |
| `0..3` | `magic` | `char[4]` | 固定 `"RLRR"` |
| `4` | `msg_type` | `uint8_t` | `1` = `BlackBoxFrame`（464 B）；`2` = `JpegImage` |
| `5` | `channel` | `uint8_t` | 图像通道：`0` = `camera/raw`，`1` = `camera/detected`（遥测包置 0） |
| `6..7` | `chunk_idx` | `uint16_t` | 当前分片索引（`0 .. total_chunks - 1`） |
| `8..9` | `total_chunks` | `uint16_t` | 总分片数（遥测包恒为 `1`） |
| `10..11` | `payload_len` | `uint16_t` | 本分片有效字节数（`<= 1200`） |
| `12..15` | `seq_id` | `uint32_t` | 递增消息序号（同图所有分片共享同一 `seq_id`） |
| `16..23` | `ts_ns` | `int64_t` | 单调时钟时间戳（`steady_clock` ns） |
| `24..` | `payload` | `uint8_t[]` | 遥测原始结构体或 JPEG 字节分片 |

---

## 3. Rerun 视图与 3D 敌方车体建模映射

### 3.1 `est_pred[15]` 物理量反归一化（对齐 [v3_networks.py](../../SIM/train/v3_networks.py#L1726-L1738)）
所有向量原始位于 `pitch_link` body 系，Viewer 使用当前帧 `yaw_imu_rad / pitch_imu_rad` 构造 $R_{\text{world}\leftarrow\text{pitch}} = R_z(\psi_{\text{imu}}) R_y(-\theta_{\text{imu}})$ 旋至世界水平系，保证云台转动时 3D 世界坐标稳定：
- `p_c_body = est_pred[0:3] * 8.0`（敌方旋转中心，m）
- `v_rel_body = est_pred[3:6] * 4.0`（敌方相对速度，m/s）
- `omega = est_pred[6] * 12.0`（小陀螺自转角速度，rad/s）
- `r_A = clamp(est_pred[10] * 0.4, 0.12, 0.45)`、`r_B = clamp(est_pred[11] * 0.4, 0.12, 0.45)`（A/B 组装甲板半径，m）
- `dz = clamp(est_pred[12] * 0.15, -0.15, 0.15)`（A/B 组装甲板高低差，m）

### 3.2 4 装甲板 3D 车体几何重建
1. 当视觉至少有 1 块有效装甲板时，取最正对装甲板（`plates[0]`）在世界系下的外法向水平方位角 $\theta_0 = \text{atan2}(n_{w,y}, n_{w,x})$ 作为车体基准相位；无视觉观测时按 $\theta_0 \leftarrow \theta_0 + \omega \cdot \Delta t$ 短时惯性外推；
2. 4 块装甲板按 $\theta_k = \theta_0 + k \cdot \frac{\pi}{2}\;(k = 0,1,2,3)$ 分布：
   - 偶数板（`k = 0, 2`，A 组）：半径 `r_A`、高度偏移 `0`（基准高度 `p_c.z`）；
   - 奇数板（`k = 1, 3`，B 组）：半径 `r_B`、高度偏移 `+dz`；
   - 每块板中心：$p_k = p_c + [r_k \cos\theta_k,\; r_k \sin\theta_k,\; \Delta z_k]^T$，尺寸按 `armor_size` 取小板（`0.135 × 0.125 m`）或大板（`0.230 × 0.127 m`），朝外并带 `15°` 上仰倾角；
3. 同步渲染敌方中心圆柱/方体底盘、中心历史轨迹（近 100 帧）、速度矢量箭头 `v_rel`、视觉实测 Top-3 装甲板（半透明对比）以及我方云台当前指向射线（蓝）、目标指令射线（绿）与开火高亮射线（红）。

### 3.3 Rerun 实体层级
- `camera/raw`：原始相机图像（JPEG）
- `camera/detected`：识别叠加图像（JPEG）
- `curves/yaw/{imu_deg, cmd_deg, err_deg}`
- `curves/pitch/{imu_deg, cmd_deg, err_deg}`
- `curves/policy/{act_yaw, act_pitch, fire_logit, fire_ready, cmd_fire}`
- `curves/timing/{vision_age_ms, infer_ms, loop_dt_ms}`
- `curves/enemy/{omega_rads, vx_ms, vy_ms, vz_ms, r_A_m, r_B_m, dz_m}`
- `world/ego/{axes, barrel_ray, cmd_ray, fire_ray}`
- `world/vision_plates/{boxes, normals}`
- `world/enemy_model/{center, trail, velocity, chassis, plates_4}`

---

## 4. 命令行用法

```bash
# 1) 笔记本/桌面端安装 Rerun（仅看图端需要，小电脑无需安装）
pip install rerun-sdk numpy

# 2) 实时远程查看：笔记本先启动监听
python3 REAL/tools/viz/rerun_viewer.py --listen 0.0.0.0:9876

# 3) 小电脑启动主程序并开启 Rerun 推流（填写笔记本局域网 IP）
./REAL/build/real_aim_app \
  --config REAL/configs/robot_calib.yaml \
  --session-tag field_run_01 \
  --rerun-addr 192.168.50.100:9876 \
  --rerun-img-hz 15

# 4) 离线回放任意 .bbx 黑匣子（曲线 + 3D 敌方车体建模）
python3 REAL/tools/viz/rerun_viewer.py \
  --bbx REAL/logs/blackbox/blackbox_field_run_01_xxx.bbx
```
