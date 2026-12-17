# REAL 视觉识别与位姿解算模块设计文档

> **版本**：v1.0  
> **日期**：2026-12-16  
> **参考架构**：同济大学 SuperPower 战队开源视觉框架 `sp_vision_25`（`tasks/auto_aim/`）  
> **对接模型**：`Model A v4.1-fix`（78 维观测 / 685 维隐状态），配置契约见 [robot_calib.yaml](../configs/robot_calib.yaml)

---

## 1. 模块定位与总体架构

### 1.1 与同济 `sp_vision_25` 的异同

在同济 `sp_vision_25` 的标准自瞄链路中，视觉后端负责“识别 → PnP → 整车 EKF 跟踪 → 弹道/选板规划 → 开火决策”。  
在我们的 `REAL` 架构中，**RL 策略（ONNX `v4.1-fix`）已经内置了曝光对齐、四阶矩角速度、Kalata 卡尔曼先验、4 板物理弹道解算与 $P(\text{hit})$ 火控**，因此视觉识别模块只保留并精化前端，**不引入 EKF 跟踪器**，而是向 100 Hz 策略线程输出**同一锁定敌方 ID 的 Top-3 正面装甲板原始几何观测**。

```mermaid
flowchart LR
    CAM["海康 MV-CS016-10UC\n全局快门采集 + exposure_ts"] --> DET["双后端检测\n主: OpenVINO YOLO 4-KP\n备: 传统灯条 + CNN 分类"]
    DET --> REFINE["可选: 传统灯条亚像素精修\n+ 去畸变"]
    REFINE --> EXTRAP["Sim2Real 对齐 #1\n灯条4点 -> 全装甲板 corners_norm"]
    REFINE --> PNP["Sim2Real 对齐 #2\nSOLVEPNP_IPPE + 外参旋至 body\n+ 15° 倾角水平投影 + rot6d"]
    EXTRAP --> SEL["Sim2Real 对齐 #3\n敌色过滤 -> 多目标 ID 锁定\n-> 同 ID Top-3 cos_inc 降序"]
    PNP --> SEL
    SEL --> LATCH["最新帧锁存槽 (Mutex / TripleBuffer)\n带 frame_seq & exposure_ts"]
    LATCH -. "非阻塞读取 (100 Hz)" .-> RL["RL 策略线程\n拼装 78 维 obs -> ONNX"]
```

### 1.2 核心设计原则

1. **严格解耦线程**：相机采集 + 识别 + PnP 运行在独立视觉线程（50–120+ Hz 自由运行）；100 Hz 控制线程**永不阻塞等待视觉**，每拍只读取最新锁存的 `VisionPacket`，通过 `frame_seq` 变化判定 `obs[54] is_new_frame`，通过 `now - exposure_ts` 计算 `obs[55] vision_age_norm`。
2. **契约零偏差**：输出的所有坐标系、角点顺序、尺度与符号必须 100% 对齐 `SIM/sim/virtual_vision.py` 与 [robot_calib.yaml](../configs/robot_calib.yaml)。
3. **双后端可切换**：借鉴 `sp_vision_25`，主用 OpenVINO YOLO 四关键点检测（抗复杂光照/运动模糊强），保留传统灯条 + 轻量 CNN 分类器作为调试/兜底后端，并支持用传统灯条对 YOLO 粗角点做亚像素精修。

---

## 2. 推荐目录结构（参考 `sp_vision_25`）

```text
REAL/
├── configs/
│   └── robot_calib.yaml            # 统一标定与运行配置（本模块只读消费）
├── docs/
│   └── VISION_MODULE_DESIGN.md     # 本文档
├── model/
│   ├── v4_model_a_v41_fix/         # RL 策略模型
│   └── vision/                     # [新增] 直接复用同济 sp_vision_25/assets/ 预训练模型
│       ├── yolov5.xml / .bin       # 主后端选项 A：OpenVINO IR 四关键点 YOLOv5
│       ├── yolo11.xml / .bin       # 主后端选项 B：OpenVINO IR 四关键点 YOLO11 (或 yolov8)
│       └── tiny_resnet.onnx        # 备后端：传统灯条数字分类器（sp_vision_25 默认）
└── src/
    └── vision/                     # [本模块范围]
        ├── types.hpp               # Color, ArmorName, Lightbar, Armor, PlateObs18, VisionPacket
        ├── camera_driver.hpp/.cpp  # 海康 MVS SDK 封装 + 单调时钟曝光时间戳
        ├── yolo_detector.hpp/.cpp  # 主后端：OpenVINO YOLO 4关键点检测（参考 sp_vision_25 YOLO）
        ├── traditional_detector.hpp/.cpp  # 备后端/精修：灯条提取与配对（参考 sp_vision_25 Detector）
        ├── classifier.hpp/.cpp     # 备后端：数字 ROI 轻量分类器（参考 sp_vision_25 Classifier）
        ├── armor_solver.hpp/.cpp   # 去畸变、灯条->全板外推、IPPE PnP、15°倾角消除、rot6d
        ├── target_selector.hpp/.cpp# 敌色过滤、多目标 ID 锁定（防抖）、同 ID Top-3 cos_inc 排序
        └── vision_pipeline.hpp/.cpp# 独立线程调度 + 最新帧锁存槽（对外唯一接口）
```

---

## 3. 核心数据结构设计（`types.hpp`）

参考 `sp_vision_25` 的 `armor.hpp` 精简而来，删去 EKF 专用字段，增加 RL 契约输出结构：

### 3.1 基础枚举与中间检测结构

```cpp
enum class Color : uint8_t { RED = 0, BLUE = 1, EXTINGUISH = 2, PURPLE = 3 };
enum class ArmorType : uint8_t { SMALL = 0, BIG = 1 };

enum class ArmorName : uint8_t {
  ONE = 1, TWO = 2, THREE = 3, FOUR = 4, FIVE = 5,
  SENTRY = 7, OUTPOST = 8, BASE = 9, NOT_ARMOR = 0
};

struct Lightbar {
  Color color;
  cv::Point2f center, top, bottom;
  float length, width, ratio;      // ratio = length / width
  float tilt_angle_rad;            // 与图像竖直方向夹角
  cv::RotatedRect rect;
};

struct Armor {
  Color color;
  ArmorType type;
  ArmorName name;
  float confidence;

  // 4 个【灯条】角点，严格顺时针：0=TL(左上), 1=TR(右上), 2=BR(右下), 3=BL(左下)
  std::array<cv::Point2f, 4> lightbar_pts_px;

  // 由 ArmorSolver 填充（pitch_link body 系：+X前, +Y左, +Z上）
  std::array<float, 8> corners_norm;  // 全装甲板去畸变归一化角点 [nx0,ny0,...,nx3,ny3]
  Eigen::Vector3f p_body_m;           // 相对相机光心、pitch_link 轴向 (已做 cam_off 差值补偿)
  Eigen::Vector3f n_body;             // 水平投影后的外法向量（单位向量，朝向相机时 x < 0）
  Eigen::Vector3f t_body;             // 水平切向量 normalize(cross(up_body, n_body))
  float cos_inc;                      // <-unit(p_body), n_body>，正对接近 1.0
  float center_dist_sq_px;            // 到图像主点距离平方（仅作 cos_inc tie-break）
  bool pnp_valid = false;
};
```

### 3.2 对外输出结构（对接 100 Hz RL 策略线程）

```cpp
// 单块装甲板 18 维观测，精确对应 obs[0:18] / [18:36] / [36:54]
struct PlateObs18 {
  std::array<float, 8> corners_norm{};  // [0:8]   全板归一化角点 (TL,TR,BR,BL)
  std::array<float, 3> pnp_pos_norm{};  // [8:11]  p_body_m / 8.0
  std::array<float, 6> pnp_rot6d{};     // [11:17] [n_body(3), t_body(3)]
  float valid = 0.0f;                   // [17]    1.0=有效, 0.0=整槽全零
};

struct VisionPacket {
  uint64_t frame_seq = 0;               // 严格单调递增帧号（策略线程用于判定 is_new_frame）
  int64_t exposure_ts_ns = 0;           // steady_clock 曝光中心时间戳 (ns)

  std::array<PlateObs18, 3> plates{};   // Top-3 同 ID 可见板，按 cos_inc 降序
  float armor_size = 0.0f;              // obs[56]: 0.0=小板, 1.0=大板
  std::array<float, 3> cls_onehot{};    // obs[57:60]: [infantry, sentry, hero]

  ArmorName locked_id = ArmorName::NOT_ARMOR;
  uint64_t target_epoch = 0;            // 锁定 ID 发生切换时单调自增（策略线程对比 epoch 重置 h_in，防漏脉冲）
  bool has_valid_target = false;        // plates[0].valid > 0.5
};
```

### 3.3 对外 C++ 类接口契约（`vision_pipeline.hpp`）

实现层必须暴露以下最小稳定接口，既支持实车异步采集线程，也支持离线图片/视频同步单测：

```cpp
class VisionPipeline {
public:
  explicit VisionPipeline(const std::string& calib_yaml_path);
  ~VisionPipeline();

  // 实车异步线程生命周期（仅在 ENABLE_HIK_CAMERA=ON 时启动真实相机采集）
  bool start();
  void stop();

  // 供 100 Hz 策略线程调用：注入最新 IMU 单位重力向量 g_body（用于 15° 倾角水平投影）
  // 离线单测未注入时默认 g_body = {0.0f, 0.0f, -1.0f}
  void update_g_body(const Eigen::Vector3f& g_body);

  // 供裁判系统/策略线程动态更新敌方颜色（当 enemy_color == "auto_from_referee"）
  void set_enemy_color(Color enemy_color);

  // 供 100 Hz 策略线程非阻塞读取最新锁存包（永不等待相机/识别）
  VisionPacket get_latest_packet() const;

  // 同步单帧处理入口（离线单测、视频回放、可视化调试统一走此入口）
  VisionPacket process_frame(
      const cv::Mat& bgr,
      int64_t exposure_ts_ns,
      const Eigen::Vector3f& g_body = Eigen::Vector3f(0.0f, 0.0f, -1.0f));
};
```

### 3.4 构建与依赖约定（CMake）

- **C++ 标准**：`C++17`（或 `C++20`，需与后续控制模块一致）。
- **CMake Target**：静态库 `real_vision`（位于 `REAL/src/vision/CMakeLists.txt`，由 `REAL/CMakeLists.txt` 统一引入）。
- **核心依赖**：`OpenCV 4`、`Eigen3`、`yaml-cpp`、`OpenVINO Runtime`。
- **硬件 SDK 条件编译（强制）**：新增 CMake 选项 `option(ENABLE_HIK_CAMERA "Enable Hikrobot MVS SDK" OFF)`。
  - `OFF`（默认）：不链接海康 MVS SDK，`CameraDriver` 提供桩实现或离线视频源，确保任何开发机/CI 均可编译并通过全部单元测试；
  - `ON`：探测并链接海康 `libMvCameraControl.so`，启用实车采集。

---

## 4. 算法流水线详细设计

### 4.1 相机采集与曝光时间戳（`camera_driver`）

- **硬件**：海康 `MV-CS016-10UC` + 6 mm 镜头（`1440×1080`，全局快门）。
- **时钟源**：统一使用 `std::chrono::steady_clock` 单调时钟，严禁使用 `system_clock`。
- **曝光中心时间戳计算**（对应 `robot_calib.yaml` 中 `timing.vision`）：
  - `exposure_center`（推荐）：若使用硬件触发或海康设备时间戳与主机单调时钟已完成偏移对齐，直接输出 `exposure_ts_ns = hw_exposure_start_ns + exposure_time_ns / 2`；
  - `capture_start`（回退）：若仅在 SDK 回调取帧时刻打标，记 `exposure_ts_ns = callback_ts_ns - fallback_exposure_half_ms * 1e6`；
  - `host_recv`（兜底）：由策略线程按 `fallback_total_delay_ms` 估算。
  - **红线**：`exposure_ts_ns` 一旦代表曝光中心，策略线程只算 `vision_age_s = (now_ns - exposure_ts_ns) * 1e-9 + vision_age_bias_ms * 1e-3`，绝不再叠加 `fallback_*_ms`。

### 4.2 双后端识别与模型选型（直接复用同济 `sp_vision_25` 模型）

#### 4.2.1 识别模型选型（直接采用 `sp_vision_25/assets/` 预训练权重）

本模块**不重新训练视觉识别模型**，直接复用同济 `sp_vision_25` 仓库 `assets/` 目录下的开源预训练权重，放入 `REAL/model/vision/`，并通过配置项 `yolo_name`（`yolov5` / `yolov8` / `yolo11`）无缝切换：

| 角色 | 复用模型（源自 `sp_vision_25/assets/`） | 格式 / 推理引擎 | 输入与输出说明 | 适用场景 |
| --- | --- | --- | --- | --- |
| **主后端（推荐）** | `yolov5.xml` + `yolov5.bin` | OpenVINO IR (FP16) | `640×640` Letterbox RGB/BGR → 4 灯条关键点 + 置信度 + 颜色 + 装甲板类别 | CPU / 核显推理成熟稳定，实车延迟低 |
| **主后端（可选）** | `yolo11.xml` + `yolo11.bin`（或 `yolov8.xml/.bin`） | OpenVINO IR (FP16) | `640×640` 无 Anchor → 4 灯条关键点 + 颜色/类别（按 `sp_vision_25` 对应 `yolo11.cpp`/`yolov8.cpp` 解析） | 新架构精度更高，适合算力充裕平台 |
| **备后端（分类器）** | `tiny_resnet.onnx`（备选 `lenet.onnx`） | ONNX (OpenVINO / OpenCV DNN) | 传统灯条配对透视变换后的装甲板数字 ROI → `ArmorName` + `confidence` | 无 YOLO 或现场光照调试兜底 |

> **接入核对要求**：从 `sp_vision_25` 拷贝模型文件后，解码层（输出张量维度、颜色/类别索引表、ROI 归一化与输入尺寸）须**逐项对照 `sp_vision_25` 对应版本的 `yolov5.cpp` / `yolo11.cpp` / `classifier.cpp` 源码**，切勿假设不同版本权重类别索引一致。解码为本模块统一的 `(Color, ArmorName, ArmorType)` 后，再经 `robot_calib.yaml` 中的 `armor_geometry.id_to_target_class` 映射为 RL 所需的 `obs[56]`（`armor_size`）与 `obs[57:60]`（`cls_onehot`）。

#### 4.2.2 主后端：`YoloDetector`（OpenVINO 4 关键点检测）
- **输入**：`BGR` 图像经 Letterbox 缩放至 `640×640`（保持纵横比并记录 `scale, pad_x, pad_y`）。
- **推理**：OpenVINO `CPU`（或 Intel 核显 `GPU`）加载 `REAL/model/vision/{yolov5|yolov8|yolo11}.xml`，支持同步或双请求异步推理。
- **后处理**：
  1. 置信度阈值过滤 + NMS（与 `sp_vision_25` 对应后处理保持一致）；
  2. 关键点反算回原图 `1440×1080` 坐标，并强制按 **顺时针 `TL, TR, BR, BL`** 排序（以左右中点区分左右灯条，各自按 `y` 小为上、大为下）；
  3. 依据 `ArmorName` 判定 `ArmorType`：`ONE`（英雄）强制 `BIG`，其余按外接宽高比与阈值兜底判定（如 `ratio > 3.2` 判 `BIG`，否则 `SMALL`）；
  4. **可选传统角点精修（`use_traditional_refine`）**：借鉴 `sp_vision_25`，在 YOLO 预测的左右灯条邻域裁剪小 ROI，用亮度阈值 + 最小外接矩形/PCA 拟合灯条主轴端点，替换粗角点（若精修失败则回退 YOLO 原角点）。

#### 4.2.3 备后端：`TraditionalDetector` + `Classifier`（调试/兜底）
- 沿用 `sp_vision_25` 经典流程：
  1. 灰度阈值分割 → `findContours` → `minAreaRect` → 筛选 `Lightbar`（长宽比、倾斜角、红蓝通道均值差判色）；
  2. 两两配对筛选 `Armor`（两灯条长度比 `side_ratio`、角度差、中心距宽高比 `ratio`、两灯条之间无第三灯条遮挡）；
  3. 透视变换提取装甲板数字 ROI（`pattern`）→ `tiny_resnet.onnx` 分类器输出 `ArmorName` 与 `confidence`，过滤 `NOT_ARMOR`。

### 4.3 Sim2Real 对齐 #1：去畸变与灯条四点 → 全装甲板 `corners_norm` 外推

> **这是实机最容易被忽略的分布偏移点！**  
> 仿真 `SIM/sim/virtual_vision.py` 输出的 `corners_norm` 是**全装甲板**（小板 `135×125 mm`、大板 `230×127 mm`）的 4 个角点，而 RM 视觉检测器识别的 4 个角点是**灯条上下端点**（高 `55 mm`）。如果直接把灯条角点送进模型，`corners_norm` 的纵向跨度只有仿真的 `44%`！

**处理流程（在 `ArmorSolver` 中执行，强制“单次去畸变 + PnP/外推严格分离”）**：
1. 对检测到的 4 个灯条像素点 `lightbar_pts_px`（顺序 `TL, TR, BR, BL`）调用一次 `cv::undistortPoints(pts_px, pts_norm, K, dist)`（当 `undistort_before_obs == false` 时直接用 `(u - cx)/fx, (v - cy)/fy`），得到**去畸变后的归一化灯条角点** `p_tl, p_tr, p_br, p_bl`（OpenCV 约定 `+x` 向右、`+y` 向下）。
   - **防呆红线 #1（严禁重复去畸变）**：后续 `cv::solvePnPGeneric` 直接输入上述 `pts_norm` 并传 `K = cv::Mat::eye(3, 3, CV_64F)`、`dist = cv::Mat()`，确保全链路仅去畸变一次。
   - **防呆红线 #2（PnP 与外推严格分离）**：`solvePnPGeneric` **必须使用未外推的灯条 4 点 `pts_norm`** 配 `lightbar_height = 0.055 m`；下方外推得到的全装甲板 4 点 `p'_tl..p'_bl` **只写入 `corners_norm`**，绝不可送入 PnP（否则深度缩水 ~2.3 倍）。
2. 当 `camera.extrapolate_lightbar_to_full_armor == true` 时，沿左右两条灯条方向独立做中心对称外推：
   - 放大倍数 $s = H_{\text{full}} / H_{\text{lightbar}}$（小板 $0.125 / 0.055 \approx 2.2727$，大板 $0.127 / 0.055 \approx 2.3091$）；
   - 左灯条中点 $m_L = \frac{1}{2}(p_{tl} + p_{bl})$，半向量 $d_L = \frac{1}{2}(p_{tl} - p_{bl})$：
     $$p'_{tl} = m_L + s \cdot d_L,\quad p'_{bl} = m_L - s \cdot d_L$$
   - 右灯条中点 $m_R = \frac{1}{2}(p_{tr} + p_{br})$，半向量 $d_R = \frac{1}{2}(p_{tr} - p_{br})$：
     $$p'_{tr} = m_R + s \cdot d_R,\quad p'_{br} = m_R - s \cdot d_R$$
3. 按 `[p'_tl.x, p'_tl.y, p'_tr.x, p'_tr.y, p'_br.x, p'_br.y, p'_bl.x, p'_bl.y]` 写入 `PlateObs18::corners_norm`。
   - **退化与 NaN 防护**：若 `||d_L|| < 1e-5` 或 `||d_R|| < 1e-5`、或任意坐标非有限数，直接丢弃该候选装甲板。
   - **优点**：完全在 2D 像平面完成，不依赖 PnP 姿态，不会受大偏角 PnP 翻转污染。

### 4.4 Sim2Real 对齐 #2：`SOLVEPNP_IPPE` 位姿解算、15° 倾角消除与 `pnp_rot6d`

1. **PnP 3D 物体点定义**（必须与输入的 2D 灯条角点严格匹配！）：
   - 设装甲板物体系：`+X` 指向装甲板右侧、`+Y` 指向装甲板上方、`+Z` 沿装甲板**外法线方向**（正对相机时指向相机）。
   - 半宽 $w_h = W / 2$（小板 `0.0675 m`，大板 `0.115 m`），灯条半高 $h_h = H_{\text{lightbar}} / 2 = 0.0275\text{ m}$：
     - `TL`: $(-w_h, +h_h, 0)$
     - `TR`: $(+w_h, +h_h, 0)$
     - `BR`: $(+w_h, -h_h, 0)$
     - `BL`: $(-w_h, -h_h, 0)$
2. **使用 `cv::solvePnPGeneric(..., cv::SOLVEPNP_IPPE)`**：
   - `SOLVEPNP_IPPE` 针对共面 4 点返回 2 组解析解 `(rvec_i, tvec_i)` 及重投影误差 `reproj_err_i`。
   - **选解规则**：优先保留 `tvec.z > 0.20 m` 且在 `pitch_link` 系中满足 `cos_inc > 0`（正面朝向相机）的解；若两组都满足，取重投影误差更小者（若已传入当前 `g_body`，可进一步用“装甲板平面仰角接近标称 15°”打破大偏角双解歧义，思路同 `sp_vision_25` 的重投影/姿态一致性约束）。
3. **坐标变换至 `pitch_link` body 系**（`+X` 前、`+Y` 左、`+Z` 上）：
   - 读取 `robot_calib.yaml` 的 $R_{\text{pb}} = \text{R\_pitch\_from\_camera}$：
     $$p_{\text{body}} = R_{\text{pb}} \cdot t_{\text{cv}},\qquad n_{\text{raw}} = R_{\text{pb}} \cdot R_{\text{cv,armor}} \cdot [0, 0, 1]^T$$
   - 若 $n_{\text{raw}} \cdot (-p_{\text{body}}) < 0$，说明法向指反，取 $n_{\text{raw}} \leftarrow -n_{\text{raw}}$。
4. **消除实车 15° 装甲板倾角（对齐仿真竖直装甲板假设）**：
   - 仿真 [target_arena.py](../../SIM/sim/target_arena.py#L414) 中所有装甲板法向严格水平（世界系 $n_z = 0$），而实车装甲板通常后仰约 `15°`。
   - 利用当前 IMU 姿态提供的世界竖直向上单位向量 $u_{\text{body}} = -g_{\text{body}}$（可由策略线程共享最新 `g_body` 给 `ArmorSolver`，或按相机曝光时刻近似）：
     $$n_{\text{body}} = \text{normalize}\big(n_{\text{raw}} - (n_{\text{raw}} \cdot u_{\text{body}})\, u_{\text{body}}\big)$$
     $$t_{\text{body}} = \text{normalize}\big(u_{\text{body}} \times n_{\text{body}}\big)$$
   - **符号自检**（正对相机时）：$p_{\text{body}} \approx [+d, 0, 0]$，$u_{\text{body}} \approx [0, 0, +1]$，$n_{\text{body}} \approx [-1, 0, 0]$，$t_{\text{body}} = [0,0,1] \times [-1,0,0] = [0, -1, 0]$（指向图像右侧），与 `SIM/sim/virtual_vision.py` 100% 一致。
5. **`cam_off` 差值预补偿与 `cos_inc` 计算**：
   - 若 `apply_model_cam_off_compensation == true`：
     $$p_{\text{fed}} = p_{\text{body}} + (\text{cam\_off\_true\_m} - \text{baked.cam\_off\_pivot\_m})$$
   - 正面性指标：
     $$\cos\theta_{\text{inc}} = \left\langle -\frac{p_{\text{fed}}}{\|p_{\text{fed}}\|},\; n_{\text{body}} \right\rangle$$
   - 过滤掉含 `NaN/Inf`、`p_fed.x < 0.25 m`、水平投影模长 `< 1e-4` 或 `cos_inc < visibility_cos_inc_min` 的无效解（严禁向 `VisionPacket` 写入非有限数）。
   - 写入 `PlateObs18`：`pnp_pos_norm = p_fed / 8.0`，`pnp_rot6d = [n_body(3), t_body(3)]`，`valid = 1.0`。

### 4.5 Sim2Real 对齐 #3：多目标锁定与同 ID Top-3 排序（`TargetSelector`）

RL 策略内部维护的是**单个敌方刚体**的 4 板状态（GRU + Kalata-KF），因此多目标场景下必须做轻量 ID 锁定：

1. **敌我颜色过滤**：根据 `target_selection.enemy_color`（或裁判系统回传颜色）滤除己方及熄灭/无效装甲板。
2. **按 `ArmorName`（ID）分组**：把当前帧所有通过 PnP 校验的 `Armor` 按 `name` 分桶。
3. **目标锁定与防抖（`lock_hold_ms`）**：
   - 若当前已锁定 ID 在本帧仍可见，继续保持该 ID，刷新 `last_seen_ts`；
   - 若当前锁定 ID 消失但未超过 `lock_hold_ms`（如 `300 ms`），暂不切目标（本帧输出 `valid=0`，让 RL 靠内部 GRU/KF 惯性预测度过短暂遮挡/丢帧）；
   - 若无锁定目标或原目标丢失超时，按 `priority_mode`（`nearest_center` / `nearest_dist` / `class_priority`）选出新 ID，并将 `target_epoch` 单调自增 1（通知策略线程清零 `h_in`）。
4. **同 ID Top-3 排序（严格遵循 ADR-012）**：
   - 对锁定 ID 下的所有可见板，按得分 **升序** 排序：
     $$\text{score}_i = -\cos\theta_{\text{inc},i} + 10^{-8} \cdot \text{center\_dist\_sq\_px}_i$$
   - 取前最多 3 块填入 `plates[0..2]`，不足 3 块的槽位整槽 18 维清零且 `valid = 0.0`。
   - 查 `armor_geometry.id_to_target_class` 填入 `armor_size` 与 `cls_onehot`。

### 4.6 锁存发布与 100 Hz 策略线程对接（`VisionPipeline`）

- 视觉线程每完成一帧，将 `VisionPacket` 写入带 `std::mutex`（或双缓冲）的 `latest_packet_`，并将 `frame_seq` 自增 1；目标切换采用单调递增的 `target_epoch`，策略线程只需对比 `pkt.target_epoch != last_target_epoch` 即可判定切换并重置 `h_in`，避免高频读取漏掉单拍布尔脉冲。
- 100 Hz 策略线程每 10 ms 调用 `get_latest_packet()`：
  - `is_new_frame = (pkt.frame_seq != last_seq) ? 1.0f : 0.0f`；
  - `vision_age_s = (now_ns - pkt.exposure_ts_ns) * 1e-9f + latency_trim.vision_age_bias_ms * 1e-3f`；
  - 若 `vision_age_s * 1000.0f > timing.vision.stale_timeout_ms`，将全部 3 槽清零并按 `safety.watchdog.on_vision_loss` 降级。

---

## 5. 与 `robot_calib.yaml` 的配置映射表

| 模块组件 | 读取的配置路径 | 用途 |
| --- | --- | --- |
| `CameraDriver` | `camera.resolution_px`、`camera.capture.*`、`timing.vision.timestamp_source`、`fallback_*_ms` | 相机分辨率、曝光/增益/触发与曝光时间戳计算 |
| `YoloDetector` / `TraditionalDetector` / `Classifier` | `vision_detector.*` | 识别后端切换、OpenVINO 模型路径/设备、阈值与传统精修 |
| `ArmorSolver` | `camera.intrinsics`、`camera.distortion`、`undistort_before_obs`、`extrapolate_lightbar_to_full_armor` | 去畸变、灯条→全板 `corners_norm` 外推、PnP |
| `ArmorSolver` | `armor_geometry.small_armor_m` / `large_armor_m`、`visibility_cos_inc_min` | PnP 3D 点尺寸与可见性阈值 |
| `ArmorSolver` | `extrinsics.camera_to_pitch_link.*`、`meta.models[active].baked_scalars.cam_off_pivot_m` | 旋至 body 系与 `cam_off` 差值预补偿 |
| `TargetSelector` | `target_selection.*`、`armor_geometry.id_to_target_class` | 敌色过滤、多目标锁定、ID→`obs[56:60]` |
| `VisionPipeline` | `timing.vision.new_frame_max_age_ms`、`stale_timeout_ms` | 龄期监控告警与超时判定 |

---

## 6. 性能预算与验收清单

### 6.1 延迟与帧率目标
- 硬件基准：NUC / 工控机 Intel i5/i7 CPU（OpenVINO）。
- **单帧视觉处理耗时（检测 + PnP）**：目标 **≤ 8–12 ms**（使总视觉龄期 `exposure → host_latch` 稳定落在模型 P1a 最佳区间 **10–40 ms**，且严格 **≤ 50 ms**）。
- **帧率**：≥ 60 Hz（推荐 80–120 Hz，覆盖训练 DR `[50, 120] Hz`）。

### 6.2 单元测试与实车上电前自检项
1. **角点顺序与外推单测**：给一张正对小装甲板标定图，验证 `corners_norm` 满足 `TL.x < TR.x`、`TL.y < BL.y`，且外推后的垂直跨度与理论 `0.125 / d` 误差 `< 3%`。
2. **PnP 坐标与符号单测**：目标置于相机正前方 `d = 2.0 m`（居中、正对），验证 `p_body_m ≈ [+2.0, 0.0, 0.0]`、`n_body ≈ [-1, 0, 0]`、`t_body ≈ [0, -1, 0]`、`cos_inc > 0.98`；目标左移 `0.5 m` 时 `p_body_m.y > 0`，上移 `0.3 m` 时 `p_body_m.z > 0`。
3. **15° 倾角消除单测**：实车真实装甲板正对静态拍摄，验证水平投影后 `|dot(n_body, up_body)| < 1e-4`。
4. **双板同 ID 排序单测**：装甲车旋转 `45°` 同时露出两块板，验证 `plates[0].cos_inc >= plates[1].cos_inc`，且 `plates[2]` 整槽 18 维严格全零。
5. **时间戳与延迟实测**：打印 `vision_age_s` 分布（P50 / P95 / Max），确认无负值、无单调性回退、新帧 P99 `< 50 ms`。
6. **目标切换脉冲单测**：视野内从 3 号步兵切到 1 号英雄时，验证 `target_epoch` 递增、`armor_size` 从 `0.0` 变为 `1.0`、`cls_onehot` 从 `[1,0,0]` 变为 `[0,0,1]`。
7. **退化与异常输入单测**：输入全黑图、退化重合角点、含 `NaN` 的异常点，验证不崩溃且所有输出字段有限、`valid == 0`。

### 6.3 交付清单（Definition of Done，供实现者核对）
1. `REAL/CMakeLists.txt` 与 `REAL/src/vision/` 全套源码，在 `ENABLE_HIK_CAMERA=OFF` 下零警告编译出 `real_vision`。
2. `REAL/tests/test_vision_module.cpp`（不依赖海康硬件），自动化运行并通过上述 7 项单元测试。
3. 离线可视化调试工具（如 `REAL/tools/viz/vision_debug_viewer.cpp`）：支持输入本地图片或视频，叠加绘制灯条 4 点、外推全板框、`p_body` 坐标、`cos_inc` 与 Top-3 槽位编号，便于人工肉眼复核。
4. **防猜测红线**：在拿到实际拷贝自 `sp_vision_25` 的模型权重及对应解码表前，**禁止猜测类别索引**；须在代码中明确标出 `sp_vision_25` 版本来源或抽成可配置映射表，待权重落盘后逐项核验。
