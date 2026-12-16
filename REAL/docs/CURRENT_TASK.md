# REAL 当前执行任务指令（供实现 AI 执行）

> **任务编号**：TASK-011  
> **任务名称**：新增两阶段相机-云台手眼旋转标定工具 `REAL/tools/calib_handeye.cpp` + 无 GUI 纯数学求解器 `calib_handeye_solver.hpp/.cpp`  
> **更新日期**：2026-12-16  
> **前置完成**：TASK-001 ~ TASK-010（8/8 CTest PASS）  
> **必读参考**：[CALIBRATION_AND_TOOLS_DESIGN.md §3.8](CALIBRATION_AND_TOOLS_DESIGN.md#38-calib_handeye相机-云台手眼旋转标定工具r_pitch_from_camera) ｜ [REAL/README.md Step 4](../README.md) ｜ [calib_camera.cpp](../tools/calib_camera.cpp) ｜ [robot_calib.yaml](../configs/robot_calib.yaml)

---

## 1. 任务目标与工程红线

在完成相机内参标定（Step 1）与 IMU 零偏/符号核验（Step 3）后，通过固定静止棋盘格 + 多角度转动云台同步采集图像与 IMU 四元数，精确求解相机系到 `pitch_link` body 系的 3×3 旋转矩阵 **`R_pitch_from_camera`**，一次性消除支架安装带来的 Roll / Pitch / Yaw 偏角。

**工程红线**：
- **C-01 / C-02**：
  - 业务库 `real_common`、`real_vision`、`real_comms` 保持彼此零交叉依赖（**不修改**任何业务库）；
  - 纯数学求解器 `REAL/tools/calib_handeye_solver.hpp/.cpp` **仅依赖 `Eigen3` 与 C++17 STL**（零 OpenCV / highgui / comms 依赖）；
  - 顶层工具可执行文件 `calib_handeye` 链接 `real_vision`、`real_comms`、`Eigen3::Eigen`、`${OpenCV_LIBS}`；
- **C-04**：严禁 `system_clock`，统一使用 `std::chrono::steady_clock`；
- **C-06**：纯求解器单测与 `--mode calibrate` 端到端离线标定测试均须纳入 `tests/test_tools_module.cpp`，在无相机、无串口环境下 100% 自动化通过。

---

## 2. 具体实现步骤

### Step 1：实现无 GUI 纯数学求解器 `REAL/tools/calib_handeye_solver.hpp/.cpp`
在命名空间 `real_tools` 中实现：
```cpp
struct HandEyeSample {
  Eigen::Matrix3d R_world_from_pitch = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R_cam_from_board = Eigen::Matrix3d::Identity();
};

struct HandEyeResult {
  bool ok = false;
  std::string error_msg;
  Eigen::Matrix3d R_pitch_from_camera = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R_world_from_board_mean = Eigen::Matrix3d::Identity();
  std::vector<double> per_sample_rot_err_deg;
  double rot_rms_deg = 0.0;
  double rot_max_deg = 0.0;
  int used_pairs = 0;
  // 相对名义前视外参 [[0,0,1],[-1,0,0],[0,-1,0]] 的安装偏角 (deg)
  double mount_roll_deg = 0.0;
  double mount_pitch_deg = 0.0;
  double mount_yaw_deg = 0.0;
};

HandEyeResult solve_handeye_rotation(const std::vector<HandEyeSample>& samples,
                                     double min_pair_angle_deg = 3.0);
```
**核心数学公式（请严格核对符号）**：
1. 静止棋盘格在世界系下的姿态恒定：
   $$R_{\text{world}\leftarrow\text{board}} = R_{\text{world}\leftarrow\text{pitch}}^{(i)} \cdot X \cdot R_{\text{cam}\leftarrow\text{board}}^{(i)}, \qquad X = R_{\text{pitch}\leftarrow\text{cam}}$$
2. 对所有满足 $i < j$ 的样本对，构造 $A_{ij} X = X B_{ij}$：
   $$A_{ij} = \Big(R_{\text{world}\leftarrow\text{pitch}}^{(j)}\Big)^T R_{\text{world}\leftarrow\text{pitch}}^{(i)}, \qquad B_{ij} = R_{\text{cam}\leftarrow\text{board}}^{(j)} \Big(R_{\text{cam}\leftarrow\text{board}}^{(i)}\Big)^T$$
   - 利用旋转矩阵对数映射 $\alpha_{ij} = \log(A_{ij}) \in \mathbb{R}^3$、$\beta_{ij} = \log(B_{ij}) \in \mathbb{R}^3$（跳过 $\|\alpha_{ij}\| < \text{min\_pair\_angle}$ 或 $\|\beta_{ij}\| < \text{min\_pair\_angle}$ 的小角度对）；
   - 若样本数 `< 4` 或有效配对数 `< 3`（或 $M$ 奇异值退化，说明旋转激励不足，例如仅绕单轴旋转），返回 `ok = false` 并给出明确中文/英文原因（如 `insufficient rotation excitation across >= 2 axes`）；
   - **Park-Martin 闭式解**：构造 $M = \sum \alpha_{ij} \beta_{ij}^T$，对其做 SVD $M = U \Sigma V^T$，得全局初值：
     $$X_0 = U \operatorname{diag}(1, 1, \det(U V^T)) V^T \in SO(3)$$
3. **Karcher 均值与 SO(3) 残差精修**：
   - 给定 $X$，计算 $W_i = R_{\text{world}\leftarrow\text{pitch}}^{(i)} X R_{\text{cam}\leftarrow\text{board}}^{(i)}$ 及其在 $SO(3)$ 上的 Karcher 均值 $\bar{W}$；
   - 执行最多 10 轮交替更新（仅在 `rot_rms_deg` 严格减小时接受更新）：
     - $e_i = \log(\bar{W}^T W_i)$；
     - $\delta = -\frac{1}{N} \sum_i R_{\text{cam}\leftarrow\text{board}}^{(i)} e_i$；
     - $X_{\text{cand}} = X \exp([\delta]_\times)$（并做一次 SVD 投影确保严格正交 $\det = +1$）；
   - 计算每个样本的残差角 `per_sample_rot_err_deg[i] = ||log(W_bar^T * W_i)|| * 180 / pi` 以及 `rot_rms_deg`、`rot_max_deg`；
4. **相对名义外参的安装偏角分解**：
   - 设名义前视外参 $R_{\text{nom}} = \begin{bmatrix}0&0&1\\-1&0&0\\0&-1&0\end{bmatrix}$，计算 $R_\Delta = R_{\text{pitch}\leftarrow\text{cam}} \cdot R_{\text{nom}}^T$（在 `pitch_link` body 系中的小角度安装偏差），分解为 ZYX 欧拉角 `(yaw_deg, pitch_deg, roll_deg)` 写入 `mount_yaw_deg / mount_pitch_deg / mount_roll_deg`。

### Step 2：实现两阶段工具 `REAL/tools/calib_handeye.cpp`
**命令行参数**：
```bash
calib_handeye [--mode <capture|calibrate>] \
              [--source <hik|v4l2|video>] [--camera-id 0] [--video <path>] \
              --data-dir <dir> --cols 9 --rows 6 --square-mm 25.0 \
              --config <robot_calib.yaml> \
              [--device /dev/ttyACM0] [--baud 921600] \
              [--target-count 15] [--max-gyro-rads 0.05] \
              [--max-rot-rms-deg 1.0]
```
- 默认 `--mode calibrate`。
- **数据格式（`<data-dir>/samples.csv`）**：
  - 表头：`image_file,qw,qx,qy,qz,yaw_imu_rad,pitch_imu_rad,flags`
  - 每行对应一张干净原图（如 `sample_0001.png`）及采集瞬间锁存的 MCU 四元数与标志位；
  - 若 `flags & kFlagQuatValid` 非零且四元数范数 `> 1e-3`，用 `Eigen::Quaterniond(qw, qx, qy, qz).normalized().toRotationMatrix()` 作为 $R_{\text{world}\leftarrow\text{imu}}$，再乘以配置中的 $R_{\text{pitch}\leftarrow\text{imu}}^T$ 得 $R_{\text{world}\leftarrow\text{pitch}}$；否则回退用 `yaw_imu_rad / pitch_imu_rad` 按 `Rz(yaw) * Ry(-pitch)` 构造 $R_{\text{world}\leftarrow\text{pitch}}$。
- **阶段 1：`--mode capture`**（交互采集）：
  - 参考 `calib_camera.cpp` 打开相机源（`hik` 复用 `real_vision::CameraDriver`，`v4l2`/`video` 使用 `cv::VideoCapture`），并打开 `real_comms::SerialTransport` + `StreamParser` 持续读取最新 `McuToHostPayload`（非阻塞读包，记录 `steady_clock` 龄期）；
  - 若 `<data-dir>` 不存在自动创建；若已有 `samples.csv` 自动读取已存数量与姿态用于去重续采；
  - 实时检测棋盘格角点（`findChessboardCorners` + `cornerSubPix`），同时检查：
    1. 棋盘格已检出；
    2. IMU 有效（`imu_valid=1` 且龄期 `< 100 ms`）；
    3. 云台静止（`||gyro_raw|| <= max_gyro_rads`）；
    4. 姿态新颖（相对已存所有样本的最小旋转角差 `>= 5.0°`，首张直接满足）；
  - 在 OpenCV 窗口 HUD（ASCII 文案，风格与 `calib_camera` 一致）实时绘制：角点、`BOARD: OK/NONE`、`IMU: OK/STALE`、`MOTION: STILL/MOVING (gyro=...)`、`NOVELTY: d_ang=... deg`、`[READY - Press S]` / `[WAIT - reason]`、`Saved: k / target`，底部按键提示 `[S] Save  [F] Force  [C] Calibrate  [Q/ESC] Quit`；
  - 按 `S`（满足条件）或 `F`（有图有 IMU 即可）保存干净 `raw_bgr` 为 `sample_XXXX.png` 并追加 `samples.csv`；按 `C`（`>= 8` 张）直接调用 `calibrate` 逻辑输出结果；按 `Q/ESC` 退出并打印离线解算命令提示。
- **阶段 2：`--mode calibrate`**（离线解算）：
  - 从 `robot_calib.yaml` 读取已标定的相机内参 `K`、畸变 `dist` 与 `extrinsics.imu_to_pitch_link.R_pitch_from_imu`；
  - 读取 `<data-dir>/samples.csv`，逐行加载对应图片，检测棋盘格角点并调用 `cv::solvePnP`（使用 `cv::SOLVEPNP_ITERATIVE` 或 `SOLVEPNP_IPPE`）得到 `rvec` → `cv::Rodrigues` → $R_{\text{cam}\leftarrow\text{board}}$，同时计算该帧 PnP 重投影 RMS；
  - 调用 `real_tools::solve_handeye_rotation()` 解算 `R_pitch_from_camera`；
  - 打印每个样本的 `[SAMPLE XX] file=... pnp_rms=... px rot_err=... deg`，打印 `rot_rms_deg`、`rot_max_deg`、`used_pairs`、`mount_delta_deg: roll=... pitch=... yaw=...`，并输出可直接粘贴至 `robot_calib.yaml` 的 YAML 片段：
    ```yaml
    --- robot_calib.yaml extrinsics.camera_to_pitch_link snippet ---
    extrinsics:
      camera_to_pitch_link:
        R_pitch_from_camera:
          - [r00, r01, r02]
          - [r10, r11, r12]
          - [r20, r21, r22]
    ```
  - 若 `rot_rms_deg <= opts.max_rot_rms_deg` 返回退出码 `0`，否则打印 `[WARN]` 并返回退出码 `1`。

### Step 3：更新 `REAL/CMakeLists.txt` 与 `REAL/tests/test_tools_module.cpp`
1. 在 `REAL/CMakeLists.txt` 中：
   - 新增可执行目标 `calib_handeye`（源码 `tools/calib_handeye.cpp` + `tools/calib_handeye_solver.cpp`），链接 `real_vision`、`real_comms`、`Eigen3::Eigen`、`${OpenCV_LIBS}`，开启 `-Wall -Wextra -Wpedantic` 与 `REAL_VISION_WERROR`；
   - 将 `tools/calib_handeye_solver.cpp` 加入 `real_tools_tests` 源码列表，以便直接单测纯求解器。
2. 在 `REAL/tests/test_tools_module.cpp` 中新增 **Test 8（`calib_handeye` 求解器精度 + 端到端离线标定）**：
   - **8.1 纯求解器单测**：构造真值 `R_true = R_delta(roll=+2.5°, pitch=-1.8°, yaw=+3.2°) * R_nom`，生成 15 组覆盖 Yaw `[-30°, +30°]`、Pitch `[-20°, +20°]` 的合成姿态，对观测施加 `0.05°` 小扰动，验证 `solve_handeye_rotation()` 返回 `ok == true`、恢复误差 `< 0.25°`、正交误差 `||R^T R - I||_F < 1e-10`、`det(R) > 0.9999`；
   - **8.2 端到端 CLI 单测**：使用已知内参（如 `fx=fy=900, cx=640, cy=480`，无畸变或小畸变）与已知静止棋盘格位姿、`R_true` 渲染 10 张清晰合成棋盘格 PNG 到临时目录并写出 `samples.csv` 与临时配置 YAML，运行 `./calib_handeye --mode calibrate --data-dir <tmp> --cols 7 --rows 5 --square-mm 25.0 --config <tmp_cfg> --max-rot-rms-deg 1.0`，断言退出码 `0`、stdout 包含 `R_pitch_from_camera:` 且 `rot_rms_deg < 1.0`；测试结束清理临时目录。

---

## 3. 验收标准

1. **红线检查**：
   - `grep -rn "system_clock" REAL/src/ REAL/tools/` 零命中；
   - `calib_handeye_solver.hpp/.cpp` 零 OpenCV / highgui / comms include；
   - 业务库 `real_common` / `real_vision` / `real_comms` 未引入任何跨库依赖。
2. **零警告编译通过**：
   ```bash
   cmake -S REAL -B REAL/build -DENABLE_HIK_CAMERA=OFF -DREAL_VISION_WERROR=ON \
     -DOpenVINO_DIR=/home/cocla009/tools/env/openvino/runtime/cmake
   cmake --build REAL/build -j
   ```
3. **CTest 8/8 全部 PASS**（含 `tools_module` 8/8 通过）：
   ```bash
   LD_LIBRARY_PATH="/home/cocla009/tools/env/opencv_root/usr/lib/x86_64-linux-gnu:/home/cocla009/tools/env/openvino/runtime/lib/intel64:${LD_LIBRARY_PATH:-}" \
     ctest --test-dir REAL/build --output-on-failure -V
   ```
4. 更新 `REAL/docs/PROJECT_STATUS.md`（补充 TASK-011 验证记录）与 `REAL/docs/CALIBRATION_AND_TOOLS_DESIGN.md`（将 `calib_handeye` 状态由 `Planned` 改为 `Verified`），并汇报实测输出。
