# REAL 当前执行任务指令（供实现 AI 执行）

> **任务编号**：TASK-021  
> **任务名称**：`REAL/tools/` 目录分类重构与全仓路径引用同步  
> **更新日期**：2026-12-17  
> **前置完成**：TASK-001 ~ TASK-020（8/8 CTest PASS，`verify_sim_closedloop.py` Stage 0/1/2/4 闭环等价性 0.00% 误差）  
> **必读参考**：[CMakeLists.txt](../CMakeLists.txt) ｜ [test_tools_module.cpp](../tests/test_tools_module.cpp) ｜ [verify_sim_closedloop.py](../tools/verify_sim_closedloop.py) ｜ [README.md](../README.md)

---

## 1. 目标与分类方案

目前 `REAL/tools/` 下 16 个源码/脚本文件全部平铺在同一目录，标定工具、串口测试、可视化复盘与 Sim2Real 闭环验证混杂在一起。本次重构按**使用阶段与职责**划分为 4 个清晰子目录：

```text
REAL/tools/
├── calib/                         # 1. 实车标定与上车体检（Step 1~7）
│   ├── calib_camera.cpp           #    相机内参采集 + 棋盘格标定
│   ├── calib_camera_quality.hpp   #    棋盘格帧质量评估（无 GUI 纯算法）
│   ├── calib_camera_quality.cpp
│   ├── calib_imu_encoders.cpp     #    IMU 零偏 / 方向符号 / 编码器零位标定
│   ├── calib_handeye.cpp          #    相机-云台手眼标定（R_pitch_from_camera）
│   ├── calib_handeye_solver.hpp   #    Park-Martin SVD + SO(3) 求解器（无 GUI）
│   ├── calib_handeye_solver.cpp
│   ├── calib_handeye_verify.cpp   #    静态装甲板外参/倾角/测距核验
│   ├── calib_latency.cpp          #    全链路延迟分解与伺服滞后辨识
│   └── calib_preflight_check.cpp  #    上车前一键体检
├── comms/                         # 2. 串口通信联调与故障诊断
│   └── comms_test_tool.cpp        #    串口双向收发测试 + 分层诊断
├── viz/                           # 3. 可视化、调试与黑匣子复盘
│   ├── rerun_viewer.py            #    Rerun 实时/离线 3D 可视化与曲线分析
│   ├── blackbox_inspect.cpp       #    .bbx 黑匣子统计报告与 CSV 导出
│   └── vision_debug_viewer.cpp    #    离线/视频视觉叠加调试窗口
└── sim_verify/                    # 4. Sim2Real 闭环等价性验证
    ├── sim_closedloop_bridge.cpp  #    C++ Policy+SafetyGuard 标准流桥接器
    └── verify_sim_closedloop.py   #    SIM 物理仿真驱动的 C++ vs Python 核验
```

**关键设计原则（最小破坏面）**：
- **C++ 编译产物不变**：所有 C++ 可执行目标名与输出路径保持在 `REAL/build/<target_name>`（如 `./REAL/build/calib_camera`、`./REAL/build/comms_test_tool`、`./REAL/build/blackbox_inspect`、`./REAL/build/sim_closedloop_bridge`），**实车 C++ CLI 命令完全零破坏**。
- **仅两处 Python 脚本路径变更**：
  - `REAL/tools/rerun_viewer.py` → `REAL/tools/viz/rerun_viewer.py`
  - `REAL/tools/verify_sim_closedloop.py` → `REAL/tools/sim_verify/verify_sim_closedloop.py`
- **纯结构整理**：不修改任何算法逻辑、协议格式或命令行参数，只做文件移动与路径/引用同步。

---

## 2. 逐文件修改清单

### Step 1：移动文件（推荐使用 `git mv` 保留历史）

创建 4 个子目录并移动以下 16 个文件，同时删除残留的 `REAL/tools/__pycache__/`：

| 原路径 | 目标路径 |
| --- | --- |
| `REAL/tools/calib_camera.cpp` | `REAL/tools/calib/calib_camera.cpp` |
| `REAL/tools/calib_camera_quality.hpp` | `REAL/tools/calib/calib_camera_quality.hpp` |
| `REAL/tools/calib_camera_quality.cpp` | `REAL/tools/calib/calib_camera_quality.cpp` |
| `REAL/tools/calib_imu_encoders.cpp` | `REAL/tools/calib/calib_imu_encoders.cpp` |
| `REAL/tools/calib_handeye.cpp` | `REAL/tools/calib/calib_handeye.cpp` |
| `REAL/tools/calib_handeye_solver.hpp` | `REAL/tools/calib/calib_handeye_solver.hpp` |
| `REAL/tools/calib_handeye_solver.cpp` | `REAL/tools/calib/calib_handeye_solver.cpp` |
| `REAL/tools/calib_handeye_verify.cpp` | `REAL/tools/calib/calib_handeye_verify.cpp` |
| `REAL/tools/calib_latency.cpp` | `REAL/tools/calib/calib_latency.cpp` |
| `REAL/tools/calib_preflight_check.cpp` | `REAL/tools/calib/calib_preflight_check.cpp` |
| `REAL/tools/comms_test_tool.cpp` | `REAL/tools/comms/comms_test_tool.cpp` |
| `REAL/tools/rerun_viewer.py` | `REAL/tools/viz/rerun_viewer.py` |
| `REAL/tools/blackbox_inspect.cpp` | `REAL/tools/viz/blackbox_inspect.cpp` |
| `REAL/tools/vision_debug_viewer.cpp` | `REAL/tools/viz/vision_debug_viewer.cpp` |
| `REAL/tools/sim_closedloop_bridge.cpp` | `REAL/tools/sim_verify/sim_closedloop_bridge.cpp` |
| `REAL/tools/verify_sim_closedloop.py` | `REAL/tools/sim_verify/verify_sim_closedloop.py` |

> 注：`calib_camera.cpp` / `calib_camera_quality.cpp` 与 `calib_handeye.cpp` / `calib_handeye_solver.cpp` 同在 `tools/calib/` 下，其内部 `#include "calib_camera_quality.hpp"` 和 `#include "calib_handeye_solver.hpp"` 无需修改。

---

### Step 2：修改 `REAL/CMakeLists.txt`

按 4 个子目录更新所有工具可执行目标与 `real_tools_tests` 的源文件路径（约第 285–360 行及第 419 行）：

1. **`tools/calib/` 目标**：
   - `calib_preflight_check` → `tools/calib/calib_preflight_check.cpp`
   - `calib_camera` → `tools/calib/calib_camera.cpp tools/calib/calib_camera_quality.cpp`
   - `calib_imu_encoders` → `tools/calib/calib_imu_encoders.cpp`
   - `calib_handeye_verify` → `tools/calib/calib_handeye_verify.cpp`
   - `calib_latency` → `tools/calib/calib_latency.cpp`
   - `calib_handeye` → `tools/calib/calib_handeye.cpp tools/calib/calib_handeye_solver.cpp`
2. **`tools/comms/` 目标**：
   - `comms_test_tool` → `tools/comms/comms_test_tool.cpp`
3. **`tools/viz/` 目标**：
   - `blackbox_inspect` → `tools/viz/blackbox_inspect.cpp`
   - `vision_debug_viewer` → `tools/viz/vision_debug_viewer.cpp`（建议顺便从文件末尾移到工具区统一归类）
4. **`tools/sim_verify/` 目标**：
   - `sim_closedloop_bridge` → `tools/sim_verify/sim_closedloop_bridge.cpp`
5. **`real_tools_tests` 目标**（第 357–358 行）：
   - 源文件改为：`tests/test_tools_module.cpp tools/calib/calib_camera_quality.cpp tools/calib/calib_handeye_solver.cpp`
   - `target_include_directories(real_tools_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)` 保持不变（并在 Step 3 中将 `test_tools_module.cpp` 的 `#include` 改为带子目录前缀 `"calib/..."`）。

---

### Step 3：修改 `REAL/tests/test_tools_module.cpp`

共 2 处路径引用必须更新：

1. **头文件 include**（第 29–30 行）：
   ```cpp
   #include "calib/calib_camera_quality.hpp"
   #include "calib/calib_handeye_solver.hpp"
   ```
2. **`test_rerun_viewer` 查脚本路径**（第 1285–1290 行）：
   将 4 个候选路径中的 `"tools" / "rerun_viewer.py"` 全部更新为 `"tools" / "viz" / "rerun_viewer.py"`：
   ```cpp
   const std::array<std::filesystem::path, 4> candidates = {
       cfg_path.parent_path().parent_path() / "tools" / "viz" / "rerun_viewer.py",
       cfg_path.parent_path() / "tools" / "viz" / "rerun_viewer.py",
       std::filesystem::path("REAL") / "tools" / "viz" / "rerun_viewer.py",
       std::filesystem::path("tools") / "viz" / "rerun_viewer.py",
   };
   ```

---

### Step 4：修改 `REAL/tools/sim_verify/verify_sim_closedloop.py`

**关键隐藏坑（必须修改）**：第 650 行原先假设脚本位于 `REAL/tools/` 下（上溯 3 层到达仓库根目录）：
```python
# 原代码（挪到 tools/sim_verify/ 后会指到 REAL/ 而不是仓库根目录！）
repo_root = Path(__file__).resolve().parent.parent.parent
```
修改为（上溯 4 层，或按特征目录自动定位仓库根目录，推荐更稳健的写法）：
```python
repo_root = Path(__file__).resolve().parents[3]
```
同时检查文件头部注释/docstring/usage 中如有 `REAL/tools/verify_sim_closedloop.py`，同步更新为 `REAL/tools/sim_verify/verify_sim_closedloop.py`。

---

### Step 5：同步更新文档中的路径引用

| 文档文件 | 需更新内容 |
| --- | --- |
| `REAL/README.md` | 1) 第 56 行目录表说明补充 `tools/{calib,comms,viz,sim_verify}/` 分类；<br>2) 第 384、399、412 行 `REAL/tools/rerun_viewer.py` → `REAL/tools/viz/rerun_viewer.py`；<br>3) 第 440 行 `REAL/tools/verify_sim_closedloop.py` → `REAL/tools/sim_verify/verify_sim_closedloop.py`；<br>4) 第 492、538 行 `sys.path.insert(0, "REAL/tools")` → `sys.path.insert(0, "REAL/tools/viz")` |
| `REAL/docs/CALIBRATION_AND_TOOLS_DESIGN.md` | 工具清单表（第 15–23 行）与第 271 行中的源文件路径全部更新为 `tools/calib/...`、`tools/comms/...`、`tools/viz/...` |
| `REAL/docs/RERUN_VISUALIZATION_DESIGN.md` | 第 26、90、100 行 `REAL/tools/rerun_viewer.py` → `REAL/tools/viz/rerun_viewer.py` |
| `REAL/docs/SYSTEM_ARCHITECTURE.md` | 第 160 行目录树补充 `tools/{calib,comms,viz,sim_verify}/` |

---

## 3. 验收标准与自检命令

实现完成后，按顺序执行以下 4 项验证，**全部通过**即视为验收完成：

1. **目录整洁性检查**：
   ```bash
   find REAL/tools -maxdepth 2 -not -path '*/__pycache__*' | sort
   ```
   确认 `REAL/tools/` 根目录下**不再有任何 `.cpp`/`.hpp`/`.py` 散落文件**，仅包含 `calib/`、`comms/`、`viz/`、`sim_verify/` 4 个子目录。

2. **无遗留旧路径引用检查**：
   ```bash
   grep -rnE "tools/(rerun_viewer|verify_sim_closedloop|calib_|comms_test_tool|blackbox_inspect|vision_debug_viewer|sim_closedloop_bridge)" REAL/ \
     --exclude-dir=build --exclude-dir=__pycache__ --exclude-dir=logs \
     --exclude=PROJECT_STATUS.md --exclude=CURRENT_TASK.md
   ```
   要求输出为空（历史日志 `PROJECT_STATUS.md` 可保留历史记录不强改）。

3. **全量编译 + 8/8 CTest 通过**（零警告）：
   ```bash
   cmake --build REAL/build -j
   LD_LIBRARY_PATH="/home/cocla009/tools/env/opencv_root/usr/lib/x86_64-linux-gnu:/home/cocla009/tools/env/openvino/runtime/lib/intel64:${LD_LIBRARY_PATH:-}" \
     ctest --test-dir REAL/build --output-on-failure
   ```

4. **新路径下 Python 工具冒烟验证**：
   ```bash
   # 验证 verify_sim_closedloop.py 的 repo_root 解析与闭环通信正常（快速 1 episode 100 steps）
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
   LD_LIBRARY_PATH="/home/cocla009/tools/env/opencv_root/usr/lib/x86_64-linux-gnu:/home/cocla009/tools/env/openvino/runtime/lib/intel64:${LD_LIBRARY_PATH:-}" \
     /home/cocla009/miniconda3/envs/airplan_SIM/bin/python -u REAL/tools/sim_verify/verify_sim_closedloop.py \
       --config REAL/configs/robot_calib.yaml \
       --bridge REAL/build/sim_closedloop_bridge \
       --stages 0 --episodes 1 --steps 100
   ```
   要求 Stage A 与 Stage B 均 `[PASS]`，退出码为 `0`。
