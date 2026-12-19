# REAL 协作指南

本目录是 `RL_aim` 实机部署工程（C++17 / 上位机部署、标定工具、黑匣子与 Rerun 调试、下位机协议对接）的工作根目录，与 `SIM/` 仿真训练目录严格分离。文中项目路径均相对 `REAL/` 目录。

## 新会话必读顺序

1. 先读 [交接文档](project/agent/HANDOFF.md)，再读 [进度总览](project/agent/PROGRESS.md)。
2. 按任务需要查阅 [任务计划](project/agent/TASK_PLAN.md)、[架构决策](project/agent/DECISIONS.md) 和 [测试记录](project/agent/TEST_RESULTS.md)。
3. 人类阅读文档统一位于 [docs/](docs/)（严格精简为 6 份编号文档，见下文）。
4. 默认只在本目录内查阅与更新文档；若任务涉及跨项目改动（如 `SIM/` 导出脚本或 Real2Sim 底座），须分别遵循 `REAL/AGENTS.md` 与 `SIM/AGENTS.md`，各自记录结果，不得混写。

## `project/agent/` 记录约定（AI 交接专用）

| 文件 | 更新时机 |
| --- | --- |
| [project/agent/HANDOFF.md](project/agent/HANDOFF.md) | 每次阶段结束时更新断点、阻塞项与下一步入口 |
| [project/agent/PROGRESS.md](project/agent/PROGRESS.md) | 模块状态、里程碑或实车标定/联调状态变化时更新 |
| [project/agent/TASK_PLAN.md](project/agent/TASK_PLAN.md) | 任务范围、阶段或验收口径变化时更新 |
| [project/agent/DECISIONS.md](project/agent/DECISIONS.md) | 拍板重要工程/安全/协议决策（ADR）时追加 |
| [project/agent/TEST_RESULTS.md](project/agent/TEST_RESULTS.md) | 每次实际执行编译、单测、仿真校验或实车测试后记录（未执行不得标为 PASS） |

## `docs/` 人类文档约定（保持 6 份，不随意增殖）

| 文件 | 用途 |
| --- | --- |
| [docs/01_OVERALL_PLAN.md](docs/01_OVERALL_PLAN.md) | 整体项目方案 |
| [docs/02_MODULES_OVERVIEW.md](docs/02_MODULES_OVERVIEW.md) | 所有模块汇总 |
| [docs/03_DEV_WORKFLOW.md](docs/03_DEV_WORKFLOW.md) | 整个项目开发流程 |
| [docs/04_MY_FIELD_TODO.md](docs/04_MY_FIELD_TODO.md) | 目前需要人工实操的事情（标定/辨识/实测） |
| [docs/05_MCU_SYNC_SPEC.md](docs/05_MCU_SYNC_SPEC.md) | 需要同步给下位机（电控/下位机 AI）的总规格 |
| [docs/06_AI_NEXT_TASKS.md](docs/06_AI_NEXT_TASKS.md) | 交给下一个 AI 执行的任务清单 |

## 工程红线

- **模块依赖红线**：`vision` / `comms` / `policy` / `control` / `telemetry` 彼此零 `#include`、零互链，仅单向依赖 `real_common`。
- **轻量公共层**：`src/common/` 禁止依赖 OpenCV、OpenVINO、ONNXRuntime 或海康 MVS SDK。
- **单调时钟红线**：`src/` 与 `tools/` 严禁使用 `std::chrono::system_clock`，统一使用 `steady_clock`。
- **安全与配置红线**：严禁放宽 Pitch 物理限位，严禁突破 20 Hz 发弹硬锁；模型图内标量变更必须同步 `configs/robot_calib.yaml`。
- **验证诚实原则**：未亲自执行的测试或实车验证，一律不得标注为 `PASS`。
