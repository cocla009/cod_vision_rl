# SIM 协作指南

本目录是仿真项目的工作根目录，范围包括仿真、训练、评估和模型归档。文中项目路径均相对此目录。

## 新会话

1. 先读 [交接](project/agent/HANDOFF.md)，再读 [进度](project/agent/PROGRESS.md)。
2. 根据任务查阅本项目的计划、决策或测试记录。仅在需要回溯时读取 `archive/`，历史快照不代表当前状态。
3. 默认只在本项目内查阅和更新文件。用户明确要求跨项目工作时，分别遵循各目录的指南，分别记录结果。

## 记录约定

| 文件 | 更新时机 |
| --- | --- |
| [HANDOFF.md](project/agent/HANDOFF.md) | 阶段结束时记录断点、未解决事项和后续工作 |
| [PROGRESS.md](project/agent/PROGRESS.md) | 里程碑完成或阻塞状态变化时更新 |
| [TASK_PLAN.md](project/agent/TASK_PLAN.md) | 阶段、范围或验收条件变化时更新 |
| [DECISIONS.md](project/agent/DECISIONS.md) | 追加重要决策和依据 |
| [TEST_RESULTS.md](project/agent/TEST_RESULTS.md) | 记录实际执行的验证、环境、结果和未验证项 |

保留已有工程约束和安全限制。仅记录本项目的进度，不复制其他项目的任务清单。不得覆盖历史归档，未执行的验证不得标为通过。
