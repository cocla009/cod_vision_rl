# 03. 整个项目开发流程（从仿真到实车闭环）

> 更新日期：2026-12-19

## 1. 总体阶段路线

```mermaid
flowchart LR
    S1["Stage 1 (已完成)\nSIM 仿真训练\nModel A v4.1-fix"] --> S2["Stage 2 (已完成)\nREAL C++ 部署栈\n+ 标定/辨识/可视化工具"]
    S2 --> S3["Stage 3 (已完成)\n安全链/协议v2/短时盲跟\n+ Real2Sim 底座"]
    S3 --> S4["Stage 4 (当前进行中)\n实车标定与系统辨识\n+ 下位机控制修复与协议 v2"]
    S4 --> S5["Stage 5 (待执行)\n按实测残余滞后重导 ONNX\n+ Real2Sim 闭环验证"]
    S5 --> S6["Stage 6 (待执行)\n按需分阶段 DAgger 微调\n+ 靶场实弹配对验收"]
```

## 2. 分阶段里程碑与当前所处位置

| 阶段 | 核心产出 | 当前状态 |
| --- | --- | --- |
| **Stage 1：仿真训练（`SIM/`）** | 确立 `v3.3` 基线，完训 `Model A v4.1-fix`（3-Seed 真实 35 ms 闭环 Demo `90.6%`） | **已完成** |
| **Stage 2：实机部署工程（`REAL/`）** | 6 大核心 C++ 模块、100 Hz 主程序、标定工具集、Rerun 3D 调试、C++ vs SIM 闭环等价验证 | **已完成**（`ctest` 8/8 PASS） |
| **Stage 3：实车前加固与底座（TASK-022~029）** | 安全链漏洞清零、Pitch 限位修正、Rerun 无阻塞、协议 v2 兼容层、1 kHz IMU 队列、分轴重导 CLI、有界盲跟、Real2Sim 1 ms 子步与 1 kHz 频域诊断 | **已完成**（离线全通过） |
| **Stage 4：实车测量 + 下位机联调** | 裸机 `gimbal_sysid` 基线 → 下位机静摩擦/速度环/协议 v2 落地 → 速度 FF 复测残余滞后 + 240 fps 出膛延迟/弹速/落点实测 | **当前阶段**（见 `04` 与 `05`） |
| **Stage 5：ONNX 重导与 Real2Sim 对齐** | 用实测最终残余滞后重导分轴 `ff_yaw / ff_pitch` ONNX（含 `--export-aux`），回填真实 plant 跑 `eval_real2sim_diag.py` | **待 Stage 4 数据回传**（见 `06`） |
| **Stage 6：按需微调与实弹验收** | 仅当出膛延迟或弹速显著偏离训练域时做分阶段 DAgger 微调（火控头 → 残差头）；静止/小陀螺靶实弹配对验收 | **待 Stage 5 完成** |

## 3. 日常开发与迭代规范

### 3.1 代码修改 → 验证闭环
1. **改 C++ 代码后**必须重新编译并跑全套单测：
   ```bash
   cmake --build REAL/build -j"$(nproc)"
   ctest --test-dir REAL/build --output-on-failure
   ```
2. **改 ONNX 模型或图内常量后**，必须通过 `SIM/train/export_v3_onnx_cli.py` 导出（自动做 10 步 PyTorch vs ONNX parity 校验），同步更新 `REAL/configs/robot_calib.yaml` 的 `baked_scalars`，并跑 `REAL/tools/sim_verify/verify_sim_closedloop.py` 核对 C++ 闭环等价性。
3. **改 Real2Sim / 仿真配置后**，必须运行 `SIM/tests/test_real2sim_foundation.py` 与 `SIM/verify/eval_real2sim_diag.py`。

### 3.2 Real2Sim 调优决策边界（避免盲目重训）

| 问题类型 | 正确做法 | 是否需要重训 |
| --- | --- | --- |
| 通信、安全护栏、限位、视觉 PnP、下位机静摩擦/速度环 | 纯上位机或下位机代码修改 | **不需要** |
| Yaw/Pitch 残余滞后不对称、慢旋选板迟滞/前瞻、导出速度前馈 | 冻结权重用 `export_v3_onnx_cli.py` 零重训重导 ONNX | **不需要** |
| `trigger_to_exit_delay_ms` 偏离 `28~42 ms` 或实测弹速长期偏离 `24.5 m/s` 致火控失准 | 先校准；仍失准则在 Real2Sim 上做分阶段 DAgger 监督微调（先火控头、再残差头） | **按需微调** |

### 3.3 AI 交接规范（`REAL` 与 `SIM` 分离）
- `REAL/` 侧交接记录统一维护在 `REAL/project/agent/`（入口见 `REAL/AGENTS.md`）。
- `SIM/` 侧交接记录统一维护在 `SIM/project/agent/`（入口见 `SIM/AGENTS.md`）。
