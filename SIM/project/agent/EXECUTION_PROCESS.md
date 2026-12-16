# EXECUTION_PROCESS.md — 精度 + Sim2Real 执行流程（Active）

最后更新：2026-12-14（CST）
适用：当前 0–5m 精度工程。**不是 B-1A 审计流程**；重点是快速迭代、可复现、可回滚。当前 v2s2 已锁定，真长训练暂停。

## 1. 原则

1. **一次只改一个变量**：观测、奖励、课程、网络结构、部署参数不要混在一轮。
2. **固定评估**：每轮用同一套 16 工况 + MuJoCo + 实机场景；不换 seed/episodes 来“变好”。
3. **保留 fallback**：1175 永远可回退；新模型不覆盖默认 `actor_policy.onnx`，用实验命名。
4. **先离线、再 MuJoCo、再实机**：不过 G1 不跑 G2，不过 G2 不上实机。
5. **安全红线优先**：20 Hz、Option A、24–25 m/s、合法 Sim2Real；违反即停止。
6. **不做无限调参**：每个假设最多 3 个实验，每个 Phase 有时间盒；到点必须决策。

## 2. 角色

| 角色 | 职责 |
| --- | --- |
| Owner（你） | 定优先级、批准阈值/实机测试、决定 Adopt/Pivot/Stop |
| Executor（agent） | 实现、训练、评估、记录 |
| Evaluator | 固定脚本/固定 checkpoint；不得挑 seed/挑单元 |
| Safety reviewer | 实机前检查限位、射频、急停、日志；可由 Owner 兼任 |

## 3. 单个实验的生命周期

每个实验一个 ID：`EXP-YYYYMMDD-NN`，例如 `EXP-20261213-01`。

1. **Pre-register（10 分钟）**
   - 假设：一句话；
   - 唯一改动：具体到文件/参数；
   - 预期指标：哪个单元/总体提升多少；
   - 成功阈值、停止条件、回滚点。
2. **Baseline（0.5 天）**
   - 确认 `tests/test_pipeline.py` PASS、C++ build PASS；
   - 用固定评估跑当前 fallback，记录 JSON/SHA；
   - 保存代码/配置快照（无 git 时用带时间戳副本）。
3. **Implement（1–3 天）**
   - 只改预注册项；
   - 同步 ONNX/C++/测试；
   - 本地 512 envs smoke，确认无 shape/NaN/性能问题。
4. **Train（云端 L40，1–2 小时/轮）**
   - tmux/nohup，输出 `runs/<exp_id>/`；
   - 记录 config、代码 SHA、训练日志、checkpoint。
5. **Evaluate（0.5 天）**
   - 确定性 16 工况 × 固定 seeds/episodes；
   - MuJoCo 4×4；
   - 记录 macro/micro、SpinOnly/SpinMove、HPS、Err、最差单元。
6. **Decide**
   - **Adopt**：达到 G1 阈值，进入下一阶段；
   - **Iterate**：方向对但未达标，最多再 1–2 次；
   - **Reject**：回滚，记录原因。
7. **Record**
   - 追加 `EXPERIMENTS.md`；
   - 更新 `PROGRESS.md`/`HANDOFF.md`；
   - 模型/JSON/SHA 留在 `runs/<exp_id>/`。

## 4. 门禁（Go / No-Go）

### G0：基线门禁（每个实验前）

- `tests/test_pipeline.py` PASS；
- `cmake --build deploy_cpp/build -j4` PASS；
- fallback 评估可复现，模型 SHA 已记录；
- 代码/配置快照已保存。

### G1：离线门禁（训练后）

**主指标范围：0–5m。** 5.5–8m/8m+ 仅作参考，不作为 go/no-go。

建议默认阈值（可调，但事前写死）：

- 0–5m 总体 macro Hit **+3pp**，或 0–5m 最差单元 **+10pp**；
- 任一 0–5m 单元回退不超过 **3pp**；
- HPS 不下降超过 **0.5**；
- ONNX parity < 1e-4；MaxHz ≤ 20；
- MuJoCo 4×4 的 0–5m 单元同方向改善（20 episodes/cell，总体 +2pp 或不恶化）。

未过 G1 → 不进入实机，Reject/Iterate。

### G2：Sim2Real 干跑门禁

- ONNX + C++ 输出一致（同一输入）；
- 推理/相机/控制延迟已测；
- 实机日志格式、急停、限位、20 Hz 通过；
- 静止/低速场景小范围测试无安全问题。

### G3：实机精度门禁

- 标准化场景（静止/小陀螺/横移/复合/远距/换板/遮挡）逐项打表；
- 对比 1175 fallback、手动瞄准、其他自瞄；
- 目标：实机 Hit/HPS 超过现有基线，且安全门禁全过；
- 未过 G3 不替换默认部署模型。

## 5. 固定评估协议

### 离线

- **0–5m 主评估**：16 工况，每工况 **3 seeds × 3 episodes**（当前 v2s2 标准；早期 3×2 仅历史，不可与 3×3 混比）；5.5–8m/8m+ 另表仅作参考；
- 报告：0–5m macro Hit、micro Hit、SpinOnly、SpinMove、HPS、Err、最差 3 单元；
- 同一实验内不得改 seeds/episodes；跨实验比较必须同协议。

### MuJoCo

- 4×4，20 episodes/工况（当前标准；早期 4/8ep 仅历史）；
- 报告平均 Hit/HPS/Err、最差单元、MaxHz、Pitch 范围。

### 实机

- 每个场景至少 3 次独立运行；
- 记录 Hit/HPS/Err、延迟、限位、急停、异常；
- 不与仿真数字混用；单独表。

## 6. 版本与产物

当前仓库不是 git 仓库，先按以下约定执行：

- 每个实验前：`snapshots/<exp_id>/` 保存 `sim/`、`train/`、`configs/`、`deploy_cpp/` 关键文件；
- 训练输出：`runs/<exp_id>/{best_policy.pt,actor_policy.onnx,train.log,metrics.jsonl}`；
- 评估输出：`runs/<exp_id>/eval_*.json`；
- 不覆盖 `runs/l40s_v7/actor_policy.onnx` 与 `best_policy.pt`；
- 记录：代码 SHA、config SHA、模型 SHA、训练命令、评估命令。

建议尽快 `git init` + baseline commit；在完成前，snapshot 是唯一回滚手段。

## 7. 节奏与时间盒

- 当前无活跃 Phase：v2s2 已锁定，真长训练暂停，P1 实机暂停。
- 若恢复研究：每个假设仍按“Pre-register → Baseline → Implement → Train → Evaluate → Decide”，最多 2 轮；先 Stage5 3×3，再 MuJoCo 20ep。
- 若恢复实机：先 G2 干跑，再按 P1 协议；安全门禁不过不继续。

## 8. 停止 / 回滚规则

- 安全红线违反 → 立即停止；
- 连续 2 个实验同方向未过 G1 → 换杠杆；
- 3 个实验都未过 G1 → 重新评估假设/数据/观测；
- 云端不可用 > 2 天 → 转离线诊断/本地 smoke，不空等；
- 任何 Reject 都回滚到上一个已接受模型（1175 或新的 adopted）。

## 9. 报告模板

```text
EXP-ID:
假设:
唯一改动:
Baseline (模型 SHA / 指标):
预期:
实际:
Decision: Adopt / Iterate / Reject
原因:
下一步:
```

## 10. 当前状态与后续实验规则

- **当前最终方案**：v2s2（Stage5 Hit 56.18%、MuJoCo 20ep 57.44%）；1175 fallback；未部署。
- **当前不做**：不启动 1000–1600 iter 真长训练；不再只训 actor_head；不再试 Top-3 raw / 解析中心 lead / 手工板感知 / Gate4 主方案。
- **若继续提升**：DAgger 重采 + lead head 重训、板相位建模；实验前仍按本文 Pre-register/固定评估/回滚规则。
- **actor 微调若重启**：必须冻结 normalizer/obs_embed/GRU/estimator/lead_head，`evaluate_sequence` 必须与 rollout 一样使用 lead head；先小规模验证 Stage5 + MuJoCo 再扩大。
