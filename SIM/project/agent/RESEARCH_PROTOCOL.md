# RESEARCH_PROTOCOL.md v1.8 — 冻结研究协议（F v8 Major Revision）

> **已归档/暂停（2026-12-12）。当前主线不是本协议。** 主线为 [`ACCURACY_PLAN.md`](ACCURACY_PLAN.md)（精度优先 + Sim2Real）。本协议归档到 `archive/RESEARCH_PROTOCOL_v1.8_2026-12-12.md`；B-1A 未关闭，但不再阻塞当前工程实现。研究性 Confirmation 结论暂不宣称。

版本：v1.8（2026-12-12 19:40 CST）
取代：v1.7（SHA `5845d432…`，保留为历史快照）；v1.6~v1.0 亦保留
状态：**F v8 = Major Revision；B-1A 不关闭；B0 仅可做协议修订与证据整理；B1~B5 冻结**

## 0. v1.8 变更清单（相对 v1.7）

1. **顺序无关**：`decide_primary` 对逐运行差排序后再 bootstrap；`exact_false_support` 对每个多重集排序后再重算。消除 F v8 的“同一批记录重排即可改变 SUPPORTED/INCONCLUSIVE”问题。
2. **校准分布必须与 MMD 对齐**：分布均值必须等于 MMD=5.0；`null_centered` 必须为 true；coverage 必须等于 `1 - 重算误支持`；alpha/false support/lower/coverage 非有限（NaN/Inf）→ INVALID。
3. **枚举预算**：N<=64；多重集数<=100,000；`multisets * n_boot <= 2e8`；超限 → INVALID。
4. **P1 输入修复**：`PowerPlan` 只接受数值类型（拒绝数字字符串）；非法计数在内容摘要之前校验并返回 INVALID；不再抛 TypeError/ValueError。
5. **P0 信任边界仍未关闭**：校准分布/运行产物/usage log/资产 SHA 仍由调用方声明；独立 registry/trust anchor 设计见 §4.6 与 `TRUST_BOUNDARY.md`，尚未实现。
6. **勘误**：F v8 独立复核确认 v1.7 的 P0 成立；本版不把“重算校准”标为来源已核验。

### v1.7 变更（历史）

- 校准由入口 `exact_false_support` 重算；校准/运行/访问摘要绑定；N>=12；数值边界。

## 1. 研究问题（不变）

在预注册的观测、基线、数据角色、指标和预算下：学习型 belief-state 策略能否在 **Confirmation** 数据上，相对冻结的传统基线（WUST 式整车 EKF + JPDA/Viterbi + 固定弹道/火控），在主要终点 macro Hit 上达到至少 **MMD = +5.0 个百分点**？

- 研究假设允许被否定；“RL 替代 EKF 未获支持”是合法结论。
- MMD 是项目选择，不是统计真理；若修改，只在新周期接触 Confirmation 前重新预注册。
- 传统基线必须与学习型方法使用相同的观测输入、动作空间、20 Hz 火控与 100 Hz 控制预算。

## 2. 数据角色与 Confirmation 资格

| 角色 | 用途 | 复用 |
| --- | --- | --- |
| Development | 训练/调试/探索 | 可复用；结论仅探索性 |
| Selection | 模型/超参/工程门禁 | 可复用；计入选择偏差 |
| Confirmation | 最终裁决 | **只用一次** |

Confirmation 必须提前落盘：

- `runs/<confirmation_id>/confirmation_registry.json`：计划 seed、逐运行 provenance、模型/基线 SHA、评估脚本 SHA、功效计划、校准 artifact、登记 common set；
- `runs/<confirmation_id>/heldout_usage.log`：每次访问。

### 2.1 确认资格记录（v1.7）

| 字段 | 要求 |
| --- | --- |
| `confirmation_id` | 非空，与 registry/usage log 一致 |
| `data_role` | 必须为 `confirmation`；其他角色 → INVALID |
| `prospective` | 必须 true；已有评估记录不得回溯登记 |
| `model_sha256` / `baseline_model_sha256` / `eval_code_sha256` | 非空；两臂资产与 provenance 一致 |
| `planned_seeds` | 长度 == 计划运行数；唯一 |
| `run_provenance` | `(run_id, seed)` 唯一；`run_content_sha256` 与 RunCells 一致；`run_artifact_sha256` == 内容摘要；learned/baseline 资产 SHA 等于登记模型/基线；`usage_log_sha256` == 身份摘要 |
| `registry_complete` / `usage_log_complete` / `one_time_access` | 必须 true |
| `used_for_selection` | 必须 false |
| `power_plan` | 见 §4.4；非法 → INVALID |
| `calibration` | 见 §4.4；入口重算；缺失/不一致 → INVALID |
| `registered_common_set` | 与运行计算一致 |

规则：

- 用于修改方案/门禁/超参的 Confirmation 自动降级为 Selection；
- 本周期不得生成替换 Confirmation；
- 污染、registry 缺项、未登记访问、非一次性访问 → INVALID；
- **3 个评估 seed 仅描述性**；`prospective=false`、重复/计划外 seed → INVALID。

### 2.2 独立单位

- 独立评估运行 = 固定模型/评估代码 SHA、不同 seed、完整 16 格；
- 每个 RunCells 给出 run_id、seed、两臂各 16 个合法计数单元；
- 结论只条件于登记模型 SHA；方法层面泛化需独立训练 seed。

## 3. 终点与统计

### 3.1 主要终点

- macro Hit：16 格 `hits_i/shots_i` 的算术平均；
- `shots_i < 50` 预先排除；全部排除 → INVALID；
- 报告 95% CI 及对象。

### 3.1.1 运行级共同集合与主终点（v1.7）

- 每运行两臂各 **16 个唯一单元**；重复/缺失 → INVALID；
- 每格筛选前 `0 <= hits <= shots` 且有限；否则 INVALID；
- 每运行共同集合 = 两臂 `shots_i >= 50` 的交集；所有运行必须相同；
- `registered_common_set` 必须等于计算集合；
- 内容/资产/运行产物/usage log 摘要必须与登记一致；
- 主终点 = 每运行共同集合上的 macro 差，再对运行取平均；CI 由 `paired_bootstrap_v4` 对同一批差生成；
- 共同集合为空 → INVALID；未覆盖 4 个 mode → INCONCLUSIVE；少于 16 格时结论只适用于共同集合；
- 禁止外部点差/CI；禁止看到结果后增删单元。

### 3.2 次要终点与分组

- SpinOnly = mode 1；SpinMove = mode 3；历史 SpinHit = 1+3；
- 组内同一共同集合；空组 N/A；部分覆盖只作描述；
- HPS/SPS/Err/Static 为次要终点；不做“挑一个显著”。

### 3.3 micro/macro

- micro = Σhits/Σshots；macro = 16 格算术平均；macro 由原始计数计算；
- 历史 33 表/528 百分比/1 位小数；舍入值 macro 只作快照级描述。

## 4. 唯一判定规则（v1.7）

### 4.1 INVALID（第一步）

- 资格/registry/usage log/一次性访问/污染/identity 不满足；
- planned seed 数量/唯一性；provenance ID/seed 重复、计划外、与 runs 对不一致；provenance SHA 非法；
- `run_content_sha256`/`run_artifact_sha256` 与 RunCells 不一致；learned/baseline 资产 SHA 不等于登记模型/基线；`usage_log_sha256` 不等于身份摘要；
- 单元重复/缺失、非有限、负数、`hits > shots`；
- `executed > planned`；
- 共同集合为空；registered common set 缺失/不一致；
- 功效计划非法（delta<=MMD、s_d<=0、N<12、n_boot 非整数/越界、alpha/power/MMD 不符、非有限或超上限）；
- 校准缺失/不达标：N/n_boot/seed/alpha/MMD 不一致；重算 false support >0.025；报告值与重算值不一致；coverage/下界/摘要不一致；
- 计算 CI 非有限/倒置/退化/越界；外部 CI/点差/mmd 覆盖。

### 4.2 证据充足性（第二步）

1. 所有运行 common set 相同且覆盖 4 个 mode；
2. `executed == planned`；`<` → INCONCLUSIVE；
3. 至少 12 个独立运行；
4. 功效 `ok()`；
5. 同源 CI 半宽 <= MMD；
6. 无 optional stopping。

- CI 由 `paired_bootstrap_v4` 生成（>=12 运行、>=10,000 次、alpha=0.05、固定 seed）。
- 校准由 `CalibrationRecord.valid(plan)` 重算；artifact 字段/摘要必须一致。
- 登记/访问由 registry 层核验；入口校验记录与 runs 一致性。

### 4.3 SUPPORTED / OPPOSED / INCONCLUSIVE

- SUPPORTED：CI 下界 > MMD（严格）；
- OPPOSED：CI 上界 < MMD（严格）；
- INCONCLUSIVE：CI 包含 MMD 或端点等于 MMD；覆盖不足、交集不同、功效不足、区间过宽、预算截止。

### 4.4 功效与校准（v1.8）

- 分析单位：独立评估运行；逐运行差在裁决前**排序**，bootstrap 与校准枚举均使用排序后的样本，保证输入顺序无关；
- 配对差：每运行共同集合上的 macro 差（pp）；
- `s_d` 来自 Development/Selection；`delta_alt > MMD`；
- power=0.80、alpha=0.05、MMD=5.0、`n_boot` 整数 [10,000, 1,000,000]、运行数 >=12 且 <=64；
- `N_req = ceil( ((z_{1-alpha/2}+z_{power}) * s_d / (delta_alt - MMD))^2 )`，下限 12；
- `power(N) = 1 - Phi( (MMD - delta_alt) * sqrt(N) / s_d + z_{1-alpha/2} )`；
- `delta_alt == MMD` 时 power≈2.5%；
- **CalibrationRecord**：planned N、n_simulations 整数>=10,000（仅元数据）、n_boot/seed/alpha/MMD 与 plan 一致、离散分布 values/probabilities（均值必须等于 MMD）、`null_centered` 必须 true、false support/下界/coverage、artifact SHA；
- 入口调用 `interval_calibration_v2.exact_false_support` 枚举全部多重集，重算 false support；报告值偏差 >1e-6 → INVALID；
- alpha/false support/lower/coverage 非有限（NaN/Inf）→ INVALID；coverage 必须等于 `1 - false_support`；
- 枚举预算：N<=64、多重集<=100,000、`multisets*n_boot<=2e8`；超限 → INVALID；
- **8 次运行反例**：0/6/7 分布下 254 个高样本均 SUPPORTED，下界 12.16%；N<12 计划直接 INVALID；N=12 时精确误支持约 4.38% → INVALID；
- 对称三联分布（4.5/5/5.5）N=12 精确误支持约 2.12% → 可通过校准；
- **顺序反例**：同一批 12 条记录（4.5×1、5×5、5.5×6）重排后，v1.7 曾从 INCONCLUSIVE 变为 SUPPORTED；v1.8 排序后两者一致。

### 4.5 禁止事项

- 禁止把“未显著失败/不差于/不劣于/再加 seed/再改结构/再找简单方法”当作继续条件；
- 禁止本周期修改 MMD、终点、数据角色、Confirmation、门禁、纳入规则、CI、校准或功效计划；
- 条件 Bayes 仅探索性；
- 判定人：独立复核者；修改只对下一周期生效。

## 4.6 信任边界（P0，未关闭）

- 本地 `decide_primary` 只能验证记录内部一致性，并重算“声明分布”的误支持；不能证明该分布是访问前预注册的设计分布，也不能证明 run artifact/usage log/模型资产对应真实文件。
- F v8 的退化分布 `(5,5)` 反例（实际 12 次运行差值 7.5 判 SUPPORTED）属于该信任边界，不是靠再增加本地重算能关闭的。
- 需要独立于提交记录的信任锚：受控 registry、独立保管的预注册清单或独立审计；registry root/校准 artifact/usage log 需哈希链或签名锚定，并在 Confirmation 访问前冻结。
- 设计草案见 `TRUST_BOUNDARY.md`；**未实现、未验证**。在独立锚与实现证据到位前，B-1A 不得关闭。

## 5. 工程门禁 vs 研究裁决

- B2/B3/B4 数值门禁是资源分配门禁，必须事前预注册；
- 工程门禁不构成确认性证据；最终裁决只用 Confirmation + §4；
- B0 只做协议/证据整理；B0 方法比较在 B-1A 关闭且 F v8 通过前暂停。

## 6. B-1A v1.7 审计要求（F v7 Major Revision）

- 五片段：1–700 / 701–811 / 812–1201 / 1202–1701 / 1702–2501；重复 551；`iteration` 非全局主键；`ckpt_01100` 区分 exec3 产出/exec4 读入；
- 历史 61.03/58.58/56.57：seed/run_id/model SHA 未嵌入；统一“另行复测，独立性未验证”；56.57 仅 ONNX；
- 资产 registry 完整 SHA/run_id/segment/独立评估 run_id（缺失 N/A）；
- Demo 逐帧增量、零分母 null、首段 37.27s、归属边界；
- 复算 3.12.16；3.10.12 三份 interpreter 字段变化，metrics 42 个浮点末位差异；
- 历史 33 表/528 百分比/1 位小数；TEST_RESULTS 第 479 行 `3f16b2d9`；
- 测试边界：`test_protocol_rules_v7.log` 覆盖顺序无关/NaN/coverage/均值/工作量/N>=12（48/48）；`test_pipeline_v3.log` 仅全链路回归。

## 7. B-1A 当前门禁

- F v8 Major：B-1A 不关闭；B0 仅协议修订/证据整理；B0 仪表化/方法比较、B-1B、B1~B5 冻结；
- F v9 只复核顺序无关/NaN/coverage/均值/工作量/N>=12/信任边界设计；不重开 Demo/资产；
- **P0 信任边界未实现前，B-1A 不得关闭**；F v9 即使 Accept 也只能进入 B0 协议/证据整理；
- F v9 Major/Reject：按 `F_OUTCOME_RUNBOOK.md` 停止/重做。

## 8. 参考

- Lakens 2017；Dwork et al. 2015；Antos et al. Bayes error；Yang & Koyejo 2020；Agarwal et al. 2021；Cawley & Talbot 2010；DELTA²；UCLA 配对差。
