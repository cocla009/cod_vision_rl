# EXPERIMENTS.md — 实验索引

流程见 [`EXECUTION_PROCESS.md`](EXECUTION_PROCESS.md)。每个实验一个 `EXP-YYYYMMDD-NN`，记录假设、唯一改动、baseline、结果、决定。

| ID | 状态 | 假设/改动 | Baseline | 结果 | 决定 |
| --- | --- | --- | --- | --- | --- |
| EXP-20261213-01 | **Rejected（提前停止）** | Stage5 目标权重向 Move 倾斜：`[0.20,0.30,0.20,0.30]` | 1175 ONNX | iter 1200: 45.9/31.6/9.1/3.13/64.27；iter 1225: 43.5/29.1/8.5/3.02/60.10；未超 1175 | Reject，转 EXP-002 Top-3 |
| EXP-20261213-02 | **Rejected（raw Top-3）** | Top-3 观测（60→78 维） | 1175 ONNX | 3-seed 总体 +0.38pp、SpinMove +1.53pp；MuJoCo 53.9% vs 54.2%；low-LR 继续退化 | Reject raw Top-3 |
| EXP-20261213-03 | **Stopped（ADR-016 优先级变更）** | Stage5 5.5–8m 采样 +30% | Top-3 iter 1200 | ADR-016：5m 内是硬指标，远距非硬性；EXP-003 方向相反，已停止 | 停止 |
| EXP-20261213-04 | **Done：1175 是 0–5m 基座** | 固定 0.5–5m 评估 1175 vs Top-3；oracle 选板诊断 | 1175 / Top-3 iter1200 | 1175 Hit 49.28%、SpinMove 32.25%、Err 4.34°；Top-3 48.25/29.66/4.71；oracle reorder 46.9%（更差） | 基座回 1175 |
| EXP-20261213-05 | **Rejected（整体未过 G1）** | 0–5m 难例 cell 加权；1175 + LR1e-4 | 1175 | 3-seed：Hit 49.57%（+0.29pp）、SpinOnly 34.93%（+1.29）、SpinMove 30.87%（-1.38）、Err 4.33°；单元互有胜负 | Reject |
| EXP-20261213-06 | **Candidate：α=0.75 插值** | 1175 与 EXP-005 iter1200 权重插值 | 1175 / EXP-005 | 3 seeds × 3 ep：Hit 50.06%（+0.44pp）、SpinOnly 37.24%（+2.50）、SpinMove 31.32%（+0.79）、HPS 9.88、Err 4.02°；MuJoCo 8ep 54.38% vs 54.78% | 候选 |
| EXP-20261213-07 | **Rejected** | estimator-only（只训 estimator head） | soup α=0.75 | LeadErr 未降、Err 5.17°、Hit 50.5%（soup 51.7%）；无效 | Reject |
| EXP-20261213-08 | **Rejected** | 解析 lead（目标中心/相对速度） | soup α=0.75 | 预测状态 Hit 32.8%、真实状态 39.9%，均低于 soup 51.7%；中心瞄准忽略板选择 | Reject |
| EXP-20261213-09 | **Rejected（v1）** | 板感知 lead：可见板 pnp + 估计状态预测板位 | soup α=0.75 | Hit 29.2%、SpinOnly 19.3%、SpinMove 15.5%、Err 7.14°；手工板相位/坐标不可靠 | Reject v1 |
| EXP-20261213-10 | **Candidate：G1 通过；MuJoCo 混合** | 板感知特征 + oracle lead 监督；冻结 actor | soup α=0.75 | 3 seeds × 3 ep：Hit 53.54%（+3.48pp）；MuJoCo 8ep 53.64% vs 1175 54.78%，动态单元改善、静态回退 | Iterate（门控） |
| EXP-20261213-11 | **主候选（实机验证）** | 仅目标旋转时用 lead head，否则 estimator lead | lead head | 0–5m 3×3 Hit 51.22%；MuJoCo 20ep **55.76% vs 1175 54.84%（+0.92pp，配对 t=1.21，不显著；10/16 单元改善）** | Gate4 主候选 |
| EXP-20261213-12 | **备选（实机抗抖）** | 3–5 rad/s 线性混合 | Gate4 | seed1234 3ep：Hit 50.4%、SpinMove 32.8%、Err 4.73°；低于硬 Gate4 | 备选 |
| EXP-20261213-13 | **LOCKED：v2s2** | 残差 lead head + 真实 Top-3 + 输入噪声 + Huber + 静态惩罚 + 0.2–0.8 静态残差衰减 | lead head v1 | Stage5 3×3：Hit **56.20%**、SpinOnly 43.33%、SpinMove 35.33%、HPS 11.10、Err **3.77°**；MuJoCo 20ep **57.44%** vs 1175 54.84%，静态全部在 1.5pp 内 | 锁定 |
| EXP-20261213-14 | **Stopped（设计缺陷）** | actor 低 LR，但 backbone 未冻结 | v2s2 | estimator_loss_coef=0 且 GRU/obs_embed 未冻结，表征会漂移；PPO evaluate_sequence 未走 lead head，KL=3.2；已停止 | Reject |
| EXP-20261213-14b | **Rejected（阶段 A 失败）** | 冻结 backbone，只训 actor_head+critic；LR 3e-5→5e-6 | v2s2 | baseline 56.8→55.5→54.9→**49.0%**（iter 1250，Err 4.61°）；已停止 | 回退 v2s2 |

## EXP-20261213-01：Stage5 Move/远距加权 fine-tune

- **假设**：Demo 显示 5.5–8m 仅 35.3%、8m+ 4.2%，且 target mode 2（Move）训练权重仅 0.10；把 target 权重改为 `[0.20, 0.30, 0.20, 0.30]` 可改善 Move/远距，同时保留 Static/Spin。
- **唯一改动**：`configs/train_config_exp001.yaml` 的 `stage5_tgt_weights`；不改网络/观测/部署契约。
- **Baseline**：1175 `best_policy_platefix1175.pt` / `actor_policy_platefix1175.onnx`。
- **本地 smoke**：`--num_envs 512 --iterations 2 --force_stage 4 --eval_interval 0`；PASS，ONNX `max_abs_diff=2.09e-07`。
- **云端训练命令（SSH 恢复后）**：
  ```bash
  ssh -p 30580 root@120.209.70.195
  cd /root/workspace/aim_ws/RL_aim
  tmux new-session -d -s rl_aim_exp001 'source /opt/conda/etc/profile.d/conda.sh && conda activate rl_aim && python -u -m train.train \
    --robot_cfg configs/robot_config.yaml \
    --train_cfg configs/train_config_exp001.yaml \
    --num_envs 32768 --iterations 300 --compile \
    --resume runs/l40s_v7/best_policy_platefix1175.pt \
    --out_dir runs/l40s_v8_exp001 --eval_interval 25 --eval_ep_sec 3.0 --eval_envs 16 \
    2>&1 | tee -a runs/l40s_v8_exp001/train.log'
  ```
- **成功阈值**：G1：总体 macro +3pp 或最差单元 +10pp；无单元回退 >3pp；HPS 不降 >0.5；MuJoCo 同方向。
- **停止**：300 iter 无改善 → Reject，转 Top-3（EXP-002）。
- **Eval 记录**：
  - iter 1200：Hit 45.9%、SpinHit 31.6%、HPS 9.1、Err 3.13°、score 64.27。
  - iter 1225：Hit 43.5%、SpinHit 29.1%、HPS 8.5、Err 3.02°、score 60.10。
  - 1175 基线（训练日志）：Hit 47.3%、SpinHit 32.1%、HPS 9.3、Err 3.52°、score 64.42。
  - 判断：Err 改善但 Hit/HPS/SpinHit 连续下降，未超 1175；**提前 Reject**，释放 GPU。
- **决定**：Reject；不采用该权重。转 EXP-002 Top-3。
- **回滚**：1175；未覆盖默认 `actor_policy.onnx`。

## EXP-20261213-02：Top-3 观测

- **假设**：Top-3 覆盖 82.5%→92.3%，SpinMove 72.9%→88.0%，提升 Spin/远距 Hit。
- **改动**：`ACTOR_OBS_DIM 60→78`，第三块板；同步 ONNX/C++/verify。
- **状态**：**Warm-start training（云端 tmux `rl_aim_top3_warm`）**；从 1175 扩容到 78 维，Stage5 300 iter，32768 envs，输出 `runs/l40s_v8_top3_warm/`。
- **从零尝试**：`rl_aim_top3` 到 iter 660 仍卡 Stage3，未进入 Stage5，已停止；仅保留作诊断。
- **Warm start**：`train/convert_60_to_78.py` 将 1175 的 60 维权重按新布局搬移，plate3 列初始化为 0；本地 512 envs smoke PASS，ONNX 5e-07。
- **Warm-start Eval**：baseline 46.3/30.6/9.2/4.14/59.18；iter 1200 46.0/29.8/9.1/3.60/61.00；iter 1225 43.5/29.4/8.6/3.49/57.86；iter 1250 40.6/29.6/8.0/3.37/54.53。best 保存在 iter 1200。
- **G1 3-seed（iter 1200 best）**：micro 46.26%、macro 46.21%、SpinOnly 33.46%、SpinMove 29.45%、HPS 9.15、Err 4.31°；1175 同协议 45.88/45.83/33.08/27.92/9.07/4.25°。Top-3 SpinMove +1.53pp，但总体仅 +0.38pp，未达 G1 +3pp。
- **MuJoCo 4×4**：Top-3 平均约 53.9%（1175 54.2%），最差单元互有胜负；未显示明确优势。
- **决定**：不直接 Reject；做一个 **LR 1e-4** 的保守变体，从 iter 1200 best 继续 100 iter，看能否保留 SpinMove 收益并降低退化。
- **Low-LR run**：`rl_aim_top3_lr1e4`，`configs/train_config_top3_lr1e4.yaml`，输出 `runs/l40s_v8_top3_lr1e4/`。
- **Low-LR baseline Eval**：Hit 46.7%、SpinHit 32.1%、HPS 9.2、Err 4.09°、score 60.75；优于 1175 ONNX（45.7/31.0/9.0/4.13/58.58），SpinHit 已恢复。继续 100 iter，看能否再提升。
- **Low-LR iter 1225**：Hit 44.4%、SpinHit 31.8%、HPS 8.8、Err 3.43°、score 60.69；score 持平但 Hit -2.3pp、Err 改善。
- **Low-LR iter 1250**：Hit 42.8%、SpinHit 29.5%、HPS 8.4、Err 3.07°、score 59.05；继续退化，停止。
- **决定**：Reject raw Top-3（三种训练方式均未达 G1）；保留 iter 1200 best 作为 EXP-003 基座。

## EXP-20261213-03：距离加权

- **假设**：长距（5.5–8m 35.3%、8m+ 4.2%）是训练分布不足；Stage5 增加 30% 5.5–8m 采样可改善远距。
- **唯一改动**：`sim/target_arena.py`/`sim/curriculum.py`/`sim/auto_aim_env.py` 增加 `dist_far_frac`；`configs/train_config_exp003.yaml` Stage5 `dist_far_frac=0.30`、`dist_far_range=[5.5,8.0]`。
- **基座**：Top-3 iter 1200 best（`runs/l40s_v8_top3_lr1e4_init.pt`），LR 1e-4，150 iter，Stage5。
- **状态**：Training（tmux `rl_aim_exp003`，输出 `runs/l40s_v8_exp003/`）。
- **Baseline Eval**：Hit 47.1%、SpinHit 31.9%、HPS 9.3、Err 4.03°、score 61.50；优于 1175 ONNX（45.7/31.0/9.0/4.13/58.58）。距离加权微调开始。
- **Eval iter 1225**：Hit 47.2%、SpinHit 30.6%、HPS 9.3、Err **3.03°**、score **66.04**；Hit 持平、Err -1.00°，score 为目前最高；SpinHit -1.3pp。距离加权可能在用近距换远距，需要距离分层评估确认。
- **停止（2026-12-13）**：用户明确 **5m 以内必须准、5m 以外非硬性**（ADR-016）；EXP-003 的 30% 5.5–8m 加权与目标相反，已停止。保留 baseline/iter1225 结果作随机距离参考，不再继续。

## EXP-20261213-04：0–5m 基准与优化

- **目标**：先建立 0.5–5m 固定距离的同口径基准，比较 1175 与 Top-3 iter 1200；再决定优化杠杆。
- **实现**：
  - `verify/eval_deterministic.py` 增加 `--dist_range LO HI`，固定评估距离；
  - 增加 legacy-60 适配：78 维 env obs 取 `[0:36] + [54:78]` 还原旧 60 维，用于评估 1175 ONNX；
  - 3 seeds × 2 episodes。
- **状态**：Ready，待实现/运行。
- **实现完成**：`verify/eval_deterministic.py --dist_range LO HI`；legacy-60 自动适配（78 维 obs 取 `[0:36]+[54:78]`）；G0 PASS。
- **0.5–5m 结果（3 seeds × 2 episodes）**：
  - 1175：Hit 49.28±0.68%、SpinOnly 33.64%、SpinMove 32.25%、HPS 9.72、Err 4.34°、score 63.49。
  - Top-3 iter1200：Hit 48.25±0.21%、SpinOnly 34.81%、SpinMove 29.66%、HPS 9.53、Err 4.71°、score 59.88。
  - **1175 在总体 Hit、SpinMove、HPS、Err 上均更好；Top-3 仅 SpinOnly +1.17pp。**
- **oracle 选板重排（1175，seed1234）**：Hit 46.9%、SpinMove 27.7%、Err 5.02°，均差于正常 49.0/33.1/3.74；说明“把弹道最优板放 slot1”会破坏策略时序，选板 slot 顺序不是主瓶颈。
- **结论**：0–5m 以 1175 为基座；Top-3 raw 与 oracle 重排均不采用。
- **下一步**：EXP-005 0–5m 难例单元加权（见下）。

## EXP-20261213-05：0–5m 难例单元加权

- **最差单元**：SpinMove×SpinMove 27.8%、SpinMove×Spin 28.5%、Move×SpinMove 29.5%、Spin×Spin 31.5%、Move×Spin 32.8%（0.5–5m, seed1234）。
- **假设**：Stage5 模式权重仍不够集中，直接对 4×4 cell 加权可提升 0–5m 最差单元。
- **唯一改动**：`configs/train_config_exp005.yaml` 顶层 `stage5_cell_weights`（16 值），强调 Spin/SpinMove 目标 + SpinMove/Move ego；`sim/curriculum.py` 支持 Stage5 cell 采样。
- **基座**：1175（legacy-60 适配；`--legacy_obs60`），LR 1e-4，100 iter，force_stage 4。
- **评估**：训练内 eval 固定 `--eval_dist_range 0.5 5.0`；完成后 3 seeds × 2 episodes。
- **状态**：Training（tmux `rl_aim_exp005`，输出 `runs/l40s_v8_exp005/`）。
- **Baseline Eval（0.5–5m，2 episodes）**：Hit 50.5%、SpinHit 32.6%、HPS 10.0、Err 3.68°、score 68.37；高于 1175 seed1234（49.0/32.1/9.7/3.74/65.96），需 3-seed 复核。难例加权微调开始。
- **Eval iter 1200（0.5–5m）**：Hit 50.1%、SpinHit **35.9%**、HPS 9.9、Err 3.87°、score 68.55；SpinHit +3.3pp，Hit/HPS 基本持平，score 持平。方向符合“提高 Spin/SpinMove”目标，继续观察。
- **Eval iter 1225（0.5–5m）**：Hit 47.8%、SpinHit 33.5%、HPS 9.4、Err 4.57°、score 60.52；回落，提前停止，保留 iter 1200 best。
- **3-seed 0.5–5m（iter 1200 best）**：Hit 49.57±0.66%、SpinOnly 34.93%、SpinMove 30.87%、HPS 9.77、Err 4.33°、score 63.87；对比 1175：Hit +0.29pp、SpinOnly +1.29pp、SpinMove -1.38pp、HPS +0.05、Err -0.01°。**整体基本持平，未过 G1。**
- **单元变化（3-seed 均值）**：Move×Spin +5.2pp、Move×SpinMove +1.5pp、SpinMove×Spin +0.8pp；但 Spin×SpinMove -4.8pp、Static×Move -6.4pp、SpinMove×Static -3.3pp。误差改善与回退互相抵消。
- **决定**：Reject EXP-005；保留其权重用于插值诊断。

## EXP-20261213-06：1175 / EXP-005 权重插值

- **假设**：两个模型在不同单元各有优势，简单权重插值可兼顾；零训练成本、单模型部署。
- **方法**：`w = (1-α)·1175 + α·EXP005`，α ∈ {0.25,0.5,0.75}；导出 60 维 ONNX，0.5–5m 3 seeds。
- **α=0.75 3 seeds × 2 episodes（0.5–5m）**：Hit 50.27%、SpinOnly 36.43%、SpinMove 31.70%、HPS 9.93、Err 4.33°；1175 为 49.28/33.64/32.25/9.72/4.34。
- **α=0.75 3 seeds × 3 episodes（0.5–5m，更稳）**：Hit **50.06%**、SpinOnly **37.24%**、SpinMove **31.32%**、HPS **9.88**、Err **4.02°**；1175 为 49.62/34.74/30.53/9.79/4.10。**所有主指标均不差于 1175，SpinOnly +2.50pp 最显著。**
- **结论**：soup α=0.75 是当前最好的 0–5m 候选；Hit 增益较小（+0.44pp），但 Spin/SpinMove/Err/HPS 同向改善。MuJoCo 4 episodes 平均 53.2% vs 54.2%，需更长评估。
- **单元变化**：Spin×Spin +5.5pp、SpinMove×Move +4.2pp、Move×Static +4.0pp、Move×Move +3.9pp；回退 Static×Move -3.6pp、Spin×SpinMove -3.2pp、SpinMove×Static -2.0pp。
- **MuJoCo 4×4**：平均约 53.2%（1175 54.2%）；`SpinMove×SpinMove` 25.4% vs 18.8% 明显改善，但 `Spin×SpinMove` 25.7% vs 29.2%、`Move×SpinMove` 38.3% vs 41.3% 回退。
- **MuJoCo 8 episodes/cell**：soup 平均 **54.38%**，1175 **54.78%**（差 -0.4pp，基本打平）；soup 在 Static×Spin +1.3、Static×SpinMove +1.6、Move×Spin +1.5、SpinMove×Spin +1.8、SpinMove×SpinMove +1.5，但 Static×Static -2.7、Move×Static -2.7、SpinMove×Static -2.5、SpinMove×Move -2.6。
- **其他 α**：α=0.25/0.625/0.875 在 seed1234 均不如 α=0.75；采用 α=0.75。
- **部署兼容**：`train/convert_60_to_78.py` 生成 `soup_a0.75_top3pad.onnx`（78 维，plate3 列置零）；与 60 维 soup 在等价 obs 上 action/est/hidden 最大差 **0.0**。同样生成 `1175_top3pad.onnx`，与 60 维 1175 差 **0.0**；两者都可直接对接当前 C++ 78 维契约。
- **结论**：soup α=0.75 在 0–5m 训练环境略优于 1175，MuJoCo 8ep 基本打平；保留为候选，不替换 fallback。

## 诊断：0–5m 瓶颈是 lead/estimator

- 新增 eval 诊断字段：`WHitRate`（开火时无散布也应命中的比例）与 `LeadErr`（estimator 预测 lead 与真实 lead 的误差）。
- 1175 0.5–5m seed1234：`WHitRate` 与 `HitRate` 逐单元几乎相等（差 0–1pp），说明 **散布/火控不是主瓶颈**。
- 最差单元 LeadErr：SpinMove×SpinMove 2.84°、Move×SpinMove 2.90°、SpinMove×Spin 2.69°、Spin×Spin 2.55°；静态仅 0.66–0.71°。
- **结论**：应针对 estimator lead 预测，而不是继续加观测维度或调火控。
- **Oracle lead 诊断（soup α=0.75，seed1234）**：把预测 lead 替换为真实 lead 后，0.5–5m Hit **69.6%**、SpinOnly **56.1%**、SpinMove **50.0%**、HPS 13.7、Err 2.40°；正常为 51.7/38.9/32.7/10.2/3.83。**+18pp Hit，证明 lead 预测是主瓶颈，且空间巨大。**
- **EXP-007 结果**：estimator-only 未能降低 LeadErr，Err 反而 5.17°，Hit 50.5% < soup 51.7%；Reject。

## EXP-20261213-08：解析 lead（从估计目标状态）

- **假设**：学习 lead 误差大；用 estimator 预测的目标中心/相对速度解析计算 lead，可接近 oracle 收益。
- **实现**：eval 增加 `--analytic_lead`；用 est 的 `tgt_c_b`、`v_rel_b` 求 ToF、落点、重力补偿，算 yaw/pitch lead，替换 est[13:15] 后再走 actor_head。
- **基座**：soup α=0.75（60 维 .pt）。
- **评估**：0.5–5m，seed1234 先看趋势；有效再 3 seeds。
- **结果**：
  - 预测状态中心 lead：Hit 32.8%、SpinMove 24.7%、Err 6.03°；
  - 真实状态中心 lead：Hit 39.9%、SpinMove 35.7%、Err 3.30°；
  - normal soup：Hit 51.7%、SpinMove 32.7%；oracle lead：Hit 69.6%、SpinMove 50.0%。
- **结论**：仅瞄准目标中心会忽略最佳板/相位，明显差于已学习的 lead；要接近 oracle，需要**板感知 lead**（预测每块可见板未来位置、选最佳板）。EXP-008 Reject。

## EXP-20261213-09：板感知 lead（v1 Rejected）

- **输入**：vision 可见板 pnp 位置/法向、估计目标中心/速度/自旋；按 ToF 预测每块板未来位置与入射角；选弹道最优板。
- **v1 结果（soup α=0.75，seed1234，0.5–5m）**：Hit 29.2%、SpinOnly 19.3%、SpinMove 15.5%、Err 7.14°；远差于 soup 51.7%。手工板相位/相机-枢轴坐标/选板代价不可靠，v1 Reject。
- **结论**：手工解析补偿不可行；需要专门学习 lead 模型。

## EXP-20261213-10：专用 lead head

- **实现**：`train/networks.py` 增加 `lead_head`（输入 obs_n + GRU feat + est[:13] + 可见板特征；隐藏 256/128；输出 2 维 lead）；`train/train_lead.py` 冻结 actor/GRU/estimator，仅用真实 lead 监督训练 lead_head。
- **训练**：819k samples，8192 envs × 100 steps，30 epochs；val lead RMSE **3.397/1.198°** vs estimator baseline **3.880/1.339°**（yaw -0.48°、pitch -0.14°）。
- **0.5–5m 3 seeds × 3 episodes（`--use_lead_head`）**：
  - seed1234：Hit 54.1%、SpinOnly 41.2%、SpinMove 33.4%、HPS 10.7、Err 4.40°、score 72.02；
  - seed5678：Hit 53.3%、SpinOnly 37.8%、SpinMove 33.1%、HPS 10.5、Err 4.60°、score 69.00；
  - seed9012：Hit 53.3%、SpinOnly 38.1%、SpinMove 33.3%、HPS 10.5、Err 4.93°、score 67.45；
  - **均值：Hit 53.54±0.47%、SpinOnly 39.02%、SpinMove 33.26±0.13%、HPS 10.55、Err 4.64±0.27°、score 69.49。**
  - 对照 soup 3ep：Hit 50.06%、SpinOnly 37.24%、SpinMove 31.32%、HPS 9.88、Err 4.02°、score 66.86。
- **结论**：**Hit +3.48pp（过 G1 +3pp）**，SpinMove +1.94pp，HPS +0.66；代价 Err +0.62°。这是目前最强 0–5m 候选，下一步 ONNX/C++/MuJoCo。
- **状态**：Candidate，G1 离线通过；部署集成待完成。
- **ONNX/C++ 集成**：60 维 lead_head ONNX parity 1.49e-06；78 维填充版 `lead_head_top3pad.onnx` 与 60 维 action/est/hidden 差 **0.0**，0.5–5m 复评同为 Hit 54.9%（seed1234, 2ep）。`tests/test_pipeline.py` PASS，C++ build PASS。
- **MuJoCo 8ep**：平均 **53.64%** vs 1175 54.78%；动态单元改善：Static×SpinMove 47.5 vs 38.4、Move×Spin 36.5 vs 27.4、SpinMove×Spin 43.3 vs 39.4、Spin×SpinMove 34.3 vs 30.9、SpinMove×SpinMove 29.1 vs 27.9；但 Static×Static 82.9 vs 93.1、Spin×Static 80.4 vs 93.9、Static×Move 63.9 vs 71.7 回退。
- **结论**：lead head 对动态目标有效，但全量启用伤静态/平移；下一步 spin-gated（仅目标旋转时启用 lead head）。

## EXP-20261213-11：spin-gated lead head

- **假设**：lead head 的收益集中在 target Spin/SpinMove；静态/平移目标继续用 estimator lead 可避免回退。
- **实现**：`use_lead_head` 时，按 `|est_pred[6]|*12 > 2.0 rad/s` 门控；门控开用 lead head，否则用 estimator lead[13:15]。PyTorch/ONNX 同逻辑。
- **评估**：0.5–5m 3 seeds；MuJoCo 8ep；重点看动态单元保持、静态恢复。
- **结果（seed1234，2ep，0.5–5m）**：
  - gate 2.0：Hit 52.2%、SpinOnly 40.4%、SpinMove 33.9%、Err 4.19°；
  - gate 4.0：Hit 52.1%、SpinOnly 40.5%、SpinMove **34.6%**、HPS 10.3、Err **3.71°**、score **72.88**；
  - 对照 soup：Hit 51.7%、SpinOnly 38.9%、SpinMove 32.7%、Err 3.83°；
  - ungated lead head：Hit 54.9%、SpinMove 36.0%、Err 4.91°。
- **初步**：gate4 以少量 Hit 换回静态/Err，SpinMove 仍 +1.9pp；MuJoCo 8ep 待完成。
- **gate4 3 seeds × 3 episodes（0.5–5m）**：seed1234 Hit 51.5%、seed5678 50.1%、seed9012 52.1%；**均值 Hit 51.22±1.06%、SpinOnly 38.47%、SpinMove 32.93±0.61%、HPS 10.07、Err 4.44±0.58°、score 67.01**。
- **MuJoCo 8ep（gate4）**：平均 **55.85%** vs 1175 **54.78%**、soup 54.38%、ungated 53.64%；动态单元提升（Spin×Spin 57.7 vs 48.8、Static×Spin 38.5 vs 34.1、Move×Spin 31.1 vs 27.4、Spin×SpinMove 35.1 vs 30.9），静态小幅回退（Static×Static 90.4 vs 93.1、Move×Static 68.8 vs 71.5）。
- **最终取舍**：
  - **Ungated lead head**：0–5m Hit 53.54%（+3.48pp，过 G1），但 MuJoCo 53.64%（-1.14pp vs 1175）；
  - **Gate4**：0–5m Hit 51.22%（+1.16pp vs soup），MuJoCo 55.85%（+1.07pp vs 1175）；
  - 1175 仍 fallback；两者均未部署，等实机/更长 MuJoCo 选择。
- **Gate4 60/78 parity**：5 组随机 obs，action/est/hidden 最大差 **0.0**。
- **Soft gate（3–5 rad/s 线性混合）**：seed1234 3ep Hit 50.4%、SpinOnly 37.4%、SpinMove 32.8%、Err 4.73°，低于硬 Gate4；保留为实机抗抖备选，不作 sim 主候选。
- **P0 20ep MuJoCo**：
  - 1175 平均 **54.84%**；Gate4 **55.76%**（+0.92pp）；Ungated **53.24%**；
  - 16 单元配对：Gate4−1175 均值 +0.91pp，sd 3.02，se 0.76，**t=1.21（不显著，p≈0.25）**，10/16 改善；
  - 静态基本盘：Gate4 Static×Static 93.6 vs 94.7、Spin×Static 95.5 vs 95.2；动态：Static×Spin +6.5、Spin×Spin +4.8、Move×Spin +6.7、Spin×SpinMove +3.7；回退：Move×SpinMove -2.9、SpinMove×Static -2.0、SpinMove×SpinMove -1.7。
  - **结论：Gate4 方向有利、静态安全，但仿真优势未统计显著；作为实机主候选，不宣称已显著超过 1175。**

## EXP-20261213-13：残差 lead head v2（真实 Top-3）

- **假设**：v1 绝对 lead head 在静态/跨分布回退；改为残差 `est_lead + head`、零初始化、静态 L2、输入噪声、真实 Top-3，可同时提升动态并保住静态。
- **实现**：
  - 78 维真实 Top-3（plate3 不补零）；actor/GRU/estimator 冻结；
  - `lead_head` 残差输出，最后一层零初始化；
  - 不用 gate；
  - 输入噪声：`est_pred[:13]` σ=0.05、板特征 σ=0.02；
  - Huber loss β=0.1；`|ω|<2 rad/s` 时对 residual 加 L2（系数 1.0）；
  - 4×4 cell 均匀采样，0.5–5m；983k samples，40 epochs。
- **val lead RMSE**：baseline **3.639/1.254°** → v2 **3.387/1.173°**；v1 为 3.397/1.198。
- **0.5–5m 3 seeds × 3 episodes**：
  - seed1234：Hit 58.6%、SpinOnly 41.5%、SpinMove 34.9%、HPS 11.6、Err 3.73°；
  - seed5678：Hit 56.9%、SpinOnly 40.4%、SpinMove 35.6%、HPS 11.2、Err 4.17°；
  - seed9012：Hit 58.2%、SpinOnly 42.5%、SpinMove 35.6%、HPS 11.5、Err 4.16°；
  - **均值：Hit 57.90%、SpinOnly 41.47%、SpinMove 35.37%、HPS 11.43、Err 4.02°**。
- **对比 soup**：Hit +7.84pp、SpinOnly +4.23pp、SpinMove +4.05pp、HPS +1.55、Err 持平。
- **对比 v1 ungated**：Hit +4.36pp、SpinMove +2.11pp、HPS +0.88、Err -0.62°（更好）。
- **状态**：Candidate；MuJoCo 20ep 运行中，关键决定 v2 是否真正跨分布有效。
- **MuJoCo 20ep（v2 无衰减）**：平均 **56.68%** vs 1175 54.84%（**+1.84pp**）；动态大幅提升（Static×Spin 42.0 vs 35.7、Spin×Spin 54.8 vs 48.2、Spin×SpinMove 39.5 vs 34.5、Move×Spin 35.1 vs 29.5、Move×Move 58.0 vs 54.0），但静态回退（Static×Static 91.5 vs 94.7、Spin×Static 90.3 vs 95.2、SpinMove×Static 71.3 vs 73.8），**静态非劣线（1.5pp）未过**。
- **v2s 静态残差衰减**：
  - 1–3 rad/s 衰减：seed1234 3ep Hit 52.6%，掉太多，否决；
  - 0.2–0.8 rad/s 窄衰减（v2s2）：seed1234 3ep Hit 55.5%、SpinOnly 44.0%、SpinMove 34.1%、HPS 11.0、Err 3.79°；目标静态 residual 归零、动态保留。
- **状态**：v2s2 MuJoCo 20ep 运行中；这是最后一次修正，过后锁定方案或回退。
- **v2s2 最终结果（LOCKED）**：
  - Stage5 0.5–5m 3 seeds × 3 ep：Hit **56.20%**、SpinOnly **43.33%**、SpinMove **35.33%**、HPS **11.10**、Err **3.77°**；
  - MuJoCo 20ep：平均 **57.44%** vs 1175 **54.84%**（**+2.60pp**）；
  - 静态：Static×Static 94.7 vs 94.7（持平）、Spin×Static 96.3 vs 95.2（+1.1）、SpinMove×Static 72.9 vs 73.8（-0.9，均在 1.5pp 内）；
  - 动态：Static×Spin +6.3、Spin×Spin +6.0、Spin×SpinMove +5.3、Move×Spin +5.2、Move×Move +3.0；
  - 只有 SpinMove×SpinMove -1.1pp。
- **锁定决定**：v2s2 为最终 0–5m 方案；开始 actor 低 LR 微调 + 长训练。

## EXP-20261213-14：actor 低 LR 微调

- **假设**：v2s2 lead head 已锁，但 actor 仍是在旧 estimator lead 上训练的；用极低 LR PPO 适配新 lead，可进一步把 lead 收益转成 Hit/Err。
- **设置**：v2s2 lead head 固定（PPO 不通过 detached est 更新 lead head），actor/GRU 用 `learning_rate=3e-5`、`estimator_loss_coef=0`、Stage5 0.5–5m、uniform 4×4 cell、100 iter、32768 envs。
- **评估**：每 25 iter 0.5–5m Eval；稳定后跑 800–1200 iter 长训练。
- **状态**：**Stopped / Reject**。发现两个致命问题：
  1. `estimator_loss_coef=0` 且未冻结 GRU/obs_embed/normalizer，长训练会导致 lead head 输入分布漂移；
  2. PPO `evaluate_sequence` 仍用不带 lead head 的 `actor_sequence`，old/new log-prob 不一致（smoke KL=3.2）。
  已停止，改为 EXP-014b。

## EXP-20261213-14b：冻结 backbone 的 actor 微调

- **修正**：
  - 冻结 normalizer / obs_embed / GRU / estimator_head / lead_head；
  - 只训 `actor_head` + `critic_head`；
  - PPO `evaluate_sequence` 增加 `use_lead_head`，与 rollout 的 lead head 前向一致；
  - LR 3e-5 → 5e-6 线性衰减；`desired_kl=0`；`estimator_loss_coef=0`；
  - smoke KL 从 3.2 降到 **0.006**。
- **`--force_stage 4` 审计**：0-indexed，对应 Stage5，正确。
- **v2s2 衰减审计**：v2 checkpoint 为 `residual=True, use_gate=False`；`actor_step_features`/`actor_sequence` 均应用 0.2–0.8 静态衰减，训练/推理一致。
- **状态**：**Stopped / Reject**。iter 1200/1225/1250 Hit 55.5→54.9→**49.0%**，Err 3.74→3.58→4.61°；阶段 A 失败，未保存新 best；v2s2 frozen actor 为最终方案，不启动真长训练。
- **Baseline Eval（0.5–5m，2 ep）**：Hit 56.8%、SpinHit 41.6%、HPS 11.2、Err 3.91°、score 80.40；与 v2s2 3 seeds 均值（56.20/43.33/3.77）一致，说明冻结/衰减/前向修复正确。
- **Eval iter 1200**：Hit 55.5%、SpinHit 39.4%、HPS 10.9、Err 3.74°、score 78.29；Hit -1.3pp、Err -0.17°，首轮略降，继续观察 1225。
- **Eval iter 1225**：Hit 54.9%、SpinHit 40.7%、HPS 10.8、Err 3.58°、score 79.01；Hit 再 -0.6pp，但 SpinHit +1.3pp、Err -0.16°、score +0.72；仍低于 baseline Hit，观察 1250。
