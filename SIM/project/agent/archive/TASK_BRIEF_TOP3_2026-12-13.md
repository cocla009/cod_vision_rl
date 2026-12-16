# TASK_BRIEF_TOP3.md — EXP-20261213-02 Top-3 观测改造

状态：**Draft / 待 EXP-001 结果后启动**
目标：把 Actor 观测从 Top-2（60 维）扩到 Top-3（78 维），提高 Spin/SpinMove/远距候选覆盖（Top-2 82.5% → Top-3 92.3%）。

## 1. 78 维观测布局

| 区间 | 内容 | 维度 |
| --- | --- | ---: |
| [0:8] | Plate 1 corners_norm | 8 |
| [8:11] | Plate 1 pnp_pos/8 | 3 |
| [11:17] | Plate 1 pnp_rot6d | 6 |
| [17] | Plate 1 valid | 1 |
| [18:26] | Plate 2 corners_norm | 8 |
| [26:29] | Plate 2 pnp_pos/8 | 3 |
| [29:35] | Plate 2 pnp_rot6d | 6 |
| [35] | Plate 2 valid | 1 |
| [36:44] | Plate 3 corners_norm | 8 |
| [44:47] | Plate 3 pnp_pos/8 | 3 |
| [47:53] | Plate 3 pnp_rot6d | 6 |
| [53] | Plate 3 valid | 1 |
| [54] | is_new_frame | 1 |
| [55] | vision_age_norm | 1 |
| [56] | armor_size | 1 |
| [57:60] | cls_onehot | 3 |
| [60:63] | g_body | 3 |
| [63:66] | gyro*0.2 | 3 |
| [66:69] | accel*0.1 | 3 |
| [69:72] | enc_vec | 3 |
| [72] | v_prev_norm | 1 |
| [73] | fire_ready | 1 |
| [74] | cooldown_rem | 1 |
| [75:78] | prev_action | 3 |

## 2. 文件清单

### 仿真/训练

- `sim/virtual_vision.py`
  - `self.pkt_dim = 54`；
  - `torch.topk(score, k=3)`；`selected_plate3_idx`、`has_plate3`；
  - `_encode_plate` 生成 pkt1/pkt2/pkt3；`pkt_now` 54；
  - `latched_pkt` 返回 plate3 切片 `[36:44]/[44:47]/[47:53]/[53:54]`；
  - 保留只读诊断张量。
- `sim/auto_aim_env.py`
  - `ACTOR_OBS_DIM = 78`；`CRITIC_OBS_DIM = 110`（60→78，+32 特权维度不变）；
  - 在 plate2 后插入 plate3 的 18 维；
  - 更新注释/切片。
- `train/networks.py`：默认 `actor_obs_dim=78`（若仍为 60）；critic 维度由常量/参数传入。
- `train/train.py` / `train/export_onnx.py`：使用常量，无需硬编码；检查 buffer shape。
- `configs/train_config_top3.yaml`：从 exp001 复制，可保留 Move 加权。

### 验证

- `verify/eval_deterministic.py`：使用 `ACTOR_OBS_DIM`，无需硬编码；ONNX 输入维度自动。
- `verify/sim2sim_mujoco.py`：
  - `vis_queue` 54 维；Top-3 选择；
  - `pkt` 54；observation 78；
  - 更新 legacy 42/60 分支逻辑（新模型只支持 78）。
- `verify/interactive_demo.py`：
  - 构造 78 维观测；HUD 显示第 3 块板；
  - 兼容旧 60 维 ONNX 时仍走旧路径。
- `tests/test_pipeline.py`：`obs.shape == (N, 78)`；ONNX export/parity；MuJoCo 78。

### C++/OpenVINO

- `deploy_cpp/include/types.hpp`：`kActorObsDim = 78`；`VisionPacket` 增加 plate3 字段（corners/pnp/valid）。
- `deploy_cpp/src/main.cpp`：打包 78 维；`obs[36:54]` plate3；后续偏移整体 +18；同步注释。
- `deploy_cpp/src/rl_policy.cpp`：输入 shape 自动；检查 60→78 断言。
- `deploy_cpp` 测试/回放：用新 ONNX。

## 3. 训练

- 必须**从零训练**（输入维度变化，不能 resume 60 维 checkpoint）。
- 命令（云端 L40）：
  ```bash
  python -u -m train.train \
    --robot_cfg configs/robot_config.yaml \
    --train_cfg configs/train_config_top3.yaml \
    --num_envs 32768 --iterations 800 --compile \
    --out_dir runs/l40s_v8_top3 --eval_interval 25 --eval_ep_sec 3.0 --eval_envs 16 --eval_episodes 2
  ```
- 预计 800 iter 约 3–5 小时（L40，32768 envs）。
- 先跑 300 iter 看趋势，再决定是否续训。

## 4. 验收（G1）

- 确定性 16 工况：总体 macro +3pp 或最差单元 +10pp；无单元回退 >3pp；HPS 不降 >0.5；
- MuJoCo 4×4 同方向；
- ONNX parity <1e-4；C++ build PASS；MaxHz ≤20；
- 失败则回滚 1175，转 Stage5 加权或 Top-4。

## 5. 风险

- 60→78 破坏旧 ONNX/C++ 契约；必须版本化，不覆盖 v7 默认模型；
- 从零训练成本高，可能短期不如 1175；用 300 iter 早停判断；
- Top-3 仍漏 7.7% 最优板；若仍不足，评估 Top-4（96 维）。
