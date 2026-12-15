# P1 实机录包字段清单（暂停）

版本：2026-12-14  
状态：**P1 暂停，不执行**；本清单仅作未来参考。  
配套：`P1_REAL_TEST_PROTOCOL.md`（已改为 v2s2）

---

## 1. 目标

保证每个 P1 run 都能回答：

- v2s2 / 1175 在每个场景的 Hit、HPS、Err；
- 安全红线是否 100% 合规；
- lead head 是否稳定、是否在 3–5 rad/s 附近 chatter；
- 失败时能回放“视觉帧 → 观测 → 动作 → 火控”的完整链路。

---

## 2. 每个 run 的文件

```text
run_<run_id>/
  meta.yaml
  flight_<model>_<scenario>.rlaim
  shots_<model>_<scenario>.csv
  video_<model>_<scenario>.mp4
  notes.md
```

命名示例：

```text
p1_logs/2026-12-20/run_20261220_1430_v2s2_static3m_r1/
```

---

## 3. `meta.yaml` 元数据

| 字段 | 类型 | 必填 | 说明/示例 |
| --- | --- | :---: | --- |
| `run_id` | string | 是 | `20261220_1430_v2s2_static3m_r1` |
| `date` | string | 是 | `2026-12-20` |
| `operator` | string | 是 | 姓名缩写/工号，可匿名 |
| `site` | string | 是 | 场地标识 |
| `model_role` | string | 是 | `v2s2` / `1175` |
| `model_path` | string | 是 | 实际加载路径 |
| `model_sha256` | string | 是 | 模型文件 SHA-256 |
| `cxx_binary_sha256` | string | 是 | `rm_rl_aim` SHA-256 |
| `build_flags` | string | 是 | 是否 `USE_OPENVINO=ON`、Release 等 |
| `openvino_device` | string | 是 | `CPU` / 其他 |
| `camera_model` | string | 是 | `MV-CS016-10UC + 6mm` |
| `camera_intrinsics` | object | 是 | `fx, fy, cx, cy`（棋盘格实测） |
| `camera_extrinsics_note` | string | 是 | 轴向/安装复核说明 |
| `target_id` | int | 是 | 装甲板 ID / 目标编号 |
| `armor_size` | string | 是 | `small` / `large` |
| `distance_m` | float | 是 | 实测距离 |
| `target_mode` | string | 是 | `static` / `translate` / `spin` / `spin_move` |
| `target_speed_mps` | float | 否 | 平移速度 |
| `target_spin_rads` | float | 否 | 小陀螺角速度 |
| `lighting` | string | 是 | 室内/室外、照度估计 |
| `ammo_batch` | string | 是 | 弹丸批次 |
| `bullet_speed_calibration` | object | 是 | 测速仪统计（mean/min/max） |
| `referee_system` | string | 是 | 裁判系统/命中判定方式 |
| `video_fps` | int | 否 | 外部视频帧率 |
| `notes` | string | 否 | 异常、场地、人员 |

> 当前仓库不是 git 仓库；用模型/二进制 SHA-256 和文件时间戳代替 commit id。

---

## 4. `.rlaim` 黑匣子字段（当前 v1）

### 4.1 记录格式

`deploy_cpp/include/types.hpp`：

```cpp
#pragma pack(push, 1)
struct BlackBoxRecord {
    uint32_t magic;          // 0x524C4149 "RLAI"
    int64_t  timestamp_ns;
    float    infer_us;
    float    obs[78];
    float    action[3];
    float    est_pred[15];
    float    yaw_des_rad;
    float    pitch_des_rad;
    uint8_t  fire_cmd;
    uint8_t  fallback;
};
#pragma pack(pop)
```

`replay_log.py` 已更新为：

```python
FMT = "<Iqf78f3f15fffBB"
```

- 单条 **410 字节**；
- 已验证：30 条 bench 记录 = 12.0 KB，循环 10.002 ms；
- 旧 60 维 `replay_log.py` 已修复，禁止再用 60 维格式解析。

### 4.2 字段表

| 字段 | 类型 | 单位 | 说明 |
| --- | --- | --- | --- |
| `magic` | uint32 | — | `0x524C4149` |
| `timestamp_ns` | int64 | ns | `CLOCK_MONOTONIC_RAW`，控制步开始 |
| `infer_us` | float | µs | ONNX/OpenVINO 单步推理耗时 |
| `obs[78]` | float×78 | 归一化 | Actor 观测，布局见 4.3 |
| `action[3]` | float×3 | [-1,1] | `[Δyaw, Δpitch, fire_logit]` |
| `est_pred[15]` | float×15 | 归一化 | estimator 输出，布局见 4.4 |
| `yaw_des_rad` | float | rad | 输出给下位机的期望 yaw |
| `pitch_des_rad` | float | rad | 输出给下位机的期望 pitch（已限位） |
| `fire_cmd` | uint8 | 0/1 | 本步是否发弹 |
| `fallback` | uint8 | 0/1 | 是否进入安全 fallback |

### 4.3 `obs[78]` 布局（与 `main.cpp` 打包一致）

| 索引 | 维度 | 说明 |
| --- | ---: | --- |
| `0:8` | 8 | Plate1 角点归一化 `(u,v)` ×4 |
| `8:11` | 3 | Plate1 PnP 位置 /8 |
| `11:17` | 6 | Plate1 rot6d（normal 3 + tangent 3） |
| `17` | 1 | Plate1 valid |
| `18:26` | 8 | Plate2 角点 |
| `26:29` | 3 | Plate2 PnP 位置 /8 |
| `29:35` | 6 | Plate2 rot6d |
| `35` | 1 | Plate2 valid |
| `36:44` | 8 | Plate3 角点 |
| `44:47` | 3 | Plate3 PnP 位置 /8 |
| `47:53` | 6 | Plate3 rot6d |
| `53` | 1 | Plate3 valid |
| `54` | 1 | is_new_frame |
| `55` | 1 | vision_age / 0.20 s |
| `56` | 1 | armor_size |
| `57:60` | 3 | target class one-hot |
| `60:63` | 3 | g_body |
| `63:66` | 3 | gyro × 0.2 |
| `66:69` | 3 | accel × 0.1 |
| `69` | 1 | pitch_enc |
| `70` | 1 | sin(yaw_enc) |
| `71` | 1 | cos(yaw_enc) |
| `72` | 1 | v_prev − 24.5 |
| `73` | 1 | fire_ready |
| `74` | 1 | cooldown_remaining_frac |
| `75:78` | 3 | prev_action |

### 4.4 `est_pred[15]` 布局

| 索引 | 维度 | 说明 |
| --- | ---: | --- |
| `0:3` | 3 | 目标中心 body /8 |
| `3:6` | 3 | 相对速度 body /4 |
| `6` | 1 | 目标 yaw rate /12（rad/s 估计 = ×12） |
| `7:10` | 3 | ego velocity body /2.5 |
| `10` | 1 | r_curr /0.4 |
| `11` | 1 | r_other /0.4 |
| `12` | 1 | z_diff /0.1 |
| `13` | 1 | lead dyaw / act_scale_yaw |
| `14` | 1 | lead dpitch / act_scale_pitch |

### 4.5 离线可推导量

- 目标转速估计：`spin_rads = abs(est_pred[6]) * 12.0`；
- v2s2 静态衰减：`static_atten = clamp((spin_rads - 0.2) / 0.6, 0, 1)`；
- 历史 Gate4/Soft gate 的 `gate_hard/gate_soft` 不再作为当前方案字段。
- 基础 lead：`base_lead = clamp(est_pred[13:15], -1, 1)`；
- 动作残差近似：`(action[:2] - base_lead) / 0.35`（受 clamp 影响，仅近似）；
- 视觉年龄秒：`obs[55] * 0.20`；
- 实际弹速：`obs[72] + 24.5`（上一发观测值，不是本发真实值）。

> **注意**：`lead_head[2]` 和 gate 连续值当前**不在** v1 黑匣子中；只能从 `est_pred[6]`/`est_pred[13:15]` 和 action 近似推导。精确 lead head 输出需 v2 增强字段。

---

## 5. 逐发 CSV（`shots_*.csv`）

`.rlaim` 是 100 Hz 控制流，不含命中判定；逐发 CSV 用于把“发射 → 命中”对齐。

### 5.1 列定义

| 列 | 类型 | 必填 | 说明 |
| --- | --- | :---: | --- |
| `run_id` | string | 是 | 与 meta 一致 |
| `shot_id` | int | 是 | 本 run 从 1 递增 |
| `ts_ns` | int64 | 是 | 发弹时刻，尽量对齐黑匣子 |
| `model_role` | string | 是 | v2s2/1175 |
| `model_sha256` | string | 是 | 模型哈希 |
| `scenario` | string | 是 | static1m/static3m/static5m/translate/spin/spin_move |
| `distance_m` | float | 是 | 实测距离 |
| `target_mode` | string | 是 | static/translate/spin/spin_move |
| `target_speed_mps` | float | 否 | 平移速度 |
| `target_spin_rads` | float | 否 | 小陀螺角速度 |
| `fire_cmd` | 0/1 | 是 | 本发火控命令 |
| `referee_hit` | 0/1/blank | 是 | 裁判/人工命中；未知留空 |
| `hit_source` | string | 是 | referee/manual/video |
| `bullet_speed_mps` | float | 否 | 测速仪本发速度 |
| `tof_ms` | float | 否 | 估计/测得飞行时间 |
| `est_spin_rads` | float | 否 | 发弹前 `est_pred[6]*12` |
| `est_lead_yaw` | float | 否 | `est_pred[13]` |
| `est_lead_pitch` | float | 否 | `est_pred[14]` |
| `static_atten` | float | 否 | v2s2 静态衰减，0–1；旧 gate_hard/gate_soft 仅历史 |
| `action_yaw` | float | 否 | `action[0]` |
| `action_pitch` | float | 否 | `action[1]` |
| `action_fire` | float | 否 | `action[2]` |
| `pitch_deg` | float | 否 | 发弹前实际 pitch |
| `yaw_deg` | float | 否 | 发弹前实际 yaw |
| `vision_age_ms` | float | 否 | `obs[55]*200` |
| `infer_us` | float | 否 | 发弹前最近控制步推理耗时 |
| `fallback` | 0/1 | 否 | 发弹时 fallback |
| `hit_offset_cm` | float | 否 | 外部相机测得的脱靶量（若可用） |
| `notes` | string | 否 | 人工备注 |

### 5.2 发弹判定

- 以 `fire_cmd` 上升沿（0→1）作为发弹事件；
- 最小间隔必须 ≥50 ms（5 个 10 ms 控制步）；
- 若裁判系统有独立发弹时间戳，以裁判为准并在 notes 标注。

### 5.3 CSV 模板

```csv
run_id,shot_id,ts_ns,model_role,model_sha256,scenario,distance_m,target_mode,target_speed_mps,target_spin_rads,fire_cmd,referee_hit,hit_source,bullet_speed_mps,tof_ms,est_spin_rads,est_lead_yaw,est_lead_pitch,static_atten,action_yaw,action_pitch,action_fire,pitch_deg,yaw_deg,vision_age_ms,infer_us,fallback,hit_offset_cm,notes
```

---

## 6. 可选 v2 增强黑匣子（不阻塞 P1 最小集）

若需要精确诊断 lead head/gate，可在 P1 之后加：

```cpp
// BlackBoxRecord v2 追加字段（需同步 replay_log.py 与 magic/version）
int64_t vision_capture_ns;   // 相机采集时刻
uint64_t frame_seq;          // 相机帧号
float    lead_head[2];       // lead head 原始输出
float    gate;               // 0..1 连续门控
float    target_distance_m;  // 目标距离（若视觉可给）
uint16_t shot_id;            // 发弹编号
uint8_t  hit;                // 裁判命中（若可同步）
```

需要 C++/ONNX 侧改动：

- ONNX 输出增加 `lead_head[2]` 或 C++ 通过额外 debug 输出；
- `BlackBoxRecord` 版本号/记录大小更新；
- `replay_log.py` 新 FMT；
- 旧 v1 日志仍需可解析（按 magic/version 或文件大小判断）。

P1 首轮不强制；先用 `est_pred[6]`/action/视频诊断。

---

## 7. 视频与同步

- 外部相机建议 120/240 fps，覆盖云台与目标；
- 开始/结束用闪光或拍手同步；
- 文件名与 run_id 一致；
- 若相机支持硬件时间戳，记录首帧 `CLOCK_MONOTONIC_RAW`；
- 至少保存：每个场景每个模型 1 个完整视频；失败案例额外保留。

---

## 8. 数据质量检查

每个 run 结束立即检查：

- `.rlaim` 记录数 ≈ `时长 × 100`（±1%）；
- 循环 dt：mean≈10 ms，max 不应出现长时间断档；
- `infer_us` p99 记录；
- `fire_cmd` 相邻上升沿 ≥50 ms；
- `pitch_des_rad` 在软限位内；
- `fallback` 计数；
- `obs[54]` 新帧率、`obs[55]` 视觉年龄；
- 发弹数 vs CSV 行数一致；
- 视频与 run 对齐；
- 模型 SHA 与 meta 一致。

---

## 9. 分析命令与最小脚本

```bash
# 黑匣子概览
python deploy_cpp/tools/replay_log.py run_.../flight_v2s2_static3m.rlaim

# 逐发 CSV 汇总（示例）
python - <<'PY'
import pandas as pd
df = pd.read_csv("shots_v2s2_static3m.csv")
for (model, scenario), g in df.groupby(["model_role", "scenario"]):
    print(model, scenario, "shots", len(g), "hit", g.referee_hit.mean())
PY
```

分析输出至少包含：

- 每模型/场景 Hit、HPS、Err、发弹数；
- 安全合规表；
- gate 翻转率（3–5 rad/s 场景）；
- lead/est 转速统计；
- 失败案例列表（run_id、shot_id、视频时间）。

---

## 10. 保存与保留

- 原始 `.rlaim`、CSV、视频、meta 至少保留到 P2 决策完成；
- 不要只保留汇总 CSV；原始日志是复盘依据；
- 失败 run 也保留，不得只保留成功样本；
- 日志中不含个人敏感信息；操作员用缩写/工号。
