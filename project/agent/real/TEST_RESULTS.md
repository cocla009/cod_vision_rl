# 实机 C++20 测试与验证结果

最后更新：2026-12-14（CST）  
状态：**未部署；P1 实机测试暂停**。以下是离线/开发机验证，不是实车结果。

## 1. 当前 78 维契约与构建

- `deploy_cpp/include/types.hpp`：`kActorObsDim=78`，`VisionPacket` 含 plate1/2/3；`BlackBoxRecord` 410 B/条。
- `cmake --build deploy_cpp/build -j4`：PASS（dry-run，开发机）。
- `tests/test_pipeline.py`：PASS。

## 2. `.rlaim` 78 维回放

```bash
./deploy_cpp/build/rm_rl_aim --bench 30 --log /tmp/test_78.rlaim
python deploy_cpp/tools/replay_log.py /tmp/test_78.rlaim
```

- `Loaded 30 records (12.0 KB)`；
- `Loop dt mean=10.002 ms, std=0.103 ms, max=10.167 ms`；
- `Fires=0, Fallbacks=0`；
- 格式：`<Iqf78f3f15fffBB`，410 B/条；PASS。

## 3. 候选模型（未部署）

- v2s2：`runs/l40s_v8_exp013/lead_head_v2s2.onnx`（78 维，SHA `d4b5f60e…`）；
- fallback：`runs/l40s_v8_exp006/1175_top3pad.onnx`（78 维填充，SHA `eb184754…`）；
- v2s2 ONNX 导出 parity：`max_abs_diff=1.07e-06`；
- 尚未在 M9 Pro 做真实 OpenVINO 一致性/延迟，也未做实车测试。

## 4. 待执行（P1 暂停）

- M9 Pro `-DUSE_OPENVINO=ON` 真实 ONNX 一致性 + p99 延迟；
- 相机标定、78 维 tri-plate 排序/PnP 核验；
- MCU 1 kHz 串口/串级 PID 联调；
- 按 `P1_REAL_TEST_PROTOCOL.md` 的静态/平移/小陀螺实弹测试（当前暂停）。

## 5. 历史

2026-12-11 的 60 维 v7 构建/回放记录已废弃；当前以 78 维为准。B-1A/Belief-POMDP 历史归档在 `project/agent/sim/archive/` 与 `runs/l40s_v7/audit/post_f_pending/`。
