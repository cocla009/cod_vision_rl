"""
Offline Decoder & Real2Sim Analyzer for Pure C++20 `.rlaim` Binary Black-Box Logs.
"""
from __future__ import annotations
import argparse
import struct
import numpy as np

# Matches #pragma pack(push, 1) struct BlackBoxRecord in deploy_cpp/include/types.hpp
# magic(I), ts_ns(q), infer_us(f), obs(78f), action(3f), est_pred(15f), yaw_des(f), pitch_des(f), fire(B), fallback(B)
FMT = "<Iqf78f3f15fffBB"
REC_SIZE = struct.calcsize(FMT)


def load_rlaim_log(path: str) -> list[dict]:
    records = []
    with open(path, "rb") as f:
        blob = f.read()
    n = len(blob) // REC_SIZE
    for i in range(n):
        vals = struct.unpack_from(FMT, blob, i * REC_SIZE)
        if vals[0] != 0x524C4149:
            continue
        records.append({
            "ts_ns": vals[1],
            "infer_us": vals[2],
            "obs": np.array(vals[3:81], dtype=np.float32),
            "action": np.array(vals[81:84], dtype=np.float32),
            "est_pred": np.array(vals[84:99], dtype=np.float32),
            "yaw_des": vals[99],
            "pitch_des": vals[100],
            "fire": vals[101],
            "fallback": vals[102],
        })
    return records


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect .rlaim binary flight log")
    p.add_argument("log_path", help="Path to .rlaim file")
    args = p.parse_args()

    recs = load_rlaim_log(args.log_path)
    if not recs:
        print("No valid records found.")
        return

    ts = np.array([r["ts_ns"] for r in recs], dtype=np.int64)
    dts_ms = np.diff(ts) * 1e-6 if len(ts) > 1 else np.array([10.0])
    inf_us = np.array([r["infer_us"] for r in recs])
    fires = sum(r["fire"] for r in recs)
    fallbacks = sum(r["fallback"] for r in recs)

    print(f"Loaded {len(recs)} records ({len(recs)*REC_SIZE/1024:.1f} KB)")
    print(f"  Loop dt   : mean={dts_ms.mean():.3f} ms | std={dts_ms.std():.3f} ms | max={dts_ms.max():.3f} ms")
    print(f"  Infer time: mean={inf_us.mean():.2f} us | p99={np.percentile(inf_us, 99):.2f} us")
    print(f"  Fires={fires} | Fallbacks={fallbacks}")


if __name__ == "__main__":
    main()
