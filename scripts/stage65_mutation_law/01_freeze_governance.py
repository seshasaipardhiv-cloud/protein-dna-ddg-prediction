"""
Stage 65 - Script 01: Freeze Governance
Locks Stage 64 as the immutable baseline.
Benchmark access is strictly sealed until Step 38.
"""
import os
import json
import hashlib
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 01: Freeze Governance ===")

    s64_result_path = "results/stage64/STAGE64_RESULT.json"
    s64_pred_path   = "results/stage64/STAGE64_PREDICTIONS.csv"
    s64_config_path = "results/stage64/STAGE64_FROZEN_CONFIG.json"

    assert os.path.exists(s64_result_path), f"Missing {s64_result_path}"
    assert os.path.exists(s64_pred_path), f"Missing {s64_pred_path}"

    with open(s64_result_path) as f:
        s64 = json.load(f)

    b = s64["benchmark"]
    r2_64  = b["stage64"]["R2"]
    sse_64 = b["stage64"]["SSE"]
    sst    = b["SST"]

    assert abs(r2_64  - 0.289656) < 1e-4, f"R2 mismatch: {r2_64}"
    assert abs(sse_64 - 1025.7452) < 0.01, f"SSE mismatch: {sse_64}"
    assert abs(sst    - 1444.0118) < 0.01

    df64 = pd.read_csv(s64_pred_path)
    pred_hash = hashlib.sha256(df64['y_stage64'].values.tobytes()).hexdigest()

    gov = {
        "stage": 65,
        "title": "Zero-Shot Mutation-Law Reconstruction Engine",
        "baseline_stage": 64,
        "baseline_r2":  r2_64,
        "baseline_sse": sse_64,
        "sst": sst,
        "N_benchmark": int(len(df64)),
        "N_complexes_benchmark": int(df64['complex_id'].nunique()),
        "stage64_pred_hash": pred_hash,
        "BENCHMARK_ACCESS_ALLOWED": False,
        "target_r2_min": 0.330,
        "target_r2_primary": 0.350,
        "target_r2_stretch": 0.370,
        "note": "Benchmark locked until 38_final_freeze.py after all development gates pass."
    }

    os.makedirs("results/stage65", exist_ok=True)
    with open("results/stage65/stage65_governance.json", "w") as f:
        json.dump(gov, f, indent=2)

    print(f"  Stage 64 baseline: R² = {r2_64:.6f}, SSE = {sse_64:.4f}")
    print(f"  Benchmark mutations: {len(df64)} across {df64['complex_id'].nunique()} complexes")
    print(f"  Target: R² >= 0.350 (min >= 0.330, stretch >= 0.370)")
    print(f"  Benchmark access: STRICTLY LOCKED")

if __name__ == "__main__":
    main()
