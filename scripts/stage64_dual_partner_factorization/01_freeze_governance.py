"""
Stage 64 - Script 01: Freeze Governance
Locks Stage 62 as the immutable baseline. Benchmark access denied until Step 35.
"""
import os, json, hashlib
import numpy as np, pandas as pd

def main():
    print("=== Stage 64 - Step 01: Freeze Governance ===")

    s62_result_path = "results/stage62/STAGE62_RESULT.json"
    s62_pred_path   = "results/stage62/STAGE62_PREDICTIONS.csv"
    s62_config_path = "results/stage62/STAGE62_FROZEN_CONFIG.json"
    assert os.path.exists(s62_result_path)
    assert os.path.exists(s62_pred_path)

    with open(s62_result_path) as f:
        s62 = json.load(f)

    r2_62  = s62["stage62"]["R2"]
    sse_62 = s62["stage62"]["SSE"]
    sst    = s62["SST"]
    assert abs(r2_62  - 0.285990) < 1e-4, f"R2 mismatch: {r2_62}"
    assert abs(sse_62 - 1031.0395) < 0.01, f"SSE mismatch: {sse_62}"
    assert abs(sst    - 1444.0118) < 0.01

    df62 = pd.read_csv(s62_pred_path)
    pred_hash = hashlib.sha256(df62['y_stage62'].values.tobytes()).hexdigest()

    gov = {
        "stage": 64,
        "baseline_stage": 62,
        "baseline_r2":  r2_62,
        "baseline_sse": sse_62,
        "sst": sst,
        "N_benchmark": int(len(df62)),
        "N_complexes_benchmark": int(df62['complex_id'].nunique()),
        "stage62_pred_hash": pred_hash,
        "BENCHMARK_ACCESS_ALLOWED": False,
        "note": "Access locked until 35_freeze_config.py after ΔR²_OOF ≥ 0.005"
    }
    os.makedirs("results/stage64", exist_ok=True)
    with open("results/stage64/stage64_governance.json", "w") as f:
        json.dump(gov, f, indent=2)

    print(f"  Stage 62 baseline: R²={r2_62:.6f}, SSE={sse_62:.4f}")
    print(f"  Pred hash: {pred_hash[:16]}...")
    print(f"  Benchmark access: LOCKED")

if __name__ == "__main__":
    main()
