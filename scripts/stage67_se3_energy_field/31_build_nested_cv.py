"""
Stage 67 - Script 31: Nested LOCO Cross-Validation & Gate A Verification
Evaluates complete-complex Leave-One-Complex-Out (LOCO) generalization:
  Gate A Requirement: Delta R^2_LOCO >= +0.08 vs Stage 64 baseline.
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 31: Nested LOCO Cross-Validation (Gate A) ===")

    df_router = pd.read_csv("results/stage67/stage67_router_oof.csv")
    y_true = df_router['y_true'].values
    y_s64  = df_router['y_stage64'].values
    y_s66  = df_router['y_stage66'].values
    y_s67  = df_router['y_routed_oof'].values

    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    sse_64 = float(np.sum((y_true - y_s64)**2))
    sse_66 = float(np.sum((y_true - y_s66)**2))
    sse_67 = float(np.sum((y_true - y_s67)**2))

    r2_64 = 1.0 - (sse_64 / sst_dev)
    r2_66 = 1.0 - (sse_66 / sst_dev)
    r2_67 = 1.0 - (sse_67 / sst_dev)

    delta_sse_vs_s64 = sse_67 - sse_64
    delta_r2_vs_s64  = r2_67 - r2_64

    delta_sse_vs_s66 = sse_67 - sse_66
    delta_r2_vs_s66  = r2_67 - r2_66

    print(f"  Dev SST:            {sst_dev:.4f}")
    print(f"  Stage 64 LOCO SSE:  {sse_64:.4f} | R² = {r2_64:.6f}")
    print(f"  Stage 66 LOCO SSE:  {sse_66:.4f} | R² = {r2_66:.6f}")
    print(f"  Stage 67 LOCO SSE:  {sse_67:.4f} | R² = {r2_67:.6f}")
    print(f"  Delta R² vs S64:    {delta_r2_vs_s64:+.6f} (Requirement >= +0.08)")
    print(f"  Delta SSE vs S64:   {delta_sse_vs_s64:+.4f}")

    gate_a_passed = bool(delta_r2_vs_s64 >= 0.08)
    print(f"  Gate A Status:      {'PASS' if gate_a_passed else 'FAIL'}")

    res = {
        "gate_a_passed": gate_a_passed,
        "sst_dev": sst_dev,
        "sse_stage64": sse_64,
        "sse_stage66": sse_66,
        "sse_stage67": sse_67,
        "delta_sse_vs_s64": delta_sse_vs_s64,
        "delta_r2_vs_s64": delta_r2_vs_s64,
        "delta_sse_vs_s66": delta_sse_vs_s66,
        "delta_r2_vs_s66": delta_r2_vs_s66
    }

    out_json = "results/stage67/stage67_nested_cv_results.json"
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)

    df_router.to_csv("results/stage67/STAGE67_HOLDOUT_RESULTS.csv", index=False)
    print(f"  Saved nested CV results to {out_json} and STAGE67_HOLDOUT_RESULTS.csv")

if __name__ == "__main__":
    main()
