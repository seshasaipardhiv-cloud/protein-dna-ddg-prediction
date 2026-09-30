"""
Stage 73 - Script 01: Absolute Governance & Benchmark Verification
Establishes the governance contracts for Stage 73:
  - Immutable champion: Stage 66
  - Benchmark sample count: N = 976
  - Unseen PDB complexes: 93
  - Benchmark SST: 1444.0118
  - Stage 66 Benchmark SSE: 1019.7787 (R^2 = 0.293788)
  - Primary Target: Capital R^2 >= 0.400000 (SSE <= 866.4071, reduction >= 153.3716)
  - Formula: R^2 = 1 - SSE / 1444.0118 (Never use Pearson r^2)
Outputs:
  results/stage73/stage73_governance.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 73 - Step 01: Absolute Governance & Baseline Verification ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    # Verify Stage 66 baseline predictions
    s66_path = "results/stage66/STAGE66_PREDICTIONS.csv"
    assert os.path.exists(s66_path), f"Missing {s66_path}"
    df_s66 = pd.read_csv(s66_path)
    
    assert len(df_s66) == 976, f"Expected 976 mutations, got {len(df_s66)}"
    n_complexes = df_s66['complex_id'].nunique()
    assert n_complexes == 93, f"Expected 93 unseen complexes, got {n_complexes}"
    
    y_true = df_s66['y_true'].values
    y_s66 = df_s66['y_stage66'].values
    
    sst = 1444.0118
    sse_s66 = float(np.sum((y_true - y_s66)**2))
    r2_s66 = 1.0 - sse_s66 / sst
    mae_s66 = float(np.mean(np.abs(y_true - y_s66)))
    rmse_s66 = float(np.sqrt(np.mean((y_true - y_s66)**2)))
    
    assert abs(sse_s66 - 1019.7787) < 0.01, f"Stage 66 SSE mismatch: {sse_s66}"
    assert abs(r2_s66 - 0.293788) < 1e-4, f"Stage 66 R^2 mismatch: {r2_s66}"
    
    governance = {
        "stage": 73,
        "system_name": "Stage 73 Extreme-Event Energy Field + Conditional Tail Distribution + Expert Copula + Conformal Selective Transport",
        "frozen_benchmark": {
            "n_samples": 976,
            "n_complexes": 93,
            "sst": sst,
            "stage66_sse": sse_s66,
            "stage66_r2": r2_s66,
            "stage66_mae": mae_s66,
            "stage66_rmse": rmse_s66
        },
        "target_requirements": {
            "target_capital_r2": 0.400000,
            "target_maximum_sse": 866.4071,
            "target_sse_reduction": 153.3716,
            "stretch_target_r2": 0.450000
        },
        "governance_rules": [
            "Stage 66 is the immutable official champion.",
            "Never use Pearson r^2 as R^2.",
            "Zero benchmark label leakage.",
            "All thresholds, quantiles, and conformal parameters must be calibrated strictly on development data.",
            "Selective transport must be evaluated under complete-complex GroupKFold."
        ]
    }
    
    out_file = "results/stage73/stage73_governance.json"
    with open(out_file, "w") as f:
        json.dump(governance, f, indent=2)
        
    print(f"  Stage 66 Verified: SSE = {sse_s66:.4f}, R² = {r2_s66:.6f}, N = {len(df_s66)}, Complexes = {n_complexes}")
    print(f"  Target: SSE <= {governance['target_requirements']['target_maximum_sse']:.4f} (R² >= 0.400000)")
    print(f"  Saved governance: {out_file}")

if __name__ == "__main__":
    main()
