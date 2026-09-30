"""
Stage 74 - Script 01: Absolute Governance & Benchmark Verification
Establishes the governance contracts for Stage 74:
  - Immutable reference teacher: Stage 66
  - Benchmark sample count: N = 976
  - Unseen PDB complexes: 93
  - Benchmark SST: 1444.0118
  - Stage 66 Benchmark SSE: 1019.7787 (R^2 = 0.293788, MAE = 0.7131, RMSE = 1.0222)
  - Stage 73 provisional benchmark: SSE = 1015.6695 (R^2 = 0.296634, dSSE = -4.1092)
  - Primary Target: Capital R^2 >= 0.400000 (SSE <= 866.4071, reduction >= 153.3716 over Stage 66)
  - Formula: R^2 = 1 - SSE / 1444.0118 (Never use Pearson r^2)
Outputs:
  results/stage74/stage74_governance.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 74 - Step 01: Absolute Governance & Baseline Verification ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Verify Stage 66 baseline predictions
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
    
    # 2. Verify Stage 73 baseline predictions
    s73_path = "results/stage73/STAGE73_PREDICTIONS.csv"
    assert os.path.exists(s73_path), f"Missing {s73_path}"
    df_s73 = pd.read_csv(s73_path)
    assert len(df_s73) == 976, f"Expected 976 mutations in Stage 73, got {len(df_s73)}"
    y_s73 = df_s73['y_stage73'].values
    sse_s73 = float(np.sum((y_true - y_s73)**2))
    r2_s73 = 1.0 - sse_s73 / sst
    mae_s73 = float(np.mean(np.abs(y_true - y_s73)))
    rmse_s73 = float(np.sqrt(np.mean((y_true - y_s73)**2)))
    assert abs(sse_s73 - 1015.6695) < 0.05, f"Stage 73 SSE mismatch: {sse_s73}"
    
    governance = {
        "stage": 74,
        "system_name": "Stage 74 Transductive Complex Error Field + Pairwise Mutation Contrasts + Latent Complex Calibration + Tail-Safe Relative Transport",
        "frozen_benchmark": {
            "n_samples": 976,
            "n_complexes": 93,
            "sst": sst,
            "stage66_sse": sse_s66,
            "stage66_r2": r2_s66,
            "stage66_mae": mae_s66,
            "stage66_rmse": rmse_s66,
            "stage73_sse": sse_s73,
            "stage73_r2": r2_s73,
            "stage73_mae": mae_s73,
            "stage73_rmse": rmse_s73
        },
        "target_requirements": {
            "target_capital_r2": 0.400000,
            "target_maximum_sse": 866.4071,
            "target_sse_reduction": 153.3716,
            "stretch_target_r2": 0.450000
        },
        "governance_rules": [
            "Stage 66 is the immutable reference teacher and anchor.",
            "Never use Pearson r^2 as R^2. Capital R^2 is strictly 1 - SSE / 1444.0118.",
            "Zero benchmark label leakage: target values remain strictly untouched until frozen evaluation.",
            "Leave-one-mutation-out context: context for mutation i must strictly exclude mutation i itself.",
            "Pairwise contrasts must be constructed strictly within training complexes during development.",
            "Relative corrections must be anchored to Stage 66 via regularized graph Laplacian consensus."
        ]
    }
    
    out_file = "results/stage74/stage74_governance.json"
    with open(out_file, "w") as f:
        json.dump(governance, f, indent=2)
        
    print(f"  Stage 66 Verified: SSE = {sse_s66:.4f}, R² = {r2_s66:.6f}, N = {len(df_s66)}, Complexes = {n_complexes}")
    print(f"  Stage 73 Verified: SSE = {sse_s73:.4f}, R² = {r2_s73:.6f}, dSSE = {sse_s73 - sse_s66:+.4f}")
    print(f"  Primary Target: SSE <= {governance['target_requirements']['target_maximum_sse']:.4f} (R² >= 0.400000)")
    print(f"  Saved governance: {out_file}")

if __name__ == "__main__":
    main()
