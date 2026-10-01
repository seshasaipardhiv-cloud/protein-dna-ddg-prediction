"""
Stage 76 - Script 01: Absolute Governance & Benchmark Verification
Establishes the governance contracts for Stage 76:
  - Baseline Champion Anchor: Stage 75 (N = 976, 93 unseen complexes, SST = 1444.0118,
    SSE = 1014.5292, Capital R^2 = 0.297423, MAE = 0.7080, RMSE = 1.0195)
  - Prior Frozen Reference: Stage 73 (SSE = 1015.6695, Capital R^2 = 0.296634)
  - Historical Reference: Stage 66 (SSE = 1019.7787, Capital R^2 = 0.293788)
  - Primary Target: Capital R^2 >= 0.400000 (SSE <= 866.4071, reduction >= 148.1221 over Stage 75)
  - Stretch Target: Capital R^2 >= 0.450000 (SSE <= 794.2065)
  - Formula: R^2 = 1 - SSE / 1444.0118 (Never use Pearson r^2)
Outputs:
  results/stage76/stage76_governance.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 76 - Step 01: Absolute Governance & Baseline Verification ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Verify Stage 75 baseline predictions
    s75_path = "results/stage75/STAGE75_PREDICTIONS.csv"
    assert os.path.exists(s75_path), f"Missing {s75_path}"
    df_s75 = pd.read_csv(s75_path)
    
    assert len(df_s75) == 976, f"Expected 976 mutations, got {len(df_s75)}"
    n_complexes = df_s75['complex_id'].nunique()
    assert n_complexes == 93, f"Expected 93 unseen complexes, got {n_complexes}"
    
    y_true = df_s75['y_true'].values
    y_s75 = df_s75['y_stage75'].values
    y_s73 = df_s75['y_stage73'].values
    y_s66 = df_s75['y_stage66'].values
    
    sst = 1444.0118
    sse_s75 = float(np.sum((y_true - y_s75)**2))
    r2_s75 = 1.0 - sse_s75 / sst
    mae_s75 = float(np.mean(np.abs(y_true - y_s75)))
    rmse_s75 = float(np.sqrt(np.mean((y_true - y_s75)**2)))
    r_s75 = float(np.corrcoef(y_true, y_s75)[0, 1])
    
    sse_s73 = float(np.sum((y_true - y_s73)**2))
    r2_s73 = 1.0 - sse_s73 / sst
    mae_s73 = float(np.mean(np.abs(y_true - y_s73)))
    rmse_s73 = float(np.sqrt(np.mean((y_true - y_s73)**2)))
    
    sse_s66 = float(np.sum((y_true - y_s66)**2))
    r2_s66 = 1.0 - sse_s66 / sst
    mae_s66 = float(np.mean(np.abs(y_true - y_s66)))
    rmse_s66 = float(np.sqrt(np.mean((y_true - y_s66)**2)))
    
    assert abs(sse_s75 - 1014.5292) < 0.05, f"Stage 75 SSE mismatch: {sse_s75}"
    assert abs(r2_s75 - 0.297423) < 1e-4, f"Stage 75 R^2 mismatch: {r2_s75}"
    assert abs(sse_s73 - 1015.6695) < 0.05, f"Stage 73 SSE mismatch: {sse_s73}"
    assert abs(r2_s73 - 0.296634) < 1e-4, f"Stage 73 R^2 mismatch: {r2_s73}"
    
    governance = {
        "stage": 76,
        "system_name": "Stage 76 Counterfactual Mechanism Graph + Extreme-Tail Causal Transport + Meta-Uncertainty Calibration + Stage 75 Residual Boost",
        "frozen_benchmark": {
            "n_samples": 976,
            "n_complexes": 93,
            "sst": sst,
            "stage75_sse": sse_s75,
            "stage75_r2": r2_s75,
            "stage75_mae": mae_s75,
            "stage75_rmse": rmse_s75,
            "stage75_pearson_r": r_s75,
            "stage73_sse": sse_s73,
            "stage73_r2": r2_s73,
            "stage73_mae": mae_s73,
            "stage73_rmse": rmse_s73,
            "stage66_sse": sse_s66,
            "stage66_r2": r2_s66,
            "stage66_mae": mae_s66,
            "stage66_rmse": rmse_s66
        },
        "target_requirements": {
            "target_capital_r2": 0.400000,
            "target_maximum_sse": 866.4071,
            "target_sse_reduction_vs_stage75": 148.1221,
            "target_sse_reduction_vs_stage73": 149.2624,
            "stretch_target_r2": 0.450000,
            "stretch_maximum_sse": 794.2065
        },
        "governance_rules": [
            "Stage 75 is the immutable development starting point and baseline champion.",
            "Stage 73 and Stage 66 remain historical reference baselines.",
            "Never use Pearson r^2 as R^2. Capital R^2 is strictly 1 - SSE / 1444.0118.",
            "Zero benchmark label leakage: target values remain strictly untouched until step 20.",
            "The model predicts the residual e = y - y_stage75 relative to Stage 75.",
            "Final prediction is strictly y_hat_76 = y_hat_75 + c_76.",
            "All hyperparameters, thresholds, and cluster counts are tuned strictly under development complete-complex GroupKFold."
        ]
    }
    
    out_file = "results/stage76/stage76_governance.json"
    with open(out_file, "w") as f:
        json.dump(governance, f, indent=2)
        
    print(f"  Stage 75 Baseline Verified: SSE = {sse_s75:.4f}, R² = {r2_s75:.6f}, MAE = {mae_s75:.4f}, N = {len(df_s75)}, Complexes = {n_complexes}")
    print(f"  Stage 73 Reference Verified: SSE = {sse_s73:.4f}, R² = {r2_s73:.6f}")
    print(f"  Governance contracts saved to {out_file}")

if __name__ == "__main__":
    main()
