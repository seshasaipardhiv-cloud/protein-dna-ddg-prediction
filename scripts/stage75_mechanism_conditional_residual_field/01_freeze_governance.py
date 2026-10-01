"""
Stage 75 - Script 01: Absolute Governance & Benchmark Verification
Establishes the governance contracts for Stage 75:
  - Immutable development anchor: Stage 73
  - Benchmark sample count: N = 976
  - Unseen PDB complexes: 93
  - Benchmark SST: 1444.0118
  - Stage 73 Benchmark SSE: 1015.6695 (Capital R^2 = 0.296634, MAE = 0.7095, RMSE = 1.0201)
  - Stage 66 Reference SSE: 1019.7787 (Capital R^2 = 0.293788)
  - Stage 74 Rejection: SSE = 1019.3892 (rejected, not used as anchor)
  - Primary Target: Capital R^2 >= 0.400000 (SSE <= 866.4071, reduction >= 149.2624 over Stage 73)
  - Formula: R^2 = 1 - SSE / 1444.0118 (Never use Pearson r^2)
Outputs:
  results/stage75/stage75_governance.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 75 - Step 01: Absolute Governance & Baseline Verification ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    # 1. Verify Stage 73 frozen benchmark predictions
    s73_path = "results/stage73/STAGE73_PREDICTIONS.csv"
    assert os.path.exists(s73_path), f"Missing {s73_path}"
    df_s73 = pd.read_csv(s73_path)
    
    assert len(df_s73) == 976, f"Expected 976 mutations, got {len(df_s73)}"
    n_complexes = df_s73['complex_id'].nunique()
    assert n_complexes == 93, f"Expected 93 unseen complexes, got {n_complexes}"
    
    y_true = df_s73['y_true'].values
    y_s73 = df_s73['y_stage73'].values
    y_s66 = df_s73['y_stage66'].values
    
    sst = 1444.0118
    sse_s73 = float(np.sum((y_true - y_s73)**2))
    r2_s73 = 1.0 - sse_s73 / sst
    mae_s73 = float(np.mean(np.abs(y_true - y_s73)))
    rmse_s73 = float(np.sqrt(np.mean((y_true - y_s73)**2)))
    r_s73 = float(np.corrcoef(y_true, y_s73)[0, 1])
    
    sse_s66 = float(np.sum((y_true - y_s66)**2))
    r2_s66 = 1.0 - sse_s66 / sst
    mae_s66 = float(np.mean(np.abs(y_true - y_s66)))
    rmse_s66 = float(np.sqrt(np.mean((y_true - y_s66)**2)))
    
    assert abs(sse_s73 - 1015.6695) < 0.05, f"Stage 73 SSE mismatch: {sse_s73}"
    assert abs(r2_s73 - 0.296634) < 1e-4, f"Stage 73 R^2 mismatch: {r2_s73}"
    
    # 2. Check Stage 74 rejection status
    s74_path = "results/stage74/STAGE74_PREDICTIONS.csv"
    if os.path.exists(s74_path):
        df_s74 = pd.read_csv(s74_path)
        sse_s74 = float(np.sum((y_true - df_s74['y_stage74'].values)**2))
        print(f"  Stage 74 Rejection Confirmed: SSE = {sse_s74:.4f} (degraded vs Stage 73: {sse_s74 - sse_s73:+.4f})")
    
    governance = {
        "stage": 75,
        "system_name": "Stage 75 Mechanism-Conditional Mixture of Residual Laws + Extreme-Tail Specialists + Counterfactual State-Delta Field + OOD Robust Fusion",
        "frozen_benchmark": {
            "n_samples": 976,
            "n_complexes": 93,
            "sst": sst,
            "stage73_sse": sse_s73,
            "stage73_r2": r2_s73,
            "stage73_mae": mae_s73,
            "stage73_rmse": rmse_s73,
            "stage73_pearson_r": r_s73,
            "stage66_sse": sse_s66,
            "stage66_r2": r2_s66,
            "stage66_mae": mae_s66,
            "stage66_rmse": rmse_s66,
            "stage74_rejected": True
        },
        "target_requirements": {
            "target_capital_r2": 0.400000,
            "target_maximum_sse": 866.4071,
            "target_sse_reduction_vs_stage73": 149.2624,
            "target_sse_reduction_vs_stage66": 153.3716,
            "stretch_target_r2": 0.450000
        },
        "governance_rules": [
            "Stage 73 is the immutable development anchor and baseline champion.",
            "Stage 74 is rejected and MUST NOT be used as the baseline.",
            "Never use Pearson r^2 as R^2. Capital R^2 is strictly 1 - SSE / 1444.0118.",
            "Zero benchmark label leakage: target values remain strictly untouched until frozen evaluation.",
            "The model predicts the residual e = y - y_stage73 relative to Stage 73.",
            "Final prediction is strictly y_hat_75 = y_hat_73 + c_75.",
            "All hyperparameters, thresholds, and cluster counts are tuned strictly under development complete-complex GroupKFold."
        ]
    }
    
    out_file = "results/stage75/stage75_governance.json"
    with open(out_file, "w") as f:
        json.dump(governance, f, indent=2)
        
    print(f"  Stage 73 Frozen Anchor Verified: SSE = {sse_s73:.4f}, R² = {r2_s73:.6f}, MAE = {mae_s73:.4f}, N = {len(df_s73)}, Complexes = {n_complexes}")
    print(f"  Primary Target: SSE <= {governance['target_requirements']['target_maximum_sse']:.4f} (R² >= 0.400000)")
    print(f"  Required SSE Reduction over Stage 73: {governance['target_requirements']['target_sse_reduction_vs_stage73']:.4f} SSE")
    print(f"  Saved governance: {out_file}")

if __name__ == "__main__":
    main()
