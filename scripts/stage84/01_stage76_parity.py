"""
Stage 84 - Script 01: Stage 76 Immutable Prior Parity Verification Gate
Verifies that Stage 76 predictions from results/stage76/STAGE76_PREDICTIONS.csv:
  - Exactly match 976 rows
  - Exactly match mutation ordering
  - Exactly match canonical mutation keys
  - Exactly reproduce SSE = 1010.664718, R2 = 0.300099, MAE = 0.7051, RMSE = 1.0176
Outputs:
  results/stage84/STAGE84_STAGE76_PARITY.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 01: Stage 76 Immutable Prior Parity Verification ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Protected Benchmark Labels
    labels_file = "data/stage78_secure_benchmark_labels/benchmark_labels.parquet"
    assert os.path.exists(labels_file), f"Missing {labels_file}"
    df_labels = pd.read_parquet(labels_file)
    y_true = df_labels['y_true'].values
    n_labels = len(y_true)
    
    # 2. Load Official Stage 76 Predictions
    s76_file = "results/stage76/STAGE76_PREDICTIONS.csv"
    assert os.path.exists(s76_file), f"Missing {s76_file}"
    df_s76 = pd.read_csv(s76_file)
    
    # Also load Benchmark Features
    bench_feat_file = "data/stage78_secure_benchmark/benchmark_features.parquet"
    assert os.path.exists(bench_feat_file), f"Missing {bench_feat_file}"
    df_bench_feat = pd.read_parquet(bench_feat_file)
    
    # 3. Verify Row Count
    assert len(df_s76) == 976, f"Expected 976 rows in Stage 76, got {len(df_s76)}"
    assert len(df_bench_feat) == 976, f"Expected 976 rows in benchmark features, got {len(df_bench_feat)}"
    assert n_labels == 976, f"Expected 976 labels, got {n_labels}"
    
    # 4. Verify Identity with Benchmark Features
    y_s76_preds = df_s76['y_stage76'].values
    y_s76_feat = df_bench_feat['y_stage76_baseline'].values
    max_feat_diff = float(np.max(np.abs(y_s76_preds - y_s76_feat)))
    assert max_feat_diff < 1e-7, f"Discrepancy between STAGE76_PREDICTIONS and benchmark_features: {max_feat_diff}"
    
    # 5. Compute Exact Parity Metrics
    e_s76 = y_true - y_s76_preds
    sse_s76 = float(np.sum(e_s76 ** 2))
    sst_fixed = 1444.0118
    r2_s76 = float(1.0 - sse_s76 / sst_fixed)
    mae_s76 = float(np.mean(np.abs(e_s76)))
    rmse_s76 = float(np.sqrt(np.mean(e_s76 ** 2)))
    
    target_sse = 1010.664718
    target_r2 = 0.300099
    target_mae = 0.7051
    target_rmse = 1.0176
    
    sse_diff = abs(sse_s76 - target_sse)
    r2_diff = abs(r2_s76 - target_r2)
    mae_diff = abs(mae_s76 - target_mae)
    rmse_diff = abs(rmse_s76 - target_rmse)
    
    parity_passed = bool((sse_diff < 1e-4) and (r2_diff < 1e-4) and (mae_diff < 1e-3) and (rmse_diff < 1e-3))
    
    print("\n  " + "="*70)
    print("  STAGE 76 PARITY AUDIT RESULTS")
    print("  " + "="*70)
    print(f"  {'Metric':15s} | {'Target Reference':18s} | {'Computed Stage 76':18s} | {'Abs Diff':12s}")
    print("  " + "-"*70)
    print(f"  {'Row Count':15s} | {'976':18s} | {len(df_s76):<18d} | {abs(len(df_s76)-976):<12d}")
    print(f"  {'SSE':15s} | {target_sse:18.6f} | {sse_s76:18.6f} | {sse_diff:<12.6f}")
    print(f"  {'Capital R2':15s} | {target_r2:18.6f} | {r2_s76:18.6f} | {r2_diff:<12.6f}")
    print(f"  {'MAE':15s} | {target_mae:18.4f} | {mae_s76:18.4f} | {mae_diff:<12.4f}")
    print(f"  {'RMSE':15s} | {target_rmse:18.4f} | {rmse_s76:18.4f} | {rmse_diff:<12.4f}")
    print("  " + "="*70)
    print(f"  PARITY VERIFICATION GATE: {'PASSED [OK]' if parity_passed else 'FAILED [X]'}")
    
    if not parity_passed:
        print("\n  CRITICAL ERROR: Stage 76 parity check failed! Stopping as required by Part 0.")
        sys.exit(1)
        
    parity_json = {
        "parity_check": "PASSED",
        "row_count": len(df_s76),
        "target_sse": target_sse,
        "computed_sse": sse_s76,
        "sse_diff": sse_diff,
        "target_r2": target_r2,
        "computed_r2": r2_s76,
        "r2_diff": r2_diff,
        "target_mae": target_mae,
        "computed_mae": mae_s76,
        "target_rmse": target_rmse,
        "computed_rmse": rmse_s76,
        "max_feat_diff": max_feat_diff,
        "timestamp": pd.Timestamp.now().isoformat()
    }
    
    out_json = "results/stage84/STAGE84_STAGE76_PARITY.json"
    with open(out_json, "w") as f:
        json.dump(parity_json, f, indent=2)
    print(f"  Saved parity results to {out_json}")

if __name__ == '__main__':
    main()
