"""
Stage 63 - Script 01: Freeze Governance
Verifies Stage 62 as the immutable baseline and locks benchmark access.
"""

import json
import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 01: Freeze Governance ===")
    
    # Load Stage 62 predictions
    s62_pred_path = "results/stage62/STAGE62_PREDICTIONS.csv"
    assert os.path.exists(s62_pred_path), f"Missing {s62_pred_path}"
    
    s62_df = pd.read_csv(s62_pred_path)
    N = len(s62_df)
    n_complexes = s62_df['complex_id'].nunique()
    
    y_true = s62_df['y_true'].values
    y_pred = s62_df['y_stage62'].values
    
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = 1444.0118
    r2 = 1.0 - (sse / sst)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    pearson_r = float(np.corrcoef(y_pred, y_true)[0, 1])
    
    print(f"Stage 62 Benchmark Verification:")
    print(f"  N = {N} mutations across {n_complexes} complexes")
    print(f"  SSE = {sse:.4f}")
    print(f"  R2  = {r2:.6f}")
    print(f"  MAE = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  Pearson r = {pearson_r:.4f}")
    
    assert abs(r2 - 0.285990) < 1e-4, f"Stage 62 R2 mismatch: {r2} vs 0.285990"
    assert abs(sse - 1031.0395) < 0.1, f"Stage 62 SSE mismatch: {sse} vs 1031.0395"
    
    governance = {
        "stage": 63,
        "baseline_model": "Stage 62",
        "benchmark_mutations": N,
        "benchmark_complexes": n_complexes,
        "SST": sst,
        "stage62_SSE": sse,
        "stage62_R2": r2,
        "stage62_MAE": mae,
        "stage62_RMSE": rmse,
        "stage62_pearson_r": pearson_r,
        "primary_target_R2": 0.295,
        "stretch_target_R2": 0.300,
        "primary_target_SSE": 1018.149,
        "stretch_target_SSE": 1011.000,
        "BENCHMARK_ACCESS_ALLOWED": False,
        "status": "FROZEN_LOCKED"
    }
    
    os.makedirs("results/stage63", exist_ok=True)
    gov_file = "results/stage63/governance_status.json"
    with open(gov_file, "w") as f:
        json.dump(governance, f, indent=2)
    print(f"Saved governance status to {gov_file}")
    print("Benchmark access is strictly LOCKED.")

if __name__ == "__main__":
    main()
