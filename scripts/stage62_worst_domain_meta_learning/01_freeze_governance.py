"""
Stage 62 - Script 01: Freeze Governance
Verifies Stage 59 as the immutable baseline and locks benchmark access.
"""

import json
import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 01: Freeze Governance ===")
    
    # Load Stage 59 predictions
    s59_pred_path = "results/stage59/STAGE59_PREDICTIONS.csv"
    assert os.path.exists(s59_pred_path), f"Missing {s59_pred_path}"
    
    s59_df = pd.read_csv(s59_pred_path)
    N = len(s59_df)
    n_complexes = s59_df['complex_id'].nunique()
    
    # Compute Stage 59 metrics
    y_true = s59_df['y_true'].values
    y_pred = s59_df['y_stage59'].values
    
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = 1444.0118
    r2 = 1.0 - (sse / sst)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    
    print(f"Stage 59 Benchmark Verification:")
    print(f"  N = {N} mutations across {n_complexes} complexes")
    print(f"  SSE = {sse:.4f}")
    print(f"  R2  = {r2:.6f}")
    print(f"  MAE = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    
    assert abs(r2 - 0.281894) < 1e-4, f"Stage 59 R2 mismatch: {r2} vs 0.281894"
    assert abs(sse - 1036.9542) < 0.1, f"Stage 59 SSE mismatch: {sse} vs 1036.9542"
    
    governance = {
        "stage": 62,
        "baseline_model": "Stage 59",
        "benchmark_mutations": N,
        "benchmark_complexes": n_complexes,
        "SST": sst,
        "stage59_SSE": sse,
        "stage59_R2": r2,
        "stage59_MAE": mae,
        "stage59_RMSE": rmse,
        "primary_target_R2": 0.290,
        "stretch_target_R2": 0.300,
        "primary_target_SSE": 1025.928,
        "stretch_target_SSE": 1011.000,
        "BENCHMARK_ACCESS_ALLOWED": False,
        "status": "FROZEN_LOCKED"
    }
    
    os.makedirs("results/stage62", exist_ok=True)
    gov_file = "results/stage62/governance_status.json"
    with open(gov_file, "w") as f:
        json.dump(governance, f, indent=2)
    print(f"Saved governance status to {gov_file}")
    print("Benchmark access is strictly LOCKED.")

if __name__ == "__main__":
    main()
