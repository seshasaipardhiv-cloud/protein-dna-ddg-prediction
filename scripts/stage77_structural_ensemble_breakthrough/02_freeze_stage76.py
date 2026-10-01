"""
Stage 77 - Script 02: Reference Freeze & Gap Definition
Locks the Stage 76 provisional champion as the official governance baseline:
  - Benchmark size: N = 976, 93 unseen PDB complexes
  - Total Sum of Squares (SST): 1444.0118
  - Stage 76 Benchmark SSE: 1010.6647 (Capital R^2 = 0.300099)
  - Target Capital R^2: 0.400000 (Maximum SSE: 866.4071)
  - Gap to recover: 144.2576 SSE
Outputs:
  results/stage77/stage77_reference_freeze.json
"""
import os
import json
import hashlib
import numpy as np
import pandas as pd

def compute_sha256(filepath):
    if not os.path.exists(filepath):
        return None
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 77 - Step 02: Reference Freeze & Gap Definition ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    # 1. Load Stage 76 Benchmark Predictions
    s76_pred_path = "results/stage76/STAGE76_PREDICTIONS.csv"
    assert os.path.exists(s76_pred_path), f"Missing {s76_pred_path}"
    df_s76 = pd.read_csv(s76_pred_path)
    assert len(df_s76) == 976, f"Expected 976 rows, got {len(df_s76)}"
    assert df_s76['complex_id'].nunique() == 93, f"Expected 93 complexes, got {df_s76['complex_id'].nunique()}"
    
    y_true = df_s76['y_true'].values
    y_s76 = df_s76['y_stage76'].values
    y_s75 = df_s76['y_stage75'].values
    y_s73 = df_s76['y_stage73'].values
    y_s66 = df_s76['y_stage66'].values
    
    sst = 1444.0118
    sse_s76 = float(np.sum((y_true - y_s76)**2))
    r2_s76 = float(1.0 - sse_s76 / sst)
    mae_s76 = float(np.mean(np.abs(y_true - y_s76)))
    rmse_s76 = float(np.sqrt(np.mean((y_true - y_s76)**2)))
    r_s76 = float(np.corrcoef(y_true, y_s76)[0, 1])
    
    sse_s75 = float(np.sum((y_true - y_s75)**2))
    sse_s73 = float(np.sum((y_true - y_s73)**2))
    sse_s66 = float(np.sum((y_true - y_s66)**2))
    
    target_r2 = 0.400000
    target_max_sse = float(sst * (1.0 - target_r2)) # 866.40708
    gap_sse = float(sse_s76 - target_max_sse)
    
    print(f"  Benchmark Size:       N = 976, Complexes = 93")
    print(f"  Benchmark SST:        {sst:.4f}")
    print(f"  Stage 66 SSE:         {sse_s66:.4f} (R^2 = {1.0 - sse_s66/sst:.6f})")
    print(f"  Stage 73 SSE:         {sse_s73:.4f} (R^2 = {1.0 - sse_s73/sst:.6f})")
    print(f"  Stage 75 SSE:         {sse_s75:.4f} (R^2 = {1.0 - sse_s75/sst:.6f})")
    print(f"  Stage 76 SSE (Anchor):{sse_s76:.4f} (R^2 = {r2_s76:.6f}, MAE = {mae_s76:.4f}, RMSE = {rmse_s76:.4f}, r = {r_s76:.4f})")
    print(f"  Target Capital R^2:   {target_r2:.6f} (Maximum SSE: {target_max_sse:.4f})")
    print(f"  Required Gap:         {gap_sse:.4f} SSE points")
    
    # 2. Cryptographic Checksum
    s76_sha = compute_sha256(s76_pred_path)
    s76_oof_sha = compute_sha256("results/stage76/STAGE76_OOF_PREDICTIONS.csv")
    
    freeze_data = {
        "stage": 77,
        "reference_anchor": "Stage 76",
        "benchmark_metrics": {
            "n_samples": 976,
            "n_complexes": 93,
            "sst": sst,
            "stage66_sse": sse_s66,
            "stage73_sse": sse_s73,
            "stage75_sse": sse_s75,
            "stage76_sse": sse_s76,
            "stage76_capital_r2": r2_s76,
            "stage76_mae": mae_s76,
            "stage76_rmse": rmse_s76,
            "stage76_pearson_r": r_s76
        },
        "target": {
            "target_capital_r2": target_r2,
            "target_maximum_sse": target_max_sse,
            "required_sse_reduction": gap_sse
        },
        "hashes": {
            "s76_predictions": s76_sha,
            "s76_oof_predictions": s76_oof_sha
        }
    }
    
    out_file = "results/stage77/stage77_reference_freeze.json"
    with open(out_file, "w") as f:
        json.dump(freeze_data, f, indent=2)
    print(f"  Saved reference freeze to {out_file}")

if __name__ == "__main__":
    main()
