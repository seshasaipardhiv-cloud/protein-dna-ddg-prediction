"""
003_stage46_independent_verification.py
Stage 46 Script 003: Independent Verification & Metric Audit of ECF-IED-TPN Predictions.

Loads STAGE46_OOF_PREDICTIONS.parquet and recalculates all metrics from scratch:
- Sum of Squared Errors (SSE)
- Total Sum of Squares (SST)
- R^2 Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Pearson correlation
- Spearman rank correlation

Outputs:
- results/stage46/STAGE46_INDEPENDENT_VERIFICATION.csv
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage46"

def verify():
    print("=" * 80)
    print("STAGE 46: INDEPENDENT VERIFICATION & AUDIT (ECF-IED-TPN)")
    print("=" * 80)

    pred_path = RESULTS_DIR / "STAGE46_OOF_PREDICTIONS.parquet"
    assert pred_path.exists(), f"Missing prediction file: {pred_path}"

    df = pd.read_parquet(pred_path)
    assert len(df) == 976, f"Expected 976 rows, found {len(df)}"

    y_true = df['y_true'].values
    sst = np.sum((y_true - np.mean(y_true)) ** 2)

    models = [
        ("Stage 76 Baseline Anchor", df['y_stage76'].values),
        ("Stage 46 ESM Potential", df['y_pred_s46_esm_potential'].values),
        ("Stage 46 IED Potential", df['y_pred_s46_ied_potential'].values),
        ("Stage 46 ESM + IED Pot.", df['y_pred_s46_joint_potential'].values),
        ("Stage 46 Full ECF-IED Champion", df['y_pred_s46_ecf_ied_champion'].values)
    ]

    records = []
    for name, yp in models:
        sse = np.sum((y_true - yp) ** 2)
        r2 = 1.0 - sse / sst
        mae = mean_absolute_error(y_true, yp)
        rmse = np.sqrt(mean_squared_error(y_true, yp))
        pr, _ = pearsonr(y_true, yp)
        sr, _ = spearmanr(y_true, yp)

        print(f"{name:32s} -> R^2: {r2:.6f}, SSE: {sse:.4f}, MAE: {mae:.6f}, Pearson: {pr:.4f}, Spearman: {sr:.4f}")
        records.append({
            "model_name": name,
            "R2": r2,
            "SSE": sse,
            "SST": sst,
            "MAE": mae,
            "RMSE": rmse,
            "Pearson_r": pr,
            "Spearman_rho": sr
        })

    verif_df = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE46_INDEPENDENT_VERIFICATION.csv"
    verif_df.to_csv(out_csv, index=False)
    print(f"\nSaved independent verification to: {out_csv}")

if __name__ == "__main__":
    verify()
