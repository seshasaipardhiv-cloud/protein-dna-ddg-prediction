"""
Stage 41 - Prediction-Space Analysis & Correlation Matrices
Computes:
  - stage41_residual_correlation.csv
  - stage41_prediction_correlation.csv
  - stage41_complex_gain_matrix.csv
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_correlation_analysis():
    # 1. Load benchmark predictions
    df_s36 = pd.read_csv(PROJECT_ROOT / "results" / "stage36" / "STAGE36_PREDICTIONS.csv")
    y_true = df_s36["y_true"].values.astype(np.float64)
    y_s35 = df_s36["y_stage35"].values.astype(np.float64)
    y_s36 = df_s36["y_stage36_candidate"].values.astype(np.float64)
    p_A = df_s36["p_A_correction"].values.astype(np.float64)
    p_B = df_s36["p_B_correction"].values.astype(np.float64)
    complex_ids = df_s36["complex_id"].values

    # Candidate 1 (S37 Unconstrained)
    y_s37_uncon = y_s35 + 0.9270130924960507 * p_A + 0.09887897798086306 * p_B

    # Stage 39
    df_s39 = pd.read_csv(PROJECT_ROOT / "results" / "stage39" / "STAGE39_PREDICTIONS.csv")
    y_s39 = df_s39["y_stage39"].values.astype(np.float64)

    # Stage 40
    df_s40 = pd.read_csv(PROJECT_ROOT / "results" / "stage40" / "STAGE40_PREDICTIONS.csv")
    y_s40 = df_s40["y_s40"].values.astype(np.float64)

    models = {
        "Stage35": y_s35,
        "Stage36": y_s36,
        "Stage37_Unconstrained": y_s37_uncon,
        "Stage39": y_s39,
        "Stage40": y_s40,
    }
    model_names = list(models.keys())

    # 1. Prediction Correlation Matrix
    pred_corr_mat = np.zeros((len(model_names), len(model_names)))
    for i, n1 in enumerate(model_names):
        for j, n2 in enumerate(model_names):
            pred_corr_mat[i, j] = np.corrcoef(models[n1], models[n2])[0, 1]

    df_pred_corr = pd.DataFrame(pred_corr_mat, index=model_names, columns=model_names)
    df_pred_corr.to_csv(OUTPUT_DIR / "stage41_prediction_correlation.csv")
    print(f"Generated {OUTPUT_DIR / 'stage41_prediction_correlation.csv'}")

    # 2. Residual Correlation Matrix (residuals: y_true - y_pred)
    res_dict = {name: (y_true - pred) for name, pred in models.items()}
    res_corr_mat = np.zeros((len(model_names), len(model_names)))
    for i, n1 in enumerate(model_names):
        for j, n2 in enumerate(model_names):
            res_corr_mat[i, j] = np.corrcoef(res_dict[n1], res_dict[n2])[0, 1]

    df_res_corr = pd.DataFrame(res_corr_mat, index=model_names, columns=model_names)
    df_res_corr.to_csv(OUTPUT_DIR / "stage41_residual_correlation.csv")
    print(f"Generated {OUTPUT_DIR / 'stage41_residual_correlation.csv'}")

    # 3. Complex Gain Matrix
    unique_complexes = np.unique(complex_ids)
    complex_rows = []
    sse_s36 = np.sum((y_true - y_s36) ** 2)

    for cid in unique_complexes:
        mask = (complex_ids == cid)
        row = {"complex_id": cid, "n_mutations": int(np.sum(mask))}
        sse_base_c = np.sum((y_true[mask] - y_s36[mask]) ** 2)
        row["sse_stage36"] = round(sse_base_c, 4)
        
        for name, pred in models.items():
            if name == "Stage36":
                continue
            sse_c = np.sum((y_true[mask] - pred[mask]) ** 2)
            row[f"delta_sse_{name}"] = round(sse_c - sse_base_c, 4)
            
        complex_rows.append(row)

    df_complex_gain = pd.DataFrame(complex_rows)
    df_complex_gain.to_csv(OUTPUT_DIR / "stage41_complex_gain_matrix.csv", index=False)
    print(f"Generated {OUTPUT_DIR / 'stage41_complex_gain_matrix.csv'}")

if __name__ == "__main__":
    run_correlation_analysis()
