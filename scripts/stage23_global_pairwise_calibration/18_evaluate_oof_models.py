"""
Stage 23 - Step 18: Evaluate OOF Models & Select Primary Architecture
====================================================================
Evaluates strict 5-fold out-of-fold generalization across all candidate models:
  - Capital R²
  - Mutation-weighted SSE
  - Complex-balanced diagnostic SSE
  - Pearson r
  - MAE, RMSE
Selects the primary Stage 23 configuration BEFORE benchmark evaluation.
Saves to results/stage23/stage23_oof_evaluation_summary.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 18: EVALUATE OOF MODELS & SELECT PRIMARY ARCHITECTURE")
    print("=" * 80)

    # 1. Load data
    oof_data = np.load("data/stage23/grouped_oof_predictions.npz")
    y_train = oof_data['y_train']
    folds = oof_data['folds']
    model_keys = [k for k in oof_data.keys() if k not in ['y_train', 'folds']]

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    cpx_col = 'pdb_id' if 'pdb_id' in df_train.columns else 'complex_id'
    complexes = df_train[cpx_col].values

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum((y_train - oof_data['base_champ']) ** 2))

    summary_records = []
    print(f"{'Model Key':<24} | {'Capital R²':<12} | {'SSE':<10} | {'ΔSSE vs Base':<14} | {'Pearson r':<10} | {'Cpx-Bal SSE':<12}")
    print("-" * 90)

    for k in model_keys:
        yp = oof_data[k]
        sse = float(np.sum((y_train - yp) ** 2))
        r2 = 1.0 - (sse / sst_train)
        d_sse = sse - sse_champ
        r = float(np.corrcoef(y_train, yp)[0, 1])
        mae = float(np.mean(np.abs(y_train - yp)))
        rmse = float(np.sqrt(np.mean((y_train - yp) ** 2)))

        # Complex-balanced diagnostic SSE (mean over complexes)
        cpx_sses = []
        for c in np.unique(complexes):
            m = (complexes == c)
            cpx_sses.append(float(np.mean((y_train[m] - yp[m]) ** 2)))
        cpx_bal_sse = float(np.mean(cpx_sses))

        summary_records.append({
            "key": k,
            "capital_r2": r2,
            "sse": sse,
            "delta_sse": d_sse,
            "pearson_r": r,
            "mae": mae,
            "rmse": rmse,
            "complex_balanced_sse": cpx_bal_sse
        })

        print(f"{k:<24} | {r2:<12.6f} | {sse:<10.4f} | {d_sse:<+14.4f} | {r:<10.4f} | {cpx_bal_sse:<12.4f}")

    # Select best primary model from 1D calibrated candidates (as defined in Section 19)
    primary_1d_keys = ['linear_alpha_star', 'linear_shrunk', 'piecewise_linear', 'monotonic_spline', 'gam', 'isotonic']
    df_primary = pd.DataFrame([r for r in summary_records if r['key'] in primary_1d_keys]).sort_values("sse")
    best_row = df_primary.iloc[0]
    best_key = best_row['key']

    print(f"\nOOF Optimal Selected Configuration: '{best_key}'")
    print(f"  OOF Capital R²: {best_row['capital_r2']:.6f}")
    print(f"  OOF SSE       : {best_row['sse']:.4f} (ΔSSE = {best_row['delta_sse']:+.4f})")

    out = {
        "best_oof_model": best_key,
        "best_oof_capital_r2": best_row['capital_r2'],
        "best_oof_sse": best_row['sse'],
        "records": summary_records
    }

    with open("results/stage23/stage23_oof_evaluation_summary.json", "w") as fp:
        json.dump(out, fp, indent=2)

    print("\nOOF evaluation summary saved successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
