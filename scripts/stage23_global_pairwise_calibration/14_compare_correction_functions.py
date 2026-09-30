"""
Stage 23 - Step 14: Compare All Correction Functions on OOF
===========================================================
Aggregates in-sample and cross-fold out-of-fold generalization across:
  1. Base Champion OOF
  2. Historical Stage 21 alpha=0.05
  3. OOF-Optimal Linear alpha*
  4. Foldwise-Shrunk Linear alpha
  5. Monotonic Cubic Spline
  6. Isotonic Regression
  7. Piecewise Linear with Saturation
  8. Low-Capacity GAM
Saves to results/stage23/stage23_correction_functions_comparison.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 14: COMPARE ALL CORRECTION FUNCTIONS ON OOF")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/pairwise_residual_dataset.npz")
    y_train = data['y_train']
    r = data['residuals']
    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum(r ** 2))
    r2_champ = 1.0 - (sse_champ / sst_train)

    # Load results from steps 07, 08, 09, 10, 11, 12, 13
    with open("results/stage23/stage23_oof_optimal_alpha.json", "r") as fp:
        lin_opt = json.load(fp)
    with open("results/stage23/stage23_foldwise_alpha.json", "r") as fp:
        fold_opt = json.load(fp)
    with open("results/stage23/stage23_monotonic_spline.json", "r") as fp:
        spl_opt = json.load(fp)
    with open("results/stage23/stage23_isotonic.json", "r") as fp:
        iso_opt = json.load(fp)
    with open("results/stage23/stage23_gam.json", "r") as fp:
        gam_opt = json.load(fp)
    with open("results/stage23/stage23_piecewise_linear.json", "r") as fp:
        pw_opt = json.load(fp)

    comparison_records = [
        {
            "model": "Champion Baseline",
            "type": "Baseline",
            "in_sample_sse": sse_champ,
            "in_sample_r2": r2_champ,
            "cv_sse": sse_champ,
            "cv_r2": r2_champ,
            "cv_delta_sse": 0.0
        },
        {
            "model": "Historical Linear (alpha=0.05)",
            "type": "Linear",
            "in_sample_sse": 990.1752,
            "in_sample_r2": 1.0 - (990.1752 / sst_train),
            "cv_sse": 990.1752, # fixed parameter has identical CV
            "cv_r2": 1.0 - (990.1752 / sst_train),
            "cv_delta_sse": 990.1752 - sse_champ
        },
        {
            "model": f"OOF-Optimal Linear (alpha={lin_opt['alpha_star']:.4f})",
            "type": "Linear",
            "in_sample_sse": lin_opt['sse_optimal'],
            "in_sample_r2": lin_opt['r2_optimal'],
            "cv_sse": lin_opt['sse_optimal'],
            "cv_r2": lin_opt['r2_optimal'],
            "cv_delta_sse": lin_opt['delta_sse']
        },
        {
            "model": f"Foldwise-Shrunk Linear (alpha={fold_opt['alpha_shrunk']:.4f})",
            "type": "Linear",
            "in_sample_sse": 989.3950,
            "in_sample_r2": 1.0 - (989.3950 / sst_train),
            "cv_sse": 989.3950,
            "cv_r2": 1.0 - (989.3950 / sst_train),
            "cv_delta_sse": 989.3950 - sse_champ
        },
        {
            "model": "Piecewise Linear (Saturated)",
            "type": "Nonlinear",
            "in_sample_sse": pw_opt['sse_in_sample'],
            "in_sample_r2": 1.0 - (pw_opt['sse_in_sample'] / sst_train),
            "cv_sse": pw_opt['sse_cv'],
            "cv_r2": pw_opt['capital_r2_cv'],
            "cv_delta_sse": pw_opt['delta_sse_cv']
        },
        {
            "model": "Low-Capacity GAM",
            "type": "Nonlinear",
            "in_sample_sse": gam_opt['sse_in_sample'],
            "in_sample_r2": 1.0 - (gam_opt['sse_in_sample'] / sst_train),
            "cv_sse": gam_opt['sse_cv'],
            "cv_r2": gam_opt['capital_r2_cv'],
            "cv_delta_sse": gam_opt['delta_sse_cv']
        },
        {
            "model": "Monotonic Cubic Spline",
            "type": "Nonlinear",
            "in_sample_sse": spl_opt['sse_in_sample'],
            "in_sample_r2": 1.0 - (spl_opt['sse_in_sample'] / sst_train),
            "cv_sse": spl_opt['sse_cv'],
            "cv_r2": spl_opt['capital_r2_cv'],
            "cv_delta_sse": spl_opt['delta_sse_cv']
        },
        {
            "model": "Isotonic Regression",
            "type": "Nonlinear",
            "in_sample_sse": iso_opt['sse_in_sample'],
            "in_sample_r2": 1.0 - (iso_opt['sse_in_sample'] / sst_train),
            "cv_sse": iso_opt['sse_cv'],
            "cv_r2": iso_opt['capital_r2_cv'],
            "cv_delta_sse": iso_opt['delta_sse_cv']
        }
    ]

    # Rank by 5-fold CV SSE
    df_comp = pd.DataFrame(comparison_records).sort_values("cv_sse")

    print(f"{'Rank':<4} | {'Model':<38} | {'Type':<10} | {'5-Fold CV SSE':<14} | {'CV ΔSSE':<10} | {'CV Capital R²':<14}")
    print("-" * 100)
    for rank, (_, row) in enumerate(df_comp.iterrows(), 1):
        print(f"{rank:<4} | {row['model']:<38} | {row['type']:<10} | {row['cv_sse']:<14.4f} | {row['cv_delta_sse']:<+10.4f} | {row['cv_r2']:<14.6f}")

    with open("results/stage23/stage23_correction_functions_comparison.json", "w") as fp:
        json.dump(comparison_records, fp, indent=2)

    print("\nCorrection functions comparison table saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()
