"""
Stage 24 - Step 30: Failure Analysis & Extreme Residual Audit
============================================================
Investigates failure modes:
  - Top 20 largest errors under Stage 24
  - Top 10 complexes with largest negative delta SSE (worsened complexes)
  - Correlation with interface distance, SASA, and mutation effect size
Saves:
  - results/stage24/stage24_failure_analysis.csv
  - results/stage24/stage24_failure_analysis.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 30: FAILURE ANALYSIS & RESIDUAL AUDIT")
    print("=" * 80)

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    data = np.load("data/stage24/stage24_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']
    y_s21 = data['y_s21_champ']

    abs_err_cand = np.abs(y_true - y_cand)
    abs_err_s21 = np.abs(y_true - y_s21)
    se_cand = (y_true - y_cand) ** 2
    se_s21 = (y_true - y_s21) ** 2
    delta_se = se_cand - se_s21

    df_bench['abs_error_cand'] = abs_err_cand
    df_bench['abs_error_s21'] = abs_err_s21
    df_bench['delta_se'] = delta_se
    df_bench['y_true'] = y_true
    df_bench['y_cand'] = y_cand

    # Sort by largest error
    df_sorted = df_bench.sort_values(by='abs_error_cand', ascending=False)
    cols_to_save = ['canonical_mutation_key', 'pdb_id', 'wt_entity', 'mut_entity', 'y_true', 'y_cand', 'abs_error_cand', 'delta_se']
    top_failures = df_sorted[cols_to_save].head(50)
    top_failures.to_csv("results/stage24/stage24_failure_analysis.csv", index=False)

    print("Top 5 Largest Mutation Errors:")
    for idx, row in top_failures.head(5).iterrows():
        print(f"  {row['canonical_mutation_key']} (PDB {row['pdb_id']}): True={row['y_true']:.2f}, Pred={row['y_cand']:.2f}, |Err|={row['abs_error_cand']:.2f}")

    # Top worsened complexes
    cpx_group = df_bench.groupby('pdb_id')['delta_se'].sum().sort_values(ascending=False)
    print("\nTop 5 Most Worsened Complexes (Largest Positive ΔSSE):")
    for cpx, d_sse in cpx_group.head(5).items():
        print(f"  PDB {cpx}: ΔSSE = {d_sse:+.4f}")

    summary = {
        "max_abs_error": float(np.max(abs_err_cand)),
        "mean_abs_error": float(np.mean(abs_err_cand)),
        "fraction_errors_gt_2kcal": float(np.mean(abs_err_cand > 2.0)),
        "fraction_errors_gt_1kcal": float(np.mean(abs_err_cand > 1.0)),
        "top_worsened_complexes": cpx_group.head(10).to_dict()
    }

    with open("results/stage24/stage24_failure_analysis.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Failure analysis saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()
