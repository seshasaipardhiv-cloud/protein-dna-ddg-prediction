"""
Stage 22 - Step 24: Run Failure & Subgroup Analysis
===================================================
Stratified error analysis of Stage 22 vs Stage 21 champion across:
  1. Mutation category (Protein vs DNA)
  2. Effect size bins (|ΔΔG| < 1.0, 1.0-2.5, > 2.5)
Saves results/stage22/stage22_failure_analysis.csv and .json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 24: RUN FAILURE & SUBGROUP ANALYSIS")
    print("=" * 80)

    data = np.load("data/stage22/stage22_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']
    y_s21_champ = data['y_s21_champ']

    state_bench = np.load("data/stage22/mutation_state_bench.npz")['X']
    is_protein = state_bench[:, 19] > 0.5
    mut_types = np.where(is_protein, "Protein", "DNA")

    abs_y = np.abs(y_true)
    effect_bins = np.where(abs_y < 1.0, "Small (|ΔΔG| < 1)",
                  np.where(abs_y <= 2.5, "Medium (1 <= |ΔΔG| <= 2.5)", "Large (|ΔΔG| > 2.5)"))

    df_analysis = pd.DataFrame({
        'mutation_type': mut_types,
        'effect_bin': effect_bins,
        'y_true': y_true,
        'y_s21': y_s21_champ,
        'y_cand': y_cand,
        'se_s21': (y_true - y_s21_champ) ** 2,
        'se_cand': (y_true - y_cand) ** 2
    })

    records = []

    # 1. Partner type
    for m_type, grp in df_analysis.groupby('mutation_type'):
        n_m = len(grp)
        sst_m = float(np.sum((grp['y_true'] - grp['y_true'].mean()) ** 2))
        sse_s21_m = float(grp['se_s21'].sum())
        sse_cand_m = float(grp['se_cand'].sum())
        r2_s21_m = 1.0 - (sse_s21_m / sst_m) if sst_m > 1e-4 else 0.0
        r2_cand_m = 1.0 - (sse_cand_m / sst_m) if sst_m > 1e-4 else 0.0

        records.append({
            'group_type': 'Mutation Partner',
            'group_name': m_type,
            'count': n_m,
            'r2_s21': r2_s21_m,
            'r2_stage22': r2_cand_m,
            'delta_r2': r2_cand_m - r2_s21_m,
            'sse_s21': sse_s21_m,
            'sse_stage22': sse_cand_m,
            'delta_sse': sse_cand_m - sse_s21_m,
            'mae_s21': float(np.mean(np.abs(grp['y_true'] - grp['y_s21']))),
            'mae_stage22': float(np.mean(np.abs(grp['y_true'] - grp['y_cand'])))
        })

    # 2. Effect size
    for e_bin, grp in df_analysis.groupby('effect_bin'):
        n_e = len(grp)
        sst_e = float(np.sum((grp['y_true'] - grp['y_true'].mean()) ** 2))
        sse_s21_e = float(grp['se_s21'].sum())
        sse_cand_e = float(grp['se_cand'].sum())
        r2_s21_e = 1.0 - (sse_s21_e / sst_e) if sst_e > 1e-4 else 0.0
        r2_cand_e = 1.0 - (sse_cand_e / sst_e) if sst_e > 1e-4 else 0.0

        records.append({
            'group_type': 'Effect Size',
            'group_name': e_bin,
            'count': n_e,
            'r2_s21': r2_s21_e,
            'r2_stage22': r2_cand_e,
            'delta_r2': r2_cand_e - r2_s21_e,
            'sse_s21': sse_s21_e,
            'sse_stage22': sse_cand_e,
            'delta_sse': sse_cand_e - sse_s21_e,
            'mae_s21': float(np.mean(np.abs(grp['y_true'] - grp['y_s21']))),
            'mae_stage22': float(np.mean(np.abs(grp['y_true'] - grp['y_cand'])))
        })

    df_res = pd.DataFrame(records)
    print("\nFailure Analysis Stratification Summary:")
    print(f"{'Group Type':<18} | {'Group Name':<28} | {'Count':<6} | {'S21 R²':<10} | {'S22 R²':<10} | {'ΔSSE':<10}")
    print("-" * 92)
    for r in records:
        print(f"{r['group_type']:<18} | {r['group_name']:<28} | {r['count']:<6} | {r['r2_s21']:<10.4f} | {r['r2_stage22']:<10.4f} | {r['delta_sse']:+10.4f}")

    df_res.to_csv("results/stage22/stage22_failure_analysis.csv", index=False)
    with open("results/stage22/stage22_failure_analysis.json", "w") as fp:
        json.dump(records, fp, indent=2)

    print("Failure analysis completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
