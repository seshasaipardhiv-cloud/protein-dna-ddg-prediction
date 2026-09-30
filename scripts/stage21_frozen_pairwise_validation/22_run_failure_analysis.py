"""
Stage 21 - Step 22: Run Failure & Subgroup Analysis
===================================================
Stratified error analysis of Stage 21 vs Champion across:
  1. Mutation category (Protein vs DNA)
  2. Effect size bins (|ΔΔG| < 1.0, 1.0-2.5, > 2.5)
  3. Comparison with Negative Controls (Random, Shuffled, Absolute)
Saves results/stage21/stage21_failure_analysis.json and results/stage21/stage21_failure_analysis.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 22: RUN FAILURE & SUBGROUP ANALYSIS")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage21/stage21_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']
    y_champ = data['y_champ']
    r_rand = data['r_rand']
    r_shuff = data['r_shuff']
    r_abs = data['r_abs']

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    state_bench = np.load("data/stage21/mutation_state_bench.npz")['X']

    # Protein flag at index 19 of structured state
    is_protein = state_bench[:, 19] > 0.5
    mut_types = np.where(is_protein, "Protein", "DNA")

    # Effect size bins
    abs_y = np.abs(y_true)
    effect_bins = np.where(abs_y < 1.0, "Small (|ΔΔG| < 1)",
                  np.where(abs_y <= 2.5, "Medium (1 <= |ΔΔG| <= 2.5)", "Large (|ΔΔG| > 2.5)"))

    df_analysis = pd.DataFrame({
        'mutation_type': mut_types,
        'effect_bin': effect_bins,
        'y_true': y_true,
        'y_champ': y_champ,
        'y_cand': y_cand,
        'y_control_c': y_champ + 0.05 * r_rand,
        'y_control_d': y_champ + 0.05 * r_shuff,
        'y_control_e': y_champ + 0.05 * r_abs,
        'se_champ': (y_true - y_champ) ** 2,
        'se_cand': (y_true - y_cand) ** 2
    })

    records = []

    # Stratify by mutation type
    for m_type, grp in df_analysis.groupby('mutation_type'):
        n_m = len(grp)
        sst_m = float(np.sum((grp['y_true'] - grp['y_true'].mean()) ** 2))
        sse_champ_m = float(grp['se_champ'].sum())
        sse_cand_m = float(grp['se_cand'].sum())
        r2_champ_m = 1.0 - (sse_champ_m / sst_m) if sst_m > 1e-4 else 0.0
        r2_cand_m = 1.0 - (sse_cand_m / sst_m) if sst_m > 1e-4 else 0.0

        records.append({
            'group_type': 'Mutation Partner',
            'group_name': m_type,
            'count': n_m,
            'r2_champ': r2_champ_m,
            'r2_cand': r2_cand_m,
            'delta_r2': r2_cand_m - r2_champ_m,
            'sse_champ': sse_champ_m,
            'sse_cand': sse_cand_m,
            'delta_sse': sse_cand_m - sse_champ_m,
            'mae_champ': float(np.mean(np.abs(grp['y_true'] - grp['y_champ']))),
            'mae_cand': float(np.mean(np.abs(grp['y_true'] - grp['y_cand'])))
        })

    # Stratify by effect size
    for e_bin, grp in df_analysis.groupby('effect_bin'):
        n_e = len(grp)
        sst_e = float(np.sum((grp['y_true'] - grp['y_true'].mean()) ** 2))
        sse_champ_e = float(grp['se_champ'].sum())
        sse_cand_e = float(grp['se_cand'].sum())
        r2_champ_e = 1.0 - (sse_champ_e / sst_e) if sst_e > 1e-4 else 0.0
        r2_cand_e = 1.0 - (sse_cand_e / sst_e) if sst_e > 1e-4 else 0.0

        records.append({
            'group_type': 'Effect Size',
            'group_name': e_bin,
            'count': n_e,
            'r2_champ': r2_champ_e,
            'r2_cand': r2_cand_e,
            'delta_r2': r2_cand_e - r2_champ_e,
            'sse_champ': sse_champ_e,
            'sse_cand': sse_cand_e,
            'delta_sse': sse_cand_e - sse_champ_e,
            'mae_champ': float(np.mean(np.abs(grp['y_true'] - grp['y_champ']))),
            'mae_cand': float(np.mean(np.abs(grp['y_true'] - grp['y_cand'])))
        })

    df_res = pd.DataFrame(records)
    print("\nFailure Analysis Stratification Summary:")
    print(f"{'Group Type':<18} | {'Group Name':<28} | {'Count':<6} | {'Champion R²':<12} | {'Stage 21 R²':<12} | {'ΔSSE':<10}")
    print("-" * 95)
    for r in records:
        print(f"{r['group_type']:<18} | {r['group_name']:<28} | {r['count']:<6} | {r['r2_champ']:<12.4f} | {r['r2_cand']:<12.4f} | {r['delta_sse']:+10.4f}")

    df_res.to_csv("results/stage21/stage21_failure_analysis.csv", index=False)
    with open("results/stage21/stage21_failure_analysis.json", "w") as fp:
        json.dump(records, fp, indent=2)

    print("Failure analysis completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
