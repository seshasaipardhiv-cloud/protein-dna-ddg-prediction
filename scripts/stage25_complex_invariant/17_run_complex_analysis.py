"""
Stage 25 - Step 17: Complex-Level Analysis & Failure Analysis
============================================================
Evaluates performance across all 93 benchmark complexes:
  - Improved / worsened / unchanged complex counts
  - Worst-complex degradation and best-complex improvement
  - Mutation-level failure analysis (largest error points)
Saves:
  - results/stage25/stage25_complex_analysis.csv
  - results/stage25/stage25_failure_analysis.csv
  - results/stage25/stage25_complex_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.statistical_testing import run_complex_level_analysis

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 17: COMPLEX-LEVEL & FAILURE ANALYSIS")
    print("=" * 80)

    data = np.load("data/stage25/stage25_final_predictions.npz")
    y_true = data['y_true']
    y_s21_champ = data['y_s21_champ']
    y_cand_raw = data['y_cand_raw']

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # 1. Complex-level analysis
    cpx_analysis = run_complex_level_analysis(df_bench, y_cand_raw, y_s21_champ)
    records = cpx_analysis.pop('records')

    df_cpx = pd.DataFrame(records)
    df_cpx.to_csv("results/stage25/stage25_complex_analysis.csv", index=False)

    print(f"  Complex Breakdown (Total = {cpx_analysis['n_complexes']}):")
    print(f"    Improved : {cpx_analysis['improved_complexes']} ({cpx_analysis['pct_improved']:.1f}%)")
    print(f"    Worsened : {cpx_analysis['worsened_complexes']}")
    print(f"    Unchanged: {cpx_analysis['unchanged_complexes']}")
    print(f"    Median ΔSSE : {cpx_analysis['median_complex_delta_sse']:+.4f}")
    print(f"    Mean ΔSSE   : {cpx_analysis['mean_complex_delta_sse']:+.4f}")
    print(f"    Best complex  : {cpx_analysis['best_complex']['pdb_id']} (ΔSSE = {cpx_analysis['best_complex']['delta_sse']:+.4f}, N={cpx_analysis['best_complex']['n_mutations']})")
    print(f"    Worst complex : {cpx_analysis['worst_complex']['pdb_id']} (ΔSSE = {cpx_analysis['worst_complex']['delta_sse']:+.4f}, N={cpx_analysis['worst_complex']['n_mutations']})")

    # 2. Mutation-level failure analysis
    err_cand = (y_true - y_cand_raw) ** 2
    err_s21 = (y_true - y_s21_champ) ** 2
    delta_err = err_cand - err_s21

    df_mut = pd.DataFrame({
        'canonical_mutation_key': df_bench['canonical_mutation_key'],
        'pdb_id': df_bench['pdb_id'],
        'mutation_class': df_bench['mutation_class'],
        'y_true': y_true,
        'pred_s21': y_s21_champ,
        'pred_s25': y_cand_raw,
        'se_s21': err_s21,
        'se_s25': err_cand,
        'delta_se': delta_err
    })

    # Top 20 worst degradations and top 20 best improvements
    df_failures = df_mut.sort_values('delta_se', ascending=False).head(50)
    df_failures.to_csv("results/stage25/stage25_failure_analysis.csv", index=False)

    with open("results/stage25/stage25_complex_summary.json", "w") as fp:
        json.dump(cpx_analysis, fp, indent=2)

    print("\nComplex and failure analysis completed and saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()
