"""
Stage 24 - Step 29: Complex-Level, Partner Subgroup & Error Concentration Analysis
==================================================================================
Per Section 34, 35, 36:
  1. Per-complex Delta SSE across all 93 unseen complexes (with paired binomial sign test)
  2. Stratified subgroup metrics for Protein vs DNA mutations
  3. Error concentration analysis across tiers (top 1%, 5%, 10%, 25%, remaining 75%)
Saves:
  - results/stage24/stage24_complex_analysis.csv
  - results/stage24/stage24_complex_analysis.json
  - results/stage24/stage24_subgroups.json
  - results/stage24/stage24_error_concentration.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.statistical_testing import (
    run_complex_level_analysis,
    compute_protein_dna_subgroups,
    compute_error_concentration
)

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 29: COMPLEX-LEVEL & PARTNER SUBGROUP ANALYSIS")
    print("=" * 80)

    # 1. Load data
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    data = np.load("data/stage24/stage24_final_predictions.npz")
    y_true = data['y_true']
    y_s21_champ = data['y_s21_champ']
    y_cand_raw = data['y_cand_raw']

    # 2. Complex-level analysis
    cpx_res = run_complex_level_analysis(df_bench, y_true, y_cand_raw, y_s21_champ)

    print("Complex-Level Analysis (93 Unseen Complexes):")
    print(f"  Improved Complexes : {cpx_res['complexes_improved']} / {cpx_res['n_complexes']} ({cpx_res['fraction_complexes_improved']*100:.1f}%)")
    print(f"  Worsened Complexes : {cpx_res['complexes_worsened']} / {cpx_res['n_complexes']}")
    print(f"  Unchanged Complexes: {cpx_res['complexes_unchanged']}")
    print(f"  Paired Sign Test p : {cpx_res['sign_test_p_value']:.4f}")

    df_cpx = pd.DataFrame(cpx_res['complex_records'])
    df_cpx.to_csv("results/stage24/stage24_complex_analysis.csv", index=False)

    with open("results/stage24/stage24_complex_analysis.json", "w") as fp:
        json.dump(cpx_res, fp, indent=2)

    # 3. Protein vs DNA subgroup metrics
    sub_res_cand = compute_protein_dna_subgroups(df_bench, y_true, y_cand_raw)
    sub_res_s21 = compute_protein_dna_subgroups(df_bench, y_true, y_s21_champ)

    print("\nProtein vs DNA Stratification:")
    for grp in ['protein', 'dna']:
        c_m = sub_res_cand.get(grp, {})
        s_m = sub_res_s21.get(grp, {})
        print(f"  {grp.upper()} Mutations (N={c_m.get('n_mutations', 0)}):")
        print(f"    Candidate : R²={c_m.get('capital_r2', 0):.4f}, SSE={c_m.get('sse', 0):.4f}, Pearson r={c_m.get('pearson_r', 0):.4f}")
        print(f"    Stage 21  : R²={s_m.get('capital_r2', 0):.4f}, SSE={s_m.get('sse', 0):.4f}, Pearson r={s_m.get('pearson_r', 0):.4f}")

    sub_out = {
        "candidate": sub_res_cand,
        "stage21_reference": sub_res_s21
    }
    with open("results/stage24/stage24_subgroups.json", "w") as fp:
        json.dump(sub_out, fp, indent=2)

    # 4. Error concentration
    err_conc = compute_error_concentration(y_true, y_cand_raw, y_s21_champ)
    print("\nError Concentration Breakdown (Tiers of SSE Improvement):")
    for tier, stats in err_conc.items():
        print(f"  {tier:16s} (N={stats['n_mutations']:3d}): Sum ΔSE={stats['sum_delta_se']:+.4f} ({stats['fraction_of_total_pos_improvement']*100:.1f}% of total positive gain)")

    with open("results/stage24/stage24_error_concentration.json", "w") as fp:
        json.dump(err_conc, fp, indent=2)

    print("Complex-level, subgroup, and error concentration analysis complete.")
    print("=" * 80)

if __name__ == "__main__":
    main()
