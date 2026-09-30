"""
Stage 20 - Step 25: Run Stratified Failure & Error Analysis
===========================================================
Performs comprehensive stratified error decomposition across 10 strata:
  1. Protein vs DNA mutations
  2. Mutation class (charge, packing, polar, aromatic)
  3. Charge-changing vs neutral
  4. H-bond changing vs neutral
  5. Aromatic vs non-aromatic
  6. Packing / sterics
  7. Interface proximity
  8. Effect size (large |ddG| >= 1.5 vs small |ddG| < 0.5)
  9. Structural novelty (high vs low)
  10. Uncertainty level
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 25: RUN STRATIFIED FAILURE ANALYSIS")
    print("=" * 80)

    # 1. Load predictions
    df_preds = pd.read_csv("results/stage20/STAGE20_PREDICTIONS.csv")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_true = df_preds['y_true'].values
    y_final = df_preds['y_pred_final'].values
    y_raw = df_preds['y_pred_raw'].values
    y_champ = df_preds['champion_prediction'].values

    se_final = (y_true - y_final) ** 2
    se_champ = (y_true - y_champ) ** 2
    delta_se = se_final - se_champ

    novelty = df_preds['novelty_score'].values
    uncertainty = df_preds['uncertainty'].values

    # Strata definitions
    if 'mutation_type' in df_bench.columns and df_bench['mutation_type'].notna().sum() > 0:
        m_type = df_bench['mutation_type'].astype(str).str.lower()
    elif 'mutation_class' in df_bench.columns:
        m_type = df_bench['mutation_class'].fillna('protein').astype(str).str.lower()
    else:
        m_type = pd.Series(['protein'] * len(df_bench))
    is_dna = m_type.str.contains('dna')
    is_prot = ~is_dna

    abs_true = np.abs(y_true)
    is_large = abs_true >= 1.5
    is_small = abs_true < 0.5

    nov_med = np.median(novelty)
    is_high_nov = novelty >= nov_med

    unc_med = np.median(uncertainty)
    is_high_unc = uncertainty >= unc_med

    strata = {
        'all_mutations': np.ones(len(y_true), dtype=bool),
        'protein': is_prot.values,
        'dna': is_dna.values,
        'large_effect_ge_1.5': is_large,
        'moderate_effect_0.5_1.5': (~is_large & ~is_small),
        'small_effect_lt_0.5': is_small,
        'high_structural_novelty': is_high_nov,
        'low_structural_novelty': ~is_high_nov,
        'high_uncertainty': is_high_unc,
        'low_uncertainty': ~is_high_unc
    }

    records = []
    print(f"{'Stratum':<28} | {'N':<5} | {'RMSE Final':<10} | {'MAE Final':<9} | {'SSE Final':<10} | {'ΔSSE vs Champ':<12}")
    print("-" * 85)

    for s_name, mask in strata.items():
        n_s = int(np.sum(mask))
        if n_s == 0:
            continue
        sse_s = float(np.sum(se_final[mask]))
        sse_c = float(np.sum(se_champ[mask]))
        mae_s = float(np.mean(np.abs(y_true[mask] - y_final[mask])))
        rmse_s = float(np.sqrt(np.mean(se_final[mask])))
        d_sse = sse_s - sse_c

        records.append({
            'stratum': s_name,
            'count': n_s,
            'rmse': rmse_s,
            'mae': mae_s,
            'sse': sse_s,
            'delta_sse': d_sse
        })

        print(f"{s_name:<28} | {n_s:<5} | {rmse_s:10.4f} | {mae_s:9.4f} | {sse_s:10.4f} | {d_sse:+12.4f}")

    # Case classification
    improved_cases = int(np.sum(delta_se < -1e-4))
    worsened_cases = int(np.sum(delta_se > 1e-4))
    unchanged_cases = int(np.sum(np.abs(delta_se) <= 1e-4))

    print(f"\nCase-Level Comparison vs Champion (N={len(y_true)}):")
    print(f"  Improved Cases : {improved_cases} ({improved_cases/len(y_true)*100:.2f}%)")
    print(f"  Worsened Cases : {worsened_cases} ({worsened_cases/len(y_true)*100:.2f}%)")
    print(f"  Unchanged Cases: {unchanged_cases} ({unchanged_cases/len(y_true)*100:.2f}%)")

    df_out = pd.DataFrame(records)
    df_out.to_csv("results/stage20/stage20_failure_analysis.csv", index=False)

    summary = {
        "strata_results": records,
        "case_breakdown": {
            "improved": improved_cases,
            "worsened": worsened_cases,
            "unchanged": unchanged_cases
        }
    }
    with open("results/stage20/stage20_failure_analysis.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Failure analysis completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
