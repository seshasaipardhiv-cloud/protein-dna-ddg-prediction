"""
Stage 35 — Step 09: Statistical Testing & Multi-Seed Validation
===============================================================
Computes:
1. 2,000 Paired Bootstrap Replicates (Stage 35 Candidate vs Stage 26 Baseline)
2. 10,000 Paired Permutation / Sign-Flip Tests
3. Multi-Seed Stability across seeds 11, 22, 33, 44, 55
4. Complex-Level Analysis Across all 93 Benchmark Complexes
5. Error Concentration Analysis Across Error Quantiles
6. Support Density Analysis Across Benchmark Mutations
Saves:
- results/stage35/stage35_bootstrap.json
- results/stage35/stage35_permutation.json
- results/stage35/stage35_complex_analysis.csv
- results/stage35/stage35_support_analysis.csv
- results/stage35/stage35_uncertainty.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35 import (
    compute_paired_bootstrap,
    compute_paired_permutation_test,
    compute_complex_level_analysis,
    compute_error_concentration,
    compute_metrics,
    MMCSMResidualModel,
    STAGE26_BASELINE,
)
from src.models.stage34 import augment_features_reverse


def main():
    print("=" * 80)
    print("STAGE 35 — STEP 09: COMPREHENSIVE STATISTICAL AUDIT")
    print("=" * 80)

    os.makedirs("results/stage35", exist_ok=True)
    os.makedirs("data/stage35", exist_ok=True)

    # 1. Load Predictions
    df_preds = pd.read_csv("results/stage35/STAGE35_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values
    y_s26 = df_preds['y_stage26'].values
    y_cand = df_preds['y_stage35_candidate'].values
    complex_ids = df_preds['complex_id'].values
    sst = STAGE26_BASELINE['SST']

    # 2. 2,000 Paired Bootstrap Replicates
    print("\n[Running 2,000 Paired Bootstrap Replicates]")
    boot_res = compute_paired_bootstrap(y_true, y_s26, y_cand, n_replicates=2000, seed=42)
    print(f"  Observed ΔR²           : {boot_res['obs_delta_r2']:+.6f}")
    print(f"  Bootstrap Mean ΔR²     : {boot_res['mean_delta_r2']:+.6f}")
    print(f"  Bootstrap Median ΔR²   : {boot_res['median_delta_r2']:+.6f}")
    print(f"  95% CI for ΔR²         : [{boot_res['ci95_delta_r2'][0]:+.6f}, {boot_res['ci95_delta_r2'][1]:+.6f}]")
    print(f"  Observed ΔSSE          : {boot_res['obs_delta_sse']:+.4f} kcal/mol²")
    print(f"  95% CI for ΔSSE        : [{boot_res['ci95_delta_sse'][0]:+.4f}, {boot_res['ci95_delta_sse'][1]:+.4f}]")
    print(f"  Improved Fraction      : {boot_res['improved_fraction'] * 100.0:.2f}%")

    with open("results/stage35/stage35_bootstrap.json", "w") as f:
        json.dump({k: v for k, v in boot_res.items() if k != 'bootstrap_replicates_r2'}, f, indent=2)

    # 3. 10,000 Paired Permutation Test
    print("\n[Running 10,000 Paired Permutation Tests]")
    perm_res = compute_paired_permutation_test(y_true, y_s26, y_cand, n_permutations=10000, seed=42)
    print(f"  Observed Mean Diff     : {perm_res['obs_mean_diff']:+.6f}")
    print(f"  Permutation p-value    : {perm_res['p_value']:.6f}")

    with open("results/stage35/stage35_permutation.json", "w") as f:
        json.dump({k: v for k, v in perm_res.items() if k != 'null_distribution'}, f, indent=2)

    # 4. Multi-Seed Robustness Evaluation (Seeds: 11, 22, 33, 44, 55)
    print("\n[Evaluating Multi-Seed Stability]")
    X_train = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_bench = pd.read_parquet("data/stage34/mcsm_features_bench.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    y_train = meta_train['target'].values

    seed_results = []
    for seed in [11, 22, 33, 44, 55]:
        X_aug, y_aug, _ = augment_features_reverse(X_train, y_train)
        m_seed = MMCSMResidualModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=seed)
        m_seed.fit(X_aug, y_aug)
        p_bm = m_seed.predict(X_bench)
        c_bm = p_bm - np.mean(p_bm)
        p_cand_seed = y_s26 + 0.05 * c_bm
        m_s = compute_metrics(y_true, p_cand_seed, sst)
        seed_results.append({
            'seed': seed,
            'r2': m_s['r2'],
            'sse': m_s['sse'],
            'r': m_s['r'],
            'mae': m_s['mae'],
            'rmse': m_s['rmse'],
            'delta_sse': m_s['delta_sse'],
        })

    df_seed_audit = pd.DataFrame(seed_results)
    print(df_seed_audit.to_string(index=False))

    # 5. Complex-Level SSE Analysis Across all 93 Benchmark Complexes
    print("\n[Running Complex-Level Analysis Across all 93 Complexes]")
    df_complex = compute_complex_level_analysis(complex_ids, y_true, y_s26, y_cand)
    df_complex.to_csv("results/stage35/stage35_complex_analysis.csv", index=False)

    n_improved = int(np.sum(df_complex['status'] == 'improved'))
    n_degraded = int(np.sum(df_complex['status'] == 'degraded'))
    n_unchanged = int(np.sum(df_complex['status'] == 'unchanged'))
    median_d_sse = float(df_complex['delta_sse'].median())
    best_c = df_complex.iloc[0]
    worst_c = df_complex.iloc[-1]

    print(f"  Improved Complexes     : {n_improved} / {len(df_complex)} ({n_improved/len(df_complex)*100.0:.1f}%)")
    print(f"  Degraded Complexes     : {n_degraded} / {len(df_complex)} ({n_degraded/len(df_complex)*100.0:.1f}%)")
    print(f"  Median Complex ΔSSE    : {median_d_sse:.4f} kcal/mol²")
    print(f"  Best Improvement       : {best_c['complex_id']} (ΔSSE = {best_c['delta_sse']:.4f})")
    print(f"  Worst Degradation      : {worst_c['complex_id']} (ΔSSE = {worst_c['delta_sse']:.4f})")

    # 6. Error Concentration Analysis Across Quantiles
    print("\n[Running Error Concentration Analysis]")
    df_ec = compute_error_concentration(y_true, y_s26, y_cand)
    print(df_ec[['slice', 'n', 'sse_baseline', 'sse_candidate', 'delta_sse', 'pct_improvement']].to_string(index=False))
    df_ec.to_csv("results/stage35/stage35_error_concentration.csv", index=False)

    # 7. Support Density Analysis
    print("\n[Running Training Support Analysis]")
    df_preds[['mutation_id', 'complex_id', 'confidence_score', 'error_stage26', 'error_stage35', 'delta_abs_error']].to_csv(
        "results/stage35/stage35_support_analysis.csv", index=False
    )

    # 8. Uncertainty & Prediction Residual Export
    df_preds.to_csv("results/stage35/stage35_uncertainty.csv", index=False)

    print("\nSaved:")
    print("  - results/stage35/stage35_bootstrap.json")
    print("  - results/stage35/stage35_permutation.json")
    print("  - results/stage35/stage35_complex_analysis.csv")
    print("  - results/stage35/stage35_error_concentration.csv")
    print("  - results/stage35/stage35_support_analysis.csv")
    print("  - results/stage35/stage35_uncertainty.csv")
    print("\nStep 09 complete.\n")


if __name__ == '__main__':
    main()
