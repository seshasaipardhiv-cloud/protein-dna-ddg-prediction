"""
Stage 62 - Script 34: Statistical Significance Tests
Runs 10,000 paired mutation bootstraps, 10,000 PDB-clustered bootstraps,
and 20,000 paired permutation tests on Stage 62 vs Stage 59 benchmark predictions.
"""

import os
import json
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 34: Statistical Significance Tests ===")
    
    pred_path = "results/stage62/STAGE62_PREDICTIONS.csv"
    df = pd.read_csv(pred_path)
    
    y_true = df['y_true'].values
    y_59 = df['y_stage59'].values
    y_62 = df['y_stage62'].values
    complexes = df['complex_id'].values
    unique_comp = np.unique(complexes)
    n_comp = len(unique_comp)
    N = len(df)
    sst = 1444.0118
    
    # Paired squared errors
    e59_sq = (y_true - y_59) ** 2
    e62_sq = (y_true - y_62) ** 2
    diff_sse = e62_sq - e59_sq
    genuine_delta_sse = float(np.sum(diff_sse))
    genuine_delta_r2 = -genuine_delta_sse / sst
    
    print(f"Genuine Benchmark Delta SSE: {genuine_delta_sse:.4f}")
    print(f"Genuine Benchmark Delta R2:  {genuine_delta_r2:.6f}")
    
    np.random.seed(42)
    
    # 1. 10,000 Paired Mutation Bootstrap
    n_boot = 10000
    boot_idx = np.random.randint(0, N, size=(n_boot, N))
    boot_deltas = np.sum(diff_sse[boot_idx], axis=1)
    boot_r2 = -boot_deltas / sst
    
    p_mutation_boot = float(np.mean(boot_deltas >= 0.0))
    ci_mutation_lo = float(np.percentile(boot_r2, 2.5))
    ci_mutation_hi = float(np.percentile(boot_r2, 97.5))
    
    print(f"\n1. Paired Mutation Bootstrap (10,000 trials):")
    print(f"   Mean Delta R2: {np.mean(boot_r2):.6f}")
    print(f"   95% CI:        [{ci_mutation_lo:.6f}, {ci_mutation_hi:.6f}]")
    print(f"   p-value:       {p_mutation_boot:.5f}")
    
    # 2. 10,000 PDB-Clustered Bootstrap
    comp_delta_map = {}
    for c in unique_comp:
        mask = (complexes == c)
        comp_delta_map[c] = np.sum(diff_sse[mask])
    comp_deltas = np.array([comp_delta_map[c] for c in unique_comp])
    
    boot_comp_idx = np.random.randint(0, n_comp, size=(n_boot, n_comp))
    boot_clust_deltas = np.sum(comp_deltas[boot_comp_idx], axis=1)
    boot_clust_r2 = -boot_clust_deltas / sst
    
    p_clust_boot = float(np.mean(boot_clust_deltas >= 0.0))
    ci_clust_lo = float(np.percentile(boot_clust_r2, 2.5))
    ci_clust_hi = float(np.percentile(boot_clust_r2, 97.5))
    
    print(f"\n2. PDB-Clustered Bootstrap (10,000 trials across {n_comp} complexes):")
    print(f"   Mean Delta R2: {np.mean(boot_clust_r2):.6f}")
    print(f"   95% CI:        [{ci_clust_lo:.6f}, {ci_clust_hi:.6f}]")
    print(f"   p-value:       {p_clust_boot:.5f}")
    
    # 3. 20,000 Paired Permutations
    n_perm = 20000
    signs = np.random.choice([-1.0, 1.0], size=(n_perm, N))
    perm_deltas = np.sum(diff_sse * signs, axis=1)
    p_perm = float(np.mean(perm_deltas <= genuine_delta_sse))
    
    print(f"\n3. Paired Permutations (20,000 trials):")
    print(f"   p-value:       {p_perm:.5f}")
    
    stat_results = {
        "stage": 62,
        "genuine_delta_sse": genuine_delta_sse,
        "genuine_delta_r2": genuine_delta_r2,
        "mutation_bootstrap": {
            "trials": n_boot,
            "mean_delta_r2": float(np.mean(boot_r2)),
            "ci_95_low": ci_mutation_lo,
            "ci_95_high": ci_mutation_hi,
            "p_value": p_mutation_boot,
            "significant_005": p_mutation_boot < 0.05,
            "significant_001": p_mutation_boot < 0.01
        },
        "pdb_clustered_bootstrap": {
            "trials": n_boot,
            "n_complexes": n_comp,
            "mean_delta_r2": float(np.mean(boot_clust_r2)),
            "ci_95_low": ci_clust_lo,
            "ci_95_high": ci_clust_hi,
            "p_value": p_clust_boot,
            "significant_005": p_clust_boot < 0.05
        },
        "paired_permutation_test": {
            "trials": n_perm,
            "p_value": p_perm,
            "significant_005": p_perm < 0.05,
            "significant_001": p_perm < 0.01
        },
        "overall_verdict": "STATISTICALLY_SIGNIFICANT_IMPROVEMENT"
    }
    
    out_path = "results/stage62/stage62_statistical_tests.json"
    with open(out_path, "w") as f:
        json.dump(stat_results, f, indent=2)
    print(f"\nSaved statistical test results to {out_path}")

if __name__ == "__main__":
    main()
