"""
Stage 64 - Script 37: Rigorous Statistical Validation
Executes:
  1. 10,000 mutation-level bootstrap resamples
  2. 10,000 PDB-clustered bootstrap resamples (resampling entire complexes)
  3. 20,000 paired permutation trials

Computes confidence intervals and exact p-values for:
  - Delta SSE = SSE_64 - SSE_62
  - Delta R^2 = R^2_64 - R^2_62

Outputs: results/stage64/stage64_statistical_tests.json
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 37: Rigorous Statistical Validation ===")

    preds = pd.read_csv("results/stage64/STAGE64_PREDICTIONS.csv")
    y_true = preds['y_true'].values
    y_s62  = preds['y_stage62'].values
    y_s64  = preds['y_stage64'].values
    complexes = preds['complex_id'].values
    SST = 1444.0118
    n = len(y_true)

    real_sse_62 = float(np.sum((y_true - y_s62)**2))
    real_sse_64 = float(np.sum((y_true - y_s64)**2))
    real_delta_sse = real_sse_64 - real_sse_62
    real_delta_r2  = (real_sse_62 - real_sse_64) / SST

    rng = np.random.RandomState(42)

    # 1. 10,000 Mutation Bootstrap
    N_BOOT = 10000
    boot_delta_sse = np.zeros(N_BOOT, dtype=np.float32)
    boot_delta_r2  = np.zeros(N_BOOT, dtype=np.float32)

    print(f"  Running {N_BOOT} mutation bootstrap trials...")
    for b in range(N_BOOT):
        idx = rng.choice(n, size=n, replace=True)
        sse62_b = np.sum((y_true[idx] - y_s62[idx])**2)
        sse64_b = np.sum((y_true[idx] - y_s64[idx])**2)
        d_sse = sse64_b - sse62_b
        boot_delta_sse[b] = d_sse
        boot_delta_r2[b]  = -d_sse / SST

    ci_sse_mut = [float(np.percentile(boot_delta_sse, 2.5)), float(np.percentile(boot_delta_sse, 97.5))]
    ci_r2_mut  = [float(np.percentile(boot_delta_r2, 2.5)), float(np.percentile(boot_delta_r2, 97.5))]

    # 2. 10,000 PDB-Clustered Bootstrap
    unique_cmpx = np.unique(complexes)
    n_cmpx = len(unique_cmpx)
    cmpx_to_indices = {c: np.where(complexes == c)[0] for c in unique_cmpx}

    boot_clust_sse = np.zeros(N_BOOT, dtype=np.float32)
    boot_clust_r2  = np.zeros(N_BOOT, dtype=np.float32)

    print(f"  Running {N_BOOT} PDB-clustered bootstrap trials...")
    for b in range(N_BOOT):
        sampled_cmpx = rng.choice(unique_cmpx, size=n_cmpx, replace=True)
        idx_list = [cmpx_to_indices[c] for c in sampled_cmpx]
        idx = np.concatenate(idx_list)
        sse62_b = np.sum((y_true[idx] - y_s62[idx])**2)
        sse64_b = np.sum((y_true[idx] - y_s64[idx])**2)
        d_sse = sse64_b - sse62_b
        boot_clust_sse[b] = d_sse
        boot_clust_r2[b]  = -d_sse / SST

    ci_sse_clust = [float(np.percentile(boot_clust_sse, 2.5)), float(np.percentile(boot_clust_sse, 97.5))]
    ci_r2_clust  = [float(np.percentile(boot_clust_r2, 2.5)), float(np.percentile(boot_clust_r2, 97.5))]

    # 3. 20,000 Paired Permutations
    N_PERM = 20000
    e62_sq = (y_true - y_s62)**2
    e64_sq = (y_true - y_s64)**2
    diff = e64_sq - e62_sq # we want diff < 0
    obs_mean_diff = float(np.mean(diff))

    print(f"  Running {N_PERM} paired permutation trials...")
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, n))
    perm_diffs = np.mean(signs * diff, axis=1)
    p_value_perm = float(np.mean(perm_diffs <= obs_mean_diff))

    print(f"\n  Statistical Test Results:")
    print(f"    Point Estimate: ΔSSE = {real_delta_sse:+.4f} | ΔR² = {real_delta_r2:+.6f}")
    print(f"    Mutation Bootstrap 95% CI (ΔSSE):  [{ci_sse_mut[0]:.4f}, {ci_sse_mut[1]:.4f}]")
    print(f"    Mutation Bootstrap 95% CI (ΔR²):   [{ci_r2_mut[0]:.6f}, {ci_r2_mut[1]:.6f}]")
    print(f"    Clustered Bootstrap 95% CI (ΔSSE): [{ci_sse_clust[0]:.4f}, {ci_sse_clust[1]:.4f}]")
    print(f"    Clustered Bootstrap 95% CI (ΔR²):  [{ci_r2_clust[0]:.6f}, {ci_r2_clust[1]:.6f}]")
    print(f"    Paired Permutation p-value:        {p_value_perm:.6f}")

    stat_results = {
        "benchmark_N": n,
        "n_complexes": n_cmpx,
        "delta_sse": real_delta_sse,
        "delta_r2": real_delta_r2,
        "mutation_bootstrap": {
            "n_trials": N_BOOT,
            "ci_95_delta_sse": ci_sse_mut,
            "ci_95_delta_r2": ci_r2_mut,
            "p_val_one_tailed": float(np.mean(boot_delta_sse >= 0))
        },
        "clustered_bootstrap": {
            "n_trials": N_BOOT,
            "ci_95_delta_sse": ci_sse_clust,
            "ci_95_delta_r2": ci_r2_clust,
            "p_val_one_tailed": float(np.mean(boot_clust_sse >= 0))
        },
        "paired_permutation": {
            "n_trials": N_PERM,
            "p_value": p_value_perm
        }
    }

    out_path = "results/stage64/stage64_statistical_tests.json"
    with open(out_path, "w") as f:
        json.dump(stat_results, f, indent=2)
    print(f"  Saved statistical results to {out_path}")

if __name__ == "__main__":
    main()
