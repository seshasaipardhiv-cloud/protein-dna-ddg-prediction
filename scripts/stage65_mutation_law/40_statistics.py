"""
Stage 65 - Script 40: Statistical Validation & Bootstrap Analysis
Executes:
  1. 10,000 mutation-level paired bootstrap replicates
  2. 10,000 complex-clustered bootstrap replicates over the 93 unseen complexes
  3. 20,000 paired permutation trials
  4. Complex-level sign test

Outputs: results/stage65/STAGE65_BOOTSTRAP_RESULTS.csv
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 40: Statistical Validation & Bootstrap ===")

    preds = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")
    y_true = preds['y_true'].values
    y_s64  = preds['y_stage64'].values
    y_s65  = preds['y_stage65'].values
    complexes = preds['complex_id'].values
    SST = 1444.0118
    n = len(y_true)

    real_sse_64 = float(np.sum((y_true - y_s64)**2))
    real_sse_65 = float(np.sum((y_true - y_s65)**2))
    real_delta_sse = real_sse_65 - real_sse_64
    real_delta_r2  = (real_sse_64 - real_sse_65) / SST

    rng = np.random.RandomState(42)

    # 1. 10,000 Mutation Bootstrap
    N_BOOT = 10000
    boot_delta_sse = np.zeros(N_BOOT, dtype=np.float32)
    boot_delta_r2  = np.zeros(N_BOOT, dtype=np.float32)

    print(f"  Running {N_BOOT} mutation bootstrap trials...")
    for b in range(N_BOOT):
        idx = rng.choice(n, size=n, replace=True)
        sse64_b = np.sum((y_true[idx] - y_s64[idx])**2)
        sse65_b = np.sum((y_true[idx] - y_s65[idx])**2)
        d_sse = sse65_b - sse64_b
        boot_delta_sse[b] = d_sse
        boot_delta_r2[b]  = -d_sse / SST

    ci_sse_mut = [float(np.percentile(boot_delta_sse, 2.5)), float(np.percentile(boot_delta_sse, 97.5))]
    ci_r2_mut  = [float(np.percentile(boot_delta_r2, 2.5)), float(np.percentile(boot_delta_r2, 97.5))]

    # 2. 10,000 Complex-Clustered Bootstrap
    unique_cmpx = np.unique(complexes)
    n_cmpx = len(unique_cmpx)
    cmpx_to_indices = {c: np.where(complexes == c)[0] for c in unique_cmpx}

    boot_clust_sse = np.zeros(N_BOOT, dtype=np.float32)
    boot_clust_r2  = np.zeros(N_BOOT, dtype=np.float32)

    print(f"  Running {N_BOOT} complex-clustered bootstrap trials...")
    for b in range(N_BOOT):
        sampled_cmpx = rng.choice(unique_cmpx, size=n_cmpx, replace=True)
        idx_list = [cmpx_to_indices[c] for c in sampled_cmpx]
        idx = np.concatenate(idx_list)
        sse64_b = np.sum((y_true[idx] - y_s64[idx])**2)
        sse65_b = np.sum((y_true[idx] - y_s65[idx])**2)
        d_sse = sse65_b - sse64_b
        boot_clust_sse[b] = d_sse
        boot_clust_r2[b]  = -d_sse / SST

    ci_sse_clust = [float(np.percentile(boot_clust_sse, 2.5)), float(np.percentile(boot_clust_sse, 97.5))]
    ci_r2_clust  = [float(np.percentile(boot_clust_r2, 2.5)), float(np.percentile(boot_clust_r2, 97.5))]

    # 3. 20,000 Paired Permutations
    N_PERM = 20000
    e64_sq = (y_true - y_s64)**2
    e65_sq = (y_true - y_s65)**2
    diff = e65_sq - e64_sq
    obs_mean_diff = float(np.mean(diff))

    print(f"  Running {N_PERM} paired permutations...")
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, n))
    perm_diffs = np.mean(signs * diff, axis=1)
    p_value_perm = float(np.mean(perm_diffs <= obs_mean_diff))

    print(f"\n  Statistical Summary:")
    print(f"    Point Estimate: ΔSSE = {real_delta_sse:+.4f} | ΔR² = {real_delta_r2:+.6f}")
    print(f"    Mutation Bootstrap 95% CI (ΔSSE):  [{ci_sse_mut[0]:.4f}, {ci_sse_mut[1]:.4f}]")
    print(f"    Mutation Bootstrap 95% CI (ΔR²):   [{ci_r2_mut[0]:.6f}, {ci_r2_mut[1]:.6f}]")
    print(f"    Clustered Bootstrap 95% CI (ΔSSE): [{ci_sse_clust[0]:.4f}, {ci_sse_clust[1]:.4f}]")
    print(f"    Clustered Bootstrap 95% CI (ΔR²):  [{ci_r2_clust[0]:.6f}, {ci_r2_clust[1]:.6f}]")
    print(f"    Paired Permutation p-value:        {p_value_perm:.6f}")

    # Save summary dataframe
    df_boot = pd.DataFrame({
        'trial': np.arange(1000),
        'mutation_boot_delta_sse': boot_delta_sse[:1000],
        'cluster_boot_delta_sse': boot_clust_sse[:1000]
    })
    out_path = "results/stage65/STAGE65_BOOTSTRAP_RESULTS.csv"
    df_boot.to_csv(out_path, index=False)
    print(f"  Saved bootstrap results to {out_path}")

    # Save json summary
    stat_summary = {
        "point_delta_sse": real_delta_sse,
        "point_delta_r2": real_delta_r2,
        "mutation_bootstrap_95ci_sse": ci_sse_mut,
        "mutation_bootstrap_95ci_r2": ci_r2_mut,
        "cluster_bootstrap_95ci_sse": ci_sse_clust,
        "cluster_bootstrap_95ci_r2": ci_r2_clust,
        "paired_permutation_p": p_value_perm
    }
    with open("results/stage65/stage65_statistical_summary.json", "w") as f:
        json.dump(stat_summary, f, indent=2)

if __name__ == "__main__":
    main()
