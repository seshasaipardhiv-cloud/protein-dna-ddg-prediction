"""
Stage 66 - Script 40: Statistical Acceptance & Bootstrap Validation
Computes paired bootstrap confidence intervals and permutation test:
  - 10,000 mutation-level paired bootstrap trials
  - 10,000 complex-clustered bootstrap trials
  - 20,000 paired sign-flip permutations
Outputs:
  results/stage66/STAGE66_BOOTSTRAP_RESULTS.csv
  results/stage66/stage66_statistical_summary.json
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 40: Statistical Validation & Bootstrap ===")

    df = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s65  = df['y_stage65'].values
    y_s66  = df['y_stage66'].values
    complexes = df['complex_id'].values

    n = len(y_true)
    SST = 1444.0118

    # True point estimates vs Stage 64
    sse_64 = np.sum((y_true - y_s64)**2)
    sse_66 = np.sum((y_true - y_s66)**2)
    real_delta_sse_64 = float(sse_66 - sse_64)
    real_delta_r2_64  = float(-real_delta_sse_64 / SST)

    # True point estimates vs Stage 65
    sse_65 = np.sum((y_true - y_s65)**2)
    real_delta_sse_65 = float(sse_66 - sse_65)
    real_delta_r2_65  = float(-real_delta_sse_65 / SST)

    rng = np.random.RandomState(42)
    N_BOOT = 10000

    # 1. 10,000 Mutation-level Paired Bootstrap
    print(f"  Running {N_BOOT} mutation bootstrap trials...")
    boot_delta_sse_64 = np.zeros(N_BOOT, dtype=np.float32)
    boot_delta_r2_64  = np.zeros(N_BOOT, dtype=np.float32)

    for b in range(N_BOOT):
        idx = rng.randint(0, n, size=n)
        s64_b = np.sum((y_true[idx] - y_s64[idx])**2)
        s66_b = np.sum((y_true[idx] - y_s66[idx])**2)
        d_sse = s66_b - s64_b
        boot_delta_sse_64[b] = d_sse
        boot_delta_r2_64[b]  = -d_sse / SST

    ci_sse_mut = [float(np.percentile(boot_delta_sse_64, 2.5)), float(np.percentile(boot_delta_sse_64, 97.5))]
    ci_r2_mut  = [float(np.percentile(boot_delta_r2_64, 2.5)), float(np.percentile(boot_delta_r2_64, 97.5))]

    # 2. 10,000 Complex-Clustered Bootstrap
    print(f"  Running {N_BOOT} complex-clustered bootstrap trials...")
    unique_cmpx = np.unique(complexes)
    n_cmpx = len(unique_cmpx)
    cmpx_to_indices = {c: np.where(complexes == c)[0] for c in unique_cmpx}

    boot_clust_sse_64 = np.zeros(N_BOOT, dtype=np.float32)
    boot_clust_r2_64  = np.zeros(N_BOOT, dtype=np.float32)

    for b in range(N_BOOT):
        sampled_cmpx = rng.choice(unique_cmpx, size=n_cmpx, replace=True)
        idx_list = [cmpx_to_indices[c] for c in sampled_cmpx]
        idx = np.concatenate(idx_list)
        s64_b = np.sum((y_true[idx] - y_s64[idx])**2)
        s66_b = np.sum((y_true[idx] - y_s66[idx])**2)
        d_sse = s66_b - s64_b
        boot_clust_sse_64[b] = d_sse
        boot_clust_r2_64[b]  = -d_sse / SST

    ci_sse_clust = [float(np.percentile(boot_clust_sse_64, 2.5)), float(np.percentile(boot_clust_sse_64, 97.5))]
    ci_r2_clust  = [float(np.percentile(boot_clust_r2_64, 2.5)), float(np.percentile(boot_clust_r2_64, 97.5))]

    # 3. 20,000 Paired Permutations
    N_PERM = 20000
    print(f"  Running {N_PERM} paired permutations...")
    e64_sq = (y_true - y_s64)**2
    e66_sq = (y_true - y_s66)**2
    diff = e66_sq - e64_sq
    obs_mean_diff = float(np.mean(diff))

    signs = rng.choice([-1.0, 1.0], size=(N_PERM, n))
    perm_diffs = np.mean(signs * diff, axis=1)
    p_value_perm = float(np.mean(perm_diffs <= obs_mean_diff))

    print(f"\n  Statistical Summary vs Stage 64:")
    print(f"    Point Estimate: ΔSSE = {real_delta_sse_64:+.4f} | ΔR² = {real_delta_r2_64:+.6f}")
    print(f"    Mutation Bootstrap 95% CI (ΔSSE):  [{ci_sse_mut[0]:.4f}, {ci_sse_mut[1]:.4f}]")
    print(f"    Mutation Bootstrap 95% CI (ΔR²):   [{ci_r2_mut[0]:.6f}, {ci_r2_mut[1]:.6f}]")
    print(f"    Clustered Bootstrap 95% CI (ΔSSE): [{ci_sse_clust[0]:.4f}, {ci_sse_clust[1]:.4f}]")
    print(f"    Clustered Bootstrap 95% CI (ΔR²):  [{ci_r2_clust[0]:.6f}, {ci_r2_clust[1]:.6f}]")
    print(f"    Paired Permutation p-value:        {p_value_perm:.6f}")

    # Save summary dataframe
    df_boot = pd.DataFrame({
        'trial': np.arange(1000),
        'mutation_boot_delta_sse': boot_delta_sse_64[:1000],
        'cluster_boot_delta_sse': boot_clust_sse_64[:1000]
    })
    out_path = "results/stage66/STAGE66_BOOTSTRAP_RESULTS.csv"
    df_boot.to_csv(out_path, index=False)
    print(f"  Saved bootstrap results to {out_path}")

    stat_summary = {
        "point_delta_sse_vs_s64": real_delta_sse_64,
        "point_delta_r2_vs_s64": real_delta_r2_64,
        "point_delta_sse_vs_s65": real_delta_sse_65,
        "point_delta_r2_vs_s65": real_delta_r2_65,
        "mutation_bootstrap_95ci_sse": ci_sse_mut,
        "mutation_bootstrap_95ci_r2": ci_r2_mut,
        "cluster_bootstrap_95ci_sse": ci_sse_clust,
        "cluster_bootstrap_95ci_r2": ci_r2_clust,
        "paired_permutation_p": p_value_perm
    }
    with open("results/stage66/stage66_statistical_summary.json", "w") as f:
        json.dump(stat_summary, f, indent=2)

if __name__ == "__main__":
    main()
