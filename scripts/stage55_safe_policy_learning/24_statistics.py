"""
Stage 55 - Step 24: Statistical Significance Testing
Performs:
  - 5,000 paired mutation bootstrap replicates
  - 5,000 PDB-clustered bootstrap replicates
  - 10,000 paired permutation tests
Calculates 95% confidence intervals and two-sided p-values for:
  Delta R^2 (Stage 55 - Stage 54)
  Delta SSE (Stage 55 - Stage 54)
Produces:
  - results/stage55/stage55_statistical_tests.json
"""

import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, BENCHMARK_SST
)


def run_statistics():
    print("=" * 80)
    print("STAGE 55 - STEP 24: STATISTICAL SIGNIFICANCE TESTING")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load benchmark predictions
    df_bm = pd.read_csv(STAGE55_RESULTS_DIR / "STAGE55_PREDICTIONS.csv")
    y_true = df_bm["y_true"].values.astype(np.float64)
    y_s54 = df_bm["y_stage54"].values.astype(np.float64)
    y_s55 = df_bm["y_pred"].values.astype(np.float64)
    cids = df_bm["complex_id"].values

    N = len(y_true)
    unique_cids = np.unique(cids)
    n_complexes = len(unique_cids)

    # Baseline residuals and squared errors
    e_s54 = y_true - y_s54
    e_s55 = y_true - y_s55
    se_s54 = e_s54 ** 2
    se_s55 = e_s55 ** 2

    sse_s54 = float(np.sum(se_s54))
    sse_s55 = float(np.sum(se_s55))
    r2_s54 = 1.0 - sse_s54 / BENCHMARK_SST
    r2_s55 = 1.0 - sse_s55 / BENCHMARK_SST

    delta_sse_obs = sse_s55 - sse_s54
    delta_r2_obs = r2_s55 - r2_s54

    print(f"Observed Benchmark Performance:")
    print(f"  Stage 54 SSE: {sse_s54:.4f} | R^2: {r2_s54:.6f}")
    print(f"  Stage 55 SSE: {sse_s55:.4f} | R^2: {r2_s55:.6f}")
    print(f"  Delta SSE:    {delta_sse_obs:+.4f}")
    print(f"  Delta R^2:    {delta_r2_obs:+.6f}")

    rng = np.random.RandomState(42)

    # 2. Paired Mutation Bootstrap (5,000 replicates)
    n_boot = 5000
    boot_delta_r2 = np.zeros(n_boot, dtype=np.float64)
    diff_se = se_s55 - se_s54

    for b in range(n_boot):
        idx = rng.randint(0, N, size=N)
        b_d_sse = np.sum(diff_se[idx])
        boot_delta_r2[b] = -b_d_sse / BENCHMARK_SST

    ci_mut_lo = float(np.percentile(boot_delta_r2, 2.5))
    ci_mut_hi = float(np.percentile(boot_delta_r2, 97.5))
    p_val_mut = float(2.0 * min(np.mean(boot_delta_r2 <= 0.0), np.mean(boot_delta_r2 >= 0.0)))
    p_val_mut = min(1.0, max(p_val_mut, 1.0 / n_boot))

    print(f"\n1. Paired Mutation Bootstrap ({n_boot} reps):")
    print(f"   95% CI: [{ci_mut_lo:+.6f}, {ci_mut_hi:+.6f}] | Two-sided p = {p_val_mut:.4f}")

    # 3. PDB Complex-Clustered Bootstrap (5,000 replicates)
    boot_clust_delta_r2 = np.zeros(n_boot, dtype=np.float64)
    cid_to_indices = {cid: np.where(cids == cid)[0] for cid in unique_cids}

    for b in range(n_boot):
        sampled_cids = rng.choice(unique_cids, size=n_complexes, replace=True)
        sampled_indices = np.concatenate([cid_to_indices[cid] for cid in sampled_cids])
        b_d_sse = np.sum(diff_se[sampled_indices])
        # Rescale to benchmark size
        b_d_sse_scaled = b_d_sse * (N / len(sampled_indices))
        boot_clust_delta_r2[b] = -b_d_sse_scaled / BENCHMARK_SST

    ci_clust_lo = float(np.percentile(boot_clust_delta_r2, 2.5))
    ci_clust_hi = float(np.percentile(boot_clust_delta_r2, 97.5))
    p_val_clust = float(2.0 * min(np.mean(boot_clust_delta_r2 <= 0.0), np.mean(boot_clust_delta_r2 >= 0.0)))
    p_val_clust = min(1.0, max(p_val_clust, 1.0 / n_boot))

    print(f"\n2. Complex-Clustered Bootstrap ({n_boot} reps):")
    print(f"   95% CI: [{ci_clust_lo:+.6f}, {ci_clust_hi:+.6f}] | Two-sided p = {p_val_clust:.4f}")

    # 4. Paired Permutation Test (10,000 permutations)
    n_perm = 10000
    perm_delta_sses = np.zeros(n_perm, dtype=np.float64)

    for p in range(n_perm):
        flip_signs = rng.choice([-1.0, 1.0], size=N)
        perm_delta_sses[p] = np.sum(diff_se * flip_signs)

    p_val_perm = float(np.mean(np.abs(perm_delta_sses) >= np.abs(delta_sse_obs)))
    p_val_perm = min(1.0, max(p_val_perm, 1.0 / n_perm))

    print(f"\n3. Paired Permutation Test ({n_perm} perms):")
    print(f"   Two-sided p = {p_val_perm:.5f}")

    # 5. Save results to JSON
    stat_results = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark_sample_size": N,
        "n_complexes": n_complexes,
        "point_estimates": {
            "r2_stage54": r2_s54,
            "sse_stage54": sse_s54,
            "r2_stage55": r2_s55,
            "sse_stage55": sse_s55,
            "delta_r2_vs_54": delta_r2_obs,
            "delta_sse_vs_54": delta_sse_obs
        },
        "paired_mutation_bootstrap": {
            "n_replicates": n_boot,
            "ci_95": [ci_mut_lo, ci_mut_hi],
            "p_value": p_val_mut
        },
        "complex_clustered_bootstrap": {
            "n_replicates": n_boot,
            "ci_95": [ci_clust_lo, ci_clust_hi],
            "p_value": p_val_clust
        },
        "paired_permutation_test": {
            "n_permutations": n_perm,
            "p_value": p_val_perm
        }
    }

    out_file = STAGE55_RESULTS_DIR / "stage55_statistical_tests.json"
    with open(out_file, "w") as f:
        json.dump(stat_results, f, indent=2)

    print(f"\nSaved statistical testing results to {out_file}")


if __name__ == "__main__":
    run_statistics()
