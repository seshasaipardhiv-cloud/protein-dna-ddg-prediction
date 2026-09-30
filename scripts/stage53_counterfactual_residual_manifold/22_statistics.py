"""
Stage 53 - Step 22: Rigorous Statistical Significance Testing
Runs:
  1. Paired mutation bootstrap (>= 5000 replicates)
  2. Complex-clustered bootstrap (>= 5000 replicates)
  3. Paired permutation test (>= 10000 permutations)
Evaluates Delta R^2 and Delta SSE vs Stage 41 and Stage 47.
Produces results/stage53/stage53_statistical_tests.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import (
    STAGE53_RESULTS_DIR, BENCHMARK_SST,
    STAGE41_BENCH_R2, STAGE41_BENCH_SSE,
    STAGE47_BENCH_R2, STAGE47_BENCH_SSE
)


N_BOOTSTRAP = 5000
N_PERMUTATION = 10000
RANDOM_SEED = 53022


def run_statistics():
    print("=" * 80)
    print("STAGE 53 - STEP 22: RIGOROUS STATISTICAL SIGNIFICANCE TESTING")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_file = STAGE53_RESULTS_DIR / "STAGE53_PREDICTIONS.csv"
    if not preds_file.exists():
        print(f"  Predictions file {preds_file} not found. Running aborted.")
        return

    df = pd.read_csv(preds_file)
    y_true = df["y_true"].values
    y_41 = df["y_stage41"].values
    y_47 = df["y_stage47"].values
    y_53 = df["y_pred"].values
    cids = df["complex_id"].values
    N = len(df)

    # Point estimates
    sse_41 = np.sum((y_true - y_41)**2)
    sse_47 = np.sum((y_true - y_47)**2)
    sse_53 = np.sum((y_true - y_53)**2)

    r2_41 = 1.0 - sse_41 / BENCHMARK_SST
    r2_47 = 1.0 - sse_47 / BENCHMARK_SST
    r2_53 = 1.0 - sse_53 / BENCHMARK_SST

    delta_sse_41 = sse_53 - sse_41
    delta_sse_47 = sse_53 - sse_47
    delta_r2_41 = r2_53 - r2_41
    delta_r2_47 = r2_53 - r2_47

    print(f"  Point Estimates:")
    print(f"    Stage 53: SSE = {sse_53:.4f}, R2 = {r2_53:.6f}")
    print(f"    Delta vs S41: dSSE = {delta_sse_41:+.4f}, dR2 = {delta_r2_41:+.6f}")
    print(f"    Delta vs S47: dSSE = {delta_sse_47:+.4f}, dR2 = {delta_r2_47:+.6f}\n")

    np.random.seed(RANDOM_SEED)

    # 1. Paired Mutation Bootstrap (5000 replicates)
    print(f"  Running Paired Mutation Bootstrap ({N_BOOTSTRAP} reps)...")
    boot_indices = np.random.randint(0, N, size=(N_BOOTSTRAP, N))

    sq_err_41 = (y_true - y_41)**2
    sq_err_47 = (y_true - y_47)**2
    sq_err_53 = (y_true - y_53)**2

    boot_sse_41 = np.sum(sq_err_41[boot_indices], axis=1)
    boot_sse_47 = np.sum(sq_err_47[boot_indices], axis=1)
    boot_sse_53 = np.sum(sq_err_53[boot_indices], axis=1)

    boot_dr2_41 = -(boot_sse_53 - boot_sse_41) / BENCHMARK_SST
    boot_dr2_47 = -(boot_sse_53 - boot_sse_47) / BENCHMARK_SST

    ci_mut_41 = (float(np.quantile(boot_dr2_41, 0.025)), float(np.quantile(boot_dr2_41, 0.975)))
    ci_mut_47 = (float(np.quantile(boot_dr2_47, 0.025)), float(np.quantile(boot_dr2_47, 0.975)))
    p_mut_41 = float(np.mean(boot_dr2_41 <= 0.0))
    p_mut_47 = float(np.mean(boot_dr2_47 <= 0.0))

    print(f"    vs S41: 95% CI [{ci_mut_41[0]:+.6f}, {ci_mut_41[1]:+.6f}] | p = {p_mut_41:.4f}")
    print(f"    vs S47: 95% CI [{ci_mut_47[0]:+.6f}, {ci_mut_47[1]:+.6f}] | p = {p_mut_47:.4f}\n")

    # 2. Complex-Clustered Bootstrap (5000 replicates)
    print(f"  Running Complex-Clustered Bootstrap ({N_BOOTSTRAP} reps)...")
    unique_cids = np.unique(cids)
    n_c = len(unique_cids)
    cid_to_indices = {c: np.where(cids == c)[0] for c in unique_cids}

    # Precompute per-cluster SSEs
    cluster_sse_41 = np.array([np.sum(sq_err_41[cid_to_indices[c]]) for c in unique_cids])
    cluster_sse_47 = np.array([np.sum(sq_err_47[cid_to_indices[c]]) for c in unique_cids])
    cluster_sse_53 = np.array([np.sum(sq_err_53[cid_to_indices[c]]) for c in unique_cids])

    boot_c_idx = np.random.randint(0, n_c, size=(N_BOOTSTRAP, n_c))
    c_boot_sse_41 = np.sum(cluster_sse_41[boot_c_idx], axis=1)
    c_boot_sse_47 = np.sum(cluster_sse_47[boot_c_idx], axis=1)
    c_boot_sse_53 = np.sum(cluster_sse_53[boot_c_idx], axis=1)

    c_boot_dr2_41 = -(c_boot_sse_53 - c_boot_sse_41) / BENCHMARK_SST
    c_boot_dr2_47 = -(c_boot_sse_53 - c_boot_sse_47) / BENCHMARK_SST

    ci_clust_41 = (float(np.quantile(c_boot_dr2_41, 0.025)), float(np.quantile(c_boot_dr2_41, 0.975)))
    ci_clust_47 = (float(np.quantile(c_boot_dr2_47, 0.025)), float(np.quantile(c_boot_dr2_47, 0.975)))
    p_clust_41 = float(np.mean(c_boot_dr2_41 <= 0.0))
    p_clust_47 = float(np.mean(c_boot_dr2_47 <= 0.0))

    print(f"    vs S41: 95% CI [{ci_clust_41[0]:+.6f}, {ci_clust_41[1]:+.6f}] | p = {p_clust_41:.4f}")
    print(f"    vs S47: 95% CI [{ci_clust_47[0]:+.6f}, {ci_clust_47[1]:+.6f}] | p = {p_clust_47:.4f}\n")

    # 3. Paired Permutation Test (10000 permutations)
    print(f"  Running Paired Permutation Test ({N_PERMUTATION} perms)...")
    # For S47 vs S53: diff = sq_err_53 - sq_err_47
    diff_47 = sq_err_53 - sq_err_47
    diff_41 = sq_err_53 - sq_err_41
    obs_diff_sum_47 = np.sum(diff_47)
    obs_diff_sum_41 = np.sum(diff_41)

    # Random signs for permutation
    flips = np.random.choice([-1.0, 1.0], size=(N_PERMUTATION, N))
    perm_sums_47 = np.dot(flips, diff_47)
    perm_sums_41 = np.dot(flips, diff_41)

    # Two-sided empirical p-value
    p_perm_47 = float(np.mean(np.abs(perm_sums_47) >= np.abs(obs_diff_sum_47)))
    p_perm_41 = float(np.mean(np.abs(perm_sums_41) >= np.abs(obs_diff_sum_41)))

    print(f"    Permutation p-value vs S41: {p_perm_41:.5f}")
    print(f"    Permutation p-value vs S47: {p_perm_47:.5f}")

    results = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "benchmark_sample_size": N,
        "n_complexes": n_c,
        "point_estimates": {
            "r2_stage41": r2_41,
            "sse_stage41": sse_41,
            "r2_stage47": r2_47,
            "sse_stage47": sse_47,
            "r2_stage53": r2_53,
            "sse_stage53": sse_53,
            "delta_r2_vs_41": delta_r2_41,
            "delta_sse_vs_41": delta_sse_41,
            "delta_r2_vs_47": delta_r2_47,
            "delta_sse_vs_47": delta_sse_47
        },
        "paired_mutation_bootstrap": {
            "n_replicates": N_BOOTSTRAP,
            "vs_stage41": {
                "ci_95": ci_mut_41,
                "p_value": p_mut_41
            },
            "vs_stage47": {
                "ci_95": ci_mut_47,
                "p_value": p_mut_47
            }
        },
        "complex_clustered_bootstrap": {
            "n_replicates": N_BOOTSTRAP,
            "vs_stage41": {
                "ci_95": ci_clust_41,
                "p_value": p_clust_41
            },
            "vs_stage47": {
                "ci_95": ci_clust_47,
                "p_value": p_clust_47
            }
        },
        "paired_permutation_test": {
            "n_permutations": N_PERMUTATION,
            "p_value_vs_stage41": p_perm_41,
            "p_value_vs_stage47": p_perm_47
        }
    }

    out_json = STAGE53_RESULTS_DIR / "stage53_statistical_tests.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  [SAVED] {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    run_statistics()
