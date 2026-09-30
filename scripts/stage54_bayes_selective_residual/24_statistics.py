"""
Stage 54 - Step 24: Rigorous Statistical Significance Testing
Runs:
  1. Paired mutation bootstrap (>= 5000 replicates)
  2. Complex-clustered bootstrap (>= 5000 replicates)
  3. Paired permutation test (>= 10000 permutations)
Evaluates Delta R^2 and Delta SSE vs Stage 53.
Produces results/stage54/stage54_statistical_tests.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import (
    STAGE54_RESULTS_DIR, BENCHMARK_SST,
    STAGE53_BENCH_R2, STAGE53_BENCH_SSE
)


N_BOOTSTRAP = 5000
N_PERMUTATION = 10000
RANDOM_SEED = 54024


def run_statistics():
    print("=" * 80)
    print("STAGE 54 - STEP 24: STATISTICAL SIGNIFICANCE TESTING VS STAGE 53")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_file = STAGE54_RESULTS_DIR / "STAGE54_PREDICTIONS.csv"
    if not preds_file.exists():
        print(f"  Missing {preds_file}. Aborted.")
        return

    df = pd.read_csv(preds_file)
    y_true = df["y_true"].values
    y_53 = df["y_stage53"].values
    y_54 = df["y_pred"].values
    cids = df["complex_id"].values
    N = len(df)

    sse_53 = np.sum((y_true - y_53)**2)
    sse_54 = np.sum((y_true - y_54)**2)

    r2_53 = 1.0 - sse_53 / BENCHMARK_SST
    r2_54 = 1.0 - sse_54 / BENCHMARK_SST

    delta_sse = sse_54 - sse_53
    delta_r2 = r2_54 - r2_53

    print(f"  Point Estimates:")
    print(f"    Stage 53: SSE = {sse_53:.4f}, R2 = {r2_53:.6f}")
    print(f"    Stage 54: SSE = {sse_54:.4f}, R2 = {r2_54:.6f}")
    print(f"    Delta vs S53: dSSE = {delta_sse:+.4f}, dR2 = {delta_r2:+.6f}\n")

    np.random.seed(RANDOM_SEED)

    # 1. Paired Mutation Bootstrap (5000 reps)
    print(f"  Running Paired Mutation Bootstrap ({N_BOOTSTRAP} reps)...")
    boot_indices = np.random.randint(0, N, size=(N_BOOTSTRAP, N))

    sq_err_53 = (y_true - y_53)**2
    sq_err_54 = (y_true - y_54)**2

    boot_sse_53 = np.sum(sq_err_53[boot_indices], axis=1)
    boot_sse_54 = np.sum(sq_err_54[boot_indices], axis=1)

    boot_dr2 = -(boot_sse_54 - boot_sse_53) / BENCHMARK_SST

    ci_mut = (float(np.quantile(boot_dr2, 0.025)), float(np.quantile(boot_dr2, 0.975)))
    p_mut = float(np.mean(boot_dr2 <= 0.0))

    print(f"    95% CI: [{ci_mut[0]:+.6f}, {ci_mut[1]:+.6f}] | p = {p_mut:.4f}\n")

    # 2. Complex-Clustered Bootstrap (5000 reps)
    print(f"  Running Complex-Clustered Bootstrap ({N_BOOTSTRAP} reps)...")
    unique_cids = np.unique(cids)
    n_c = len(unique_cids)
    cid_to_indices = {c: np.where(cids == c)[0] for c in unique_cids}

    cluster_sse_53 = np.array([np.sum(sq_err_53[cid_to_indices[c]]) for c in unique_cids])
    cluster_sse_54 = np.array([np.sum(sq_err_54[cid_to_indices[c]]) for c in unique_cids])

    boot_c_idx = np.random.randint(0, n_c, size=(N_BOOTSTRAP, n_c))
    c_boot_sse_53 = np.sum(cluster_sse_53[boot_c_idx], axis=1)
    c_boot_sse_54 = np.sum(cluster_sse_54[boot_c_idx], axis=1)

    c_boot_dr2 = -(c_boot_sse_54 - c_boot_sse_53) / BENCHMARK_SST

    ci_clust = (float(np.quantile(c_boot_dr2, 0.025)), float(np.quantile(c_boot_dr2, 0.975)))
    p_clust = float(np.mean(c_boot_dr2 <= 0.0))

    print(f"    95% CI: [{ci_clust[0]:+.6f}, {ci_clust[1]:+.6f}] | p = {p_clust:.4f}\n")

    # 3. Paired Permutation Test (10000 perms)
    print(f"  Running Paired Permutation Test ({N_PERMUTATION} perms)...")
    diff = sq_err_54 - sq_err_53
    obs_diff_sum = np.sum(diff)

    flips = np.random.choice([-1.0, 1.0], size=(N_PERMUTATION, N))
    perm_sums = np.dot(flips, diff)

    p_perm = float(np.mean(np.abs(perm_sums) >= np.abs(obs_diff_sum)))

    print(f"    Permutation p-value: {p_perm:.5f}")

    results = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "benchmark_sample_size": N,
        "n_complexes": n_c,
        "point_estimates": {
            "r2_stage53": r2_53,
            "sse_stage53": sse_53,
            "r2_stage54": r2_54,
            "sse_stage54": sse_54,
            "delta_r2_vs_53": delta_r2,
            "delta_sse_vs_53": delta_sse
        },
        "paired_mutation_bootstrap": {
            "n_replicates": N_BOOTSTRAP,
            "ci_95": ci_mut,
            "p_value": p_mut
        },
        "complex_clustered_bootstrap": {
            "n_replicates": N_BOOTSTRAP,
            "ci_95": ci_clust,
            "p_value": p_clust
        },
        "paired_permutation_test": {
            "n_permutations": N_PERMUTATION,
            "p_value": p_perm
        }
    }

    out_json = STAGE54_RESULTS_DIR / "stage54_statistical_tests.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  [SAVED] {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    run_statistics()
