"""
Stage 50 - Step 18: Formal Statistical Hypothesis Testing
Implements Section 19:
  - Paired Mutation Bootstrap (5,000 replicates)
  - Complex-Clustered Bootstrap (5,000 replicates across 93 benchmark complexes)
  - Paired Permutation Tests (10,000 permutations)
  - Evaluates:
      Delta R2 and Delta SSE: Stage 50 vs Stage 41 (Validated Champion)
      Delta R2 and Delta SSE: Stage 50 vs Stage 47 (Provisional Reference)
  - Outputs:
      * results/stage50/stage50_statistics.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import (
    STAGE50_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST
)

def run_statistics():
    print("=" * 80)
    print("STAGE 50 - STEP 18: FORMAL STATISTICAL COMPARISON")
    print("Running 5000 bootstrap replicates and 10000 permutation tests...")
    print("=" * 80)

    # 1. Load Predictions
    df_preds = pd.read_csv(STAGE50_RESULTS_DIR / "STAGE50_PREDICTIONS.csv")
    y_true = df_preds["y_true"].values.astype(np.float64)
    y41 = df_preds["y_stage41"].values.astype(np.float64)
    y47 = df_preds["y_stage47"].values.astype(np.float64)
    y50 = df_preds["y_stage50"].values.astype(np.float64)
    cids = df_preds["complex_id"].values

    u_complexes = np.unique(cids)
    n_complexes = len(u_complexes)
    n_samples = len(y_true)

    # Point estimates
    sse41 = float(np.sum((y_true - y41) ** 2))
    sse47 = float(np.sum((y_true - y47) ** 2))
    sse50 = float(np.sum((y_true - y50) ** 2))

    r2_41 = 1.0 - sse41 / BENCHMARK_SST
    r2_47 = 1.0 - sse47 / BENCHMARK_SST
    r2_50 = 1.0 - sse50 / BENCHMARK_SST

    delta_r2_vs_41 = r2_50 - r2_41
    delta_sse_vs_41 = sse50 - sse41
    delta_r2_vs_47 = r2_50 - r2_47
    delta_sse_vs_47 = sse50 - sse47

    # 2. Paired Mutation Bootstrap (5,000 replicates)
    print("Running Paired Mutation-Level Bootstrap (5,000 reps)...")
    rng = np.random.default_rng(42)
    boot_dr2_41 = []
    boot_dsse_41 = []
    boot_dr2_47 = []
    boot_dsse_47 = []

    for _ in range(5000):
        idx = rng.integers(0, n_samples, size=n_samples)
        yt_b = y_true[idx]
        y41_b = y41[idx]
        y47_b = y47[idx]
        y50_b = y50[idx]

        sse41_b = np.sum((yt_b - y41_b) ** 2)
        sse47_b = np.sum((yt_b - y47_b) ** 2)
        sse50_b = np.sum((yt_b - y50_b) ** 2)

        dr2_41 = (sse41_b - sse50_b) / BENCHMARK_SST
        dr2_47 = (sse47_b - sse50_b) / BENCHMARK_SST

        boot_dr2_41.append(dr2_41)
        boot_dsse_41.append(sse50_b - sse41_b)
        boot_dr2_47.append(dr2_47)
        boot_dsse_47.append(sse50_b - sse47_b)

    ci95_dr2_41 = [float(np.percentile(boot_dr2_41, 2.5)), float(np.percentile(boot_dr2_41, 97.5))]
    ci95_dsse_41 = [float(np.percentile(boot_dsse_41, 2.5)), float(np.percentile(boot_dsse_41, 97.5))]
    ci95_dr2_47 = [float(np.percentile(boot_dr2_47, 2.5)), float(np.percentile(boot_dr2_47, 97.5))]
    ci95_dsse_47 = [float(np.percentile(boot_dsse_47, 2.5)), float(np.percentile(boot_dsse_47, 97.5))]

    # 3. Complex-Clustered Bootstrap (5,000 replicates)
    print(f"Running Complex-Clustered Bootstrap (5,000 reps across {n_complexes} complexes)...")
    complex_indices = {cid: np.where(cids == cid)[0] for cid in u_complexes}
    clust_dr2_41 = []
    clust_dsse_41 = []
    clust_dr2_47 = []
    clust_dsse_47 = []

    for _ in range(5000):
        sampled_cids = rng.choice(u_complexes, size=n_complexes, replace=True)
        idx_list = [complex_indices[cid] for cid in sampled_cids]
        idx = np.concatenate(idx_list)

        yt_b = y_true[idx]
        y41_b = y41[idx]
        y47_b = y47[idx]
        y50_b = y50[idx]

        sse41_b = np.sum((yt_b - y41_b) ** 2)
        sse47_b = np.sum((yt_b - y47_b) ** 2)
        sse50_b = np.sum((yt_b - y50_b) ** 2)

        dr2_41 = (sse41_b - sse50_b) / BENCHMARK_SST
        dr2_47 = (sse47_b - sse50_b) / BENCHMARK_SST

        clust_dr2_41.append(dr2_41)
        clust_dsse_41.append(sse50_b - sse41_b)
        clust_dr2_47.append(dr2_47)
        clust_dsse_47.append(sse50_b - sse47_b)

    ci95_clust_dr2_41 = [float(np.percentile(clust_dr2_41, 2.5)), float(np.percentile(clust_dr2_41, 97.5))]
    ci95_clust_dsse_41 = [float(np.percentile(clust_dsse_41, 2.5)), float(np.percentile(clust_dsse_41, 97.5))]
    ci95_clust_dr2_47 = [float(np.percentile(clust_dr2_47, 2.5)), float(np.percentile(clust_dr2_47, 97.5))]
    ci95_clust_dsse_47 = [float(np.percentile(clust_dsse_47, 2.5)), float(np.percentile(clust_dsse_47, 97.5))]

    # 4. Paired Permutation Tests (10,000 permutations)
    print("Running Paired Permutation Tests (10,000 permutations)...")
    sq_err_41 = (y_true - y41) ** 2
    sq_err_47 = (y_true - y47) ** 2
    sq_err_50 = (y_true - y50) ** 2

    diff_41 = sq_err_50 - sq_err_41
    diff_47 = sq_err_50 - sq_err_47

    obs_diff_41 = np.mean(diff_41)
    obs_diff_47 = np.mean(diff_47)

    perm_41 = []
    perm_47 = []
    for _ in range(10000):
        signs = rng.choice([-1.0, 1.0], size=n_samples)
        perm_41.append(np.mean(diff_41 * signs))
        perm_47.append(np.mean(diff_47 * signs))

    perm_41 = np.array(perm_41)
    perm_47 = np.array(perm_47)

    p_val_41 = float(np.mean(np.abs(perm_41) >= np.abs(obs_diff_41)))
    p_val_47 = float(np.mean(np.abs(perm_47) >= np.abs(obs_diff_47)))

    stats_report = {
        "stage": 50,
        "n_samples": BENCHMARK_N,
        "n_complexes": BENCHMARK_N_COMPLEXES,
        "point_estimates": {
            "r2_stage41": r2_41,
            "r2_stage47": r2_47,
            "r2_stage50": r2_50,
            "sse_stage41": sse41,
            "sse_stage47": sse47,
            "sse_stage50": sse50,
            "delta_r2_vs_s41": delta_r2_vs_41,
            "delta_sse_vs_s41": delta_sse_vs_41,
            "delta_r2_vs_s47": delta_r2_vs_47,
            "delta_sse_vs_s47": delta_sse_vs_47
        },
        "paired_mutation_bootstrap_vs_s41": {
            "n_replicates": 5000,
            "delta_r2_ci95": ci95_dr2_41,
            "delta_sse_ci95": ci95_dsse_41,
            "delta_r2_std": float(np.std(boot_dr2_41)),
            "delta_sse_std": float(np.std(boot_dsse_41)),
            "prob_positive_delta_r2": float(np.mean(np.array(boot_dr2_41) > 0))
        },
        "paired_mutation_bootstrap_vs_s47": {
            "n_replicates": 5000,
            "delta_r2_ci95": ci95_dr2_47,
            "delta_sse_ci95": ci95_dsse_47,
            "delta_r2_std": float(np.std(boot_dr2_47)),
            "delta_sse_std": float(np.std(boot_dsse_47)),
            "prob_positive_delta_r2": float(np.mean(np.array(boot_dr2_47) > 0))
        },
        "complex_clustered_bootstrap_vs_s41": {
            "n_replicates": 5000,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "delta_r2_ci95": ci95_clust_dr2_41,
            "delta_sse_ci95": ci95_clust_dsse_41,
            "prob_positive_delta_r2": float(np.mean(np.array(clust_dr2_41) > 0))
        },
        "complex_clustered_bootstrap_vs_s47": {
            "n_replicates": 5000,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "delta_r2_ci95": ci95_clust_dr2_47,
            "delta_sse_ci95": ci95_clust_dsse_47,
            "prob_positive_delta_r2": float(np.mean(np.array(clust_dr2_47) > 0))
        },
        "permutation_tests": {
            "vs_stage41": {
                "n_permutations": 10000,
                "observed_mean_diff": float(obs_diff_41),
                "two_sided_p_value": p_val_41
            },
            "vs_stage47": {
                "n_permutations": 10000,
                "observed_mean_diff": float(obs_diff_47),
                "two_sided_p_value": p_val_47
            }
        }
    }

    out_json = STAGE50_RESULTS_DIR / "stage50_statistics.json"
    with open(out_json, "w") as f:
        json.dump(stats_report, f, indent=2)

    print(f"\n[OK] Statistics successfully saved to: {out_json}")
    print("\nSummary of Statistical Comparison:")
    print("  Stage 50 vs Stage 41 (Validated Champion):")
    print(f"    Point Delta R2:                 {delta_r2_vs_41:+.6f}")
    print(f"    Mutation Bootstrap 95% CI:      [{ci95_dr2_41[0]:.6f}, {ci95_dr2_41[1]:.6f}]")
    print(f"    Complex-Clustered 95% CI:       [{ci95_clust_dr2_41[0]:.6f}, {ci95_clust_dr2_41[1]:.6f}]")
    print(f"    Permutation Two-Sided p:        {p_val_41:.4f}")
    print("  Stage 50 vs Stage 47 (Provisional Reference):")
    print(f"    Point Delta R2:                 {delta_r2_vs_47:+.6f}")
    print(f"    Mutation Bootstrap 95% CI:      [{ci95_dr2_47[0]:.6f}, {ci95_dr2_47[1]:.6f}]")
    print(f"    Complex-Clustered 95% CI:       [{ci95_clust_dr2_47[0]:.6f}, {ci95_clust_dr2_47[1]:.6f}]")
    print(f"    Permutation Two-Sided p:        {p_val_47:.4f}")
    print("=" * 80)

if __name__ == "__main__":
    run_statistics()
