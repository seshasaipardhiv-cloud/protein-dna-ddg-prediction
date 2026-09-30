"""
Stage 49 - Step 16: Formal Statistical Comparison
Implements Section 20:
  - Paired Mutation-Level Bootstrap (5,000 replicates)
  - Complex-Clustered Bootstrap (5,000 replicates across 93 benchmark complexes)
  - Paired Permutation Test (10,000 permutations)
  - Evaluates both:
      Delta R2 (Stage 49 vs Stage 41)
      Delta R2 (Stage 49 vs Stage 47)
  - Outputs results/stage49/stage49_statistics.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import (
    STAGE49_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST
)

N_BOOT = 5000
N_PERM = 10000

def run_statistics():
    print("=" * 80)
    print("STAGE 49 - STEP 16: FORMAL STATISTICAL COMPARISON")
    print(f"Running {N_BOOT} bootstrap replicates and {N_PERM} permutation tests...")
    print("=" * 80)

    # 1. Load Predictions
    preds_path = STAGE49_RESULTS_DIR / "STAGE49_PREDICTIONS.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {preds_path}")
    df_bm = pd.read_csv(preds_path)

    y_true = df_bm["y_true"].values.astype(np.float64)
    y_s41 = df_bm["y_stage41"].values.astype(np.float64)
    y_s47 = df_bm["y_stage47"].values.astype(np.float64)
    y_s49 = df_bm["y_stage49"].values.astype(np.float64)
    cids = df_bm["complex_id"].values

    n = len(y_true)
    u_cids = np.unique(cids)
    n_complexes = len(u_cids)

    err_sq_41 = (y_true - y_s41) ** 2
    err_sq_47 = (y_true - y_s47) ** 2
    err_sq_49 = (y_true - y_s49) ** 2

    sse_41 = np.sum(err_sq_41)
    sse_47 = np.sum(err_sq_47)
    sse_49 = np.sum(err_sq_49)

    r2_41 = 1.0 - sse_41 / BENCHMARK_SST
    r2_47 = 1.0 - sse_47 / BENCHMARK_SST
    r2_49 = 1.0 - sse_49 / BENCHMARK_SST

    delta_r2_49_41_pt = r2_49 - r2_41
    delta_sse_49_41_pt = sse_49 - sse_41
    delta_r2_49_47_pt = r2_49 - r2_47
    delta_sse_49_47_pt = sse_49 - sse_47

    # 2. Paired Mutation Bootstrap (5,000 reps)
    print("\nRunning Paired Mutation-Level Bootstrap (5,000 reps)...")
    rng = np.random.RandomState(42)
    boot_dr2_vs_41 = []
    boot_dsse_vs_41 = []
    boot_dr2_vs_47 = []
    boot_dsse_vs_47 = []

    indices = np.arange(n)
    for _ in range(N_BOOT):
        b_idx = rng.choice(indices, size=n, replace=True)
        e41_b = np.sum(err_sq_41[b_idx])
        e47_b = np.sum(err_sq_47[b_idx])
        e49_b = np.sum(err_sq_49[b_idx])

        dr2_41 = (e41_b - e49_b) / BENCHMARK_SST
        dsse_41 = e49_b - e41_b
        dr2_47 = (e47_b - e49_b) / BENCHMARK_SST
        dsse_47 = e49_b - e47_b

        boot_dr2_vs_41.append(dr2_41)
        boot_dsse_vs_41.append(dsse_41)
        boot_dr2_vs_47.append(dr2_47)
        boot_dsse_vs_47.append(dsse_47)

    # 3. Complex-Clustered Bootstrap (5,000 reps)
    print("Running Complex-Clustered Bootstrap (5,000 reps across 93 complexes)...")
    c_indices = np.arange(n_complexes)
    complex_subsets = [np.where(cids == cid)[0] for cid in u_cids]

    cboot_dr2_vs_41 = []
    cboot_dsse_vs_41 = []
    cboot_dr2_vs_47 = []
    cboot_dsse_vs_47 = []

    for _ in range(N_BOOT):
        b_c_idx = rng.choice(c_indices, size=n_complexes, replace=True)
        sample_indices = np.concatenate([complex_subsets[i] for i in b_c_idx])
        scale_factor = float(n) / float(len(sample_indices))

        e41_cb = np.sum(err_sq_41[sample_indices]) * scale_factor
        e47_cb = np.sum(err_sq_47[sample_indices]) * scale_factor
        e49_cb = np.sum(err_sq_49[sample_indices]) * scale_factor

        dr2_41 = (e41_cb - e49_cb) / BENCHMARK_SST
        dsse_41 = e49_cb - e41_cb
        dr2_47 = (e47_cb - e49_cb) / BENCHMARK_SST
        dsse_47 = e49_cb - e47_cb

        cboot_dr2_vs_41.append(dr2_41)
        cboot_dsse_vs_41.append(dsse_41)
        cboot_dr2_vs_47.append(dr2_47)
        cboot_dsse_vs_47.append(dsse_47)

    # 4. Paired Permutation Tests (10,000 permutations)
    print("Running Paired Permutation Tests (10,000 permutations)...")
    diff_49_41 = err_sq_49 - err_sq_41
    diff_49_47 = err_sq_49 - err_sq_47

    obs_mean_diff_41 = np.mean(diff_49_41)
    obs_mean_diff_47 = np.mean(diff_49_47)

    perm_diffs_41 = []
    perm_diffs_47 = []

    for _ in range(N_PERM):
        signs = rng.choice([-1.0, 1.0], size=n)
        perm_diffs_41.append(np.mean(signs * diff_49_41))
        perm_diffs_47.append(np.mean(signs * diff_49_47))

    perm_diffs_41 = np.array(perm_diffs_41)
    perm_diffs_47 = np.array(perm_diffs_47)

    p_val_perm_41_two_sided = float(np.mean(np.abs(perm_diffs_41) >= np.abs(obs_mean_diff_41)))
    p_val_perm_47_two_sided = float(np.mean(np.abs(perm_diffs_47) >= np.abs(obs_mean_diff_47)))

    stats_dict = {
        "stage": 49,
        "n_samples": BENCHMARK_N,
        "n_complexes": BENCHMARK_N_COMPLEXES,
        "point_estimates": {
            "r2_stage41": r2_41,
            "r2_stage47": r2_47,
            "r2_stage49": r2_49,
            "sse_stage41": sse_41,
            "sse_stage47": sse_47,
            "sse_stage49": sse_49,
            "delta_r2_vs_s41": delta_r2_49_41_pt,
            "delta_sse_vs_s41": delta_sse_49_41_pt,
            "delta_r2_vs_s47": delta_r2_49_47_pt,
            "delta_sse_vs_s47": delta_sse_49_47_pt
        },
        "paired_mutation_bootstrap_vs_s41": {
            "n_replicates": N_BOOT,
            "delta_r2_ci95": [float(np.percentile(boot_dr2_vs_41, 2.5)), float(np.percentile(boot_dr2_vs_41, 97.5))],
            "delta_sse_ci95": [float(np.percentile(boot_dsse_vs_41, 2.5)), float(np.percentile(boot_dsse_vs_41, 97.5))],
            "delta_r2_std": float(np.std(boot_dr2_vs_41)),
            "delta_sse_std": float(np.std(boot_dsse_vs_41)),
            "prob_positive_delta_r2": float(np.mean(np.array(boot_dr2_vs_41) > 0.0))
        },
        "paired_mutation_bootstrap_vs_s47": {
            "n_replicates": N_BOOT,
            "delta_r2_ci95": [float(np.percentile(boot_dr2_vs_47, 2.5)), float(np.percentile(boot_dr2_vs_47, 97.5))],
            "delta_sse_ci95": [float(np.percentile(boot_dsse_vs_47, 2.5)), float(np.percentile(boot_dsse_vs_47, 97.5))],
            "delta_r2_std": float(np.std(boot_dr2_vs_47)),
            "delta_sse_std": float(np.std(boot_dsse_vs_47)),
            "prob_positive_delta_r2": float(np.mean(np.array(boot_dr2_vs_47) > 0.0))
        },
        "complex_clustered_bootstrap_vs_s41": {
            "n_replicates": N_BOOT,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "delta_r2_ci95": [float(np.percentile(cboot_dr2_vs_41, 2.5)), float(np.percentile(cboot_dr2_vs_41, 97.5))],
            "delta_sse_ci95": [float(np.percentile(cboot_dsse_vs_41, 2.5)), float(np.percentile(cboot_dsse_vs_41, 97.5))],
            "prob_positive_delta_r2": float(np.mean(np.array(cboot_dr2_vs_41) > 0.0))
        },
        "complex_clustered_bootstrap_vs_s47": {
            "n_replicates": N_BOOT,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "delta_r2_ci95": [float(np.percentile(cboot_dr2_vs_47, 2.5)), float(np.percentile(cboot_dr2_vs_47, 97.5))],
            "delta_sse_ci95": [float(np.percentile(cboot_dsse_vs_47, 2.5)), float(np.percentile(cboot_dsse_vs_47, 97.5))],
            "prob_positive_delta_r2": float(np.mean(np.array(cboot_dr2_vs_47) > 0.0))
        },
        "permutation_tests": {
            "vs_stage41": {
                "n_permutations": N_PERM,
                "observed_mean_diff": float(obs_mean_diff_41),
                "two_sided_p_value": p_val_perm_41_two_sided
            },
            "vs_stage47": {
                "n_permutations": N_PERM,
                "observed_mean_diff": float(obs_mean_diff_47),
                "two_sided_p_value": p_val_perm_47_two_sided
            }
        }
    }

    out_json = STAGE49_RESULTS_DIR / "stage49_statistics.json"
    with open(out_json, "w") as f:
        json.dump(stats_dict, f, indent=2)

    print(f"\n[OK] Statistics successfully saved to: {out_json}")
    print("\nSummary of Statistical Comparison:")
    print(f"  Stage 49 vs Stage 41 (Validated Champion):")
    print(f"    Point Delta R2:                 {delta_r2_49_41_pt:+.6f}")
    print(f"    Mutation Bootstrap 95% CI:      [{stats_dict['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stats_dict['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]")
    print(f"    Complex-Clustered 95% CI:       [{stats_dict['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stats_dict['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]")
    print(f"    Permutation Two-Sided p:        {p_val_perm_41_two_sided:.4f}")
    print(f"  Stage 49 vs Stage 47 (Provisional Reference):")
    print(f"    Point Delta R2:                 {delta_r2_49_47_pt:+.6f}")
    print(f"    Mutation Bootstrap 95% CI:      [{stats_dict['paired_mutation_bootstrap_vs_s47']['delta_r2_ci95'][0]:.6f}, {stats_dict['paired_mutation_bootstrap_vs_s47']['delta_r2_ci95'][1]:.6f}]")
    print(f"    Complex-Clustered 95% CI:       [{stats_dict['complex_clustered_bootstrap_vs_s47']['delta_r2_ci95'][0]:.6f}, {stats_dict['complex_clustered_bootstrap_vs_s47']['delta_r2_ci95'][1]:.6f}]")
    print(f"    Permutation Two-Sided p:        {p_val_perm_47_two_sided:.4f}")
    print("=" * 80)

if __name__ == "__main__":
    run_statistics()
