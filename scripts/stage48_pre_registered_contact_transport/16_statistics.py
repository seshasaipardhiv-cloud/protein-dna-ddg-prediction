"""
Stage 48 - Step 16: Formal Statistical Comparison
Implements Section 18:
  - Paired Mutation-Level Bootstrap (5,000 replicates)
  - Complex-Clustered Bootstrap (5,000 replicates across 93 benchmark complexes)
  - Paired Permutation Test (10,000 permutations)
  - Evaluates both:
      Delta R2 (Stage 48 vs Stage 41)
      Delta R2 (Stage 48 vs Stage 47)
  - Outputs results/stage48/stage48_statistics.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import (
    STAGE48_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST
)

N_BOOT = 5000
N_PERM = 10000

def run_statistics():
    print("=" * 80)
    print("STAGE 48 - STEP 16: FORMAL STATISTICAL COMPARISON")
    print(f"Running {N_BOOT} bootstrap replicates and {N_PERM} permutation tests...")
    print("=" * 80)

    # 1. Load Predictions
    preds_path = STAGE48_RESULTS_DIR / "STAGE48_PREDICTIONS.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing predictions file: {preds_path}")
    df_bm = pd.read_csv(preds_path)

    y_true = df_bm["y_true"].values.astype(np.float64)
    y_s41 = df_bm["y_stage41"].values.astype(np.float64)
    y_s47 = df_bm["y_stage47"].values.astype(np.float64)
    y_s48 = df_bm["y_stage48"].values.astype(np.float64)
    cids = df_bm["complex_id"].values

    n = len(y_true)
    u_cids = np.unique(cids)
    n_complexes = len(u_cids)

    # Base point estimates
    err_sq_41 = (y_true - y_s41) ** 2
    err_sq_47 = (y_true - y_s47) ** 2
    err_sq_48 = (y_true - y_s48) ** 2

    sse_41 = np.sum(err_sq_41)
    sse_47 = np.sum(err_sq_47)
    sse_48 = np.sum(err_sq_48)

    r2_41 = 1.0 - sse_41 / BENCHMARK_SST
    r2_47 = 1.0 - sse_47 / BENCHMARK_SST
    r2_48 = 1.0 - sse_48 / BENCHMARK_SST

    delta_r2_48_41_pt = r2_48 - r2_41
    delta_sse_48_41_pt = sse_48 - sse_41
    delta_r2_48_47_pt = r2_48 - r2_47
    delta_sse_48_47_pt = sse_48 - sse_47

    # 2. Paired Mutation-Level Bootstrap (N_BOOT = 5000)
    print("\nRunning Paired Mutation-Level Bootstrap (5,000 reps)...")
    rng = np.random.RandomState(42)
    boot_dr2_vs_41 = []
    boot_dsse_vs_41 = []
    boot_dr2_vs_47 = []
    boot_dsse_vs_47 = []

    indices = np.arange(n)
    for _ in range(N_BOOT):
        b_idx = rng.choice(indices, size=n, replace=True)
        # Pointwise squared errors on bootstrap resample
        e41_b = np.sum(err_sq_41[b_idx])
        e47_b = np.sum(err_sq_47[b_idx])
        e48_b = np.sum(err_sq_48[b_idx])

        # Centering bootstrap around benchmark SST
        dr2_41 = (e41_b - e48_b) / BENCHMARK_SST
        dsse_41 = e48_b - e41_b
        dr2_47 = (e47_b - e48_b) / BENCHMARK_SST
        dsse_47 = e48_b - e47_b

        boot_dr2_vs_41.append(dr2_41)
        boot_dsse_vs_41.append(dsse_41)
        boot_dr2_vs_47.append(dr2_47)
        boot_dsse_vs_47.append(dsse_47)

    # 3. Complex-Clustered Bootstrap (N_BOOT = 5000)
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
        e48_cb = np.sum(err_sq_48[sample_indices]) * scale_factor

        dr2_41 = (e41_cb - e48_cb) / BENCHMARK_SST
        dsse_41 = e48_cb - e41_cb
        dr2_47 = (e47_cb - e48_cb) / BENCHMARK_SST
        dsse_47 = e48_cb - e47_cb

        cboot_dr2_vs_41.append(dr2_41)
        cboot_dsse_vs_41.append(dsse_41)
        cboot_dr2_vs_47.append(dr2_47)
        cboot_dsse_vs_47.append(dsse_47)

    # 4. Paired Permutation Tests (N_PERM = 10000)
    print("Running Paired Permutation Tests (10,000 permutations)...")
    diff_48_41 = err_sq_48 - err_sq_41
    diff_48_47 = err_sq_48 - err_sq_47

    obs_mean_diff_41 = np.mean(diff_48_41)
    obs_mean_diff_47 = np.mean(diff_48_47)

    perm_diffs_41 = []
    perm_diffs_47 = []

    for _ in range(N_PERM):
        signs = rng.choice([-1.0, 1.0], size=n)
        perm_diffs_41.append(np.mean(signs * diff_48_41))
        perm_diffs_47.append(np.mean(signs * diff_48_47))

    perm_diffs_41 = np.array(perm_diffs_41)
    perm_diffs_47 = np.array(perm_diffs_47)

    p_val_perm_41_two_sided = float(np.mean(np.abs(perm_diffs_41) >= np.abs(obs_mean_diff_41)))
    p_val_perm_41_one_sided = float(np.mean(perm_diffs_41 <= obs_mean_diff_41))

    p_val_perm_47_two_sided = float(np.mean(np.abs(perm_diffs_47) >= np.abs(obs_mean_diff_47)))
    p_val_perm_47_one_sided = float(np.mean(perm_diffs_47 <= obs_mean_diff_47))

    # Compile Statistics Dict
    stats_dict = {
        "stage": 48,
        "n_samples": BENCHMARK_N,
        "n_complexes": BENCHMARK_N_COMPLEXES,
        "point_estimates": {
            "r2_stage41": r2_41,
            "r2_stage47": r2_47,
            "r2_stage48": r2_48,
            "sse_stage41": sse_41,
            "sse_stage47": sse_47,
            "sse_stage48": sse_48,
            "delta_r2_vs_s41": delta_r2_48_41_pt,
            "delta_sse_vs_s41": delta_sse_48_41_pt,
            "delta_r2_vs_s47": delta_r2_48_47_pt,
            "delta_sse_vs_s47": delta_sse_48_47_pt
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
                "two_sided_p_value": p_val_perm_41_two_sided,
                "one_sided_p_value": p_val_perm_41_one_sided
            },
            "vs_stage47": {
                "n_permutations": N_PERM,
                "observed_mean_diff": float(obs_mean_diff_47),
                "two_sided_p_value": p_val_perm_47_two_sided,
                "one_sided_p_value": p_val_perm_47_one_sided
            }
        }
    }

    out_json = STAGE48_RESULTS_DIR / "stage48_statistics.json"
    with open(out_json, "w") as f:
        json.dump(stats_dict, f, indent=2)

    print(f"\n[OK] Statistics successfully saved to: {out_json}")
    print("\nSummary of Statistical Comparison:")
    print(f"  Stage 48 vs Stage 41 (Validated Champion):")
    print(f"    Point Delta R2:                 {delta_r2_48_41_pt:+.6f}")
    print(f"    Mutation Bootstrap 95% CI:      [{stats_dict['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stats_dict['paired_mutation_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]")
    print(f"    Complex-Clustered 95% CI:       [{stats_dict['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][0]:.6f}, {stats_dict['complex_clustered_bootstrap_vs_s41']['delta_r2_ci95'][1]:.6f}]")
    print(f"    Permutation Two-Sided p:        {p_val_perm_41_two_sided:.4f}")
    print(f"  Stage 48 vs Stage 47 (Provisional Champion):")
    print(f"    Point Delta R2:                 {delta_r2_48_47_pt:+.6f}")
    print(f"    Mutation Bootstrap 95% CI:      [{stats_dict['paired_mutation_bootstrap_vs_s47']['delta_r2_ci95'][0]:.6f}, {stats_dict['paired_mutation_bootstrap_vs_s47']['delta_r2_ci95'][1]:.6f}]")
    print(f"    Complex-Clustered 95% CI:       [{stats_dict['complex_clustered_bootstrap_vs_s47']['delta_r2_ci95'][0]:.6f}, {stats_dict['complex_clustered_bootstrap_vs_s47']['delta_r2_ci95'][1]:.6f}]")
    print(f"    Permutation Two-Sided p:        {p_val_perm_47_two_sided:.4f}")
    print("=" * 80)

if __name__ == "__main__":
    run_statistics()
