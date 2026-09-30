"""
Stage 67 - Script 41: Statistical Testing & Bootstrap Inference
Executes:
  - 20,000 paired mutation bootstrap replicates
  - 20,000 complex-clustered bootstrap replicates
  - 50,000 paired permutation trials
  - 93-complex sign test
Outputs:
  results/stage67/STAGE67_BOOTSTRAP_RESULTS.csv
  results/stage67/stage67_statistical_summary.json
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 41: Statistical Validation & Hypothesis Testing ===")

    bench = pd.read_csv("results/stage67/STAGE67_PREDICTIONS.csv")
    y_true = bench['y_true'].values
    y_s64  = bench['y_stage64'].values
    y_s66  = bench['y_stage66'].values
    y_s67  = bench['y_stage67'].values
    cmpx   = bench['complex_id'].values

    SST = 1444.0118
    N = len(y_true)

    e_s64_sq = (y_true - y_s64)**2
    e_s66_sq = (y_true - y_s66)**2
    e_s67_sq = (y_true - y_s67)**2

    point_delta_sse_64 = float(np.sum(e_s67_sq) - np.sum(e_s64_sq))
    point_delta_r2_64  = -point_delta_sse_64 / SST

    point_delta_sse_66 = float(np.sum(e_s67_sq) - np.sum(e_s66_sq))
    point_delta_r2_66  = -point_delta_sse_66 / SST

    # 1. 20,000 Paired Mutation Bootstrap
    N_BOOT = 20000
    rng = np.random.RandomState(42)

    boot_indices = rng.randint(0, N, size=(N_BOOT, N))
    diff_sse_64 = e_s67_sq - e_s64_sq
    diff_sse_66 = e_s67_sq - e_s66_sq

    boot_d_sse_64 = np.sum(diff_sse_64[boot_indices], axis=1)
    boot_d_r2_64  = -boot_d_sse_64 / SST

    boot_d_sse_66 = np.sum(diff_sse_66[boot_indices], axis=1)
    boot_d_r2_66  = -boot_d_sse_66 / SST

    ci_mut_sse_64 = [float(np.percentile(boot_d_sse_64, 2.5)), float(np.percentile(boot_d_sse_64, 97.5))]
    ci_mut_r2_64  = [float(np.percentile(boot_d_r2_64, 2.5)), float(np.percentile(boot_d_r2_64, 97.5))]

    ci_mut_sse_66 = [float(np.percentile(boot_d_sse_66, 2.5)), float(np.percentile(boot_d_sse_66, 97.5))]
    ci_mut_r2_66  = [float(np.percentile(boot_d_r2_66, 2.5)), float(np.percentile(boot_d_r2_66, 97.5))]

    # 2. 20,000 Complex-Clustered Bootstrap
    unique_cmpx = np.unique(cmpx)
    n_cmpx = len(unique_cmpx)

    cmpx_to_indices = {c: np.where(cmpx == c)[0] for c in unique_cmpx}
    cmpx_diff_sse_64 = np.array([np.sum(diff_sse_64[cmpx_to_indices[c]]) for c in unique_cmpx])
    cmpx_diff_sse_66 = np.array([np.sum(diff_sse_66[cmpx_to_indices[c]]) for c in unique_cmpx])

    boot_cmpx_idx = rng.randint(0, n_cmpx, size=(N_BOOT, n_cmpx))
    clu_d_sse_64 = np.sum(cmpx_diff_sse_64[boot_cmpx_idx], axis=1)
    clu_d_r2_64  = -clu_d_sse_64 / SST

    clu_d_sse_66 = np.sum(cmpx_diff_sse_66[boot_cmpx_idx], axis=1)
    clu_d_r2_66  = -clu_d_sse_66 / SST

    ci_clu_sse_64 = [float(np.percentile(clu_d_sse_64, 2.5)), float(np.percentile(clu_d_sse_64, 97.5))]
    ci_clu_r2_64  = [float(np.percentile(clu_d_r2_64, 2.5)), float(np.percentile(clu_d_r2_64, 97.5))]

    # 3. 50,000 Paired Permutation Test (vs Stage 64)
    N_PERM = 50000
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, N))
    perm_d_sse = np.sum(diff_sse_64[None, :] * signs, axis=1)
    p_perm_64 = float(np.mean(perm_d_sse <= point_delta_sse_64))

    # 4. Complex Sign Test
    cmpx_sse_64 = bench.groupby('complex_id').apply(lambda g: np.sum((g['y_true'] - g['y_stage64'])**2))
    cmpx_sse_66 = bench.groupby('complex_id').apply(lambda g: np.sum((g['y_true'] - g['y_stage66'])**2))
    cmpx_sse_67 = bench.groupby('complex_id').apply(lambda g: np.sum((g['y_true'] - g['y_stage67'])**2))

    n_improved_64 = int(np.sum(cmpx_sse_67 < cmpx_sse_64))
    n_improved_66 = int(np.sum(cmpx_sse_67 < cmpx_sse_66))

    print(f"  Mutation Bootstrap 95% CI vs S64 (R²): [{ci_mut_r2_64[0]:+.6f}, {ci_mut_r2_64[1]:+.6f}]")
    print(f"  Complex Bootstrap 95% CI vs S64 (R²):  [{ci_clu_r2_64[0]:+.6f}, {ci_clu_r2_64[1]:+.6f}]")
    print(f"  Paired Permutation Test vs S64:        p = {p_perm_64:.6f}")
    print(f"  Complex Sign Test vs S64:              {n_improved_64} / {n_cmpx} ({n_improved_64/n_cmpx*100:.1f}%)")
    print(f"  Complex Sign Test vs S66:              {n_improved_66} / {n_cmpx} ({n_improved_66/n_cmpx*100:.1f}%)")

    # Save bootstrap sample statistics
    df_boot = pd.DataFrame({
        'boot_delta_sse_vs_s64': boot_d_sse_64[:1000],
        'boot_delta_r2_vs_s64': boot_d_r2_64[:1000],
        'boot_delta_sse_vs_s66': boot_d_sse_66[:1000],
        'boot_delta_r2_vs_s66': boot_d_r2_66[:1000]
    })
    out_boot_csv = "results/stage67/STAGE67_BOOTSTRAP_RESULTS.csv"
    df_boot.to_csv(out_boot_csv, index=False)

    summary = {
        "point_delta_sse_vs_s64": point_delta_sse_64,
        "point_delta_r2_vs_s64": point_delta_r2_64,
        "point_delta_sse_vs_s66": point_delta_sse_66,
        "point_delta_r2_vs_s66": point_delta_r2_66,
        "mutation_bootstrap_95ci_sse_vs_s64": ci_mut_sse_64,
        "mutation_bootstrap_95ci_r2_vs_s64": ci_mut_r2_64,
        "complex_bootstrap_95ci_sse_vs_s64": ci_clu_sse_64,
        "complex_bootstrap_95ci_r2_vs_s64": ci_clu_r2_64,
        "paired_permutation_p_vs_s64": p_perm_64,
        "complex_sign_test_improved_vs_s64": n_improved_64,
        "complex_sign_test_improved_vs_s66": n_improved_66,
        "total_unseen_complexes": n_cmpx
    }

    out_summary_json = "results/stage67/stage67_statistical_summary.json"
    with open(out_summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"  Saved STAGE67_BOOTSTRAP_RESULTS.csv and stage67_statistical_summary.json")

if __name__ == "__main__":
    main()
