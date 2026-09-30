"""
Stage 52 - Step 21: Rigorous Statistical Significance Audit
Computes:
  1. Mutation paired bootstrap (>=5000 replicates)
  2. Complex-clustered bootstrap (>=5000 replicates)
  3. Paired permutation test (>=10000 replicates)
Evaluates Delta R^2 and Delta SSE vs Stage 41 and Stage 47.
Produces results/stage52/stage52_statistics.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, BENCHMARK_SST


N_BOOTSTRAP = 5000
N_PERMUTATION = 10000


def run_statistics():
    print("=" * 80)
    print("STAGE 52 - STEP 21: STATISTICAL SIGNIFICANCE AUDIT")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_file = STAGE52_RESULTS_DIR / "STAGE52_PREDICTIONS.csv"
    if not preds_file.exists():
        raise RuntimeError(f"Missing {preds_file}. Run Step 20 first.")

    df = pd.read_csv(preds_file)
    y_true = df["y_true"].values.astype(np.float64)
    y_s41 = df["y_stage41"].values.astype(np.float64)
    y_s47 = df["y_stage47"].values.astype(np.float64)
    y_s52 = df["y_stage52"].values.astype(np.float64)
    complex_ids = df["complex_id"].values

    N = len(y_true)
    unique_complexes = np.unique(complex_ids)
    n_comp = len(unique_complexes)

    rng = np.random.RandomState(42)

    # 1. Mutation Paired Bootstrap (>=5000 reps)
    print(f"  Running Mutation Paired Bootstrap ({N_BOOTSTRAP} reps)...")
    boot_dr2_41 = np.zeros(N_BOOTSTRAP)
    boot_dr2_47 = np.zeros(N_BOOTSTRAP)
    boot_dsse_41 = np.zeros(N_BOOTSTRAP)

    for i in range(N_BOOTSTRAP):
        idx = rng.randint(0, N, size=N)
        yt_b = y_true[idx]
        y41_b = y_s41[idx]
        y47_b = y_s47[idx]
        y52_b = y_s52[idx]

        sst_b = np.sum((yt_b - np.mean(yt_b))**2)
        if sst_b < 1e-12:
            continue

        sse_41 = np.sum((yt_b - y41_b)**2)
        sse_47 = np.sum((yt_b - y47_b)**2)
        sse_52 = np.sum((yt_b - y52_b)**2)

        r2_41 = 1.0 - sse_41 / sst_b
        r2_47 = 1.0 - sse_47 / sst_b
        r2_52 = 1.0 - sse_52 / sst_b

        boot_dr2_41[i] = r2_52 - r2_41
        boot_dr2_47[i] = r2_52 - r2_47
        boot_dsse_41[i] = sse_52 - sse_41

    ci_mut_41 = [float(np.percentile(boot_dr2_41, 2.5)), float(np.percentile(boot_dr2_41, 97.5))]
    ci_mut_47 = [float(np.percentile(boot_dr2_47, 2.5)), float(np.percentile(boot_dr2_47, 97.5))]

    # 2. Complex-Clustered Bootstrap (>=5000 reps)
    print(f"  Running Complex-Clustered Bootstrap ({N_BOOTSTRAP} reps)...")
    clust_dr2_41 = np.zeros(N_BOOTSTRAP)
    clust_dr2_47 = np.zeros(N_BOOTSTRAP)

    comp_indices = {cid: np.where(complex_ids == cid)[0] for cid in unique_complexes}

    for i in range(N_BOOTSTRAP):
        sample_cids = rng.choice(unique_complexes, size=n_comp, replace=True)
        idx_list = [comp_indices[cid] for cid in sample_cids]
        idx = np.concatenate(idx_list)

        yt_c = y_true[idx]
        y41_c = y_s41[idx]
        y47_c = y_s47[idx]
        y52_c = y_s52[idx]

        sst_c = np.sum((yt_c - np.mean(yt_c))**2)
        if sst_c < 1e-12:
            continue

        r2_41 = 1.0 - np.sum((yt_c - y41_c)**2) / sst_c
        r2_47 = 1.0 - np.sum((yt_c - y47_c)**2) / sst_c
        r2_52 = 1.0 - np.sum((yt_c - y52_c)**2) / sst_c

        clust_dr2_41[i] = r2_52 - r2_41
        clust_dr2_47[i] = r2_52 - r2_47

    ci_clust_41 = [float(np.percentile(clust_dr2_41, 2.5)), float(np.percentile(clust_dr2_41, 97.5))]
    ci_clust_47 = [float(np.percentile(clust_dr2_47, 2.5)), float(np.percentile(clust_dr2_47, 97.5))]

    # 3. Paired Permutation Test (>=10000 reps)
    print(f"  Running Paired Permutation Test ({N_PERMUTATION} reps)...")
    diff_41 = (y_true - y_s52)**2 - (y_true - y_s41)**2
    actual_dsse_41 = np.sum(diff_41)

    diff_47 = (y_true - y_s52)**2 - (y_true - y_s47)**2
    actual_dsse_47 = np.sum(diff_47)

    perm_dsse_41 = np.zeros(N_PERMUTATION)
    perm_dsse_47 = np.zeros(N_PERMUTATION)

    for i in range(N_PERMUTATION):
        signs = rng.choice([-1.0, 1.0], size=N)
        perm_dsse_41[i] = np.sum(diff_41 * signs)
        perm_dsse_47[i] = np.sum(diff_47 * signs)

    p_val_41 = float(np.mean(perm_dsse_41 <= actual_dsse_41))
    p_val_47 = float(np.mean(perm_dsse_47 <= actual_dsse_47))

    # 4. Complex-level gains/losses
    improved_c = 0
    worsened_c = 0
    unchanged_c = 0
    complex_deltas = []

    for cid in unique_complexes:
        m = (complex_ids == cid)
        sse_base_c = np.sum((y_true[m] - y_s41[m])**2)
        sse_cand_c = np.sum((y_true[m] - y_s52[m])**2)
        d = sse_cand_c - sse_base_c
        complex_deltas.append(d)
        if d < -1e-6:
            improved_c += 1
        elif d > 1e-6:
            worsened_c += 1
        else:
            unchanged_c += 1

    stats_summary = {
        "mutation_bootstrap": {
            "replicates": N_BOOTSTRAP,
            "delta_r2_vs_s41_ci": ci_mut_41,
            "delta_r2_vs_s47_ci": ci_mut_47,
            "median_delta_r2_vs_s41": float(np.median(boot_dr2_41)),
            "median_delta_r2_vs_s47": float(np.median(boot_dr2_47))
        },
        "complex_clustered_bootstrap": {
            "replicates": N_BOOTSTRAP,
            "delta_r2_vs_s41_ci": ci_clust_41,
            "delta_r2_vs_s47_ci": ci_clust_47,
            "median_delta_r2_vs_s41": float(np.median(clust_dr2_41)),
            "median_delta_r2_vs_s47": float(np.median(clust_dr2_47))
        },
        "permutation_test": {
            "replicates": N_PERMUTATION,
            "p_value_vs_s41": p_val_41,
            "p_value_vs_s47": p_val_47
        },
        "complex_summary": {
            "total_complexes": n_comp,
            "improved": improved_c,
            "worsened": worsened_c,
            "unchanged": unchanged_c,
            "pct_improved": float(improved_c / n_comp * 100.0),
            "median_delta_sse": float(np.median(complex_deltas)),
            "mean_delta_sse": float(np.mean(complex_deltas))
        }
    }

    out_file = STAGE52_RESULTS_DIR / "stage52_statistics.json"
    with open(out_file, "w") as f:
        json.dump(stats_summary, f, indent=2)

    print(f"\n  [SAVED] {out_file}")
    print(f"  Mutation Bootstrap 95% CI (vs S41): [{ci_mut_41[0]:+.6f}, {ci_mut_41[1]:+.6f}]")
    print(f"  Mutation Bootstrap 95% CI (vs S47): [{ci_mut_47[0]:+.6f}, {ci_mut_47[1]:+.6f}]")
    print(f"  Clustered Bootstrap 95% CI (vs S41): [{ci_clust_41[0]:+.6f}, {ci_clust_41[1]:+.6f}]")
    print(f"  Permutation p-value (vs S41):       {p_val_41:.4f}")
    print(f"  Permutation p-value (vs S47):       {p_val_47:.4f}")
    print(f"  Complexes Improved:                 {improved_c}/{n_comp} ({improved_c/n_comp*100:.1f}%)")
    print("=" * 80)


if __name__ == "__main__":
    run_statistics()
