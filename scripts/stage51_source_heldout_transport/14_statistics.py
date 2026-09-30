"""
Stage 51 - Step 14: Statistical Analysis
Computes paired bootstrap CIs and permutation p-values for Stage 51 vs Stage 41/47.

Outputs:
  - results/stage51/stage51_statistics.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import (
    STAGE51_RESULTS_DIR, BENCHMARK_SST, BENCHMARK_N, compute_metrics,
    STAGE41_CHAMPION, STAGE47_WORKING_CHAMPION, TARGET_R2, TARGET_SSE
)

N_BOOTSTRAP = 5000
N_PERMUTATIONS = 1000


def run_statistics():
    print("=" * 80)
    print("STAGE 51 - STEP 14: STATISTICAL ANALYSIS")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load predictions
    df_bm = pd.read_csv(STAGE51_RESULTS_DIR / "STAGE51_PREDICTIONS.csv")
    y_true = df_bm["y_true"].values.astype(np.float64)
    y_s41  = df_bm["y_stage41"].values.astype(np.float64)
    y_s47  = df_bm["y_stage47"].values.astype(np.float64)
    y_s51  = df_bm["y_stage51"].values.astype(np.float64)
    cids   = df_bm["complex_id"].values

    m41 = compute_metrics(y_true, y_s41)
    m47 = compute_metrics(y_true, y_s47)
    m51 = compute_metrics(y_true, y_s51)

    n = len(y_true)
    rng = np.random.default_rng(seed=42)

    # 1. Paired-mutation bootstrap CI (mutation-level)
    def bootstrap_delta_r2(y_t, y_a, y_b, n_boot=N_BOOTSTRAP):
        deltas = []
        idx = np.arange(n)
        for _ in range(n_boot):
            samp = rng.choice(idx, size=n, replace=True)
            sse_a = float(np.sum((y_t[samp] - y_a[samp]) ** 2))
            sse_b = float(np.sum((y_t[samp] - y_b[samp]) ** 2))
            r2_a = 1.0 - sse_a / BENCHMARK_SST
            r2_b = 1.0 - sse_b / BENCHMARK_SST
            deltas.append(r2_b - r2_a)
        return np.array(deltas)

    print("Computing paired bootstrap (mutation-level)...")
    deltas_51_vs_41 = bootstrap_delta_r2(y_true, y_s41, y_s51)
    deltas_51_vs_47 = bootstrap_delta_r2(y_true, y_s47, y_s51)

    ci95_51_vs_41 = [float(np.percentile(deltas_51_vs_41, 2.5)),
                     float(np.percentile(deltas_51_vs_41, 97.5))]
    ci95_51_vs_47 = [float(np.percentile(deltas_51_vs_47, 2.5)),
                     float(np.percentile(deltas_51_vs_47, 97.5))]

    # 2. Complex-level bootstrap CI
    unique_cids = np.unique(cids)
    n_cids = len(unique_cids)
    print("Computing complex-level bootstrap...")

    def bootstrap_complex_delta_r2(y_t, y_a, y_b, cids_arr, n_boot=N_BOOTSTRAP):
        deltas = []
        unique = np.unique(cids_arr)
        for _ in range(n_boot):
            samp_cids = rng.choice(unique, size=n_cids, replace=True)
            idx_samp = np.concatenate([np.where(cids_arr == c)[0] for c in samp_cids])
            sse_a = float(np.sum((y_t[idx_samp] - y_a[idx_samp]) ** 2))
            sse_b = float(np.sum((y_t[idx_samp] - y_b[idx_samp]) ** 2))
            r2_a = 1.0 - sse_a / BENCHMARK_SST
            r2_b = 1.0 - sse_b / BENCHMARK_SST
            deltas.append(r2_b - r2_a)
        return np.array(deltas)

    cplx_deltas_51_vs_41 = bootstrap_complex_delta_r2(y_true, y_s41, y_s51, cids)
    cplx_deltas_51_vs_47 = bootstrap_complex_delta_r2(y_true, y_s47, y_s51, cids)

    cplx_ci95_51_vs_41 = [float(np.percentile(cplx_deltas_51_vs_41, 2.5)),
                           float(np.percentile(cplx_deltas_51_vs_41, 97.5))]
    cplx_ci95_51_vs_47 = [float(np.percentile(cplx_deltas_51_vs_47, 2.5)),
                           float(np.percentile(cplx_deltas_51_vs_47, 97.5))]

    # 3. Permutation test (H0: correction = random)
    print("Computing permutation test...")
    correction = y_s51 - y_s41
    obs_delta_r2_vs_41 = m51["r2"] - m41["r2"]

    perm_deltas = []
    for _ in range(N_PERMUTATIONS):
        c_perm = rng.permutation(correction)
        y_perm = y_s41 + c_perm
        sse_perm = float(np.sum((y_true - y_perm) ** 2))
        r2_perm = 1.0 - sse_perm / BENCHMARK_SST
        perm_deltas.append(r2_perm - m41["r2"])

    p_permutation = float(np.mean(np.array(perm_deltas) >= obs_delta_r2_vs_41))

    # 4. Print summary
    print(f"\nPoint Estimates:")
    print(f"  Stage 41 R²: {m41['r2']:.6f}, SSE: {m41['sse']:.4f}")
    print(f"  Stage 47 R²: {m47['r2']:.6f}, SSE: {m47['sse']:.4f}")
    print(f"  Stage 51 R²: {m51['r2']:.6f}, SSE: {m51['sse']:.4f}")
    print(f"\nMutation-level Bootstrap (N={N_BOOTSTRAP}):")
    print(f"  Δ R² (S51 vs S41): {m51['r2']-m41['r2']:+.6f}, 95% CI = {ci95_51_vs_41}")
    print(f"  Δ R² (S51 vs S47): {m51['r2']-m47['r2']:+.6f}, 95% CI = {ci95_51_vs_47}")
    print(f"\nComplex-level Bootstrap (N={N_BOOTSTRAP}):")
    print(f"  Δ R² (S51 vs S41): 95% CI = {cplx_ci95_51_vs_41}")
    print(f"  Δ R² (S51 vs S47): 95% CI = {cplx_ci95_51_vs_47}")
    print(f"\nPermutation test (H0: correction is random): p = {p_permutation:.4f}")

    # 5. Verdict
    ci_excludes_zero_vs_41 = ci95_51_vs_41[0] > 0
    ci_excludes_zero_vs_47 = ci95_51_vs_47[0] > 0
    statistically_validated = ci_excludes_zero_vs_41 and (p_permutation < 0.05)

    verdict = "STATISTICALLY_VALIDATED" if statistically_validated else "NOT_STATISTICALLY_VALIDATED"
    print(f"\nStatistical Verdict: {verdict}")

    statistics = {
        "stage": 51,
        "n_samples": int(n),
        "n_complexes": int(n_cids),
        "benchmark_sst": BENCHMARK_SST,
        "point_estimates": {
            "r2_stage41": m41["r2"],
            "r2_stage47": m47["r2"],
            "r2_stage51": m51["r2"],
            "sse_stage41": m41["sse"],
            "sse_stage47": m47["sse"],
            "sse_stage51": m51["sse"],
            "delta_r2_vs_s41": m51["r2"] - m41["r2"],
            "delta_r2_vs_s47": m51["r2"] - m47["r2"],
            "delta_sse_vs_s41": m51["sse"] - m41["sse"],
            "delta_sse_vs_s47": m51["sse"] - m47["sse"]
        },
        "mutation_bootstrap": {
            "n_replicates": N_BOOTSTRAP,
            "ci95_delta_r2_vs_s41": ci95_51_vs_41,
            "ci95_delta_r2_vs_s47": ci95_51_vs_47,
            "ci95_excludes_zero_vs_s41": ci_excludes_zero_vs_41
        },
        "complex_bootstrap": {
            "n_replicates": N_BOOTSTRAP,
            "ci95_delta_r2_vs_s41": cplx_ci95_51_vs_41,
            "ci95_delta_r2_vs_s47": cplx_ci95_51_vs_47
        },
        "permutation_test": {
            "n_permutations": N_PERMUTATIONS,
            "observed_delta_r2_vs_s41": obs_delta_r2_vs_41,
            "p_value": p_permutation,
            "h0_rejected_at_0.05": p_permutation < 0.05
        },
        "verdict": verdict,
        "statistically_validated": statistically_validated
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_statistics.json"
    with open(out_json, "w") as f:
        json.dump(statistics, f, indent=2)

    print(f"\n[OK] Statistics saved to: {out_json}")
    print("=" * 80)
    return statistics


if __name__ == "__main__":
    run_statistics()
