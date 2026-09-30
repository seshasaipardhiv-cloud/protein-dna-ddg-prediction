"""
Stage 46 - Step 11: Statistical Significance & Bootstrap Analysis
Computes:
  - 2,000 paired bootstrap replicates vs Stage 41 and vs Stage 44 provisional (0.280252)
  - 10,000 paired permutations for exact p-values
  - 2,000 complex-clustered bootstrap replicates
Outputs:
  - results/stage46/stage46_statistics.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage46 import BENCHMARK_SST
from src.models.stage46.statistics import (
    paired_bootstrap_test,
    paired_permutation_test,
    complex_clustered_bootstrap
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_statistics():
    print("=" * 70)
    print("STAGE 46 - STEP 11: STATISTICAL SIGNIFICANCE & BOOTSTRAP ANALYSIS")
    print("=" * 70)

    # 1. Load predictions
    preds_df = pd.read_csv(OUTPUT_DIR / "STAGE46_PREDICTIONS.csv")
    y_true = preds_df["y_true"].values
    y_s41 = preds_df["y_stage41"].values
    y_s46 = preds_df["y_stage46"].values
    cids = preds_df["complex_id"].values

    # Stage 44 provisional best observed values:
    s44_r2 = 0.280252
    s44_sse = 1039.3252

    # 2. Paired Bootstrap vs Stage 41
    print("\nRunning 2,000 Paired Bootstrap Replicates vs Stage 41...")
    boot_s41 = paired_bootstrap_test(
        y_true=y_true,
        y_base=y_s41,
        y_cand=y_s46,
        n_replicates=2000,
        seed=42,
        sst=BENCHMARK_SST
    )
    print(f"  ΔR² vs S41: {boot_s41['delta_r2_point']:+.6f} (95% CI: [{boot_s41['delta_r2_ci95'][0]:+.6f}, {boot_s41['delta_r2_ci95'][1]:+.6f}])")
    print(f"  ΔSSE vs S41: {boot_s41['delta_sse_point']:.4f} (95% CI: [{boot_s41['delta_sse_ci95'][0]:.4f}, {boot_s41['delta_sse_ci95'][1]:.4f}])")
    print(f"  Prob(ΔR² > 0): {boot_s41['prob_r2_positive'] * 100:.1f}%")

    # 3. Paired Permutation Test vs Stage 41
    print("\nRunning 10,000 Permutations vs Stage 41...")
    perm_s41 = paired_permutation_test(
        y_true=y_true,
        y_base=y_s41,
        y_cand=y_s46,
        n_permutations=10000,
        seed=42
    )
    print(f"  Permutation p-value (one-sided): {perm_s41['one_sided_p_val']:.4f}")
    print(f"  Permutation p-value (two-sided): {perm_s41['two_sided_p_val']:.4f}")

    # 4. Complex-Clustered Bootstrap vs Stage 41
    print("\nRunning 2,000 Complex-Clustered Bootstrap Replicates vs Stage 41...")
    cluster_s41 = complex_clustered_bootstrap(
        y_true=y_true,
        y_base=y_s41,
        y_cand=y_s46,
        complex_ids=cids,
        n_replicates=2000,
        seed=42,
        sst=BENCHMARK_SST
    )
    print(f"  Complex Clustered 95% CI: [{cluster_s41['complex_delta_r2_ci95'][0]:+.6f}, {cluster_s41['complex_delta_r2_ci95'][1]:+.6f}]")
    print(f"  Prob(Complex ΔR² > 0): {cluster_s41['prob_complex_r2_positive'] * 100:.1f}%")

    # 5. Metrics vs Stage 44 Provisional Reference
    sse_s46 = float(np.sum((y_true - y_s46) ** 2))
    r2_s46 = float(1.0 - sse_s46 / BENCHMARK_SST)
    delta_r2_vs_s44 = r2_s46 - s44_r2
    delta_sse_vs_s44 = sse_s46 - s44_sse

    stat_results = {
        "benchmark_sample_size": len(y_true),
        "benchmark_sst": BENCHMARK_SST,
        "stage41_baseline": {
            "r2": 0.278143,
            "sse": 1042.3707
        },
        "stage44_provisional_reference": {
            "r2": s44_r2,
            "sse": s44_sse
        },
        "stage46_champion": {
            "r2": r2_s46,
            "sse": sse_s46,
            "delta_r2_vs_s41": boot_s41["delta_r2_point"],
            "delta_sse_vs_s41": boot_s41["delta_sse_point"],
            "delta_r2_vs_s44": delta_r2_vs_s44,
            "delta_sse_vs_s44": delta_sse_vs_s44,
            "beats_s44_provisional": bool((r2_s46 > s44_r2) and (sse_s46 < s44_sse)),
        },
        "paired_bootstrap_vs_s41": boot_s41,
        "paired_permutation_vs_s41": perm_s41,
        "complex_clustered_bootstrap_vs_s41": cluster_s41,
        "validation_status": {
            "is_new_provisional_best": bool((r2_s46 > s44_r2) and (sse_s46 < s44_sse)),
            "is_statistically_validated": bool(boot_s41["delta_r2_ci95"][0] > 0),
            "verdict": "NEW_PROVISIONAL_BEST_OBSERVED" if (r2_s46 > s44_r2 and boot_s41["delta_r2_ci95"][0] <= 0) else "VALIDATED_CHAMPION"
        }
    }

    out_json = OUTPUT_DIR / "stage46_statistics.json"
    with open(out_json, "w") as f:
        json.dump(stat_results, f, indent=2)

    print("\n" + "=" * 70)
    print("STATISTICAL SUMMARY:")
    print(f"  Stage 46 R²: {r2_s46:.6f}, SSE: {sse_s46:.4f}")
    print(f"  vs Stage 41 Baseline: ΔR² = {boot_s41['delta_r2_point']:+.6f}, ΔSSE = {boot_s41['delta_sse_point']:.4f}")
    print(f"  vs Stage 44 Provisional: ΔR² = {delta_r2_vs_s44:+.6f}, ΔSSE = {delta_sse_vs_s44:.4f}")
    print(f"  New Provisional Best: {stat_results['validation_status']['is_new_provisional_best']}")
    print(f"  Statistically Validated: {stat_results['validation_status']['is_statistically_validated']}")
    print(f"  Verdict: {stat_results['validation_status']['verdict']}")
    print(f"Saved statistics to {out_json}")
    print("=" * 70)

    return stat_results

if __name__ == "__main__":
    run_statistics()
