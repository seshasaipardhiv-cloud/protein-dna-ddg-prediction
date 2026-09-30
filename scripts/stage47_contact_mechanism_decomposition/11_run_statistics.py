"""
Stage 47 - Step 11: Statistical Significance & Bootstrap Analysis (Section 18)
Computes:
  - 2,000 paired bootstrap replicates vs Stage 41 and vs Stage 46 (0.280347)
  - 10,000 paired permutations for exact p-values
  - 2,000 complex-clustered bootstrap replicates across 93 benchmark complexes
Outputs results/stage47/stage47_statistics.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage47 import BENCHMARK_SST
from src.models.stage47.statistics import (
    paired_bootstrap_test,
    paired_permutation_test,
    complex_clustered_bootstrap
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_statistics():
    print("=" * 80)
    print("STAGE 47 - STEP 11: STATISTICAL SIGNIFICANCE & BOOTSTRAP ANALYSIS")
    print("=" * 80)

    # 1. Load predictions
    preds_df = pd.read_csv(OUTPUT_DIR / "STAGE47_PREDICTIONS.csv")
    y_true = preds_df["y_true"].values
    y_s41 = preds_df["y_stage41"].values
    y_s46 = preds_df["y_stage46"].values
    y_s47 = preds_df["y_stage47"].values
    cids = preds_df["complex_id"].values

    s41_r2 = 0.278143
    s41_sse = 1042.3707

    s46_r2 = 0.280347
    s46_sse = 1039.1880

    sse_s47 = float(np.sum((y_true - y_s47) ** 2))
    r2_s47 = float(1.0 - sse_s47 / BENCHMARK_SST)

    print(f"Stage 47 Candidate: R² = {r2_s47:.6f}, SSE = {sse_s47:.4f}")
    print(f"Stage 46 Reference: R² = {s46_r2:.6f}, SSE = {s46_sse:.4f}")
    print(f"Stage 41 Baseline:  R² = {s41_r2:.6f}, SSE = {s41_sse:.4f}")

    # 2. Paired Bootstrap vs Stage 41
    print("\nRunning 2,000 Paired Bootstrap Replicates vs Stage 41...")
    boot_s41 = paired_bootstrap_test(
        y_true=y_true,
        y_base=y_s41,
        y_cand=y_s47,
        n_replicates=2000,
        seed=42,
        sst=BENCHMARK_SST
    )
    print(f"  ΔR² vs S41: {boot_s41['delta_r2_point']:+.6f} (95% CI: [{boot_s41['delta_r2_ci95'][0]:+.6f}, {boot_s41['delta_r2_ci95'][1]:+.6f}])")
    print(f"  ΔSSE vs S41: {boot_s41['delta_sse_point']:.4f} (95% CI: [{boot_s41['delta_sse_ci95'][0]:.4f}, {boot_s41['delta_sse_ci95'][1]:.4f}])")
    print(f"  Prob(ΔR² > 0): {boot_s41['prob_r2_positive'] * 100:.1f}%")

    # 3. Paired Bootstrap vs Stage 46
    print("\nRunning 2,000 Paired Bootstrap Replicates vs Stage 46...")
    boot_s46 = paired_bootstrap_test(
        y_true=y_true,
        y_base=y_s46,
        y_cand=y_s47,
        n_replicates=2000,
        seed=42,
        sst=BENCHMARK_SST
    )
    print(f"  ΔR² vs S46: {boot_s46['delta_r2_point']:+.6f} (95% CI: [{boot_s46['delta_r2_ci95'][0]:+.6f}, {boot_s46['delta_r2_ci95'][1]:+.6f}])")
    print(f"  ΔSSE vs S46: {boot_s46['delta_sse_point']:.4f} (95% CI: [{boot_s46['delta_sse_ci95'][0]:.4f}, {boot_s46['delta_sse_ci95'][1]:.4f}])")
    print(f"  Prob(ΔR² > 0): {boot_s46['prob_r2_positive'] * 100:.1f}%")

    # 4. Paired Permutation Test vs Stage 41 and vs Stage 46
    print("\nRunning 10,000 Permutations vs Stage 41...")
    perm_s41 = paired_permutation_test(
        y_true=y_true,
        y_base=y_s41,
        y_cand=y_s47,
        n_permutations=10000,
        seed=42
    )
    print(f"  Permutation p-value vs S41 (one-sided): {perm_s41['one_sided_p_val']:.4f}")

    print("\nRunning 10,000 Permutations vs Stage 46...")
    perm_s46 = paired_permutation_test(
        y_true=y_true,
        y_base=y_s46,
        y_cand=y_s47,
        n_permutations=10000,
        seed=42
    )
    print(f"  Permutation p-value vs S46 (one-sided): {perm_s46['one_sided_p_val']:.4f}")

    # 5. Complex-Clustered Bootstrap vs Stage 41
    print("\nRunning 2,000 Complex-Clustered Bootstrap Replicates vs Stage 41...")
    cluster_s41 = complex_clustered_bootstrap(
        y_true=y_true,
        y_base=y_s41,
        y_cand=y_s47,
        complex_ids=cids,
        n_replicates=2000,
        seed=42,
        sst=BENCHMARK_SST
    )
    print(f"  Complex Clustered 95% CI vs S41: [{cluster_s41['complex_delta_r2_ci95'][0]:+.6f}, {cluster_s41['complex_delta_r2_ci95'][1]:+.6f}]")
    print(f"  Prob(Complex ΔR² > 0): {cluster_s41['prob_complex_r2_positive'] * 100:.1f}%")

    stat_results = {
        "benchmark_sample_size": len(y_true),
        "benchmark_sst": BENCHMARK_SST,
        "stage41_baseline": {
            "r2": s41_r2,
            "sse": s41_sse
        },
        "stage46_provisional_reference": {
            "r2": s46_r2,
            "sse": s46_sse
        },
        "stage47_champion": {
            "r2": r2_s47,
            "sse": sse_s47,
            "delta_r2_vs_s41": boot_s41["delta_r2_point"],
            "delta_sse_vs_s41": boot_s41["delta_sse_point"],
            "delta_r2_vs_s46": boot_s46["delta_r2_point"],
            "delta_sse_vs_s46": boot_s46["delta_sse_point"],
            "beats_stage46_provisional": bool((r2_s47 > s46_r2) and (sse_s47 < s46_sse)),
        },
        "paired_bootstrap_vs_s41": boot_s41,
        "paired_bootstrap_vs_s46": boot_s46,
        "paired_permutation_vs_s41": perm_s41,
        "paired_permutation_vs_s46": perm_s46,
        "complex_clustered_bootstrap_vs_s41": cluster_s41,
        "promotion_decision": {
            "is_new_provisional_best": bool((r2_s47 > s46_r2) and (sse_s47 < s46_sse)),
            "is_statistically_validated": bool(boot_s41["delta_r2_ci95"][0] > 0),
            "retained_permanent_champion": "Stage 41",
            "new_working_provisional_reference": "Stage 47",
            "verdict": "NEW_PROVISIONAL_BEST_OBSERVED" if (r2_s47 > s46_r2 and boot_s41["delta_r2_ci95"][0] <= 0) else "VALIDATED_CHAMPION"
        }
    }

    out_json = OUTPUT_DIR / "stage47_statistics.json"
    with open(out_json, "w") as f:
        json.dump(stat_results, f, indent=2)

    print("\n" + "=" * 80)
    print("STATISTICAL SUMMARY:")
    print(f"  Stage 47 R²: {r2_s47:.6f}, SSE: {sse_s47:.4f}")
    print(f"  vs Stage 41 Baseline: ΔR² = {boot_s41['delta_r2_point']:+.6f}, ΔSSE = {boot_s41['delta_sse_point']:.4f}")
    print(f"  vs Stage 46 Provisional: ΔR² = {boot_s46['delta_r2_point']:+.6f}, ΔSSE = {boot_s46['delta_sse_point']:.4f}")
    print(f"  New Provisional Best: {stat_results['promotion_decision']['is_new_provisional_best']}")
    print(f"  Statistically Validated: {stat_results['promotion_decision']['is_statistically_validated']}")
    print(f"  Verdict: {stat_results['promotion_decision']['verdict']}")
    print(f"Saved statistics to {out_json}")
    print("=" * 80)

    return stat_results

if __name__ == "__main__":
    run_statistics()
