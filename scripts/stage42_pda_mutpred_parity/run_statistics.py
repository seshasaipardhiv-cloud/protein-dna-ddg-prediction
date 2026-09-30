"""
Stage 42: Step 11 — Statistical Inference & Two-Gate Promotion Decision Engine
==============================================================================
Runs:
  1. 2,000 paired bootstrap resamples comparing candidate model against Stage 41.
  2. 10,000 paired permutations testing error distribution difference.
  3. Evaluates Two-Gate Promotion System:
     - Gate A: Paper parity reproduction (Pearson r within tolerance, protocol documented)
     - Gate B: Strict zero-shot benchmark improvement over Stage 41 (R² > 0.278143, SSE < 1042.3707, CI > 0)
Saves:
  - results/stage42/stage42_statistics.json
"""

import os
import sys
import json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
import pandas as pd

from src.models.stage42 import (
    CHAMPION_R2, CHAMPION_SSE, BENCHMARK_SST,
    PAPER_REPORTED_PEARSON_R, PAPER_REPORTED_MAE
)
from src.models.stage42.statistics import (
    run_paired_bootstrap, run_permutation_test, evaluate_two_gate_promotion
)

def main():
    print("=" * 80)
    print("STAGE 42: STEP 11 — STATISTICAL INFERENCE & TWO-GATE PROMOTION")
    print("=" * 80)

    # 1. Load benchmark predictions
    df_preds = pd.read_csv("results/stage42/STAGE42_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values
    y_s41 = df_preds['y_stage41'].values
    y_s42 = df_preds['y_stage42_stacked'].values

    # 2. Run 2,000 paired bootstrap
    print("\nRunning 2,000 paired bootstrap resamples...")
    boot_res = run_paired_bootstrap(y_true, y_s41, y_s42, n_replicates=2000, sst=BENCHMARK_SST, seed=42)
    print(f"  Mean Delta R²       : {boot_res['mean_delta_r2']:+.6f} (95% CI: [{boot_res['ci_95_delta_r2'][0]:.6f}, {boot_res['ci_95_delta_r2'][1]:.6f}])")
    print(f"  Mean Delta SSE      : {boot_res['mean_delta_sse']:+.4f} (95% CI: [{boot_res['ci_95_delta_sse'][0]:.4f}, {boot_res['ci_95_delta_sse'][1]:.4f}])")
    print(f"  CI Strictly Positive: {boot_res['ci_strictly_positive']}")
    print(f"  % Bootstrap Improved: {boot_res['pct_improved']:.1f}%")

    # 3. Run 10,000 permutations
    print("\nRunning 10,000 paired permutation test...")
    perm_res = run_permutation_test(y_true, y_s41, y_s42, n_permutations=10000, seed=42)
    print(f"  Observed Mean Diff  : {perm_res['observed_mean_diff']:+.6f}")
    print(f"  p-value             : {perm_res['p_value']:.5f} (Significant p<0.05: {perm_res['significant_p05']})")

    # 4. Load paper parity metrics for Gate A
    df_cv = pd.read_csv("results/stage42/paper_cv_metrics.csv")
    best_paper_row = df_cv.loc[df_cv['Pearson_r'].idxmax()]
    reproduced_r = float(best_paper_row['Pearson_r'])
    reproduced_mae = float(best_paper_row['MAE'])

    # 5. Evaluate Two-Gate Promotion Decision
    bench_sse = float(np.sum((y_true - y_s42) ** 2))
    bench_r2 = 1.0 - (bench_sse / BENCHMARK_SST)

    promotion_decision = evaluate_two_gate_promotion(
        paper_r=reproduced_r,
        paper_mae=reproduced_mae,
        bench_r2=bench_r2,
        bench_sse=bench_sse,
        ci_positive=boot_res['ci_strictly_positive'],
        p_value=perm_res['p_value'],
        champion_r2=CHAMPION_R2,
        champion_sse=CHAMPION_SSE,
    )

    print("\n--- TWO-GATE PROMOTION DECISION ---")
    print(f"  GATE A (Paper Parity): {'PASSED' if promotion_decision['gate_a_paper_parity']['status'] else 'FAILED'}")
    print(f"    Reproduced Pearson r: {reproduced_r:.4f} (Published: {PAPER_REPORTED_PEARSON_R:.2f})")
    print(f"    Reproduced MAE: {reproduced_mae:.4f} (Published: {PAPER_REPORTED_MAE:.2f})")
    print(f"  GATE B (Our Benchmark): {'PASSED' if promotion_decision['gate_b_benchmark']['status'] else 'FAILED'}")
    print(f"    Candidate Benchmark R²: {bench_r2:.6f} (Champion: {CHAMPION_R2:.6f})")
    print(f"    Candidate Benchmark SSE: {bench_sse:.4f} (Champion: {CHAMPION_SSE:.4f})")
    print(f"    Bootstrap CI > 0: {boot_res['ci_strictly_positive']}")
    print(f"  FINAL VERDICT: {promotion_decision['verdict']}")
    print(f"  OFFICIAL CHAMPION: {promotion_decision['champion']}")

    stats_output = {
        'paired_bootstrap': boot_res,
        'paired_permutation': perm_res,
        'gate_a_paper_parity': promotion_decision['gate_a_paper_parity'],
        'gate_b_benchmark': promotion_decision['gate_b_benchmark'],
        'verdict': promotion_decision['verdict'],
        'champion': promotion_decision['champion'],
    }

    with open("results/stage42/stage42_statistics.json", "w", encoding="utf-8") as f:
        json.dump(stats_output, f, indent=2)

    print("\n  ✓ Saved results/stage42/stage42_statistics.json")
    print("=" * 80)

if __name__ == "__main__":
    main()
