"""
Stage 23 - Step 26: Error Concentration & Correction Distribution Analysis
==========================================================================
Evaluates:
  1. Error concentration across top 1%, 5%, 10%, 25%, and remaining 75% of mutations
  2. Pairwise signal p vs calibrated correction g(p) distribution statistics
Saves:
  - results/stage23/stage23_failure_analysis.json
  - results/stage23/stage23_correction_distribution.json
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.statistical_testing import compute_error_concentration

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 26: ERROR CONCENTRATION & CORRECTION DISTRIBUTION")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/stage23_final_predictions.npz")
    y_true = data['y_true']
    y_s21_champ = data['y_s21_champ']
    y_cand_raw = data['y_cand_raw']
    p_bench = data['p_bench']

    # 2. Error concentration
    conc_res = compute_error_concentration(y_true, y_cand_raw, y_s21_champ)

    print("Error Concentration Analysis:")
    for tier, stats in conc_res.items():
        print(f"  {tier:<16}: N={stats['n_mutations']:<4}, Sum ΔSE = {stats['sum_delta_se']:+8.2f} kcal²/mol², Mean ΔSE = {stats['mean_delta_se']:+6.4f}")

    # 3. Correction distribution analysis
    g_cand = y_cand_raw - data['y_champ_b'] # effective correction applied
    g_lin_015 = 0.15 * p_bench

    ratio = np.divide(g_cand, p_bench, out=np.zeros_like(g_cand), where=(np.abs(p_bench) > 1e-4))

    corr_dist = {
        "p_signal": {
            "mean": float(np.mean(p_bench)),
            "std": float(np.std(p_bench)),
            "min": float(np.min(p_bench)),
            "max": float(np.max(p_bench))
        },
        "g_candidate": {
            "mean": float(np.mean(g_cand)),
            "std": float(np.std(g_cand)),
            "min": float(np.min(g_cand)),
            "max": float(np.max(g_cand))
        },
        "g_linear_015": {
            "mean": float(np.mean(g_lin_015)),
            "std": float(np.std(g_lin_015)),
            "min": float(np.min(g_lin_015)),
            "max": float(np.max(g_lin_015))
        },
        "effective_ratio_mean": float(np.mean(ratio)),
        "effective_ratio_median": float(np.median(ratio))
    }

    print("\nCorrection Field Comparison:")
    print(f"  Signal p           : Mean={corr_dist['p_signal']['mean']:.4f}, Std={corr_dist['p_signal']['std']:.4f}")
    print(f"  Candidate g(p)     : Mean={corr_dist['g_candidate']['mean']:.4f}, Std={corr_dist['g_candidate']['std']:.4f}")
    print(f"  Linear 0.15 * p    : Mean={corr_dist['g_linear_015']['mean']:.4f}, Std={corr_dist['g_linear_015']['std']:.4f}")
    print(f"  Effective Ratio    : Mean={corr_dist['effective_ratio_mean']:.4f}, Median={corr_dist['effective_ratio_median']:.4f}")

    with open("results/stage23/stage23_failure_analysis.json", "w") as fp:
        json.dump(conc_res, fp, indent=2)

    with open("results/stage23/stage23_correction_distribution.json", "w") as fp:
        json.dump(corr_dist, fp, indent=2)

    print("\nError concentration and correction distribution analyses completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
