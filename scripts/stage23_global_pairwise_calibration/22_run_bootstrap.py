"""
Stage 23 - Step 22: Run 2,000 Paired Bootstrap Resamples
========================================================
Runs 2,000 paired bootstrap resamples comparing:
  1. Raw Stage 23 Candidate vs Stage 21 alpha=0.15 Working Champion Reference
  2. Raw Stage 23 Candidate vs Historical Stage 14/15 Champion Baseline
Reports 95% CIs on Delta R² and Delta SSE, and empirical p-values.
Saves to results/stage23/stage23_bootstrap.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.statistical_testing import run_paired_bootstrap

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 22: RUN 2,000 PAIRED BOOTSTRAP RESAMPLES")
    print("=" * 80)

    # 1. Load predictions
    data = np.load("data/stage23/stage23_final_predictions.npz")
    y_true = data['y_true']
    y_champ_b = data['y_champ_b']
    y_s21_champ = data['y_s21_champ']
    y_cand_raw = data['y_cand_raw']

    print(f"Running 2,000 Paired Bootstrap Resamples (N={len(y_true)})...")

    # 1. Stage 23 vs Stage 21 working champion
    boot_s21 = run_paired_bootstrap(y_true, y_cand_raw, y_s21_champ, n_boot=2000, seed=42)

    # 2. Stage 23 vs Historical Stage 14/15 champion
    boot_s14 = run_paired_bootstrap(y_true, y_cand_raw, y_champ_b, n_boot=2000, seed=42)

    print("\nBootstrap Results vs Stage 21 (alpha=0.15) Working Champion:")
    print(f"  Mean ΔR²         : {boot_s21['mean_delta_r2']:+.6f} (Median: {boot_s21['median_delta_r2']:+.6f})")
    print(f"  95% CI ΔR²       : [{boot_s21['ci_delta_r2_95'][0]:+.6f}, {boot_s21['ci_delta_r2_95'][1]:+.6f}]")
    print(f"  Mean ΔSSE        : {boot_s21['mean_delta_sse']:+.4f} (95% CI: [{boot_s21['ci_delta_sse_95'][0]:+.4f}, {boot_s21['ci_delta_sse_95'][1]:+.4f}])")
    print(f"  Empirical p-value: {boot_s21['p_value']:.4f}")
    print(f"  Fraction Better  : {boot_s21['fraction_improved']*100:.2f}%")

    print("\nBootstrap Results vs Historical Stage 14/15 Champion Baseline:")
    print(f"  Mean ΔR²         : {boot_s14['mean_delta_r2']:+.6f}")
    print(f"  95% CI ΔR²       : [{boot_s14['ci_delta_r2_95'][0]:+.6f}, {boot_s14['ci_delta_r2_95'][1]:+.6f}]")
    print(f"  Mean ΔSSE        : {boot_s14['mean_delta_sse']:+.4f}")
    print(f"  Empirical p-value: {boot_s14['p_value']:.4f}")

    out = {
        "n_boot": 2000,
        "vs_stage21_working_champion": boot_s21,
        "vs_stage14_historical_champion": boot_s14
    }

    with open("results/stage23/stage23_bootstrap.json", "w") as fp:
        json.dump(out, fp, indent=2)

    print("\nBootstrap evaluation completed successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
