"""
Stage 24 - Step 26: Paired Bootstrap Analysis
=============================================
Per Section 33:
  Runs 2,000 paired bootstrap resamples comparing RAW Stage 24 predictions
  against the Stage 21 working champion (alpha=0.15).
  Reports:
    - Delta R² (mean, std, 95% CI)
    - Delta SSE (mean, std, 95% CI)
    - Empirical two-sided and one-sided p-values
    - Fraction of resamples improved / worsened
Saves to results/stage24/stage24_bootstrap.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.statistical_testing import run_paired_bootstrap

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 26: PAIRED BOOTSTRAP ANALYSIS (2,000 RESAMPLES)")
    print("=" * 80)

    data = np.load("data/stage24/stage24_final_predictions.npz")
    y_true = data['y_true']
    y_cand_raw = data['y_cand_raw']
    y_s21_champ = data['y_s21_champ']

    boot_res = run_paired_bootstrap(
        y_true, y_cand_raw, y_s21_champ,
        n_boot=2000, seed=42, sst=1444.0118
    )

    print("Bootstrap Validation Results vs Stage 21 Champion (N=2,000):")
    print(f"  Mean ΔR²         : {boot_res['mean_delta_r2']:+.6f} (std={boot_res['std_delta_r2']:.6f})")
    print(f"  ΔR² 95% CI       : [{boot_res['ci95_delta_r2'][0]:+.6f}, {boot_res['ci95_delta_r2'][1]:+.6f}]")
    print(f"  Mean ΔSSE        : {boot_res['mean_delta_sse']:+.4f} (std={boot_res['std_delta_sse']:.4f})")
    print(f"  ΔSSE 95% CI      : [{boot_res['ci95_delta_sse'][0]:+.4f}, {boot_res['ci95_delta_sse'][1]:+.4f}]")
    print(f"  p-value (two-sided): {boot_res['p_value_two_sided']:.4f}")
    print(f"  Fraction Improved: {boot_res['fraction_improved']*100:.1f}%")
    print(f"  Fraction Worsened: {boot_res['fraction_worsened']*100:.1f}%")

    with open("results/stage24/stage24_bootstrap.json", "w") as fp:
        json.dump(boot_res, fp, indent=2)

    print("Bootstrap analysis saved to results/stage24/stage24_bootstrap.json")
    print("=" * 80)

if __name__ == "__main__":
    main()
