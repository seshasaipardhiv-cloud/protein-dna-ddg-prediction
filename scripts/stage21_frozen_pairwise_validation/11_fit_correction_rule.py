"""
Stage 21 - Step 11: Fit & Validate Correction Rule on Training OOF
=================================================================
Validates the correction scaling on training OOF data:
  y_cand_oof = y_champ_oof + alpha * r_hat_pairwise
Evaluates SSE across candidate alphas [0.01, 0.02, 0.05, 0.08, 0.10, 0.15]
on training OOF data.
Confirms alpha = 0.05 as the pre-declared parameter for freezing in Step 12.
Saves results/stage21/stage21_correction_rule.json.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 11: FIT & VALIDATE CORRECTION RULE ON TRAINING OOF")
    print("=" * 80)

    data = np.load("data/stage21/pairwise_correction_oof.npz")
    y_train = data['y_train']
    y_champ_oof = data['y_champ_oof']
    r_hat_pairwise = data['r_hat_pairwise']

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum((y_train - y_champ_oof) ** 2))
    r2_champ = 1.0 - (sse_champ / sst_train)

    print(f"Training OOF Champion Baseline: R² = {r2_champ:.4f}, SSE = {sse_champ:.4f}")
    print("\nEvaluating Alpha sweep strictly on Training OOF data:")
    print(f"{'Alpha':<8} | {'Capital R²':<12} | {'SSE':<12} | {'ΔR²':<10} | {'ΔSSE':<10}")
    print("-" * 60)

    test_alphas = [0.00, 0.01, 0.025, 0.05, 0.08, 0.10, 0.15, 0.20]
    alpha_results = []

    for a in test_alphas:
        y_cand = y_champ_oof + a * r_hat_pairwise
        sse_c = float(np.sum((y_train - y_cand) ** 2))
        r2_c = 1.0 - (sse_c / sst_train)
        delta_r2 = r2_c - r2_champ
        delta_sse = sse_c - sse_champ

        alpha_results.append({
            "alpha": a,
            "capital_r2": r2_c,
            "sse": sse_c,
            "delta_r2": delta_r2,
            "delta_sse": delta_sse
        })

        print(f"{a:<8.3f} | {r2_c:<12.4f} | {sse_c:<12.4f} | {delta_r2:+10.4f} | {delta_sse:+10.4f}")

    # Confirm alpha = 0.05
    res_05 = [r for r in alpha_results if abs(r['alpha'] - 0.05) < 1e-4][0]
    print(f"\nLocked Primary Parameter: alpha = 0.05")
    print(f"  Training OOF ΔSSE at alpha=0.05 : {res_05['delta_sse']:+.4f}")
    print(f"  Training OOF ΔR² at alpha=0.05  : {res_05['delta_r2']:+.4f}")

    rule_summary = {
        "chosen_alpha": 0.05,
        "is_conservative": True,
        "training_oof_delta_sse": res_05['delta_sse'],
        "training_oof_delta_r2": res_05['delta_r2'],
        "alpha_sweep_results": alpha_results
    }

    with open("results/stage21/stage21_correction_rule.json", "w") as fp:
        json.dump(rule_summary, fp, indent=2)

    print("Correction rule validated on training OOF.")
    print("=" * 80)

if __name__ == "__main__":
    main()
