"""
Stage 21 - Step 10: Build Pairwise Correction on OOF Data
=========================================================
Builds the pairwise correction field on training OOF data:
  r_hat_pairwise_oof = z_oof - y_champ_oof
Evaluates:
  1. Pearson correlation between r_hat_pairwise_oof and actual residual r_train
  2. Spearman correlation
  3. Boundedness and scale of the correction field
Saves to data/stage21/pairwise_correction_oof.npz.
"""

import os
import sys
import json
import numpy as np
from scipy.stats import spearmanr

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 10: BUILD PAIRWISE CORRECTION ON OOF DATA")
    print("=" * 80)

    # 1. Load data
    champ_data = np.load("data/stage21/champion_oof_residuals.npz")
    pairwise_data = np.load("data/stage21/pairwise_predictions.npz")

    y_train = champ_data['y_train']
    y_champ_oof = champ_data['y_champ_oof']
    residuals_train = champ_data['residuals']
    z_oof = pairwise_data['oof_z']

    # 2. Compute pairwise correction
    r_hat_pairwise = (z_oof - y_champ_oof).astype(np.float32)

    # 3. Analyze correlation with actual residual
    r_corr = float(np.corrcoef(r_hat_pairwise, residuals_train)[0, 1])
    spear_corr, p_val = spearmanr(r_hat_pairwise, residuals_train)

    print(f"Pairwise Correction field statistics (N={len(r_hat_pairwise)}):")
    print(f"  Mean : {float(np.mean(r_hat_pairwise)):.4f}, Std : {float(np.std(r_hat_pairwise)):.4f}")
    print(f"  Min  : {float(np.min(r_hat_pairwise)):.4f}, Max : {float(np.max(r_hat_pairwise)):.4f}")
    print(f"\nAlignment with True Champion Residuals:")
    print(f"  Pearson r (r_hat vs true residual) : {r_corr:.4f}")
    print(f"  Spearman r                         : {float(spear_corr):.4f} (p={float(p_val):.2e})")

    np.savez_compressed(
        "data/stage21/pairwise_correction_oof.npz",
        r_hat_pairwise=r_hat_pairwise,
        residuals_train=residuals_train,
        z_oof=z_oof,
        y_champ_oof=y_champ_oof,
        y_train=y_train
    )

    summary = {
        "n_train": len(r_hat_pairwise),
        "mean_correction": float(np.mean(r_hat_pairwise)),
        "std_correction": float(np.std(r_hat_pairwise)),
        "pearson_with_residual": r_corr,
        "spearman_with_residual": float(spear_corr),
        "p_value": float(p_val)
    }

    with open("results/stage21/stage21_correction_oof_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Pairwise correction on OOF data successfully evaluated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
