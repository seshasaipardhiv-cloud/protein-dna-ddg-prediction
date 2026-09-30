"""
Stage 23 - Step 07: Fit OOF-Optimal Global Alpha
================================================
Mathematically solves the exact least-squares global scalar:
  alpha* = sum_i (p_i * r_i) / sum_i (p_i^2)
subject to 0 <= alpha <= 0.30, strictly on training OOF data.
Saves to results/stage23/stage23_oof_optimal_alpha.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.calibration_engine import LinearGainCalibrator

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 07: FIT OOF-OPTIMAL GLOBAL ALPHA")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/pairwise_residual_dataset.npz")
    y_train = data['y_train']
    y_champ_oof = data['y_champ_oof']
    r = data['residuals']
    p = data['p_train']

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum(r ** 2))
    r2_champ = 1.0 - (sse_champ / sst_train)

    # 2. Fit optimal alpha
    calibrator = LinearGainCalibrator(alpha_min=0.0, alpha_max=0.30)
    calibrator.fit(p, r)
    alpha_star = calibrator.alpha_

    # 3. Evaluate training OOF performance
    pred_corr = calibrator.predict(p)
    y_cand_oof = y_champ_oof + pred_corr
    sse_opt = float(np.sum((y_train - y_cand_oof) ** 2))
    r2_opt = 1.0 - (sse_opt / sst_train)
    delta_sse = sse_opt - sse_champ
    delta_r2 = r2_opt - r2_champ

    print(f"Optimal Global Gain Solution:")
    print(f"  alpha*         : {alpha_star:.6f}")
    print(f"  Training OOF SSE (Base) : {sse_champ:.4f} (R² = {r2_champ:.6f})")
    print(f"  Training OOF SSE (Opt)  : {sse_opt:.4f} (R² = {r2_opt:.6f})")
    print(f"  OOF Net Gain   : ΔSSE = {delta_sse:+.4f}, ΔR² = {delta_r2:+.6f}")

    os.makedirs("models/stage23", exist_ok=True)
    summary = {
        "alpha_star": alpha_star,
        "alpha_min": calibrator.alpha_min,
        "alpha_max": calibrator.alpha_max,
        "sse_base": sse_champ,
        "sse_optimal": sse_opt,
        "delta_sse": delta_sse,
        "r2_base": r2_champ,
        "r2_optimal": r2_opt,
        "delta_r2": delta_r2,
        "n_train": len(y_train)
    }

    with open("results/stage23/stage23_oof_optimal_alpha.json", "w") as fp:
        json.dump(summary, fp, indent=2)
    with open("models/stage23/oof_optimal_alpha.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nOOF-optimal global alpha fitted and saved successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
