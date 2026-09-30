"""
Stage 28 - Step 06: Fit Global Observation Calibration
======================================================
Fits optimal bounded residual transfer scalar beta* in [0.0, 0.10]
strictly from out-of-fold training residual SSE:
  y_final = y_stage26 + beta * (y_obs_hat - y_stage26)
Guarantees:
  - Zero benchmark data used
  - Strict preservation of working champion baseline if residual signal is noisy
Outputs:
  results/stage28/global_beta_fit.json
  data/stage28/global_beta_fit.json
"""

import os
import sys
import json
import numpy as np

def fit_global_calibration():
    print("=" * 80)
    print("STAGE 28 - STEP 06: FIT GLOBAL OBSERVATION CALIBRATION")
    print("=" * 80)

    oof_data = np.load("data/stage28/stage28_oof_predictions.npz")
    y_train = oof_data['y_train']
    y_base = oof_data['y_base_train']
    y_obs_hat = oof_data['y_pred_D']  # Latent prediction

    base_sse = float(np.sum((y_train - y_base) ** 2))
    delta_pred = y_obs_hat - y_base

    # Unconstrained OLS beta
    cov = float(np.dot(y_train - y_base, delta_pred))
    var_d = float(np.dot(delta_pred, delta_pred))
    beta_ols = cov / var_d if var_d > 0 else 0.0

    print(f"Target Training Base SSE : {base_sse:.4f}")
    print(f"Unconstrained OLS Beta   : {beta_ols:.6f}")

    # Bounded grid search beta in [0.0, 0.10]
    grid = np.linspace(0.0, 0.10, 1001)
    best_beta = 0.0
    best_sse = base_sse

    evaluations = []
    for b in grid:
        y_cand = y_base + b * delta_pred
        cur_sse = float(np.sum((y_train - y_cand) ** 2))
        evaluations.append((float(b), cur_sse))
        if cur_sse < best_sse:
            best_sse = cur_sse
            best_beta = float(b)

    sse_reduction = base_sse - best_sse
    print(f"Selected Bounded Beta*   : {best_beta:.6f}")
    print(f"Final OOF SSE            : {best_sse:.4f} (SSE Reduction: {sse_reduction:+.4f})")

    res_dict = {
        "beta_selected": best_beta,
        "beta_ols": beta_ols,
        "bounds": [0.0, 0.10],
        "initial_target_sse": base_sse,
        "final_oof_sse": best_sse,
        "sse_reduction": sse_reduction,
        "candidate_evaluations": [
            {"beta": b, "oof_residual_sse": sse, "sse_reduction": base_sse - sse}
            for b, sse in evaluations[::100]
        ]
    }

    out_file1 = "results/stage28/global_beta_fit.json"
    out_file2 = "data/stage28/global_beta_fit.json"
    with open(out_file1, "w") as f:
        json.dump(res_dict, f, indent=2)
    with open(out_file2, "w") as f:
        json.dump(res_dict, f, indent=2)

    print(f"Saved calibration result to {out_file1}")
    print("Step 06 complete.")
    print("=" * 80)

if __name__ == '__main__':
    fit_global_calibration()
