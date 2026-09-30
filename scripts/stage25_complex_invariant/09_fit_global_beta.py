"""
Stage 25 - Step 09: Fit Global Beta from OOF Residuals
======================================================
Fits a single global scaling factor beta* bounded in [0.0, 0.10]
using strictly out-of-fold predictions and residuals:
  r_s21 = y_train - y_s21_oof
  beta* = argmin_beta sum (r_s21 - beta * r_hat_oof)^2
Zero benchmark tuning or leakage.
Saves to data/stage25/global_beta_fit.json.
"""

import os
import sys
import json
import numpy as np

def fit_beta_ols(r_hat, r_true, clip_min=0.0, clip_max=0.10):
    denom = np.sum(r_hat ** 2)
    if denom < 1e-8:
        return 0.0
    beta = np.sum(r_hat * r_true) / denom
    return float(np.clip(beta, clip_min, clip_max))

def fit_beta_huber(r_hat, r_true, delta=1.0, clip_min=0.0, clip_max=0.10, max_iter=50):
    beta = fit_beta_ols(r_hat, r_true, clip_min, clip_max)
    for _ in range(max_iter):
        res = r_true - beta * r_hat
        abs_res = np.abs(res)
        weights = np.where(abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1e-6))
        denom = np.sum(weights * (r_hat ** 2))
        if denom < 1e-8:
            break
        beta_new = np.sum(weights * r_hat * r_true) / denom
        beta_new = np.clip(beta_new, clip_min, clip_max)
        if abs(beta_new - beta) < 1e-5:
            break
        beta = beta_new
    return float(beta)

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 09: FIT GLOBAL BETA FROM OOF RESIDUALS")
    print("=" * 80)

    data_oof = np.load("data/stage25/stage25_oof_embeddings.npz")
    r_hat_oof = data_oof['r_hat_oof']
    r_true = data_oof['r_true']

    beta_ols = fit_beta_ols(r_hat_oof, r_true, clip_min=0.0, clip_max=0.10)
    beta_huber = fit_beta_huber(r_hat_oof, r_true, delta=1.0, clip_min=0.0, clip_max=0.10)

    # Evaluate OOF SSE across candidate betas
    betas_to_test = [0.0, 0.02, 0.05, 0.08, 0.10, beta_ols, beta_huber]
    results_beta = []

    for b in betas_to_test:
        pred_res = b * r_hat_oof
        sse = float(np.sum((r_true - pred_res) ** 2))
        results_beta.append({
            "beta": float(b),
            "oof_residual_sse": sse,
            "sse_reduction": float(np.sum(r_true**2) - sse)
        })

    best_entry = sorted(results_beta, key=lambda x: x['oof_residual_sse'])[0]
    best_beta = best_entry['beta']

    print(f"  OLS-derived beta*       : {beta_ols:.6f}")
    print(f"  Huber-derived beta*     : {beta_huber:.6f}")
    print(f"  Selected global beta*   : {best_beta:.6f} (OOF SSE={best_entry['oof_residual_sse']:.4f})")

    fit_summary = {
        "beta_selected": best_beta,
        "beta_ols": beta_ols,
        "beta_huber": beta_huber,
        "bounds": [0.0, 0.10],
        "candidate_evaluations": results_beta
    }

    with open("data/stage25/global_beta_fit.json", "w") as fp:
        json.dump(fit_summary, fp, indent=2)

    print("\nGlobal beta estimation completed and saved to data/stage25/global_beta_fit.json.")
    print("=" * 80)

if __name__ == "__main__":
    main()
