"""
Stage 26 - Step 25: Fit Global Residual Correction Scalar (beta)
================================================================
Fits a single, globally constant scalar beta in [0.0, 0.10] strictly minimizing
OOF residual SSE on the training set:
  min_{beta in [0.0, 0.10]} sum_i ( r25_i - beta * r_hat_mech_oof_i )^2
Strict rules:
  - NO per-mutation beta_i
  - NO complex-specific beta
  - NO benchmark data used
"""

import os
import sys
import json
import numpy as np
from scipy.optimize import minimize_scalar

def fit_global_beta():
    print("=" * 80)
    print("STAGE 26 - STEP 25: FIT GLOBAL RESIDUAL CORRECTION (BETA)")
    print("=" * 80)

    oof_data = np.load("data/stage26/stage26_oof_predictions.npz")
    r25 = oof_data['r25']
    r_hat = oof_data['r_mech_oof']

    initial_sse = float(np.sum(r25 ** 2))

    # Analytical unconstrained OLS
    denom = np.sum(r_hat ** 2)
    beta_ols = float(np.sum(r25 * r_hat) / (denom + 1e-8)) if denom > 1e-8 else 0.0

    # Bounded optimization in [0.0, 0.10]
    def sse_fn(b):
        return np.sum((r25 - b * r_hat) ** 2)

    res = minimize_scalar(sse_fn, bounds=(0.0, 0.10), method='bounded')
    beta_opt = float(res.x)

    # Grid search evaluation
    candidates = [0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10]
    candidate_evals = []
    for b in candidates:
        cur_sse = float(sse_fn(b))
        candidate_evals.append({
            "beta": b,
            "oof_residual_sse": cur_sse,
            "sse_reduction": float(initial_sse - cur_sse)
        })

    # Best bounded beta
    best_candidate = min(candidate_evals, key=lambda x: x['oof_residual_sse'])
    beta_selected = float(np.clip(beta_opt, 0.0, 0.10))
    final_oof_sse = float(sse_fn(beta_selected))

    print(f"Global Beta Fit Summary (bounds=[0.0, 0.10]):")
    print(f"  Initial Target r25 SSE = {initial_sse:.4f}")
    print(f"  Unconstrained OLS beta = {beta_ols:.6f}")
    print(f"  Optimal Bounded beta   = {beta_selected:.6f}")
    print(f"  Final OOF Residual SSE = {final_oof_sse:.4f}")
    print(f"  SSE Reduction          = {initial_sse - final_oof_sse:.4f}")
    print("\nCandidate Grid Evaluations:")
    for c in candidate_evals:
        print(f"  beta={c['beta']:<6.2f} : OOF SSE={c['oof_residual_sse']:.4f}, Delta={c['sse_reduction']:+.4f}")

    fit_record = {
        "beta_selected": beta_selected,
        "beta_ols": beta_ols,
        "bounds": [0.0, 0.10],
        "initial_target_sse": initial_sse,
        "final_oof_sse": final_oof_sse,
        "sse_reduction": initial_sse - final_oof_sse,
        "candidate_evaluations": candidate_evals
    }

    os.makedirs("results/stage26", exist_ok=True)
    with open("results/stage26/global_beta_fit.json", "w") as f:
        json.dump(fit_record, f, indent=2)

    with open("data/stage26/global_beta_fit.json", "w") as f:
        json.dump(fit_record, f, indent=2)

    print("Step 25 complete.")
    print("=" * 80)

if __name__ == '__main__':
    fit_global_beta()
