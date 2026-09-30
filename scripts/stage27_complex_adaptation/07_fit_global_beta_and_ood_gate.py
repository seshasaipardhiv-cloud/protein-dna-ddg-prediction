"""
Stage 27 - Step 07: Fit Global Beta Scalar & OOD Gate Calibration
=================================================================
Fits ONE global scalar beta in [0.0, 0.10] strictly minimizing training OOF residual SSE:
  min_{beta in [0.0, 0.10]} sum_i ( r25_i - beta * s_OOD(C_j) * r_hat_oof_i )^2
Strict rules:
  - NO per-mutation beta_i
  - NO complex-specific beta
  - NO benchmark targets used
Outputs results/stage27/global_beta_fit.json and data/stage27/global_beta_fit.json.
"""

import os
import sys
import json
import numpy as np
from scipy.optimize import minimize_scalar

def fit_global_beta_and_ood_gate():
    print("=" * 80)
    print("STAGE 27 - STEP 07: FIT GLOBAL BETA SCALAR & OOD GATE")
    print("=" * 80)

    oof_data = np.load("data/stage27/stage27_oof_predictions.npz")
    regime_data = np.load("data/stage27/regime_data.npz")

    r25 = oof_data['r25_train']
    r_hat = oof_data['oof_preds']
    cpx_train = oof_data['cpx_train']

    tr_cpx_list = regime_data['tr_cpx_list']
    s_ood_tr = regime_data['s_ood_tr']

    cpx_to_sood = {c: s_ood_tr[i] for i, c in enumerate(tr_cpx_list)}
    sood_factors = np.array([cpx_to_sood[c] for c in cpx_train], dtype=np.float32)

    # Effective OOF correction signal
    eff_signal = sood_factors * r_hat
    initial_sse = float(np.sum(r25 ** 2))

    # Analytical unconstrained OLS
    denom = np.sum(eff_signal ** 2)
    beta_ols = float(np.sum(r25 * eff_signal) / (denom + 1e-8)) if denom > 1e-8 else 0.0

    # Bounded optimization in [0.0, 0.10]
    def sse_fn(b):
        return np.sum((r25 - b * eff_signal) ** 2)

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

    beta_selected = float(np.clip(beta_opt, 0.0, 0.10))
    final_oof_sse = float(sse_fn(beta_selected))

    print(f"Global Beta Fit Summary (bounds=[0.0, 0.10]):")
    print(f"  Initial Target r25 SSE : {initial_sse:.4f}")
    print(f"  Unconstrained OLS beta : {beta_ols:.6f}")
    print(f"  Optimal Bounded beta   : {beta_selected:.6f}")
    print(f"  Final OOF Residual SSE : {final_oof_sse:.4f}")
    print(f"  SSE Reduction          : {initial_sse - final_oof_sse:.4f}")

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
        "sigma_ood": float(regime_data['sigma_ood']),
        "candidate_evaluations": candidate_evals
    }

    os.makedirs("results/stage27", exist_ok=True)
    with open("results/stage27/global_beta_fit.json", "w") as f:
        json.dump(fit_record, f, indent=2)

    with open("data/stage27/global_beta_fit.json", "w") as f:
        json.dump(fit_record, f, indent=2)

    print("Step 07 complete.")
    print("=" * 80)

if __name__ == '__main__':
    fit_global_beta_and_ood_gate()
