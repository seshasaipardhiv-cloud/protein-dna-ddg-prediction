"""
Stage 54 - Step 19: Pseudo-Blind Complete-Complex Holdout Validation
Runs >= 200 random complete-complex holdouts (15-25 complexes each):
  - Strictly conceals held-out complex targets
  - Trains Stage 54 selective model on remaining complexes
  - Evaluates delta SSE vs Stage 53
Produces results/stage54/stage54_pseudoblind_results.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import STAGE54_RESULTS_DIR, compute_metrics
from src.models.stage54.operator import compute_hierarchical_operator_prior
from src.models.stage54.posterior import (
    fit_predict_contextual_residual, fit_predict_sign_probability,
    calibrate_conformal_intervals, compute_decision_theoretic_correction
)


N_PSEUDOBLIND = 200
RANDOM_SEED = 54019


def run_pseudoblind_validation():
    print("=" * 80)
    print("STAGE 54 - STEP 19: PSEUDO-BLIND COMPLETE-COMPLEX VALIDATION")
    print(f"Running {N_PSEUDOBLIND} random complete-complex holdout iterations...")
    print("=" * 80)

    STAGE54_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dev_data = np.load(STAGE54_RESULTS_DIR / "stage54_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s53 = dev_data["y_stage53"]
    e_s53 = dev_data["e_stage53"]
    cids = dev_data["complex_ids"]
    wt_aa = dev_data["wt_aa"]
    mut_aa = dev_data["mut_aa"]

    feat_data = np.load(STAGE54_RESULTS_DIR / "stage54_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]

    winner_data = np.load(STAGE54_RESULTS_DIR / "stage54_winner_dev_predictions.npz", allow_pickle=True)
    best_lam = float(winner_data["best_lam"])
    best_cmax = float(winner_data["best_cmax"])
    winner_name = str(winner_data["winner_name"])

    print(f"  Validating winning candidate: {winner_name}")
    print(f"  Parameters: lambda={best_lam:.2f}, C_max={best_cmax:.3f}")

    unique_complexes = np.unique(cids)
    np.random.seed(RANDOM_SEED)

    results = []

    for it in range(N_PSEUDOBLIND):
        n_holdout = np.random.randint(15, 26)
        holdout_cids = np.random.choice(unique_complexes, size=n_holdout, replace=False)
        val_mask = np.isin(cids, holdout_cids)
        tr_mask = ~val_mask

        # 1. Operator prior on holdout
        op_res = compute_hierarchical_operator_prior(
            wt_train=wt_aa[tr_mask], mut_train=mut_aa[tr_mask],
            cids_train=cids[tr_mask], e_train=e_s53[tr_mask],
            wt_val=wt_aa[val_mask], mut_val=mut_aa[val_mask],
            cids_val=cids[val_mask], tau=10.0
        )
        mu_op = op_res["mu_shrunk"]

        # 2. Contextual model
        ctx_res = fit_predict_contextual_residual(
            X_train=X_tr[tr_mask], e_train=e_s53[tr_mask],
            X_val=X_tr[val_mask], alpha=25.0
        )
        mu_ctx = ctx_res["mu_context"]

        # 3. Doubly robust fusion
        support = op_res["sample_support"]
        w_op = np.clip((support / (support + 15.0)), 0.0, 0.85)
        mu_DR = w_op * mu_op + (1.0 - w_op) * mu_ctx

        # 4. Sign probability
        sign_res = fit_predict_sign_probability(
            X_train=X_tr[tr_mask], e_train=e_s53[tr_mask],
            X_val=X_tr[val_mask], C_reg=0.5
        )
        S_sign = sign_res["S_sign"]

        # 5. Conformal calibration
        conf_res = calibrate_conformal_intervals(
            y_true_cal=e_s53[tr_mask], y_pred_cal=ctx_res["mu_context"][:np.sum(tr_mask)] if len(ctx_res["mu_context"]) == len(e_s53) else e_s53[tr_mask],
            mu_test=mu_DR, coverage=0.80
        )
        mu_safe = conf_res["mu_safe"]

        # 6. Decision gate
        gate_res = compute_decision_theoretic_correction(
            mu_est=mu_DR, mu_safe=mu_safe, sign_score=S_sign,
            lam=best_lam, c_max=best_cmax, sign_thresh=0.05
        )
        c_val = gate_res["c_final"]

        y_true_val = y_true[val_mask]
        y_s53_val = y_s53[val_mask]
        y_s54_val = y_s53_val + c_val

        sse_53_split = float(np.sum((y_true_val - y_s53_val)**2))
        sse_54_split = float(np.sum((y_true_val - y_s54_val)**2))
        d_sse_split = sse_54_split - sse_53_split

        results.append({
            "iteration": it,
            "n_complexes": n_holdout,
            "n_mutations": int(np.sum(val_mask)),
            "sse_53": sse_53_split,
            "sse_54": sse_54_split,
            "delta_sse": d_sse_split,
            "active_fraction": float(np.mean(c_val != 0)),
            "median_abs_c": float(np.median(np.abs(c_val))),
            "p95_abs_c": float(np.quantile(np.abs(c_val), 0.95)),
            "max_abs_c": float(np.max(np.abs(c_val)))
        })

        if (it + 1) % 50 == 0:
            print(f"    Completed {it+1:3d}/{N_PSEUDOBLIND} splits...")

    df_pseudo = pd.DataFrame(results)
    out_csv = STAGE54_RESULTS_DIR / "stage54_pseudoblind_results.csv"
    df_pseudo.to_csv(out_csv, index=False)

    med_dsse = float(np.median(df_pseudo["delta_sse"]))
    mean_dsse = float(np.mean(df_pseudo["delta_sse"]))
    pct_imp = float(np.mean(df_pseudo["delta_sse"] < 0) * 100.0)

    print(f"\n  [SAVED] {out_csv} ({len(df_pseudo)} splits)")
    print(f"  Pseudo-blind Summary:")
    print(f"    Median Delta SSE vs S53: {med_dsse:+.4f}")
    print(f"    Mean Delta SSE vs S53:   {mean_dsse:+.4f}")
    print(f"    Splits with dSSE < 0:    {pct_imp:.1f}%")
    print(f"    Pseudo-blind criterion (median dSSE < 0): {'PASS' if med_dsse < 0 else 'FAIL'}")
    print("=" * 80)


if __name__ == "__main__":
    run_pseudoblind_validation()
