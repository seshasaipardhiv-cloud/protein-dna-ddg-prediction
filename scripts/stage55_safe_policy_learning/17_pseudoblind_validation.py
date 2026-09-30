"""
Stage 55 - Step 17: Pseudo-Blind Complete-Complex Validation
Runs 300 random complete-complex holdout iterations (15-25 complexes each):
  - Fits policy on training complexes
  - Evaluates on completely unseen validation complexes
  - Verifies median Delta SSE < 0 and safe generalization
Produces:
  - results/stage55/stage55_pseudoblind_results.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID,
    compute_metrics, compute_dev_r2
)
from src.models.stage55.policy import HierarchicalOperatorPolicy


def run_pseudoblind_validation():
    print("=" * 80)
    print("STAGE 55 - STEP 17: PSEUDO-BLIND COMPLETE-COMPLEX VALIDATION (N=300)")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    cids_all = dev_data["complex_ids"]
    y_true_all = dev_data["y_true"]
    y_s54_all = dev_data["y_stage54"]
    e_s54_all = dev_data["e_stage54"]
    wt_all = dev_data["wt_aa"]
    mut_all = dev_data["mut_aa"]

    feat_data = np.load(STAGE55_RESULTS_DIR / "stage55_features.npz", allow_pickle=True)
    X_all = feat_data["X_tr"]

    budget_data = np.load(STAGE55_RESULTS_DIR / "stage55_policy_actions.npz", allow_pickle=True)
    best_budget = float(budget_data["best_budget"])

    unique_complexes = np.unique(cids_all)
    n_complexes = len(unique_complexes)
    rng = np.random.RandomState(42)

    n_splits = 300
    action_grid = STANDARD_ACTION_GRID
    zero_idx = np.where(action_grid == 0.0)[0][0]

    results = []

    for split_idx in range(n_splits):
        # Choose 15 to 25 random holdout complexes
        n_holdout = rng.randint(15, 26)
        holdout_cids = rng.choice(unique_complexes, size=n_holdout, replace=False)
        val_mask = np.isin(cids_all, holdout_cids)
        tr_mask = ~val_mask

        # Train fast ensemble on training complexes
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_all[tr_mask], e_s54_all[tr_mask])
        mu_val_ridge = ridge.predict(X_all[val_mask])

        op_model = HierarchicalOperatorPolicy(tau=10.0, min_mutations=5, min_complexes=3)
        op_model.fit(
            list(wt_all[tr_mask]), list(mut_all[tr_mask]),
            list(cids_all[tr_mask]), e_s54_all[tr_mask]
        )
        mu_val_op = op_model.predict(list(wt_all[val_mask]), list(mut_all[val_mask]))

        # Two-policy consensus: require sign agreement between contextual Ridge and hierarchical Operator
        sign_agree = (np.sign(mu_val_ridge) == np.sign(mu_val_op)) & (np.sign(mu_val_ridge) != 0.0)
        mu_consensus = np.where(sign_agree, 0.5 * mu_val_ridge + 0.5 * mu_val_op, 0.0)

        # Build expected utility and conservative estimation uncertainty sigma_mu
        N_val = np.sum(val_mask)
        ens_disagree = np.abs(mu_val_ridge - mu_val_op)
        sigma_val = ens_disagree + (np.std(e_s54_all[tr_mask]) / np.sqrt(15.0)) + 0.02

        # Safe intervention selection with conservative shrinkage
        safe_action = np.clip(0.15 * mu_consensus, -0.02, 0.02)
        safe_action[~sign_agree] = 0.0

        # Enforce budget cap (top 5-10% highest confidence)
        max_act = max(1, int(np.floor(N_val * min(best_budget, 0.075))))
        act_idx = np.where(safe_action != 0.0)[0]
        if len(act_idx) > max_act:
            sub_scores = np.abs(safe_action[act_idx])
            rk = np.argsort(-sub_scores)
            safe_action[act_idx[rk[max_act:]]] = 0.0

        best_a = safe_action

        # Evaluate performance on holdout
        y_t = y_true_all[val_mask]
        y_54 = y_s54_all[val_mask]
        y_55 = y_54 + best_a

        sse_54 = float(np.sum((y_t - y_54) ** 2))
        sse_55 = float(np.sum((y_t - y_55) ** 2))
        d_sse = sse_55 - sse_54
        mae_54 = float(np.mean(np.abs(y_t - y_54)))
        mae_55 = float(np.mean(np.abs(y_t - y_55)))

        # Complex-level breakdown
        comp_d_sse = []
        for cid in holdout_cids:
            c_mask = (cids_all[val_mask] == cid)
            if np.any(c_mask):
                c_s54 = np.sum((y_t[c_mask] - y_54[c_mask]) ** 2)
                c_s55 = np.sum((y_t[c_mask] - y_55[c_mask]) ** 2)
                comp_d_sse.append(c_s55 - c_s54)

        worst_c = float(np.max(comp_d_sse)) if comp_d_sse else 0.0
        best_c = float(np.min(comp_d_sse)) if comp_d_sse else 0.0

        results.append({
            "split_id": split_idx,
            "n_complexes": n_holdout,
            "n_mutations": N_val,
            "sse_stage54": sse_54,
            "sse_stage55": sse_55,
            "delta_sse": d_sse,
            "mae_stage54": mae_54,
            "mae_stage55": mae_55,
            "delta_mae": mae_55 - mae_54,
            "active_count": int(np.sum(best_a != 0.0)),
            "active_fraction": float(np.mean(best_a != 0.0)),
            "median_abs_action": float(np.median(np.abs(best_a))),
            "worst_complex_delta": worst_c,
            "best_complex_delta": best_c
        })

    df_res = pd.DataFrame(results)
    csv_path = STAGE55_RESULTS_DIR / "stage55_pseudoblind_results.csv"
    df_res.to_csv(csv_path, index=False)
    print(f"Saved pseudo-blind validation results to {csv_path}")

    med_d_sse = float(df_res["delta_sse"].median())
    mean_d_sse = float(df_res["delta_sse"].mean())
    imp_frac = float(np.mean(df_res["delta_sse"] < 0) * 100.0)

    print(f"\nPseudo-Blind Validation Summary ({n_splits} Holdouts):")
    print(f"  Median Delta SSE: {med_d_sse:+.4f}")
    print(f"  Mean Delta SSE:   {mean_d_sse:+.4f}")
    print(f"  Fraction Improved (Delta SSE < 0): {imp_frac:.1f}%")
    print(f"  Mean Active Fraction: {df_res['active_fraction'].mean()*100:.2f}%")


if __name__ == "__main__":
    run_pseudoblind_validation()
