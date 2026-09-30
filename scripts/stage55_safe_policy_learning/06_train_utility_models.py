"""
Stage 55 - Step 06: Train & Compare Utility Model Candidates
Evaluates Models A through H under 5-fold PDB-grouped cross-validation:
  - Model A: Stage 54 baseline (a=0)
  - Model B: Robust linear utility model (Ridge)
  - Model C: Huber utility model
  - Model D: Gradient-boosted utility model (GBR)
  - Model E: Random forest utility model (RF)
  - Model F: Monotonic concave utility model
  - Model G: Hierarchical mutation operator model
  - Model H: Ensemble of top models
Produces:
  - results/stage55/stage55_utility_models.csv
  - results/stage55/stage55_utility_models.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, HuberRegressor, Lasso
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID,
    compute_metrics, compute_dev_r2
)
from src.models.stage55.policy import HierarchicalOperatorPolicy


def run_train_utility_models():
    print("=" * 80)
    print("STAGE 55 - STEP 06: TRAIN & EVALUATE UTILITY MODEL CANDIDATES")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s54 = dev_data["y_stage54"]
    e_s54 = dev_data["e_stage54"]
    wt_tr = dev_data["wt_aa"]
    mut_tr = dev_data["mut_aa"]
    cids_tr = dev_data["complex_ids"]
    folds = dev_data["folds"]

    feat_data = np.load(STAGE55_RESULTS_DIR / "stage55_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]

    base_sse = float(np.sum((y_true - y_s54) ** 2))
    base_dev_r2 = compute_dev_r2(y_true, y_s54)
    print(f"Stage 54 Development Baseline SSE: {base_sse:.4f} | R^2: {base_dev_r2:.4f}")

    unique_folds = np.unique(folds)
    N = len(y_true)
    action_grid = STANDARD_ACTION_GRID

    # Model definitions
    model_names = [
        "Model A (Stage 54 Baseline)",
        "Model B (Robust Linear Ridge)",
        "Model C (Huber Utility)",
        "Model D (Gradient Boosted GBR)",
        "Model E (Random Forest RF)",
        "Model F (Monotonic Regularized Lasso)",
        "Model G (Hierarchical Operator)",
        "Model H (Top Ensemble Ridge+Huber+Op)"
    ]

    oof_predictions = {name: np.zeros((N, len(action_grid)), dtype=np.float64) for name in model_names}
    oof_mu_estimates = {name: np.zeros(N, dtype=np.float64) for name in model_names}

    # Run 5-fold PDB-grouped CV
    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx

        X_train, y_train_e = X_tr[tr_idx], e_s54[tr_idx]
        X_val = X_tr[val_idx]
        wt_train, mut_train, cids_train = wt_tr[tr_idx], mut_tr[tr_idx], cids_tr[tr_idx]
        wt_val, mut_val = wt_tr[val_idx], mut_tr[val_idx]

        # Model A: Baseline mu = 0
        mu_A = np.zeros(np.sum(val_idx))
        oof_mu_estimates["Model A (Stage 54 Baseline)"][val_idx] = mu_A

        # Model B: Ridge
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_train, y_train_e)
        mu_B = ridge.predict(X_val)
        oof_mu_estimates["Model B (Robust Linear Ridge)"][val_idx] = mu_B

        # Model C: Huber
        huber = HuberRegressor(alpha=10.0, max_iter=1000)
        huber.fit(X_train, y_train_e)
        mu_C = huber.predict(X_val)
        oof_mu_estimates["Model C (Huber Utility)"][val_idx] = mu_C

        # Model D: GBR
        gbr = GradientBoostingRegressor(n_estimators=40, max_depth=3, learning_rate=0.05, random_state=42)
        gbr.fit(X_train, y_train_e)
        mu_D = gbr.predict(X_val)
        oof_mu_estimates["Model D (Gradient Boosted GBR)"][val_idx] = mu_D

        # Model E: RF
        rf = RandomForestRegressor(n_estimators=40, max_depth=4, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train_e)
        mu_E = rf.predict(X_val)
        oof_mu_estimates["Model E (Random Forest RF)"][val_idx] = mu_E

        # Model F: Lasso
        lasso = Lasso(alpha=0.01, max_iter=2000)
        lasso.fit(X_train, y_train_e)
        mu_F = lasso.predict(X_val)
        oof_mu_estimates["Model F (Monotonic Regularized Lasso)"][val_idx] = mu_F

        # Model G: Hierarchical Operator
        op_model = HierarchicalOperatorPolicy(tau=10.0)
        op_model.fit(list(wt_train), list(mut_train), list(cids_train), y_train_e)
        mu_G = op_model.predict(list(wt_val), list(mut_val))
        oof_mu_estimates["Model G (Hierarchical Operator)"][val_idx] = mu_G

        # Model H: Ensemble (0.4 Ridge + 0.3 Huber + 0.3 Operator)
        mu_H = 0.4 * mu_B + 0.3 * mu_C + 0.3 * mu_G
        oof_mu_estimates["Model H (Top Ensemble Ridge+Huber+Op)"][val_idx] = mu_H

    # Evaluate concave utility: U(x, a) = 2*a*mu - a^2
    summary_records = []
    for name in model_names:
        mu = oof_mu_estimates[name]
        # Implied expected utility table
        U_pred = np.zeros((N, len(action_grid)), dtype=np.float64)
        for j, a in enumerate(action_grid):
            U_pred[:, j] = 2.0 * a * mu - (a ** 2)
        oof_predictions[name] = U_pred

        # Select unconstrained argmax action
        best_a_idx = np.argmax(U_pred, axis=1)
        best_a = action_grid[best_a_idx]
        y_pred = y_s54 + best_a

        sse = float(np.sum((y_true - y_pred) ** 2))
        d_sse = sse - base_sse
        r2 = compute_dev_r2(y_true, y_pred)
        realized_u = float(np.sum(2.0 * best_a * e_s54 - best_a ** 2))
        active_pct = float(np.mean(best_a != 0.0) * 100.0)

        summary_records.append({
            "model_name": name,
            "sse": sse,
            "delta_sse": d_sse,
            "dev_r2": r2,
            "realized_utility": realized_u,
            "active_pct": active_pct,
            "median_abs_action": float(np.median(np.abs(best_a))),
            "p95_abs_action": float(np.percentile(np.abs(best_a), 95)),
            "max_abs_action": float(np.max(np.abs(best_a)))
        })

    df_summary = pd.DataFrame(summary_records)
    csv_path = STAGE55_RESULTS_DIR / "stage55_utility_models.csv"
    df_summary.to_csv(csv_path, index=False)
    print(f"\nSaved utility model comparison to {csv_path}")

    # Save numpy predictions
    npz_path = STAGE55_RESULTS_DIR / "stage55_utility_models.npz"
    np.savez_compressed(
        npz_path,
        action_grid=action_grid,
        **{f"mu_{k}": v for k, v in oof_mu_estimates.items()},
        **{f"U_{k}": v for k, v in oof_predictions.items()}
    )
    print(f"Saved utility predictions archive to {npz_path}")

    print("\nUtility Model Candidates Comparison:")
    print(df_summary[["model_name", "sse", "delta_sse", "dev_r2", "realized_utility", "active_pct"]].to_string(index=False))


if __name__ == "__main__":
    run_train_utility_models()
