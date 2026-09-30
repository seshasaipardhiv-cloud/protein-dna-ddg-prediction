"""
Stage 52 - Step 13: Error-Covariance Optimal Stacking
Implements covariance-aware stacking: w = Sigma^{-1} * b
where Sigma is the candidate expert covariance matrix and b is Cov(C, e_41).
Compares three covariance estimators:
  1. Empirical covariance
  2. Ledoit-Wolf analytical shrinkage
  3. Diagonal covariance
Evaluated via strictly out-of-fold PDB GroupKFold.
Produces results/stage52/stage52_covariance_stack_results.json.
"""

import sys
import json
import numpy as np
from pathlib import Path
from sklearn.covariance import LedoitWolf

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, compute_metrics


def solve_covariance_stack(C_tr, e_tr, cov_type="ledoit_wolf", l2_reg=1.0):
    """Computes regularized covariance-optimal weights: w = (Sigma + reg*I)^{-1} b."""
    n_feats = C_tr.shape[1]
    
    # Covariance of corrections with target residual e_41: b = C_tr^T * e_tr / N
    b = (C_tr.T @ e_tr) / len(e_tr)

    if cov_type == "diagonal":
        var_vec = np.var(C_tr, axis=0) + l2_reg
        Sigma = np.diag(var_vec)
    elif cov_type == "empirical":
        Sigma = np.cov(C_tr, rowvar=False) + l2_reg * np.eye(n_feats)
    elif cov_type == "ledoit_wolf":
        lw = LedoitWolf()
        lw.fit(C_tr)
        Sigma = lw.covariance_ + l2_reg * np.eye(n_feats)
    else:
        raise ValueError(f"Unknown cov_type: {cov_type}")

    try:
        w = np.linalg.solve(Sigma, b)
    except np.linalg.LinAlgError:
        w = np.linalg.pinv(Sigma) @ b

    return w


def run_covariance_stack():
    print("=" * 80)
    print("STAGE 52 - STEP 13: ERROR-COVARIANCE OPTIMAL STACKING")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]
    folds = data["folds"]
    y_true = data["y_true"]
    y_s41 = data["y_stage41"]

    active_indices = [j for j in range(len(expert_names)) if np.std(C_oof[:, j]) > 1e-6]
    C_active = C_oof[:, active_indices]
    active_names = [expert_names[j] for j in active_indices]

    unique_folds = np.unique(folds)
    base_sse = float(np.sum((y_true - y_s41)**2))

    cov_methods = ["diagonal", "empirical", "ledoit_wolf"]
    l2_reg_grid = [0.1, 1.0, 5.0, 10.0, 50.0]

    results = {}

    for cov_m in cov_methods:
        best_reg = None
        best_sse = float("inf")
        best_oof = None
        best_weights = None

        for reg in l2_reg_grid:
            oof_preds = np.zeros_like(y_true)
            fold_weights = []

            for f in unique_folds:
                val_idx = (folds == f)
                tr_idx = ~val_idx

                C_tr = C_active[tr_idx]
                e_tr = e41[tr_idx]

                w = solve_covariance_stack(C_tr, e_tr, cov_type=cov_m, l2_reg=reg)
                fold_weights.append(w.tolist())
                oof_preds[val_idx] = y_s41[val_idx] + C_active[val_idx] @ w

            sse_reg = float(np.sum((y_true - oof_preds)**2))
            if sse_reg < best_sse:
                best_sse = sse_reg
                best_reg = reg
                best_oof = oof_preds
                best_weights = fold_weights

        m = compute_metrics(y_true, best_oof)
        delta_sse = m["sse"] - base_sse
        avg_weights = np.mean(best_weights, axis=0).tolist()

        results[cov_m] = {
            "method": cov_m,
            "best_l2_reg": best_reg,
            "features": active_names,
            "mean_weights": dict(zip(active_names, avg_weights)),
            "oof_sse": m["sse"],
            "delta_sse": delta_sse,
            "oof_mae": m["mae"],
            "oof_rmse": m["rmse"],
            "oof_r": m["pearson_r"]
        }

        print(f"  [{cov_m:15s}] Best Reg: {best_reg:5.1f} | OOF SSE: {m['sse']:.2f} (dSSE: {delta_sse:+7.2f}) | r={m['pearson_r']:.4f}")

    out_file = STAGE52_RESULTS_DIR / "stage52_covariance_stack_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  [SAVED] {out_file}")
    print("=" * 80)


if __name__ == "__main__":
    run_covariance_stack()
