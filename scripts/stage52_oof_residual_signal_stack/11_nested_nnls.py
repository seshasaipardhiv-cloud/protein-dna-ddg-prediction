"""
Stage 52 - Step 11: Nested Non-Negative & Signed Constrained Stacking
Implements Model 3 (NNLS, w_j >= 0) and Model 4 (Signed Constrained Ridge, |w_j| <= cap).
Uses nested PDB GroupKFold to evaluate OOF generalization.
Produces results/stage52/stage52_nnls_results.json.
"""

import sys
import json
import numpy as np
from pathlib import Path
from scipy.optimize import nnls, minimize
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, compute_metrics


def fit_bounded_stacker(X, y, cap=0.10, l2_reg=1.0):
    """Minimizes ||y - Xw||^2 + l2_reg*||w||^2 subject to -cap <= w <= cap."""
    n_feats = X.shape[1]
    
    def loss(w):
        res = y - X @ w
        return np.sum(res**2) + l2_reg * np.sum(w**2)

    def grad(w):
        res = y - X @ w
        return -2.0 * X.T @ res + 2.0 * l2_reg * w

    bounds = [(-cap, cap) for _ in range(n_feats)]
    w0 = np.zeros(n_feats)
    res = minimize(loss, w0, jac=grad, bounds=bounds, method="L-BFGS-B")
    return res.x


def run_nested_nnls():
    print("=" * 80)
    print("STAGE 52 - STEP 11: NESTED NNLS & SIGNED CONSTRAINED STACKING")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]
    folds = data["folds"]
    complex_ids = data["complex_ids"]
    y_true = data["y_true"]
    y_s41 = data["y_stage41"]

    active_indices = [j for j in range(len(expert_names)) if np.std(C_oof[:, j]) > 1e-6]
    C_active = C_oof[:, active_indices]
    active_names = [expert_names[j] for j in active_indices]

    unique_folds = np.unique(folds)
    base_sse = float(np.sum((y_true - y_s41)**2))

    # 1. Model 3: NNLS (w_j >= 0)
    oof_nnls = np.zeros_like(y_true)
    nnls_weights = []
    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx
        w_nnls, _ = nnls(C_active[tr_idx], e41[tr_idx])
        nnls_weights.append(w_nnls.tolist())
        oof_nnls[val_idx] = y_s41[val_idx] + C_active[val_idx] @ w_nnls

    m_nnls = compute_metrics(y_true, oof_nnls)
    d_sse_nnls = m_nnls["sse"] - base_sse
    avg_w_nnls = np.mean(nnls_weights, axis=0).tolist()

    # 2. Model 4: Signed Constrained Ridge (|w_j| <= cap)
    cap_grid = [0.05, 0.10, 0.20]
    oof_bounded = np.zeros_like(y_true)
    bounded_weights = []
    selected_caps = []

    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx

        C_tr = C_active[tr_idx]
        e_tr = e41[tr_idx]
        cids_tr = complex_ids[tr_idx]

        inner_gkf = GroupKFold(n_splits=4)
        best_cap = None
        best_inner_sse = float("inf")

        for c in cap_grid:
            inner_sse = 0.0
            for in_tr, in_val in inner_gkf.split(C_tr, e_tr, groups=cids_tr):
                w_in = fit_bounded_stacker(C_tr[in_tr], e_tr[in_tr], cap=c, l2_reg=1.0)
                pred_val = C_tr[in_val] @ w_in
                inner_sse += np.sum((e_tr[in_val] - pred_val)**2)

            if inner_sse < best_inner_sse:
                best_inner_sse = inner_sse
                best_cap = c

        selected_caps.append(best_cap)
        w_out = fit_bounded_stacker(C_tr, e_tr, cap=best_cap, l2_reg=1.0)
        bounded_weights.append(w_out.tolist())
        oof_bounded[val_idx] = y_s41[val_idx] + C_active[val_idx] @ w_out

    m_bounded = compute_metrics(y_true, oof_bounded)
    d_sse_bounded = m_bounded["sse"] - base_sse
    avg_w_bounded = np.mean(bounded_weights, axis=0).tolist()

    results = {
        "nnls_model": {
            "name": "NNLS (w >= 0)",
            "features": active_names,
            "mean_weights": dict(zip(active_names, avg_w_nnls)),
            "oof_sse": m_nnls["sse"],
            "delta_sse": d_sse_nnls,
            "oof_mae": m_nnls["mae"],
            "oof_rmse": m_nnls["rmse"],
            "oof_r": m_nnls["pearson_r"]
        },
        "signed_bounded_model": {
            "name": "Signed Bounded Ridge (|w| <= cap)",
            "features": active_names,
            "selected_caps": selected_caps,
            "mean_weights": dict(zip(active_names, avg_w_bounded)),
            "oof_sse": m_bounded["sse"],
            "delta_sse": d_sse_bounded,
            "oof_mae": m_bounded["mae"],
            "oof_rmse": m_bounded["rmse"],
            "oof_r": m_bounded["pearson_r"]
        }
    }

    out_file = STAGE52_RESULTS_DIR / "stage52_nnls_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  [SAVED] {out_file}")
    print(f"  NNLS:                  OOF SSE: {m_nnls['sse']:.2f} (dSSE: {d_sse_nnls:+7.2f}) | r={m_nnls['pearson_r']:.4f}")
    print(f"  Signed Bounded Ridge:  OOF SSE: {m_bounded['sse']:.2f} (dSSE: {d_sse_bounded:+7.2f}) | r={m_bounded['pearson_r']:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_nested_nnls()
