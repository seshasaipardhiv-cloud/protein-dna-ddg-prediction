"""
Stage 52 - Step 09: Nested Ridge Residual Stack
Implements Model 1 (Ridge) using strictly nested PDB GroupKFold.
Inner fold: selects lambda over a pre-registered grid [0.1 to 10000.0] on train complexes.
Outer fold: generates genuinely unseen validation predictions.
Evaluates both Full Expert Set and Cluster-Representative Expert Set.
Produces results/stage52/stage52_ridge_results.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, compute_metrics


def run_nested_ridge_stack():
    print("=" * 80)
    print("STAGE 52 - STEP 09: NESTED RIDGE RESIDUAL STACK")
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

    df_clusters = pd.read_csv(STAGE52_RESULTS_DIR / "stage52_expert_clusters.csv")
    rep_names = df_clusters[df_clusters["is_cluster_rep"]]["expert"].tolist()
    rep_indices = [expert_names.index(name) for name in rep_names]

    # Active experts: non-zero variance
    active_indices = [j for j in range(len(expert_names)) if np.std(C_oof[:, j]) > 1e-6]

    feature_sets = {
        "full_expert_set": active_indices,
        "cluster_representatives": rep_indices
    }

    lambda_grid = [0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0, 10000.0]
    unique_folds = np.unique(folds)

    results = {}
    base_sse = float(np.sum((y_true - y_s41)**2))

    for set_name, feat_cols in feature_sets.items():
        C_sub = C_oof[:, feat_cols]
        oof_preds = np.zeros_like(y_true)
        selected_lambdas = []
        outer_weights = []

        for f in unique_folds:
            val_idx = (folds == f)
            tr_idx = ~val_idx

            C_tr = C_sub[tr_idx]
            e_tr = e41[tr_idx]
            cids_tr = complex_ids[tr_idx]

            # Inner GroupKFold for lambda selection
            inner_gkf = GroupKFold(n_splits=4)
            best_lambda = None
            best_inner_sse = float("inf")

            for lam in lambda_grid:
                inner_sse = 0.0
                for in_tr, in_val in inner_gkf.split(C_tr, e_tr, groups=cids_tr):
                    rg = Ridge(alpha=lam, fit_intercept=False)
                    rg.fit(C_tr[in_tr], e_tr[in_tr])
                    pred_val = rg.predict(C_tr[in_val])
                    inner_sse += np.sum((e_tr[in_val] - pred_val)**2)

                if inner_sse < best_inner_sse:
                    best_inner_sse = inner_sse
                    best_lambda = lam

            selected_lambdas.append(best_lambda)

            # Fit outer model with selected lambda
            outer_rg = Ridge(alpha=best_lambda, fit_intercept=False)
            outer_rg.fit(C_tr, e_tr)
            outer_weights.append(outer_rg.coef_.tolist())

            oof_preds[val_idx] = y_s41[val_idx] + outer_rg.predict(C_sub[val_idx])

        m = compute_metrics(y_true, oof_preds)
        delta_sse = m["sse"] - base_sse
        avg_weights = np.mean(outer_weights, axis=0).tolist()

        results[set_name] = {
            "feature_set": set_name,
            "n_features": len(feat_cols),
            "features": [expert_names[j] for j in feat_cols],
            "selected_lambdas": selected_lambdas,
            "mean_weights": dict(zip([expert_names[j] for j in feat_cols], avg_weights)),
            "oof_sse": m["sse"],
            "delta_sse": delta_sse,
            "oof_mae": m["mae"],
            "oof_rmse": m["rmse"],
            "oof_r": m["pearson_r"]
        }

        print(f"  [{set_name:25s}] OOF SSE: {m['sse']:.2f} (dSSE: {delta_sse:+7.2f}) | r={m['pearson_r']:.4f} | lambdas={selected_lambdas}")

    out_file = STAGE52_RESULTS_DIR / "stage52_ridge_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  [SAVED] {out_file}")
    print("=" * 80)


if __name__ == "__main__":
    run_nested_ridge_stack()
