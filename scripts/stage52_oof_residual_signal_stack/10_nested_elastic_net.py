"""
Stage 52 - Step 10: Nested Elastic Net Residual Stack
Implements Model 2 (Elastic Net with small L1 component) using strictly nested PDB GroupKFold.
Inner fold: selects alpha and l1_ratio.
Outer fold: generates outer OOF predictions and weights.
Produces results/stage52/stage52_elastic_net_results.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR, compute_metrics


def run_nested_elastic_net():
    print("=" * 80)
    print("STAGE 52 - STEP 10: NESTED ELASTIC NET RESIDUAL STACK")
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

    alpha_grid = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    l1_ratios = [0.01, 0.05, 0.1, 0.2]

    unique_folds = np.unique(folds)
    oof_preds = np.zeros_like(y_true)
    selected_params = []
    outer_weights = []

    base_sse = float(np.sum((y_true - y_s41)**2))

    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx

        C_tr = C_active[tr_idx]
        e_tr = e41[tr_idx]
        cids_tr = complex_ids[tr_idx]

        inner_gkf = GroupKFold(n_splits=4)
        best_param = None
        best_inner_sse = float("inf")

        for a in alpha_grid:
            for l1 in l1_ratios:
                inner_sse = 0.0
                for in_tr, in_val in inner_gkf.split(C_tr, e_tr, groups=cids_tr):
                    en = ElasticNet(alpha=a, l1_ratio=l1, fit_intercept=False, max_iter=2000, random_state=42)
                    en.fit(C_tr[in_tr], e_tr[in_tr])
                    pred_val = en.predict(C_tr[in_val])
                    inner_sse += np.sum((e_tr[in_val] - pred_val)**2)

                if inner_sse < best_inner_sse:
                    best_inner_sse = inner_sse
                    best_param = {"alpha": a, "l1_ratio": l1}

        selected_params.append(best_param)

        outer_en = ElasticNet(
            alpha=best_param["alpha"],
            l1_ratio=best_param["l1_ratio"],
            fit_intercept=False,
            max_iter=2000,
            random_state=42
        )
        outer_en.fit(C_tr, e_tr)
        outer_weights.append(outer_en.coef_.tolist())

        oof_preds[val_idx] = y_s41[val_idx] + outer_en.predict(C_active[val_idx])

    m = compute_metrics(y_true, oof_preds)
    delta_sse = m["sse"] - base_sse
    avg_weights = np.mean(outer_weights, axis=0).tolist()

    results = {
        "model": "nested_elastic_net",
        "n_features": len(active_names),
        "features": active_names,
        "selected_params": selected_params,
        "mean_weights": dict(zip(active_names, avg_weights)),
        "oof_sse": m["sse"],
        "delta_sse": delta_sse,
        "oof_mae": m["mae"],
        "oof_rmse": m["rmse"],
        "oof_r": m["pearson_r"]
    }

    out_file = STAGE52_RESULTS_DIR / "stage52_elastic_net_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"  [SAVED] {out_file}")
    print(f"  Elastic Net OOF SSE: {m['sse']:.2f} (dSSE: {delta_sse:+7.2f}) | r={m['pearson_r']:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_nested_elastic_net()
