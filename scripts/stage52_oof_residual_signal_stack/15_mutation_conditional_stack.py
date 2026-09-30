"""
Stage 52 - Step 15: Mutation-Type Conditional Stack
Tests whether residual stacking weights should depend on deterministically derived
mutation classes:
  1. Charge-changing vs Non-charge-changing
  2. Polar / Non-polar / Aromatic
Uses hierarchical shrinkage toward global weights:
    w_g = lambda_g * w_local + (1 - lambda_g) * w_global
Shrinkage parameter lambda_g is selected entirely via nested inner GroupKFold.
Produces results/stage52/stage52_mutation_conditional_results.json.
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


CHARGE_MAP = {
    'R': 1.0, 'K': 1.0, 'D': -1.0, 'E': -1.0, 'H': 0.1,
    'A': 0.0, 'N': 0.0, 'C': 0.0, 'Q': 0.0, 'G': 0.0,
    'I': 0.0, 'L': 0.0, 'M': 0.0, 'F': 0.0, 'P': 0.0,
    'S': 0.0, 'T': 0.0, 'W': 0.0, 'Y': 0.0, 'V': 0.0
}

AROMATIC = {'F', 'W', 'Y', 'H'}
POLAR = {'R', 'K', 'D', 'E', 'S', 'T', 'N', 'Q', 'C'}
NONPOLAR = {'A', 'V', 'L', 'I', 'M', 'P', 'G'}


def get_mutation_classes(meta_df):
    """Deterministically extracts target-free mutation partitions."""
    wts = meta_df['wild_type'].values
    muts = meta_df['mutant'].values

    is_charge_change = np.array([
        abs(CHARGE_MAP.get(w, 0.0) - CHARGE_MAP.get(m, 0.0)) > 0.5
        for w, m in zip(wts, muts)
    ])

    polarity_class = []
    for w in wts:
        if w in AROMATIC:
            polarity_class.append("aromatic")
        elif w in POLAR:
            polarity_class.append("polar")
        else:
            polarity_class.append("nonpolar")

    return is_charge_change, np.array(polarity_class)


def run_mutation_conditional_stack():
    print("=" * 80)
    print("STAGE 52 - STEP 15: MUTATION-TYPE CONDITIONAL STACK")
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

    meta_train = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_train['is_dna'].values
    df_dev = meta_train[prot_mask].copy().reset_index(drop=True)

    is_chg_change, polarity_class = get_mutation_classes(df_dev)

    # Active features
    active_indices = [j for j in range(len(expert_names)) if np.std(C_oof[:, j]) > 1e-6]
    C_active = C_oof[:, active_indices]

    unique_folds = np.unique(folds)
    base_sse = float(np.sum((y_true - y_s41)**2))

    # Evaluate partitions:
    # 1. Charge-changing partition
    # 2. Polarity partition
    partitions = {
        "charge_change_partition": {
            "labels": np.where(is_chg_change, "charge_changing", "neutral_or_same"),
            "classes": ["charge_changing", "neutral_or_same"]
        },
        "polarity_partition": {
            "labels": polarity_class,
            "classes": ["polar", "nonpolar", "aromatic"]
        }
    }

    shrinkage_grid = [0.0, 0.2, 0.5, 0.8, 1.0]  # 0.0 = pure global, 1.0 = pure local
    results = {}

    for part_name, part_info in partitions.items():
        labels = part_info["labels"]
        classes = part_info["classes"]

        oof_preds = np.zeros_like(y_true)
        selected_lambdas = []

        for f in unique_folds:
            val_idx = (folds == f)
            tr_idx = ~val_idx

            C_tr = C_active[tr_idx]
            e_tr = e41[tr_idx]
            cids_tr = complex_ids[tr_idx]
            lbl_tr = labels[tr_idx]

            # Fit global model
            global_rg = Ridge(alpha=100.0, fit_intercept=False)
            global_rg.fit(C_tr, e_tr)
            w_global = global_rg.coef_

            # Inner CV for selecting shrinkage lambda_g
            inner_gkf = GroupKFold(n_splits=4)
            best_lam = None
            best_inner_sse = float("inf")

            for lam in shrinkage_grid:
                inner_sse = 0.0
                for in_tr, in_val in inner_gkf.split(C_tr, e_tr, groups=cids_tr):
                    # Inner global
                    g_in = Ridge(alpha=100.0, fit_intercept=False).fit(C_tr[in_tr], e_tr[in_tr])
                    w_g_in = g_in.coef_

                    # Local weights for each class
                    w_dict = {}
                    for cls in classes:
                        c_mask = (lbl_tr[in_tr] == cls)
                        if np.sum(c_mask) >= 20:
                            loc_rg = Ridge(alpha=100.0, fit_intercept=False).fit(C_tr[in_tr][c_mask], e_tr[in_tr][c_mask])
                            w_dict[cls] = lam * loc_rg.coef_ + (1.0 - lam) * w_g_in
                        else:
                            w_dict[cls] = w_g_in

                    # Predict val
                    for idx_v in in_val:
                        cls_v = lbl_tr[idx_v]
                        w_use = w_dict.get(cls_v, w_g_in)
                        pred_v = float(C_tr[idx_v] @ w_use)
                        inner_sse += (e_tr[idx_v] - pred_v)**2

                if inner_sse < best_inner_sse:
                    best_inner_sse = inner_sse
                    best_lam = lam

            selected_lambdas.append(best_lam)

            # Fit outer local models with selected shrinkage
            w_dict_outer = {}
            for cls in classes:
                c_mask = (lbl_tr == cls)
                if np.sum(c_mask) >= 20:
                    loc_rg = Ridge(alpha=100.0, fit_intercept=False).fit(C_tr[c_mask], e_tr[c_mask])
                    w_dict_outer[cls] = best_lam * loc_rg.coef_ + (1.0 - best_lam) * w_global
                else:
                    w_dict_outer[cls] = w_global

            # Predict outer val
            for idx_v in np.where(val_idx)[0]:
                cls_v = labels[idx_v]
                w_use = w_dict_outer.get(cls_v, w_global)
                pred_corr = float(C_active[idx_v] @ w_use)
                oof_preds[idx_v] = y_s41[idx_v] + pred_corr

        m = compute_metrics(y_true, oof_preds)
        delta_sse = m["sse"] - base_sse

        results[part_name] = {
            "partition": part_name,
            "classes": classes,
            "selected_shrinkage_lambdas": selected_lambdas,
            "mean_shrinkage": float(np.mean(selected_lambdas)),
            "oof_sse": m["sse"],
            "delta_sse": delta_sse,
            "oof_mae": m["mae"],
            "oof_rmse": m["rmse"],
            "oof_r": m["pearson_r"]
        }

        print(f"  [{part_name:25s}] OOF SSE: {m['sse']:.2f} (dSSE: {delta_sse:+7.2f}) | mean_lambda={np.mean(selected_lambdas):.2f}")

    out_file = STAGE52_RESULTS_DIR / "stage52_mutation_conditional_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  [SAVED] {out_file}")
    print("=" * 80)


if __name__ == "__main__":
    run_mutation_conditional_stack()
