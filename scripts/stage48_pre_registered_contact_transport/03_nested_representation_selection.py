"""
Stage 48 - Step 03: Nested Representation Selection
Compares Representation Families A, B, C, D, E and composite representations
using strict Nested PDB GroupKFold Cross-Validation on the Development Pool.

Zero benchmark leakage:
  - Outer 5-fold GroupKFold across 258 training complexes
  - Inner 5-fold GroupKFold inside each outer training fold
  - All scalers/transformers fitted strictly inside inner training folds
Outputs:
  - results/stage48/stage48_representation_selection.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel
from src.models.stage48.features import (
    RankNormalizedTransformer,
    ComplexRelativeTransformer
)

def run_nested_representation_selection():
    print("=" * 80)
    print("STAGE 48 - STEP 03: NESTED REPRESENTATION SELECTION")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    y_s41_tr = data["y_s41_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]

    X_A = data["X_tr_A"]
    X_B = data["X_tr_B"]
    X_E = data["X_tr_E"]
    X_A_inter = data["X_tr_A_inter"]
    X_A_quad = data["X_tr_A_quad"]

    n_samples = len(y_true_tr)
    u_cids = np.unique(cids_tr)
    print(f"Total training samples: {n_samples}, unique complexes: {len(u_cids)}")

    # 2. Define Outer 5-Fold GroupKFold
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    representations_static = {
        "Family_A_Normalized": X_A,
        "Family_B_LogRatio": X_B,
        "Family_E_Contrast": X_E,
        "Family_A_Interactions": X_A_inter,
        "Family_A_Quadratic": X_A_quad,
    }

    rep_names = list(representations_static.keys()) + ["Family_C_Rank", "Family_D_ComplexRelative"]

    rep_summary_rows = []

    for rep_name in rep_names:
        print(f"\nEvaluating Representation: {rep_name} across 5 Outer Folds...")
        
        outer_oof_preds = np.zeros(n_samples, dtype=np.float64)
        outer_fold_metrics = []

        for outer_f in range(5):
            val_mask_outer = (outer_folds == outer_f)
            tr_mask_outer = ~val_mask_outer

            cids_inner = cids_tr[tr_mask_outer]
            e41_inner = e41_tr[tr_mask_outer]
            inner_folds = get_pdb_group_folds(cids_inner, n_splits=5, random_state=42 + outer_f)

            # Prepare feature matrices for outer train and outer val
            if rep_name in representations_static:
                X_tr_out = representations_static[rep_name][tr_mask_outer]
                X_val_out = representations_static[rep_name][val_mask_outer]
            elif rep_name == "Family_C_Rank":
                qt = RankNormalizedTransformer(random_state=42).fit(X_A[tr_mask_outer])
                X_tr_out = qt.transform(X_A[tr_mask_outer])
                X_val_out = qt.transform(X_A[val_mask_outer])
            elif rep_name == "Family_D_ComplexRelative":
                cc = ComplexRelativeTransformer().fit(X_A[tr_mask_outer], cids_tr[tr_mask_outer])
                X_tr_out = cc.transform(X_A[tr_mask_outer], cids_tr[tr_mask_outer])
                X_val_out = cc.transform(X_A[val_mask_outer], cids_tr[val_mask_outer])

            # Inner CV to determine beta and alpha
            best_inner_sse = float("inf")
            best_inner_alpha = 100.0
            best_inner_gamma = 0.5

            for alpha in [10.0, 50.0, 100.0, 200.0]:
                inner_oof_c = np.zeros(len(e41_inner), dtype=np.float64)
                for inner_f in range(5):
                    val_mask_in = (inner_folds == inner_f)
                    tr_mask_in = ~val_mask_in

                    # For dynamic families, fit inner transformer strictly on tr_mask_in
                    if rep_name in representations_static:
                        X_tr_in = X_tr_out[tr_mask_in]
                        X_val_in = X_tr_out[val_mask_in]
                    elif rep_name == "Family_C_Rank":
                        qt_in = RankNormalizedTransformer(random_state=42).fit(X_A[tr_mask_outer][tr_mask_in])
                        X_tr_in = qt_in.transform(X_A[tr_mask_outer][tr_mask_in])
                        X_val_in = qt_in.transform(X_A[tr_mask_outer][val_mask_in])
                    elif rep_name == "Family_D_ComplexRelative":
                        cc_in = ComplexRelativeTransformer().fit(
                            X_A[tr_mask_outer][tr_mask_in],
                            cids_inner[tr_mask_in]
                        )
                        X_tr_in = cc_in.transform(X_A[tr_mask_outer][tr_mask_in], cids_inner[tr_mask_in])
                        X_val_in = cc_in.transform(X_A[tr_mask_outer][val_mask_in], cids_inner[val_mask_in])

                    m_in = LowCapacityContactModel(model_family="linear_ridge", alpha=alpha)
                    m_in.fit(X_tr_in, e41_inner[tr_mask_in])
                    inner_oof_c[val_mask_in] = m_in.predict(X_val_in)

                denom = np.sum(inner_oof_c ** 2)
                beta_ols = np.sum(inner_oof_c * e41_inner) / denom if denom > 1e-12 else 0.0

                for gamma in [0.25, 0.50, 0.75, 1.0]:
                    pred_res = gamma * beta_ols * inner_oof_c
                    sse_in = float(np.sum((e41_inner - pred_res) ** 2))
                    if sse_in < best_inner_sse:
                        best_inner_sse = sse_in
                        best_inner_alpha = alpha
                        best_inner_gamma = gamma

            # Train on full outer train set using inner-selected hyperparameters
            model_outer = LowCapacityContactModel(model_family="linear_ridge", alpha=best_inner_alpha)
            model_outer.fit(X_tr_out, e41_inner)
            val_c = model_outer.predict(X_val_out)

            # Calibrate beta strictly on outer training set predictions
            # using nested inner beta calibration
            train_c_preds = model_outer.predict(X_tr_out)
            denom_out = np.sum(train_c_preds ** 2)
            beta_tr_ols = np.sum(train_c_preds * e41_inner) / denom_out if denom_out > 1e-12 else 0.0
            beta_final = best_inner_gamma * beta_tr_ols

            outer_oof_preds[val_mask_outer] = beta_final * val_c

            fold_sse = float(np.sum((e41_tr[val_mask_outer] - outer_oof_preds[val_mask_outer]) ** 2))
            base_sse = float(np.sum(e41_tr[val_mask_outer] ** 2))
            outer_fold_metrics.append({
                "fold": outer_f,
                "n_samples": int(np.sum(val_mask_outer)),
                "best_alpha": best_inner_alpha,
                "best_gamma": best_inner_gamma,
                "beta_final": float(beta_final),
                "fold_sse": fold_sse,
                "base_sse": base_sse,
                "delta_sse": fold_sse - base_sse
            })

        # Overall Outer OOF evaluation
        overall_sse = float(np.sum((e41_tr - outer_oof_preds) ** 2))
        baseline_sse = float(np.sum(e41_tr ** 2))
        delta_sse = overall_sse - baseline_sse
        r_oof = float(np.corrcoef(outer_oof_preds, e41_tr)[0, 1]) if np.std(outer_oof_preds) > 1e-8 else 0.0

        print(f"  Outer OOF SSE: {overall_sse:.4f} (Baseline: {baseline_sse:.4f}, Delta: {delta_sse:+.4f})")
        print(f"  Pearson r vs e41: {r_oof:.4f}")

        rep_summary_rows.append({
            "representation": rep_name,
            "outer_oof_sse": overall_sse,
            "baseline_e41_sse": baseline_sse,
            "delta_sse": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean([f["delta_sse"] for f in outer_fold_metrics]))
        })

    df_rep_summary = pd.DataFrame(rep_summary_rows).sort_values("outer_oof_sse")
    out_csv = STAGE48_RESULTS_DIR / "stage48_representation_selection.csv"
    df_rep_summary.to_csv(out_csv, index=False)
    print(f"\n[OK] Saved Representation Selection Summary to: {out_csv}")
    print(df_rep_summary.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_nested_representation_selection()
