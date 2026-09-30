"""
Stage 48 - Step 09: Orthogonal Residualization Against Stage 41 Components
Implements Section 8:
  - Determines whether contact specialist features encode independent signal
    or information already captured by Stage 41 historical basis components (c1, c40, y_stage41).
  - Evaluates within Nested GroupKFold:
      1. Raw Contact Specialist
      2. Contact Residualized against Stage 41 composite prediction y_s41
      3. Contact Fully Orthogonalized against Stage 41 basis components [c1, c40, y_s41]
Outputs:
  - results/stage48/stage48_orthogonalization.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel, Stage41Orthogonalizer

def run_orthogonalization():
    print("=" * 80)
    print("STAGE 48 - STEP 09: ORTHOGONAL RESIDUALIZATION AGAINST STAGE 41")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    y_s41_tr = data["y_s41_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    X_tr_A = data["X_tr_A"]
    c1_tr = data["c1_tr"]
    c40_tr = data["c40_tr"]

    n_samples = len(y_true_tr)
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    # Construct basis matrices
    Z_y41 = y_s41_tr[:, None]
    Z_full_s41 = np.column_stack([c1_tr, c40_tr, y_s41_tr])

    variants = [
        {"name": "1_Raw_Contact_Features", "type": "raw"},
        {"name": "2_Residualized_vs_y_s41", "type": "res_y41"},
        {"name": "3_Fully_Orthogonalized_vs_Components", "type": "orth_full"}
    ]

    orth_eval_rows = []

    for v in variants:
        v_name = v["name"]
        v_type = v["type"]

        outer_oof_preds = np.zeros(n_samples, dtype=np.float64)
        fold_deltas = []

        for outer_f in range(5):
            val_mask = (outer_folds == outer_f)
            tr_mask = ~val_mask

            cids_in = cids_tr[tr_mask]
            e41_in = e41_tr[tr_mask]
            inner_folds = get_pdb_group_folds(cids_in, n_splits=5, random_state=80 + outer_f)

            # Fit orthogonalizer strictly on tr_mask
            if v_type == "raw":
                X_tr_fold = X_tr_A[tr_mask]
                X_val_fold = X_tr_A[val_mask]
            elif v_type == "res_y41":
                orth = Stage41Orthogonalizer().fit(Z_y41[tr_mask], X_tr_A[tr_mask])
                X_tr_fold = orth.transform(Z_y41[tr_mask], X_tr_A[tr_mask])
                X_val_fold = orth.transform(Z_y41[val_mask], X_tr_A[val_mask])
            elif v_type == "orth_full":
                orth = Stage41Orthogonalizer().fit(Z_full_s41[tr_mask], X_tr_A[tr_mask])
                X_tr_fold = orth.transform(Z_full_s41[tr_mask], X_tr_A[tr_mask])
                X_val_fold = orth.transform(Z_full_s41[val_mask], X_tr_A[val_mask])

            # Inner OOF to calibrate beta
            inner_oof_c = np.zeros(len(e41_in), dtype=np.float64)
            for inner_f in range(5):
                v_in = (inner_folds == inner_f)
                t_in = ~v_in

                if v_type == "raw":
                    X_tr_in = X_tr_fold[t_in]
                    X_val_in = X_tr_fold[v_in]
                elif v_type == "res_y41":
                    orth_in = Stage41Orthogonalizer().fit(Z_y41[tr_mask][t_in], X_tr_A[tr_mask][t_in])
                    X_tr_in = orth_in.transform(Z_y41[tr_mask][t_in], X_tr_A[tr_mask][t_in])
                    X_val_in = orth_in.transform(Z_y41[tr_mask][v_in], X_tr_A[tr_mask][v_in])
                elif v_type == "orth_full":
                    orth_in = Stage41Orthogonalizer().fit(Z_full_s41[tr_mask][t_in], X_tr_A[tr_mask][t_in])
                    X_tr_in = orth_in.transform(Z_full_s41[tr_mask][t_in], X_tr_A[tr_mask][t_in])
                    X_val_in = orth_in.transform(Z_full_s41[tr_mask][v_in], X_tr_A[tr_mask][v_in])

                m_in = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
                m_in.fit(X_tr_in, e41_in[t_in])
                inner_oof_c[v_in] = m_in.predict(X_val_in)

            d_in = np.sum(inner_oof_c ** 2)
            beta_eff = (np.sum(inner_oof_c * e41_in) / d_in) * 0.75 if d_in > 1e-12 else 0.0

            m_tr = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_tr.fit(X_tr_fold, e41_in)
            val_c = m_tr.predict(X_val_fold)

            outer_oof_preds[val_mask] = beta_eff * val_c

            f_sse = float(np.sum((e41_tr[val_mask] - outer_oof_preds[val_mask]) ** 2))
            f_base_sse = float(np.sum(e41_tr[val_mask] ** 2))
            fold_deltas.append(f_sse - f_base_sse)

        overall_sse = float(np.sum((e41_tr - outer_oof_preds) ** 2))
        base_sse = float(np.sum(e41_tr ** 2))
        delta_sse = overall_sse - base_sse
        r_oof = float(np.corrcoef(outer_oof_preds, e41_tr)[0, 1]) if np.std(outer_oof_preds) > 1e-8 else 0.0

        orth_eval_rows.append({
            "variant": v_name,
            "type": v_type,
            "outer_oof_sse": overall_sse,
            "delta_sse": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_orth = pd.DataFrame(orth_eval_rows).sort_values("outer_oof_sse")
    out_csv = STAGE48_RESULTS_DIR / "stage48_orthogonalization.csv"
    df_orth.to_csv(out_csv, index=False)

    print(f"\n[OK] Orthogonal Residualization Summary saved to: {out_csv}")
    print(df_orth.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_orthogonalization()
