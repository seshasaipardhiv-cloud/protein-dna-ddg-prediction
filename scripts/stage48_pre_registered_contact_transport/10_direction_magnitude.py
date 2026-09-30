"""
Stage 48 - Step 10: Direction Versus Magnitude Decomposition
Implements Section 12:
  Decomposes contact residual prediction into:
    Direction: s(x) = sign(c(x))
    Magnitude: m(x) = |c(x)|
  Evaluates independently on Nested Outer OOF:
    1. Full Model: c(x) = s(x) * m(x)
    2. Direction-Only Model: c_dir(x) = s(x) * mean(m)
    3. Magnitude-Only Model: c_mag(x) = mean_sign * m(x)
    4. Baseline Zero (Stage 41 alone)
  Reports:
    - Sign Accuracy
    - ROC AUC (for sign of e41)
    - Spearman rho
    - Pearson r
    - Capital R2 (on e41)
    - MAE
    - RMSE

Outputs:
  - results/stage48/stage48_direction_magnitude.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel, Stage41Orthogonalizer

def run_direction_magnitude():
    print("=" * 80)
    print("STAGE 48 - STEP 10: DIRECTION VERSUS MAGNITUDE DECOMPOSITION")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    y_s41_tr = data["y_s41_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    X_tr_A = data["X_tr_A"]

    n_samples = len(y_true_tr)
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    # Generate Outer OOF specialist predictions using residualized features
    c_oof_full = np.zeros(n_samples, dtype=np.float64)

    for outer_f in range(5):
        val_mask = (outer_folds == outer_f)
        tr_mask = ~val_mask

        # Residualize vs y_s41
        orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask, None], X_tr_A[tr_mask])
        X_tr_res = orth.transform(y_s41_tr[tr_mask, None], X_tr_A[tr_mask])
        X_val_res = orth.transform(y_s41_tr[val_mask, None], X_tr_A[val_mask])

        m = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
        m.fit(X_tr_res, e41_tr[tr_mask])
        
        # Unconstrained prediction on outer fold
        pred_val = m.predict(X_val_res)

        # Inner OOF to get beta
        cids_in = cids_tr[tr_mask]
        e41_in = e41_tr[tr_mask]
        inner_folds = get_pdb_group_folds(cids_in, n_splits=5, random_state=90 + outer_f)
        inner_oof_c = np.zeros(len(e41_in), dtype=np.float64)

        for inner_f in range(5):
            v_in = (inner_folds == inner_f)
            t_in = ~v_in
            orth_in = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask][t_in, None], X_tr_A[tr_mask][t_in])
            X_tr_in = orth_in.transform(y_s41_tr[tr_mask][t_in, None], X_tr_A[tr_mask][t_in])
            X_val_in = orth_in.transform(y_s41_tr[tr_mask][v_in, None], X_tr_A[tr_mask][v_in])
            m_in = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_in.fit(X_tr_in, e41_in[t_in])
            inner_oof_c[v_in] = m_in.predict(X_val_in)

        d_in = np.sum(inner_oof_c ** 2)
        beta_eff = (np.sum(inner_oof_c * e41_in) / d_in) * 0.75 if d_in > 1e-12 else 0.0

        c_oof_full[val_mask] = beta_eff * pred_val

    # Decompose into Direction and Magnitude
    s_oof = np.sign(c_oof_full)
    m_oof = np.abs(c_oof_full)
    mean_m = float(np.mean(m_oof))
    mean_s = 1.0 if np.mean(s_oof) >= 0 else -1.0

    c_oof_dir = s_oof * mean_m
    c_oof_mag = mean_s * m_oof
    c_oof_zero = np.zeros(n_samples, dtype=np.float64)

    models_to_eval = [
        {"name": "Full_Model_Direction_and_Magnitude", "preds": c_oof_full},
        {"name": "Direction_Only_Model", "preds": c_oof_dir},
        {"name": "Magnitude_Only_Model", "preds": c_oof_mag},
        {"name": "Baseline_Zero_Correction", "preds": c_oof_zero},
    ]

    sst_e41 = float(np.sum(e41_tr ** 2))
    binary_true = (e41_tr > 0).astype(int)

    eval_rows = []
    for m_entry in models_to_eval:
        m_name = m_entry["name"]
        preds = m_entry["preds"]

        residuals = e41_tr - preds
        sse = float(np.sum(residuals ** 2))
        r2_capital = float(1.0 - sse / sst_e41)
        mae = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        # Sign Accuracy
        valid_sign = (preds != 0) & (e41_tr != 0)
        if np.sum(valid_sign) > 0:
            sign_acc = float(np.mean(np.sign(preds[valid_sign]) == np.sign(e41_tr[valid_sign])))
        else:
            sign_acc = 0.5

        # AUC
        if np.std(preds) > 1e-8:
            auc = float(roc_auc_score(binary_true, preds))
            spearman_rho, _ = stats.spearmanr(preds, e41_tr)
            pearson_r = float(np.corrcoef(preds, e41_tr)[0, 1])
        else:
            auc = 0.5
            spearman_rho = 0.0
            pearson_r = 0.0

        eval_rows.append({
            "model_decomposition": m_name,
            "sign_accuracy": sign_acc,
            "roc_auc": auc,
            "spearman_rho": float(spearman_rho),
            "pearson_r": pearson_r,
            "capital_r2_on_e41": r2_capital,
            "sse": sse,
            "delta_sse_vs_s41": sse - sst_e41,
            "mae": mae,
            "rmse": rmse
        })

    df_dir_mag = pd.DataFrame(eval_rows)
    out_csv = STAGE48_RESULTS_DIR / "stage48_direction_magnitude.csv"
    df_dir_mag.to_csv(out_csv, index=False)

    print(f"\n[OK] Direction vs Magnitude Decomposition saved to: {out_csv}")
    print(df_dir_mag[["model_decomposition", "sign_accuracy", "roc_auc", "pearson_r", "capital_r2_on_e41", "delta_sse_vs_s41"]].to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_direction_magnitude()
