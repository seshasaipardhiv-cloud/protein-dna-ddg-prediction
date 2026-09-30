"""
Stage 49 - Step 07: Predict Amplitude Shrinkage Rather Than Beta
Implements Section 9:
  Evaluates the constrained shrinkage formulation:
    beta(x) = beta_global * g(x), where g(x) in [0, 1]
  Learns only the relative shrinkage factor g(x) to prevent uncontrolled extrapolation.
  Compares on Nested 5-Fold GroupKFold:
    1. Global Constant Beta: beta(x) = beta_global
    2. Directly Predicted Beta: beta(x) = f(x_complex)
    3. Global Beta x Predicted Shrinkage: beta(x) = beta_global * g(x)
Outputs:
  - results/stage49/stage49_shrinkage_model.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import STAGE49_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel

def run_shrinkage_model():
    print("=" * 80)
    print("STAGE 49 - STEP 07: PREDICT AMPLITUDE SHRINKAGE RATHER THAN BETA")
    print("=" * 80)

    # 1. Load Data
    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    y_true_tr = data48["y_true_tr"]
    e41_tr = data48["e41_tr"]
    cids_tr = data48["cids_tr"]
    X_tr_A = data48["X_tr_A"]

    desc_data = np.load(STAGE49_RESULTS_DIR / "stage49_complex_descriptors.npz", allow_pickle=True)
    X_cmplx_tr = desc_data["X_cmplx_tr"]
    cids_cmplx = desc_data["cids_cmplx_tr"]

    n_samples = len(y_true_tr)
    u_cids = np.unique(cids_tr)
    n_complexes = len(u_cids)

    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)
    outer_cmplx_folds = np.zeros(n_complexes, dtype=int)
    for i, cid in enumerate(cids_cmplx):
        outer_cmplx_folds[i] = outer_folds[cids_tr == cid][0]

    sst_base = float(np.sum(e41_tr ** 2))

    shrinkage_experiments = [
        {"name": "1_Global_Constant_Beta", "mode": "global_only"},
        {"name": "2_Direct_Predicted_Beta", "mode": "direct_beta"},
        {"name": "3_Predicted_Shrinkage_Factor", "mode": "shrinkage_factor"}
    ]

    exp_results = []

    for exp in shrinkage_experiments:
        e_name = exp["name"]
        e_mode = exp["mode"]
        print(f"\nEvaluating: {e_name} across 5 Outer Folds...")

        outer_pred_corrections = np.zeros(n_samples, dtype=np.float64)
        fold_deltas = []

        for outer_f in range(5):
            val_cmplx_mask = (outer_cmplx_folds == outer_f)
            tr_cmplx_mask = ~val_cmplx_mask
            val_mut_mask = (outer_folds == outer_f)
            tr_mut_mask = ~val_mut_mask

            tr_cids = cids_cmplx[tr_cmplx_mask]
            val_cids = cids_cmplx[val_cmplx_mask]

            # Fit base contact specialist on outer training fold
            m_tr = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_tr.fit(X_tr_A[tr_mut_mask], e41_tr[tr_mut_mask])
            c_in = m_tr.predict(X_tr_A[tr_mut_mask])

            denom_in = np.sum(c_in ** 2)
            beta_global_in = float(np.sum(c_in * e41_tr[tr_mut_mask]) / denom_in) if denom_in > 1e-12 else 0.0

            # Target: EB Shrunk
            y_beta_tr = []
            for cid in tr_cids:
                mask_cid = (cids_tr[tr_mut_mask] == cid)
                n_c = int(np.sum(mask_cid))
                e_c = e41_tr[tr_mut_mask][mask_cid]
                c_c = c_in[mask_cid]
                c_sq = float(np.sum(c_c ** 2))
                ec = float(np.sum(e_c * c_c))

                b_local = ec / (c_sq + 0.5)
                w = float(n_c) / (float(n_c) + 3.0)
                b_eb = w * b_local + (1.0 - w) * beta_global_in
                y_beta_tr.append(b_eb)

            y_beta_tr = np.array(y_beta_tr, dtype=np.float64)

            # Fit Meta-Model
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_cmplx_tr[tr_cmplx_mask])
            X_val_s = scaler.transform(X_cmplx_tr[val_cmplx_mask])

            if e_mode == "global_only":
                beta_pred_val = np.full(len(val_cids), beta_global_in)

            elif e_mode == "direct_beta":
                reg = Ridge(alpha=500.0, random_state=42)
                reg.fit(X_tr_s, y_beta_tr)
                beta_pred_val = reg.predict(X_val_s)

            elif e_mode == "shrinkage_factor":
                # Relative shrinkage target: g_j = clip(beta_j / beta_global, 0.0, 1.0)
                g_tr = np.clip(y_beta_tr / (beta_global_in + 1e-8), 0.0, 1.0)
                reg = Ridge(alpha=500.0, random_state=42)
                reg.fit(X_tr_s, g_tr)
                g_pred_val = np.clip(reg.predict(X_val_s), 0.0, 1.0)
                beta_pred_val = beta_global_in * g_pred_val

            # Apply to outer held-out complex mutations
            val_c = m_tr.predict(X_tr_A[val_mut_mask])
            pred_corr_val = np.zeros(len(val_c), dtype=np.float64)
            for idx, cid in enumerate(val_cids):
                sub_mask = (cids_tr[val_mut_mask] == cid)
                pred_corr_val[sub_mask] = beta_pred_val[idx] * val_c[sub_mask]

            outer_pred_corrections[val_mut_mask] = pred_corr_val

            f_sse = float(np.sum((e41_tr[val_mut_mask] - pred_corr_val) ** 2))
            f_base_sse = float(np.sum(e41_tr[val_mut_mask] ** 2))
            fold_deltas.append(f_sse - f_base_sse)

        overall_sse = float(np.sum((e41_tr - outer_pred_corrections) ** 2))
        delta_sse = overall_sse - sst_base
        r_oof = float(np.corrcoef(outer_pred_corrections, e41_tr)[0, 1]) if np.std(outer_pred_corrections) > 1e-8 else 0.0

        print(f"  {e_name}: Outer OOF SSE = {overall_sse:.4f} (Delta: {delta_sse:+.4f}, r = {r_oof:.4f})")
        exp_results.append({
            "experiment": e_name,
            "mode": e_mode,
            "outer_oof_sse": overall_sse,
            "delta_sse_vs_s41": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_exp = pd.DataFrame(exp_results).sort_values("outer_oof_sse")
    out_csv = STAGE49_RESULTS_DIR / "stage49_shrinkage_model.csv"
    df_exp.to_csv(out_csv, index=False)

    print(f"\n[OK] Shrinkage Model Comparison saved to: {out_csv}")
    print(df_exp.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_shrinkage_model()
