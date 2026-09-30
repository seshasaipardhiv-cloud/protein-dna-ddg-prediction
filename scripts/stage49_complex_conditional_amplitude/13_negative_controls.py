"""
Stage 49 - Step 13: Critical Negative-Control Experiments
Implements Section 11:
  Tests whether amplitude prediction is genuinely grounded in physical/structural descriptors:
    1. Genuine Complex Descriptors (x_complex)
    2. Randomized Gaussian Descriptors (mean/std-matched noise)
    3. Cross-Complex Shuffled Descriptors (broken complex linkage)
    4. Complex-ID-Only Encoding (random projection of complex identifiers)
  Must demonstrate that Genuine Descriptors strictly outperform all three negative controls
  in 5-Fold Outer GroupKFold Cross-Validation.
Outputs:
  - results/stage49/stage49_negative_controls.csv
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
from src.models.stage48.models import LowCapacityContactModel, Stage41Orthogonalizer

def run_negative_controls():
    print("=" * 80)
    print("STAGE 49 - STEP 13: CRITICAL NEGATIVE-CONTROL EXPERIMENTS")
    print("=" * 80)

    # 1. Load Data
    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    y_true_tr = data48["y_true_tr"]
    y_s41_tr = data48["y_s41_tr"]
    e41_tr = data48["e41_tr"]
    cids_tr = data48["cids_tr"]
    X_feat = data48["X_tr_A"][:, [0, 1, 2]]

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

    rng = np.random.RandomState(42)

    # Negative control feature matrices
    # 1. Genuine
    X_genuine = X_cmplx_tr
    # 2. Randomized Gaussian noise matching mean and variance
    mu = np.mean(X_cmplx_tr, axis=0)
    sigma = np.std(X_cmplx_tr, axis=0) + 1e-8
    X_random = rng.randn(*X_cmplx_tr.shape) * sigma + mu
    # 3. Shuffled descriptors across complexes
    perm_c = rng.permutation(n_complexes)
    X_shuffled = X_cmplx_tr[perm_c]
    # 4. Complex-ID-Only (random orthogonal projection of complex index)
    X_id_only = rng.randn(n_complexes, X_cmplx_tr.shape[1])

    controls = [
        {"name": "1_Genuine_Descriptors", "X": X_genuine, "is_control": False},
        {"name": "2_Randomized_Noise_Descriptors", "X": X_random, "is_control": True},
        {"name": "3_Cross_Complex_Shuffled", "X": X_shuffled, "is_control": True},
        {"name": "4_Complex_ID_Only_Encoding", "X": X_id_only, "is_control": True}
    ]

    control_results = []

    for ctrl in controls:
        c_name = ctrl["name"]
        X_mat = ctrl["X"]
        print(f"\nEvaluating: {c_name} across 5 Outer Folds...")

        outer_pred_corrections = np.zeros(n_samples, dtype=np.float64)
        fold_deltas = []

        for outer_f in range(5):
            val_cmplx_mask = (outer_cmplx_folds == outer_f)
            tr_cmplx_mask = ~val_cmplx_mask
            val_mut_mask = (outer_folds == outer_f)
            tr_mut_mask = ~val_mut_mask

            tr_cids = cids_cmplx[tr_cmplx_mask]
            val_cids = cids_cmplx[val_cmplx_mask]

            orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mut_mask, None], X_feat[tr_mut_mask])
            X_tr_res = orth.transform(y_s41_tr[tr_mut_mask, None], X_feat[tr_mut_mask])
            X_val_res = orth.transform(y_s41_tr[val_mut_mask, None], X_feat[val_mut_mask])

            m = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m.fit(X_tr_res, e41_tr[tr_mut_mask])
            c_tr = m.predict(X_tr_res)

            denom = np.sum(c_tr ** 2)
            b_glob = float(np.sum(c_tr * e41_tr[tr_mut_mask]) / denom) if denom > 1e-12 else 0.0

            y_beta_tr = []
            for cid in tr_cids:
                mask_cid = (cids_tr[tr_mut_mask] == cid)
                n_c = int(np.sum(mask_cid))
                e_c = e41_tr[tr_mut_mask][mask_cid]
                c_c = c_tr[mask_cid]
                c_sq = float(np.sum(c_c ** 2))
                ec = float(np.sum(e_c * c_c))

                b_local = ec / (c_sq + 0.5)
                w = float(n_c) / (float(n_c) + 3.0)
                b_eb = w * b_local + (1.0 - w) * b_glob
                y_beta_tr.append(b_eb)

            y_beta_tr = np.array(y_beta_tr, dtype=np.float64)

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_mat[tr_cmplx_mask])
            X_val_s = scaler.transform(X_mat[val_cmplx_mask])

            reg = Ridge(alpha=500.0, random_state=42)
            reg.fit(X_tr_s, y_beta_tr)
            b_preds = reg.predict(X_val_s)

            val_c = m.predict(X_val_res)
            pred_corr_val = np.zeros(len(val_c), dtype=np.float64)
            for idx, cid in enumerate(val_cids):
                sub_mask = (cids_tr[val_mut_mask] == cid)
                pred_corr_val[sub_mask] = b_preds[idx] * val_c[sub_mask]

            outer_pred_corrections[val_mut_mask] = pred_corr_val

            f_sse = float(np.sum((e41_tr[val_mut_mask] - pred_corr_val) ** 2))
            f_base_sse = float(np.sum(e41_tr[val_mut_mask] ** 2))
            fold_deltas.append(f_sse - f_base_sse)

        overall_sse = float(np.sum((e41_tr - outer_pred_corrections) ** 2))
        delta_sse = overall_sse - sst_base
        r_oof = float(np.corrcoef(outer_pred_corrections, e41_tr)[0, 1]) if np.std(outer_pred_corrections) > 1e-8 else 0.0

        control_results.append({
            "experiment": c_name,
            "is_negative_control": ctrl["is_control"],
            "outer_oof_sse": overall_sse,
            "delta_sse_vs_s41": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_ctrl = pd.DataFrame(control_results).sort_values("outer_oof_sse")
    out_csv = STAGE49_RESULTS_DIR / "stage49_negative_controls.csv"
    df_ctrl.to_csv(out_csv, index=False)

    print(f"\n[OK] Negative Controls Summary saved to: {out_csv}")
    print(df_ctrl.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_negative_controls()
