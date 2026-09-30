"""
Stage 49 - Step 06: Bounded Amplitude Mapping Experiment
Implements Section 8:
  Evaluates bounded amplitude mappings:
    beta(x) = beta_max * tanh(z(x) / beta_max)  or  beta_max * sigma(z(x))
  Candidate amplitude ranges:
    [-0.25, 0.25], [-0.35, 0.35], [-0.50, 0.50], [-0.75, 0.75],
    [-1.00, 1.00], [-1.50, 1.50], [-2.00, 2.00], [-2.50, 2.50], Unbounded
  Strictly selected using 5-Fold Outer GroupKFold on Development Data.
Outputs:
  - results/stage49/stage49_bounded_amplitude.csv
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

def run_bounded_amplitude():
    print("=" * 80)
    print("STAGE 49 - STEP 06: BOUNDED AMPLITUDE MAPPING EXPERIMENT")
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

    # Bounds to test
    bound_configs = [
        {"name": "Bound_0.25", "beta_max": 0.25},
        {"name": "Bound_0.35", "beta_max": 0.35},
        {"name": "Bound_0.50", "beta_max": 0.50},
        {"name": "Bound_0.75", "beta_max": 0.75},
        {"name": "Bound_1.00", "beta_max": 1.00},
        {"name": "Bound_1.50", "beta_max": 1.50},
        {"name": "Bound_2.00", "beta_max": 2.00},
        {"name": "Bound_2.50", "beta_max": 2.50},
        {"name": "Unbounded",  "beta_max": None}
    ]

    bound_results = []

    for b_cfg in bound_configs:
        b_name = b_cfg["name"]
        beta_max = b_cfg["beta_max"]
        print(f"Evaluating Bound Configuration: {b_name}...")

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

            # Fit Ridge(alpha=500.0) meta-model
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_cmplx_tr[tr_cmplx_mask])
            X_val_s = scaler.transform(X_cmplx_tr[val_cmplx_mask])

            reg = Ridge(alpha=500.0, random_state=42)
            reg.fit(X_tr_s, y_beta_tr)
            z_pred_val = reg.predict(X_val_s)

            # Apply bounding function
            if beta_max is not None:
                # Smooth tanh bounding: beta(x) = beta_max * tanh(z(x) / beta_max)
                beta_pred_val = beta_max * np.tanh(z_pred_val / beta_max)
            else:
                beta_pred_val = z_pred_val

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

        bound_results.append({
            "bound_configuration": b_name,
            "beta_max": beta_max if beta_max is not None else -1.0,
            "outer_oof_sse": overall_sse,
            "delta_sse_vs_s41": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_bounds = pd.DataFrame(bound_results).sort_values("outer_oof_sse")
    out_csv = STAGE49_RESULTS_DIR / "stage49_bounded_amplitude.csv"
    df_bounds.to_csv(out_csv, index=False)

    print(f"\n[OK] Bounded Amplitude Mapping Summary saved to: {out_csv}")
    print(df_bounds.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_bounded_amplitude()
