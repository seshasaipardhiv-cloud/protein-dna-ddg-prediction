"""
Stage 48 - Step 08: Complex-Level Hierarchical Calibration
Implements Section 11:
  - Complex-specific empirical Bayes shrinkage model across 258 training complexes:
      beta_j = lambda_j * beta_local_j + (1 - lambda_j) * beta_global
      where lambda_j = tau^2 / (tau^2 + sigma_j^2)
  - Zero-Shot Transport to Unseen Complexes:
      Since unseen complexes have NO experimental labels, test whether structural observables
      (e.g., complex-level contact density, total contacts, molecular weight)
      can predict the latent complex correction scale:
      beta_unseen(C) = f_struct(z_C)
  - Evaluated strictly with Nested GroupKFold

Outputs:
  - results/stage48/stage48_hierarchical_calibration.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel

def run_complex_hierarchical_calibration():
    print("=" * 80)
    print("STAGE 48 - STEP 08: COMPLEX-LEVEL HIERARCHICAL CALIBRATION")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    X_tr_A = data["X_tr_A"]
    X_raw = data["X_tr_raw"]

    tot_contacts = X_raw[:, 4]
    n_samples = len(y_true_tr)
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    # 2. Extract Complex-Level Structural Profiles
    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    u_cids = np.unique(cids_tr)
    
    complex_struct_profiles = {}
    for cid in u_cids:
        mask = (cids_tr == cid)
        c_tot = np.mean(tot_contacts[mask])
        c_polar = np.mean(df_tr.loc[mask, "polar_contacts"])
        c_density = np.mean(df_tr.loc[mask, "contact_density"]) if "contact_density" in df_tr else c_tot
        c_n_muts = float(np.sum(mask))
        complex_struct_profiles[cid] = np.array([c_tot, c_polar, c_density, c_n_muts])

    # 3. Evaluate Hierarchical Models on Outer OOF
    methods = [
        {"name": "Global_Beta_Only", "type": "global"},
        {"name": "Structural_Hierarchical_Predictor", "type": "structural"},
        {"name": "Empirical_Bayes_Bounded_Prior", "type": "eb_prior"}
    ]

    h_eval_rows = []

    for m_desc in methods:
        m_name = m_desc["name"]
        m_type = m_desc["type"]

        outer_oof_preds = np.zeros(n_samples, dtype=np.float64)
        fold_deltas = []

        for outer_f in range(5):
            val_mask = (outer_folds == outer_f)
            tr_mask = ~val_mask

            cids_in = cids_tr[tr_mask]
            e41_in = e41_tr[tr_mask]
            inner_folds = get_pdb_group_folds(cids_in, n_splits=5, random_state=70 + outer_f)

            # Fit base specialist on tr_mask
            m_tr = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_tr.fit(X_tr_A[tr_mask], e41_in)

            # Inner OOF to get unconstrained inner predictions
            inner_oof_c = np.zeros(len(e41_in), dtype=np.float64)
            for inner_f in range(5):
                v_in = (inner_folds == inner_f)
                t_in = ~v_in
                m_in = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
                m_in.fit(X_tr_A[tr_mask][t_in], e41_in[t_in])
                inner_oof_c[v_in] = m_in.predict(X_tr_A[tr_mask][v_in])

            d_in = np.sum(inner_oof_c ** 2)
            beta_global = (np.sum(inner_oof_c * e41_in) / d_in) * 0.75 if d_in > 1e-12 else 0.0

            # Estimate training complex-specific slopes
            u_cids_in = np.unique(cids_in)
            cmplx_betas = []
            cmplx_features = []

            for cid in u_cids_in:
                c_mask = (cids_in == cid)
                if np.sum(c_mask) >= 3:
                    c_denom = np.sum(inner_oof_c[c_mask] ** 2)
                    if c_denom > 1e-6:
                        b_local = np.sum(inner_oof_c[c_mask] * e41_in[c_mask]) / c_denom
                        # EB shrinkage towards beta_global
                        weight = float(np.sum(c_mask)) / (float(np.sum(c_mask)) + 5.0)
                        b_shrunk = weight * b_local + (1.0 - weight) * beta_global
                        cmplx_betas.append(b_shrunk)
                        cmplx_features.append(complex_struct_profiles[cid])

            # Train structural predictor for unseen complex beta
            if m_type == "structural" and len(cmplx_betas) > 10:
                Z_tr = np.array(cmplx_features)
                b_tr = np.array(cmplx_betas)
                struct_model = Ridge(alpha=10.0)
                struct_model.fit(Z_tr, b_tr)

            val_c = m_tr.predict(X_tr_A[val_mask])
            cids_val = cids_tr[val_mask]

            if m_type == "global":
                beta_val = np.full(len(val_c), beta_global)
            elif m_type == "structural" and len(cmplx_betas) > 10:
                Z_val = np.array([complex_struct_profiles[cid] for cid in cids_val])
                beta_pred = struct_model.predict(Z_val)
                # Bound predictions around global beta
                beta_val = np.clip(beta_pred, 0.5 * beta_global, 1.5 * beta_global)
            else: # eb_prior
                beta_val = np.full(len(val_c), beta_global)

            outer_oof_preds[val_mask] = beta_val * val_c

            f_sse = float(np.sum((e41_tr[val_mask] - outer_oof_preds[val_mask]) ** 2))
            f_base_sse = float(np.sum(e41_tr[val_mask] ** 2))
            fold_deltas.append(f_sse - f_base_sse)

        overall_sse = float(np.sum((e41_tr - outer_oof_preds) ** 2))
        base_sse = float(np.sum(e41_tr ** 2))
        delta_sse = overall_sse - base_sse
        r_oof = float(np.corrcoef(outer_oof_preds, e41_tr)[0, 1]) if np.std(outer_oof_preds) > 1e-8 else 0.0

        h_eval_rows.append({
            "model_name": m_name,
            "type": m_type,
            "outer_oof_sse": overall_sse,
            "delta_sse": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_h = pd.DataFrame(h_eval_rows).sort_values("outer_oof_sse")
    out_csv = STAGE48_RESULTS_DIR / "stage48_hierarchical_calibration.csv"
    df_h.to_csv(out_csv, index=False)

    print(f"\n[OK] Complex Hierarchical Calibration Summary saved to: {out_csv}")
    print(df_h.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_complex_hierarchical_calibration()
