"""
Stage 49 - Step 04: Nested Amplitude Estimators Comparison
Implements Section 6:
  Compares local complex amplitude targets (Models A - E):
    Model A: OLS local beta
    Model B: Ridge local beta (lambda = 0.5)
    Model C: Huber robust local beta
    Model D: Empirical-Bayes / Shrunk local beta
    Model E: Non-negative Sign-Constrained beta
  Evaluated strictly via Nested GroupKFold cross-validation on Development Pool.
Outputs:
  - results/stage49/stage49_nested_amplitude_estimators.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import STAGE49_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel

def run_nested_amplitude_estimators():
    print("=" * 80)
    print("STAGE 49 - STEP 04: NESTED AMPLITUDE ESTIMATORS COMPARISON")
    print("=" * 80)

    # 1. Load Data
    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    y_true_tr = data48["y_true_tr"]
    y_s41_tr = data48["y_s41_tr"]
    e41_tr = data48["e41_tr"]
    cids_tr = data48["cids_tr"]
    X_tr_A = data48["X_tr_A"]

    desc_data = np.load(STAGE49_RESULTS_DIR / "stage49_complex_descriptors.npz", allow_pickle=True)
    X_cmplx_tr = desc_data["X_cmplx_tr"]
    cids_cmplx = desc_data["cids_cmplx_tr"]

    n_samples = len(y_true_tr)
    u_cids = np.unique(cids_tr)
    n_complexes = len(u_cids)

    # Base contact specialist predictions across folds
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)
    outer_cmplx_folds = np.zeros(n_complexes, dtype=int)
    for i, cid in enumerate(cids_cmplx):
        outer_cmplx_folds[i] = outer_folds[cids_tr == cid][0]

    # Pre-compute fold-wise contact specialist predictions
    c_specialist_oof = np.zeros(n_samples, dtype=np.float64)
    for outer_f in range(5):
        val_mask = (outer_folds == outer_f)
        tr_mask = ~val_mask
        m = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
        m.fit(X_tr_A[tr_mask], e41_tr[tr_mask])
        c_specialist_oof[val_mask] = m.predict(X_tr_A[val_mask])

    sst_base = float(np.sum(e41_tr ** 2))
    estimators = ["Model_A_OLS", "Model_B_Ridge", "Model_C_Huber", "Model_D_EB_Shrunk", "Model_E_Sign_Constrained"]

    estimator_results = []

    for est_name in estimators:
        print(f"\nEvaluating Local Amplitude Estimator: {est_name} across 5 Outer Folds...")
        outer_pred_corrections = np.zeros(n_samples, dtype=np.float64)
        fold_deltas = []

        for outer_f in range(5):
            val_cmplx_mask = (outer_cmplx_folds == outer_f)
            tr_cmplx_mask = ~val_cmplx_mask
            val_mut_mask = (outer_folds == outer_f)
            tr_mut_mask = ~val_mut_mask

            tr_cids = cids_cmplx[tr_cmplx_mask]
            val_cids = cids_cmplx[val_cmplx_mask]

            # Fit contact specialist on outer training fold
            m_tr = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_tr.fit(X_tr_A[tr_mut_mask], e41_tr[tr_mut_mask])
            c_in = m_tr.predict(X_tr_A[tr_mut_mask])

            denom_in = np.sum(c_in ** 2)
            beta_global_in = float(np.sum(c_in * e41_tr[tr_mut_mask]) / denom_in) if denom_in > 1e-12 else 0.0

            # Compute local training complex amplitudes
            y_beta_tr = []
            for cid in tr_cids:
                mask_cid = (cids_tr[tr_mut_mask] == cid)
                n_c = int(np.sum(mask_cid))
                e_c = e41_tr[tr_mut_mask][mask_cid]
                c_c = c_in[mask_cid]
                c_sq = float(np.sum(c_c ** 2))
                ec = float(np.sum(e_c * c_c))

                if est_name == "Model_A_OLS":
                    b = ec / (c_sq + 1e-8) if c_sq > 1e-8 else beta_global_in
                elif est_name == "Model_B_Ridge":
                    b = ec / (c_sq + 0.5)
                elif est_name == "Model_C_Huber":
                    if n_c >= 3 and np.std(c_c) > 1e-6:
                        try:
                            hr = HuberRegressor(alpha=10.0, fit_intercept=False, max_iter=200)
                            hr.fit(c_c[:, None], e_c)
                            b = float(hr.coef_[0])
                        except Exception:
                            b = ec / (c_sq + 0.5)
                    else:
                        b = ec / (c_sq + 0.5)
                elif est_name == "Model_D_EB_Shrunk":
                    b_local = ec / (c_sq + 0.5)
                    w = float(n_c) / (float(n_c) + 3.0)
                    b = w * b_local + (1.0 - w) * beta_global_in
                elif est_name == "Model_E_Sign_Constrained":
                    b_local = ec / (c_sq + 0.5)
                    w = float(n_c) / (float(n_c) + 3.0)
                    b = float(np.maximum(0.0, w * b_local + (1.0 - w) * beta_global_in))

                y_beta_tr.append(b)

            y_beta_tr = np.array(y_beta_tr, dtype=np.float64)

            # Fit meta-model f(x_complex) -> beta
            # Robust scaling of descriptors
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_cmplx_tr[tr_cmplx_mask])
            X_val_scaled = scaler.transform(X_cmplx_tr[val_cmplx_mask])

            meta_reg = Ridge(alpha=100.0)
            meta_reg.fit(X_tr_scaled, y_beta_tr)
            beta_pred_val = meta_reg.predict(X_val_scaled)

            # Apply to held-out outer validation complex mutations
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

        print(f"  {est_name}: Outer OOF SSE = {overall_sse:.4f} (Delta: {delta_sse:+.4f}, r = {r_oof:.4f})")
        estimator_results.append({
            "amplitude_estimator": est_name,
            "outer_oof_sse": overall_sse,
            "delta_sse_vs_s41": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_est = pd.DataFrame(estimator_results).sort_values("outer_oof_sse")
    out_csv = STAGE49_RESULTS_DIR / "stage49_nested_amplitude_estimators.csv"
    df_est.to_csv(out_csv, index=False)

    print(f"\n[OK] Amplitude Estimator Comparison saved to: {out_csv}")
    print(df_est.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_nested_amplitude_estimators()
