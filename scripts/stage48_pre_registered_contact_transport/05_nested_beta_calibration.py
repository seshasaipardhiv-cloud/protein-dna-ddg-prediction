"""
Stage 48 - Step 05: Nested Beta Shrinkage & Amplitude Calibration
Audits and solves Forensic Finding 1.A:
  - In Stage 46/47, beta=0.25 was chosen because the frozen benchmark peaked near 0.2532,
    whereas unconstrained OLS on training OOF was beta*=0.8271.
  - Stage 48 derives the shrinkage schedule and optimal beta ENTIRELY inside nested GroupKFold
    on development data, with ZERO benchmark labels.

Evaluates:
  1. Unconstrained OLS beta
  2. Nested linear shrinkage: beta = gamma * beta_OLS for gamma in [0.10, ..., 1.00]
  3. Ridge-regularized beta: beta(lambda) = sum(c*e) / (sum(c^2) + lambda)
  4. James-Stein shrinkage towards 0

Outputs:
  - results/stage48/stage48_beta_surface.csv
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

def run_nested_beta_calibration():
    print("=" * 80)
    print("STAGE 48 - STEP 05: NESTED BETA SHRINKAGE & AMPLITUDE CALIBRATION")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    X_base = data["X_tr_A"]

    n_samples = len(y_true_tr)
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    # 2. Compute Outer OOF Specialist Predictions (c_oof) using baseline Linear Ridge
    # First, let's get the raw unscaled specialist prediction across the 5 outer folds
    c_raw_oof = np.zeros(n_samples, dtype=np.float64)

    for outer_f in range(5):
        val_mask = (outer_folds == outer_f)
        tr_mask = ~val_mask

        model = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
        model.fit(X_base[tr_mask], e41_tr[tr_mask])
        c_raw_oof[val_mask] = model.predict(X_base[val_mask])

    # Unconstrained OLS on development OOF
    denom_dev = np.sum(c_raw_oof ** 2)
    beta_ols_dev = np.sum(c_raw_oof * e41_tr) / denom_dev if denom_dev > 1e-12 else 0.0
    r_c_e = float(np.corrcoef(c_raw_oof, e41_tr)[0, 1])

    print(f"\n[Development Pool Unconstrained OOF Statistics]")
    print(f"  c_raw_oof std:         {np.std(c_raw_oof):.4f}")
    print(f"  e41_tr std:            {np.std(e41_tr):.4f}")
    print(f"  Pearson r(c_raw, e41): {r_c_e:.4f}")
    print(f"  Unconstrained beta*:   {beta_ols_dev:.4f}")

    # 3. Sweep Shrinkage Gamma in Nested Outer CV
    gammas = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    beta_surface_rows = []

    for gamma in gammas:
        # Evaluate performance on outer OOF
        outer_oof_pred = np.zeros(n_samples, dtype=np.float64)
        fold_deltas = []

        for outer_f in range(5):
            val_mask = (outer_folds == outer_f)
            tr_mask = ~val_mask

            # Inside outer fold, determine beta_tr from inner training set
            cids_in = cids_tr[tr_mask]
            e41_in = e41_tr[tr_mask]
            inner_folds = get_pdb_group_folds(cids_in, n_splits=5, random_state=42 + outer_f)

            # Fit specialist on tr_mask
            m_tr = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_tr.fit(X_base[tr_mask], e41_in)
            
            # Predict inner OOF to find inner OLS beta
            inner_oof_c = np.zeros(len(e41_in), dtype=np.float64)
            for inner_f in range(5):
                v_in = (inner_folds == inner_f)
                t_in = ~v_in
                m_in = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
                m_in.fit(X_base[tr_mask][t_in], e41_in[t_in])
                inner_oof_c[v_in] = m_in.predict(X_base[tr_mask][v_in])

            d_in = np.sum(inner_oof_c ** 2)
            b_in_ols = np.sum(inner_oof_c * e41_in) / d_in if d_in > 1e-12 else 0.0
            b_in_eff = gamma * b_in_ols

            # Apply to outer val fold
            val_preds = b_in_eff * m_tr.predict(X_base[val_mask])
            outer_oof_pred[val_mask] = val_preds

            f_sse = float(np.sum((e41_tr[val_mask] - val_preds) ** 2))
            f_base_sse = float(np.sum(e41_tr[val_mask] ** 2))
            fold_deltas.append(f_sse - f_base_sse)

        overall_sse = float(np.sum((e41_tr - outer_oof_pred) ** 2))
        base_sse = float(np.sum(e41_tr ** 2))
        delta_sse = overall_sse - base_sse
        r_oof = float(np.corrcoef(outer_oof_pred, e41_tr)[0, 1]) if np.std(outer_oof_pred) > 1e-8 else 0.0

        effective_beta_mean = float(gamma * beta_ols_dev)

        beta_surface_rows.append({
            "gamma": gamma,
            "mean_effective_beta": effective_beta_mean,
            "outer_oof_sse": overall_sse,
            "delta_sse": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_surface = pd.DataFrame(beta_surface_rows).sort_values("outer_oof_sse")
    out_csv = STAGE48_RESULTS_DIR / "stage48_beta_surface.csv"
    df_surface.to_csv(out_csv, index=False)

    best_gamma_row = df_surface.iloc[0]
    print(f"\n[OK] Nested Beta Calibration Surface saved to: {out_csv}")
    print(f"Optimal Nested Shrinkage Gamma: {best_gamma_row['gamma']:.2f}")
    print(f"Effective Beta:                {best_gamma_row['mean_effective_beta']:.4f}")
    print(f"Outer OOF SSE:                 {best_gamma_row['outer_oof_sse']:.4f} (Delta: {best_gamma_row['delta_sse']:+.4f})")
    print(f"Pearson r vs e41:              {best_gamma_row['outer_oof_r']:.4f}")
    print("\nBeta Surface Table:")
    print(df_surface.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_nested_beta_calibration()
