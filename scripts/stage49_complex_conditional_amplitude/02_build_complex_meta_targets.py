"""
Stage 49 - Step 02: Build Complex-Level Meta-Targets
Implements Section 3 & 6:
  - For each development complex j in {1, ..., 258}:
      * Calculates local contact residual amplitude targets:
          Model A: OLS local beta
          Model B: Ridge local beta (lambda = 0.5)
          Model C: Huber local beta
          Model D: Empirical-Bayes Hierarchical Shrunk beta
          Model E: Non-negative Sign-Constrained beta
  - Computes global shrinkage priors from development complexes only
  - Zero benchmark data used
Outputs:
  - results/stage49/stage49_complex_amplitudes.csv
  - results/stage49/stage49_complex_meta_targets.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import HuberRegressor

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import STAGE49_RESULTS_DIR
from src.models.stage48.models import LowCapacityContactModel

def run_build_complex_meta_targets():
    print("=" * 80)
    print("STAGE 49 - STEP 02: BUILD COMPLEX-LEVEL META-TARGETS")
    print("=" * 80)

    STAGE49_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Development Data
    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    y_true_tr = data48["y_true_tr"]
    y_s41_tr = data48["y_s41_tr"]
    e41_tr = data48["e41_tr"]
    cids_tr = data48["cids_tr"]
    X_tr_A = data48["X_tr_A"]

    u_cids = np.unique(cids_tr)
    n_complexes = len(u_cids)
    print(f"Loaded {len(y_true_tr)} mutations across {n_complexes} development complexes.")

    # 2. Fit Global Base Contact Specialist to get c_ij (unscaled contact signal)
    # Using Linear Ridge alpha=100.0 from Stage 48
    specialist_model = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0, random_state=42)
    specialist_model.fit(X_tr_A, e41_tr)
    c_tr = specialist_model.predict(X_tr_A)

    # Global unconstrained beta
    denom_glob = np.sum(c_tr ** 2)
    beta_global = float(np.sum(c_tr * e41_tr) / denom_glob) if denom_glob > 1e-12 else 0.0
    print(f"Global unconstrained beta_OLS on development pool: {beta_global:.4f}")

    # 3. Compute Local Complex-Level Amplitudes (Models A - E)
    complex_records = []
    complex_dict = {}

    for cid in u_cids:
        mask = (cids_tr == cid)
        n_j = int(np.sum(mask))
        e_j = e41_tr[mask]
        c_j = c_tr[mask]

        c_sq_sum = float(np.sum(c_j ** 2))
        ec_sum = float(np.sum(e_j * c_j))

        # Model A: OLS local beta
        if c_sq_sum > 1e-8:
            b_ols = ec_sum / c_sq_sum
        else:
            b_ols = beta_global

        # Model B: Ridge local beta (lambda = 0.5)
        b_ridge = ec_sum / (c_sq_sum + 0.5)

        # Model C: Huber robust local beta
        if n_j >= 3 and np.std(c_j) > 1e-6:
            try:
                hr = HuberRegressor(alpha=10.0, fit_intercept=False, max_iter=200)
                hr.fit(c_j[:, None], e_j)
                b_huber = float(hr.coef_[0])
            except Exception:
                b_huber = b_ridge
        else:
            b_huber = b_ridge

        # Model D: Empirical-Bayes Hierarchical Shrinkage
        # Weight lambda_j depends on sample size n_j and energy of c_j
        tau = 3.0 # prior strength (effective sample size)
        shrinkage_weight = float(n_j) / (float(n_j) + tau)
        b_shrunk = float(shrinkage_weight * b_ridge + (1.0 - shrinkage_weight) * beta_global)

        # Model E: Sign-constrained (non-negative)
        b_sign = float(np.maximum(0.0, b_shrunk))

        complex_records.append({
            "complex_id": cid,
            "n_mutations": n_j,
            "c_sq_sum": c_sq_sum,
            "beta_ols": float(b_ols),
            "beta_ridge": float(b_ridge),
            "beta_huber": float(b_huber),
            "beta_eb_shrunk": float(b_shrunk),
            "beta_sign_constrained": float(b_sign),
            "shrinkage_weight": float(shrinkage_weight)
        })

        complex_dict[cid] = {
            "n_mutations": n_j,
            "beta_ols": float(b_ols),
            "beta_ridge": float(b_ridge),
            "beta_huber": float(b_huber),
            "beta_eb_shrunk": float(b_shrunk),
            "beta_sign_constrained": float(b_sign)
        }

    df_amplitudes = pd.DataFrame(complex_records)
    out_csv = STAGE49_RESULTS_DIR / "stage49_complex_amplitudes.csv"
    df_amplitudes.to_csv(out_csv, index=False)

    # Save npz meta targets
    out_npz = STAGE49_RESULTS_DIR / "stage49_complex_meta_targets.npz"
    np.savez_compressed(
        out_npz,
        complex_ids=u_cids,
        n_mutations=df_amplitudes["n_mutations"].values,
        beta_ols=df_amplitudes["beta_ols"].values,
        beta_ridge=df_amplitudes["beta_ridge"].values,
        beta_huber=df_amplitudes["beta_huber"].values,
        beta_eb_shrunk=df_amplitudes["beta_eb_shrunk"].values,
        beta_sign_constrained=df_amplitudes["beta_sign_constrained"].values,
        beta_global=beta_global,
        c_tr_specialist=c_tr
    )

    print(f"\n[OK] Complex Meta-Targets successfully generated across {n_complexes} complexes.")
    print(f"Saved to: {out_csv} and {out_npz}")
    print("\nSummary Statistics of Complex-Level Amplitude Estimators:")
    print(df_amplitudes[["beta_ols", "beta_ridge", "beta_huber", "beta_eb_shrunk", "beta_sign_constrained"]].describe().T[["mean", "std", "min", "50%", "max"]].to_string())
    print("=" * 80)

if __name__ == "__main__":
    run_build_complex_meta_targets()
