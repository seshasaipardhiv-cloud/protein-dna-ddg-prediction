"""
Stage 49 - Step 05: Nested Meta-Model Architecture Comparison
Implements Section 7:
  Evaluates low-capacity meta-model families predicting complex-level amplitude targets (EB_Shrunk):
    1. Linear Ridge (alpha in [10, 50, 100, 500])
    2. ElasticNet (alpha in [0.05, 0.1, 0.5], l1_ratio=0.5)
    3. Shallow Decision Tree (max_depth=2, 3)
    4. Shallow Gradient Boosting (max_depth=2, n_estimators=20, lr=0.05)
    5. Quadratic Ridge (top structural features + pairwise interactions + Ridge)
    6. Monotonic Distance-Constrained Ridge
  Strictly 5-fold outer GroupKFold cross-validation on Development Pool.
Outputs:
  - results/stage49/stage49_nested_meta_models.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import STAGE49_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel

def run_nested_meta_models():
    print("=" * 80)
    print("STAGE 49 - STEP 05: NESTED META-MODEL ARCHITECTURE COMPARISON")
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

    meta_architectures = [
        {"name": "Ridge_alpha10", "family": "ridge", "alpha": 10.0},
        {"name": "Ridge_alpha50", "family": "ridge", "alpha": 50.0},
        {"name": "Ridge_alpha100", "family": "ridge", "alpha": 100.0},
        {"name": "Ridge_alpha500", "family": "ridge", "alpha": 500.0},
        {"name": "ElasticNet_a0.1_l0.5", "family": "elasticnet", "alpha": 0.1, "l1_ratio": 0.5},
        {"name": "ElasticNet_a0.5_l0.5", "family": "elasticnet", "alpha": 0.5, "l1_ratio": 0.5},
        {"name": "Shallow_Tree_depth2", "family": "tree", "max_depth": 2},
        {"name": "Shallow_Tree_depth3", "family": "tree", "max_depth": 3},
        {"name": "Shallow_GBM_n20_d2", "family": "gbm", "n_estimators": 20, "max_depth": 2, "learning_rate": 0.05},
        {"name": "Quadratic_Ridge_a100", "family": "quad_ridge", "alpha": 100.0},
        {"name": "Monotonic_Distance_Shrinkage", "family": "monotonic_distance"}
    ]

    meta_results = []

    for arch in meta_architectures:
        a_name = arch["name"]
        a_fam = arch["family"]
        print(f"\nEvaluating Meta-Model Architecture: {a_name}...")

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

            # Compute Model D EB_Shrunk targets for outer training complexes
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

            if a_fam == "ridge":
                reg = Ridge(alpha=arch["alpha"], random_state=42)
                reg.fit(X_tr_s, y_beta_tr)
                beta_pred_val = reg.predict(X_val_s)

            elif a_fam == "elasticnet":
                reg = ElasticNet(alpha=arch["alpha"], l1_ratio=arch["l1_ratio"], random_state=42, max_iter=2000)
                reg.fit(X_tr_s, y_beta_tr)
                beta_pred_val = reg.predict(X_val_s)

            elif a_fam == "tree":
                reg = DecisionTreeRegressor(max_depth=arch["max_depth"], min_samples_leaf=5, random_state=42)
                reg.fit(X_tr_s, y_beta_tr)
                beta_pred_val = reg.predict(X_val_s)

            elif a_fam == "gbm":
                reg = GradientBoostingRegressor(
                    n_estimators=arch["n_estimators"],
                    max_depth=arch["max_depth"],
                    learning_rate=arch["learning_rate"],
                    random_state=42
                )
                reg.fit(X_tr_s, y_beta_tr)
                beta_pred_val = reg.predict(X_val_s)

            elif a_fam == "quad_ridge":
                # Quadratic features on top 4 features: tot_contacts, mean_CN, mean_ON, mahal_dist
                X_tr_top = X_tr_s[:, [1, 5, 6, 9]]
                X_val_top = X_val_s[:, [1, 5, 6, 9]]
                # Add squares
                X_tr_q = np.hstack([X_tr_top, X_tr_top ** 2])
                X_val_q = np.hstack([X_val_top, X_val_top ** 2])
                reg = Ridge(alpha=arch["alpha"], random_state=42)
                reg.fit(X_tr_q, y_beta_tr)
                beta_pred_val = reg.predict(X_val_q)

            elif a_fam == "monotonic_distance":
                # Larger domain support distance -> smaller beta (shrink towards 0)
                # Feature 9 is mean_mahal_dist
                dist_tr = np.maximum(X_cmplx_tr[tr_cmplx_mask, 9], 0.0)
                dist_val = np.maximum(X_cmplx_tr[val_cmplx_mask, 9], 0.0)
                med_d = np.median(dist_tr) + 1e-8
                shrink_factors = np.exp(-dist_val / (1.5 * med_d))
                beta_pred_val = beta_global_in * shrink_factors

            # Clip predictions within reasonable range [0, 5.0] to prevent explosive extrapolation
            beta_pred_val = np.clip(beta_pred_val, 0.0, 5.0)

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

        print(f"  {a_name}: Outer OOF SSE = {overall_sse:.4f} (Delta: {delta_sse:+.4f}, r = {r_oof:.4f})")
        meta_results.append({
            "meta_architecture": a_name,
            "family": a_fam,
            "outer_oof_sse": overall_sse,
            "delta_sse_vs_s41": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_meta = pd.DataFrame(meta_results).sort_values("outer_oof_sse")
    out_csv = STAGE49_RESULTS_DIR / "stage49_nested_meta_models.csv"
    df_meta.to_csv(out_csv, index=False)

    print(f"\n[OK] Meta-Model Architecture Comparison saved to: {out_csv}")
    print(df_meta.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_nested_meta_models()
