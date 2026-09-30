"""
Stage 48 - Step 07: Explicit Domain-Support Gating & Domain Shift Audit
Implements Section 10 & 19:
  - Explicit Target-Free Support Models:
      1. Mahalanobis Distance to Training Contact Distribution
      2. Contact Space Leverage (Hat Matrix Diagonals)
      3. k-NN Distance in Dimensionless Contact Space
  - Optimize Gating Function inside Inner GroupKFold
  - Full Training vs Benchmark Domain Shift Audit:
      Means, Standard Deviations, Cohen's d, KS Statistic, Wasserstein Distance

Outputs:
  - results/stage48/stage48_domain_shift.csv
  - results/stage48/stage48_domain_support_summary.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel

def compute_leverage(X_train: np.ndarray, X_test: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Computes leverage h_ii = x_i (X_tr^T X_tr + reg*I)^(-1) x_i^T"""
    d = X_train.shape[1]
    inv_gram = np.linalg.pinv(X_train.T @ X_train + reg * np.eye(d))
    h = np.sum((X_test @ inv_gram) * X_test, axis=1)
    return np.maximum(h, 0.0)

def compute_mahalanobis(X_train: np.ndarray, X_test: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Computes Mahalanobis distance from training centroid"""
    mu = np.mean(X_train, axis=0)
    cov = np.cov(X_train, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[cov]])
    inv_cov = np.linalg.pinv(cov + reg * np.eye(cov.shape[0]))
    diff = X_test - mu
    dist_sq = np.sum((diff @ inv_cov) * diff, axis=1)
    return np.sqrt(np.maximum(dist_sq, 0.0))

def run_domain_support():
    print("=" * 80)
    print("STAGE 48 - STEP 07: EXPLICIT DOMAIN-SUPPORT GATING & DOMAIN SHIFT AUDIT")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    X_tr_A = data["X_tr_A"]
    X_bm_A = data["X_bm_A"]
    names_A = data["names_A"]

    n_samples = len(y_true_tr)
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    # 2. Evaluate Domain Support Gating inside Nested GroupKFold
    support_methods = [
        {"name": "No_Gating_Baseline", "metric": "none"},
        {"name": "Mahalanobis_Exponential", "metric": "mahalanobis", "form": "exp", "tau": 1.0},
        {"name": "Mahalanobis_Sigmoidal", "metric": "mahalanobis", "form": "sigmoid", "tau": 1.5},
        {"name": "Leverage_Inverse", "metric": "leverage", "form": "inv", "tau": 1.0},
        {"name": "Leverage_Exponential", "metric": "leverage", "form": "exp", "tau": 2.0}
    ]

    support_eval_rows = []

    for sm in support_methods:
        s_name = sm["name"]
        metric = sm["metric"]

        outer_oof_preds = np.zeros(n_samples, dtype=np.float64)
        fold_deltas = []

        for outer_f in range(5):
            val_mask = (outer_folds == outer_f)
            tr_mask = ~val_mask

            cids_in = cids_tr[tr_mask]
            e41_in = e41_tr[tr_mask]
            inner_folds = get_pdb_group_folds(cids_in, n_splits=5, random_state=60 + outer_f)

            # Fit base specialist on tr_mask
            m_tr = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_tr.fit(X_tr_A[tr_mask], e41_in)

            # Inner OOF to get beta
            inner_oof_c = np.zeros(len(e41_in), dtype=np.float64)
            for inner_f in range(5):
                v_in = (inner_folds == inner_f)
                t_in = ~v_in
                m_in = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
                m_in.fit(X_tr_A[tr_mask][t_in], e41_in[t_in])
                inner_oof_c[v_in] = m_in.predict(X_tr_A[tr_mask][v_in])

            d_in = np.sum(inner_oof_c ** 2)
            beta_base = (np.sum(inner_oof_c * e41_in) / d_in) * 0.75 if d_in > 1e-12 else 0.0

            val_c = m_tr.predict(X_tr_A[val_mask])

            if metric == "none":
                G_val = np.ones(len(val_c))
            elif metric == "mahalanobis":
                d_val = compute_mahalanobis(X_tr_A[tr_mask], X_tr_A[val_mask])
                d_med = np.median(compute_mahalanobis(X_tr_A[tr_mask], X_tr_A[tr_mask])) + 1e-8
                if sm["form"] == "exp":
                    G_val = np.exp(-d_val / (sm["tau"] * d_med))
                else:
                    G_val = 1.0 / (1.0 + (d_val / (sm["tau"] * d_med)) ** 2)
            elif metric == "leverage":
                h_val = compute_leverage(X_tr_A[tr_mask], X_tr_A[val_mask])
                h_med = np.median(compute_leverage(X_tr_A[tr_mask], X_tr_A[tr_mask])) + 1e-8
                if sm["form"] == "exp":
                    G_val = np.exp(-h_val / (sm["tau"] * h_med))
                else:
                    G_val = 1.0 / (1.0 + (h_val / (sm["tau"] * h_med)))

            outer_oof_preds[val_mask] = beta_base * G_val * val_c

            f_sse = float(np.sum((e41_tr[val_mask] - outer_oof_preds[val_mask]) ** 2))
            f_base_sse = float(np.sum(e41_tr[val_mask] ** 2))
            fold_deltas.append(f_sse - f_base_sse)

        overall_sse = float(np.sum((e41_tr - outer_oof_preds) ** 2))
        base_sse = float(np.sum(e41_tr ** 2))
        delta_sse = overall_sse - base_sse
        r_oof = float(np.corrcoef(outer_oof_preds, e41_tr)[0, 1]) if np.std(outer_oof_preds) > 1e-8 else 0.0

        support_eval_rows.append({
            "support_method": s_name,
            "outer_oof_sse": overall_sse,
            "delta_sse": delta_sse,
            "outer_oof_r": r_oof,
            "mean_fold_delta_sse": float(np.mean(fold_deltas)),
            "std_fold_delta_sse": float(np.std(fold_deltas))
        })

    df_supp = pd.DataFrame(support_eval_rows).sort_values("outer_oof_sse")
    out_supp_csv = STAGE48_RESULTS_DIR / "stage48_domain_support_summary.csv"
    df_supp.to_csv(out_supp_csv, index=False)
    print(f"\n[OK] Domain Support Evaluation saved to: {out_supp_csv}")
    print(df_supp.to_string(index=False))

    # 3. Comprehensive Domain Shift Audit (Training vs Benchmark)
    print("\nAuditing Representation Shift (Training N=1180 vs Benchmark N=976)...")
    shift_rows = []
    for idx, f_name in enumerate(names_A):
        vals_tr = X_tr_A[:, idx]
        vals_bm = X_bm_A[:, idx]

        m_tr = float(np.mean(vals_tr))
        s_tr = float(np.std(vals_tr))
        m_bm = float(np.mean(vals_bm))
        s_bm = float(np.std(vals_bm))

        # Cohen's d
        pooled_std = np.sqrt(0.5 * (s_tr ** 2 + s_bm ** 2)) + 1e-8
        cohens_d = float((m_bm - m_tr) / pooled_std)

        # Kolmogorov-Smirnov test
        ks_stat, ks_pval = stats.ks_2samp(vals_tr, vals_bm)

        # Wasserstein distance
        w_dist = float(stats.wasserstein_distance(vals_tr, vals_bm))

        # Shift classification
        if abs(cohens_d) < 0.2:
            shift_class = "Negligible"
        elif abs(cohens_d) < 0.5:
            shift_class = "Mild"
        elif abs(cohens_d) < 0.8:
            shift_class = "Moderate"
        else:
            shift_class = "Severe"

        shift_rows.append({
            "feature": f_name,
            "train_mean": m_tr,
            "train_std": s_tr,
            "bench_mean": m_bm,
            "bench_std": s_bm,
            "cohens_d": cohens_d,
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pval),
            "wasserstein_distance": w_dist,
            "shift_classification": shift_class
        })

    # Multivariate Mahalanobis shift
    cov_tr = np.cov(X_tr_A, rowvar=False) + 1e-4 * np.eye(X_tr_A.shape[1])
    inv_cov_tr = np.linalg.pinv(cov_tr)
    diff_means = np.mean(X_bm_A, axis=0) - np.mean(X_tr_A, axis=0)
    multi_mahal = float(np.sqrt(diff_means @ inv_cov_tr @ diff_means))

    print(f"Multivariate Centroid Mahalanobis Shift: {multi_mahal:.4f}")

    df_shift = pd.DataFrame(shift_rows)
    out_shift_csv = STAGE48_RESULTS_DIR / "stage48_domain_shift.csv"
    df_shift.to_csv(out_shift_csv, index=False)
    print(f"\n[OK] Domain Shift Audit saved to: {out_shift_csv}")
    print(df_shift[["feature", "train_mean", "bench_mean", "cohens_d", "ks_statistic", "shift_classification"]].to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_domain_support()
