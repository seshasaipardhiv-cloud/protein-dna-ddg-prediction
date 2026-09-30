"""
Stage 50 - Step 12: Outer 5-Fold GroupKFold Cross-Validation
Implements Section 14 (Level 2 outer validation):
  - Evaluates the winning pipeline Candidate I (DomainWeighted_Quantile_Combination):
      1. Orthogonalizes CN + ON + NP against y_stage41
      2. Fits Ridge(alpha=100.0) contact specialist with sample weights w(x)
      3. Predicts raw specialist signal c(x)
      4. Transforms |c| into training-domain empirical quantile q = F_train(|c|)
      5. Fits quadratic rank mapping s(q) = beta_1 * q + beta_2 * q^2 on training fold
      6. Applies c* = s(q) * sign(c) to held-out outer complexes
  - Generates:
      * results/stage50/stage50_outer_oof.csv
      * results/stage50/stage50_group_cv_summary.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, LinearRegression
from scipy.stats import rankdata

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N, compute_metrics
from src.models.stage48.models import Stage41Orthogonalizer

def run_outer_group_cv():
    print("=" * 80)
    print("STAGE 50 - STEP 12: OUTER 5-FOLD GROUPKFOLD EVALUATION")
    print("=" * 80)

    # 1. Load Data
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]]
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    y_true_tr = feat_data["y_true_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr = feat_data["cids_tr"]
    folds_tr = feat_data["folds_tr"]

    weight_data = np.load(STAGE50_RESULTS_DIR / "stage50_density_ratios.npz", allow_pickle=True)
    w_tr = weight_data["weights_tr"].astype(np.float64)

    oof_correction = np.zeros(len(e41_tr), dtype=np.float64)
    oof_y50 = np.zeros(len(e41_tr), dtype=np.float64)
    fold_summaries = []

    for fold in range(5):
        val_mask = (folds_tr == fold)
        tr_mask = ~val_mask

        X_f_tr, y_f_tr = X_tr_A[tr_mask], e41_tr[tr_mask]
        X_f_val, y_f_val = X_tr_A[val_mask], e41_tr[val_mask]
        y_s41_f_tr = y_s41_tr[tr_mask]
        y_s41_f_val = y_s41_tr[val_mask]
        w_f_tr = w_tr[tr_mask]

        # 1. Orthogonalizer
        orth = Stage41Orthogonalizer().fit(y_s41_f_tr[:, None], X_f_tr)
        X_f_tr_res = orth.transform(y_s41_f_tr[:, None], X_f_tr)
        X_f_val_res = orth.transform(y_s41_f_val[:, None], X_f_val)

        # 2. Weighted Specialist
        spec = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr, sample_weight=w_f_tr)
        c_tr = spec.predict(X_f_tr_res)
        c_val = spec.predict(X_f_val_res)

        # 3. Quantile Mapping
        abs_c_tr = np.abs(c_tr)
        sorted_abs = np.sort(abs_c_tr)
        q_tr = (rankdata(abs_c_tr) - 0.5) / len(abs_c_tr)
        q_val = np.searchsorted(sorted_abs, np.abs(c_val)) / len(sorted_abs)
        sign_tr = np.sign(c_tr)
        sign_val = np.sign(c_val)

        Z_tr = np.column_stack([sign_tr * q_tr, sign_tr * (q_tr ** 2)])
        Z_val = np.column_stack([sign_val * q_val, sign_val * (q_val ** 2)])

        reg = LinearRegression(fit_intercept=False).fit(Z_tr, y_f_tr, sample_weight=w_f_tr)
        corr_val = reg.predict(Z_val)

        oof_correction[val_mask] = corr_val
        oof_y50[val_mask] = y_s41_f_val + corr_val

        sse_s41_f = float(np.sum((y_true_tr[val_mask] - y_s41_f_val) ** 2))
        sse_s50_f = float(np.sum((y_true_tr[val_mask] - oof_y50[val_mask]) ** 2))
        delta_sse_f = sse_s50_f - sse_s41_f
        r_f = float(np.corrcoef(corr_val, y_f_val)[0, 1])

        fold_summaries.append({
            "fold": fold,
            "n_val": int(np.sum(val_mask)),
            "sse_stage41": sse_s41_f,
            "sse_stage50": sse_s50_f,
            "delta_sse": delta_sse_f,
            "corr_r": r_f,
            "coef_q": float(reg.coef_[0]),
            "coef_q2": float(reg.coef_[1])
        })

    # Overall Metrics on development set
    dev_sst = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))
    m41 = compute_metrics(y_true_tr, y_s41_tr, sst=dev_sst)
    m50 = compute_metrics(y_true_tr, oof_y50, sst=dev_sst)

    print("Outer 5-Fold GroupKFold Overall Performance on Development Pool:")
    print(f"  Stage 41 Baseline SSE: {m41['sse']:.4f}, Capital R2: {m41['r2']:.6f}, Pearson r: {m41['pearson_r']:.4f}")
    print(f"  Stage 50 Outer OOF SSE: {m50['sse']:.4f}, Capital R2: {m50['r2']:.6f}, Pearson r: {m50['pearson_r']:.4f}")
    print(f"  Delta SSE: {m50['sse'] - m41['sse']:+.4f}")
    print(f"  Delta R2:  {m50['r2'] - m41['r2']:+.6f}")

    df_folds = pd.DataFrame(fold_summaries)
    print("\nFold Breakdown:")
    print(df_folds[["fold", "n_val", "sse_stage41", "sse_stage50", "delta_sse", "corr_r"]].to_string(index=False))

    # Save OOF Predictions
    df_oof = pd.DataFrame({
        "mutation_id": np.arange(len(y_true_tr)),
        "complex_id": cids_tr,
        "fold": folds_tr,
        "y_true": y_true_tr,
        "y_stage41": y_s41_tr,
        "residual_stage41": e41_tr,
        "weight": w_tr,
        "contact_correction": oof_correction,
        "y_stage50_oof": oof_y50,
        "residual_stage50": y_true_tr - oof_y50
    })
    out_oof_csv = STAGE50_RESULTS_DIR / "stage50_outer_oof.csv"
    df_oof.to_csv(out_oof_csv, index=False)

    df_summary = pd.DataFrame([
        {"metric": "SSE", "stage41": m41["sse"], "stage50_oof": m50["sse"], "delta": m50["sse"] - m41["sse"]},
        {"metric": "Capital_R2", "stage41": m41["r2"], "stage50_oof": m50["r2"], "delta": m50["r2"] - m41["r2"]},
        {"metric": "MAE", "stage41": m41["mae"], "stage50_oof": m50["mae"], "delta": m50["mae"] - m41["mae"]},
        {"metric": "RMSE", "stage41": m41["rmse"], "stage50_oof": m50["rmse"], "delta": m50["rmse"] - m41["rmse"]},
        {"metric": "Pearson_r", "stage41": m41["pearson_r"], "stage50_oof": m50["pearson_r"], "delta": m50["pearson_r"] - m41["pearson_r"]}
    ])
    out_sum_csv = STAGE50_RESULTS_DIR / "stage50_group_cv_summary.csv"
    df_summary.to_csv(out_sum_csv, index=False)

    print(f"\n[OK] Outer OOF predictions saved to: {out_oof_csv}")
    print(f"[OK] Group CV summary saved to: {out_sum_csv}")
    print("=" * 80)

if __name__ == "__main__":
    run_outer_group_cv()
