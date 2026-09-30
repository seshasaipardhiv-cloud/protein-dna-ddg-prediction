"""
Stage 49 - Step 12: Amplitude Transfer Curve & Stability Audit
Implements Section 12 & 16:
  - Diagnostic: beta_pred vs beta_observed across all 258 development complexes completely OOF
      * Pearson correlation
      * Spearman correlation
      * MAE
      * Calibration slope & intercept
      * Shrinkage calibration
  - Stability Requirement:
      * Foldwise beta_pred distributions (mean, median, SD, 5th, 95th, min/max, % positive, % > 0.5)
      * Fold-to-fold meta-model weight correlation
Outputs:
  - results/stage49/stage49_amplitude_calibration.csv
  - results/stage49/stage49_fold_stability.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import STAGE49_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel, Stage41Orthogonalizer

def run_amplitude_calibration():
    print("=" * 80)
    print("STAGE 49 - STEP 12: AMPLITUDE TRANSFER CURVE & STABILITY AUDIT")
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

    target_data = np.load(STAGE49_RESULTS_DIR / "stage49_complex_meta_targets.npz", allow_pickle=True)
    beta_observed_eb = target_data["beta_eb_shrunk"]

    n_complexes = len(cids_cmplx)
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)
    outer_cmplx_folds = np.zeros(n_complexes, dtype=int)
    for i, cid in enumerate(cids_cmplx):
        outer_cmplx_folds[i] = outer_folds[cids_tr == cid][0]

    # Compute Out-of-Fold beta predictions and store fold models
    oof_beta_preds = np.zeros(n_complexes, dtype=np.float64)
    fold_weights = []
    fold_stat_rows = []

    for outer_f in range(5):
        val_cmplx_mask = (outer_cmplx_folds == outer_f)
        tr_cmplx_mask = ~val_cmplx_mask
        val_mut_mask = (outer_folds == outer_f)
        tr_mut_mask = ~val_mut_mask

        tr_cids = cids_cmplx[tr_cmplx_mask]
        val_cids = cids_cmplx[val_cmplx_mask]

        # Specialist & EB targets
        orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mut_mask, None], X_feat[tr_mut_mask])
        X_tr_res = orth.transform(y_s41_tr[tr_mut_mask, None], X_feat[tr_mut_mask])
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
        X_tr_s = scaler.fit_transform(X_cmplx_tr[tr_cmplx_mask])
        X_val_s = scaler.transform(X_cmplx_tr[val_cmplx_mask])

        reg = Ridge(alpha=500.0, random_state=42)
        reg.fit(X_tr_s, y_beta_tr)
        b_preds = reg.predict(X_val_s)
        oof_beta_preds[val_cmplx_mask] = b_preds
        fold_weights.append(reg.coef_)

        fold_stat_rows.append({
            "outer_fold": outer_f,
            "n_complexes": int(np.sum(val_cmplx_mask)),
            "mean_beta": float(np.mean(b_preds)),
            "median_beta": float(np.median(b_preds)),
            "std_beta": float(np.std(b_preds)),
            "p05_beta": float(np.percentile(b_preds, 5)),
            "p95_beta": float(np.percentile(b_preds, 95)),
            "min_beta": float(np.min(b_preds)),
            "max_beta": float(np.max(b_preds)),
            "fraction_positive": float(np.mean(b_preds > 0.0)),
            "fraction_gt_0.5": float(np.mean(np.abs(b_preds) > 0.5))
        })

    # Fold-to-fold weight correlation
    fold_weights = np.array(fold_weights)
    weight_corr_matrix = np.corrcoef(fold_weights)
    triu_indices = np.triu_indices_from(weight_corr_matrix, k=1)
    mean_fold_weight_corr = float(np.mean(weight_corr_matrix[triu_indices]))
    print(f"Mean Fold-to-Fold Meta-Model Weight Correlation: {mean_fold_weight_corr:.4f}")

    # Amplitude Transfer Curve (beta_pred vs beta_observed)
    pearson_corr = float(np.corrcoef(oof_beta_preds, beta_observed_eb)[0, 1])
    spearman_corr, _ = stats.spearmanr(oof_beta_preds, beta_observed_eb)
    mae_beta = float(np.mean(np.abs(oof_beta_preds - beta_observed_eb)))
    rmse_beta = float(np.sqrt(np.mean((oof_beta_preds - beta_observed_eb) ** 2)))

    # Calibration slope & intercept (regress beta_observed on beta_pred)
    slope, intercept, r_val, p_val, std_err = stats.linregress(oof_beta_preds, beta_observed_eb)

    calib_summary = [{
        "metric": "Pearson_r(beta_pred, beta_obs)",
        "value": pearson_corr
    }, {
        "metric": "Spearman_rho(beta_pred, beta_obs)",
        "value": float(spearman_corr)
    }, {
        "metric": "MAE_beta",
        "value": mae_beta
    }, {
        "metric": "RMSE_beta",
        "value": rmse_beta
    }, {
        "metric": "Calibration_Slope",
        "value": float(slope)
    }, {
        "metric": "Calibration_Intercept",
        "value": float(intercept)
    }, {
        "metric": "Mean_Fold_Weight_Correlation",
        "value": mean_fold_weight_corr
    }]

    df_calib = pd.DataFrame(calib_summary)
    out_calib_csv = STAGE49_RESULTS_DIR / "stage49_amplitude_calibration.csv"
    df_calib.to_csv(out_calib_csv, index=False)

    df_stability = pd.DataFrame(fold_stat_rows)
    out_stab_csv = STAGE49_RESULTS_DIR / "stage49_fold_stability.csv"
    df_stability.to_csv(out_stab_csv, index=False)

    print(f"\n[OK] Amplitude Calibration saved to: {out_calib_csv}")
    print(f"[OK] Fold Stability Audit saved to: {out_stab_csv}")
    print("\nAmplitude Transfer Calibration Metrics:")
    print(df_calib.to_string(index=False))
    print("\nFoldwise Amplitude Distributions:")
    print(df_stability.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_amplitude_calibration()
