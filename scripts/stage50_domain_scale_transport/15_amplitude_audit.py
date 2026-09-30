"""
Stage 50 - Step 15: Critical Amplitude Sanity Check & Distribution Audit
Implements Section 16:
  - Audits effective amplitude beta_effective = Delta_y / c across every outer fold
  - Evaluates correction magnitudes |Delta_y|, percentiles, IQR, and severe correction rates
  - Strictly confirms whether amplitude scaling avoids silent over-expansion before benchmark evaluation
  - Outputs:
      * results/stage50/stage50_amplitude_distribution.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N

def run_amplitude_audit():
    print("=" * 80)
    print("STAGE 50 - STEP 15: CRITICAL AMPLITUDE AUDIT (PRE-BENCHMARK CHECK)")
    print("=" * 80)

    # 1. Load Outer OOF Predictions
    df_oof = pd.read_csv(STAGE50_RESULTS_DIR / "stage50_outer_oof.csv")
    corr_oof = df_oof["contact_correction"].values
    e41_oof = df_oof["residual_stage41"].values
    folds = df_oof["fold"].values

    # Load specialist raw predictions
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]]
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    from src.models.stage48.models import Stage41Orthogonalizer
    from sklearn.linear_model import Ridge

    weight_data = np.load(STAGE50_RESULTS_DIR / "stage50_density_ratios.npz", allow_pickle=True)
    w_tr = weight_data["weights_tr"].astype(np.float64)

    c_raw_oof = np.zeros(len(df_oof))
    for fold in range(5):
        val_m = (folds == fold)
        tr_m = ~val_m
        orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_m, None], X_tr_A[tr_m])
        X_tr_res = orth.transform(y_s41_tr[tr_m, None], X_tr_A[tr_m])
        X_val_res = orth.transform(y_s41_tr[val_m, None], X_tr_A[val_m])
        m = Ridge(alpha=100.0, random_state=42).fit(X_tr_res, e41_oof[tr_m], sample_weight=w_tr[tr_m])
        c_raw_oof[val_m] = m.predict(X_val_res)

    # Compute effective beta: beta_eff = Delta_y / c
    # Mask near-zero c to avoid division by zero
    nonzero_mask = (np.abs(c_raw_oof) > 1e-5)
    beta_eff = np.zeros_like(corr_oof)
    beta_eff[nonzero_mask] = corr_oof[nonzero_mask] / c_raw_oof[nonzero_mask]

    fold_records = []
    for fold in range(5):
        val_m = (folds == fold) & nonzero_mask
        b_f = beta_eff[val_m]
        corr_f = corr_oof[folds == fold]

        fold_records.append({
            "fold": fold,
            "n_samples": int(np.sum(folds == fold)),
            "median_beta_eff": float(np.median(b_f)),
            "mean_beta_eff": float(np.mean(b_f)),
            "std_beta_eff": float(np.std(b_f)),
            "iqr_beta_eff": float(np.percentile(b_f, 75) - np.percentile(b_f, 25)),
            "p05_beta_eff": float(np.percentile(b_f, 5)),
            "p95_beta_eff": float(np.percentile(b_f, 95)),
            "min_beta_eff": float(np.min(b_f)),
            "max_beta_eff": float(np.max(b_f)),
            "fraction_positive_beta": float(np.mean(b_f > 0)),
            "mean_abs_correction": float(np.mean(np.abs(corr_f))),
            "p95_abs_correction": float(np.percentile(np.abs(corr_f), 95)),
            "n_severe_gt_1": int(np.sum(np.abs(corr_f) > 1.0))
        })

    # Overall summary row
    b_all = beta_eff[nonzero_mask]
    fold_records.append({
        "fold": -1, # Overall
        "n_samples": len(df_oof),
        "median_beta_eff": float(np.median(b_all)),
        "mean_beta_eff": float(np.mean(b_all)),
        "std_beta_eff": float(np.std(b_all)),
        "iqr_beta_eff": float(np.percentile(b_all, 75) - np.percentile(b_all, 25)),
        "p05_beta_eff": float(np.percentile(b_all, 5)),
        "p95_beta_eff": float(np.percentile(b_all, 95)),
        "min_beta_eff": float(np.min(b_all)),
        "max_beta_eff": float(np.max(b_all)),
        "fraction_positive_beta": float(np.mean(b_all > 0)),
        "mean_abs_correction": float(np.mean(np.abs(corr_oof))),
        "p95_abs_correction": float(np.percentile(np.abs(corr_oof), 95)),
        "n_severe_gt_1": int(np.sum(np.abs(corr_oof) > 1.0))
    })

    df_amp = pd.DataFrame(fold_records)
    out_csv = STAGE50_RESULTS_DIR / "stage50_amplitude_distribution.csv"
    df_amp.to_csv(out_csv, index=False)

    print(f"\n[OK] Amplitude Distribution Audit saved to: {out_csv}")
    print("\nAmplitude Sanity Check Table:")
    print(df_amp[["fold", "n_samples", "median_beta_eff", "iqr_beta_eff", "p05_beta_eff", "p95_beta_eff", "mean_abs_correction", "n_severe_gt_1"]].to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_amplitude_audit()
