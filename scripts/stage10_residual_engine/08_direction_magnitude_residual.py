"""
Stage 10 - Step 8: Direction + Magnitude Residual Decomposition
===============================================================
Per Section 12 of Stage 10 Mission:
  - Decomposes residual error into orthogonal direction and magnitude components:
      1. Direction model: s(x) = 2 * P(r > 0) - 1 in [-1, +1]
      2. Magnitude model: m(x) = E[|r| | x] >= 0
      3. Reconstructed residual: ε_hat = s(x) * m(x)
  - Evaluates across 5-Fold PDB GroupKFold.
  - Outputs:
      results/stage10/direction_magnitude_predictions_oof.parquet
      results/stage10/direction_magnitude_predictions_bench.parquet
      results/stage10/direction_magnitude_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 8: DIRECTION + MAGNITUDE RESIDUAL DECOMPOSITION")
    print("=" * 80)

    res_dir = "results/stage10"
    os.makedirs(res_dir, exist_ok=True)

    res_path = "results/stage10/residual_dataset.parquet"
    bm_pred_path = "results/stage9_latent_ddg/stage9_benchmark_predictions.parquet"
    tr_cf_path = "data/stage10/features/mutation_counterfactual_features_train.parquet"
    bm_cf_path = "data/stage10/features/mutation_counterfactual_features_bench.parquet"
    tr_bg_path = "data/stage10/features/interaction_budget_features_train.parquet"
    bm_bg_path = "data/stage10/features/interaction_budget_features_bench.parquet"

    df_res = pd.read_parquet(res_path)
    df_bm_preds = pd.read_parquet(bm_pred_path)
    df_tr_cf = pd.read_parquet(tr_cf_path)
    df_bm_cf = pd.read_parquet(bm_cf_path)
    df_tr_bg = pd.read_parquet(tr_bg_path)
    df_bm_bg = pd.read_parquet(bm_bg_path)

    y_res_tr = df_res['residual'].values
    y_sign_tr = (y_res_tr > 0).astype(int) # 1 if underestimating, 0 if overestimating
    y_abs_tr = np.abs(y_res_tr)
    folds = df_res['fold'].values
    n_tr = len(df_res)
    n_bm = len(df_bm_preds)

    # Feature representation
    cf_cols = [c for c in df_tr_cf.columns if c != 'mutation_id']
    bg_cols = [c for c in df_tr_bg.columns if c != 'mutation_id']

    X_tr_raw = np.hstack([df_tr_cf[cf_cols].values, df_tr_bg[bg_cols].values])
    X_bm_raw = np.hstack([df_bm_cf[cf_cols].values, df_bm_bg[bg_cols].values])

    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr_raw)
    X_bm_sc = sc.transform(X_bm_raw)

    oof_sign_prob = np.zeros(n_tr)
    oof_mag = np.zeros(n_tr)

    # 5-fold CV
    for f in range(5):
        val_idx = (folds == f)
        tr_idx = ~val_idx

        # Direction classifier
        clf = LogisticRegression(C=0.1, random_state=42, max_iter=200)
        clf.fit(X_tr_sc[tr_idx], y_sign_tr[tr_idx])
        oof_sign_prob[val_idx] = clf.predict_proba(X_tr_sc[val_idx])[:, 1]

        # Magnitude regressor
        reg = Ridge(alpha=100.0)
        reg.fit(X_tr_sc[tr_idx], y_abs_tr[tr_idx])
        oof_mag[val_idx] = np.maximum(0.1, reg.predict(X_tr_sc[val_idx]))

    # Full fit
    clf_full = LogisticRegression(C=0.1, random_state=42, max_iter=200)
    clf_full.fit(X_tr_sc, y_sign_tr)
    bm_sign_prob = clf_full.predict_proba(X_bm_sc)[:, 1]

    reg_full = Ridge(alpha=100.0)
    reg_full.fit(X_tr_sc, y_abs_tr)
    bm_mag = np.maximum(0.1, reg_full.predict(X_bm_sc))

    # Reconstruct residual: s(x) = 2*p - 1
    oof_soft_sign = 2.0 * oof_sign_prob - 1.0
    bm_soft_sign = 2.0 * bm_sign_prob - 1.0

    oof_recon_res = oof_soft_sign * oof_mag
    bm_recon_res = bm_soft_sign * bm_mag

    # Metrics
    sign_acc = float(accuracy_score(y_sign_tr, (oof_sign_prob >= 0.5).astype(int)))
    mag_mae = float(np.mean(np.abs(y_abs_tr - oof_mag)))
    r_recon = float(np.corrcoef(y_res_tr, oof_recon_res)[0, 1])

    print(f"Direction Classification OOF Accuracy: {sign_acc*100:.2f}% (Baseline Majority: {max(np.mean(y_sign_tr), 1-np.mean(y_sign_tr))*100:.2f}%)")
    print(f"Magnitude Prediction OOF MAE:          {mag_mae:.4f} kcal/mol (Mean |r|: {np.mean(y_abs_tr):.4f})")
    print(f"Reconstructed Residual OOF Pearson r:   {r_recon:.4f}")

    df_oof = pd.DataFrame({
        'mutation_id': df_res['mutation_id'],
        'oof_sign_prob': np.round(oof_sign_prob, 4),
        'oof_soft_sign': np.round(oof_soft_sign, 4),
        'oof_magnitude': np.round(oof_mag, 4),
        'pred_residual_dir_mag': np.round(oof_recon_res, 4)
    })
    df_bm = pd.DataFrame({
        'mutation_id': df_bm_preds['mutation_id'],
        'bm_sign_prob': np.round(bm_sign_prob, 4),
        'bm_soft_sign': np.round(bm_soft_sign, 4),
        'bm_magnitude': np.round(bm_mag, 4),
        'pred_residual_dir_mag': np.round(bm_recon_res, 4)
    })

    out_oof = os.path.join(res_dir, "direction_magnitude_predictions_oof.parquet")
    out_bm = os.path.join(res_dir, "direction_magnitude_predictions_bench.parquet")
    df_oof.to_parquet(out_oof, index=False)
    df_bm.to_parquet(out_bm, index=False)

    df_summary = pd.DataFrame([{
        'sign_accuracy': round(sign_acc, 4),
        'magnitude_mae': round(mag_mae, 4),
        'reconstructed_residual_r': round(r_recon, 4),
        'pred_std': round(float(np.std(oof_recon_res)), 4)
    }])
    df_summary.to_csv(os.path.join(res_dir, "direction_magnitude_summary.csv"), index=False)

    print(f"Saved direction/magnitude predictions to: {out_oof} and {out_bm}")
    print("=" * 80)

if __name__ == '__main__':
    main()
