"""
006_regime_analysis.py
Stage 22 Script 006: Granular Regime Analysis, Specialist Win Table, and Router Interpretability

Section 13 & 14 Requirements:
- Regime-wise model win table: V0 vs G4 vs H5 vs Ensemble
- Average routing weights by biological regime (interpretable routing validation)
- Strata:
  * All
  * Direct DNA contact (dist <= 4.5A)
  * Near-interface (4.5A < dist <= 8.0A)
  * Distal (dist > 8.0A)
  * Delta charge != 0 vs Delta charge == 0
  * Small interface vs Medium interface vs Large interface
  * Large volume vs Small volume
  * Buried core vs Surface exposed
  * Conservative vs Non-conservative
- Outputs:
  * results/stage22/STAGE22_REGIME_ANALYSIS.csv
  * results/stage22/STAGE22_FAILURE_ANALYSIS.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage22"

def compute_stratum_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 3:
        return {'MAE': np.nan, 'Pearson_r': np.nan, 'Spearman_rho': np.nan}
    mae = float(mean_absolute_error(yt, yp))
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    return {'MAE': round(mae, 4), 'Pearson_r': round(float(pr), 4), 'Spearman_rho': round(float(sr), 4)}

def main():
    print("=" * 80)
    print("STAGE 22 - SCRIPT 006: REGIME ANALYSIS & ROUTER INTERPRETABILITY")
    print("=" * 80)

    regime_p = PROJECT_ROOT / "data" / "structural" / "stage22_regime_descriptors.parquet"
    oof_p = PROJECT_ROOT / "data" / "structural" / "stage22_specialist_oof_predictions.parquet"
    router_csv = RESULTS_DIR / "STAGE22_ROUTER_METRICS.csv"

    df_regime = pd.read_parquet(regime_p)
    df_oof = pd.read_parquet(oof_p)

    y_true = df_oof['target_deformation'].values
    v0_pred = df_oof['oof_fam_v0'].values
    g4_pred = df_oof['oof_fam_g4'].values
    h5_pred = df_oof['oof_fam_h5'].values

    # Ensemble: Equal / R3 router prediction on Family CV
    # Equal ensemble prediction
    ens_pred = (v0_pred + g4_pred + h5_pred) / 3.0

    # Also compute weights from R3 gradient boosting router
    from sklearn.ensemble import HistGradientBoostingClassifier
    feature_cols = [c for c in df_regime.columns if c.startswith('regime_')]
    X_regime = df_regime[feature_cols].values
    s_preds = np.column_stack([v0_pred, g4_pred, h5_pred])
    errs = np.abs(s_preds - y_true[:, None])
    winner = np.argmin(errs, axis=1)

    clf = HistGradientBoostingClassifier(max_iter=40, max_depth=2, l2_regularization=1.0, random_state=42)
    clf.fit(X_regime, winner)
    router_weights = clf.predict_proba(X_regime)
    if router_weights.shape[1] < 3:
        fw = np.zeros((len(X_regime), 3))
        for i, c in enumerate(clf.classes_):
            fw[:, c] = router_weights[:, i]
        router_weights = fw / np.maximum(np.sum(fw, axis=1, keepdims=True), 1e-6)

    # Define Strata
    strata = [
        ('All Pairs', np.ones(len(df_regime), dtype=bool)),
        ('Direct DNA Contact (dist<=4.5A)', df_regime['regime_is_direct_contact'] == 1.0),
        ('Near Interface (4.5A<dist<=8.0A)', df_regime['regime_is_near_interface'] == 1.0),
        ('Distal (dist>8.0A)', df_regime['regime_is_distal'] == 1.0),
        ('Delta Charge != 0', df_regime['regime_is_charge_change'] == 1.0),
        ('Delta Charge == 0', df_regime['regime_is_charge_change'] == 0.0),
        ('Large Volume Delta (|dV|>30A3)', df_regime['regime_is_large_volume'] == 1.0),
        ('Small Volume Delta (|dV|<=30A3)', df_regime['regime_is_large_volume'] == 0.0),
        ('Small Interface Contacts', df_regime['regime_is_interface_small'] == 1.0),
        ('Medium Interface Contacts', df_regime['regime_is_interface_medium'] == 1.0),
        ('Large Interface Contacts', df_regime['regime_is_interface_large'] == 1.0),
        ('Buried Core (depth>=3.0A)', df_regime['regime_is_buried'] == 1.0),
        ('Surface Exposed (exposure>=0.20)', df_regime['regime_is_exposed'] == 1.0),
        ('Conservative Mutation', df_regime['regime_is_conservative'] == 1.0),
        ('Non-Conservative Mutation', df_regime['regime_is_conservative'] == 0.0),
        ('Aromatic Change', df_regime['regime_is_aromatic_change'] == 1.0)
    ]

    regime_rows = []
    failure_rows = []

    print("\n" + "=" * 90)
    print(f"{'Regime Stratum':35s} | {'N':4s} | {'V0 MAE':7s} | {'G4 MAE':7s} | {'H5 MAE':7s} | {'Ens MAE':7s} | {'Winner':8s} | {'Router Weights [V0, G4, H5]'}")
    print("=" * 90)

    for name, mask in strata:
        n = int(mask.sum())
        if n < 5: continue
        yt_s = y_true[mask]
        v0_s = v0_pred[mask]
        g4_s = g4_pred[mask]
        h5_s = h5_pred[mask]
        ens_s = ens_pred[mask]
        w_s = router_weights[mask]

        m_v0 = compute_stratum_metrics(yt_s, v0_s)
        m_g4 = compute_stratum_metrics(yt_s, g4_s)
        m_h5 = compute_stratum_metrics(yt_s, h5_s)
        m_ens = compute_stratum_metrics(yt_s, ens_s)

        maes = {'V0': m_v0['MAE'], 'G4': m_g4['MAE'], 'H5': m_h5['MAE'], 'Ensemble': m_ens['MAE']}
        best_model = min(maes, key=maes.get)
        mean_w = np.mean(w_s, axis=0)

        row = {
            'regime_name': name,
            'sample_count': n,
            'V0_MAE': m_v0['MAE'],
            'G4_MAE': m_g4['MAE'],
            'H5_MAE': m_h5['MAE'],
            'Ensemble_MAE': m_ens['MAE'],
            'V0_Pearson': m_v0['Pearson_r'],
            'G4_Pearson': m_g4['Pearson_r'],
            'H5_Pearson': m_h5['Pearson_r'],
            'Ensemble_Pearson': m_ens['Pearson_r'],
            'best_model': best_model,
            'mean_weight_V0': round(float(mean_w[0]), 4),
            'mean_weight_G4': round(float(mean_w[1]), 4),
            'mean_weight_H5': round(float(mean_w[2]), 4)
        }
        regime_rows.append(row)
        print(f"{name:35s} | {n:4d} | {m_v0['MAE']:.4f}  | {m_g4['MAE']:.4f}  | {m_h5['MAE']:.4f}  | {m_ens['MAE']:.4f}  | {best_model:8s} | [{mean_w[0]:.2f}, {mean_w[1]:.2f}, {mean_w[2]:.2f}]")

        # Failure breakdown entry
        failure_rows.append({
            'stratum_name': name,
            'sample_count': n,
            'V0_MAE': m_v0['MAE'],
            'G4_MAE': m_g4['MAE'],
            'H5_MAE': m_h5['MAE'],
            'Ensemble_MAE': m_ens['MAE'],
            'Delta_MAE_Ens_minus_V0': round(m_ens['MAE'] - m_v0['MAE'], 4),
            'Delta_MAE_Ens_minus_G4': round(m_ens['MAE'] - m_g4['MAE'], 4),
            'best_model': best_model
        })

    df_reg_out = pd.DataFrame(regime_rows)
    df_fail_out = pd.DataFrame(failure_rows)

    out_reg_csv = RESULTS_DIR / "STAGE22_REGIME_ANALYSIS.csv"
    out_fail_csv = RESULTS_DIR / "STAGE22_FAILURE_ANALYSIS.csv"

    df_reg_out.to_csv(out_reg_csv, index=False)
    df_fail_out.to_csv(out_fail_csv, index=False)

    print(f"\n[SAVED] Saved regime win table to {out_reg_csv}")
    print(f"[SAVED] Saved failure mode analysis to {out_fail_csv}")

if __name__ == '__main__':
    main()
