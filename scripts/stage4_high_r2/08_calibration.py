"""
Stage 4 - Step 8: Strict Validation-Only Calibration
=====================================================
Fits post-hoc calibration models exclusively on validation out-of-fold (OOF) predictions:
  1. Uncalibrated (identity baseline)
  2. Linear Calibration (OLS slope + intercept on OOF)
  3. Isotonic Calibration (monotonic piecewise constant on OOF)

Strict leakage check:
  - Zero benchmark targets used in fitting calibration parameters
  - Benchmark evaluated solely in forward inference

Outputs:
  results/stage4_high_r2/calibration_scorecard.csv
  results/stage4_high_r2/calibration_models.joblib
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 4 - STEP 8: POST-HOC CALIBRATION AUDIT")
    print("=" * 80)

    out_dir = "results/stage4_high_r2"
    oof_path = os.path.join(out_dir, "oof_predictions.parquet")
    bm_path = os.path.join(out_dir, "benchmark_predictions.parquet")

    if not os.path.exists(oof_path) or not os.path.exists(bm_path):
        print("Predictions files not found. Run 05_training_engine.py and 06_ensemble.py first.")
        sys.exit(1)

    df_oof = pd.read_parquet(oof_path)
    df_bm = pd.read_parquet(bm_path)

    y_train = df_oof['y_true'].values
    y_bench = df_bm['y_true'].values

    # Determine best model to calibrate (Phase 6 Full RF or Ensemble)
    target_col = 'pred_ensemble' if 'pred_ensemble' in df_oof.columns else 'pred_p6_rf'
    print(f"Target model for calibration evaluation: {target_col}")

    y_oof_raw = df_oof[target_col].values
    y_bm_raw = df_bm[target_col].values

    # 1. Uncalibrated
    m_uncal_val = compute_metrics(y_train, y_oof_raw)
    m_uncal_bm = compute_metrics(y_bench, y_bm_raw)
    print(f"Uncalibrated:   Val R²={m_uncal_val['R2']:.4f}, r={m_uncal_val['r']:.4f} | BM R²={m_uncal_bm['R2']:.4f}, r={m_uncal_bm['r']:.4f}, MAE={m_uncal_bm['mae']:.4f}")

    # 2. Linear Calibration on OOF ONLY
    lin_cal = LinearRegression()
    lin_cal.fit(y_oof_raw.reshape(-1, 1), y_train)
    slope = float(lin_cal.coef_[0])
    intercept = float(lin_cal.intercept_)
    print(f"Fitted Linear Calibration on OOF: slope={slope:.4f}, intercept={intercept:.4f}")

    y_oof_lin = lin_cal.predict(y_oof_raw.reshape(-1, 1))
    y_bm_lin = lin_cal.predict(y_bm_raw.reshape(-1, 1))

    m_lin_val = compute_metrics(y_train, y_oof_lin)
    m_lin_bm = compute_metrics(y_bench, y_bm_lin)
    print(f"Linear Calib:   Val R²={m_lin_val['R2']:.4f}, r={m_lin_val['r']:.4f} | BM R²={m_lin_bm['R2']:.4f}, r={m_lin_bm['r']:.4f}, MAE={m_lin_bm['mae']:.4f}")

    # 3. Isotonic Calibration on OOF ONLY
    iso_cal = IsotonicRegression(out_of_bounds='clip')
    iso_cal.fit(y_oof_raw, y_train)

    y_oof_iso = iso_cal.predict(y_oof_raw)
    y_bm_iso = iso_cal.predict(y_bm_raw)

    m_iso_val = compute_metrics(y_train, y_oof_iso)
    m_iso_bm = compute_metrics(y_bench, y_bm_iso)
    print(f"Isotonic Calib: Val R²={m_iso_val['R2']:.4f}, r={m_iso_val['r']:.4f} | BM R²={m_iso_bm['R2']:.4f}, r={m_iso_bm['r']:.4f}, MAE={m_iso_bm['mae']:.4f}")

    records = [
        {
            'calibration_method': 'Uncalibrated',
            'slope': 1.0, 'intercept': 0.0,
            'val_R2': m_uncal_val['R2'], 'val_r': m_uncal_val['r'], 'val_mae': m_uncal_val['mae'], 'val_rmse': m_uncal_val['rmse'],
            'bench_R2': m_uncal_bm['R2'], 'bench_r': m_uncal_bm['r'], 'bench_mae': m_uncal_bm['mae'], 'bench_rmse': m_uncal_bm['rmse']
        },
        {
            'calibration_method': 'Linear_OOF',
            'slope': slope, 'intercept': intercept,
            'val_R2': m_lin_val['R2'], 'val_r': m_lin_val['r'], 'val_mae': m_lin_val['mae'], 'val_rmse': m_lin_val['rmse'],
            'bench_R2': m_lin_bm['R2'], 'bench_r': m_lin_bm['r'], 'bench_mae': m_lin_bm['mae'], 'bench_rmse': m_lin_bm['rmse']
        },
        {
            'calibration_method': 'Isotonic_OOF',
            'slope': np.nan, 'intercept': np.nan,
            'val_R2': m_iso_val['R2'], 'val_r': m_iso_val['r'], 'val_mae': m_iso_val['mae'], 'val_rmse': m_iso_val['rmse'],
            'bench_R2': m_iso_bm['R2'], 'bench_r': m_iso_bm['r'], 'bench_mae': m_iso_bm['mae'], 'bench_rmse': m_iso_bm['rmse']
        }
    ]

    df_cal = pd.DataFrame(records)
    out_csv = os.path.join(out_dir, "calibration_scorecard.csv")
    df_cal.to_csv(out_csv, index=False)
    
    # Save calibration models
    joblib.dump({'linear': lin_cal, 'isotonic': iso_cal}, os.path.join(out_dir, "calibration_models.joblib"))
    print(f"\nCalibration scorecard saved to: {out_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
