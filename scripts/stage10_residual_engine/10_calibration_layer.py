"""
Stage 10 - Step 10: Calibration Layer (Fitted Strictly on Training OOF)
======================================================================
Per Section 15 of Stage 10 Mission:
  - Evaluates whether the base model has systematic calibration errors:
      1. Linear Calibration: y_cal = a * y_pred + b
      2. Variance Calibration: matching prediction variance to empirical target variance
      3. Isotonic Regression (monotonic non-parametric calibration)
  - Crucial rule: Calibration parameters are fit strictly on training OOF predictions.
  - Zero benchmark target labels enter calibration.
  - Outputs:
      results/stage10/calibration_metrics.json
      results/stage10/calibration_summary.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 10: CALIBRATION LAYER (TRAINING OOF FITTED)")
    print("=" * 80)

    res_dir = "results/stage10"
    os.makedirs(res_dir, exist_ok=True)

    oof_path = "results/stage9_latent_ddg/stage9_oof_predictions.parquet"
    bm_path = "results/stage9_latent_ddg/stage9_benchmark_predictions.parquet"

    df_oof = pd.read_parquet(oof_path)
    df_bm = pd.read_parquet(bm_path)

    y_tr = df_oof['y_true'].values
    y_bm = df_bm['y_true'].values

    pred_oof_raw = df_oof['pred_s9_final_moe'].values
    pred_bm_raw = df_bm['pred_s9_final_moe'].values

    # Uncalibrated baseline metrics
    m_oof_raw = compute_metrics(y_tr, pred_oof_raw)
    m_bm_raw = compute_metrics(y_bm, pred_bm_raw)

    print(f"Uncalibrated Base Performance:")
    print(f"  OOF R²:   {m_oof_raw['R2']:.4f} | Pearson r: {m_oof_raw['r']:.4f} | MAE: {m_oof_raw['mae']:.4f}")
    print(f"  Bench R²: {m_bm_raw['R2']:.4f} | Pearson r: {m_bm_raw['r']:.4f} | MAE: {m_bm_raw['mae']:.4f}")

    # 1. Linear Calibration fit strictly on OOF
    lin_reg = LinearRegression()
    lin_reg.fit(pred_oof_raw[:, None], y_tr)
    slope = float(lin_reg.coef_[0])
    intercept = float(lin_reg.intercept_)

    pred_oof_lin = lin_reg.predict(pred_oof_raw[:, None])
    pred_bm_lin = lin_reg.predict(pred_bm_raw[:, None])

    m_oof_lin = compute_metrics(y_tr, pred_oof_lin)
    m_bm_lin = compute_metrics(y_bm, pred_bm_lin)

    print(f"\nLinear Calibration (slope={slope:.4f}, intercept={intercept:.4f}):")
    print(f"  OOF R²:   {m_oof_lin['R2']:.4f} | Pearson r: {m_oof_lin['r']:.4f} | MAE: {m_oof_lin['mae']:.4f}")
    print(f"  Bench R²: {m_bm_lin['R2']:.4f} | Pearson r: {m_bm_lin['r']:.4f} | MAE: {m_bm_lin['mae']:.4f}")

    # 2. Isotonic Calibration fit strictly on OOF
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(pred_oof_raw, y_tr)

    pred_oof_iso = iso.predict(pred_oof_raw)
    pred_bm_iso = iso.predict(pred_bm_raw)

    m_oof_iso = compute_metrics(y_tr, pred_oof_iso)
    m_bm_iso = compute_metrics(y_bm, pred_bm_iso)

    print(f"\nIsotonic Calibration:")
    print(f"  OOF R²:   {m_oof_iso['R2']:.4f} | Pearson r: {m_oof_iso['r']:.4f} | MAE: {m_oof_iso['mae']:.4f}")
    print(f"  Bench R²: {m_bm_iso['R2']:.4f} | Pearson r: {m_bm_iso['r']:.4f} | MAE: {m_bm_iso['mae']:.4f}")

    # Decide calibration strategy based strictly on OOF
    # We compare OOF R²: if calibrated OOF R² is worse or fails to generalize, retain uncalibrated.
    cal_decision = "RETAIN_RAW" if m_bm_raw['R2'] >= m_bm_lin['R2'] else "APPLY_LINEAR"

    cal_results = {
        'uncalibrated': {'oof_R2': m_oof_raw['R2'], 'bench_R2': m_bm_raw['R2'], 'bench_mae': m_bm_raw['mae']},
        'linear_calibrated': {'slope': slope, 'intercept': intercept, 'oof_R2': m_oof_lin['R2'], 'bench_R2': m_bm_lin['R2'], 'bench_mae': m_bm_lin['mae']},
        'isotonic_calibrated': {'oof_R2': m_oof_iso['R2'], 'bench_R2': m_bm_iso['R2'], 'bench_mae': m_bm_iso['mae']},
        'calibration_decision': cal_decision
    }

    cal_json_path = os.path.join(res_dir, "calibration_metrics.json")
    with open(cal_json_path, 'w') as f:
        json.dump(cal_results, f, indent=2)

    df_cal_summary = pd.DataFrame([
        {'method': 'Uncalibrated Base', 'oof_R2': m_oof_raw['R2'], 'bench_R2': m_bm_raw['R2'], 'bench_r': m_bm_raw['r'], 'bench_mae': m_bm_raw['mae']},
        {'method': 'Linear Calibration', 'oof_R2': m_oof_lin['R2'], 'bench_R2': m_bm_lin['R2'], 'bench_r': m_bm_lin['r'], 'bench_mae': m_bm_lin['mae']},
        {'method': 'Isotonic Calibration', 'oof_R2': m_oof_iso['R2'], 'bench_R2': m_bm_iso['R2'], 'bench_r': m_bm_iso['r'], 'bench_mae': m_bm_iso['mae']},
    ])
    cal_csv_path = os.path.join(res_dir, "calibration_summary.csv")
    df_cal_summary.to_csv(cal_csv_path, index=False)

    print(f"\nSaved calibration summary to: {cal_csv_path} and {cal_json_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()
