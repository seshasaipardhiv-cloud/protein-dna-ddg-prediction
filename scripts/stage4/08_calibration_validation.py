"""
Stage 4 - Step 8: Post-Hoc Calibration Validation
=================================================
Fits calibration models strictly on internal training OOF predictions:
1. Raw (Uncalibrated)
2. Linear Scaling: y_cal = a * y_pred + b
3. Isotonic Regression: non-parametric isotonic fit

Tests effect of calibration on R2, MAE, RMSE, Pearson r, and Spearman rho
across candidate models and ensemble schemes.

Saves:
- results/stage4/calibration_validation.csv
- results/stage4/calibration_parameters.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import compute_metrics

def main():
    print("=" * 75)
    print("STAGE 4 - STEP 8: POST-HOC CALIBRATION VALIDATION (INTERNAL OOF)")
    print("=" * 75)

    out_dir = "results/stage4"
    os.makedirs(out_dir, exist_ok=True)

    df_tr = pd.read_csv("data/expanded/expanded_train_pool.csv")
    df_oof = pd.read_csv("results/stage4/candidate_oof_predictions.csv")
    y_true = df_oof['y_true'].values
    groups = df_tr['pdb_id'].values

    # Also compute equal ensemble prediction from candidate OOF
    df_oof['pred_Equal_Ens'] = df_oof[['pred_C1', 'pred_C2', 'pred_C3', 'pred_C4']].mean(axis=1)

    models_to_test = {
        "C1 (Physics XGBoost)": df_oof['pred_C1'].values,
        "C2 (Corrected ESM + Physics XGBoost)": df_oof['pred_C2'].values,
        "C4 (Invariant + ESM Delta XGBoost)": df_oof['pred_C4'].values,
        "Ensemble (Equal C1-C4)": df_oof['pred_Equal_Ens'].values
    }

    calib_rows = []
    fitted_params = {}

    for mod_name, y_pred in models_to_test.items():
        print(f"\n>>> Analyzing Calibration for: {mod_name}")
        m_raw = compute_metrics(y_true, y_pred)
        print(f"  Raw:       r = {m_raw['Pearson_r']:.4f} | R² = {m_raw['R2']:.4f} | MAE = {m_raw['MAE']:.4f} | RMSE = {m_raw['RMSE']:.4f}")

        calib_rows.append({
            "Model": mod_name,
            "Calibration_Method": "None (Raw)",
            "Pearson_r": m_raw['Pearson_r'],
            "Spearman_rho": m_raw['Spearman_rho'],
            "R2": m_raw['R2'],
            "MAE": m_raw['MAE'],
            "RMSE": m_raw['RMSE'],
            "Slope_a": 1.0,
            "Intercept_b": 0.0
        })

        # 1. 5-Fold GroupKFold Linear Calibration (Leakage-free)
        gkf = GroupKFold(n_splits=5)
        pred_lin_cal = np.zeros(len(y_true))
        pred_iso_cal = np.zeros(len(y_true))

        for tr_idx, val_idx in gkf.split(y_pred, y_true, groups):
            # Linear
            lr = LinearRegression()
            lr.fit(y_pred[tr_idx].reshape(-1, 1), y_true[tr_idx])
            pred_lin_cal[val_idx] = lr.predict(y_pred[val_idx].reshape(-1, 1))

            # Isotonic
            iso = IsotonicRegression(out_of_bounds='clip')
            iso.fit(y_pred[tr_idx], y_true[tr_idx])
            pred_iso_cal[val_idx] = iso.predict(y_pred[val_idx])

        m_lin = compute_metrics(y_true, pred_lin_cal)
        m_iso = compute_metrics(y_true, pred_iso_cal)

        # Global fit for final deployment parameters
        lr_global = LinearRegression().fit(y_pred.reshape(-1, 1), y_true)
        a_slope = float(lr_global.coef_[0])
        b_intercept = float(lr_global.intercept_)

        fitted_params[mod_name] = {
            "linear_slope": round(a_slope, 4),
            "linear_intercept": round(b_intercept, 4),
            "raw_metrics": m_raw,
            "linear_calibrated_metrics": m_lin,
            "isotonic_calibrated_metrics": m_iso
        }

        print(f"  Linear:    r = {m_lin['Pearson_r']:.4f} | R² = {m_lin['R2']:.4f} | MAE = {m_lin['MAE']:.4f} | RMSE = {m_lin['RMSE']:.4f} (slope={a_slope:.3f}, int={b_intercept:.3f})")
        print(f"  Isotonic:  r = {m_iso['Pearson_r']:.4f} | R² = {m_iso['R2']:.4f} | MAE = {m_iso['MAE']:.4f} | RMSE = {m_iso['RMSE']:.4f}")

        calib_rows.append({
            "Model": mod_name,
            "Calibration_Method": "Linear Scaling (GroupKFold CV)",
            "Pearson_r": m_lin['Pearson_r'],
            "Spearman_rho": m_lin['Spearman_rho'],
            "R2": m_lin['R2'],
            "MAE": m_lin['MAE'],
            "RMSE": m_lin['RMSE'],
            "Slope_a": round(a_slope, 4),
            "Intercept_b": round(b_intercept, 4)
        })

        calib_rows.append({
            "Model": mod_name,
            "Calibration_Method": "Isotonic Regression (GroupKFold CV)",
            "Pearson_r": m_iso['Pearson_r'],
            "Spearman_rho": m_iso['Spearman_rho'],
            "R2": m_iso['R2'],
            "MAE": m_iso['MAE'],
            "RMSE": m_iso['RMSE'],
            "Slope_a": np.nan,
            "Intercept_b": np.nan
        })

    df_cal = pd.DataFrame(calib_rows)
    cal_csv = os.path.join(out_dir, "calibration_validation.csv")
    df_cal.to_csv(cal_csv, index=False)
    print(f"\n[SAVED] Calibration validation saved to: {cal_csv}")

    params_json = os.path.join(out_dir, "calibration_parameters.json")
    with open(params_json, 'w', encoding='utf-8') as f:
        json.dump(fitted_params, f, indent=2)
    print(f"[SAVED] Calibration parameters saved to: {params_json}")

if __name__ == "__main__":
    main()
