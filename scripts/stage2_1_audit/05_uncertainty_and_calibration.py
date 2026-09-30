"""
05_uncertainty_and_calibration.py
Performs uncertainty weighting analysis and prediction calibration audit:
  - Compares Unweighted vs Uncertainty-Weighted models (using experimental_uncertainty_weights.parquet)
  - Sensitivity analysis on the 212 high-conflict mutations (All samples vs Excluding high-conflict)
  - Evaluates calibration metrics:
      * Mean Signed Error (bias)
      * Calibration slope and intercept (y_true = slope * y_pred + intercept)
      * 95% empirical coverage probability
      * Prediction interval width
  - Generates:
      results/stage2_1/uncertainty_audit.csv
      results/stage2_1/calibration_report.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_uncertainty_and_calibration():
    print("=== [STAGE 2.1 - STEP 05] Auditing Uncertainty Weighting & Error Calibration ===")
    res_dir = "results/stage2_1"
    os.makedirs(res_dir, exist_ok=True)
    
    prot_mat = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    weights_df = pd.read_parquet("data/unified_2026/stage2/manifests/experimental_uncertainty_weights.parquet").set_index("mutation_id")
    
    train_prot = prot_mat[~prot_mat["is_benchmark"]].copy()
    bench_prot = prot_mat[prot_mat["is_benchmark"]].copy()
    
    train_prot["sample_weight"] = train_prot["mutation_id"].map(weights_df["sample_weight"]).fillna(1.0)
    train_prot["has_conflict"] = train_prot["mutation_id"].map(weights_df["has_measurement_conflict"]).fillna(False)
    
    y_train = train_prot["normalized_ddg_median"].values
    y_bench = bench_prot["normalized_ddg_median"].values
    weights_train = train_prot["sample_weight"].values
    
    num_cols_set = set(prot_mat.select_dtypes(include=[np.number]).columns)
    feat_cols = [c for c in prot_mat.columns if any(c.startswith(k) for k in ["esm_", "bio_", "topo_"]) and c in num_cols_set]
    
    X_tr_full = train_prot[feat_cols].fillna(0.0).values
    X_bm_full = bench_prot[feat_cols].fillna(0.0).values
    
    # -------------------------------------------------------------
    # 1. UNCERTAINTY WEIGHTING & CONFLICT AUDIT
    # -------------------------------------------------------------
    print("1. Running Uncertainty Weighting & High-Conflict Sensitivity...")
    
    sc = StandardScaler()
    X_tr_sc = sc.fit_transform(X_tr_full)
    X_bm_sc = sc.transform(X_bm_full)
    
    uncertainty_rows = []
    
    # Condition A: Unweighted (All 850 training mutations)
    m_unw = Ridge(alpha=10.0)
    m_unw.fit(X_tr_sc, y_train)
    p_unw = m_unw.predict(X_bm_sc)
    r_unw, _ = pearsonr(y_bench, p_unw)
    r2_unw = r2_score(y_bench, p_unw)
    mae_unw = mean_absolute_error(y_bench, p_unw)
    
    uncertainty_rows.append({
        "condition": "Unweighted_All_Samples",
        "model": "Ridge",
        "train_n": len(train_prot),
        "test_n": len(bench_prot),
        "benchmark_r": round(float(r_unw), 4),
        "benchmark_r2": round(float(r2_unw), 4),
        "benchmark_mae": round(float(mae_unw), 4),
        "notes": "Standard uniform weighting across all training mutations"
    })
    
    # Condition B: Uncertainty-Weighted (Weights based on 1 / (1 + std))
    m_wgt = Ridge(alpha=10.0)
    m_wgt.fit(X_tr_sc, y_train, sample_weight=weights_train)
    p_wgt = m_wgt.predict(X_bm_sc)
    r_wgt, _ = pearsonr(y_bench, p_wgt)
    r2_wgt = r2_score(y_bench, p_wgt)
    mae_wgt = mean_absolute_error(y_bench, p_wgt)
    
    uncertainty_rows.append({
        "condition": "Uncertainty_Weighted",
        "model": "Ridge",
        "train_n": len(train_prot),
        "test_n": len(bench_prot),
        "benchmark_r": round(float(r_wgt), 4),
        "benchmark_r2": round(float(r2_wgt), 4),
        "benchmark_mae": round(float(mae_wgt), 4),
        "notes": "Downweights high-conflict and high-variance observations"
    })
    
    # Condition C: Excluding High-Conflict Mutations entirely
    clean_mask = (~train_prot["has_conflict"]).values
    m_clean = Ridge(alpha=10.0)
    m_clean.fit(X_tr_sc[clean_mask], y_train[clean_mask])
    p_clean = m_clean.predict(X_bm_sc)
    r_clean, _ = pearsonr(y_bench, p_clean)
    r2_clean = r2_score(y_bench, p_clean)
    mae_clean = mean_absolute_error(y_bench, p_clean)
    
    uncertainty_rows.append({
        "condition": "Excluding_High_Conflict_Mutations",
        "model": "Ridge",
        "train_n": int(clean_mask.sum()),
        "test_n": len(bench_prot),
        "benchmark_r": round(float(r_clean), 4),
        "benchmark_r2": round(float(r2_clean), 4),
        "benchmark_mae": round(float(mae_clean), 4),
        "notes": "Removes 212 high-conflict mutations from training pool"
    })
    
    # Condition D: Random Forest Uncertainty-Weighted
    rf_unw = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1)
    rf_unw.fit(X_tr_sc, y_train)
    p_rf_unw = rf_unw.predict(X_bm_sc)
    r_rf_u, _ = pearsonr(y_bench, p_rf_unw)
    r2_rf_u = r2_score(y_bench, p_rf_unw)
    mae_rf_u = mean_absolute_error(y_bench, p_rf_unw)
    
    uncertainty_rows.append({
        "condition": "Unweighted_All_Samples",
        "model": "RandomForest",
        "train_n": len(train_prot),
        "test_n": len(bench_prot),
        "benchmark_r": round(float(r_rf_u), 4),
        "benchmark_r2": round(float(r2_rf_u), 4),
        "benchmark_mae": round(float(mae_rf_u), 4),
        "notes": "Uniform tree ensemble"
    })
    
    rf_wgt = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1)
    rf_wgt.fit(X_tr_sc, y_train, sample_weight=weights_train)
    p_rf_wgt = rf_wgt.predict(X_bm_sc)
    r_rf_w, _ = pearsonr(y_bench, p_rf_wgt)
    r2_rf_w = r2_score(y_bench, p_rf_wgt)
    mae_rf_w = mean_absolute_error(y_bench, p_rf_wgt)
    
    uncertainty_rows.append({
        "condition": "Uncertainty_Weighted",
        "model": "RandomForest",
        "train_n": len(train_prot),
        "test_n": len(bench_prot),
        "benchmark_r": round(float(r_rf_w), 4),
        "benchmark_r2": round(float(r2_rf_w), 4),
        "benchmark_mae": round(float(mae_rf_w), 4),
        "notes": "Uncertainty-weighted tree ensemble"
    })
    
    df_unc = pd.DataFrame(uncertainty_rows)
    out_unc = f"{res_dir}/uncertainty_audit.csv"
    df_unc.to_csv(out_unc, index=False)
    print(f"Saved uncertainty audit to {out_unc}")
    
    # -------------------------------------------------------------
    # 2. ERROR CALIBRATION AUDIT
    # -------------------------------------------------------------
    print("2. Running Error Calibration & Residual Audit...")
    models_to_calibrate = [
        ("Ridge_Biophysical", Ridge(alpha=10.0), [c for c in feat_cols if c.startswith("bio_")]),
        ("Ridge_Multimodal", Ridge(alpha=10.0), feat_cols),
        ("RandomForest_Multimodal", RandomForestRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1), feat_cols)
    ]
    
    cal_rows = []
    
    for mname, model, cols in models_to_calibrate:
        sc_m = StandardScaler()
        X_tr = sc_m.fit_transform(train_prot[cols].fillna(0.0).values)
        X_bm = sc_m.transform(bench_prot[cols].fillna(0.0).values)
        
        model.fit(X_tr, y_train)
        preds = model.predict(X_bm)
        
        residuals = preds - y_bench
        bias = float(np.mean(residuals))
        rmse = float(np.sqrt(np.mean(residuals**2)))
        mae = float(np.mean(np.abs(residuals)))
        
        # Fit calibration line: y_true = slope * y_pred + intercept
        lr = LinearRegression()
        lr.fit(preds.reshape(-1, 1), y_bench)
        cal_slope = float(lr.coef_[0])
        cal_intercept = float(lr.intercept_)
        
        # 95% prediction interval (approx +/- 1.96 * RMSE)
        pi_width = 2.0 * 1.96 * rmse
        in_interval = (y_bench >= (preds - 1.96 * rmse)) & (y_bench <= (preds + 1.96 * rmse))
        coverage_prob = float(np.mean(in_interval))
        
        cal_rows.append({
            "model": mname,
            "n_test": len(y_bench),
            "mean_signed_error_bias": round(bias, 4),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "calibration_slope": round(cal_slope, 4),
            "calibration_intercept": round(cal_intercept, 4),
            "ideal_slope": 1.0,
            "ideal_intercept": 0.0,
            "empirical_95_coverage": round(coverage_prob, 4),
            "mean_pi_width": round(pi_width, 4),
            "calibration_quality": "WELL_CALIBRATED" if abs(cal_slope - 1.0) < 0.35 and abs(bias) < 0.20 else "MODERATE_MISCALIBRATION"
        })
        
    df_cal = pd.DataFrame(cal_rows)
    out_cal = f"{res_dir}/calibration_report.csv"
    df_cal.to_csv(out_cal, index=False)
    print(f"Saved calibration report to {out_cal}\n")
    return df_unc, df_cal

if __name__ == "__main__":
    run_uncertainty_and_calibration()
