"""
Stage 82 - Script 12: Comprehensive Ablation Table & Error Percentiles
Evaluates incremental ablation steps on the locked development evaluation cohort (50 complexes, 295 mutations):
  - Step 1: Stage 76 Baseline
  - Step 2: Error Risk Identification (Selective Top-K Gating)
  - Step 3: Expected SSE-Gain Gated Correction
  - Step 4: Ridge Residual Boosting
  - Step 5: Gradient Boosting Residual Boosting
  - Step 6: Full Stage 82 Optimal SSE Ensemble
Reports complete error percentiles (Median, P75, P90, P95, P99) to verify error reduction across the distribution.
Outputs:
  results/stage82/STAGE82_ABLATION.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 82 - Step 12: Comprehensive Ablation & Error Percentiles ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_oof = pd.read_csv("results/stage82/STAGE82_OOF_PREDICTIONS.csv")
    df_sel = pd.read_csv("results/stage82/STAGE82_SELECTIVE_CORRECTIONS.csv")
    df_front = pd.read_csv("results/stage82/STAGE82_MODEL_FRONTIER.csv")
    
    locked_mask = (df_oof['is_locked_dev'] == 1)
    df_locked = df_oof[locked_mask].copy().reset_index(drop=True)
    
    y_true = df_locked['y_target'].values
    sst_locked = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    pred_base = df_locked['pred_stage76'].values
    pred_sel = df_locked['pred_selective_gain'].values
    pred_ridge = df_locked['pred_ridge_booster'].values
    pred_gb = df_locked['pred_gb_booster'].values
    
    # Optimal Ensemble from Script 10: w = [0.0, 0.4080, 0.5484, 0.0437]
    pred_ens = 0.4080 * pred_ridge + 0.5484 * pred_gb + 0.0437 * pred_sel
    
    candidates = [
        ("Stage 76 Baseline", pred_base, "Baseline model reference"),
        ("+ Expected-Gain Selective Gating", pred_sel, "Intervenes only where E[Gain | X] > 0.05"),
        ("+ Ridge Residual Boosting", pred_ridge, "Direct squared-loss Ridge residual booster"),
        ("+ Gradient Boosting Residual Boosting", pred_gb, "Nonlinear shallow tree residual booster"),
        ("Full Stage 82 Optimal SSE Ensemble", pred_ens, "Constrained convex SSE-optimal ensemble")
    ]
    
    base_sse = float(np.sum((y_true - pred_base) ** 2))
    base_mae = float(mean_absolute_error(y_true, pred_base))
    base_rmse = float(np.sqrt(mean_squared_error(y_true, pred_base)))
    
    ablation_rows = []
    
    print("\n  " + "="*95)
    print("  STAGE 82 REQUIRED ABLATION TABLE (LOCKED DEV COHORT, N=295 MUTATIONS, 50 COMPLEXES)")
    print("  " + "="*95)
    print(f"  {'Ablation Model':40s} | {'SSE':8s} | {'Delta SSE':10s} | {'MAE':6s} | {'RMSE':6s} | {'MedianAE':8s} | {'P90_AE':6s}")
    print("  " + "-"*95)
    
    for name, pred, desc in candidates:
        abs_err = np.abs(y_true - pred)
        sse = float(np.sum((y_true - pred) ** 2))
        mae = float(np.mean(abs_err))
        rmse = float(np.sqrt(mean_squared_error(y_true, pred)))
        r2 = float(1.0 - sse / sst_locked)
        med_ae = float(np.median(abs_err))
        p75_ae = float(np.percentile(abs_err, 75))
        p90_ae = float(np.percentile(abs_err, 90))
        p95_ae = float(np.percentile(abs_err, 95))
        p99_ae = float(np.percentile(abs_err, 99))
        
        delta_sse = sse - base_sse
        delta_mae = mae - base_mae
        delta_rmse = rmse - base_rmse
        
        print(f"  {name:40s} | {sse:8.2f} | {delta_sse:+10.2f} | {mae:6.4f} | {rmse:6.4f} | {med_ae:8.4f} | {p90_ae:6.4f}")
        
        ablation_rows.append({
            "model_name": name,
            "description": desc,
            "fixed_dev_sse": sse,
            "delta_sse_vs_baseline": delta_sse,
            "fixed_dev_mae": mae,
            "delta_mae_vs_baseline": delta_mae,
            "fixed_dev_rmse": rmse,
            "delta_rmse_vs_baseline": delta_rmse,
            "dev_r2": r2,
            "median_abs_error": med_ae,
            "p75_abs_error": p75_ae,
            "p90_abs_error": p90_ae,
            "p95_abs_error": p95_ae,
            "p99_abs_error": p99_ae
        })
        
    print("  " + "="*95 + "\n")
    
    df_abl = pd.DataFrame(ablation_rows)
    out_csv = "results/stage82/STAGE82_ABLATION.csv"
    df_abl.to_csv(out_csv, index=False)
    print(f"  Saved Ablation Table -> {out_csv}")

if __name__ == "__main__":
    main()
