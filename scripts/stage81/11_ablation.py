"""
Stage 81 - Script 11: Comprehensive Ablation & Candidate Model Comparison
Evaluates Candidates A through E on the locked development evaluation cohort:
  - Candidate A: Stage 76 Baseline
  - Candidate B: Stage 80 Latent-Target Model (Linear Huber)
  - Candidate C: Stage 81 Robust Huber Core Model
  - Candidate D: Stage 81 Uncertainty-Conditioned Model
  - Candidate E: Stage 81 Full Tail-Shrunk + Specialist-Routed Model
Reports full error percentiles (Median, 75th, 90th, 95th, 99th percentiles)
to verify reduction across the entire residual distribution.
Outputs:
  results/stage81/STAGE81_ABLATION.csv
  results/stage81/STAGE81_MODEL_COMPARISON.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 81 - Step 11: Comprehensive Ablation & Model Comparison ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Data
    df_oof_80 = pd.read_csv("results/stage80/STAGE80_OOF_PREDICTIONS.csv")
    df_oof_81 = pd.read_csv("results/stage81/STAGE81_OOF_PREDICTIONS.csv")
    df_routed = pd.read_csv("results/stage81/STAGE81_ROUTED_PREDICTIONS.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_med = pd.read_csv("results/stage81/STAGE81_CONDITIONAL_MEAN_MEDIAN.csv")
    df_shrunk = pd.read_csv("results/stage81/STAGE81_TAIL_SHRINKAGE.csv")
    
    # Filter to Locked Development Cohort (50 complexes, 295 mutations)
    df_dev_tail = df_tail[df_tail['split'] == 'development'].reset_index(drop=True)
    df_dev_med = df_med[df_med['split'] == 'development'].reset_index(drop=True)
    df_dev_shrunk = df_shrunk[df_shrunk['split'] == 'development'].reset_index(drop=True)
    df_dev_routed = df_routed[df_routed['split'] == 'development'].reset_index(drop=True)
    
    base_map = dict(zip(df_dev_tail['mutation_key'], df_dev_tail['y_baseline']))
    s80_bb_map = dict(zip(df_oof_80['mutation_key'], df_oof_80['predicted_ddg_backbone']))
    s80_full_map = dict(zip(df_oof_80['mutation_key'], df_oof_80['predicted_ddg_stage80']))
    med_core_map = dict(zip(df_dev_med['mutation_key'], df_dev_med['pred_median']))
    shrunk_map = dict(zip(df_dev_shrunk['mutation_key'], df_dev_shrunk['shrunk_tail_correction']))
    routed_map = dict(zip(df_dev_routed['mutation_key'], df_dev_routed['pred_routed_stage81']))
    s81_oof_map = dict(zip(df_oof_81['mutation_key'], df_oof_81['predicted_ddg_stage81']))
    
    locked_df = df_oof_80[df_oof_80['is_locked_dev'] == 1].copy().reset_index(drop=True)
    y_true = locked_df['target_model_d_hierarchical'].values
    sst_locked = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # Construct Candidate Predictions
    pred_cand_a = np.array([base_map.get(k, 0.0) for k in locked_df['mutation_key']])
    pred_cand_b = np.array([s80_bb_map.get(k, 0.0) for k in locked_df['mutation_key']])
    pred_cand_c = np.array([med_core_map.get(k, 0.0) for k in locked_df['mutation_key']])
    pred_cand_d = np.array([med_core_map.get(k, 0.0) + 0.5 * shrunk_map.get(k, 0.0) for k in locked_df['mutation_key']])
    pred_cand_e = np.array([routed_map.get(k, 0.0) for k in locked_df['mutation_key']])
    pred_s80_full = np.array([s80_full_map.get(k, 0.0) for k in locked_df['mutation_key']])
    
    candidates = [
        ("Candidate A: Stage 76 Baseline", pred_cand_a, "Baseline reference"),
        ("Candidate B: Stage 80 Linear Backbone", pred_cand_b, "Hierarchical latent target"),
        ("Candidate C: Stage 81 Robust Huber Core", pred_cand_c, "Robust median core (|e| < 2.0)"),
        ("Candidate D: Stage 81 Uncertainty-Shrunk Tail", pred_cand_d, "Core + adaptive shrunk tail"),
        ("Candidate E: Stage 81 Full Specialist-Routed", pred_cand_e, "Conservative error-based router"),
        ("Ablation: Stage 80 Full (Uncapped Tail)", pred_s80_full, "Stage 80 uncapped tail blowout")
    ]
    
    ablation_rows = []
    
    print("\n  " + "="*95)
    print("  STAGE 81 COMPREHENSIVE ABLATION ON LOCKED DEV COHORT (N=295 MUTATIONS, 50 COMPLEXES)")
    print("  " + "="*95)
    print(f"  {'Model Name':40s} | {'SSE':8s} | {'MAE':6s} | {'RMSE':6s} | {'MedianAE':8s} | {'P90_AE':6s} | {'P95_AE':6s}")
    print("  " + "-"*95)
    
    base_sse = float(np.sum((y_true - pred_cand_a) ** 2))
    base_mae = float(mean_absolute_error(y_true, pred_cand_a))
    base_rmse = float(np.sqrt(mean_squared_error(y_true, pred_cand_a)))
    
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
        
        print(f"  {name:40s} | {sse:8.2f} | {mae:6.4f} | {rmse:6.4f} | {med_ae:8.4f} | {p90_ae:6.4f} | {p95_ae:6.4f}")
        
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
    out_abl_csv = "results/stage81/STAGE81_ABLATION.csv"
    df_abl.to_csv(out_abl_csv, index=False)
    print(f"  Saved Ablation Table -> {out_abl_csv}")
    
    out_comp_csv = "results/stage81/STAGE81_MODEL_COMPARISON.csv"
    df_abl.to_csv(out_comp_csv, index=False)
    print(f"  Saved Model Comparison Table -> {out_comp_csv}")

if __name__ == "__main__":
    main()
