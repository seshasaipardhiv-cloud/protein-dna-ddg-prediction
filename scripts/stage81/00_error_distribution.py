"""
Stage 81 - Script 00: Error Distribution Mapping & Residual Diagnostics
Analyzes residual distributions across 7 error bins (from |e| < 0.25 to |e| >= 3.0)
using ONLY non-benchmark development OOF predictions.
Compares Stage 76-like baseline, Stage 80 backbone, and Stage 80 full model.
Outputs:
  results/stage81/STAGE81_ERROR_DISTRIBUTION.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def compute_bin_metrics(model_name, y_true, y_pred, subset_name):
    e = y_true - y_pred
    abs_e = np.abs(e)
    n_total = len(e)
    total_sse = float(np.sum(e ** 2))
    
    bins = [
        ("Bin A: |e| < 0.25", abs_e < 0.25),
        ("Bin B: 0.25 <= |e| < 0.5", (abs_e >= 0.25) & (abs_e < 0.5)),
        ("Bin C: 0.5 <= |e| < 1.0", (abs_e >= 0.5) & (abs_e < 1.0)),
        ("Bin D: 1.0 <= |e| < 1.5", (abs_e >= 1.0) & (abs_e < 1.5)),
        ("Bin E: 1.5 <= |e| < 2.0", (abs_e >= 1.5) & (abs_e < 2.0)),
        ("Bin F: 2.0 <= |e| < 3.0", (abs_e >= 2.0) & (abs_e < 3.0)),
        ("Bin G: |e| >= 3.0", abs_e >= 3.0)
    ]
    
    rows = []
    for b_name, mask in bins:
        count = int(mask.sum())
        if count > 0:
            e_bin = e[mask]
            sse_bin = float(np.sum(e_bin ** 2))
            mae_contrib = float(np.sum(np.abs(e_bin)) / n_total)
            rmse_contrib = float(np.sqrt(sse_bin / n_total))
            mean_res = float(np.mean(e_bin))
            std_res = float(np.std(e_bin))
            pct_sse = float(sse_bin / total_sse * 100.0)
        else:
            sse_bin = 0.0
            mae_contrib = 0.0
            rmse_contrib = 0.0
            mean_res = 0.0
            std_res = 0.0
            pct_sse = 0.0
            
        rows.append({
            "model_name": model_name,
            "evaluation_subset": subset_name,
            "error_bin": b_name,
            "mutation_count": count,
            "pct_total_mutations": float(count / n_total * 100.0),
            "bin_sse": sse_bin,
            "pct_total_sse": pct_sse,
            "mae_contribution": mae_contrib,
            "rmse_contribution": rmse_contrib,
            "mean_residual": mean_res,
            "residual_std": std_res,
            "signed_bias": mean_res
        })
    return rows

def main():
    print("=== Stage 81 - Step 00: Complete Error Distribution Mapping ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load OOF Predictions from Stage 80
    df_oof = pd.read_csv("results/stage80/STAGE80_OOF_PREDICTIONS.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    
    # Get Stage 76 baseline prediction
    df_dev_tail = df_tail[df_tail['split'] == 'development'].reset_index(drop=True)
    base_dict = dict(zip(df_dev_tail['mutation_key'], df_dev_tail['y_baseline']))
    df_oof['predicted_ddg_stage76_baseline'] = df_oof['mutation_key'].map(base_dict)
    
    # Analyze on both:
    # 1. Locked Dev Cohort (50 complexes, 295 mutations)
    # 2. Entire Development Universe (2,146 mutations)
    all_rows = []
    
    for subset_label, mask in [
        ("Locked_Dev_50_Complexes", df_oof['is_locked_dev'] == 1),
        ("Full_Dev_Universe_2146_Muts", df_oof['mutation_key'].notnull())
    ]:
        sub_df = df_oof[mask].copy().reset_index(drop=True)
        y_true = sub_df['target_model_d_hierarchical'].values
        
        # Model 1: Stage 76 Baseline
        y_s76 = sub_df['predicted_ddg_stage76_baseline'].fillna(0.0).values
        all_rows.extend(compute_bin_metrics("Stage_76_Baseline", y_true, y_s76, subset_label))
        
        # Model 2: Stage 80 Backbone (without tail adjustment)
        y_s80_backbone = sub_df['predicted_ddg_backbone'].values
        all_rows.extend(compute_bin_metrics("Stage_80_Backbone", y_true, y_s80_backbone, subset_label))
        
        # Model 3: Stage 80 Full Model (with tail adjustment)
        y_s80_full = sub_df['predicted_ddg_stage80'].values
        all_rows.extend(compute_bin_metrics("Stage_80_Full", y_true, y_s80_full, subset_label))
        
    df_out = pd.DataFrame(all_rows)
    out_csv = "results/stage81/STAGE81_ERROR_DISTRIBUTION.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Error Distribution Map ({len(df_out)} rows) -> {out_csv}")
    
    # Print summary on Locked Dev Cohort
    print("\n  " + "="*85)
    print("  ERROR DISTRIBUTION DIAGNOSTIC (LOCKED DEV COHORT, N=295)")
    print("  " + "="*85)
    print(f"  {'Model':20s} | {'Bin':25s} | {'Count':5s} | {'Bin SSE':10s} | {'% Total SSE':11s} | {'MAE Contrib':11s}")
    print("  " + "-"*85)
    for r in all_rows:
        if r['evaluation_subset'] == "Locked_Dev_50_Complexes":
            print(f"  {r['model_name']:20s} | {r['error_bin']:25s} | {r['mutation_count']:5d} | {r['bin_sse']:10.2f} | {r['pct_total_sse']:10.1f}% | {r['mae_contribution']:11.4f}")
    print("  " + "="*85 + "\n")

if __name__ == "__main__":
    main()
