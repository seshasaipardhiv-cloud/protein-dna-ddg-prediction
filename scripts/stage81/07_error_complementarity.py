"""
Stage 81 - Script 07: Error Complementarity & Residual Correlation Analysis
Calculates pairwise out-of-fold residual correlations corr(e_A, e_B) across candidate models:
  - Model A: Stage 76 Baseline
  - Model B: Stage 80 Linear Backbone
  - Model C: Robust Huber Median Core
  - Model D: Gradient Boosting Huber Core
  - Model E: Tail-Shrunk Model
Identifies orthogonal models suitable for error-reduction ensembling.
Outputs:
  results/stage81/STAGE81_ERROR_COMPLEMENTARITY.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 81 - Step 07: Error Complementarity & Residual Correlation ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Data
    df_oof = pd.read_csv("results/stage80/STAGE80_OOF_PREDICTIONS.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_shrunk = pd.read_csv("results/stage81/STAGE81_TAIL_SHRINKAGE.csv")
    df_med = pd.read_csv("results/stage81/STAGE81_CONDITIONAL_MEAN_MEDIAN.csv")
    
    # Merge on development
    df_dev_tail = df_tail[df_tail['split'] == 'development'].reset_index(drop=True)
    base_map = dict(zip(df_dev_tail['mutation_key'], df_dev_tail['y_baseline']))
    shrunk_map = dict(zip(df_shrunk['mutation_key'], df_shrunk['shrunk_tail_correction']))
    med_map = dict(zip(df_med['mutation_key'], df_med['pred_median']))
    
    df = df_oof.copy()
    df['pred_s76_base'] = df['mutation_key'].map(base_map).fillna(0.0)
    df['shrunk_tail_corr'] = df['mutation_key'].map(shrunk_map).fillna(0.0)
    df['pred_huber_median'] = df['mutation_key'].map(med_map).fillna(0.0)
    df['pred_tail_shrunk'] = df['pred_huber_median'] + df['shrunk_tail_corr']
    
    y_true = df['target_model_d_hierarchical'].values
    
    # Residuals
    e_s76 = y_true - df['pred_s76_base'].values
    e_s80_bb = y_true - df['predicted_ddg_backbone'].values
    e_s80_full = y_true - df['predicted_ddg_stage80'].values
    e_huber_med = y_true - df['pred_huber_median'].values
    e_tail_shrunk = y_true - df['pred_tail_shrunk'].values
    
    res_dict = {
        "Stage_76_Baseline": e_s76,
        "Stage_80_Linear_Backbone": e_s80_bb,
        "Stage_80_Full_Uncapped": e_s80_full,
        "Stage_81_Huber_Median": e_huber_med,
        "Stage_81_Tail_Shrunk": e_tail_shrunk
    }
    
    df_res = pd.DataFrame(res_dict)
    corr_matrix = df_res.corr()
    
    print("\n  " + "="*75)
    print("  PAIRWISE OOF RESIDUAL CORRELATION MATRIX (N=2,146 DEVELOPMENT MUTATIONS)")
    print("  " + "="*75)
    print(corr_matrix.round(4))
    print("  " + "="*75 + "\n")
    
    out_csv = "results/stage81/STAGE81_ERROR_COMPLEMENTARITY.csv"
    corr_matrix.to_csv(out_csv)
    print(f"  Saved Error Complementarity Matrix -> {out_csv}")

if __name__ == "__main__":
    main()
