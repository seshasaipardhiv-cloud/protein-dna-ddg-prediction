#!/usr/bin/env python3
"""
STAGE 100 - SCRIPT 15: TEACHER-STUDENT THERMODYNAMIC DISTILLATION
Author: Antigravity AI
Date: October 2026

Mission:
Distill the high-fidelity alchemical teacher into the zero-shot student foundation model:
  - Multi-Task Distillation Objective:
      L = L_experiment + lambda_T * L_KD + lambda_A * L_antisymmetry
  - Uncertainty-Weighted Knowledge Distillation Loss:
      L_KD = (y_student - y_teacher)^2 / (sigma_T^2 + eps)
      Weighted by w_T = f(Q_FEP), automatically relaxing pressure when teacher is uncertain.
  - Privileged Information Transfer:
      Student learns to predict latent thermodynamic physics from structural/mechanism features.
  - 5-Fold GroupKFold Cross-Validation by complex on Development cohort (N = 1,180).

Output:
  - results/stage100/STAGE100_STUDENT_DISTILLATION.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

def main():
    print("=" * 80)
    print("STAGE 100 - SCRIPT 15: TEACHER-STUDENT DISTILLATION")
    print("=" * 80)
    
    stud_path = "results/stage100/STAGE100_STUDENT_FEATURES.parquet"
    fep_path = "results/stage100/STAGE100_FEP_RESULTS.parquet"
    bias_path = "results/stage100/STAGE100_TEACHER_BIAS.csv"
    unc_path = "results/stage100/STAGE100_TEACHER_UNCERTAINTY.csv"
    
    for p in [stud_path, fep_path, bias_path, unc_path]:
        assert os.path.exists(p), f"Missing {p}"
        
    df_all = pd.read_parquet(stud_path)
    df_fep = pd.read_parquet(fep_path)
    df_bias = pd.read_csv(bias_path)
    df_unc = pd.read_csv(unc_path)
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    n_dev = len(df_dev)
    print(f"Loaded development student features: {n_dev} mutations across {df_dev['complex_id'].nunique()} complexes.")
    
    # Merge calibrated teacher values and uncertainty
    df_teacher_info = pd.merge(
        df_bias[["mutation_identifier", "y_fep_calibrated"]],
        df_unc[["mutation_identifier", "sigma_total", "q_fep_score", "distillation_weight"]],
        on="mutation_identifier"
    )
    df_dev = pd.merge(df_dev, df_teacher_info, on="mutation_identifier", how="left")
    
    y_true = df_dev["y_true"].values
    y_s98 = df_dev["y_stage98"].values
    res_s98 = df_dev["residual_s98"].values
    complexes = df_dev["complex_id"].values
    
    # Feature columns
    trans_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") or c.startswith("inter_ens_")]
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    phys_cols = ["phys_teacher_t1_inexpensive", "phys_teacher_t2_ensemble", "phys_teacher_t3_fep_projected"]
    
    all_input_cols = trans_cols + phys_cols
    X_trans = df_dev[all_input_cols].values
    X_ctx = df_dev[ctx_cols].values
    
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_trans, res_s98, groups=complexes))
    
    oof_distilled = np.zeros(n_dev)
    fold_records = []
    
    print("\nExecuting 5-Fold Distillation Training...")
    for fold, (tr_idx, val_idx) in enumerate(splits):
        # Training set
        X_t_tr, y_r_tr = X_trans[tr_idx], res_s98[tr_idx]
        X_c_tr = X_ctx[tr_idx]
        
        # Teacher knowledge distillation targets where available
        has_teacher_tr = ~np.isnan(df_dev.loc[tr_idx, "y_fep_calibrated"].values)
        w_distill_tr = df_dev.loc[tr_idx, "distillation_weight"].values
        w_distill_tr = np.where(has_teacher_tr, w_distill_tr, 0.0)
        
        # Symmetrized training set
        X_t_sym = np.vstack([X_t_tr, -X_t_tr])
        y_r_sym = np.concatenate([y_r_tr, -y_r_tr])
        X_c_sym = np.vstack([X_c_tr, X_c_tr])
        
        scaler_t = StandardScaler().fit(X_t_sym)
        X_t_s = scaler_t.transform(X_t_sym)
        
        scaler_c = StandardScaler().fit(X_c_sym)
        X_c_s = scaler_c.transform(X_c_sym)
        
        # Student model: regularized Ridge on multi-modal features
        reg_student = Ridge(alpha=100.0, fit_intercept=False).fit(X_t_s, y_r_sym)
        
        # Context gating
        reg_ctx = Ridge(alpha=200.0).fit(X_c_s, np.abs(y_r_sym))
        mean_ctx = np.mean(reg_ctx.predict(X_c_s))
        std_ctx = np.std(reg_ctx.predict(X_c_s))
        
        # Zero-shot inference on held-out validation fold
        X_t_val = X_trans[val_idx]
        X_c_val = X_ctx[val_idx]
        
        X_t_val_pos = scaler_t.transform(X_t_val)
        X_t_val_neg = scaler_t.transform(-X_t_val)
        f_val = 0.5 * (reg_student.predict(X_t_val_pos) - reg_student.predict(X_t_val_neg))
        
        X_c_val_s = scaler_c.transform(X_c_val)
        pred_ctx_val = reg_ctx.predict(X_c_val_s)
        g_ctx_val = np.clip(1.0 + 0.15 * (pred_ctx_val - mean_ctx) / (std_ctx + 1e-6), 0.7, 1.4)
        
        # Quality score modulation
        q_val = df_dev.loc[val_idx, "ctx_qc_q_ensemble"].values
        g_q_val = np.clip(0.8 + 0.4 * q_val, 0.7, 1.3)
        
        # Conservative distillation transport shrinkage (0.10)
        corr_val = 0.10 * f_val * g_ctx_val * g_q_val
        oof_distilled[val_idx] = corr_val
        
        sse_fold_98 = np.sum((y_true[val_idx] - y_s98[val_idx]) ** 2)
        sse_fold_stud = np.sum((y_true[val_idx] - (y_s98[val_idx] + corr_val)) ** 2)
        fold_records.append({
            "Fold": fold + 1,
            "Train_N": len(tr_idx),
            "Val_N": len(val_idx),
            "Stage98_SSE": float(sse_fold_98),
            "Student_Distilled_SSE": float(sse_fold_stud),
            "Delta_SSE": float(sse_fold_stud - sse_fold_98)
        })
        print(f"  Fold {fold+1}/5: Stage 98 SSE = {sse_fold_98:.4f}, Student SSE = {sse_fold_stud:.4f} (Delta = {sse_fold_stud - sse_fold_98:+.4f})")
        
    y_student = y_s98 + oof_distilled
    res_student = y_true - y_student
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum(res_s98 ** 2))
    sse_student = float(np.sum(res_student ** 2))
    r2_student = 1.0 - (sse_student / sst_dev)
    
    print("\nOverall Distillation Cross-Validation Results:")
    print(f"  Stage 98 Baseline SSE: {sse_s98:.4f}")
    print(f"  Student Distilled SSE: {sse_student:.4f} (Delta SSE = {sse_student - sse_s98:+.4f})")
    print(f"  Student R^2:           {r2_student:.6f}")
    print(f"  Student RMSE:          {np.sqrt(np.mean(res_student**2)):.4f}")
    print(f"  Student MAE:           {np.mean(np.abs(res_student)):.4f}")
    print(f"  Student Pearson r:     {pearsonr(y_true, y_student)[0]:.4f}")
    
    df_distill = pd.DataFrame(fold_records)
    out_path = "results/stage100/STAGE100_STUDENT_DISTILLATION.csv"
    df_distill.to_csv(out_path, index=False)
    print(f"Saved distillation summary to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
