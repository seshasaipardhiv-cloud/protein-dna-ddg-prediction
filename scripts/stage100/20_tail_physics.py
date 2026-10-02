#!/usr/bin/env python3
"""
STAGE 100 - SCRIPT 20: EXTREME-TAIL PHYSICS MODULE
Author: Antigravity AI
Date: October 2026

Mission:
Develop and evaluate a physics-aware tail module for high-leverage thermodynamic residuals:
  - Identify physical indicators of extreme residuals (|residual| > 1.5 kcal/mol):
      1. Explicit desolvation magnitude (polar, apolar, charged SASA)
      2. Net charge perturbation and electrostatic redistribution
      3. Structured water release / bridge disruption
      4. DNA deformation intensity (integrated base-step strain)
      5. Projected alchemical free-energy magnitude (|T_3|)
      6. Teacher confidence and quality score (Q_FEP)
  - Train physics-aware tail head (T_tail) conditional on physical indicators.
  - Strict No-Cap Policy: Corrections are driven by physical indicators and uncertainty,
    never arbitrary hard clamps (+/-0.1, +/-0.5, +/-1, +/-2).
  - Protocol: Strict 5-fold GroupKFold by complex on Development cohort (N = 1,180).

Output:
  - results/stage100/STAGE100_TAIL_PHYSICS.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

def main():
    print("=" * 80)
    print("STAGE 100 - SCRIPT 20: EXTREME-TAIL PHYSICS MODULE")
    print("=" * 80)
    
    stud_path = "results/stage100/STAGE100_STUDENT_FEATURES.parquet"
    oof_path = "results/stage100/STAGE100_OOF_PREDICTIONS.csv"
    unc_path = "results/stage100/STAGE100_TEACHER_UNCERTAINTY.csv"
    
    for p in [stud_path, oof_path]:
        assert os.path.exists(p), f"Missing {p}"
        
    df_all = pd.read_parquet(stud_path)
    df_oof = pd.read_csv(oof_path)
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    n_dev = len(df_dev)
    
    y_true = df_dev["y_true"].values
    y_s98 = df_dev["y_stage98"].values
    res_s98 = df_dev["residual_s98"].values
    complexes = df_dev["complex_id"].values
    
    # Identify tail mutations in Stage 98 baseline
    tail_threshold = 1.5  # kcal/mol
    is_tail = np.abs(res_s98) >= tail_threshold
    n_tail = int(np.sum(is_tail))
    print(f"Development cohort: {n_dev} mutations. Extreme tail (|residual| >= {tail_threshold} kcal/mol): {n_tail} mutations ({n_tail/n_dev*100:.1f}%).")
    
    # Physical tail indicator features
    tail_indicator_cols = [
        "trans_delta_desolv_polar_sasa", "trans_delta_desolv_apolar_sasa", "trans_delta_desolv_charged_sasa",
        "trans_delta_ens_water_bridges", "trans_delta_ens_water_density",
        "ctx_dna_integrated_deform", "ctx_dna_scale1_deform",
        "ctx_sum_charge", "ctx_elec_n_charges_local",
        "phys_teacher_t1_inexpensive", "phys_teacher_t2_ensemble", "phys_teacher_t3_fep_projected",
        "ctx_qc_q_ensemble"
    ]
    
    # Ensure all exist in df_dev
    tail_indicator_cols = [c for c in tail_indicator_cols if c in df_dev.columns]
    print(f"Selected {len(tail_indicator_cols)} physical tail indicators:")
    for c in tail_indicator_cols:
        print(f"  - {c}")
        
    X_tail_indicators = df_dev[tail_indicator_cols].values
    
    # Full transition and context features
    trans_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") or c.startswith("inter_ens_")]
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    phys_cols = ["phys_teacher_t1_inexpensive", "phys_teacher_t2_ensemble", "phys_teacher_t3_fep_projected"]
    
    X_combined = np.column_stack([df_dev[trans_cols].values, df_dev[phys_cols].values])
    X_ctx = df_dev[ctx_cols].values
    q_score = df_dev["ctx_qc_q_ensemble"].values
    
    # 5-fold cross-validation
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_combined, res_s98, groups=complexes))
    
    oof_tail_corr = np.zeros(n_dev)
    oof_tail_weight = np.zeros(n_dev)
    
    print("\nTraining Physics-Aware Tail Head across 5 Cross-Validation Folds...")
    for fold, (tr_idx, val_idx) in enumerate(splits):
        # Base student model
        X_c_tr, y_r_tr = X_combined[tr_idx], res_s98[tr_idx]
        X_c_sym = np.vstack([X_c_tr, -X_c_tr])
        y_r_sym = np.concatenate([y_r_tr, -y_r_tr])
        
        scaler_c = StandardScaler().fit(X_c_sym)
        reg_student = Ridge(alpha=100.0, fit_intercept=False).fit(scaler_c.transform(X_c_sym), y_r_sym)
        
        # Tail gating: learn which physical environments harbor large residuals
        X_ind_tr = X_tail_indicators[tr_idx]
        scaler_ind = StandardScaler().fit(X_ind_tr)
        
        # Robust Huber regression on residual magnitude to model tail propensity
        huber_tail = HuberRegressor(alpha=10.0, max_iter=500).fit(
            scaler_ind.transform(X_ind_tr), np.abs(y_r_tr)
        )
        
        # Validation prediction
        comb_val = X_combined[val_idx]
        X_val_pos = scaler_c.transform(comb_val)
        X_val_neg = scaler_c.transform(-comb_val)
        f_val = 0.5 * (reg_student.predict(X_val_pos) - reg_student.predict(X_val_neg))
        
        # Predicted tail propensity from physical indicators
        tail_propensity = huber_tail.predict(scaler_ind.transform(X_tail_indicators[val_idx]))
        mean_prop = np.mean(huber_tail.predict(scaler_ind.transform(X_ind_tr)))
        std_prop = np.std(huber_tail.predict(scaler_ind.transform(X_ind_tr)))
        
        # Continuous physics-guided tail gate (no arbitrary step function)
        g_tail = np.clip(1.0 + 0.20 * (tail_propensity - mean_prop) / (std_prop + 1e-6), 0.6, 1.5)
        
        # Quality modulation
        g_q = np.clip(0.8 + 0.4 * q_score[val_idx], 0.7, 1.3)
        
        # Tail-aware student correction
        corr = 0.10 * f_val * g_tail * g_q
        oof_tail_corr[val_idx] = corr
        oof_tail_weight[val_idx] = g_tail
        
    y_pred_tail = y_s98 + oof_tail_corr
    res_tail = y_true - y_pred_tail
    
    # Overall evaluation
    sse_s98 = float(np.sum(res_s98 ** 2))
    sse_tail = float(np.sum(res_tail ** 2))
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2_tail = 1.0 - (sse_tail / sst_dev)
    
    # Tail subset evaluation (|res_s98| >= 1.5)
    sse_tail_subset_s98 = float(np.sum(res_s98[is_tail] ** 2))
    sse_tail_subset_mod = float(np.sum(res_tail[is_tail] ** 2))
    mae_tail_subset_s98 = float(np.mean(np.abs(res_s98[is_tail])))
    mae_tail_subset_mod = float(np.mean(np.abs(res_tail[is_tail])))
    
    # Non-tail subset evaluation (|res_s98| < 1.5)
    sse_nontail_s98 = float(np.sum(res_s98[~is_tail] ** 2))
    sse_nontail_mod = float(np.sum(res_tail[~is_tail] ** 2))
    
    print("\nTail Analysis Results:")
    print(f"  Overall Dev SSE:         {sse_tail:.4f} (Delta vs S98 = {sse_tail - sse_s98:+.4f})")
    print(f"  Overall Dev R^2:         {r2_tail:.6f}")
    print(f"  Tail Subset (|res|>=1.5, N={n_tail}):")
    print(f"    Stage 98 Tail SSE:     {sse_tail_subset_s98:.4f} (MAE = {mae_tail_subset_s98:.4f})")
    print(f"    Tail Module SSE:       {sse_tail_subset_mod:.4f} (MAE = {mae_tail_subset_mod:.4f})")
    print(f"    Tail Delta SSE:        {sse_tail_subset_mod - sse_tail_subset_s98:+.4f}")
    print(f"  Non-Tail Subset (N={n_dev - n_tail}):")
    print(f"    Stage 98 Non-Tail SSE: {sse_nontail_s98:.4f}")
    print(f"    Tail Module Non-Tail:  {sse_nontail_mod:.4f} (Delta = {sse_nontail_mod - sse_nontail_s98:+.4f})")
    
    # Mechanistic breakdown of tail mutations
    tail_df = df_dev[is_tail].copy()
    tail_df["res_s98"] = res_s98[is_tail]
    tail_df["res_tail"] = res_tail[is_tail]
    tail_df["delta_se"] = (res_tail[is_tail]**2) - (res_s98[is_tail]**2)
    tail_df["tail_weight"] = oof_tail_weight[is_tail]
    
    # Save results summary table
    summary_records = [
        {
            "Cohort_Segment": "Full Development Cohort",
            "N": n_dev,
            "Stage98_SSE": sse_s98,
            "TailModule_SSE": sse_tail,
            "Delta_SSE": sse_tail - sse_s98,
            "Stage98_MAE": float(np.mean(np.abs(res_s98))),
            "TailModule_MAE": float(np.mean(np.abs(res_tail))),
            "R2": r2_tail,
            "Pearson_r": float(pearsonr(y_true, y_pred_tail)[0]),
            "Spearman_rho": float(spearmanr(y_true, y_pred_tail)[0])
        },
        {
            "Cohort_Segment": "Extreme Tail (|res| >= 1.5 kcal/mol)",
            "N": n_tail,
            "Stage98_SSE": sse_tail_subset_s98,
            "TailModule_SSE": sse_tail_subset_mod,
            "Delta_SSE": sse_tail_subset_mod - sse_tail_subset_s98,
            "Stage98_MAE": mae_tail_subset_s98,
            "TailModule_MAE": mae_tail_subset_mod,
            "R2": 1.0 - (sse_tail_subset_mod / np.sum((y_true[is_tail] - np.mean(y_true[is_tail]))**2)),
            "Pearson_r": float(pearsonr(y_true[is_tail], y_pred_tail[is_tail])[0]),
            "Spearman_rho": float(spearmanr(y_true[is_tail], y_pred_tail[is_tail])[0])
        },
        {
            "Cohort_Segment": "Core Domain (|res| < 1.5 kcal/mol)",
            "N": n_dev - n_tail,
            "Stage98_SSE": sse_nontail_s98,
            "TailModule_SSE": sse_nontail_mod,
            "Delta_SSE": sse_nontail_mod - sse_nontail_s98,
            "Stage98_MAE": float(np.mean(np.abs(res_s98[~is_tail]))),
            "TailModule_MAE": float(np.mean(np.abs(res_tail[~is_tail]))),
            "R2": 1.0 - (sse_nontail_mod / np.sum((y_true[~is_tail] - np.mean(y_true[~is_tail]))**2)),
            "Pearson_r": float(pearsonr(y_true[~is_tail], y_pred_tail[~is_tail])[0]),
            "Spearman_rho": float(spearmanr(y_true[~is_tail], y_pred_tail[~is_tail])[0])
        }
    ]
    
    df_out = pd.DataFrame(summary_records)
    out_path = "results/stage100/STAGE100_TAIL_PHYSICS.csv"
    df_out.to_csv(out_path, index=False)
    print(f"\nSaved tail physics report to {out_path}")
    print(df_out.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    main()
