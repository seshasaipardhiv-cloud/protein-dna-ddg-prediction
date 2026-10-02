#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 10: INFORMATION-CEILING EXPERIMENT (CEILINGS A - J)
Author: Antigravity AI
Date: October 2026

Mission:
Establish the progressive information ceilings under strict 5-fold GroupKFold by complex:
  - Ceiling A: Stage 76 baseline
  - Ceiling B: Stage 97 frozen champion
  - Ceiling C: Hydration operator only (TW)
  - Ceiling D: DNA indirect-readout operator only (TD)
  - Ceiling E: Electrostatic propagation operator only (TE)
  - Ceiling F: Allosteric graph operator only (TA)
  - Ceiling G: Hydration + DNA (TW + TD)
  - Ceiling H: Hydration + DNA + Electrostatics (TW + TD + TE)
  - Ceiling I: Hydration + DNA + Electrostatics + Allostery (TW + TD + TE + TA)
  - Ceiling J: Stage 97 + All Operators + Interactions (Full Stage 98 Architecture)

Output:
  - results/stage98/STAGE98_INFORMATION_CEILING.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

def evaluate_operator_subset(feature_cols, df_dev, y_true, y_s97, res_s97, complexes, splits):
    X_trans = df_dev[feature_cols].values
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    X_ctx = df_dev[ctx_cols].values
    
    oof_corr = np.zeros(len(df_dev))
    
    for train_idx, val_idx in splits:
        X_t_tr = X_trans[train_idx]
        y_r_tr = res_s97[train_idx]
        X_c_tr = X_ctx[train_idx]
        
        X_t_val = X_trans[val_idx]
        X_c_val = X_ctx[val_idx]
        
        # Symmetrized training set
        X_t_train_sym = np.vstack([X_t_tr, -X_t_tr])
        y_r_train_sym = np.concatenate([y_r_tr, -y_r_tr])
        X_c_train_sym = np.vstack([X_c_tr, X_c_tr])
        
        scaler_t = StandardScaler().fit(X_t_train_sym)
        X_t_train_s = scaler_t.transform(X_t_train_sym)
        X_t_val_s_pos = scaler_t.transform(X_t_val)
        X_t_val_s_neg = scaler_t.transform(-X_t_val)
        
        scaler_c = StandardScaler().fit(X_c_train_sym)
        X_c_train_s = scaler_c.transform(X_c_train_sym)
        X_c_val_s = scaler_c.transform(X_c_val)
        
        reg_t = Ridge(alpha=100.0, fit_intercept=False).fit(X_t_train_s, y_r_train_sym)
        f_t = 0.5 * (reg_t.predict(X_t_val_s_pos) - reg_t.predict(X_t_val_s_neg))
        
        ctx_reg = Ridge(alpha=200.0).fit(X_c_train_s, np.abs(y_r_train_sym))
        pred_ctx = ctx_reg.predict(X_c_val_s)
        mean_ctx = np.mean(ctx_reg.predict(X_c_train_s))
        g_ctx = np.clip(1.0 + 0.15 * (pred_ctx - mean_ctx) / (np.std(pred_ctx) + 1e-6), 0.7, 1.4)
        
        oof_corr[val_idx] = 0.15 * f_t * g_ctx
        
    y_pred = y_s97 + oof_corr
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (sse / sst)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    r_val = float(pearsonr(y_true, y_pred)[0])
    
    # Wins vs S97
    wins = 0
    losses = 0
    ties = 0
    for c in np.unique(complexes):
        c_mask = complexes == c
        c_sse_97 = np.sum((y_true[c_mask] - y_s97[c_mask]) ** 2)
        c_sse_p = np.sum((y_true[c_mask] - y_pred[c_mask]) ** 2)
        diff = c_sse_p - c_sse_97
        if diff < -1e-4:
            wins += 1
        elif diff > 1e-4:
            losses += 1
        else:
            ties += 1
            
    return sse, r2, rmse, mae, r_val, wins, losses, ties

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 10: INFORMATION-CEILING EXPERIMENT")
    print("=" * 80)
    
    op_path = "results/stage98/STAGE98_OPERATOR_CHANNELS.parquet"
    oof_path = "results/stage97/STAGE97_OOF_PREDICTIONS.csv"
    assert os.path.exists(op_path), f"Missing {op_path}"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    
    df_all = pd.read_parquet(op_path)
    df_oof = pd.read_csv(oof_path)
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    
    y_true = df_oof["y_true"].values
    y_s76 = df_oof["y_stage76"].values
    y_s97 = df_oof["y_stage97"].values
    res_s97 = df_oof["residual_s97"].values
    complexes = df_dev["complex_id"].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s76 = float(np.sum((y_true - y_s76) ** 2))
    sse_s97 = float(np.sum((y_true - y_s97) ** 2))
    
    # Feature group definitions
    tw_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and any(k in c for k in ["h_release", "h_gain", "entropy", "bridges", "water", "hydration"])]
    td_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "dna" in c]
    te_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "elec" in c]
    ta_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "allosteric" in c]
    inter_cols = [c for c in df_dev.columns if c.startswith("inter_")]
    
    all_cols = tw_cols + td_cols + te_cols + ta_cols + inter_cols
    
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df_dev, res_s97, groups=complexes))
    
    ceilings = [
        ("Ceiling A (Stage 76 Baseline)", None),
        ("Ceiling B (Stage 97 Champion)", None),
        ("Ceiling C (Hydration Only TW)", tw_cols),
        ("Ceiling D (DNA Indirect Readout Only TD)", td_cols),
        ("Ceiling E (Electrostatic Propagation Only TE)", te_cols),
        ("Ceiling F (Allosteric Graph Only TA)", ta_cols),
        ("Ceiling G (Hydration + DNA: TW + TD)", tw_cols + td_cols),
        ("Ceiling H (Hydration + DNA + Elec: TW + TD + TE)", tw_cols + td_cols + te_cols),
        ("Ceiling I (All 4 Operators: TW + TD + TE + TA)", tw_cols + td_cols + te_cols + ta_cols),
        ("Ceiling J (Full Stage 98: All Operators + Interactions)", all_cols)
    ]
    
    records = []
    
    # Ceiling A
    records.append({
        "Ceiling": "Ceiling A (Stage 76 Baseline)",
        "Dev SSE": sse_s76,
        "Delta SSE vs S97": sse_s76 - sse_s97,
        "R2": 1.0 - (sse_s76 / sst_dev),
        "RMSE": float(np.sqrt(np.mean((y_true - y_s76) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - y_s76))),
        "Pearson r": float(pearsonr(y_true, y_s76)[0]),
        "Wins": 0, "Losses": 0, "Ties": len(np.unique(complexes))
    })
    
    # Ceiling B
    records.append({
        "Ceiling": "Ceiling B (Stage 97 Champion)",
        "Dev SSE": sse_s97,
        "Delta SSE vs S97": 0.0,
        "R2": 1.0 - (sse_s97 / sst_dev),
        "RMSE": float(np.sqrt(np.mean((y_true - y_s97) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - y_s97))),
        "Pearson r": float(pearsonr(y_true, y_s97)[0]),
        "Wins": 0, "Losses": 0, "Ties": len(np.unique(complexes))
    })
    
    for cname, fcols in ceilings[2:]:
        print(f"Evaluating {cname} ({len(fcols)} features)...")
        sse, r2, rmse, mae, r_val, wins, losses, ties = evaluate_operator_subset(
            fcols, df_dev, y_true, y_s97, res_s97, complexes, splits
        )
        records.append({
            "Ceiling": cname,
            "Dev SSE": sse,
            "Delta SSE vs S97": sse - sse_s97,
            "R2": r2,
            "RMSE": rmse,
            "MAE": mae,
            "Pearson r": r_val,
            "Wins": wins, "Losses": losses, "Ties": ties
        })
        
    df_ceil = pd.DataFrame(records)
    print("\n" + "=" * 80)
    print("STAGE 98 INFORMATION-CEILING EXPERIMENT RESULTS:")
    print(df_ceil.to_string(index=False))
    print("=" * 80)
    
    out_path = "results/stage98/STAGE98_INFORMATION_CEILING.csv"
    df_ceil.to_csv(out_path, index=False)
    print(f"\nSaved information ceiling results to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
