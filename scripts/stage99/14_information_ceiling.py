#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 14: INFORMATION CEILING ANALYSIS (CEILINGS A - K)
Author: Antigravity AI
Date: October 2026

Mission:
Establish the progressive information origin across Ceilings A - K:
  - Ceiling A: Stage 76 only
  - Ceiling B: Stage 98 only (Champion Baseline)
  - Ceiling C: Ensemble representation only (no Stage 98 prior)
  - Ceiling D: Stage 98 + Conformational Population Shift (T_C)
  - Ceiling E: Stage 98 + Dynamic Hydration Ensemble (T_W)
  - Ceiling F: Stage 98 + Conformational Entropy & Coupling (T_S)
  - Ceiling G: Stage 98 + DNA Ensemble Deformation (T_D)
  - Ceiling H: Stage 98 + Dynamic Allosteric Ensemble (T_A)
  - Ceiling I: Stage 98 + All Ensemble Operators (unweighted)
  - Ceiling J: Stage 98 + All Ensemble Operators + Q_ensemble Quality Gate
  - Ceiling K: Full Stage 99 (Two-Tower Gated Transport)
  - Evaluate each ceiling under strict 5-fold GroupKFold by complex on Dev (N=1,180).

Output:
  - results/stage99/STAGE99_INFORMATION_CEILING.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

def fit_eval_ceiling(X_tr, y_tr, X_val, y_val, c_tr, c_val, alpha=150.0, shrinkage=0.10, gate_q=None, q_val=None):
    # Symmetrized training
    X_tr_sym = np.vstack([X_tr, -X_tr])
    y_tr_sym = np.concatenate([y_tr, -y_tr])
    
    scaler = StandardScaler().fit(X_tr_sym)
    X_tr_s = scaler.transform(X_tr_sym)
    X_val_s_pos = scaler.transform(X_val)
    X_val_s_neg = scaler.transform(-X_val)
    
    reg = Ridge(alpha=alpha, fit_intercept=False).fit(X_tr_s, y_tr_sym)
    pred_val = 0.5 * (reg.predict(X_val_s_pos) - reg.predict(X_val_s_neg))
    
    if gate_q is not None and q_val is not None:
        pred_val = pred_val * np.clip(0.8 + 0.4 * q_val, 0.7, 1.3)
        
    return shrinkage * pred_val

def main():
    print("=" * 80)
    print("STAGE 99 - SCRIPT 14: INFORMATION CEILING ANALYSIS (A - K)")
    print("=" * 80)
    
    op_path = "results/stage99/STAGE99_THERMODYNAMIC_OPERATORS.parquet"
    oof_path = "results/stage99/STAGE99_OOF_PREDICTIONS.csv"
    assert os.path.exists(op_path), f"Missing {op_path}"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    
    df_all = pd.read_parquet(op_path)
    df_oof = pd.read_csv(oof_path)
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    n_dev = len(df_dev)
    
    y_true = df_oof["y_true"].values
    y_s76 = df_oof["y_stage76"].values
    y_s98 = df_oof["y_stage98"].values
    res_s98 = df_oof["residual_s98"].values
    complexes = df_dev["complex_id"].values
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum(res_s98 ** 2))
    
    # Operator feature subsets
    tc_cols = [c for c in df_dev.columns if c.startswith("trans_delta_pop_")]
    tw_cols = [c for c in df_dev.columns if c.startswith("trans_delta_ens_water") or c.startswith("trans_delta_desolv_") or "solvent_reorg" in c]
    ts_cols = [c for c in df_dev.columns if c.startswith("trans_delta_entropy_") or c.startswith("trans_delta_coupling_")]
    td_cols = [c for c in df_dev.columns if c.startswith("trans_delta_dna_ens_")]
    ta_cols = [c for c in df_dev.columns if c.startswith("trans_delta_allosteric_ens_")]
    all_ops = tc_cols + tw_cols + ts_cols + td_cols + ta_cols
    
    q_score = df_dev["ctx_qc_q_ensemble"].values
    
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df_dev, res_s98, groups=complexes))
    
    ceilings = [
        ("Ceiling A", "Stage 76 only", None),
        ("Ceiling B", "Stage 98 only", None),
        ("Ceiling C", "Ensemble representation only", all_ops),
        ("Ceiling D", "Stage 98 + Population Shift (T_C)", tc_cols),
        ("Ceiling E", "Stage 98 + Hydration Ensemble (T_W)", tw_cols),
        ("Ceiling F", "Stage 98 + Entropy & Coupling (T_S)", ts_cols),
        ("Ceiling G", "Stage 98 + DNA Ensemble (T_D)", td_cols),
        ("Ceiling H", "Stage 98 + Allosteric Ensemble (T_A)", ta_cols),
        ("Ceiling I", "Stage 98 + All Ensemble Operators", all_ops),
        ("Ceiling J", "Stage 98 + Operators + Q_ensemble Gate", all_ops),
        ("Ceiling K", "Full Stage 99 (Two-Tower Gated)", "FULL")
    ]
    
    results = []
    
    for tag, name, feat_subset in ceilings:
        print(f"Evaluating {tag}: {name}...")
        
        if tag == "Ceiling A":
            y_pred = y_s76
        elif tag == "Ceiling B":
            y_pred = y_s98
        elif tag == "Ceiling K":
            y_pred = df_oof["y_stage99"].values
        elif tag == "Ceiling C":
            # Train directly on y_true from scratch using ensemble features
            oof_c = np.zeros(n_dev)
            X = df_dev[feat_subset].values
            for tr_idx, val_idx in splits:
                X_tr, y_tr = X[tr_idx], y_true[tr_idx]
                X_val = X[val_idx]
                # Center target
                y_mean = np.mean(y_tr)
                scaler = StandardScaler().fit(X_tr)
                reg = Ridge(alpha=100.0).fit(scaler.transform(X_tr), y_tr - y_mean)
                oof_c[val_idx] = reg.predict(scaler.transform(X_val)) + y_mean
            y_pred = oof_c
        else:
            # Stage 98 + operator subset
            oof_corr = np.zeros(n_dev)
            X = df_dev[feat_subset].values
            is_gated = (tag == "Ceiling J")
            for tr_idx, val_idx in splits:
                X_tr, y_tr = X[tr_idx], res_s98[tr_idx]
                X_val, y_val = X[val_idx], res_s98[val_idx]
                q_v = q_score[val_idx] if is_gated else None
                c_pred = fit_eval_ceiling(
                    X_tr, y_tr, X_val, y_val, 
                    complexes[tr_idx], complexes[val_idx],
                    alpha=150.0, shrinkage=0.10,
                    gate_q=is_gated, q_val=q_v
                )
                oof_corr[val_idx] = c_pred
            y_pred = y_s98 + oof_corr
            
        res = y_true - y_pred
        sse = float(np.sum(res ** 2))
        delta_sse = sse - sse_s98
        r2 = 1.0 - (sse / sst_dev)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mae = float(np.mean(np.abs(res)))
        r_val = float(pearsonr(y_true, y_pred)[0])
        
        # Wins/losses vs Stage 98
        wins, losses, ties = 0, 0, 0
        for c in np.unique(complexes):
            c_m = complexes == c
            c_sse_98 = np.sum((y_true[c_m] - y_s98[c_m]) ** 2)
            c_sse_cand = np.sum((y_true[c_m] - y_pred[c_m]) ** 2)
            if c_sse_cand < c_sse_98 - 1e-5:
                wins += 1
            elif c_sse_cand > c_sse_98 + 1e-5:
                losses += 1
            else:
                ties += 1
                
        results.append({
            "Ceiling": tag,
            "Description": name,
            "Dev SSE": sse,
            "Delta SSE vs S98": delta_sse,
            "R2": r2,
            "RMSE": rmse,
            "MAE": mae,
            "Pearson r": r_val,
            "Wins": wins,
            "Losses": losses,
            "Ties": ties
        })
        
    df_ceil = pd.DataFrame(results)
    out_path = "results/stage99/STAGE99_INFORMATION_CEILING.csv"
    df_ceil.to_csv(out_path, index=False)
    
    print("\nInformation Ceiling Table:")
    print(df_ceil.to_string(index=False))
    print(f"\nSaved information ceiling report to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
