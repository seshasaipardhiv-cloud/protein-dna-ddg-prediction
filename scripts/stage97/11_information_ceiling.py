#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 11: INFORMATION CEILING EXPERIMENTS (CEILINGS A THROUGH J)
Author: Antigravity AI
Date: October 2026

Mission:
Establish the information ceiling across 10 progressive representations on Development cohort:
  - Ceiling A: Stage 76 prior alone
  - Ceiling B: Stage 93 mechanism features
  - Ceiling C: Stage 96 conformer-invariant representation
  - Ceiling D: Signed transition features only (trans_*)
  - Ceiling E: Signed transition + mechanism channels (M1..M5)
  - Ceiling F: Signed transition + water channels (M1..M6)
  - Ceiling G: Signed transition + DNA flexibility (M1..M5 + M7)
  - Ceiling H: Signed transition + water + DNA flexibility (M1..M7)
  - Ceiling I: Full Stage 97 Model F standalone (predicting y_true directly without S76)
  - Ceiling J: Stage 76 + full Stage 97 (prior integration)

Output:
  - results/stage97/STAGE97_INFORMATION_CEILING.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def eval_preds(y_true, y_pred, y_base, sst):
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    delta_sse = sse - float(np.sum((y_true - y_base) ** 2))
    r2 = 1.0 - (sse / sst)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    pr, _ = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    sr, _ = spearmanr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    return {
        "sse": sse,
        "delta_sse": delta_sse,
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "pearson_r": float(pr),
        "spearman_rho": float(sr)
    }

def count_complex_wins(df_eval, pred_col, base_col="y_stage76"):
    wins, losses, ties = 0, 0, 0
    for _, grp in df_eval.groupby("complex_id"):
        sb = np.sum((grp["y_true"] - grp[base_col]) ** 2)
        sm = np.sum((grp["y_true"] - grp[pred_col]) ** 2)
        diff = sm - sb
        if diff < -1e-4:
            wins += 1
        elif diff > 1e-4:
            losses += 1
        else:
            ties += 1
    pval = binomtest(wins, max(1, wins + losses), 0.5).pvalue if (wins + losses) > 0 else 1.0
    return wins, losses, ties, float(pval)

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 11: INFORMATION CEILING EXPERIMENTS (CEILINGS A THROUGH J)")
    print("=" * 80)
    
    master_path = "results/stage97/stage97_master_features.parquet"
    mech_path = "results/stage97/STAGE97_MECHANISM_CHANNELS.parquet"
    
    df_m = pd.read_parquet(master_path)
    df_mech = pd.read_parquet(mech_path)
    
    m_dev = (df_m["cohort"] == "DEVELOPMENT").values
    df_dev = df_m.loc[m_dev].copy().reset_index(drop=True)
    df_dev_mech = df_mech.loc[m_dev].copy().reset_index(drop=True)
    
    y_true = df_dev["y_true"].values
    y_s76 = df_dev["y_stage76"].values
    res = df_dev["residual_s76"].values
    groups = df_dev["complex_id"].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # Load Stage 93 and Stage 96 predictions
    df_s95_oof = pd.read_csv("results/stage95/STAGE95_OOF_PREDICTIONS.csv")
    c_s93 = df_s95_oof["c_candidate"].values
    
    df_s96_oof = pd.read_csv("results/stage96/STAGE96_OOF_PREDICTIONS.csv")
    y_s96 = df_s96_oof["y_stage96"].values
    
    # Feature blocks
    raw_trans_cols = [c for c in df_dev.columns if c.startswith("trans_")]
    base_mech_cols = ["mech_M1_base_readout", "mech_M2_phosphate_electrostatics", "mech_M3_packing_cavity", "mech_M4_hbond_steric", "mech_M5_structural_coupling"]
    water_cols = ["mech_M6_water_mediated", "inter_I1_water_elec", "inter_I2_water_dna", "inter_I4_pack_water"]
    dna_cols = ["mech_M7_dna_flexibility", "inter_I2_water_dna", "inter_I3_base_dna"]
    all_mech_inter = [c for c in df_dev_mech.columns if c.startswith("mech_") or c.startswith("inter_")]
    
    r_trans = df_dev_mech["ctx_r_transition_stability"].values
    
    gkf = GroupKFold(n_splits=5)
    
    def run_cv(X_mat, y_target):
        oof = np.zeros(len(df_dev))
        for tr, val in gkf.split(X_mat, y_target, groups=groups):
            X_tr = np.vstack([X_mat[tr], -X_mat[tr]])
            y_tr = np.concatenate([y_target[tr], -y_target[tr]])
            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_val_s = sc.transform(X_mat[val])
            reg = Ridge(alpha=100.0, fit_intercept=False, random_state=42)
            reg.fit(X_tr_s, y_tr)
            oof[val] = reg.predict(X_val_s)
        return oof
        
    print("Evaluating Ceilings A through J on Development cohort...")
    
    # Ceiling A: Stage 76 only
    pred_ceil_a = y_s76
    
    # Ceiling B: Stage 93 mechanism features
    pred_ceil_b = y_s76 + c_s93
    
    # Ceiling C: Stage 96 invariant representation
    pred_ceil_c = y_s96
    
    # Ceiling D: Signed transition only (D)
    oof_d = run_cv(df_dev[raw_trans_cols].values, res)
    pred_ceil_d = y_s76 + oof_d * 0.15
    
    # Ceiling E: Signed transition + base mechanism (M1..M5)
    oof_e = run_cv(df_dev_mech[base_mech_cols].values, res)
    pred_ceil_e = y_s76 + oof_e * 0.15
    
    # Ceiling F: Signed transition + water (M1..M5 + water)
    oof_f = run_cv(df_dev_mech[base_mech_cols + water_cols].values, res)
    pred_ceil_f = y_s76 + oof_f * 0.15
    
    # Ceiling G: Signed transition + DNA flexibility (M1..M5 + DNA)
    oof_g = run_cv(df_dev_mech[base_mech_cols + dna_cols].values, res)
    pred_ceil_g = y_s76 + oof_g * 0.15
    
    # Ceiling H: Signed transition + water + DNA flexibility (All M1..M7 + Interactions)
    oof_h = run_cv(df_dev_mech[all_mech_inter].values, res)
    pred_ceil_h = y_s76 + oof_h * 0.15
    
    # Ceiling I: Full Stage 97 Standalone (no Stage 76 prior)
    oof_i_solo = run_cv(df_dev_mech[all_mech_inter].values, y_true)
    pred_ceil_i = oof_i_solo
    
    # Ceiling J: Full Stage 97 + Stage 76 (Prior Integration with R_transition weighting)
    pred_ceil_j = y_s76 + oof_h * 0.15 * r_trans
    
    ceilings = [
        ("Ceiling A (Stage 76 Prior Only)", pred_ceil_a),
        ("Ceiling B (Stage 76 + Stage 93 Mech)", pred_ceil_b),
        ("Ceiling C (Stage 76 + Stage 96 Invariant Rep)", pred_ceil_c),
        ("Ceiling D (Signed Transition Only)", pred_ceil_d),
        ("Ceiling E (Signed Trans + M1..M5)", pred_ceil_e),
        ("Ceiling F (Signed Trans + M1..M5 + Water)", pred_ceil_f),
        ("Ceiling G (Signed Trans + M1..M5 + DNA Flex)", pred_ceil_g),
        ("Ceiling H (Signed Trans + Water + DNA Flex)", pred_ceil_h),
        ("Ceiling I (Stage 97 Standalone, No S76)", pred_ceil_i),
        ("Ceiling J (Stage 76 + Full Stage 97 Prior)", pred_ceil_j)
    ]
    
    records = []
    print("\n[INFORMATION CEILING COMPARISON RESULTS]")
    for name, pred in ceilings:
        col_tmp = f"pred_tmp_{len(records)}"
        df_dev[col_tmp] = pred
        m = eval_preds(y_true, pred, y_s76, sst)
        w, l, t, p = count_complex_wins(df_dev, col_tmp)
        m["ceiling"] = name
        m["complex_wins"] = w
        m["complex_losses"] = l
        m["complex_ties"] = t
        m["sign_test_pval"] = p
        records.append(m)
        print(f"  {name:46s} | SSE: {m['sse']:9.4f} | Delta: {m['delta_sse']:+8.4f} | R2: {m['r2']:.6f} | W/L: {w:3d}/{l:3d}")
        
    df_res = pd.DataFrame(records)
    out_csv = "results/stage97/STAGE97_INFORMATION_CEILING.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nInformation ceiling results saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
