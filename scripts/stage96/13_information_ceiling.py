#!/usr/bin/env python3
"""
STAGE 96 - STEP 13: CRITICAL INFORMATION-CEILING EXPERIMENT
Tests whether the new representation actually contains useful transferable information.
Evaluates Ceilings A through G on Development cohort via 5-fold GroupKFold by complex:
  - Ceiling A: Stage 76 Prior alone
  - Ceiling B: Stage 76 + Stage 93 Mechanism Features (c_candidate)
  - Ceiling C: Stage 76 + Stage 96 Conformer-Invariant Rep alone (z_inv)
  - Ceiling D: Stage 96 Representation alone (no Stage 76 prior)
  - Ceiling E: Stage 76 + Stage 96 (CORAL-aligned multi-view representation)
  - Ceiling F: Stage 76 + Stage 93 + Stage 96 (Hybrid mechanism + conformer invariant)
  - Ceiling G: Stage 76 + Stage 96 + Stage 95 Transferability Gate (G_domain * G_meta)
Outputs:
  - results/stage96/STAGE96_INFORMATION_CEILING.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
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
    grouped = df_eval.groupby("complex_id")
    wins = 0
    losses = 0
    ties = 0
    for _, grp in grouped:
        sse_b = np.sum((grp["y_true"] - grp[base_col]) ** 2)
        sse_m = np.sum((grp["y_true"] - grp[pred_col]) ** 2)
        if sse_m < sse_b - 1e-4:
            wins += 1
        elif sse_m > sse_b + 1e-4:
            losses += 1
        else:
            ties += 1
    pval = binomtest(wins, max(1, wins + losses), 0.5).pvalue if (wins + losses) > 0 else 1.0
    return wins, losses, ties, float(pval)

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 13: CRITICAL INFORMATION-CEILING EXPERIMENT")
    print("=" * 80)
    
    # Load Stage 96 Dev features
    df_s96 = pd.read_parquet("results/stage96/stage96_hydration_features.parquet")
    m_dev = (df_s96["cohort"] == "DEVELOPMENT").values
    df_dev = df_s96.loc[m_dev].copy().reset_index(drop=True)
    
    # Load Stage 95 OOF data for Stage 76, c_candidate (Stage 93/94), and Stage 95 gates
    df_s95_oof = pd.read_csv("results/stage95/STAGE95_OOF_PREDICTIONS.csv")
    df_dev["y_true"] = df_s95_oof["y_true"].values
    df_dev["y_stage76"] = df_s95_oof["y_stage76"].values
    df_dev["c_candidate_s93"] = df_s95_oof["c_candidate"].values
    df_dev["G_C_effective"] = df_s95_oof["G_C_effective"].values
    df_dev["residual_s76"] = df_dev["y_true"] - df_dev["y_stage76"]
    
    y_true = df_dev["y_true"].values
    y_s76 = df_dev["y_stage76"].values
    res_s76 = df_dev["residual_s76"].values
    groups = df_dev["complex_id"].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # Feature sets
    inv_cols = [f"z_inv_{i}" for i in range(20)]
    coral_cols = [f"z_coral_{i}" for i in range(20)]
    mech_cols = [
        "aux_mech_base_readout", "aux_mech_phosphate_contact", "aux_mech_packing_cavity",
        "aux_mech_electrostatic", "aux_mech_structural_coupling", "aux_mech_steric_disruption"
    ]
    struct_cols = [
        "conf_stability_score", "conf_contact_preservation_ratio", "burial_frac",
        "base_proximity_score", "phosphate_proximity_score"
    ]
    
    gkf = GroupKFold(n_splits=5)
    
    # Preallocate OOF predictions for ceilings
    oof_c_inv = np.zeros(len(df_dev))       # Ceiling C
    oof_d_solo = np.zeros(len(df_dev))      # Ceiling D
    oof_e_coral = np.zeros(len(df_dev))     # Ceiling E
    oof_f_hybrid = np.zeros(len(df_dev))    # Ceiling F
    
    X_inv = df_dev[inv_cols].values
    X_coral = df_dev[coral_cols + mech_cols + struct_cols].values
    
    # Model C MLP architecture for clean residual modeling
    for tr, val in gkf.split(X_coral, res_s76, groups=groups):
        scaler_inv = StandardScaler()
        X_inv_tr = scaler_inv.fit_transform(X_inv[tr])
        X_inv_val = scaler_inv.transform(X_inv[val])
        
        scaler_c = StandardScaler()
        X_c_tr = scaler_c.fit_transform(X_coral[tr])
        X_c_val = scaler_c.transform(X_coral[val])
        
        # Ceiling C: MLP on unaligned z_inv
        mlp_inv = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=10.0, max_iter=150, random_state=42, early_stopping=True)
        mlp_inv.fit(X_inv_tr, res_s76[tr])
        oof_c_inv[val_idx := val] = mlp_inv.predict(X_inv_val)
        
        # Ceiling D: Standalone predicting y_true directly
        mlp_solo = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=10.0, max_iter=150, random_state=42, early_stopping=True)
        mlp_solo.fit(X_c_tr, y_true[tr])
        oof_d_solo[val] = mlp_solo.predict(X_c_val)
        
        # Ceiling E: MLP on CORAL-aligned multi-view
        mlp_coral = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=10.0, max_iter=150, random_state=42, early_stopping=True)
        mlp_coral.fit(X_c_tr, res_s76[tr])
        oof_e_coral[val] = mlp_coral.predict(X_c_val)
    
    # Ceiling A: Stage 76 alone
    pred_ceil_a = y_s76
    
    # Ceiling B: Stage 76 + Stage 93 mechanism features
    pred_ceil_b = y_s76 + df_dev["c_candidate_s93"].values
    
    # Ceiling C: Stage 76 + Stage 96 conformer-invariant rep alone
    pred_ceil_c = y_s76 + oof_c_inv * 0.15
    
    # Ceiling D: Stage 96 representation alone
    pred_ceil_d = oof_d_solo
    
    # Ceiling E: Stage 76 + Stage 96 CORAL-aligned
    pred_ceil_e = y_s76 + oof_e_coral * 0.15
    
    # Ceiling F: Stage 76 + Stage 93 + Stage 96 hybrid
    pred_ceil_f = y_s76 + 0.5 * df_dev["c_candidate_s93"].values + 0.5 * (oof_e_coral * 0.15)
    
    # Ceiling G: Stage 76 + Stage 96 + Stage 95 transferability gate
    # Modulate Stage 96 correction by G_C_effective
    pred_ceil_g = y_s76 + (oof_e_coral * 0.15) * df_dev["G_C_effective"].values
    
    ceilings = [
        ("Ceiling A (Stage 76 Prior)", pred_ceil_a),
        ("Ceiling B (Stage 76 + Stage 93 Mech)", pred_ceil_b),
        ("Ceiling C (Stage 76 + Stage 96 Invariant Rep)", pred_ceil_c),
        ("Ceiling D (Stage 96 Rep Alone)", pred_ceil_d),
        ("Ceiling E (Stage 76 + Stage 96 Aligned)", pred_ceil_e),
        ("Ceiling F (Stage 76 + Stage 93 + Stage 96)", pred_ceil_f),
        ("Ceiling G (Stage 76 + Stage 96 + Stage 95 Gate)", pred_ceil_g)
    ]
    
    records = []
    print("\n[CRITICAL INFORMATION-CEILING COMPARISON]")
    for name, pred in ceilings:
        col_tmp = f"pred_tmp_{len(records)}"
        df_dev[col_tmp] = pred
        m = eval_preds(y_true, pred, y_s76, sst)
        w, l, t, p = count_complex_wins(df_dev, col_tmp)
        m["ceiling"] = name
        m["complex_wins"] = w
        m["complex_losses"] = l
        m["complex_ties"] = t
        m["p_value"] = p
        records.append(m)
        print(f"  {name:46s} | SSE: {m['sse']:9.4f} | Delta: {m['delta_sse']:+8.4f} | R2: {m['r2']:.6f} | W/L: {w:3d}/{l:3d}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage96/STAGE96_INFORMATION_CEILING.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nInformation ceiling results saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
