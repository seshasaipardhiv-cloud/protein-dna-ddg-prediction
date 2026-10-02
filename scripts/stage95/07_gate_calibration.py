"""
Stage 95 - Script 07: Hierarchical Gate Calibration & 3-Action Abstention Engine
Author: Antigravity AI
Date: October 2026

Mission:
Calibrate the hierarchical distribution-aware transfer gate:
G_C = G_meta(C) * G_domain(C)
and implement the 3-state continuous action engine:
1. FULL_CORRECTION    : G_C >= tau_full (strong evidence of transferable mechanism)
2. PARTIAL_CORRECTION : tau_base < G_C < tau_full (continuous proportional modulation)
3. BASELINE           : G_C <= tau_base (insufficient transfer evidence, defer to Stage 76)

All thresholds calibrated strictly within 5-fold cross-validation on development episodes.
Outputs:
- results/stage95/STAGE95_GATE_CALIBRATION.csv
- results/stage95/stage95_calibrated_gates.parquet
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

MECHANISMS = [
    'base_readout',
    'phosphate_contact',
    'packing_cavity',
    'electrostatic',
    'structural_coupling',
    'steric_disruption'
]

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 07: HIERARCHICAL GATE CALIBRATION & 3-ACTION ENGINE")
    print("=" * 80)
    
    meta_path = "results/stage95/STAGE95_TRANSFERABILITY_META.csv"
    shift_path = "results/stage95/STAGE95_DOMAIN_SHIFT.csv"
    oof_meta_path = "results/stage95/stage95_meta_model_oof.parquet"
    oof_mech_path = "results/stage95/stage95_mech_gates_oof.parquet"
    mut_path = "results/stage95/stage95_mutation_episodes.parquet"
    
    df_meta = pd.read_csv(meta_path)
    df_shift = pd.read_csv(shift_path)
    df_oof_meta = pd.read_parquet(oof_meta_path)
    df_oof_mech = pd.read_parquet(oof_mech_path)
    df_mut = pd.read_parquet(mut_path)
    
    df_dev_shift = df_shift[df_shift["cohort"] == "DEVELOPMENT"].copy()
    
    # Merge dev gate components
    df_dev_gates = pd.merge(df_oof_meta[["complex_id", "gate_Model_D_RandomForest", "utility_U_C", "transfer_success_z_C"]],
                            df_dev_shift[["complex_id", "gate_domain_support", "mahalanobis_dist"]],
                            on="complex_id")
    df_dev_gates = pd.merge(df_dev_gates, df_oof_mech, on="complex_id")
    
    g_meta = df_dev_gates["gate_Model_D_RandomForest"].values
    g_dom = df_dev_gates["gate_domain_support"].values
    g_raw = g_meta * g_dom
    df_dev_gates["G_C_raw"] = g_raw
    
    # Calibrate thresholds using 5-fold cross-validation on complexes
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    calibrated_actions = np.empty(len(df_dev_gates), dtype=object)
    calibrated_effective_weights = np.zeros(len(df_dev_gates))
    
    fold_calibration_records = []
    
    for f_idx, (tr_idx, val_idx) in enumerate(kf.split(df_dev_gates)):
        tr_comps = set(df_dev_gates.iloc[tr_idx]["complex_id"])
        val_comps = set(df_dev_gates.iloc[val_idx]["complex_id"])
        
        m_tr_mut = df_mut["complex_id"].isin(tr_comps)
        df_mut_tr = df_mut[m_tr_mut].copy()
        
        df_gates_tr = df_dev_gates.iloc[tr_idx]
        g_c_tr = df_gates_tr["G_C_raw"].values
        comp_map_gc = dict(zip(df_gates_tr["complex_id"], g_c_tr))
        
        # Grid search on training complexes only
        y_true_tr = df_mut_tr["y_true"].values
        y_s76_tr = df_mut_tr["y_stage76"].values
        
        best_sse_tr = 1e9
        best_tb, best_tf = 0.15, 0.50
        
        for tb in [0.10, 0.15, 0.20, 0.25]:
            for tf in [0.45, 0.50, 0.55, 0.60]:
                if tb >= tf:
                    continue
                w_tr = np.where(g_c_tr <= tb, 0.0, np.where(g_c_tr >= tf, 1.0, g_c_tr))
                w_map = dict(zip(df_gates_tr["complex_id"], w_tr))
                
                c_test = np.zeros(len(df_mut_tr))
                for m in MECHANISMS:
                    c_test += df_mut_tr["complex_id"].map(w_map).values * \
                              df_mut_tr["complex_id"].map(dict(zip(df_gates_tr["complex_id"], df_gates_tr[f"gate_{m}"]))).values * \
                              df_mut_tr[f"c_{m}"].values
                sse_test = np.sum((y_true_tr - (y_s76_tr + c_test)) ** 2)
                if sse_test < best_sse_tr:
                    best_sse_tr = sse_test
                    best_tb, best_tf = tb, tf
                    
        fold_calibration_records.append({
            "fold": f_idx,
            "optimal_tau_base": best_tb,
            "optimal_tau_full": best_tf,
            "train_sse": round(best_sse_tr, 4)
        })
        
        # Apply optimal training thresholds to validation fold
        for v in val_idx:
            val_comp = df_dev_gates.iloc[v]["complex_id"]
            val_g = df_dev_gates.iloc[v]["G_C_raw"]
            if val_g <= best_tb:
                calibrated_actions[v] = "BASELINE"
                calibrated_effective_weights[v] = 0.0
            elif val_g >= best_tf:
                calibrated_actions[v] = "FULL_CORRECTION"
                calibrated_effective_weights[v] = 1.0
            else:
                calibrated_actions[v] = "PARTIAL_CORRECTION"
                calibrated_effective_weights[v] = val_g
                
    df_dev_gates["action_state"] = calibrated_actions
    df_dev_gates["G_C_effective"] = calibrated_effective_weights
    
    # Summary of calibrated action decisions
    n_base = int(np.sum(calibrated_actions == "BASELINE"))
    n_part = int(np.sum(calibrated_actions == "PARTIAL_CORRECTION"))
    n_full = int(np.sum(calibrated_actions == "FULL_CORRECTION"))
    
    print("\n[DEVELOPMENT 3-ACTION DISTRIBUTION ACROSS 258 COMPLEXES]")
    print(f"  BASELINE (Deferred to Stage 76): {n_base} ({n_base/len(df_dev_gates)*100:.1f}%)")
    print(f"  PARTIAL_CORRECTION (Modulated):   {n_part} ({n_part/len(df_dev_gates)*100:.1f}%)")
    print(f"  FULL_CORRECTION (High Confidence):{n_full} ({n_full/len(df_dev_gates)*100:.1f}%)")
    
    # Compute resulting Development SSE
    df_merged = pd.merge(df_mut, df_dev_gates[["complex_id", "action_state", "G_C_effective", "G_C_raw"] + [f"gate_{m}" for m in MECHANISMS]], on="complex_id")
    
    y_true = df_merged["y_true"].values
    y_s76 = df_merged["y_stage76"].values
    
    c_final = np.zeros(len(df_merged))
    for m in MECHANISMS:
        c_final += df_merged["G_C_effective"].values * df_merged[f"gate_{m}"].values * df_merged[f"c_{m}"].values
        
    y_final = y_s76 + c_final
    sse_s76 = float(np.sum((y_true - y_s76) ** 2))
    sse_final = float(np.sum((y_true - y_final) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    delta_sse = sse_final - sse_s76
    r2_s76 = float(1.0 - sse_s76 / sst)
    r2_final = float(1.0 - sse_final / sst)
    mae_s76 = float(np.mean(np.abs(y_true - y_s76)))
    mae_final = float(np.mean(np.abs(y_true - y_final)))
    
    print(f"\n[CALIBRATED HIERARCHICAL GATE DEV METRICS]")
    print(f"  Stage 76 Baseline SSE:       {sse_s76:.4f} (R2 = {r2_s76:.6f}, MAE = {mae_s76:.4f})")
    print(f"  Stage 95 Calibrated Dev SSE: {sse_final:.4f} (R2 = {r2_final:.6f}, MAE = {mae_final:.4f})")
    print(f"  Delta SSE:                   {delta_sse:+.4f}")
    print(f"  Delta R2:                    {r2_final - r2_s76:+.6f}")
    print(f"  Delta MAE:                   {mae_final - mae_s76:+.4f}")
    
    # Save calibration summary
    df_cal_summary = pd.DataFrame(fold_calibration_records)
    out_cal_csv = "results/stage95/STAGE95_GATE_CALIBRATION.csv"
    df_cal_summary.to_csv(out_cal_csv, index=False)
    
    out_gates_parquet = "results/stage95/stage95_calibrated_gates.parquet"
    df_dev_gates.to_parquet(out_gates_parquet, index=False)
    
    print(f"\nSaved calibration tables:")
    print(f"  - {out_cal_csv}")
    print(f"  - {out_gates_parquet}")
    print("=" * 80)

if __name__ == "__main__":
    main()
