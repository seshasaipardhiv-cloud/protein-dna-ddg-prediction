"""
Stage 95 - Script 10: Mandatory Negative Controls (Controls A through G)
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate 7 mandatory negative control experiments:
- Control A: Randomize complex-level transferability labels (permuted z_C)
- Control B: Shuffle complex structural descriptors between complexes
- Control C: Wrong-complex mechanism gate (shifted complex alignments)
- Control D: Uniform random gate in [0, 1]
- Control E: Always-correct policy (G_C = 1.0 everywhere)
- Control F: Never-correct policy (G_C = 0.0 everywhere = Stage 76 baseline)
- Control G: Stage 94's original mutation-level expected utility gate

Outputs:
- results/stage95/STAGE95_NEGATIVE_CONTROLS.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold
from scipy.stats import pearsonr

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
    print("STAGE 95 - STEP 10: MANDATORY NEGATIVE CONTROLS EXPERIMENT")
    print("=" * 80)
    
    meta_path = "results/stage95/STAGE95_TRANSFERABILITY_META.csv"
    oof_s95_path = "results/stage95/STAGE95_OOF_PREDICTIONS.csv"
    s94_oof_path = "results/stage94/STAGE94_OOF_PREDICTIONS.csv"
    mut_path = "results/stage95/stage95_mutation_episodes.parquet"
    
    df_meta = pd.read_csv(meta_path)
    df_s95 = pd.read_csv(oof_s95_path)
    df_s94 = pd.read_csv(s94_oof_path)
    df_mut = pd.read_parquet(mut_path)
    
    context_cols = [
        'total_atoms', 'protein_residues', 'dna_residues', 'interface_residues', 'interface_ratio',
        'close_contacts_4A', 'contact_density', 'mean_interface_dist',
        'iface_charged_frac', 'iface_hydrophobic_frac', 'iface_aromatic_frac', 'iface_polar_frac',
        'mech_frac_base_readout', 'mech_frac_phosphate', 'mech_frac_electrostatic',
        'mech_frac_packing', 'mech_frac_steric', 'mech_frac_structural', 'mech_frac_non_interface',
        'mean_mech_strength', 'max_mech_strength', 'mean_buried_vol_loss', 'mean_debye_field',
        'mean_burial_frac', 'mean_dna_proximity', 'mean_crowding', 'std_mech_strength'
    ]
    
    X = df_meta[context_cols].values
    z = df_meta['transfer_success_z_C'].values
    y_true = df_s95["y_true"].values
    y_s76 = df_s95["y_stage76"].values
    c_cand = df_s95["c_candidate"].values
    
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s76 = float(np.sum((y_true - y_s76) ** 2))
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    np.random.seed(42)
    
    # Control A: Randomize complex-level transferability labels
    z_perm = np.random.permutation(z)
    g_ctrl_A = np.zeros(len(df_meta))
    for tr, val in kf.split(X):
        rf = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=15, random_state=42)
        rf.fit(X[tr], z_perm[tr])
        g_ctrl_A[val] = rf.predict_proba(X[val])[:, 1]
    comp_map_A = dict(zip(df_meta["complex_id"], g_ctrl_A))
    pred_ctrl_A = y_s76 + c_cand * df_s95["complex_id"].map(comp_map_A).values
    
    # Control B: Shuffle complex structural descriptors
    X_shuff = np.random.permutation(X)
    g_ctrl_B = np.zeros(len(df_meta))
    for tr, val in kf.split(X_shuff):
        rf = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=15, random_state=42)
        rf.fit(X_shuff[tr], z[tr])
        g_ctrl_B[val] = rf.predict_proba(X_shuff[val])[:, 1]
    comp_map_B = dict(zip(df_meta["complex_id"], g_ctrl_B))
    pred_ctrl_B = y_s76 + c_cand * df_s95["complex_id"].map(comp_map_B).values
    
    # Control C: Wrong-complex mechanism gate (cyclically permuted complex assignments)
    g_ctrl_C = np.roll(df_s95["G_C_effective"].values, 200)
    pred_ctrl_C = y_s76 + c_cand * g_ctrl_C
    
    # Control D: Uniform random gate in [0, 1]
    g_ctrl_D = np.random.uniform(0.0, 1.0, size=len(df_s95))
    pred_ctrl_D = y_s76 + c_cand * g_ctrl_D
    
    # Control E: Always-correct policy (G_C = 1.0 everywhere)
    pred_ctrl_E = y_s76 + c_cand
    
    # Control F: Never-correct policy (Stage 76 baseline)
    pred_ctrl_F = y_s76
    
    # Control G: Stage 94 original mutation-level gate
    pred_ctrl_G = df_s94["y_stage94"].values
    
    # Full Stage 95 Proposed Policy
    pred_s95 = df_s95["y_stage95"].values
    
    controls = {
        "Control_A_Randomized_Labels": pred_ctrl_A,
        "Control_B_Shuffled_Descriptors": pred_ctrl_B,
        "Control_C_Wrong_Complex_Gate": pred_ctrl_C,
        "Control_D_Uniform_Random_Gate": pred_ctrl_D,
        "Control_E_Always_Correct": pred_ctrl_E,
        "Control_F_Never_Correct_Stage76": pred_ctrl_F,
        "Control_G_Stage94_Original_Gate": pred_ctrl_G,
        "Proposed_Stage95_Hierarchical": pred_s95
    }
    
    records = []
    for name, pred in controls.items():
        res = y_true - pred
        sse = float(np.sum(res ** 2))
        delta_sse = sse - sse_s76
        r2 = float(1.0 - sse / sst)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mae = float(np.mean(np.abs(res)))
        r_val, _ = pearsonr(y_true, pred)
        
        records.append({
            "control": name,
            "sse": round(sse, 4),
            "delta_sse_vs_s76": round(delta_sse, 4),
            "delta_sse_vs_s94": round(sse - float(np.sum((y_true - pred_ctrl_G)**2)), 4),
            "r2": round(r2, 6),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "pearson_r": round(r_val, 4)
        })
        
    df_ctrl = pd.DataFrame(records)
    out_csv = "results/stage95/STAGE95_NEGATIVE_CONTROLS.csv"
    df_ctrl.to_csv(out_csv, index=False)
    
    print("\n[MANDATORY NEGATIVE CONTROLS RESULTS]")
    print(df_ctrl.to_string(index=False))
    print(f"\nSaved negative controls table: -> {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
