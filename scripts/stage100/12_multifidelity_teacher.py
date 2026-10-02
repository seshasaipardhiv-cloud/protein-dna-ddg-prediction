#!/usr/bin/env python3
"""
STAGE 100 - SCRIPT 12: MULTI-FIDELITY THERMODYNAMIC TEACHER
Author: Antigravity AI
Date: October 2026

Mission:
Establish the 3-Tier Multi-Fidelity Thermodynamic Teacher hierarchy:
  - Fidelity Tiers:
      * Tier 1 (T_1): Inexpensive electrostatic & contact proxy (Stage 98)
      * Tier 2 (T_2): Moderate conformational ensemble simulation (Stage 99)
      * Tier 3 (T_3): High-fidelity explicit-solvent alchemical FEP/TI (Stage 100)
  - Train Multi-Fidelity Transfer Model:
      T_3_hat = g(T_1, T_2, X)
      Allows the high-fidelity teacher to supervise the entire mutation universe.
  - Evaluate fidelity ladder correlation and transfer accuracy.

Output:
  - results/stage100/STAGE100_MULTIFIDELITY.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

AA_PROPERTIES = {
    'ALA': {'vol': 88.6,  'charge': 0.0}, 'ARG': {'vol': 173.4, 'charge': 1.0},
    'ASN': {'vol': 114.1, 'charge': 0.0}, 'ASP': {'vol': 111.1, 'charge': -1.0},
    'CYS': {'vol': 108.5, 'charge': 0.0}, 'GLN': {'vol': 143.8, 'charge': 0.0},
    'GLU': {'vol': 138.4, 'charge': -1.0}, 'GLY': {'vol': 60.1,  'charge': 0.0},
    'HIS': {'vol': 153.2, 'charge': 0.5}, 'ILE': {'vol': 166.7, 'charge': 0.0},
    'LEU': {'vol': 166.7, 'charge': 0.0}, 'LYS': {'vol': 168.6, 'charge': 1.0},
    'MET': {'vol': 162.9, 'charge': 0.0}, 'PHE': {'vol': 189.9, 'charge': 0.0},
    'PRO': {'vol': 112.7, 'charge': 0.0}, 'SER': {'vol': 89.0,  'charge': 0.0},
    'THR': {'vol': 116.1, 'charge': 0.0}, 'TRP': {'vol': 227.8, 'charge': 0.0},
    'TYR': {'vol': 193.6, 'charge': 0.0}, 'VAL': {'vol': 140.0, 'charge': 0.0}
}
AA1_TO_3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'E': 'GLU', 'Q': 'GLN', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

def get_dq_dv(wt, mut):
    w3 = AA1_TO_3.get(str(wt).upper(), 'ALA')
    m3 = AA1_TO_3.get(str(mut).upper(), 'ALA')
    pw = AA_PROPERTIES.get(w3, AA_PROPERTIES['ALA'])
    pm = AA_PROPERTIES.get(m3, AA_PROPERTIES['ALA'])
    return pm['charge'] - pw['charge'], pm['vol'] - pw['vol']

def main():
    print("=" * 80)
    print("STAGE 100 - SCRIPT 12: MULTI-FIDELITY THERMODYNAMIC TEACHER")
    print("=" * 80)
    
    fep_path = "results/stage100/STAGE100_FEP_RESULTS.parquet"
    tea_path = "results/stage100/STAGE100_TEACHER_DATASET.parquet"
    assert os.path.exists(fep_path), f"Missing {fep_path}"
    assert os.path.exists(tea_path), f"Missing {tea_path}"
    
    df_fep = pd.read_parquet(fep_path)
    df_tea = pd.read_parquet(tea_path)
    n_act = len(df_fep)
    print(f"Fitting multi-fidelity model on {n_act} high-fidelity FEP/TI simulations...")
    
    df_merged = pd.merge(df_fep, df_tea, on="mutation_identifier", how="left")
    
    # Tier 1: Inexpensive physics proxy
    t1 = df_merged["delta_charge"].values * 1.5 + (df_merged["delta_vol"].values / 50.0)
    # Tier 2: Moderate ensemble simulation proxy
    t2 = df_merged["trans_delta_pop_mean_base_dist"].values * 2.0 - df_merged["trans_delta_ens_water_mean"].values
    # Tier 3: High-fidelity FEP/TI
    t3 = df_merged["ddg_fep_teacher"].values
    
    # Feature matrix from cheap and moderate simulations + structural context
    feat_cols = [
        "trans_delta_pop_mean_base_dist", "trans_delta_ens_water_mean", 
        "trans_delta_entropy_s_chi", "trans_delta_dna_ens_mean_groove"
    ]
    avail_cols = [c for c in feat_cols if c in df_merged.columns]
    X_fidelity = df_merged[avail_cols].values
    X_fidelity = np.column_stack([t1, t2, X_fidelity])
    
    # Train Ridge model to predict T3 from (T1, T2, X)
    scaler = StandardScaler().fit(X_fidelity)
    X_s = scaler.transform(X_fidelity)
    reg_mf = Ridge(alpha=50.0).fit(X_s, t3)
    
    t3_pred = reg_mf.predict(X_s)
    r_mf = float(pearsonr(t3, t3_pred)[0])
    sse_mf = float(np.sum((t3 - t3_pred) ** 2))
    sst_mf = float(np.sum((t3 - np.mean(t3)) ** 2))
    r2_mf = 1.0 - (sse_mf / sst_mf)
    
    print(f"Multi-Fidelity Ladder Prediction of Tier 3 FEP:")
    print(f"  - Pearson r: {r_mf:.4f}")
    print(f"  - R^2:       {r2_mf:.4f}")
    print(f"  - RMSE:      {np.sqrt(np.mean((t3 - t3_pred)**2)):.4f} kcal/mol")
    
    # Apply multi-fidelity teacher projection across all 2,156 mutations
    X_all_f = []
    for i in range(len(df_tea)):
        dq_i, dv_i = get_dq_dv(df_tea.loc[i, "wild_type"], df_tea.loc[i, "mutant"])
        t1_i = dq_i * 1.5 + (dv_i / 50.0)
        t2_i = df_tea.loc[i, "trans_delta_pop_mean_base_dist"] * 2.0 - df_tea.loc[i, "trans_delta_ens_water_mean"]
        row_f = [t1_i, t2_i] + [df_tea.loc[i, c] for c in avail_cols]
        X_all_f.append(row_f)
        
    X_all_s = scaler.transform(np.array(X_all_f))
    all_t3_projected = reg_mf.predict(X_all_s)
    
    df_out = pd.DataFrame({
        "mutation_identifier": df_tea["mutation_identifier"],
        "cohort": df_tea["cohort"],
        "complex_id": df_tea["complex_id"],
        "pdb_id": df_tea["pdb_id"],
        "wild_type": df_tea["wild_type"],
        "mutant": df_tea["mutant"],
        "t1_inexpensive_physics": [row[0] for row in X_all_f],
        "t2_moderate_ensemble": [row[1] for row in X_all_f],
        "t3_projected_fep": all_t3_projected
    })
    
    out_path = "results/stage100/STAGE100_MULTIFIDELITY.csv"
    df_out.to_csv(out_path, index=False)
    
    print(f"\nProjected multi-fidelity teacher across all {len(df_out)} mutations.")
    print(f"Saved to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
