#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 07: CONFORMATIONAL ENTROPY & LOCAL-TO-GLOBAL COUPLING
Author: Antigravity AI
Date: October 2026

Mission:
Compute conformational entropy proxies and local-to-global conformational coupling:
  1. Sidechain Torsional Entropy (Delta S_chi):
     - Boltzmann rotamer count: S_chi = k_B * ln(N_rotamer)
     - Delta S_chi = k_B * ln(N_rot_MUT / N_rot_WT)
     - Modulated by local burial fraction (burial restricts rotameric freedom).
  2. DNA Conformational Entropy (Delta S_DNA):
     - Gaussian entropy proxy from ensemble covariance of groove, roll, and twist:
       Delta S_DNA = 0.5 * [ln(var_MUT / var_WT)]
  3. Interface Flexibility Entropy (Delta S_interface):
     - Entropy change from interface contact distance variance.
  4. Local-to-Global Conformational Coupling (C_prop):
     - Local ensemble change: R_local
     - Global ensemble change: R_global (DNA deformation + long-range electrostatics)
     - Coupling ratio: C_prop = R_global / (R_local + eps)
     - Directed coupling impact: signed by perturbation direction.
  5. Mathematical Invariance:
     - All Delta S features strictly reverse sign under MUT -> WT.
     - Coupling magnitude C_prop serves as symmetric context gate.

Output:
  - results/stage99/STAGE99_ENTROPY_FEATURES.parquet
"""

import os
import json
import numpy as np
import pandas as pd

# Rotamer counts from Dunbrack rotamer library
ROTAMER_COUNTS = {
    'ALA': 1, 'CYS': 3, 'ASP': 9, 'GLU': 27, 'PHE': 6,
    'GLY': 1, 'HIS': 9, 'ILE': 9, 'LYS': 81, 'LEU': 9,
    'MET': 27, 'ASN': 9, 'PRO': 2, 'GLN': 27, 'ARG': 81,
    'SER': 3, 'THR': 3, 'VAL': 3, 'TRP': 9, 'TYR': 6
}

AA1_TO_3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'E': 'GLU', 'Q': 'GLN', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

KB = 0.001987  # kcal / (mol * K)
T = 298.15     # K (kB * T ~ 0.592 kcal/mol)

def main():
    print("=" * 80)
    print("STAGE 99 - SCRIPT 07: CONFORMATIONAL ENTROPY & COUPLING")
    print("=" * 80)
    
    op_path = "results/stage98/STAGE98_OPERATOR_CHANNELS.parquet"
    wt_path = "results/stage99/STAGE99_WT_ENSEMBLE.parquet"
    mut_path = "results/stage99/STAGE99_MUT_ENSEMBLE.parquet"
    assert os.path.exists(op_path), f"Missing {op_path}"
    assert os.path.exists(wt_path), f"Missing {wt_path}"
    assert os.path.exists(mut_path), f"Missing {mut_path}"
    
    df_op = pd.read_parquet(op_path)
    df_wt = pd.read_parquet(wt_path)
    df_mut = pd.read_parquet(mut_path)
    n_mut = len(df_op)
    print(f"Loaded master datasets: {n_mut} mutations.")
    
    records = []
    
    for i in range(n_mut):
        mid = df_op.loc[i, "mutation_identifier"]
        cohort = df_op.loc[i, "cohort"]
        cid = df_op.loc[i, "complex_id"]
        pid = df_op.loc[i, "pdb_id"]
        wt = str(df_op.loc[i, "wild_type"]).upper()
        mut = str(df_op.loc[i, "mutant"]).upper()
        
        wt3 = AA1_TO_3.get(wt, 'ALA')
        mut3 = AA1_TO_3.get(mut, 'ALA')
        n_rot_wt = ROTAMER_COUNTS.get(wt3, 1)
        n_rot_mut = ROTAMER_COUNTS.get(mut3, 1)
        
        # Burial restricts sidechain flexibility
        b_wt = df_wt.loc[i, "wt_ens_burial_mean"]
        b_mut = df_mut.loc[i, "mut_ens_burial_mean"]
        b_avg = 0.5 * (b_wt + b_mut)
        
        # 1. Sidechain Torsional Entropy (Delta S_chi in kcal/mol at 298K)
        # S = kB * T * (1 - 0.7 * burial) * ln(N_rot)
        s_chi_wt = (KB * T) * (1.0 - 0.7 * b_wt) * np.log(max(1, n_rot_wt))
        s_chi_mut = (KB * T) * (1.0 - 0.7 * b_mut) * np.log(max(1, n_rot_mut))
        d_s_chi = s_chi_mut - s_chi_wt
        
        # 2. DNA Conformational Entropy (Delta S_DNA)
        var_g_wt = df_wt.loc[i, "wt_ens_groove_std"] ** 2
        var_g_mut = df_mut.loc[i, "mut_ens_groove_std"] ** 2
        var_r_wt = df_wt.loc[i, "wt_ens_roll_std"] ** 2
        var_r_mut = df_mut.loc[i, "mut_ens_roll_std"] ** 2
        var_t_wt = df_wt.loc[i, "wt_ens_twist_std"] ** 2
        var_t_mut = df_mut.loc[i, "mut_ens_twist_std"] ** 2
        
        # Gaussian differential entropy: 0.5 * ln(var_mut / var_wt)
        d_s_dna_groove = 0.5 * (KB * T) * np.log((var_g_mut + 1e-4) / (var_g_wt + 1e-4))
        d_s_dna_roll = 0.5 * (KB * T) * np.log((var_r_mut + 1e-4) / (var_r_wt + 1e-4))
        d_s_dna_twist = 0.5 * (KB * T) * np.log((var_t_mut + 1e-4) / (var_t_wt + 1e-4))
        d_s_dna_total = d_s_dna_groove + d_s_dna_roll + d_s_dna_twist
        
        # 3. Interface Flexibility Entropy (Delta S_interface)
        var_c_wt = df_wt.loc[i, "wt_ens_base_dist_std"] ** 2 + df_wt.loc[i, "wt_ens_phos_dist_std"] ** 2
        var_c_mut = df_mut.loc[i, "mut_ens_base_dist_std"] ** 2 + df_mut.loc[i, "mut_ens_phos_dist_std"] ** 2
        d_s_interface = 0.5 * (KB * T) * np.log((var_c_mut + 1e-4) / (var_c_wt + 1e-4))
        
        # Total conformational entropy change: -T * Delta S
        # Thermodynamic contribution to free energy: Delta G_entropy = -Delta S
        d_g_entropy = -(d_s_chi + d_s_dna_total + d_s_interface)
        
        # 4. Local-to-Global Coupling
        d_mu_base = df_mut.loc[i, "mut_ens_base_dist_mean"] - df_wt.loc[i, "wt_ens_base_dist_mean"]
        d_mu_phos = df_mut.loc[i, "mut_ens_phos_dist_mean"] - df_wt.loc[i, "wt_ens_phos_dist_mean"]
        d_mu_burial = df_mut.loc[i, "mut_ens_burial_mean"] - df_wt.loc[i, "wt_ens_burial_mean"]
        
        d_mu_groove = df_mut.loc[i, "mut_ens_groove_mean"] - df_wt.loc[i, "wt_ens_groove_mean"]
        d_mu_roll = df_mut.loc[i, "mut_ens_roll_mean"] - df_wt.loc[i, "wt_ens_roll_mean"]
        d_mu_elec = df_mut.loc[i, "mut_ens_elec_mean"] - df_wt.loc[i, "wt_ens_elec_mean"]
        
        r_local = np.sqrt(d_mu_base**2 + d_mu_phos**2 + (5.0 * d_mu_burial)**2)
        r_global = np.sqrt(d_mu_groove**2 + (0.5 * d_mu_roll)**2 + d_mu_elec**2)
        c_prop = float(r_global / (r_local + 0.15))
        
        # Signed directed coupling propagation
        signed_dir = np.sign(d_mu_base + 0.1 * np.sign(d_mu_base))
        d_prop_directed = float(signed_dir * r_global)
        
        row = {
            "mutation_identifier": mid,
            "cohort": cohort,
            "complex_id": cid,
            "pdb_id": pid,
            # Signed Transition Features (Antisymmetric)
            "trans_delta_entropy_s_chi": float(d_s_chi),
            "trans_delta_entropy_s_dna_groove": float(d_s_dna_groove),
            "trans_delta_entropy_s_dna_roll": float(d_s_dna_roll),
            "trans_delta_entropy_s_dna_twist": float(d_s_dna_twist),
            "trans_delta_entropy_s_dna_total": float(d_s_dna_total),
            "trans_delta_entropy_s_interface": float(d_s_interface),
            "trans_delta_entropy_dg_proxy": float(d_g_entropy),
            "trans_delta_coupling_propagation_directed": float(d_prop_directed),
            # Context Features (Symmetric baseline / gate)
            "ctx_entropy_wt_s_chi": float(s_chi_wt),
            "ctx_entropy_r_local": float(r_local),
            "ctx_entropy_r_global": float(r_global),
            "ctx_entropy_c_prop": float(c_prop)
        }
        records.append(row)
        
    df_ent = pd.DataFrame(records)
    out_path = "results/stage99/STAGE99_ENTROPY_FEATURES.parquet"
    df_ent.to_parquet(out_path, index=False)
    
    print(f"\nSuccessfully generated entropy features: {df_ent.shape}")
    print(f"Saved to {out_path}")
    trans_cols = [c for c in df_ent.columns if c.startswith("trans_delta_")]
    print(f"Total signed entropy transition features: {len(trans_cols)}")
    ctx_cols = [c for c in df_ent.columns if c.startswith("ctx_entropy_")]
    print(f"Total context baseline entropy features: {len(ctx_cols)}")
    print("=" * 80)

if __name__ == "__main__":
    main()
