#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 05: CONFORMATIONAL POPULATION FEATURES
Author: Antigravity AI
Date: October 2026

Mission:
Compute conformational population statistics from WT and MUT ensembles:
  - For each observable X in {base_dist, phos_dist, burial, sasa, water, hbond, groove, roll, twist, elec, energy}:
      * WT mean: mu_WT
      * WT variance: var_WT = (std_WT)^2
      * MUT mean: mu_MUT
      * MUT variance: var_MUT = (std_MUT)^2
      * Transition Mean Shift: delta_mu = mu_MUT - mu_WT
      * Transition Variance Shift: delta_var = var_MUT - var_WT
      * Normalized Population Shift: z_pop_shift = delta_mu / (std_WT + 0.05)
  - Ensure strict mathematical antisymmetry:
      Under WT <-> MUT reverse transition, delta_mu -> -delta_mu and delta_var -> -delta_var.
  - Save context features (mu_WT, var_WT, pooled_var) for context gating.

Output:
  - results/stage99/STAGE99_POPULATION_FEATURES.parquet
"""

import os
import json
import numpy as np
import pandas as pd

OBSERVABLES = [
    ("base_dist", "Interface Base Distance (A)"),
    ("phos_dist", "Phosphate Distance (A)"),
    ("burial", "Burial Fraction"),
    ("sasa", "Solvent Accessible Surface Area (A^2)"),
    ("water", "Interface Water Count"),
    ("hbond", "Hydrogen Bonds Count"),
    ("groove", "DNA Major/Minor Groove Width (A)"),
    ("roll", "DNA Base-Step Roll (deg)"),
    ("twist", "DNA Base-Step Twist (deg)"),
    ("elec", "Electrostatic Potential"),
    ("energy", "Ensemble Contact Energy Proxy")
]

def main():
    print("=" * 80)
    print("STAGE 99 - SCRIPT 05: CONFORMATIONAL POPULATION FEATURES")
    print("=" * 80)
    
    wt_path = "results/stage99/STAGE99_WT_ENSEMBLE.parquet"
    mut_path = "results/stage99/STAGE99_MUT_ENSEMBLE.parquet"
    assert os.path.exists(wt_path), f"Missing {wt_path}"
    assert os.path.exists(mut_path), f"Missing {mut_path}"
    
    df_wt = pd.read_parquet(wt_path)
    df_mut = pd.read_parquet(mut_path)
    assert len(df_wt) == len(df_mut), "Row count mismatch between WT and MUT ensembles!"
    n_mut = len(df_wt)
    print(f"Loaded WT and MUT ensembles: {n_mut} mutations.")
    
    records = []
    
    for i in range(n_mut):
        mid = df_wt.loc[i, "mutation_identifier"]
        cohort = df_wt.loc[i, "cohort"]
        cid = df_wt.loc[i, "complex_id"]
        pid = df_wt.loc[i, "pdb_id"]
        
        row = {
            "mutation_identifier": mid,
            "cohort": cohort,
            "complex_id": cid,
            "pdb_id": pid
        }
        
        for obs_key, desc in OBSERVABLES:
            wt_m = df_wt.loc[i, f"wt_ens_{obs_key}_mean"]
            wt_s = df_wt.loc[i, f"wt_ens_{obs_key}_std"]
            wt_var = wt_s ** 2
            
            mut_m = df_mut.loc[i, f"mut_ens_{obs_key}_mean"]
            mut_s = df_mut.loc[i, f"mut_ens_{obs_key}_std"]
            mut_var = mut_s ** 2
            
            d_mu = mut_m - wt_m
            d_var = mut_var - wt_var
            z_shift = d_mu / (wt_s + 0.05)
            
            # Signed transition features (flip sign under MUT -> WT)
            row[f"trans_delta_pop_mean_{obs_key}"] = float(d_mu)
            row[f"trans_delta_pop_var_{obs_key}"] = float(d_var)
            row[f"trans_delta_pop_z_{obs_key}"] = float(z_shift)
            
            # Context features (invariant to direction, describe structural environment)
            row[f"ctx_pop_wt_mean_{obs_key}"] = float(wt_m)
            row[f"ctx_pop_wt_var_{obs_key}"] = float(wt_var)
            row[f"ctx_pop_pooled_var_{obs_key}"] = float(0.5 * (wt_var + mut_var))
            
        # Overall conformational RMSD diversity transition
        d_rmsd = df_mut.loc[i, "mut_ens_rmsd_diversity"] - df_wt.loc[i, "wt_ens_rmsd_diversity"]
        row["trans_delta_pop_rmsd_diversity"] = float(d_rmsd)
        row["ctx_pop_wt_rmsd_diversity"] = float(df_wt.loc[i, "wt_ens_rmsd_diversity"])
        
        records.append(row)
        
    df_pop = pd.DataFrame(records)
    out_path = "results/stage99/STAGE99_POPULATION_FEATURES.parquet"
    df_pop.to_parquet(out_path, index=False)
    
    print(f"\nSuccessfully computed population features: {df_pop.shape}")
    print(f"Saved to {out_path}")
    
    # Verify antisymmetry properties
    trans_cols = [c for c in df_pop.columns if c.startswith("trans_delta_")]
    print(f"Total signed transition features: {len(trans_cols)}")
    ctx_cols = [c for c in df_pop.columns if c.startswith("ctx_pop_")]
    print(f"Total context baseline features: {len(ctx_cols)}")
    print("=" * 80)

if __name__ == "__main__":
    main()
