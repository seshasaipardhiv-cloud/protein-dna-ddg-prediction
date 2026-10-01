"""
Stage 84 - Script 04: Target-Domain Dynamic Physical Features
Implements Parts 9 & 10:
  - Extracts multi-state conformational dynamics for both source and target domains without labels:
      * RMSD transition (WT -> Raw, Raw -> Relaxed, WT -> Relaxed)
      * Backbone relaxation intensity
      * Ensemble mean and variance of displacements
      * Interface contact occupancy & rewiring
Outputs:
  results/stage84/STAGE84_DYNAMIC_TARGET_FEATURES.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 04: Target-Domain Dynamic Features ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_fnd = pd.read_csv("results/stage79/STAGE79_FOUNDATION_DELTA_FEATURES.csv")
    df_tr79 = pd.read_csv("results/stage79/STAGE79_DYNAMIC_TRANSITIONS.csv")
    
    # Merge
    df = pd.merge(df_dyn, df_fnd[['entry_idx', 'split', 'delta_z_raw_relax', 'delta_z_wt_relax', 'v_ensemble']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_tr79[['entry_idx', 'split', 'relaxation_intensity', 'relaxation_efficiency', 'dissipation_energy_proxy']], on=['entry_idx', 'split'])
    
    records = []
    for idx, row in df.iterrows():
        rmsd_raw_rel = float(row.get('rmsd_raw_relaxed', 0.0))
        rmsd_wt_rel = float(row.get('rmsd_wt_relaxed', 0.0))
        mean_disp = float(row.get('ensemble_mean_disp', rmsd_raw_rel))
        var_disp = float(row.get('ensemble_var_disp', 0.0))
        clash_rel = float(row.get('clash_relief', 0.0))
        occ_wt = float(row.get('contact_occupancy_wt', 0.5))
        d_occ = float(row.get('delta_contact_occupancy', 0.0))
        relax_int = float(row.get('structural_relaxation_intensity', 0.0))
        dissip = float(row.get('dissipation_energy_proxy', 0.0))
        
        # Invariant local dynamic features
        dyn_relaxation_ratio = rmsd_raw_rel / (abs(rmsd_wt_rel) + 0.05)
        dyn_contact_stability = occ_wt * (1.0 - min(1.0, abs(d_occ)))
        dyn_energy_dissipation = dissip * relax_int
        
        records.append({
            'entry_idx': row['entry_idx'],
            'split': row['split'],
            'mutation_key': row['mutation_key'],
            'complex_id': row['complex_id'],
            'pdb_id': row['pdb_id'],
            'wild_type': row['wild_type'],
            'mutant': row['mutant'],
            'dyn_rmsd_raw_relaxed': rmsd_raw_rel,
            'dyn_mean_disp': mean_disp,
            'dyn_var_disp': var_disp,
            'dyn_clash_relief': clash_rel,
            'dyn_contact_occupancy_wt': occ_wt,
            'dyn_delta_contact_occupancy': d_occ,
            'dyn_relaxation_intensity': relax_int,
            'dyn_relaxation_ratio': dyn_relaxation_ratio,
            'dyn_contact_stability': dyn_contact_stability,
            'dyn_energy_dissipation': dyn_energy_dissipation
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage84/STAGE84_DYNAMIC_TARGET_FEATURES.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Extracted target-domain dynamic features for {len(df_out)} rows.")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()
