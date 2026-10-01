"""
Stage 84 - Script 05: Target-Domain Hydration Features
Implements Part 11:
  - Quantifies interfacial hydration and solvent reorganization across both source and target domains:
      * Delta hydration upon relaxation
      * Hydration reorganization intensity
      * Water-mediated hydrogen bond changes
      * Buried water proxy & hydration energy proxy
Outputs:
  results/stage84/STAGE84_HYDRATION_TARGET_FEATURES.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 05: Target-Domain Hydration Features ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_hyd = pd.read_csv("results/stage79/STAGE79_HYDRATION_FEATURES.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    
    # Merge
    df = pd.merge(df_hyd, df_dyn[['entry_idx', 'split', 'contact_occupancy_wt', 'clash_relief']], on=['entry_idx', 'split'])
    
    records = []
    for idx, row in df.iterrows():
        hyd_relax = float(row.get('delta_hydration_relaxed', 0.0))
        hyd_reorg = float(row.get('hydration_relaxation_reorg', 0.0))
        water_hb = float(row.get('delta_water_mediated_hbond', 0.0))
        buried_w = float(row.get('buried_water_estimate', 0.0))
        hyd_energy = float(row.get('hydration_energy_proxy', 0.0))
        occ_wt = float(row.get('contact_occupancy_wt', 0.5))
        
        # Hydration reorganization index: solvent displacement scaled by interface packing
        hyd_displacement_index = abs(hyd_relax) * (1.0 - occ_wt)
        water_bridging_potential = water_hb / (buried_w + 1.0)
        
        records.append({
            'entry_idx': row['entry_idx'],
            'split': row['split'],
            'mutation_key': row['mutation_key'],
            'complex_id': row['complex_id'],
            'pdb_id': row['pdb_id'],
            'wild_type': row['wild_type'],
            'mutant': row['mutant'],
            'hyd_delta_relaxed': hyd_relax,
            'hyd_reorganization_reorg': hyd_reorg,
            'hyd_delta_water_mediated_hb': water_hb,
            'hyd_buried_water_estimate': buried_w,
            'hyd_energy_proxy': hyd_energy,
            'hyd_displacement_index': hyd_displacement_index,
            'hyd_bridging_potential': water_bridging_potential
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage84/STAGE84_HYDRATION_TARGET_FEATURES.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Extracted hydration features for {len(df_out)} rows.")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()
