"""
Stage 84 - Script 06: Target-Domain Dynamic DNA Flexibility & Deformation Features
Implements Part 12:
  - Quantifies dynamic DNA response, bending, groove deformation, and phosphate mobility:
      * Delta DNA response
      * Phosphate displacement mean
      * DNA flexibility index
      * Groove distortion proxy
Outputs:
  results/stage84/STAGE84_DNA_TARGET_FEATURES.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 06: Target-Domain Dynamic DNA Features ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_dna = pd.read_csv("results/stage79/STAGE79_DNA_DYNAMIC_FEATURES.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    
    # Merge
    df = pd.merge(df_dna, df_dyn[['entry_idx', 'split', 'rmsd_raw_relaxed', 'structural_relaxation_intensity']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_thermo[['entry_idx', 'split', 'delta_e_dna_deformation']], on=['entry_idx', 'split'])
    
    records = []
    for idx, row in df.iterrows():
        dna_resp = float(row.get('delta_dna_response', 0.0))
        phos_disp = float(row.get('phosphate_displacement_mean', 0.0))
        is_dna = int(row.get('is_dna_mutation', 0))
        e_dna = float(row.get('delta_e_dna_deformation', 0.0))
        relax_int = float(row.get('structural_relaxation_intensity', 0.0))
        
        # Invariant dynamic DNA metrics
        dna_flexibility_index = float(dna_resp * 1.5 + phos_disp * 1.2 + relax_int * 0.5)
        groove_distortion_proxy = float(abs(phos_disp - dna_resp) + e_dna * 0.2)
        
        records.append({
            'entry_idx': row['entry_idx'],
            'split': row['split'],
            'mutation_key': row['mutation_key'],
            'complex_id': row['complex_id'],
            'pdb_id': row['pdb_id'],
            'wild_type': row['wild_type'],
            'mutant': row['mutant'],
            'is_dna_mutation': is_dna,
            'dna_delta_response': dna_resp,
            'dna_phosphate_displacement': phos_disp,
            'dna_deformation_energy': e_dna,
            'dna_flexibility_index': dna_flexibility_index,
            'dna_groove_distortion_proxy': groove_distortion_proxy
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage84/STAGE84_DNA_TARGET_FEATURES.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Extracted DNA dynamic features for {len(df_out)} rows.")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()
