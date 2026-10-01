"""
Stage 84 - Script 07: Target-Domain Foundation Structural Representations
Implements Part 13:
  - Extracts structural foundation representations across source and target domains without labels:
      * Self-supervised latent embeddings (ssl_latent_0..3)
      * Delta Z (WT -> Raw, Raw -> Relaxed, WT -> Relaxed)
      * Composite structural evidence and foundation shift intensity
Outputs:
  results/stage84/STAGE84_FOUNDATION_TARGET_FEATURES.csv
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 07: Target-Domain Foundation Features ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_fnd = pd.read_csv("results/stage79/STAGE79_FOUNDATION_DELTA_FEATURES.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    
    # Merge
    df = pd.merge(df_ssl, df_fnd[['entry_idx', 'split', 'delta_z_wt_raw', 'delta_z_raw_relax', 'delta_z_wt_relax', 'foundation_shift_evidence']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    
    records = []
    for idx, row in df.iterrows():
        z0 = float(row.get('ssl_latent_0', 0.0))
        z1 = float(row.get('ssl_latent_1', 0.0))
        z2 = float(row.get('ssl_latent_2', 0.0))
        z3 = float(row.get('ssl_latent_3', 0.0))
        
        dz_raw_rel = float(row.get('delta_z_raw_relax', 0.0))
        dz_wt_rel = float(row.get('delta_z_wt_relax', 0.0))
        fnd_ev = float(row.get('foundation_shift_evidence', 0.0))
        arch_id = int(row.get('archetype_id', 0))
        
        # Invariant embedding norm
        ssl_norm = float(np.sqrt(z0**2 + z1**2 + z2**2 + z3**2))
        
        records.append({
            'entry_idx': row['entry_idx'],
            'split': row['split'],
            'mutation_key': row['mutation_key'],
            'complex_id': row['complex_id'],
            'pdb_id': row['pdb_id'],
            'fnd_ssl_latent_0': z0,
            'fnd_ssl_latent_1': z1,
            'fnd_ssl_latent_2': z2,
            'fnd_ssl_latent_3': z3,
            'fnd_ssl_norm': ssl_norm,
            'fnd_delta_z_raw_relax': dz_raw_rel,
            'fnd_delta_z_wt_relax': dz_wt_rel,
            'fnd_shift_evidence': fnd_ev,
            'fnd_archetype_id': arch_id
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage84/STAGE84_FOUNDATION_TARGET_FEATURES.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Extracted foundation structural features for {len(df_out)} rows.")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()
