"""
Stage 63 - Script 03: Build Mutation Graph Nodes
Constructs comprehensive node feature representations for each mutation:
transformation physics, structural microenvironment, interaction changes, and Stage 62 state.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 63 - Step 03: Build Mutation Graph Nodes ===")
    
    dev_path = "results/stage63/stage63_aligned_dev.parquet"
    df = pd.read_parquet(dev_path)
    
    # Define feature groups
    trans_cols = ['delta_volume', 'delta_hydropathy', 'delta_charge', 'delta_polarity', 
                  'delta_aromatic', 'blosum62_score', 'is_to_alanine', 'is_from_alanine']
                  
    struct_cols = ['wt_sasa', 'mut_sasa', 'delta_sasa', 'min_dna_distance', 
                   'ss_helix', 'ss_sheet', 'ss_turn', 'ss_coil']
                   
    inter_cols = ['total_contacts', 'contact_density', 'polar_contacts', 'nonpolar_contacts', 
                  'hb_total', 'delta_elec_energy', 'delta_vdw_energy']
                  
    s62_cols = ['y_stage59_dev', 'c_62', 'y_stage62_dev', 'e_62']
    
    node_df = pd.DataFrame()
    node_df['node_id'] = np.arange(len(df))
    node_df['complex_id'] = df['complex_id'].values
    node_df['wild_type'] = df['wild_type'].values
    node_df['mutant'] = df['mutant'].values
    node_df['mutation'] = df['wild_type'].values + '->' + df['mutant'].values
    node_df['fold'] = df['fold'].values
    node_df['y_true'] = df['y_true'].values
    
    for c in trans_cols + struct_cols + inter_cols + s62_cols:
        node_df[c] = df[c].values
        
    out_path = "results/stage63/stage63_mutation_nodes.parquet"
    node_df.to_parquet(out_path, index=False)
    print(f"Saved mutation graph nodes to {out_path} ({node_df.shape})")
    print(f"  Total nodes: {len(node_df)} across {node_df['complex_id'].nunique()} complexes")

if __name__ == "__main__":
    main()
