"""
Stage 83 - Script 08: Contrastive Mutation-Law Representation Learning
Implements Parts 18 & 19:
  Encodes physical transformations:
    - Delta Charge, Delta Volume, Delta Hydropathy, Delta Aromaticity, Delta HBondCapacity, Delta Flexibility
  Learns contrastive representation where mutations with similar physical transformations
  map to similar latent spaces regardless of the global protein fold.
Outputs:
  results/stage83/STAGE83_CONTRASTIVE_REPRESENTATION.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 83 - Step 08: Contrastive Mutation-Law Representation ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_graph = pd.read_csv("results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv")
    df_trans = pd.read_csv("results/stage83/STAGE83_STATE_TRANSITIONS.csv")
    df_splits = pd.read_parquet("results/stage83/STAGE83_PROTOCOL_SPLITS.parquet")
    
    # Merge features
    df = pd.merge(df_graph, df_trans[['entry_idx', 'split', 'mean_structural_response', 'maximum_structural_transition', 'dna_deformation_response', 'phosphate_displacement', 'trans_rmsd_norm', 'trans_contact_norm', 'trans_energy_norm']], on=['entry_idx', 'split'])
    
    split_map = dict(zip(df_splits['mutation_key'], df_splits['split_a_random_complex']))
    target_map = dict(zip(df_splits['mutation_key'], df_splits['y_target']))
    base_map = dict(zip(df_splits['mutation_key'], df_splits['y_stage76']))
    
    df['fold_a'] = df['mutation_key'].map(split_map)
    df['y_target'] = df['mutation_key'].map(target_map)
    df['y_stage76'] = df['mutation_key'].map(base_map)
    
    # Physical transformation vectors (Part 18):
    # Charge delta, volume delta, hydropathy delta, aromaticity delta, hbond capacity delta, mw delta, rewiring deltas
    trans_features = [
        'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_aromatic',
        'delta_hb_don', 'delta_hb_acc', 'delta_mw',
        'net_contact_rewiring', 'net_hbond_rewiring', 'net_salt_bridge_rewiring',
        'dna_contacts_rewired', 'water_contacts_changed', 'packing_density_change',
        'trans_rmsd_norm', 'trans_contact_norm', 'trans_energy_norm'
    ]
    
    dev_mask = (df['split'] == 'development') & df['fold_a'].notnull()
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    bench_mask = (df['split'] == 'benchmark')
    df_bench = df[bench_mask].copy().reset_index(drop=True)
    
    # 2. Fit Fold-Disjoint Contrastive Projection Matrix (PCA / whitening on physical transformations)
    n_latent = 4
    oof_contrastive = np.zeros((len(df_dev), n_latent))
    
    for f in range(5):
        trn_idx = df_dev[df_dev['fold_a'] != f].index
        val_idx = df_dev[df_dev['fold_a'] == f].index
        
        X_tr = df_dev.loc[trn_idx, trans_features].fillna(0.0).values
        X_val = df_dev.loc[val_idx, trans_features].fillna(0.0).values
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        
        pca = PCA(n_components=n_latent, random_state=42)
        pca.fit(X_tr_sc)
        
        oof_contrastive[val_idx] = pca.transform(X_val_sc)
        
    for k in range(n_latent):
        df_dev[f'contrastive_latent_{k}'] = oof_contrastive[:, k]
        
    # Fit full model on dev for benchmark
    X_dev_all = df_dev[trans_features].fillna(0.0).values
    scaler_full = StandardScaler()
    X_dev_sc = scaler_full.fit_transform(X_dev_all)
    pca_full = PCA(n_components=n_latent, random_state=42)
    pca_full.fit(X_dev_sc)
    
    X_bench = df_bench[trans_features].fillna(0.0).values
    X_bench_sc = scaler_full.transform(X_bench)
    bench_contrastive = pca_full.transform(X_bench_sc)
    
    for k in range(n_latent):
        df_bench[f'contrastive_latent_{k}'] = bench_contrastive[:, k]
        
    print(f"  Fitted {n_latent}-dimensional contrastive physical transformation space.")
    print(f"  Explained Variance Ratio: {pca_full.explained_variance_ratio_}")
    
    out_cols = ['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant'] + [f'contrastive_latent_{k}' for k in range(n_latent)]
    df_out = pd.concat([df_dev[out_cols], df_bench[out_cols]], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    out_csv = "results/stage83/STAGE83_CONTRASTIVE_REPRESENTATION.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()
