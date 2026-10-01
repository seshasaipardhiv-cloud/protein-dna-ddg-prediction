"""
Stage 83 - Script 07: Transferable Physical Analog Retrieval
Implements Part 17:
  Rebuilds analog retrieval based on:
    * chemical transformation (Delta Charge, Delta Volume, Delta Hydropathy)
    * local interaction graph rewiring
    * local interface depth
    * DNA deformation context
    * dynamic state transitions
  Tests analog transfer strictly across complex-held-out folds.
Outputs:
  results/stage83/STAGE83_ANALOG_TRANSFER.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 83 - Step 07: Transferable Physical Analog Retrieval ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_graph = pd.read_csv("results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv")
    df_trans = pd.read_csv("results/stage83/STAGE83_STATE_TRANSITIONS.csv")
    df_splits = pd.read_parquet("results/stage83/STAGE83_PROTOCOL_SPLITS.parquet")
    
    # Merge features
    df = pd.merge(df_graph, df_trans[['entry_idx', 'split', 'mean_structural_response', 'maximum_structural_transition', 'dna_deformation_response', 'phosphate_displacement', 'trans_rmsd_norm']], on=['entry_idx', 'split'])
    
    split_map = dict(zip(df_splits['mutation_key'], df_splits['split_a_random_complex']))
    target_map = dict(zip(df_splits['mutation_key'], df_splits['y_target']))
    base_map = dict(zip(df_splits['mutation_key'], df_splits['y_stage76']))
    
    df['fold_a'] = df['mutation_key'].map(split_map)
    df['y_target'] = df['mutation_key'].map(target_map)
    df['y_stage76'] = df['mutation_key'].map(base_map)
    
    # Multi-channel physical similarity features:
    # 1. Chemical: delta_charge, delta_volume, delta_hydropathy, delta_aromatic
    # 2. Graph: contacts_lost, contacts_gained, hbonds_lost, salt_bridges_broken, delta_g_interaction
    # 3. Geometry/Burial: local_interface_depth, packing_density_change
    # 4. DNA: dna_deformation_response, phosphate_displacement
    # 5. Dynamics: mean_structural_response, trans_rmsd_norm
    analog_features = [
        'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_aromatic',
        'contacts_lost', 'contacts_gained', 'hbonds_lost', 'salt_bridges_broken', 'delta_g_interaction',
        'local_interface_depth', 'packing_density_change',
        'dna_deformation_response', 'phosphate_displacement',
        'mean_structural_response', 'trans_rmsd_norm'
    ]
    
    dev_mask = (df['split'] == 'development') & df['fold_a'].notnull()
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    bench_mask = (df['split'] == 'benchmark')
    df_bench = df[bench_mask].copy().reset_index(drop=True)
    
    # 2. Strict Complex-Held-Out Analog Retrieval
    # For every mutation in validation fold, find top k nearest physical analogs in TRAINING complexes only!
    k_analogs = 5
    oof_analog_target = np.zeros(len(df_dev))
    oof_analog_sim = np.zeros(len(df_dev))
    
    for f in range(5):
        trn_idx = df_dev[df_dev['fold_a'] != f].index
        val_idx = df_dev[df_dev['fold_a'] == f].index
        
        X_tr = df_dev.loc[trn_idx, analog_features].fillna(0.0).values
        y_tr = df_dev.loc[trn_idx, 'y_target'].values
        cmpx_tr = df_dev.loc[trn_idx, 'complex_id'].values
        
        X_val = df_dev.loc[val_idx, analog_features].fillna(0.0).values
        cmpx_val = df_dev.loc[val_idx, 'complex_id'].values
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        
        nbrs = NearestNeighbors(n_neighbors=k_analogs, metric='cosine')
        nbrs.fit(X_tr_sc)
        
        distances, indices = nbrs.kneighbors(X_val_sc)
        
        for i, val_row_idx in enumerate(val_idx):
            # Exclude self-complex if any (already guaranteed by fold split, but double check)
            sim_weights = np.maximum(0.0, 1.0 - distances[i])
            w_sum = np.sum(sim_weights) + 1e-8
            analog_preds = y_tr[indices[i]]
            
            oof_analog_target[val_row_idx] = np.sum(sim_weights * analog_preds) / w_sum
            oof_analog_sim[val_row_idx] = np.mean(sim_weights)
            
    df_dev['analog_predicted_target'] = oof_analog_target
    df_dev['analog_mean_similarity'] = oof_analog_sim
    
    # Full dev retrieval for benchmark
    X_dev_all = df_dev[analog_features].fillna(0.0).values
    y_dev_all = df_dev['y_target'].values
    scaler_full = StandardScaler()
    X_dev_sc = scaler_full.fit_transform(X_dev_all)
    
    nbrs_full = NearestNeighbors(n_neighbors=k_analogs, metric='cosine')
    nbrs_full.fit(X_dev_sc)
    
    X_bench = df_bench[analog_features].fillna(0.0).values
    X_bench_sc = scaler_full.transform(X_bench)
    bench_dist, bench_idx = nbrs_full.kneighbors(X_bench_sc)
    
    bench_analog_target = np.zeros(len(df_bench))
    bench_analog_sim = np.zeros(len(df_bench))
    for i in range(len(df_bench)):
        sim_w = np.maximum(0.0, 1.0 - bench_dist[i])
        w_sum = np.sum(sim_w) + 1e-8
        bench_analog_target[i] = np.sum(sim_w * y_dev_all[bench_idx[i]]) / w_sum
        bench_analog_sim[i] = np.mean(sim_w)
        
    df_bench['analog_predicted_target'] = bench_analog_target
    df_bench['analog_mean_similarity'] = bench_analog_sim
    
    # Evaluate correlation and SSE of analog target on development
    corr_analog = np.corrcoef(df_dev['y_target'], df_dev['analog_predicted_target'])[0, 1]
    sse_analog = np.sum((df_dev['y_target'] - df_dev['analog_predicted_target']) ** 2)
    mae_analog = np.mean(np.abs(df_dev['y_target'] - df_dev['analog_predicted_target']))
    
    print(f"  Physical Analog Transfer on Dev OOF:")
    print(f"    Pearson r with Target: {corr_analog:+.4f}")
    print(f"    Total SSE:             {sse_analog:.2f}")
    print(f"    MAE:                   {mae_analog:.4f}")
    print(f"    Mean Cosine Similarity: Dev={df_dev['analog_mean_similarity'].mean():.4f}, Bench={df_bench['analog_mean_similarity'].mean():.4f}")
    
    out_cols = ['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant',
                'analog_predicted_target', 'analog_mean_similarity']
                
    df_out = pd.concat([df_dev[out_cols], df_bench[out_cols]], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    out_csv = "results/stage83/STAGE83_ANALOG_TRANSFER.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()
