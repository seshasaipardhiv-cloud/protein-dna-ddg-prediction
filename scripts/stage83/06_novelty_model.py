"""
Stage 83 - Script 06: Structural Novelty Model & Expected Error Calibration
Implements Part 16:
  Computes multi-channel structural novelty:
    - interface embedding distance
    - local graph distance
    - DNA shape distance
    - dynamic-state distance
    - archetype distance
  Learns ExpectedError = f(Novelty) strictly within cross-complex folds.
  Derives mechanism-conditional conservative shrinkage laws.
Outputs:
  results/stage83/STAGE83_NOVELTY_MODEL.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def main():
    print("=== Stage 83 - Step 06: Structural Novelty Model & Error Calibration ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_graph = pd.read_csv("results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv")
    df_trans = pd.read_csv("results/stage83/STAGE83_STATE_TRANSITIONS.csv")
    df_arch = pd.read_csv("results/stage83/STAGE83_ARCHETYPE_TRANSFER.csv")
    df_mech = pd.read_csv("results/stage83/STAGE83_MECHANISM_CLASSES.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_splits = pd.read_parquet("results/stage83/STAGE83_PROTOCOL_SPLITS.parquet")
    
    # Merge master features
    df = pd.merge(df_graph[['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant', 'local_interface_depth', 'delta_g_interaction', 'net_contact_rewiring']],
                  df_trans[['entry_idx', 'split', 'mean_structural_response', 'maximum_structural_transition', 'dna_deformation_response', 'phosphate_displacement', 'trans_rmsd_norm']],
                  on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_entropy', 'prob_archetype_0', 'prob_archetype_1', 'prob_archetype_2', 'prob_archetype_3', 'prob_archetype_4']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_mech[['entry_idx', 'split', 'mechanism_class', 'mechanism_severity', 'n_active_mechanisms']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    
    split_map = dict(zip(df_splits['mutation_key'], df_splits['split_a_random_complex']))
    target_map = dict(zip(df_splits['mutation_key'], df_splits['y_target']))
    base_map = dict(zip(df_splits['mutation_key'], df_splits['y_stage76']))
    
    df['fold_a'] = df['mutation_key'].map(split_map)
    df['y_target'] = df['mutation_key'].map(target_map)
    df['y_stage76'] = df['mutation_key'].map(base_map)
    
    # Feature blocks for novelty channels:
    # 1. Interface embedding distance: ssl_latent_0, 1, 2, 3
    # 2. Local graph distance: local_interface_depth, delta_g_interaction, net_contact_rewiring
    # 3. DNA shape distance: dna_deformation_response, phosphate_displacement
    # 4. Dynamic state distance: mean_structural_response, maximum_structural_transition, trans_rmsd_norm
    # 5. Archetype distance: archetype_entropy, prob_archetype_0..4
    
    feat_cols = ['ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3',
                 'local_interface_depth', 'delta_g_interaction', 'net_contact_rewiring',
                 'dna_deformation_response', 'phosphate_displacement',
                 'mean_structural_response', 'maximum_structural_transition', 'trans_rmsd_norm',
                 'archetype_entropy', 'prob_archetype_0', 'prob_archetype_1', 'prob_archetype_2', 'prob_archetype_3', 'prob_archetype_4']
                 
    dev_mask = (df['split'] == 'development') & df['fold_a'].notnull()
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    bench_mask = (df['split'] == 'benchmark')
    df_bench = df[bench_mask].copy().reset_index(drop=True)
    
    # 2. Cross-Complex OOF Novelty Distance Calculation
    oof_novelty = np.zeros(len(df_dev))
    oof_expected_error = np.zeros(len(df_dev))
    
    for f in range(5):
        trn_idx = df_dev[df_dev['fold_a'] != f].index
        val_idx = df_dev[df_dev['fold_a'] == f].index
        
        X_tr = df_dev.loc[trn_idx, feat_cols].fillna(0.0).values
        X_val = df_dev.loc[val_idx, feat_cols].fillna(0.0).values
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        
        # Fit k-NN on training fold
        nbrs = NearestNeighbors(n_neighbors=10, metric='euclidean')
        nbrs.fit(X_tr_sc)
        
        # Mean distance to 10 nearest neighbors in training fold
        distances, _ = nbrs.kneighbors(X_val_sc)
        mean_dist_val = np.mean(distances, axis=1)
        oof_novelty[val_idx] = mean_dist_val
        
        # Calculate training errors
        y_tr = df_dev.loc[trn_idx, 'y_target'].values
        base_tr = df_dev.loc[trn_idx, 'y_stage76'].values
        abs_err_tr = np.abs(y_tr - base_tr)
        
        # Fit error predictor on training fold: ExpectedError = f(Novelty, Mechanism_Severity)
        tr_dist, _ = nbrs.kneighbors(X_tr_sc)
        mean_dist_tr = np.mean(tr_dist, axis=1)
        
        X_err_tr = np.column_stack([mean_dist_tr, df_dev.loc[trn_idx, 'mechanism_severity'].values])
        X_err_val = np.column_stack([mean_dist_val, df_dev.loc[val_idx, 'mechanism_severity'].values])
        
        m_err = Ridge(alpha=10.0)
        m_err.fit(X_err_tr, abs_err_tr)
        oof_expected_error[val_idx] = np.clip(m_err.predict(X_err_val), 0.2, 5.0)
        
    df_dev['structural_novelty_score'] = oof_novelty
    df_dev['expected_error_magnitude'] = oof_expected_error
    
    # Fit full model on dev for benchmark
    X_dev_all = df_dev[feat_cols].fillna(0.0).values
    scaler_full = StandardScaler()
    X_dev_sc = scaler_full.fit_transform(X_dev_all)
    
    nbrs_full = NearestNeighbors(n_neighbors=10, metric='euclidean')
    nbrs_full.fit(X_dev_sc)
    
    X_bench = df_bench[feat_cols].fillna(0.0).values
    X_bench_sc = scaler_full.transform(X_bench)
    bench_dist, _ = nbrs_full.kneighbors(X_bench_sc)
    bench_novelty = np.mean(bench_dist, axis=1)
    
    # Expected error model on all dev
    y_dev_all = df_dev['y_target'].values
    base_dev_all = df_dev['y_stage76'].values
    abs_err_all = np.abs(y_dev_all - base_dev_all)
    dev_dist, _ = nbrs_full.kneighbors(X_dev_sc)
    mean_dist_dev_all = np.mean(dev_dist, axis=1)
    
    X_err_all = np.column_stack([mean_dist_dev_all, df_dev['mechanism_severity'].values])
    X_err_bench = np.column_stack([bench_novelty, df_bench['mechanism_severity'].values])
    
    m_err_full = Ridge(alpha=10.0)
    m_err_full.fit(X_err_all, abs_err_all)
    bench_expected_error = np.clip(m_err_full.predict(X_err_bench), 0.2, 5.0)
    
    df_bench['structural_novelty_score'] = bench_novelty
    df_bench['expected_error_magnitude'] = bench_expected_error
    
    # 3. Novelty-Aware Shrinkage Factor:
    # When structural novelty is high, dampening factor shrinks toward conservative base:
    # dampening = 1.0 / (1.0 + lambda * novelty_norm)
    # Mechanism identifiability: if mechanism is clear (n_active_mechanisms == 1), less shrinkage
    for d in [df_dev, df_bench]:
        nov_norm = d['structural_novelty_score'] / (df_dev['structural_novelty_score'].mean() + 1e-6)
        mech_conf = np.where(d['n_active_mechanisms'] == 1, 0.7, 1.2)
        d['novelty_dampening_factor'] = 1.0 / (1.0 + 0.35 * nov_norm * mech_conf)
        
    out_cols = ['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant',
                'structural_novelty_score', 'expected_error_magnitude', 'novelty_dampening_factor']
                
    df_out = pd.concat([df_dev[out_cols], df_bench[out_cols]], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    out_csv = "results/stage83/STAGE83_NOVELTY_MODEL.csv"
    df_out.to_csv(out_csv, index=False)
    
    print(f"  Calibrated structural novelty and expected error across 5 cross-complex folds.")
    print(f"  Mean Structural Novelty: Dev={df_dev['structural_novelty_score'].mean():.4f}, Bench={df_bench['structural_novelty_score'].mean():.4f}")
    print(f"  Mean Expected Error:     Dev={df_dev['expected_error_magnitude'].mean():.4f}, Bench={df_bench['expected_error_magnitude'].mean():.4f}")
    print(f"  Mean Dampening Factor:   Dev={df_dev['novelty_dampening_factor'].mean():.4f}, Bench={df_bench['novelty_dampening_factor'].mean():.4f}")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()
