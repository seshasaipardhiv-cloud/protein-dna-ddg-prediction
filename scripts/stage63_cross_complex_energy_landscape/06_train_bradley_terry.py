"""
Stage 63 - Script 06: Train Bradley-Terry Ranking Teacher
Trains a cross-complex pairwise Bradley-Terry logistic ranking model:
  P(m_i > m_j) = 1 / (1 + exp(-(s_i - s_j)))
across 5-fold complex-grouped cross-validation to derive latent energy coordinates s_BT.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 63 - Step 06: Train Bradley-Terry Ranking Teacher ===")
    
    pairs_df = pd.read_csv("results/stage63/stage63_pairwise_training.csv")
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    
    phys_cols = ['delta_volume', 'delta_hydropathy', 'delta_charge', 'delta_polarity', 
                 'delta_aromatic', 'blosum62_score', 'is_to_alanine', 'is_from_alanine',
                 'wt_sasa', 'mut_sasa', 'delta_sasa', 'min_dna_distance', 
                 'ss_helix', 'ss_sheet', 'ss_turn', 'ss_coil',
                 'total_contacts', 'contact_density', 'polar_contacts', 'nonpolar_contacts', 
                 'hb_total', 'delta_elec_energy', 'delta_vdw_energy']
                 
    X_raw = nodes_df[phys_cols].values
    folds = nodes_df['fold'].values
    y_true = nodes_df['y_true'].values
    N = len(nodes_df)
    
    oof_s_bt = np.zeros(N)
    pair_accs = []
    
    for f in sorted(np.unique(folds)):
        tr_nodes = np.where(folds != f)[0]
        va_nodes = np.where(folds == f)[0]
        
        # Scale based on training nodes only
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_raw[tr_nodes])
        X_va = scaler.transform(X_raw[va_nodes])
        X_all_scaled = scaler.transform(X_raw)
        
        # Filter pairs where BOTH nodes are in training folds
        tr_nodes_set = set(tr_nodes)
        mask_tr_pairs = pairs_df['node_i'].isin(tr_nodes_set) & pairs_df['node_j'].isin(tr_nodes_set)
        sub_pairs = pairs_df[mask_tr_pairs]
        
        idx_i = sub_pairs['node_i'].values
        idx_j = sub_pairs['node_j'].values
        
        X_diff = X_all_scaled[idx_i] - X_all_scaled[idx_j]
        y_pair = sub_pairs['rank_label'].values
        
        lr = LogisticRegression(fit_intercept=False, C=0.1, max_iter=300, random_state=42)
        lr.fit(X_diff, y_pair)
        
        # Validation accuracy on held-out pairs
        va_nodes_set = set(va_nodes)
        mask_va_pairs = pairs_df['node_i'].isin(va_nodes_set) & pairs_df['node_j'].isin(va_nodes_set)
        if mask_va_pairs.sum() > 0:
            sub_va = pairs_df[mask_va_pairs]
            X_diff_va = X_all_scaled[sub_va['node_i'].values] - X_all_scaled[sub_va['node_j'].values]
            acc = lr.score(X_diff_va, sub_va['rank_label'].values)
            pair_accs.append(acc)
            
        # OOF latent coordinate: s_k = w^T x_k
        w = lr.coef_[0]
        oof_s_bt[va_nodes] = X_va @ w
        
    corr = float(np.corrcoef(oof_s_bt, y_true)[0, 1])
    mean_acc = float(np.mean(pair_accs)) if len(pair_accs) > 0 else 0.0
    print(f"Bradley-Terry ranking teacher trained:")
    print(f"  OOF pairwise ranking accuracy: {mean_acc*100:.2f}%")
    print(f"  OOF latent coordinate correlation with ddG: {corr:.4f}")
    
    np.save("results/stage63/oof_s_bradley_terry.npy", oof_s_bt)
    print("Saved OOF latent coordinates to results/stage63/oof_s_bradley_terry.npy")

if __name__ == "__main__":
    main()
