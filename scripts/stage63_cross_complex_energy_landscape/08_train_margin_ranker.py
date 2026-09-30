"""
Stage 63 - Script 08: Train Margin Ranker
Trains a cross-complex margin ranking model using hinge loss:
  L = max(0, 1 - y_ij * (s_i - s_j)) + lambda/2 * ||w||^2
and combines all 3 ranking teachers into results/stage63/stage63_ranking_predictions.csv.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, SGDClassifier
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 63 - Step 08: Train Margin Ranker ===")
    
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
    
    oof_s_margin = np.zeros(N)
    
    for f in sorted(np.unique(folds)):
        tr_nodes = np.where(folds != f)[0]
        va_nodes = np.where(folds == f)[0]
        
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_raw[tr_nodes])
        X_va = scaler.transform(X_raw[va_nodes])
        X_all_scaled = scaler.transform(X_raw)
        
        tr_nodes_set = set(tr_nodes)
        mask_tr_pairs = pairs_df['node_i'].isin(tr_nodes_set) & pairs_df['node_j'].isin(tr_nodes_set)
        sub_pairs = pairs_df[mask_tr_pairs]
        
        idx_i = sub_pairs['node_i'].values
        idx_j = sub_pairs['node_j'].values
        X_diff = X_all_scaled[idx_i] - X_all_scaled[idx_j]
        # Binary target: 1 or -1 for hinge loss
        y_pair_pm = np.where(sub_pairs['rank_label'].values == 1, 1, -1)
        
        clf = SGDClassifier(loss='hinge', penalty='l2', alpha=0.01, max_iter=500, random_state=42, fit_intercept=False)
        clf.fit(X_diff, y_pair_pm)
        
        w = clf.coef_[0]
        oof_s_margin[va_nodes] = X_va @ w
        
    corr = float(np.corrcoef(oof_s_margin, y_true)[0, 1])
    print(f"Margin ranker trained:")
    print(f"  OOF latent coordinate correlation with ddG: {corr:.4f}")
    
    np.save("results/stage63/oof_s_margin.npy", oof_s_margin)
    
    # Load previous teachers
    oof_s_bt = np.load("results/stage63/oof_s_bradley_terry.npy")
    oof_s_thurstone = np.load("results/stage63/oof_s_thurstone.npy")
    
    # Combine ranking predictions table
    rank_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        'fold': nodes_df['fold'].values,
        'y_true': y_true,
        'y_stage62_dev': nodes_df['y_stage62_dev'].values,
        's_bradley_terry': oof_s_bt,
        's_thurstone': oof_s_thurstone,
        's_margin': oof_s_margin,
        's_ensemble_rank': (oof_s_bt + oof_s_thurstone + oof_s_margin) / 3.0
    })
    
    ens_corr = float(np.corrcoef(rank_df['s_ensemble_rank'], y_true)[0, 1])
    print(f"Ensemble ranking teacher correlation with ddG: {ens_corr:.4f}")
    
    out_path = "results/stage63/stage63_ranking_predictions.csv"
    rank_df.to_csv(out_path, index=False)
    print(f"Saved ranking predictions table to {out_path} ({rank_df.shape})")

if __name__ == "__main__":
    main()
