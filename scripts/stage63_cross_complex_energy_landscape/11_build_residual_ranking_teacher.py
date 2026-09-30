"""
Stage 63 - Script 11: Build Residual Ranking Teacher
Trains a second cross-complex ranking teacher over Stage 62 residuals:
  P(e_i > e_j) = 1 / (1 + exp(-(s_res_i - s_res_j)))
across 5-fold cross-validation to isolate residual landscape ordering.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 63 - Step 11: Build Residual Ranking Teacher ===")
    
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
    e_62 = nodes_df['e_62'].values
    N = len(nodes_df)
    
    oof_s_res = np.zeros(N)
    pair_accs = []
    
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
        y_res_pair = sub_pairs['residual_rank_label'].values
        
        lr = LogisticRegression(fit_intercept=False, C=0.05, max_iter=300, random_state=42)
        lr.fit(X_diff, y_res_pair)
        
        va_nodes_set = set(va_nodes)
        mask_va_pairs = pairs_df['node_i'].isin(va_nodes_set) & pairs_df['node_j'].isin(va_nodes_set)
        if mask_va_pairs.sum() > 0:
            sub_va = pairs_df[mask_va_pairs]
            X_diff_va = X_all_scaled[sub_va['node_i'].values] - X_all_scaled[sub_va['node_j'].values]
            acc = lr.score(X_diff_va, sub_va['residual_rank_label'].values)
            pair_accs.append(acc)
            
        w = lr.coef_[0]
        oof_s_res[va_nodes] = X_va @ w
        
    corr = float(np.corrcoef(oof_s_res, e_62)[0, 1])
    mean_acc = float(np.mean(pair_accs)) if len(pair_accs) > 0 else 0.0
    print(f"Residual ranking teacher trained:")
    print(f"  OOF pairwise residual ranking accuracy: {mean_acc*100:.2f}%")
    print(f"  OOF latent residual correlation with e_62: {corr:.4f}")
    
    np.save("results/stage63/oof_s_residual.npy", oof_s_res)
    
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        'fold': nodes_df['fold'].values,
        'e_62': e_62,
        's_residual_rank': oof_s_res
    })
    
    out_path = "results/stage63/stage63_residual_ranking.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved residual ranking table to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
