"""
Stage 63 - Script 07: Train Thurstone Ranking Teacher
Trains a cross-complex pairwise Thurstone Case V model with probit link:
  P(m_i > m_j) = Phi((s_i - s_j) / sqrt(2))
across 5-fold complex-grouped cross-validation to derive latent coordinates s_Thurstone.
"""

import os
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

def probit_objective(w, X, y, l2_reg=1.0):
    z = np.clip(X @ w, -6.0, 6.0)
    p = np.clip(norm.cdf(z), 1e-6, 1.0 - 1e-6)
    nll = -np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    reg = 0.5 * l2_reg * np.sum(w ** 2)
    return nll + reg

def main():
    print("=== Stage 63 - Step 07: Train Thurstone Ranking Teacher ===")
    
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
    
    oof_s_thurstone = np.zeros(N)
    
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
        y_pair = sub_pairs['rank_label'].values
        
        # Optimize probit model
        res = minimize(
            probit_objective,
            np.zeros(X_diff.shape[1]),
            args=(X_diff, y_pair, 10.0),
            method='L-BFGS-B',
            options={'maxiter': 60}
        )
        w = res.x
        oof_s_thurstone[va_nodes] = X_va @ w
        
    corr = float(np.corrcoef(oof_s_thurstone, y_true)[0, 1])
    print(f"Thurstone ranking teacher trained:")
    print(f"  OOF latent coordinate correlation with ddG: {corr:.4f}")
    
    np.save("results/stage63/oof_s_thurstone.npy", oof_s_thurstone)
    print("Saved OOF latent coordinates to results/stage63/oof_s_thurstone.npy")

if __name__ == "__main__":
    main()
