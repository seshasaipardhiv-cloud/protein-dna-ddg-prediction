"""
Stage 62 - Script 14: Domain Factorization
Builds a low-rank matrix decomposition E_mutation,domain approx U V^T
to separate stable mutation mechanisms (U) from domain sensitivity profiles (V),
retaining only invariant mutation factors across pseudo-domains.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 62 - Step 14: Domain Factorization ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    y_res = targets_df['e_59'].values
    domains = domains_df['domain_kmeans_64'].values
    unique_domains = np.unique(domains)
    D = len(unique_domains)
    N = len(y_res)
    
    # Combined feature space (Chemistry + Structural)
    X_dev = np.column_stack([feats_dev['XA'], feats_dev['XB']])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_dev)
    F = X_scaled.shape[1]
    
    # Build E matrix (N x D): predicted residual of mutation i under domain context d
    # For each domain d, train a local ridge model
    W_domain = np.zeros((F, D))
    for idx_d, d in enumerate(unique_domains):
        mask = (domains == d)
        if np.sum(mask) >= 3:
            Xd = X_scaled[mask]
            yd = y_res[mask]
            w_d = np.linalg.solve(Xd.T @ Xd + 5.0 * np.eye(F), Xd.T @ yd)
            W_domain[:, idx_d] = w_d
            
    # E_{i, d} = X_i @ W_{domain, d}
    E = X_scaled @ W_domain
    
    # SVD decomposition: E = U S V^T
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    V = Vt.T
    
    # Compute stability of each factor across domains:
    # A factor is stable if its domain loading V[:, k] has low coefficient of variation
    factor_stability = []
    for k in range(len(S)):
        v_k = V[:, k]
        # Invariance score: ratio of mean absolute loading to std of loadings
        inv_score = float(np.abs(np.mean(v_k)) / (np.std(v_k) + 1e-4))
        factor_stability.append(inv_score)
        
    factor_stability = np.array(factor_stability)
    
    # Reconstruct invariant residual prediction using stable factors
    # Select factors where stability > median stability
    stable_mask = factor_stability >= np.median(factor_stability)
    n_stable = np.sum(stable_mask)
    
    # Filtered reconstruction
    S_stable = S * stable_mask
    E_stable = (U * S_stable) @ Vt
    # Mean prediction across domains for each mutation
    e_factor_stable = np.mean(E_stable, axis=1)
    
    corr = np.corrcoef(e_factor_stable, y_res)[0, 1]
    rmse = np.sqrt(np.mean((e_factor_stable - y_res) ** 2))
    print(f"Domain factorization: {n_stable} / {len(S)} stable factors selected")
    print(f"  Invariant factor correlation with e_59: {corr:.4f}, RMSE: {rmse:.4f}")
    
    # Save domain factor results
    out_df = pd.DataFrame({
        'mutation_id': np.arange(N),
        'complex_id': targets_df['complex_id'].values,
        'fold': targets_df['fold'].values,
        'y_true': targets_df['y_true'].values,
        'y_stage59_dev': targets_df['y_stage59_dev'].values,
        'e_59': y_res,
        'e_factor_stable': e_factor_stable,
        'factor_0': U[:, 0],
        'factor_1': U[:, 1],
        'factor_2': U[:, 2],
        'factor_3': U[:, 3]
    })
    
    out_path = "results/stage62/stage62_domain_factors.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved domain factors to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
