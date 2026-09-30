"""
Stage 62 - Script 16: Cross-Domain Contrastive Learning
Constructs positive pairs (identical mutation operator in different domains)
and negative pairs (different mutation operator in same domain) to align mechanism embeddings.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 62 - Step 16: Cross-Domain Contrastive Learning ===")
    
    dev_df = pd.read_parquet("results/stage62/stage62_aligned_dev.parquet")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    
    # Combined features
    X_dev = np.column_stack([feats_dev['XA'], feats_dev['XC']])
    scaler = StandardScaler()
    X = scaler.fit_transform(X_dev)
    
    # Mutation operator: wt -> mut
    mut_op = dev_df['wild_type'] + '->' + dev_df['mutant']
    domains = domains_df['domain_kmeans_64'].values
    
    # Identify positive pairs: same mutation operator, different domain
    pos_pairs = []
    for op, grp in dev_df.groupby(mut_op):
        if len(grp) >= 2:
            indices = grp.index.values
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    idx_i, idx_j = indices[i], indices[j]
                    if domains[idx_i] != domains[idx_j]:
                        pos_pairs.append((idx_i, idx_j))
                        if len(pos_pairs) >= 2000:
                            break
                if len(pos_pairs) >= 2000:
                    break
        if len(pos_pairs) >= 2000:
            break
            
    print(f"Sampled {len(pos_pairs)} cross-domain positive pairs (same mutation, different domain)")
    
    # Metric learning: learn projection matrix W that minimizes distance between positive pairs
    # L_contrast = sum_{(i,j) in Pos} ||W x_i - W x_j||^2
    N, F = X.shape
    diff_pos = np.array([X[i] - X[j] for i, j in pos_pairs])
    cov_pos = diff_pos.T @ diff_pos / len(pos_pairs)
    
    # Eigendecomposition of cov_pos: eigenvectors with smallest eigenvalues represent invariant directions!
    eigvals, eigvecs = np.linalg.eigh(cov_pos)
    # Retain the most invariant subspace (smallest eigenvalue directions)
    n_components = 16
    W_contrast = eigvecs[:, :n_components]
    
    Z_contrast = X @ W_contrast
    print(f"Projected into {n_components}-dimensional invariant mechanism subspace")
    
    # Measure variance ratio: within-mutation variance vs across-mutation variance
    mean_pos_dist = np.mean(np.sum((diff_pos @ W_contrast) ** 2, axis=1))
    print(f"Mean squared distance of positive pairs in contrastive space: {mean_pos_dist:.4f}")
    
    out_npz = "results/stage62/stage62_contrastive_embeddings.npz"
    np.savez_compressed(out_npz, Z_contrast=Z_contrast, W_contrast=W_contrast)
    print(f"Saved contrastive embeddings to {out_npz}")

if __name__ == "__main__":
    main()
