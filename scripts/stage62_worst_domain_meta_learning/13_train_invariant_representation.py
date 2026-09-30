"""
Stage 62 - Script 13: Train Invariant Representation
Learns domain-invariant latent representations by projecting out the domain-predictive subspace
(domain-adversarial nullspace projection) across structural, mutational, and kmeans pseudo-domains.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def main():
    print("=== Stage 62 - Step 13: Train Invariant Representation ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    feats_bench = np.load("results/stage62/expert_features_bench.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    # Combined feature representation (Chemistry + Structural + Low-dim)
    X_dev_raw = np.column_stack([feats_dev['XA'], feats_dev['XB'], feats_dev['XH']])
    X_bench_raw = np.column_stack([feats_bench['XA'], feats_bench['XB'], feats_bench['XH']])
    
    scaler = StandardScaler()
    X_dev = scaler.fit_transform(X_dev_raw)
    X_bench = scaler.transform(X_bench_raw)
    
    N, F = X_dev.shape
    
    # Build multi-domain target matrix (struct domains, mut domains, kmeans clusters)
    # Convert domain categorical codes to one-hot targets
    d_struct = domains_df['domain_struct'].values
    d_mut = domains_df['domain_mut'].values
    
    n_struct = len(np.unique(d_struct))
    n_mut = len(np.unique(d_mut))
    
    Y_domains = np.zeros((N, n_struct + n_mut))
    for i in range(N):
        Y_domains[i, d_struct[i]] = 1.0
        Y_domains[i, n_struct + d_mut[i]] = 1.0
        
    # Fit domain regression weights
    reg_lambda = 20.0
    W_domain = np.linalg.solve(X_dev.T @ X_dev + reg_lambda * np.eye(F), X_dev.T @ Y_domains)
    
    # SVD on domain subspace
    U, S, Vt = np.linalg.svd(W_domain, full_matrices=False)
    # Retain top domain directions to remove
    n_remove = min(15, len(S))
    U_remove = U[:, :n_remove]
    
    # Nullspace projection matrix P = I - U U^T
    P = np.eye(F) - U_remove @ U_remove.T
    
    Z_dev = X_dev @ P
    Z_bench = X_bench @ P
    
    # Train out-of-fold ridge on invariant representations to evaluate e_59 prediction
    folds = targets_df['fold'].values
    y_res = targets_df['e_59'].values
    oof_inv = np.zeros(N)
    
    for f in sorted(np.unique(folds)):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        model = Ridge(alpha=15.0, random_state=42)
        model.fit(Z_dev[tr], y_res[tr])
        oof_inv[va] = model.predict(Z_dev[va])
        
    corr = np.corrcoef(oof_inv, y_res)[0, 1]
    rmse = np.sqrt(np.mean((oof_inv - y_res) ** 2))
    print(f"Invariant representation OOF correlation with e_59: {corr:.4f}, RMSE: {rmse:.4f}")
    
    # Save invariant embeddings
    out_npz = "results/stage62/stage62_invariant_embeddings.npz"
    np.savez_compressed(
        out_npz,
        Z_dev=Z_dev,
        Z_bench=Z_bench,
        projection_matrix=P,
        oof_preds=oof_inv
    )
    print(f"Saved invariant embeddings to {out_npz} (Z_dev shape: {Z_dev.shape}, Z_bench shape: {Z_bench.shape})")

if __name__ == "__main__":
    main()
