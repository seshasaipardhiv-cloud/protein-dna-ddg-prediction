"""
Stage 62 - Script 12: Train Meta Domain Expert
Implements Reptile meta-learning domain adaptation across pseudo-domains:
treats each pseudo-domain as an episodic task and learns meta-weights theta
that transfer stably to held-out validation domains.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def train_reptile_meta_expert(X, y, domains, n_episodes=300, beta=0.08, inner_l2=5.0, seed=42):
    np.random.seed(seed)
    unique_domains = np.unique(domains)
    N, F = X.shape
    theta = np.zeros(F)
    
    for _ in range(n_episodes):
        d = np.random.choice(unique_domains)
        idx = np.where(domains == d)[0]
        if len(idx) < 3:
            continue
        Xd = X[idx]
        yd = y[idx]
        theta_d = np.linalg.solve(Xd.T @ Xd + inner_l2 * np.eye(F), Xd.T @ yd)
        theta = theta + beta * (theta_d - theta)
        
    return theta

def main():
    print("=== Stage 62 - Step 12: Train Meta Domain Expert ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    folds = targets_df['fold'].values
    y_res = targets_df['e_59'].values
    domains = domains_df['domain_kmeans_64'].values
    
    X = np.column_stack([feats_dev['XA'], feats_dev['XH']])
    
    beta_grid = [0.02, 0.05, 0.08, 0.15]
    results = []
    best_worst_domain_mse = 999.0
    best_beta = None
    best_oof_preds = None
    
    for beta in beta_grid:
        oof_preds = np.zeros(len(targets_df))
        for f in sorted(np.unique(folds)):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_va = scaler.transform(X[va_idx])
            
            theta = train_reptile_meta_expert(X_tr, y_res[tr_idx], domains[tr_idx], n_episodes=400, beta=beta, inner_l2=5.0)
            oof_preds[va_idx] = X_va @ theta
            
        domain_mses = []
        for d in np.unique(domains):
            mask = (domains == d)
            if np.sum(mask) >= 3:
                d_mse = np.mean((y_res[mask] - oof_preds[mask]) ** 2)
                domain_mses.append(d_mse)
                
        mean_mse = float(np.mean(domain_mses))
        worst_mse = float(np.quantile(domain_mses, 0.90))
        corr = float(np.corrcoef(oof_preds, y_res)[0, 1])
        overall_sse = float(np.sum((y_res - oof_preds) ** 2))
        
        results.append({
            'meta_algorithm': 'Reptile',
            'beta': beta,
            'mean_domain_mse': mean_mse,
            'worst_10pct_domain_mse': worst_mse,
            'overall_sse': overall_sse,
            'correlation': corr
        })
        print(f"  beta={beta:4.2f}: Mean MSE={mean_mse:.4f}, Worst-10% MSE={worst_mse:.4f}, Corr={corr:.4f}")
        
        if worst_mse < best_worst_domain_mse:
            best_worst_domain_mse = worst_mse
            best_beta = beta
            best_oof_preds = oof_preds.copy()
            
    res_df = pd.DataFrame(results)
    out_path = "results/stage62/stage62_meta_learning_results.csv"
    res_df.to_csv(out_path, index=False)
    print(f"Saved meta-learning evaluation to {out_path}")
    print(f"  Best beta: {best_beta} (Worst 10% MSE = {best_worst_domain_mse:.4f})")
    
    np.save("results/stage62/meta_best_oof_preds.npy", best_oof_preds)

if __name__ == "__main__":
    main()
