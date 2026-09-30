"""
Stage 62 - Script 10: Train GroupDRO Experts
Implements Group Distributionally Robust Optimization (GroupDRO) across pseudo-domains:
  min_w max_q sum_d q_d L_d(w)
using alternating closed-form weighted regularized least-squares and exponentiated domain weight updates.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def train_groupdro(X, y, domains, eta=0.5, l2_reg=1.0, max_iter=25):
    unique_domains = np.unique(domains)
    D = len(unique_domains)
    N, F = X.shape
    
    # Build domain assignment matrix M (D x N)
    M = np.zeros((D, N))
    for idx_d, d in enumerate(unique_domains):
        idx = np.where(domains == d)[0]
        if len(idx) > 0:
            M[idx_d, idx] = 1.0 / len(idx)
            
    # Initialize uniform group weights
    q = np.ones(D) / D
    w = np.zeros(F)
    
    for _ in range(max_iter):
        sample_weights = M.T @ q
        XtW = X.T * sample_weights
        A = XtW @ X + l2_reg * np.eye(F)
        b = XtW @ y
        w = np.linalg.solve(A, b)
        
        err = y - X @ w
        L_d = M @ (err ** 2)
        q = q * np.exp(eta * (L_d - np.max(L_d)))
        q /= np.sum(q)
        
    return w, q

def main():
    print("=== Stage 62 - Step 10: Train GroupDRO Experts ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    folds = targets_df['fold'].values
    y_res = targets_df['e_59'].values
    domains = domains_df['domain_kmeans_64'].values
    
    X = np.column_stack([feats_dev['XA'], feats_dev['XH']])
    
    eta_grid = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    results = []
    best_worst_domain_mse = 999.0
    best_eta = None
    best_oof_preds = None
    
    for eta in eta_grid:
        oof_preds = np.zeros(len(targets_df))
        for f in sorted(np.unique(folds)):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_va = scaler.transform(X[va_idx])
            
            w_opt, _ = train_groupdro(X_tr, y_res[tr_idx], domains[tr_idx], eta=eta, l2_reg=1.0)
            oof_preds[va_idx] = X_va @ w_opt
            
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
            'eta_dro': eta,
            'mean_domain_mse': mean_mse,
            'worst_10pct_domain_mse': worst_mse,
            'overall_sse': overall_sse,
            'correlation': corr
        })
        print(f"  eta={eta:4.2f}: Mean MSE={mean_mse:.4f}, Worst-10% MSE={worst_mse:.4f}, Corr={corr:.4f}")
        
        if worst_mse < best_worst_domain_mse:
            best_worst_domain_mse = worst_mse
            best_eta = eta
            best_oof_preds = oof_preds.copy()
            
    res_df = pd.DataFrame(results)
    out_path = "results/stage62/stage62_groupdro_results.csv"
    res_df.to_csv(out_path, index=False)
    print(f"Saved GroupDRO evaluation to {out_path}")
    print(f"  Best eta: {best_eta} (Worst 10% MSE = {best_worst_domain_mse:.4f})")
    
    np.save("results/stage62/groupdro_best_oof_preds.npy", best_oof_preds)

if __name__ == "__main__":
    main()
