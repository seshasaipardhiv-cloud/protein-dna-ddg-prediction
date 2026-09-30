"""
Stage 62 - Script 11: Train CVaR Experts
Implements Conditional Value at Risk (CVaR_alpha) domain optimization
for alpha in [0.05, 0.10, 0.20] across cross-validation folds.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def train_cvar(X, y, domains, alpha=0.10, l2_reg=1.0, max_iter=15):
    unique_domains = np.unique(domains)
    D = len(unique_domains)
    N, F = X.shape
    k = max(1, int(np.ceil(alpha * D)))
    
    M = np.zeros((D, N))
    for idx_d, d in enumerate(unique_domains):
        idx = np.where(domains == d)[0]
        if len(idx) > 0:
            M[idx_d, idx] = 1.0 / len(idx)
            
    w = np.zeros(F)
    for _ in range(max_iter):
        err = y - X @ w
        L_d = M @ (err ** 2)
        worst_idx = np.argsort(L_d)[-k:]
        
        q = np.zeros(D)
        q[worst_idx] = 1.0 / k
        sample_weights = M.T @ q
        
        XtW = X.T * sample_weights
        A = XtW @ X + l2_reg * np.eye(F)
        b = XtW @ y
        w = np.linalg.solve(A, b)
        
    return w

def main():
    print("=== Stage 62 - Step 11: Train CVaR Experts ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    folds = targets_df['fold'].values
    y_res = targets_df['e_59'].values
    domains = domains_df['domain_kmeans_64'].values
    
    X = np.column_stack([feats_dev['XA'], feats_dev['XH']])
    
    alpha_grid = [0.05, 0.10, 0.20]
    results = []
    best_cvar_loss = 999.0
    best_alpha = None
    best_oof_preds = None
    
    for alpha in alpha_grid:
        oof_preds = np.zeros(len(targets_df))
        for f in sorted(np.unique(folds)):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_va = scaler.transform(X[va_idx])
            
            w_opt = train_cvar(X_tr, y_res[tr_idx], domains[tr_idx], alpha=alpha, l2_reg=1.0)
            oof_preds[va_idx] = X_va @ w_opt
            
        domain_mses = []
        for d in np.unique(domains):
            mask = (domains == d)
            if np.sum(mask) >= 3:
                d_mse = np.mean((y_res[mask] - oof_preds[mask]) ** 2)
                domain_mses.append(d_mse)
                
        mean_mse = float(np.mean(domain_mses))
        cvar_loss = float(np.mean(np.sort(domain_mses)[-max(1, int(len(domain_mses) * alpha)):]))
        worst_10pct = float(np.quantile(domain_mses, 0.90))
        corr = float(np.corrcoef(oof_preds, y_res)[0, 1])
        overall_sse = float(np.sum((y_res - oof_preds) ** 2))
        
        results.append({
            'alpha': alpha,
            'mean_domain_mse': mean_mse,
            'cvar_alpha_mse': cvar_loss,
            'worst_10pct_domain_mse': worst_10pct,
            'overall_sse': overall_sse,
            'correlation': corr
        })
        print(f"  alpha={alpha:4.2f}: Mean MSE={mean_mse:.4f}, CVaR_alpha={cvar_loss:.4f}, Worst-10%={worst_10pct:.4f}, Corr={corr:.4f}")
        
        if cvar_loss < best_cvar_loss:
            best_cvar_loss = cvar_loss
            best_alpha = alpha
            best_oof_preds = oof_preds.copy()
            
    res_df = pd.DataFrame(results)
    out_path = "results/stage62/stage62_cvar_results.csv"
    res_df.to_csv(out_path, index=False)
    print(f"Saved CVaR results to {out_path}")
    print(f"  Best alpha: {best_alpha} (CVaR = {best_cvar_loss:.4f})")
    
    np.save("results/stage62/cvar_best_oof_preds.npy", best_oof_preds)

if __name__ == "__main__":
    main()
