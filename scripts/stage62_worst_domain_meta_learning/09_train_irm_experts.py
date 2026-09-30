"""
Stage 62 - Script 09: Train IRM Experts
Implements Invariant Risk Minimization (IRM-v1) across pseudo-domains,
evaluating lambda_IRM in [0, 0.01, 0.03, 0.1, 0.3, 1.0] across cross-validation folds
using ultra-fast vectorized domain matrix operations.
"""

import os
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

def build_domain_matrix(domains):
    unique_domains = np.unique(domains)
    D = len(unique_domains)
    N = len(domains)
    M = np.zeros((D, N))
    for idx_d, d in enumerate(unique_domains):
        idx = np.where(domains == d)[0]
        if len(idx) > 0:
            M[idx_d, idx] = 1.0 / len(idx)
    return M, unique_domains

def make_irm_objective(X, y, M, l2_reg, lambda_irm):
    N = len(y)
    def obj(w):
        p = X @ w
        e = y - p
        mse = np.mean(e ** 2)
        l2 = l2_reg * np.sum(w ** 2)
        if lambda_irm <= 0:
            return mse + l2
        g_mat = M @ (e * p)
        pen = np.sum(g_mat ** 2)
        return mse + l2 + lambda_irm * pen
    return obj

def main():
    print("=== Stage 62 - Step 09: Train IRM Experts ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    folds = targets_df['fold'].values
    y_res = targets_df['e_59'].values
    domains = domains_df['domain_kmeans_64'].values
    
    # Chemistry + Low-dim invariant representation
    X = np.column_stack([feats_dev['XA'], feats_dev['XH']])
    
    lambda_grid = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
    results = []
    best_oof_preds = None
    best_lambda = None
    best_worst_domain_mse = 999.0
    
    for lam in lambda_grid:
        oof_preds = np.zeros(len(targets_df))
        for f in sorted(np.unique(folds)):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_va = scaler.transform(X[va_idx])
            
            M_tr, _ = build_domain_matrix(domains[tr_idx])
            loss_fn = make_irm_objective(X_tr, y_res[tr_idx], M_tr, 0.05, lam)
            
            res = minimize(
                loss_fn,
                np.zeros(X.shape[1]),
                method='L-BFGS-B',
                options={'maxiter': 60}
            )
            w_opt = res.x
            oof_preds[va_idx] = X_va @ w_opt
            
        # Compute metrics across pseudo-domains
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
            'lambda_irm': lam,
            'mean_domain_mse': mean_mse,
            'worst_10pct_domain_mse': worst_mse,
            'overall_sse': overall_sse,
            'correlation': corr
        })
        print(f"  lambda_IRM={lam:4.2f}: Mean MSE={mean_mse:.4f}, Worst-10% MSE={worst_mse:.4f}, Corr={corr:.4f}")
        
        if worst_mse < best_worst_domain_mse:
            best_worst_domain_mse = worst_mse
            best_lambda = lam
            best_oof_preds = oof_preds.copy()
            
    res_df = pd.DataFrame(results)
    out_path = "results/stage62/stage62_irm_results.csv"
    res_df.to_csv(out_path, index=False)
    print(f"Saved IRM evaluation to {out_path}")
    print(f"  Best lambda_IRM: {best_lambda} (Worst 10% MSE = {best_worst_domain_mse:.4f})")
    
    np.save("results/stage62/irm_best_oof_preds.npy", best_oof_preds)

if __name__ == "__main__":
    main()
