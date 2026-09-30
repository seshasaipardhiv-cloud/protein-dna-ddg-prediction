"""
Stage 62 - Script 15: Domain Adversarial Training
Iteratively trains a residual predictor f(x) and domain adversary D(z)
to suppress domain predictability while maximizing residual accuracy.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 62 - Step 15: Domain Adversarial Training ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    X_dev = np.column_stack([feats_dev['XA'], feats_dev['XB'], feats_dev['XH']])
    scaler = StandardScaler()
    X = scaler.fit_transform(X_dev)
    y = targets_df['e_59'].values
    
    # Target domains: structural regime codes (19 domains)
    domains = domains_df['domain_struct'].values
    unique_d = np.unique(domains)
    D = len(unique_d)
    N, F = X.shape
    
    # Domain one-hot
    Y_d = np.zeros((N, D))
    for i, d in enumerate(domains):
        Y_d[i, d] = 1.0
        
    # Adversarial alternating training
    # w_pred: weights for residual prediction
    # W_adv: weights for domain prediction from X * (I - P_adv)
    w_pred = np.zeros(F)
    lr = 0.05
    reg = 0.1
    lambda_adv = 0.5
    
    for epoch in range(40):
        # 1. Update adversary: W_adv = argmin ||X W_adv - Y_d||^2 + reg ||W_adv||^2
        W_adv = np.linalg.solve(X.T @ X + 10.0 * np.eye(F), X.T @ Y_d)
        
        # 2. Gradient of adversary wrt X: grad_adv = (X W_adv - Y_d) @ W_adv.T
        grad_adv_X = (X @ W_adv - Y_d) @ W_adv.T
        
        # 3. Update predictor: minimize MSE on y, but penalized if aligning with adversary
        pred = X @ w_pred
        err = pred - y
        grad_pred = (2.0 / N) * (X.T @ err) + 2 * reg * w_pred
        
        # Invariance adjustment: subtract projection along domain gradient direction
        dom_dir = np.mean(grad_adv_X, axis=0)
        grad_pred = grad_pred - lambda_adv * dom_dir
        
        w_pred = w_pred - lr * grad_pred
        
    pred_res = X @ w_pred
    corr = np.corrcoef(pred_res, y)[0, 1]
    rmse = np.sqrt(np.mean((pred_res - y) ** 2))
    print(f"Domain-adversarial predictor correlation: {corr:.4f}, RMSE: {rmse:.4f}")
    
    out_df = pd.DataFrame({
        'mutation_id': np.arange(N),
        'e_59': y,
        'adversarial_pred': pred_res
    })
    out_path = "results/stage62/stage62_domain_adversarial.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved adversarial results to {out_path}")

if __name__ == "__main__":
    main()
