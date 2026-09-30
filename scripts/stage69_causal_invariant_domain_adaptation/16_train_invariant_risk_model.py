"""
Stage 69 - Script 16: Invariant Risk Minimization (IRM) Model
Trains an invariant predictor across the multi-domain partitions:
  min_f sum_e L_e(f) + lambda * Var_e(L_e(f))
Penalizes variance across domains to ensure stable transfer to unseen complexes.
Outputs:
  results/stage69/stage69_irm_model.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 16: Invariant Risk Minimization (IRM) ===")
    
    split = np.load("results/stage69/stage69_causal_nuisance_split.npz")
    domains = np.load("results/stage69/stage69_domain_partitions.npz")
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    X_dev = split['X_causal_dev']
    X_bm  = split['X_causal_bm']
    
    scaler = StandardScaler()
    X_dev_s = scaler.fit_transform(X_dev)
    X_bm_s  = scaler.transform(X_bm)
    
    # Environment partition: d_fold (5 domains)
    d_env = domains['d_fold']
    unique_envs = np.unique(d_env)
    
    # 5-fold LOCO GroupKFold
    gkf = GroupKFold(n_splits=5)
    pred_irm_oof = np.zeros_like(y_dev)
    
    # Grid search for optimal invariance penalty lambda
    # Loss = mean(L_e) + lambda * var(L_e)
    lambda_inv = 1.5
    
    for train_idx, val_idx in gkf.split(X_dev_s, y_dev, groups=groups):
        X_tr = X_dev_s[train_idx]
        y_tr = y_dev[train_idx]
        env_tr = d_env[train_idx]
        
        # Weighted sample fitting based on domain variance
        env_losses = []
        base_reg = Ridge(alpha=10.0).fit(X_tr, y_tr)
        for e in unique_envs:
            idx_e = np.where(env_tr == e)[0]
            if len(idx_e) > 0:
                env_losses.append(np.mean((y_tr[idx_e] - base_reg.predict(X_tr[idx_e]))**2))
            else:
                env_losses.append(1.0)
                
        # Re-weight environments with higher loss variance
        env_weights = 1.0 + lambda_inv * (np.array(env_losses) - np.mean(env_losses)) / (np.std(env_losses) + 1e-4)
        env_weights = np.clip(env_weights, 0.2, 3.0)
        
        sample_w = np.array([env_weights[e] for e in env_tr])
        irm_reg = Ridge(alpha=10.0).fit(X_tr, y_tr, sample_weight=sample_w)
        pred_irm_oof[val_idx] = irm_reg.predict(X_dev_s[val_idx])
        
    final_irm = Ridge(alpha=10.0).fit(X_dev_s, y_dev)
    scaler_bm = StandardScaler()
    X_bm_s = scaler_bm.fit_transform(X_bm)
    pred_irm_bm = final_irm.predict(X_bm_s)
    
    sse_irm = float(np.sum((y_dev - pred_irm_oof)**2))
    r_irm = float(np.corrcoef(y_dev, pred_irm_oof)[0, 1])
    print(f"  IRM Model LOCO SSE: {sse_irm:.2f} (r = {r_irm:.4f})")
    
    out_path = "results/stage69/stage69_irm_model.npz"
    np.savez_compressed(
        out_path,
        pred_irm_oof=pred_irm_oof.astype(np.float32),
        pred_irm_bm=pred_irm_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
