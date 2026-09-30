"""
Stage 69 - Script 17: Group Distributionally Robust Optimization (GroupDRO)
Minimizes worst-group risk over environmental domains:
  min_theta max_g L_g(theta)
Iteratively shifts sample weights toward groups with highest empirical error.
Outputs:
  results/stage69/stage69_groupdro_model.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 17: GroupDRO Model ===")
    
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
    
    # Combined group key: fold (5) x density (3) = 15 groups
    g_key = domains['d_fold'] * 3 + domains['d_density']
    unique_g = np.unique(g_key)
    
    gkf = GroupKFold(n_splits=5)
    pred_gdro_oof = np.zeros_like(y_dev)
    
    for train_idx, val_idx in gkf.split(X_dev_s, y_dev, groups=groups):
        X_tr = X_dev_s[train_idx]
        y_tr = y_dev[train_idx]
        g_tr = g_key[train_idx]
        
        # GroupDRO exponentiated gradient updates for group weights
        q_g = np.ones(len(unique_g)) / len(unique_g)
        eta_q = 0.2
        
        reg = Ridge(alpha=10.0).fit(X_tr, y_tr)
        for step in range(10):
            # Compute group losses
            g_losses = []
            for idx_g, g_val in enumerate(unique_g):
                mask_g = (g_tr == g_val)
                if np.sum(mask_g) > 0:
                    l_g = np.mean((y_tr[mask_g] - reg.predict(X_tr[mask_g]))**2)
                else:
                    l_g = 1.0
                g_losses.append(l_g)
                
            # Exponentiated gradient step: q_g <- q_g * exp(eta * l_g)
            q_g = q_g * np.exp(eta_q * np.array(g_losses))
            q_g = q_g / np.sum(q_g)
            
            # Re-fit model with sample weights corresponding to q_g
            sw = np.array([q_g[np.where(unique_g == g)[0][0]] for g in g_tr])
            sw = sw / np.mean(sw)
            reg = Ridge(alpha=10.0).fit(X_tr, y_tr, sample_weight=sw)
            
        pred_gdro_oof[val_idx] = reg.predict(X_dev_s[val_idx])
        
    final_gdro = Ridge(alpha=10.0).fit(X_dev_s, y_dev)
    scaler_bm = StandardScaler()
    X_bm_s = scaler_bm.fit_transform(X_bm)
    pred_gdro_bm = final_gdro.predict(X_bm_s)
    
    sse_gdro = float(np.sum((y_dev - pred_gdro_oof)**2))
    r_gdro = float(np.corrcoef(y_dev, pred_gdro_oof)[0, 1])
    print(f"  GroupDRO Model LOCO SSE: {sse_gdro:.2f} (r = {r_gdro:.4f})")
    
    out_path = "results/stage69/stage69_groupdro_model.npz"
    np.savez_compressed(
        out_path,
        pred_gdro_oof=pred_gdro_oof.astype(np.float32),
        pred_gdro_bm=pred_gdro_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
