"""
Stage 69 - Script 22: Domain-Adaptive Energy Field
Applies test-time feature-statistic adaptation (AdaBN) to align structural energy fields:
  - Standardizes causal features using target-domain moments:
      X_bm_adapted = (X_bm - mu_bm) / sigma_bm * sigma_dev + mu_dev
  - Predicts energetic responses under domain-aligned test statistics
Outputs:
  results/stage69/stage69_adaptive_energy_field.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 22: Domain-Adaptive Energy Field ===")
    
    diff = np.load("results/stage69/stage69_difference_encoder.npz")
    cross = np.load("results/stage69/stage69_cross_partner_encoder.npz")
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    # Structural features for adaptive field: [Z_fused (128), Cross (81)]
    X_dev = np.hstack([diff['Z_fused_dev'], cross['Cross_dev']])
    X_bm  = np.hstack([diff['Z_fused_bm'],  cross['Cross_bm']])
    
    # Test-time feature normalization (AdaBN style: normalize benchmark with benchmark statistics)
    mu_dev = np.mean(X_dev, axis=0)
    std_dev = np.std(X_dev, axis=0) + 1e-5
    
    mu_bm = np.mean(X_bm, axis=0)
    std_bm = np.std(X_bm, axis=0) + 1e-5
    
    X_dev_norm = (X_dev - mu_dev) / std_dev
    X_bm_norm  = (X_bm  - mu_bm)  / std_bm  # Aligned to standard normal target domain
    
    gkf = GroupKFold(n_splits=5)
    pred_adabn_oof = np.zeros_like(y_dev)
    
    for train_idx, val_idx in gkf.split(X_dev_norm, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_dev_norm[train_idx], y_dev[train_idx])
        pred_adabn_oof[val_idx] = reg.predict(X_dev_norm[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_dev_norm, y_dev)
    pred_adabn_bm = final_reg.predict(X_bm_norm)
    
    sse_adabn = float(np.sum((y_dev - pred_adabn_oof)**2))
    r_adabn = float(np.corrcoef(y_dev, pred_adabn_oof)[0, 1])
    print(f"  Adaptive Energy Field LOCO SSE: {sse_adabn:.2f} (r = {r_adabn:.4f})")
    
    out_path = "results/stage69/stage69_adaptive_energy_field.npz"
    np.savez_compressed(
        out_path,
        pred_adabn_oof=pred_adabn_oof.astype(np.float32),
        pred_adabn_bm=pred_adabn_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
