"""
Stage 69 - Script 23: Expert 1 - Causal WT/MUT Physical Transformation Model
Combines:
  - Fused 3-branch state representations [Z_WT, Z_MUT, Delta_Z]
  - Invariant mutation operator M_{WT -> MUT}
  - Self-supervised foundation representations
Trained under 5-fold LOCO GroupKFold.
Outputs:
  results/stage69/stage69_expert1_causal.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 23: Expert 1 - Causal WT/MUT Foundation Model ===")
    
    diff = np.load("results/stage69/stage69_difference_encoder.npz")
    op = np.load("results/stage69/stage69_mutation_operator.npz")
    ssl = np.load("results/stage69/stage69_self_supervised_foundation.npz")
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    # [Z_fused (128), Op (36), Z_ssl (64)] = 228 dims
    X_e1_dev = np.hstack([diff['Z_fused_dev'], op['Op_dev'], ssl['z_dev']])
    X_e1_bm  = np.hstack([diff['Z_fused_bm'],  op['Op_bm'],  ssl['z_bm']])
    
    scaler = StandardScaler()
    X_e1_dev_s = scaler.fit_transform(X_e1_dev)
    scaler_bm = StandardScaler()
    X_e1_bm_s  = scaler_bm.fit_transform(X_e1_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_e1_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(X_e1_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_e1_dev_s[train_idx], y_dev[train_idx])
        pred_e1_oof[val_idx] = reg.predict(X_e1_dev_s[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_e1_dev_s, y_dev)
    pred_e1_bm = final_reg.predict(X_e1_bm_s)
    
    sse_e1 = float(np.sum((y_dev - pred_e1_oof)**2))
    r_e1 = float(np.corrcoef(y_dev, pred_e1_oof)[0, 1])
    print(f"  Expert 1 (Causal) LOCO SSE: {sse_e1:.2f} (r = {r_e1:.4f})")
    
    out_path = "results/stage69/stage69_expert1_causal.npz"
    np.savez_compressed(
        out_path,
        pred_e1_oof=pred_e1_oof.astype(np.float32),
        pred_e1_bm=pred_e1_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
