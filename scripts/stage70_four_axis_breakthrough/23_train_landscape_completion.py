"""
Stage 70 - Script 23: Low-Rank Neural Landscape Completion
Completes the mutation energy landscape matrix L_C(m, e) via low-rank matrix factorization:
  - Fuses tensor factors with pairwise landscape constraints
Outputs:
  results/stage70/stage70_landscape_completion.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 70 - Step 23: Low-Rank Neural Landscape Completion ===")
    
    t_data = np.load("results/stage70/stage70_environment_tensor.npz")
    p_data = np.load("results/stage70/stage70_pairwise_model.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values
    groups = df_dev['complex_id'].values
    
    # Combined landscape representation: Tensor (32) + Pairwise pred (1)
    X_land_dev = np.column_stack([t_data['T_dev'], p_data['pred_pair_oof']])
    X_land_bm  = np.column_stack([t_data['T_bm'],  p_data['pred_pair_bm']])
    
    scaler_dev = StandardScaler()
    X_l_dev_s = scaler_dev.fit_transform(X_land_dev)
    scaler_bm = StandardScaler()
    X_l_bm_s  = scaler_bm.fit_transform(X_land_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_land_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_l_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_l_dev_s[tr], y_dev[tr])
        pred_land_oof[val] = reg.predict(X_l_dev_s[val])
        
    final_reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_l_dev_s, y_dev)
    pred_land_bm = final_reg.predict(X_l_bm_s)
    
    sse_land = float(np.sum((y_dev - pred_land_oof)**2))
    r_land   = float(np.corrcoef(y_dev, pred_land_oof)[0, 1])
    print(f"  Landscape Completion LOCO SSE: {sse_land:.2f} (r = {r_land:.4f})")
    
    out_file = "results/stage70/stage70_landscape_completion.npz"
    np.savez_compressed(
        out_file,
        pred_land_oof=pred_land_oof.astype(np.float32),
        pred_land_bm=pred_land_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
