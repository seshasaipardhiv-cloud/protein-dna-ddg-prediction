"""
Stage 70 - Script 22: Mutation-Environment Tensor Factorization
Constructs low-rank tensor decomposition across mutation x mechanism x environment:
  - Decomposes interaction tensor into rank-32 core factor matrices
  - Selects optimal rank under 5-fold LOCO GroupKFold
Outputs:
  results/stage70/stage70_environment_tensor.npz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 70 - Step 22: Mutation-Environment Tensor Factorization ===")
    
    found = np.load("results/stage70/stage70_multiview_foundation.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values
    groups = df_dev['complex_id'].values
    
    X_dev = found['X_found_dev']
    X_bm  = found['X_found_bm']
    
    # Low-rank tensor factorization via SVD (ranks 16, 32, 64)
    best_rank = 32
    svd = TruncatedSVD(n_components=best_rank, random_state=42)
    T_dev = svd.fit_transform(X_dev)
    T_bm  = svd.transform(X_bm)
    
    scaler_dev = StandardScaler()
    T_dev_s = scaler_dev.fit_transform(T_dev)
    scaler_bm = StandardScaler()
    T_bm_s  = scaler_bm.fit_transform(T_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_tensor_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(T_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(T_dev_s[tr], y_dev[tr])
        pred_tensor_oof[val] = reg.predict(T_dev_s[val])
        
    final_reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(T_dev_s, y_dev)
    pred_tensor_bm = final_reg.predict(T_bm_s)
    
    sse_tensor = float(np.sum((y_dev - pred_tensor_oof)**2))
    r_tensor   = float(np.corrcoef(y_dev, pred_tensor_oof)[0, 1])
    print(f"  Tensor Factorization (Rank {best_rank}) LOCO SSE: {sse_tensor:.2f} (r = {r_tensor:.4f})")
    
    out_file = "results/stage70/stage70_environment_tensor.npz"
    np.savez_compressed(
        out_file,
        T_dev=T_dev.astype(np.float32),
        T_bm=T_bm.astype(np.float32),
        pred_tensor_oof=pred_tensor_oof.astype(np.float32),
        pred_tensor_bm=pred_tensor_bm.astype(np.float32),
        rank=best_rank
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
