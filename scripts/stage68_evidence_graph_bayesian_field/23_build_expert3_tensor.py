"""
Stage 68 - Script 23: Expert 3 - Low-Rank Mutation x Environment Tensor
Evaluates the low-rank tensor response model M_{w, m, e} under LOCO.
Outputs:
  results/stage68/stage68_expert3_tensor.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 23: Expert 3 - Mutation x Environment Tensor ===")
    
    op_tensor = np.load("results/stage68/stage68_mutation_operator_tensor.npz")
    env_tensor = np.load("results/stage68/stage68_environment_tensor.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    X_e3_dev = np.hstack([op_tensor['Z_tensor_dev'], env_tensor['Z_env_response_dev']])
    X_e3_bm  = np.hstack([op_tensor['Z_tensor_bm'],  env_tensor['Z_env_response_bm']])
    
    scaler = StandardScaler()
    X_e3_dev_s = scaler.fit_transform(X_e3_dev)
    X_e3_bm_s  = scaler.transform(X_e3_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_e3_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(X_e3_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_e3_dev_s[train_idx], y_dev[train_idx])
        pred_e3_oof[val_idx] = reg.predict(X_e3_dev_s[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_e3_dev_s, y_dev)
    pred_e3_bm = final_reg.predict(X_e3_bm_s)
    
    sse_e3 = float(np.sum((y_dev - pred_e3_oof)**2))
    r_e3 = float(np.corrcoef(y_dev, pred_e3_oof)[0, 1])
    print(f"  Expert 3 (Tensor) LOCO SSE: {sse_e3:.2f} (r = {r_e3:.4f})")
    
    out_path = "results/stage68/stage68_expert3_tensor.npz"
    np.savez_compressed(
        out_path,
        pred_e3_oof=pred_e3_oof.astype(np.float32),
        pred_e3_bm=pred_e3_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
