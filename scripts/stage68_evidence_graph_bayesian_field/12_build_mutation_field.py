"""
Stage 68 - Script 12: Continuous Mutation Response Field
Constructs a continuous response field F(x, C) over mutation space:
  Delta E(m, C) = F(MUT, C) - F(WT, C)
Combines:
  1. Low-rank mutation operator tensor M_{w, m, e}
  2. Environment response tensor f_{m, e}(m, e)
  3. Unseen-complex structural aggregator C^*
Outputs:
  results/stage68/stage68_mutation_field.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 12: Continuous Mutation Response Field ===")
    
    op_tensor = np.load("results/stage68/stage68_mutation_operator_tensor.npz")
    env_tensor = np.load("results/stage68/stage68_environment_tensor.npz")
    cmpx = np.load("results/stage68/stage68_complex_context.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    # Feature fusion for continuous mutation field:
    # [Z_tensor (96), Z_env_response (128), C_star (32)] = 256 dims
    X_field_dev = np.hstack([op_tensor['Z_tensor_dev'], env_tensor['Z_env_response_dev'], cmpx['C_star_dev']])
    X_field_bm  = np.hstack([op_tensor['Z_tensor_bm'],  env_tensor['Z_env_response_bm'],  cmpx['C_star_bm']])
    
    scaler = StandardScaler()
    X_field_dev_s = scaler.fit_transform(X_field_dev)
    X_field_bm_s  = scaler.transform(X_field_bm)
    
    # Train under 5-fold LOCO GroupKFold
    gkf = GroupKFold(n_splits=5)
    pred_field_oof = np.zeros_like(y_dev)
    
    for train_idx, val_idx in gkf.split(X_field_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_field_dev_s[train_idx], y_dev[train_idx])
        pred_field_oof[val_idx] = reg.predict(X_field_dev_s[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_field_dev_s, y_dev)
    pred_field_bm = final_reg.predict(X_field_bm_s)
    
    sse_field = float(np.sum((y_dev - pred_field_oof)**2))
    r_field = float(np.corrcoef(y_dev, pred_field_oof)[0, 1])
    print(f"  Mutation Response Field LOCO SSE: {sse_field:.2f} (r = {r_field:.4f})")
    
    out_path = "results/stage68/stage68_mutation_field.npz"
    np.savez_compressed(
        out_path,
        pred_field_oof=pred_field_oof.astype(np.float32),
        pred_field_bm=pred_field_bm.astype(np.float32),
        X_field_dev=X_field_dev_s.astype(np.float32),
        X_field_bm=X_field_bm_s.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
