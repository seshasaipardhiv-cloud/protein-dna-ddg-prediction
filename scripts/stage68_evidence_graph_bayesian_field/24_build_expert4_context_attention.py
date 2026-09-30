"""
Stage 68 - Script 24: Expert 4 - Complex-Conditioned Cross-Attention
Combines query-to-context cross attention features z_attn with complex structural aggregator C^*.
Outputs:
  results/stage68/stage68_expert4_context_attention.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 24: Expert 4 - Complex-Conditioned Cross-Attention ===")
    
    attn = np.load("results/stage68/stage68_cross_attention.npz")
    cmpx = np.load("results/stage68/stage68_complex_context.npz")
    field = np.load("results/stage68/stage68_mutation_field.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    X_e4_dev = np.hstack([attn['z_attn_dev'], cmpx['C_star_dev'], field['X_field_dev'][:, :32]])
    X_e4_bm  = np.hstack([attn['z_attn_bm'],  cmpx['C_star_bm'],  field['X_field_bm'][:, :32]])
    
    scaler = StandardScaler()
    X_e4_dev_s = scaler.fit_transform(X_e4_dev)
    X_e4_bm_s  = scaler.transform(X_e4_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_e4_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(X_e4_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_e4_dev_s[train_idx], y_dev[train_idx])
        pred_e4_oof[val_idx] = reg.predict(X_e4_dev_s[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_e4_dev_s, y_dev)
    pred_e4_bm = final_reg.predict(X_e4_bm_s)
    
    sse_e4 = float(np.sum((y_dev - pred_e4_oof)**2))
    r_e4 = float(np.corrcoef(y_dev, pred_e4_oof)[0, 1])
    print(f"  Expert 4 (Context Attention) LOCO SSE: {sse_e4:.2f} (r = {r_e4:.4f})")
    
    out_path = "results/stage68/stage68_expert4_context_attention.npz"
    np.savez_compressed(
        out_path,
        pred_e4_oof=pred_e4_oof.astype(np.float32),
        pred_e4_bm=pred_e4_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
