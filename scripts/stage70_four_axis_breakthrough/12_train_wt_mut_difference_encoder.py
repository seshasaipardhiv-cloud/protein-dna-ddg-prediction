"""
Stage 70 - Script 12: Paired WT/MUT Difference Operator Encoder
Trains the physical transformation difference representation:
  - Fuses Delta Z = Z_MUT - Z_WT with the mutation operator M_{WT -> MUT}
  - Produces pure difference state predictions
Outputs:
  results/stage70/stage70_difference_encoder.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 70 - Step 12: Paired WT/MUT Difference Encoder ===")
    
    found = np.load("results/stage70/stage70_multiview_foundation.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values
    groups = df_dev['complex_id'].values
    
    # Difference features: Delta_Z (128) + Op (36) = 164 dims
    X_diff_dev = np.hstack([found['Z_diff_dev'], found['Op_dev']])
    X_diff_bm  = np.hstack([found['Z_diff_bm'],  found['Op_bm']])
    
    scaler_dev = StandardScaler()
    X_diff_dev_s = scaler_dev.fit_transform(X_diff_dev)
    scaler_bm = StandardScaler()
    X_diff_bm_s  = scaler_bm.fit_transform(X_diff_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_diff_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_diff_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_diff_dev_s[tr], y_dev[tr])
        pred_diff_oof[val] = reg.predict(X_diff_dev_s[val])
        
    final_reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_diff_dev_s, y_dev)
    pred_diff_bm = final_reg.predict(X_diff_bm_s)
    
    sse_diff = float(np.sum((y_dev - pred_diff_oof)**2))
    r_diff   = float(np.corrcoef(y_dev, pred_diff_oof)[0, 1])
    print(f"  Difference Operator LOCO SSE: {sse_diff:.2f} (r = {r_diff:.4f})")
    
    out_file = "results/stage70/stage70_difference_encoder.npz"
    np.savez_compressed(
        out_file,
        Z_diff_dev=X_diff_dev.astype(np.float32),
        Z_diff_bm=X_diff_bm.astype(np.float32),
        pred_diff_oof=pred_diff_oof.astype(np.float32),
        pred_diff_bm=pred_diff_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
