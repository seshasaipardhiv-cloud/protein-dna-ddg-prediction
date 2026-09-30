"""
Stage 68 - Script 27: Expert 7 - Cross-Partner Specialist
Evaluates the cross-partner coupling tensor z = [z_P, z_D, z_PD, z_shared] under LOCO.
Outputs:
  results/stage68/stage68_expert7_cross_partner.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 27: Expert 7 - Cross-Partner Specialist ===")
    
    cross = np.load("results/stage68/stage68_cross_partner_tensor.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    X_e7_dev = cross['Z_cross_dev']
    X_e7_bm  = cross['Z_cross_bm']
    
    scaler = StandardScaler()
    X_e7_dev_s = scaler.fit_transform(X_e7_dev)
    X_e7_bm_s  = scaler.transform(X_e7_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_e7_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(X_e7_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_e7_dev_s[train_idx], y_dev[train_idx])
        pred_e7_oof[val_idx] = reg.predict(X_e7_dev_s[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_e7_dev_s, y_dev)
    pred_e7_bm = final_reg.predict(X_e7_bm_s)
    
    sse_e7 = float(np.sum((y_dev - pred_e7_oof)**2))
    r_e7 = float(np.corrcoef(y_dev, pred_e7_oof)[0, 1])
    print(f"  Expert 7 (Cross-Partner) LOCO SSE: {sse_e7:.2f} (r = {r_e7:.4f})")
    
    out_path = "results/stage68/stage68_expert7_cross_partner.npz"
    np.savez_compressed(
        out_path,
        pred_e7_oof=pred_e7_oof.astype(np.float32),
        pred_e7_bm=pred_e7_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
