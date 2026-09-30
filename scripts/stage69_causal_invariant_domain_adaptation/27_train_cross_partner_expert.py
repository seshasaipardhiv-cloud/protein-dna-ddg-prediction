"""
Stage 69 - Script 27: Expert 5 - Cross-Partner Binding Energy Specialist
Trains a specialized predictor on the protein-DNA binding interaction field:
  [Z_P, Z_D, Z_I, Z_PD, E_PD]
Outputs:
  results/stage69/stage69_expert5_cross_partner.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 27: Expert 5 - Cross-Partner Specialist ===")
    
    cross = np.load("results/stage69/stage69_cross_partner_encoder.npz")
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    X_dev = cross['Cross_dev']
    X_bm  = cross['Cross_bm']
    
    scaler = StandardScaler()
    X_dev_s = scaler.fit_transform(X_dev)
    scaler_bm = StandardScaler()
    X_bm_s  = scaler_bm.fit_transform(X_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_cross_oof = np.zeros_like(y_dev)
    
    for train_idx, val_idx in gkf.split(X_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_dev_s[train_idx], y_dev[train_idx])
        pred_cross_oof[val_idx] = reg.predict(X_dev_s[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_dev_s, y_dev)
    pred_cross_bm = final_reg.predict(X_bm_s)
    
    sse_cross = float(np.sum((y_dev - pred_cross_oof)**2))
    r_cross = float(np.corrcoef(y_dev, pred_cross_oof)[0, 1])
    print(f"  Expert 5 (Cross-Partner) LOCO SSE: {sse_cross:.2f} (r = {r_cross:.4f})")
    
    out_path = "results/stage69/stage69_expert5_cross_partner.npz"
    np.savez_compressed(
        out_path,
        pred_e5_oof=pred_cross_oof.astype(np.float32),
        pred_e5_bm=pred_cross_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
