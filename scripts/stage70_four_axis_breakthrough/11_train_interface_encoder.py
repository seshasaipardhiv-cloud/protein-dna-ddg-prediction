"""
Stage 70 - Script 11: Interface Topology Encoder
Extracts and trains the protein-DNA interface graph topology representation:
  - Inter-molecular contact network, H-bond bridges, water-mediated contacts
Outputs:
  results/stage70/stage70_interface_encoder.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 70 - Step 11: Interface Topology Encoder ===")
    
    cross = np.load("results/stage69/stage69_cross_partner_encoder.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values
    groups = df_dev['complex_id'].values
    
    # Interface representations [Z_I, Z_PD, E_PD]
    Z_iface_dev = cross['Cross_dev']
    Z_iface_bm  = cross['Cross_bm']
    
    scaler_dev = StandardScaler()
    X_i_dev_s = scaler_dev.fit_transform(Z_iface_dev)
    scaler_bm = StandardScaler()
    X_i_bm_s  = scaler_bm.fit_transform(Z_iface_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_i_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_i_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_i_dev_s[tr], y_dev[tr])
        pred_i_oof[val] = reg.predict(X_i_dev_s[val])
        
    final_reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_i_dev_s, y_dev)
    pred_i_bm = final_reg.predict(X_i_bm_s)
    
    sse_i = float(np.sum((y_dev - pred_i_oof)**2))
    r_i   = float(np.corrcoef(y_dev, pred_i_oof)[0, 1])
    print(f"  Interface Encoder LOCO SSE: {sse_i:.2f} (r = {r_i:.4f})")
    
    out_file = "results/stage70/stage70_interface_encoder.npz"
    np.savez_compressed(
        out_file,
        Z_iface_dev=Z_iface_dev.astype(np.float32),
        Z_iface_bm=Z_iface_bm.astype(np.float32),
        pred_i_oof=pred_i_oof.astype(np.float32),
        pred_i_bm=pred_i_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
