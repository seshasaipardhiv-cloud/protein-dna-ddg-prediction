"""
Stage 70 - Script 09: Protein Structural Specialist Encoder
Extracts and trains the protein-specific structural representation:
  - WT and MUT protein backbone geometry, solvent accessibility, secondary structure
Outputs:
  results/stage70/stage70_protein_encoder.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 70 - Step 09: Protein Structural Specialist Encoder ===")
    
    found = np.load("results/stage70/stage70_multiview_foundation.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values
    groups = df_dev['complex_id'].values
    
    # Protein features: WT (128) + MUT (128) = 256 dims
    X_p_dev = np.hstack([found['Z_wt_dev'], found['Z_mut_dev']])
    X_p_bm  = np.hstack([found['Z_wt_bm'],  found['Z_mut_bm']])
    
    scaler_dev = StandardScaler()
    X_p_dev_s = scaler_dev.fit_transform(X_p_dev)
    scaler_bm = StandardScaler()
    X_p_bm_s  = scaler_bm.fit_transform(X_p_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_p_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_p_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_p_dev_s[tr], y_dev[tr])
        pred_p_oof[val] = reg.predict(X_p_dev_s[val])
        
    final_reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_p_dev_s, y_dev)
    pred_p_bm = final_reg.predict(X_p_bm_s)
    
    sse_p = float(np.sum((y_dev - pred_p_oof)**2))
    r_p   = float(np.corrcoef(y_dev, pred_p_oof)[0, 1])
    print(f"  Protein Encoder LOCO SSE: {sse_p:.2f} (r = {r_p:.4f})")
    
    out_file = "results/stage70/stage70_protein_encoder.npz"
    np.savez_compressed(
        out_file,
        Z_p_dev=X_p_dev.astype(np.float32),
        Z_p_bm=X_p_bm.astype(np.float32),
        pred_p_oof=pred_p_oof.astype(np.float32),
        pred_p_bm=pred_p_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
