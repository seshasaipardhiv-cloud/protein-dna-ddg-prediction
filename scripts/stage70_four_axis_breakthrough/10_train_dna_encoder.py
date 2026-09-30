"""
Stage 70 - Script 10: DNA Structural Specialist Encoder
Extracts and trains the DNA-specific binding and conformation representation:
  - DNA groove geometry, base stacking, bend/tilt curvature, electrostatic fields
Outputs:
  results/stage70/stage70_dna_encoder.npz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 70 - Step 10: DNA Structural Specialist Encoder ===")
    
    found = np.load("results/stage70/stage70_multiview_foundation.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values
    groups = df_dev['complex_id'].values
    
    # DNA channel: DNA shape + stacking + grooves from views (indices 64:96)
    V_dev = found['Views_dev']
    V_bm  = found['Views_bm']
    
    pca_d = PCA(n_components=16, random_state=42).fit(np.vstack([V_dev[:, 64:96], V_bm[:, 64:96]]))
    Z_dna_dev = pca_d.transform(V_dev[:, 64:96]).astype(np.float32)
    Z_dna_bm  = pca_d.transform(V_bm[:, 64:96]).astype(np.float32)
    
    scaler_dev = StandardScaler()
    X_d_dev_s = scaler_dev.fit_transform(Z_dna_dev)
    X_d_bm_s  = scaler_dev.transform(Z_dna_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_d_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_d_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_d_dev_s[tr], y_dev[tr])
        pred_d_oof[val] = reg.predict(X_d_dev_s[val])
        
    final_reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_d_dev_s, y_dev)
    pred_d_bm = final_reg.predict(X_d_bm_s)
    
    sse_d = float(np.sum((y_dev - pred_d_oof)**2))
    r_d   = float(np.corrcoef(y_dev, pred_d_oof)[0, 1])
    print(f"  DNA Encoder LOCO SSE: {sse_d:.2f} (r = {r_d:.4f})")
    
    out_file = "results/stage70/stage70_dna_encoder.npz"
    np.savez_compressed(
        out_file,
        Z_dna_dev=Z_dna_dev.astype(np.float32),
        Z_dna_bm=Z_dna_bm.astype(np.float32),
        pred_d_oof=pred_d_oof.astype(np.float32),
        pred_d_bm=pred_d_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
