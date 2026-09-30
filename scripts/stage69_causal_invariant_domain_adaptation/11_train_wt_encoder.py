"""
Stage 69 - Script 11: Branch A - WT Structural Encoder
Encodes wild-type physical state into invariant latent embedding Z_WT:
  Z_WT = Encoder_WT(X_WT)
Outputs:
  results/stage69/stage69_wt_encoder.npz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 11: Branch A - WT Structural Encoder ===")
    
    pairs = np.load("results/stage69/stage69_wt_mut_pairs.npz")
    X_wt_dev = pairs['X_wt_dev']
    X_wt_bm  = pairs['X_wt_bm']
    
    X_wt_all = np.vstack([X_wt_dev, X_wt_bm])
    pca = PCA(n_components=32, random_state=42).fit(X_wt_all)
    
    Z_wt_dev = pca.transform(X_wt_dev).astype(np.float32)
    Z_wt_bm  = pca.transform(X_wt_bm).astype(np.float32)
    
    out_path = "results/stage69/stage69_wt_encoder.npz"
    np.savez_compressed(
        out_path,
        Z_wt_dev=Z_wt_dev,
        Z_wt_bm=Z_wt_bm,
        dim=32
    )
    print(f"  WT encoder constructed. Dimension: {Z_wt_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
