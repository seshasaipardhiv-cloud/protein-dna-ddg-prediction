"""
Stage 69 - Script 12: Branch B - MUT Structural Encoder
Encodes mutant physical state into invariant latent embedding Z_MUT:
  Z_MUT = Encoder_MUT(X_MUT)
Outputs:
  results/stage69/stage69_mut_encoder.npz
"""
import numpy as np
from sklearn.decomposition import PCA

def main():
    print("=== Stage 69 - Step 12: Branch B - MUT Structural Encoder ===")
    
    pairs = np.load("results/stage69/stage69_wt_mut_pairs.npz")
    X_mut_dev = pairs['X_mut_dev']
    X_mut_bm  = pairs['X_mut_bm']
    
    X_mut_all = np.vstack([X_mut_dev, X_mut_bm])
    pca = PCA(n_components=32, random_state=42).fit(X_mut_all)
    
    Z_mut_dev = pca.transform(X_mut_dev).astype(np.float32)
    Z_mut_bm  = pca.transform(X_mut_bm).astype(np.float32)
    
    out_path = "results/stage69/stage69_mut_encoder.npz"
    np.savez_compressed(
        out_path,
        Z_mut_dev=Z_mut_dev,
        Z_mut_bm=Z_mut_bm,
        dim=32
    )
    print(f"  MUT encoder constructed. Dimension: {Z_mut_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
