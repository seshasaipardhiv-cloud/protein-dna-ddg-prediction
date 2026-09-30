"""
Stage 69 - Script 13: Branch C - Difference & State Fusion Encoder
Constructs the physical transformation difference embedding:
  Z_Delta = F(Z_WT, Z_MUT, Z_MUT - Z_WT)
Fuses Branch A, Branch B, and Branch C:
  Z_fused = [Z_WT, Z_MUT, Z_Delta]
Outputs:
  results/stage69/stage69_difference_encoder.npz
"""
import numpy as np

def main():
    print("=== Stage 69 - Step 13: Branch C - Difference & State Fusion ===")
    
    wt = np.load("results/stage69/stage69_wt_encoder.npz")
    mut = np.load("results/stage69/stage69_mut_encoder.npz")
    
    Z_wt_dev = wt['Z_wt_dev']
    Z_wt_bm  = wt['Z_wt_bm']
    
    Z_mut_dev = mut['Z_mut_dev']
    Z_mut_bm  = mut['Z_mut_bm']
    
    # Difference vector
    Delta_Z_dev = (Z_mut_dev - Z_wt_dev).astype(np.float32)
    Delta_Z_bm  = (Z_mut_bm - Z_wt_bm).astype(np.float32)
    
    # Bilinear interaction term
    bilin_dev = (Z_wt_dev * Z_mut_dev).astype(np.float32)
    bilin_bm  = (Z_wt_bm * Z_mut_bm).astype(np.float32)
    
    # 3-branch fused representation: [Z_wt (32), Z_mut (32), Delta_Z (32), Bilinear (32)] = 128 dims
    Z_fused_dev = np.hstack([Z_wt_dev, Z_mut_dev, Delta_Z_dev, bilin_dev]).astype(np.float32)
    Z_fused_bm  = np.hstack([Z_wt_bm,  Z_mut_bm,  Delta_Z_bm,  bilin_bm]).astype(np.float32)
    
    out_path = "results/stage69/stage69_difference_encoder.npz"
    np.savez_compressed(
        out_path,
        Z_fused_dev=Z_fused_dev,
        Z_fused_bm=Z_fused_bm,
        Delta_Z_dev=Delta_Z_dev,
        Delta_Z_bm=Delta_Z_bm,
        fused_dim=Z_fused_dev.shape[1]
    )
    print(f"  3-Branch state fusion complete. Fused dimension: {Z_fused_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
