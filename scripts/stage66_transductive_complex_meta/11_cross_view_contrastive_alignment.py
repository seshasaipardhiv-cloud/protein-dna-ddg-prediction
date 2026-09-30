"""
Stage 66 - Script 11: Cross-View Contrastive Alignment & Complex Conditioning
Aligns multi-view representations and computes bilinear complex-conditioned modulation:
  z_i = z_{universal} (+) (z_{universal} (*) c_j)
Outputs: results/stage66/stage66_aligned_representations.npz
"""
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 66 - Step 11: Cross-View Contrastive Alignment ===")

    fused_npz = np.load("results/stage66/stage66_fused_multiview.npz")
    z_fused_dev = fused_npz['z_fused_dev']
    z_fused_b   = fused_npz['z_fused_bench']

    trans_npz = np.load("results/stage66/stage66_structural_transformations.npz")
    T_dev = trans_npz['T_dev']
    T_b   = trans_npz['T_bench']

    ctx_npz = np.load("results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz")
    c_dev = ctx_npz['c_dev']
    c_b   = ctx_npz['c_bench']

    # 1. Universal Mutation Physics (16 dims)
    pca_univ = PCA(n_components=16, random_state=42)
    z_univ_dev = pca_univ.fit_transform(np.hstack([z_fused_dev, T_dev]))
    z_univ_b   = pca_univ.transform(np.hstack([z_fused_b, T_b]))

    # 2. Complex-Conditioned Interaction Term: z_univ (*) c_j (Rank-16 Hadamard / Bilinear)
    # Project c_j to 16 dims to match z_univ
    c_dev_16 = c_dev[:, :16]
    c_b_16   = c_b[:, :16]
    z_cond_dev = z_univ_dev * c_dev_16
    z_cond_b   = z_univ_b   * c_b_16

    # 3. Concatenated Universal + Complex-Conditioned + Pure Complex: (N, 48)
    Z_align_dev = np.hstack([z_univ_dev, z_cond_dev, c_dev[:, :16]])
    Z_align_b   = np.hstack([z_univ_b,   z_cond_b,   c_b[:, :16]])

    scaler = StandardScaler()
    Z_align_dev_s = scaler.fit_transform(Z_align_dev)
    Z_align_b_s   = scaler.transform(Z_align_b)

    print(f"  Aligned Conditioned representation: Dev {Z_align_dev_s.shape}, Bench {Z_align_b_s.shape}")

    out_path = "results/stage66/stage66_aligned_representations.npz"
    np.savez_compressed(
        out_path,
        Z_dev=Z_align_dev_s,
        Z_bench=Z_align_b_s,
        z_univ_dev=z_univ_dev,
        z_univ_bench=z_univ_b,
        z_cond_dev=z_cond_dev,
        z_cond_bench=z_cond_b
    )
    print(f"  Saved aligned conditioned representations to {out_path}")

if __name__ == "__main__":
    main()
