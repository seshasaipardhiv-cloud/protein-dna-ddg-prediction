"""
Stage 69 - Script 14: Cross-Partner Binding Energy Encoder
Constructs the explicit protein-DNA binding interaction field:
  Z_P:  Protein structural channel
  Z_D:  DNA groove & geometry channel
  Z_I:  Interface contact network
  Z_PD = CrossAttention(Z_P, Z_D, Z_I)
  E_PD = Bilinear binding energy = Z_P^T W(Z_I) Z_D
Outputs:
  results/stage69/stage69_cross_partner_encoder.npz
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 14: Cross-Partner Binding Energy Encoder ===")
    
    mv = np.load("results/stage69/stage69_multiview_representations.npz")
    V_dev = mv['V_dev']
    V_bm  = mv['V_bm']
    
    # Partition views into Protein, DNA, and Interface channels
    # Protein channel: sequence (ESM) + geometry (WT graph) -> 32 dims
    pca_p = PCA(n_components=32, random_state=42).fit(np.vstack([V_dev[:, 0:64], V_bm[:, 0:64]]))
    Z_P_dev = pca_p.transform(V_dev[:, 0:64]).astype(np.float32)
    Z_P_bm  = pca_p.transform(V_bm[:, 0:64]).astype(np.float32)
    
    # DNA channel: DNA shape + packing -> 16 dims
    pca_d = PCA(n_components=16, random_state=42).fit(np.vstack([V_dev[:, 64:96], V_bm[:, 64:96]]))
    Z_D_dev = pca_d.transform(V_dev[:, 64:96]).astype(np.float32)
    Z_D_bm  = pca_d.transform(V_bm[:, 64:96]).astype(np.float32)
    
    # Interface channel: contacts + H-bonds + electrostatics -> 16 dims
    pca_i = PCA(n_components=16, random_state=42).fit(np.vstack([V_dev[:, 96:128], V_bm[:, 96:128]]))
    Z_I_dev = pca_i.transform(V_dev[:, 96:128]).astype(np.float32)
    Z_I_bm  = pca_i.transform(V_bm[:, 96:128]).astype(np.float32)
    
    # Bilinear cross-partner coupling: outer product of top-4 Z_P and top-4 Z_D gated by Z_I
    cross_dev = np.einsum('ni,nj->nij', Z_P_dev[:, :4], Z_D_dev[:, :4]).reshape(len(Z_P_dev), 16)
    cross_bm  = np.einsum('ni,nj->nij', Z_P_bm[:, :4],  Z_D_bm[:, :4]).reshape(len(Z_P_bm), 16)
    
    Z_PD_dev = cross_dev * Z_I_dev
    Z_PD_bm  = cross_bm  * Z_I_bm
    
    # Binding energy scalar proxy: sum of cross terms
    E_PD_dev = np.sum(Z_PD_dev, axis=1, keepdims=True)
    E_PD_bm  = np.sum(Z_PD_bm,  axis=1, keepdims=True)
    
    # Full cross-partner representation: [Z_P (32), Z_D (16), Z_I (16), Z_PD (16), E_PD (1)] = 81 dims
    Cross_dev = np.hstack([Z_P_dev, Z_D_dev, Z_I_dev, Z_PD_dev, E_PD_dev]).astype(np.float32)
    Cross_bm  = np.hstack([Z_P_bm,  Z_D_bm,  Z_I_bm,  Z_PD_bm,  E_PD_bm]).astype(np.float32)
    
    out_path = "results/stage69/stage69_cross_partner_encoder.npz"
    np.savez_compressed(
        out_path,
        Cross_dev=Cross_dev,
        Cross_bm=Cross_bm,
        E_PD_dev=E_PD_dev,
        E_PD_bm=E_PD_bm,
        dim=Cross_dev.shape[1]
    )
    print(f"  Cross-partner encoder constructed. Dimension: {Cross_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
