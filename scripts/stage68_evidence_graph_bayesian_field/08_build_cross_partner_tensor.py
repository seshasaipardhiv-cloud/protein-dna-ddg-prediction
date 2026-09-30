"""
Stage 68 - Script 08: Cross-Partner Coupling Tensor
Constructs partitioned latent channels:
  z = [z_P, z_D, z_PD, z_shared]
where:
  z_P:      Protein-side structural features (ESM projection, 32-dim)
  z_D:      DNA-side geometry & groove interactions (16-dim)
  z_PD:     Cross-partner interface interaction tensor (32-dim)
  z_shared: Universal physical invariants (electrostatics, SASA, contacts, 16-dim)
Outputs:
  results/stage68/stage68_cross_partner_tensor.npz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 08: Cross-Partner Coupling Tensor ===")
    
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    
    # 1. z_P: Protein-side features from ESM (1280 -> 32 dims via PCA)
    print("  Extracting z_P (Protein channel)...")
    esm_all = np.vstack([tr_feats['esm_feats'], bm_feats['esm_feats']])
    pca_p = PCA(n_components=32, random_state=42).fit(esm_all)
    z_P_dev = pca_p.transform(tr_feats['esm_feats'])
    z_P_bm  = pca_p.transform(bm_feats['esm_feats'])
    
    # 2. z_D: DNA-side geometry & contact shell (from multiscale shell, 448 -> 16 dims)
    print("  Extracting z_D (DNA channel)...")
    ms_all = np.vstack([tr_feats['multiscale_graph_feats'], bm_feats['multiscale_graph_feats']])
    pca_d = PCA(n_components=16, random_state=42).fit(ms_all)
    z_D_dev = pca_d.transform(tr_feats['multiscale_graph_feats'])
    z_D_bm  = pca_d.transform(bm_feats['multiscale_graph_feats'])
    
    # 3. z_PD: Cross-partner bilinear coupling (outer product between top-8 z_P and top-4 z_D)
    print("  Computing z_PD (Cross-partner coupling)...")
    scaler_p = StandardScaler()
    z_P_dev_s = scaler_p.fit_transform(z_P_dev)
    z_P_bm_s  = scaler_p.transform(z_P_bm)
    
    scaler_d = StandardScaler()
    z_D_dev_s = scaler_d.fit_transform(z_D_dev)
    z_D_bm_s  = scaler_d.transform(z_D_bm)
    
    pd_dev = np.einsum('ni,nj->nij', z_P_dev_s[:, :8], z_D_dev_s[:, :4]).reshape(len(z_P_dev), 32)
    pd_bm  = np.einsum('ni,nj->nij', z_P_bm_s[:, :8],  z_D_bm_s[:, :4]).reshape(len(z_P_bm), 32)
    z_PD_dev = pd_dev
    z_PD_bm  = pd_bm
    
    # 4. z_shared: Universal physical invariants (phys_feats 38 -> 16 dims)
    print("  Extracting z_shared (Universal physics channel)...")
    phys_all = np.vstack([tr_feats['phys_feats'], bm_feats['phys_feats']])
    pca_shared = PCA(n_components=16, random_state=42).fit(phys_all)
    z_shared_dev = pca_shared.transform(tr_feats['phys_feats'])
    z_shared_bm  = pca_shared.transform(bm_feats['phys_feats'])
    
    # Concatenate into full partitioned latent: [32, 16, 32, 16] = 96 dims
    Z_cross_dev = np.hstack([z_P_dev_s, z_D_dev_s, z_PD_dev, z_shared_dev]).astype(np.float32)
    Z_cross_bm  = np.hstack([z_P_bm_s,  z_D_bm_s,  z_PD_bm,  z_shared_bm]).astype(np.float32)
    
    out_path = "results/stage68/stage68_cross_partner_tensor.npz"
    np.savez_compressed(
        out_path,
        Z_cross_dev=Z_cross_dev,
        Z_cross_bm=Z_cross_bm,
        z_P_dev=z_P_dev.astype(np.float32),
        z_P_bm=z_P_bm.astype(np.float32),
        z_D_dev=z_D_dev.astype(np.float32),
        z_D_bm=z_D_bm.astype(np.float32),
        z_PD_dev=z_PD_dev.astype(np.float32),
        z_PD_bm=z_PD_bm.astype(np.float32),
        z_shared_dev=z_shared_dev.astype(np.float32),
        z_shared_bm=z_shared_bm.astype(np.float32)
    )
    print(f"  Cross-partner tensor built. Partitioned dimension: {Z_cross_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
