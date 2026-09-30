"""
Stage 68 - Script 07: Environment-Specific Mutation Response Tensor
Explicitly learns f(m, e) rather than f(m) + f(e):
  hat{y} = f_m(m) + f_e(e) + f_{m, e}(m, e)
where:
  m = mutation operator + chemical transformation (32-dim)
  e = local structural environment (multiscale graph shell + interface physics, 64-dim)
  f_{m, e}(m, e) = neural tensor contraction between mutation and environment.
Outputs:
  results/stage68/stage68_environment_tensor.npz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 07: Environment-Specific Mutation Response Tensor ===")
    
    op_tensor = np.load("results/stage68/stage68_mutation_operator_tensor.npz")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    
    # m: mutation operator representation (32-dim)
    m_dev = op_tensor['WM_dev_proj']
    m_bm  = op_tensor['WM_bm_proj']
    
    # e: compressed multiscale structural environment (64-dim)
    ms_all = np.vstack([tr_feats['multiscale_graph_feats'], bm_feats['multiscale_graph_feats']])
    pca_env = PCA(n_components=64, random_state=42).fit(ms_all)
    e_dev = pca_env.transform(tr_feats['multiscale_graph_feats'])
    e_bm  = pca_env.transform(bm_feats['multiscale_graph_feats'])
    
    scaler_e = StandardScaler()
    e_dev_s = scaler_e.fit_transform(e_dev)
    e_bm_s  = scaler_e.transform(e_bm)
    
    scaler_m = StandardScaler()
    m_dev_s = scaler_m.fit_transform(m_dev)
    m_bm_s  = scaler_m.transform(m_bm)
    
    # Neural tensor contraction:
    # Cross-product interaction across top-16 principal axes
    # f_{m,e} = m_i * e_j (16 x 16 = 256 bilinear terms, projected to 32 dims via PCA)
    cross_dev = np.einsum('ni,nj->nij', m_dev_s[:, :16], e_dev_s[:, :16]).reshape(len(m_dev), 256)
    cross_bm  = np.einsum('ni,nj->nij', m_bm_s[:, :16],  e_bm_s[:, :16]).reshape(len(m_bm), 256)
    
    pca_cross = PCA(n_components=32, random_state=42).fit(cross_dev)
    f_me_dev = pca_cross.transform(cross_dev)
    f_me_bm  = pca_cross.transform(cross_bm)
    
    # Combined response representation: [f_m (32), f_e (64), f_{m,e} (32)] = 128 dims
    Z_env_response_dev = np.hstack([m_dev_s, e_dev_s, f_me_dev]).astype(np.float32)
    Z_env_response_bm  = np.hstack([m_bm_s,  e_bm_s,  f_me_bm]).astype(np.float32)
    
    out_path = "results/stage68/stage68_environment_tensor.npz"
    np.savez_compressed(
        out_path,
        Z_env_response_dev=Z_env_response_dev,
        Z_env_response_bm=Z_env_response_bm,
        f_me_dev=f_me_dev.astype(np.float32),
        f_me_bm=f_me_bm.astype(np.float32)
    )
    print(f"  Environment response tensor constructed. Shape: {Z_env_response_dev.shape}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
