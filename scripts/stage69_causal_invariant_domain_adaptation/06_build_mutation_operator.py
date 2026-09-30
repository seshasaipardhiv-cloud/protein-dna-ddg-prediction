"""
Stage 69 - Script 06: Invariant Causal Mutation Operator
Constructs context-invariant operator representations:
  - Transition tensor M_{WT -> MUT}
  - Physicochemical property differences (charge, volume, hydropathy, polarity)
  - Directional transformation vector
Outputs:
  results/stage69/stage69_mutation_operator.npz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

AA_LIST = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 
           'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
AA_MAP = {aa: i for i, aa in enumerate(AA_LIST)}

AA_PHYS = {
    'A': [0.0, 1.8, 88.6, 0.0],
    'R': [1.0, -4.5, 173.4, 1.0],
    'N': [0.0, -3.5, 114.1, 1.0],
    'D': [-1.0, -3.5, 111.1, 1.0],
    'C': [0.0, 2.5, 108.5, 0.0],
    'Q': [0.0, -3.5, 143.8, 1.0],
    'E': [-1.0, -3.5, 138.4, 1.0],
    'G': [0.0, -0.4, 60.1, 0.0],
    'H': [0.5, -3.2, 153.2, 1.0],
    'I': [0.0, 4.5, 166.7, 0.0],
    'L': [0.0, 3.8, 166.7, 0.0],
    'K': [1.0, -3.9, 168.6, 1.0],
    'M': [0.0, 1.9, 162.9, 0.0],
    'F': [0.0, 2.8, 189.9, 0.0],
    'P': [0.0, -1.6, 112.7, 0.0],
    'S': [0.0, -0.8, 89.0, 1.0],
    'T': [0.0, -0.7, 116.1, 1.0],
    'W': [0.0, -0.9, 227.8, 0.0],
    'Y': [0.0, -1.3, 193.6, 1.0],
    'V': [0.0, 4.2, 140.0, 0.0]
}

def get_op_features(wt_series, mut_series):
    N = len(wt_series)
    W = np.zeros((N, 20), dtype=np.float32)
    M = np.zeros((N, 20), dtype=np.float32)
    delta_phys = np.zeros((N, 4), dtype=np.float32)
    
    for i, (w, m) in enumerate(zip(wt_series, mut_series)):
        idx_w = AA_MAP.get(w, 0)
        idx_m = AA_MAP.get(m, 0)
        W[i, idx_w] = 1.0
        M[i, idx_m] = 1.0
        
        pw = np.array(AA_PHYS.get(w, [0.0, 0.0, 120.0, 0.0]))
        pm = np.array(AA_PHYS.get(m, [0.0, 0.0, 120.0, 0.0]))
        delta_phys[i] = pm - pw
        
    # Transition outer product: 20 x 20 = 400
    WM = np.einsum('ni,nj->nij', W, M).reshape(N, 400)
    return W, M, delta_phys, WM

def main():
    print("=== Stage 69 - Step 06: Invariant Mutation Operator ===")
    
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    df_bm  = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    
    wt_dev = np.asarray(df_dev['wild_type'].values)
    mut_dev = np.asarray(df_dev['mutant'].values)
    wt_bm = np.asarray(df_bm['wild_type'].values)
    mut_bm = np.asarray(df_bm['mutant'].values)
    
    W_dev, M_dev, phys_dev, WM_dev = get_op_features(wt_dev, mut_dev)
    W_bm,  M_bm,  phys_bm,  WM_bm  = get_op_features(wt_bm, mut_bm)
    
    # Project 400-dim transition matrix to 32 dims via SVD
    svd = TruncatedSVD(n_components=32, random_state=42).fit(WM_dev)
    WM_dev_proj = svd.transform(WM_dev)
    WM_bm_proj  = svd.transform(WM_bm)
    
    # Combine operator features: [WM_proj (32), delta_phys (4)] = 36 dims
    Op_dev = np.hstack([WM_dev_proj, phys_dev]).astype(np.float32)
    Op_bm  = np.hstack([WM_bm_proj,  phys_bm]).astype(np.float32)
    
    out_path = "results/stage69/stage69_mutation_operator.npz"
    np.savez_compressed(
        out_path,
        Op_dev=Op_dev,
        Op_bm=Op_bm,
        WM_dev_proj=WM_dev_proj.astype(np.float32),
        WM_bm_proj=WM_bm_proj.astype(np.float32)
    )
    print(f"  Mutation operator constructed. Dimension: {Op_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
