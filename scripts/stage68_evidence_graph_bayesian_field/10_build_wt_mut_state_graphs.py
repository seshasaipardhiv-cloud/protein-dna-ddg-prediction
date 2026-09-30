"""
Stage 68 - Script 10: Build WT and MUT State Representations
Constructs separate structural representations for the wild-type and mutant states:
  E(WT, C)  <- X_WT  = [AA_WT (20), Graph_WT (64), Shell_WT (32), Physics_WT (38)]
  E(MUT, C) <- X_MUT = [AA_MUT (20), Graph_MUT (64), Shell_MUT (32), Physics_MUT (38)]
Enforces physical difference structure:
  Delta_E = E(WT, C) - E(MUT, C)
Outputs:
  results/stage68/stage68_wt_mut_state_graphs.npz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

AA_LIST = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 
           'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
AA_MAP = {aa: i for i, aa in enumerate(AA_LIST)}

def encode_aa(aa_series):
    enc = np.zeros((len(aa_series), len(AA_LIST)), dtype=np.float32)
    for i, a in enumerate(aa_series):
        idx = AA_MAP.get(a, 0)
        enc[i, idx] = 1.0
    return enc

def main():
    print("=== Stage 68 - Step 10: Build WT and MUT State Graphs ===")
    
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    df_bm  = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    
    wt_dev = np.asarray(df_dev['wild_type'].values)
    mut_dev = np.asarray(df_dev['mutant'].values)
    wt_bm = np.asarray(df_bm['wild_type'].values)
    mut_bm = np.asarray(df_bm['mutant'].values)
    
    W_dev = encode_aa(wt_dev)
    M_dev = encode_aa(mut_dev)
    W_bm  = encode_aa(wt_bm)
    M_bm  = encode_aa(mut_bm)
    
    # WT graph features
    G_wt_dev = tr_feats['wt_graph_feats']
    G_wt_bm  = bm_feats['wt_graph_feats']
    
    # MUT graph features = WT graph features + Delta graph features
    G_mut_dev = tr_feats['wt_graph_feats'] + tr_feats['delta_graph_feats']
    G_mut_bm  = bm_feats['wt_graph_feats'] + bm_feats['delta_graph_feats']
    
    # Scaled physics features
    scaler_phys = StandardScaler()
    P_dev = scaler_phys.fit_transform(tr_feats['phys_feats'])
    P_bm  = scaler_phys.transform(bm_feats['phys_feats'])
    
    # Multiscale shell (reduced to 32 dims)
    ms_all = np.vstack([tr_feats['multiscale_graph_feats'], bm_feats['multiscale_graph_feats']])
    pca_ms = PCA(n_components=32, random_state=42).fit(ms_all)
    S_dev = pca_ms.transform(tr_feats['multiscale_graph_feats'])
    S_bm  = pca_ms.transform(bm_feats['multiscale_graph_feats'])
    
    # Assemble X_WT and X_MUT
    # Dimensions: 20 (AA) + 64 (Graph) + 32 (Shell) + 38 (Physics) = 154 dims
    X_wt_dev  = np.hstack([W_dev, G_wt_dev, S_dev, P_dev]).astype(np.float32)
    X_mut_dev = np.hstack([M_dev, G_mut_dev, S_dev, P_dev]).astype(np.float32)
    
    X_wt_bm  = np.hstack([W_bm, G_wt_bm, S_bm, P_bm]).astype(np.float32)
    X_mut_bm = np.hstack([M_bm, G_mut_bm, S_bm, P_bm]).astype(np.float32)
    
    # Delta state representation: X_wt - X_mut
    Delta_X_dev = (X_wt_dev - X_mut_dev).astype(np.float32)
    Delta_X_bm  = (X_wt_bm - X_mut_bm).astype(np.float32)
    
    out_path = "results/stage68/stage68_wt_mut_state_graphs.npz"
    np.savez_compressed(
        out_path,
        X_wt_dev=X_wt_dev, X_mut_dev=X_mut_dev,
        X_wt_bm=X_wt_bm,   X_mut_bm=X_mut_bm,
        Delta_X_dev=Delta_X_dev, Delta_X_bm=Delta_X_bm
    )
    print(f"  WT and MUT state representations built. State dimension: {X_wt_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
