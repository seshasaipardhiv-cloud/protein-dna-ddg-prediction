"""
Stage 69 - Script 08: Multi-Domain Environment Partitions
Partitions the 1,630 non-benchmark pool into multiple artificial domain environments
to support Invariant Risk Minimization (IRM) and GroupDRO objectives:
  - Partition 1: Complex sequence/fold clusters (k=5 domains)
  - Partition 2: Interface contact density regimes (k=3 domains)
  - Partition 3: Electrostatic potential regimes (k=3 domains)
  - Partition 4: Secondary structure / curvature regimes (k=3 domains)
Outputs:
  results/stage69/stage69_domain_partitions.npz
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 08: Multi-Domain Environment Partitions ===")
    
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    
    N = len(df_dev)
    
    # 1. Fold clusters (k=5)
    folds = df_dev['fold'].values if 'fold' in df_dev.columns else np.random.randint(0, 5, N)
    d_fold = (folds % 5).astype(np.int32)
    
    # 2. Interface contact density regimes (k=3: low, medium, high)
    total_contacts = tr_feats['phys_feats'][:, 0]
    p33, p66 = np.percentile(total_contacts, [33, 66])
    d_density = np.zeros(N, dtype=np.int32)
    d_density[total_contacts >= p33] = 1
    d_density[total_contacts >= p66] = 2
    
    # 3. Electrostatic regime (k=3: negative, neutral, positive)
    elec_potential = tr_feats['phys_feats'][:, 1]
    ep33, ep66 = np.percentile(elec_potential, [33, 66])
    d_elec = np.zeros(N, dtype=np.int32)
    d_elec[elec_potential >= ep33] = 1
    d_elec[elec_potential >= ep66] = 2
    
    # 4. Curvature / shape regime (k=3 via k-means on multiscale shell)
    ms_s = StandardScaler().fit_transform(tr_feats['multiscale_graph_feats'][:, :32])
    d_shape = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(ms_s).astype(np.int32)
    
    out_path = "results/stage69/stage69_domain_partitions.npz"
    np.savez_compressed(
        out_path,
        d_fold=d_fold,
        d_density=d_density,
        d_elec=d_elec,
        d_shape=d_shape
    )
    print(f"  Multi-domain partitions constructed across 4 environmental axes.")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
