"""
Stage 69 - Script 05: Multi-View Structural Representation
Constructs 11 distinct physical views:
  1. Geometry:        WT graph deformation features
  2. Chemistry:       Amino acid / base physicochemical properties
  3. Contact Network: Multi-scale contact graph shells
  4. H-Bond:          Interface polar hydrogen-bonding network
  5. Electrostatics:  Interface Coulomb and charge potentials
  6. Packing:         Van der Waals core density and packing
  7. DNA Shape:       Nucleic acid groove geometry and step parameters
  8. Sequence:        Evolutionary ESM embeddings (1280-dim)
  9. Graph Edit:      Delta graph edge and coordinate differences
  10. Operator:       WT->MUT discrete operator tensor
  11. Long-Range:     Spatial electrostatic multipole decay
Outputs:
  results/stage69/stage69_multiview_representations.npz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 05: Multi-View Structural Representations ===")
    
    pairs = np.load("results/stage69/stage69_wt_mut_pairs.npz")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    
    # 1. Geometry (WT graph 64)
    geom_dev = tr_feats['wt_graph_feats']
    geom_bm  = bm_feats['wt_graph_feats']
    
    # 2. Chemistry (first 20 dims of pairs)
    chem_dev = pairs['X_wt_dev'][:, :20] - pairs['X_mut_dev'][:, :20]
    chem_bm  = pairs['X_wt_bm'][:, :20] - pairs['X_mut_bm'][:, :20]
    
    # 3. Contact network (multiscale shells 448 -> 32)
    ms_all = np.vstack([tr_feats['multiscale_graph_feats'], bm_feats['multiscale_graph_feats']])
    pca_ms = PCA(n_components=32, random_state=42).fit(ms_all)
    net_dev = pca_ms.transform(tr_feats['multiscale_graph_feats'])
    net_bm  = pca_ms.transform(bm_feats['multiscale_graph_feats'])
    
    # 4-6. Physics mechanisms (phys_feats: H-bond, elec, packing, solvation)
    P_dev = tr_feats['phys_feats']
    P_bm  = bm_feats['phys_feats']
    elec_dev = P_dev[:, 0:4]
    elec_bm  = P_bm[:, 0:4]
    hbond_dev = P_dev[:, 4:8]
    hbond_bm  = P_bm[:, 4:8]
    pack_dev  = P_dev[:, 12:16]
    pack_bm   = P_bm[:, 12:16]
    
    # 7. DNA shape (from phys_feats DNA groove section)
    dna_dev = P_dev[:, 20:24]
    dna_bm  = P_bm[:, 20:24]
    
    # 8. Sequence (ESM 1280 -> 48)
    esm_all = np.vstack([tr_feats['esm_feats'], bm_feats['esm_feats']])
    pca_esm = PCA(n_components=48, random_state=42).fit(esm_all)
    seq_dev = pca_esm.transform(tr_feats['esm_feats'])
    seq_bm  = pca_esm.transform(bm_feats['esm_feats'])
    
    # 9. Graph edit (delta graph feats 64)
    edit_dev = tr_feats['delta_graph_feats']
    edit_bm  = bm_feats['delta_graph_feats']
    
    # 10. Operator (Delta_X from pairs)
    op_dev = pairs['Delta_X_dev'][:, :20]
    op_bm  = pairs['Delta_X_bm'][:, :20]
    
    # 11. Long range (phys_feats multipoles)
    long_dev = P_dev[:, 28:32]
    long_bm  = P_bm[:, 28:32]
    
    # Standardize all views
    views_dev = [geom_dev, chem_dev, net_dev, elec_dev, hbond_dev, pack_dev, dna_dev, seq_dev, edit_dev, op_dev, long_dev]
    views_bm  = [geom_bm,  chem_bm,  net_bm,  elec_bm,  hbond_bm,  pack_bm,  dna_bm,  seq_bm,  edit_bm,  op_bm,  long_bm]
    
    scaled_views_dev = []
    scaled_views_bm  = []
    for v_d, v_b in zip(views_dev, views_bm):
        sc = StandardScaler()
        scaled_views_dev.append(sc.fit_transform(v_d))
        scaled_views_bm.append(sc.transform(v_b))
        
    V_dev = np.hstack(scaled_views_dev).astype(np.float32)
    V_bm  = np.hstack(scaled_views_bm).astype(np.float32)
    
    out_path = "results/stage69/stage69_multiview_representations.npz"
    np.savez_compressed(
        out_path,
        V_dev=V_dev,
        V_bm=V_bm,
        n_views=11,
        total_dim=V_dev.shape[1]
    )
    print(f"  Multi-view structural representations built. Total features: {V_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
