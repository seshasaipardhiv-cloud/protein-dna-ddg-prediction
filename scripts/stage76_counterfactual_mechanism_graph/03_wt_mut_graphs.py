"""
Stage 76 - Script 03: Construct WT and MUT State Graphs (Axis A)
Constructs separate, explicit graph representations for WT and MUT states:
  G_WT  = (V_WT, E_WT, Z_WT)
  G_MUT = (V_MUT, E_MUT, Z_MUT)
Where:
  - Nodes (V): Physicochemical & structural states of mutated residue and microenvironment
  - Edges (E): Relational interaction profile (H-bonds, electrostatics, vdW packing, DNA phosphate/base contacts)
  - Latent Graph Embeddings (Z): Multiscale topological graph representation (64 dims)
Outputs:
  results/stage76/stage76_wt_mut_graphs.npz
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 76 - Step 03: Construct WT and MUT State Graphs ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Stage 60 WT and MUT graph datasets
    wt_data = np.load("results/stage60/stage60_wt_graph_features.npz")
    mut_data = np.load("results/stage60/stage60_mutant_graph_features.npz")
    
    G_wt_dev_base = wt_data['G_wt_tr_full']     # (1180, 45)
    G_wt_bench_base = wt_data['G_wt_bm_full']  # (976, 45)
    
    G_mut_dev_base = mut_data['G_mut_tr_full']   # (1180, 28)
    G_mut_bench_base = mut_data['G_mut_bm_full'] # (976, 28)
    
    wt_node_cols = list(wt_data['node_cols'])
    wt_edge_cols = list(wt_data['edge_cols'])
    mut_all_cols = list(mut_data['all_cols'])
    
    # 2. Load Multiscale graph embeddings from stage 2 features
    s2_tr = np.load("data/stage2_features/stage2_master_train_features.npz")
    s2_bm = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    
    z_wt_dev = s2_tr['wt_graph_feats']      # (1180, 64)
    z_wt_bench = s2_bm['wt_graph_feats']    # (976, 64)
    
    delta_z_dev = s2_tr['delta_graph_feats']   # (1180, 64)
    delta_z_bench = s2_bm['delta_graph_feats'] # (976, 64)
    
    z_mut_dev = z_wt_dev + delta_z_dev         # (1180, 64)
    z_mut_bench = z_wt_bench + delta_z_bench   # (976, 64)
    
    # 3. Assemble unified WT and MUT graph representations
    # G_wt: base features (45) + graph embedding (64) = 109 dims
    G_wt_dev = np.hstack([G_wt_dev_base, z_wt_dev]).astype(np.float32)
    G_wt_bench = np.hstack([G_wt_bench_base, z_wt_bench]).astype(np.float32)
    
    # G_mut: mutant features (28) + mutant graph embedding (64) = 92 dims
    G_mut_dev = np.hstack([G_mut_dev_base, z_mut_dev]).astype(np.float32)
    G_mut_bench = np.hstack([G_mut_bench_base, z_mut_bench]).astype(np.float32)
    
    out_file = "results/stage76/stage76_wt_mut_graphs.npz"
    np.savez_compressed(
        out_file,
        G_wt_dev=G_wt_dev,
        G_wt_bench=G_wt_bench,
        G_mut_dev=G_mut_dev,
        G_mut_bench=G_mut_bench,
        z_wt_dev=z_wt_dev,
        z_wt_bench=z_wt_bench,
        z_mut_dev=z_mut_dev,
        z_mut_bench=z_mut_bench,
        wt_node_cols=np.array(wt_node_cols),
        wt_edge_cols=np.array(wt_edge_cols),
        mut_all_cols=np.array(mut_all_cols)
    )
    
    print(f"  G_WT  constructed: Dev shape {G_wt_dev.shape}, Bench shape {G_wt_bench.shape}")
    print(f"  G_MUT constructed: Dev shape {G_mut_dev.shape}, Bench shape {G_mut_bench.shape}")
    print(f"  Saved WT/MUT state graphs to {out_file}")

if __name__ == "__main__":
    main()
