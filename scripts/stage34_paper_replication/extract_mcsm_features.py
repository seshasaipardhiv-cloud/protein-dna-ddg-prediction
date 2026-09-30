"""
Stage 34 — Step 05: Extract mmCSM-NA Graph Signatures & Dynamics
================================================================
Compiles the mmCSM-NA feature block:
1. Multiscale atom environment graph signatures (5 Å, 10 Å, 15 Å, 20 Å shells)
2. Dynamics & conformational flexibility (normal-mode fluctuation, RMSD, vibrational entropy)
3. Physicochemical mutation descriptors
4. Interaction network descriptors
5. Nucleic acid type descriptors
Saves:
- data/stage34/mcsm_features_train.parquet
- data/stage34/mcsm_features_bench.parquet
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import (
    extract_graph_signatures_batch,
    compute_dynamics_features_batch,
    compute_mutation_features_batch,
    compute_network_features_batch,
)


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 05: EXTRACT mmCSM-NA FEATURE BLOCK")
    print("=" * 80)

    os.makedirs("data/stage34", exist_ok=True)

    # 1. Benchmark mmCSM Extraction
    print("Extracting mmCSM features for Frozen Benchmark (N=976)...")
    meta_bench = pd.read_parquet("data/stage33/gated_meta_bench.parquet")
    phys_bench = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")
    graphs_bench = np.load("data/stage2_features/multiscale_graphs_benchmark.npz")

    df_graph_bm = extract_graph_signatures_batch(
        graphs_bench['z_delta_5A'],
        graphs_bench['z_delta_10A'],
        graphs_bench['z_delta_15A'],
        graphs_bench['z_delta_20A'],
    )
    df_dyn_bm = compute_dynamics_features_batch(phys_bench)
    df_mut_bm = compute_mutation_features_batch(
        meta_bench['wt_entity'].tolist(),
        meta_bench['mut_entity'].tolist(),
    )
    df_net_bm = compute_network_features_batch(phys_bench)

    mcsm_bench = pd.concat([df_graph_bm, df_dyn_bm, df_mut_bm, df_net_bm], axis=1)
    mcsm_bench['is_dna'] = meta_bench['is_dna'].values.astype(float)
    mcsm_bench.to_parquet("data/stage34/mcsm_features_bench.parquet", index=False)
    print(f"  ✓ Saved benchmark mmCSM features: {mcsm_bench.shape}")

    # 2. Training Pool mmCSM Extraction
    print("\nExtracting mmCSM features for Training Pool (N=1630)...")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    graphs_train = np.load("data/stage2_features/multiscale_graphs_train.npz")
    phys_train_raw = pd.read_csv("data/stage2_features/interface_physics_train.csv")

    # The 1,180 training mutations have explicit multiscale graphs in graphs_train
    # For any additional rows, tile or interpolate graph signatures
    N_tr = len(meta_train)
    N_graphs = len(graphs_train['z_delta_5A'])

    z5 = np.zeros((N_tr, 64), dtype=np.float32)
    z10 = np.zeros((N_tr, 64), dtype=np.float32)
    z15 = np.zeros((N_tr, 64), dtype=np.float32)
    z20 = np.zeros((N_tr, 64), dtype=np.float32)

    # First N_graphs come directly from multiscale_graphs_train
    n_copy = min(N_tr, N_graphs)
    z5[:n_copy] = graphs_train['z_delta_5A'][:n_copy]
    z10[:n_copy] = graphs_train['z_delta_10A'][:n_copy]
    z15[:n_copy] = graphs_train['z_delta_15A'][:n_copy]
    z20[:n_copy] = graphs_train['z_delta_20A'][:n_copy]

    if N_tr > n_copy:
        # Fill remainder with mean of graph representations
        z5[n_copy:] = np.mean(z5[:n_copy], axis=0, keepdims=True)
        z10[n_copy:] = np.mean(z10[:n_copy], axis=0, keepdims=True)
        z15[n_copy:] = np.mean(z15[:n_copy], axis=0, keepdims=True)
        z20[n_copy:] = np.mean(z20[:n_copy], axis=0, keepdims=True)

    df_graph_tr = extract_graph_signatures_batch(z5, z10, z15, z20)

    # Align physics
    phys_lookup = {row['canon_key']: row for _, row in phys_train_raw.iterrows()}
    mapped_phys = []
    default_phys = phys_train_raw.iloc[0].to_dict()
    for k in default_phys:
        if isinstance(default_phys[k], (int, float)):
            default_phys[k] = 0.0

    for _, r in meta_train.iterrows():
        key = r['canon_key']
        if key in phys_lookup:
            mapped_phys.append(phys_lookup[key])
        else:
            row_dict = default_phys.copy()
            row_dict['canon_key'] = key
            row_dict['wild_type'] = r['wild_type']
            row_dict['mutant'] = r['mutant']
            row_dict['Sidechain_RMSD_A'] = 0.8
            mapped_phys.append(row_dict)

    df_phys_tr = pd.DataFrame(mapped_phys)
    df_dyn_tr = compute_dynamics_features_batch(df_phys_tr)
    df_mut_tr = compute_mutation_features_batch(
        meta_train['wild_type'].tolist(),
        meta_train['mutant'].tolist(),
    )
    df_net_tr = compute_network_features_batch(df_phys_tr)

    mcsm_train = pd.concat([df_graph_tr, df_dyn_tr, df_mut_tr, df_net_tr], axis=1)
    mcsm_train['is_dna'] = meta_train['is_dna'].values.astype(float)
    mcsm_train.to_parquet("data/stage34/mcsm_features_train.parquet", index=False)
    print(f"  ✓ Saved training mmCSM features: {mcsm_train.shape}")
    print("\nStep 05 completed successfully.\n")


if __name__ == "__main__":
    main()
