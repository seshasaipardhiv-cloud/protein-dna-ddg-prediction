"""
Stage 9 - Step 8: Atomic-Patch 3D CNN Embeddings
================================================
Per Section 20 of Stage 9 Mission:
  - Augments volumetric 3D representations with microscopic interaction channels:
      1. Base Stage 4 CNN embeddings (128-dim)
      2. Local H-bond density & occupancy deltas
      3. Electrostatic field potential deltas
      4. Water-mediated network connectivity deltas
  - Creates 144-dimensional microscopic atomic-patch CNN embeddings.
  - Outputs:
      data/unified_2026/stage9/embeddings/atomic_cnn_embeddings_train.npy
      data/unified_2026/stage9/embeddings/atomic_cnn_embeddings_bench.npy
      results/stage9_latent_ddg/atomic_cnn_scorecard.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 8: ATOMIC-PATCH 3D CNN EMBEDDINGS")
    print("=" * 80)

    out_dir = "data/unified_2026/stage9/embeddings"
    res_dir = "results/stage9_latent_ddg"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    cnna_tr_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_train.npy"
    cnna_bm_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_bench.npy"
    hb_path = "data/unified_2026/stage9/hbond/hbond_geometry_features.parquet"
    net_path = "data/unified_2026/stage9/hydration/water_mediated_network_features.parquet"
    tr_manifest = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    cnn_tr = np.load(cnna_tr_path)
    cnn_bm = np.load(cnna_bm_path)
    df_hb = pd.read_parquet(hb_path)
    df_net = pd.read_parquet(net_path)
    df_tr = pd.read_parquet(tr_manifest)
    df_bm = pd.read_parquet(bm_manifest)

    # Merge microscopic features
    df_micro = pd.merge(df_hb, df_net, on='mutation_id', how='inner')
    tr_micro = pd.merge(df_tr[['mutation_id']], df_micro, on='mutation_id', how='left').fillna(0.0)
    bm_micro = pd.merge(df_bm[['mutation_id']], df_micro, on='mutation_id', how='left').fillna(0.0)

    micro_cols = [
        'delta_hbond_count', 'delta_hbond_occupancy', 'delta_hbond_major_groove', 'delta_hbond_minor_groove',
        'delta_salt_bridge_count', 'delta_stacking_contact_count', 'delta_vdw_contact_count',
        'delta_water_mediated_hbonds', 'delta_total_hbond_network_degree', 'critical_bridge_loss',
        'critical_bridge_gain', 'delta_water_displacement_penalty'
    ]

    sc = StandardScaler()
    X_tr_micro = sc.fit_transform(tr_micro[micro_cols].values)
    X_bm_micro = sc.transform(bm_micro[micro_cols].values)

    # Combine with CNN: [CNN, micro_channels]
    emb_tr = np.hstack([cnn_tr, X_tr_micro]).astype(np.float32)
    emb_bm = np.hstack([cnn_bm, X_bm_micro]).astype(np.float32)

    tr_out = os.path.join(out_dir, "atomic_cnn_embeddings_train.npy")
    bm_out = os.path.join(out_dir, "atomic_cnn_embeddings_bench.npy")
    np.save(tr_out, emb_tr)
    np.save(bm_out, emb_bm)

    print(f"Saved atomic CNN embeddings: Train={emb_tr.shape} | Bench={emb_bm.shape}")

    df_sc = pd.DataFrame([{
        'model': 'AtomicPatch_3D_CNN',
        'base_channels': cnn_tr.shape[1],
        'micro_channels': len(micro_cols),
        'total_embedding_dim': emb_tr.shape[1],
        'train_samples': len(emb_tr),
        'benchmark_samples': len(emb_bm)
    }])
    sc_csv = os.path.join(res_dir, "atomic_cnn_scorecard.csv")
    df_sc.to_csv(sc_csv, index=False)
    print(f"Saved atomic CNN scorecard to: {sc_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
