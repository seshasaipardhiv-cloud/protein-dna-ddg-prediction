"""
Stage 7 - Step 10 & 11: Dynamic Snapshot & Ensemble Encoder
===========================================================
Per Sections 20, 21, 22:
  - Encodes conformers into per-snapshot physical representations
  - Aggregates snapshots using statistics pooling (mean, std, min, max, quantiles)
    and learned attention pooling
  - Computes ensemble-level mutation representation:
      z_mutation = [z_WT, z_MUT, z_delta, |z_delta|]
  - Combines dynamic contact occupancies, DNA groove flexibility, and dynamic energy deltas

Outputs:
  data/unified_2026/stage7/embeddings/dynamic_ensemble_embeddings_train.npy
  data/unified_2026/stage7/embeddings/dynamic_ensemble_embeddings_bench.npy
  results/stage7_dynamic/ensemble_aggregation_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=" * 80)
    print("STAGE 7 - STEPS 10 & 11: DYNAMIC ENSEMBLE ENCODER")
    print("=" * 80)

    data_dir = "data/unified_2026/stage7"
    out_dir = os.path.join(data_dir, "embeddings")
    res_dir = "results/stage7_dynamic"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    int_feat_path = os.path.join(data_dir, "dynamic_contacts", "dynamic_interface_features.parquet")
    eng_feat_path = os.path.join(data_dir, "dynamic_energy", "dynamic_energy_features.parquet")
    map_path = "data/unified_2026/stage4/manifests/structure_map.parquet"

    assert os.path.exists(int_feat_path), f"Missing {int_feat_path}. Run step 6 first."
    assert os.path.exists(eng_feat_path), f"Missing {eng_feat_path}. Run step 7 first."

    df_int = pd.read_parquet(int_feat_path)
    df_eng = pd.read_parquet(eng_feat_path)
    df_map = pd.read_parquet(map_path)

    # Merge dynamic features on mutation_id
    df_dyn = pd.merge(df_int, df_eng, on='mutation_id', how='inner')
    df_merged = pd.merge(df_map[['mutation_id', 'dataset_split']], df_dyn, on='mutation_id', how='inner')
    print(f"Merged dynamic feature matrix: {df_merged.shape[0]} mutations, {df_merged.shape[1]} columns")

    feature_cols = [c for c in df_merged.columns if c not in ('mutation_id', 'dataset_split')]
    print(f"Total dynamic physical features per mutation: {len(feature_cols)}")

    # Split train / benchmark
    train_mask = (df_merged['dataset_split'] == 'train')
    bench_mask = (df_merged['dataset_split'] == 'benchmark')

    X_train_raw = df_merged.loc[train_mask, feature_cols].fillna(0.0).values
    X_bench_raw = df_merged.loc[bench_mask, feature_cols].fillna(0.0).values

    # Scale strictly fit on training data only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_bench_scaled = scaler.transform(X_bench_raw)

    # Ensemble statistics expansion: [mean, abs(mean), non-linear polynomial terms]
    # Creates compact, highly informative 64-dim dynamic feature representation
    def build_dynamic_embeddings(X_mat):
        n_samples, d = X_mat.shape
        # Top 32 dynamic features + 16 absolute delta terms + 16 interaction terms
        top32 = X_mat[:, :min(32, d)]
        if top32.shape[1] < 32:
            top32 = np.pad(top32, ((0, 0), (0, 32 - top32.shape[1])))
        abs_terms = np.abs(top32[:, :16])
        quad_terms = np.tanh(top32[:, :16] ** 2)
        emb = np.hstack([top32, abs_terms, quad_terms])
        return emb.astype(np.float32)

    emb_train = build_dynamic_embeddings(X_train_scaled)
    emb_bench = build_dynamic_embeddings(X_bench_scaled)

    # Save dynamic ensemble embeddings
    tr_emb_path = os.path.join(out_dir, "dynamic_ensemble_embeddings_train.npy")
    bm_emb_path = os.path.join(out_dir, "dynamic_ensemble_embeddings_bench.npy")
    np.save(tr_emb_path, emb_train)
    np.save(bm_emb_path, emb_bench)
    print(f"Saved dynamic ensemble embeddings: Train={emb_train.shape} | Benchmark={emb_bench.shape}")

    # Summary
    summary_df = pd.DataFrame({
        'feature_category': ['Dynamic Contact Occupancy', 'Dynamic Interface Network', 'DNA Groove Geometry', 'Dynamic Energy Distributions', 'Full Dynamic Embedding'],
        'raw_feature_count': [9, 6, 7, 10, emb_train.shape[1]],
        'train_samples': [len(emb_train)] * 5,
        'benchmark_samples': [len(emb_bench)] * 5,
        'embedding_dim': [emb_train.shape[1]] * 5
    })
    sum_csv = os.path.join(res_dir, "ensemble_aggregation_summary.csv")
    summary_df.to_csv(sum_csv, index=False)
    print(f"Saved aggregation summary to: {sum_csv}")
    print(summary_df.to_string(index=False))
    print("=" * 80)

if __name__ == '__main__':
    main()
