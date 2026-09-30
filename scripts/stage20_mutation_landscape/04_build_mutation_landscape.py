"""
Stage 20 - Step 04: Build Mutation State & Landscape
====================================================
Constructs structured mutation state vectors x_i:
  - WT / MUT identity and physicochemical chemistry
  - Local sequence and 3D structural geometry
  - Interface context & structural novelty scoring
  - Operational champion predictions
Saves structured state representations in data/stage20/.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.mutation_state import StructuredMutationStateBuilder

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 04: BUILD MUTATION STATE & LANDSCAPE")
    print("=" * 80)

    # 1. Load datasets
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # 2. Load local geometry
    geom_train = np.load("data/stage18/local_geometry_train.npz")['X']
    geom_bench = np.load("data/stage18/local_geometry_bench.npz")['X']

    # 3. Load champion baseline predictions
    df_champ_oof = pd.read_parquet("results/stage20/base/stage14_champion_oof.parquet")
    df_champ_bench = pd.read_parquet("results/stage20/base/stage14_champion_bench.parquet")

    # Use stage14_final_pred or pred
    champ_train = df_champ_oof['stage14_final_pred'].values if 'stage14_final_pred' in df_champ_oof.columns else df_champ_oof['y_pred'].values
    champ_bench = df_champ_bench['stage14_final_pred'].values if 'stage14_final_pred' in df_champ_bench.columns else df_champ_bench['y_pred'].values

    # Interface features (if available in stage4, extract columns)
    interface_cols = [c for c in df_train.columns if any(k in c.lower() for k in ['sasa', 'pack', 'cavity', 'hbond', 'contact'])]
    if len(interface_cols) >= 8:
        if_train = df_train[interface_cols[:8]].fillna(0).values.astype(np.float32)
        if_bench = df_bench[interface_cols[:8]].fillna(0).values.astype(np.float32)
    else:
        if_train = np.zeros((len(df_train), 8), dtype=np.float32)
        if_bench = np.zeros((len(df_bench), 8), dtype=np.float32)

    # 4. Build structured mutation state
    builder = StructuredMutationStateBuilder()
    builder.fit_reference(geom_train[:, :48])

    X_train = builder.build_features(df_train, geom_train, champ_train, if_train)
    X_bench = builder.build_features(df_bench, geom_bench, champ_bench, if_bench)

    print(f"X_train shape: {X_train.shape}")
    print(f"X_bench shape: {X_bench.shape}")

    # Save to data/stage20/
    np.savez_compressed(
        "data/stage20/mutation_state_train.npz",
        X=X_train,
        train_centroid=builder.train_centroid,
        train_std=builder.train_std
    )
    np.savez_compressed(
        "data/stage20/mutation_state_bench.npz",
        X=X_bench
    )

    summary = {
        "N_train": len(X_train),
        "N_bench": len(X_bench),
        "state_dimension": int(X_train.shape[1]),
        "feature_blocks": {
            "wt_props": "cols 0:6",
            "mut_props": "cols 6:12",
            "deltas": "cols 12:18",
            "magnitude": "col 18",
            "is_protein": "col 19",
            "local_geom": "cols 20:68",
            "interface": "cols 68:76",
            "novelty": "col 76",
            "champion_pred": "col 77"
        }
    }
    with open("results/stage20/stage20_landscape_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Mutation state representation successfully constructed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
