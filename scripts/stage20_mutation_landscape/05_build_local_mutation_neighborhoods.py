"""
Stage 20 - Step 05: Build Local Mutation Neighborhoods
======================================================
Calculates top-1, top-3, top-5, and top-10 nearest training neighbors:
  - Strict leakage prevention: no same-PDB labeled neighbors in training queries
  - Extracts neighborhood support density, mean neighbor label, and target variance
Saves neighborhood metrics in data/stage20/.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.mutation_landscape import MutationLandscapeGraph

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 05: BUILD LOCAL MUTATION NEIGHBORHOODS")
    print("=" * 80)

    # 1. Load data
    data_train = np.load("data/stage20/mutation_state_train.npz")
    data_bench = np.load("data/stage20/mutation_state_bench.npz")
    X_train = data_train['X']
    X_bench = data_bench['X']

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)

    pdb_train = df_train['pdb_id'].values if 'pdb_id' in df_train.columns else df_train['complex_id'].values
    pdb_bench = df_bench['pdb_id'].values if 'pdb_id' in df_bench.columns else df_bench['complex_id'].values

    # 2. Build Mutation Landscape Graph
    graph = MutationLandscapeGraph(k_neighbors=[1, 3, 5, 10])
    graph.fit(X_train, y_train, pdb_train)

    # 3. Query training neighborhoods (exclude same-PDB to avoid trivial self/same-complex matches)
    neigh_train = graph.query_neighborhoods(X_train, pdb_query=pdb_train, exclude_same_pdb=True)

    # 4. Query benchmark neighborhoods (benchmark complexes are unseen)
    neigh_bench = graph.query_neighborhoods(X_bench, pdb_query=pdb_bench, exclude_same_pdb=False)

    print(f"Train top-5 mean distance : {np.mean(neigh_train['support_mean_dist']):.4f}")
    print(f"Bench top-5 mean distance : {np.mean(neigh_bench['support_mean_dist']):.4f}")
    print(f"Train top-5 mean support  : {np.mean(neigh_train['support_density']):.4f}")
    print(f"Bench top-5 mean support  : {np.mean(neigh_bench['support_density']):.4f}")

    np.savez_compressed("data/stage20/neighborhoods_train.npz", **neigh_train)
    np.savez_compressed("data/stage20/neighborhoods_bench.npz", **neigh_bench)

    summary = {
        "k_neighbors": [1, 3, 5, 10],
        "train_mean_support_dist": float(np.mean(neigh_train['support_mean_dist'])),
        "bench_mean_support_dist": float(np.mean(neigh_bench['support_mean_dist'])),
        "train_mean_support_density": float(np.mean(neigh_train['support_density'])),
        "bench_mean_support_density": float(np.mean(neigh_bench['support_density']))
    }
    with open("results/stage20/stage20_neighborhoods_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Local mutation neighborhoods computed successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
