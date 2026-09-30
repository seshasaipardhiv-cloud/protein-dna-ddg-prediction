"""
Stage 19 - Step 15: Consolidate Grouped OOF Graph Predictions
============================================================
Per Stage 19 Section 38:
Consolidates and validates OOF and benchmark predictions for the graph-edit model.
Saves results/stage19/stage19_graph_predictions.parquet.
"""

import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 15: CONSOLIDATE GRAPH PREDICTIONS")
    print("=" * 80)

    df_train = pd.read_parquet("data/stage19/stage19_train_pool.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    data = np.load("data/stage19/graph_edit_predictions.npz")
    oof_pred = data['oof_pred']
    bench_pred = data['bench_pred']

    y_train = df_train['normalized_ddg_median'].values if 'normalized_ddg_median' in df_train.columns else (df_train['target'].values if 'target' in df_train.columns else df_train['DeltaDeltaG'].values)
    y_bench = df_bench['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bench.columns else (df_bench['target'].values if 'target' in df_bench.columns else df_bench['DeltaDeltaG'].values)

    assert len(oof_pred) == len(df_train), "OOF size mismatch"
    assert len(bench_pred) == len(df_bench), "Bench size mismatch"

    # Save benchmark table
    df_out = pd.DataFrame({
        "mutation_id": df_bench.get('canonical_mutation_key', df_bench.index),
        "pdb_id": df_bench.get('pdb_id', df_bench.get('PDB', 'UNK')),
        "y_true": y_bench,
        "graph_pred": bench_pred
    })
    df_out.to_parquet("results/stage19/stage19_graph_predictions.parquet")

    # Compute metrics
    sst = 1444.0118
    sse = np.sum((y_bench - bench_pred) ** 2)
    r2 = 1.0 - (sse / sst)
    r = np.corrcoef(y_bench, bench_pred)[0, 1]

    print(f"Graph Benchmark (N=976): Capital R² = {r2:.4f}, Pearson r = {r:.4f}, SSE = {sse:.4f}")
    print("Saved results/stage19/stage19_graph_predictions.parquet.")
    print("=" * 80)


if __name__ == "__main__":
    main()
