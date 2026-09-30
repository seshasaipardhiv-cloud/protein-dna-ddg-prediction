"""
Stage 19 - Step 16: Consolidate Grouped OOF Energy Predictions
=============================================================
Per Stage 19 Section 38:
Consolidates and validates OOF and benchmark predictions for the energy decomposition model.
Saves results/stage19/stage19_energy_predictions.parquet.
"""

import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 16: CONSOLIDATE ENERGY PREDICTIONS")
    print("=" * 80)

    df_train = pd.read_parquet("data/stage19/stage19_train_pool.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    data = np.load("data/stage19/energy_decomposition_predictions.npz")
    oof_pred = data['oof_pred']
    bench_pred = data['bench_pred']

    y_train = df_train['normalized_ddg_median'].values if 'normalized_ddg_median' in df_train.columns else (df_train['target'].values if 'target' in df_train.columns else df_train['DeltaDeltaG'].values)
    y_bench = df_bench['normalized_ddg_median'].values if 'normalized_ddg_median' in df_bench.columns else (df_bench['target'].values if 'target' in df_bench.columns else df_bench['DeltaDeltaG'].values)

    assert len(oof_pred) == len(df_train), "OOF size mismatch"
    assert len(bench_pred) == len(df_bench), "Bench size mismatch"

    df_out = pd.DataFrame({
        "mutation_id": df_bench.get('canonical_mutation_key', df_bench.index),
        "pdb_id": df_bench.get('pdb_id', df_bench.get('PDB', 'UNK')),
        "y_true": y_bench,
        "energy_pred": bench_pred,
        "energy_pred_phys": data['bench_pred_phys'],
        "energy_pred_neural": data['bench_pred_neural']
    })
    df_out.to_parquet("results/stage19/stage19_energy_predictions.parquet")

    sst = 1444.0118
    sse = np.sum((y_bench - bench_pred) ** 2)
    r2 = 1.0 - (sse / sst)
    r = np.corrcoef(y_bench, bench_pred)[0, 1]

    print(f"Energy Benchmark (N=976): Capital R² = {r2:.4f}, Pearson r = {r:.4f}, SSE = {sse:.4f}")
    print("Saved results/stage19/stage19_energy_predictions.parquet.")
    print("=" * 80)


if __name__ == "__main__":
    main()
