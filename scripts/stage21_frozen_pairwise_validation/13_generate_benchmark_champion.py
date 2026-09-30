"""
Stage 21 - Step 13: Generate Benchmark Champion Predictions
===========================================================
Loads frozen benchmark champion predictions and experimental ground truth:
  N = 976, SST = 1444.0118, SSE = 1083.5003
Saves to data/stage21/benchmark_champion.npz.
"""

import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 13: GENERATE BENCHMARK CHAMPION PREDICTIONS")
    print("=" * 80)

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_champ_bench = pd.read_parquet("results/stage21/base/stage14_champion_bench.parquet")

    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_bench.columns else (
        'target' if 'target' in df_bench.columns else 'DeltaDeltaG'
    )
    y_true = df_bench[y_col].values.astype(np.float32)
    y_champ = df_champ_bench['stage14_final_pred'].values.astype(np.float32)

    assert len(y_true) == 976, f"Expected 976, got {len(y_true)}"
    assert len(y_champ) == 976, f"Expected 976, got {len(y_champ)}"

    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum((y_true - y_champ) ** 2))
    r2 = 1.0 - (sse / sst)
    r = float(np.corrcoef(y_true, y_champ)[0, 1])

    print(f"Benchmark Champion Baseline (N=976):")
    print(f"  Capital R² : {r2:.4f}")
    print(f"  Pearson r  : {r:.4f}")
    print(f"  SSE        : {sse:.4f}")
    print(f"  SST        : {sst:.4f}")

    assert abs(sst - 1444.0118) < 0.05
    assert abs(sse - 1083.5003) < 0.1

    np.savez_compressed(
        "data/stage21/benchmark_champion.npz",
        y_true=y_true,
        y_champ=y_champ,
        sst=sst,
        sse=sse
    )

    print("Benchmark champion predictions locked.")
    print("=" * 80)

if __name__ == "__main__":
    main()
