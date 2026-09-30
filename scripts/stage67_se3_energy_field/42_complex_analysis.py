"""
Stage 67 - Script 42: Per-Complex Detailed Analysis
Produces complete per-complex breakdown across all 93 unseen complexes:
  results/stage67/STAGE67_COMPLEX_ANALYSIS.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 42: Per-Complex Benchmark Analysis ===")

    bench = pd.read_csv("results/stage67/STAGE67_PREDICTIONS.csv")

    records = []
    for cid, group in bench.groupby('complex_id'):
        y_true = group['y_true'].values
        y_s64  = group['y_stage64'].values
        y_s66  = group['y_stage66'].values
        y_s67  = group['y_stage67'].values

        n_mut = len(group)
        sse_64 = float(np.sum((y_true - y_s64)**2))
        sse_66 = float(np.sum((y_true - y_s66)**2))
        sse_67 = float(np.sum((y_true - y_s67)**2))

        records.append({
            'complex_id': cid,
            'n_mutations': n_mut,
            'sse_stage64': sse_64,
            'sse_stage66': sse_66,
            'sse_stage67': sse_67,
            'delta_sse_vs_s64': sse_67 - sse_64,
            'delta_sse_vs_s66': sse_67 - sse_66,
            'improves_vs_s64': bool(sse_67 < sse_64),
            'improves_vs_s66': bool(sse_67 < sse_66)
        })

    df_cmpx = pd.DataFrame(records).sort_values('n_mutations', ascending=False)
    out_csv = "results/stage67/STAGE67_COMPLEX_ANALYSIS.csv"
    df_cmpx.to_csv(out_csv, index=False)

    n_improved_64 = int(df_cmpx['improves_vs_s64'].sum())
    n_improved_66 = int(df_cmpx['improves_vs_s66'].sum())
    total_cmpx = len(df_cmpx)

    print(f"  Complex Sign Test vs Stage 64: {n_improved_64} / {total_cmpx} ({n_improved_64/total_cmpx*100:.1f}%)")
    print(f"  Complex Sign Test vs Stage 66: {n_improved_66} / {total_cmpx} ({n_improved_66/total_cmpx*100:.1f}%)")
    print(f"  Saved per-complex breakdown to {out_csv}")

if __name__ == "__main__":
    main()
