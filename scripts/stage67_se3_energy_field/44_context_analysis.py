"""
Stage 67 - Script 44: Context-Set Size Breakdown Analysis
Evaluates benchmark performance stratified by the number of query mutations per complex:
  - Singletons: n = 1 mutation
  - Small:      2 <= n <= 4 mutations
  - Medium:     5 <= n <= 16 mutations
  - Large:      n > 16 mutations
Outputs:
  results/stage67/stage67_context_analysis.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 67 - Step 44: Context Bracket Breakdown Analysis ===")

    bench = pd.read_csv("results/stage67/STAGE67_PREDICTIONS.csv")

    cmpx_counts = bench['complex_id'].value_counts().to_dict()
    bench['n_context'] = bench['complex_id'].map(cmpx_counts)

    brackets = [
        ("singleton", 1, 1),
        ("small", 2, 4),
        ("medium", 5, 16),
        ("large", 17, 9999)
    ]

    records = []
    for bname, n_min, n_max in brackets:
        mask = (bench['n_context'] >= n_min) & (bench['n_context'] <= n_max)
        sub = bench[mask]

        if len(sub) == 0:
            continue

        y_true = sub['y_true'].values
        y_s64  = sub['y_stage64'].values
        y_s66  = sub['y_stage66'].values
        y_s67  = sub['y_stage67'].values

        sse_64 = float(np.sum((y_true - y_s64)**2))
        sse_66 = float(np.sum((y_true - y_s66)**2))
        sse_67 = float(np.sum((y_true - y_s67)**2))

        records.append({
            'context_bracket': bname,
            'n_complexes': int(sub['complex_id'].nunique()),
            'n_mutations': len(sub),
            'sse_stage64': sse_64,
            'sse_stage66': sse_66,
            'sse_stage67': sse_67,
            'delta_sse_vs_s64': sse_67 - sse_64,
            'delta_sse_vs_s66': sse_67 - sse_66,
            'pct_improvement_vs_s64': (sse_67 - sse_64) / sse_64 * 100.0
        })

    df_ctx = pd.DataFrame(records)
    out_csv = "results/stage67/stage67_context_analysis.csv"
    df_ctx.to_csv(out_csv, index=False)

    print("  Benchmark Context Breakdown:")
    for _, row in df_ctx.iterrows():
        print(f"    {row['context_bracket']:12s} ({row['n_complexes']:2d} cmpx, {row['n_mutations']:3d} mut): S64={row['sse_stage64']:8.2f} -> S67={row['sse_stage67']:8.2f} (Delta S64: {row['delta_sse_vs_s64']:+6.2f}, Delta S66: {row['delta_sse_vs_s66']:+6.2f})")

    print(f"  Saved context breakdown to {out_csv}")

if __name__ == "__main__":
    main()
