"""
Stage 66 - Script 42: Benchmark Context-Set Size Breakdown Analysis
Analyzes benchmark performance across context-set size bins:
  - Singletons (n_j = 1)
  - Small sets (2 <= n_j <= 5)
  - Medium sets (6 <= n_j <= 15)
  - Large sets (n_j > 15)
Outputs: results/stage66/stage66_benchmark_context_breakdown.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 42: Benchmark Context Breakdown Analysis ===")

    df = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    complex_counts = df['complex_id'].value_counts().to_dict()
    df['n_context'] = df['complex_id'].map(complex_counts)

    y_true = df['y_true'].values
    y_s64  = df['y_stage64'].values
    y_s65  = df['y_stage65'].values
    y_s66  = df['y_stage66'].values

    df['e_64_sq'] = (y_true - y_s64)**2
    df['e_65_sq'] = (y_true - y_s65)**2
    df['e_66_sq'] = (y_true - y_s66)**2

    bins = [0, 1, 5, 15, np.inf]
    labels = ['1 (Singleton)', '2-5 (Small)', '6-15 (Medium)', '>15 (Large)']
    df['context_bin'] = pd.cut(df['n_context'], bins=bins, labels=labels)

    rows = []
    for b_name, grp in df.groupby('context_bin', observed=False):
        n_mut = len(grp)
        n_cmpx = grp['complex_id'].nunique()
        sse_64 = float(grp['e_64_sq'].sum())
        sse_65 = float(grp['e_65_sq'].sum())
        sse_66 = float(grp['e_66_sq'].sum())

        rows.append({
            'context_bracket': str(b_name),
            'n_complexes': n_cmpx,
            'n_mutations': n_mut,
            'sse_stage64': sse_64,
            'sse_stage65': sse_65,
            'sse_stage66': sse_66,
            'delta_sse_vs_s64': sse_66 - sse_64,
            'delta_sse_vs_s65': sse_66 - sse_65,
            'pct_improvement_vs_s64': float((sse_64 - sse_66) / sse_64 * 100.0) if sse_64 > 0 else 0.0
        })

    res_df = pd.DataFrame(rows)
    print("  Performance by Context-Set Size:")
    print(res_df[['context_bracket', 'n_complexes', 'n_mutations', 'delta_sse_vs_s64', 'delta_sse_vs_s65', 'pct_improvement_vs_s64']].to_string(index=False))

    out_csv = "results/stage66/stage66_benchmark_context_breakdown.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"  Saved context breakdown to {out_csv}")

if __name__ == "__main__":
    main()
