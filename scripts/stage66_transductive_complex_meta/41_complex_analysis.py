"""
Stage 66 - Script 41: Complex-Level Benchmark Analysis & Sign Test
Evaluates performance across all 93 unseen PDB complexes and executes sign test.
Outputs:
  results/stage66/stage66_complex_analysis.csv
  results/stage66/STAGE66_COMPLEX_RESULTS.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 66 - Step 41: Complex-Level Benchmark Analysis ===")

    df = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    complexes = df['complex_id'].values
    unique_cmpx = np.unique(complexes)

    rows = []
    for c in unique_cmpx:
        sub = df[df['complex_id'] == c]
        sse_64 = float(np.sum((sub['y_true'] - sub['y_stage64'])**2))
        sse_65 = float(np.sum((sub['y_true'] - sub['y_stage65'])**2))
        sse_66 = float(np.sum((sub['y_true'] - sub['y_stage66'])**2))

        rows.append({
            'complex_id': c,
            'n_mutations': len(sub),
            'sse_stage64': sse_64,
            'sse_stage65': sse_65,
            'sse_stage66': sse_66,
            'delta_sse_vs_s64': sse_66 - sse_64,
            'delta_sse_vs_s65': sse_66 - sse_65,
            'improves_vs_s64': bool(sse_66 < sse_64),
            'improves_vs_s65': bool(sse_66 < sse_65)
        })

    res_df = pd.DataFrame(rows)

    n_improved = int((res_df['delta_sse_vs_s64'] < 0).sum())
    n_degraded = int((res_df['delta_sse_vs_s64'] > 0).sum())
    n_tied     = int((res_df['delta_sse_vs_s64'] == 0).sum())
    n_total    = len(res_df)

    print(f"  Complex Sign Test vs Stage 64 (N={n_total} unseen complexes):")
    print(f"    Improved: {n_improved} ({n_improved / n_total * 100.0:.1f}%)")
    print(f"    Tied:     {n_tied} ({n_tied / n_total * 100.0:.1f}%)")
    print(f"    Degraded: {n_degraded} ({n_degraded / n_total * 100.0:.1f}%)")

    n_improved_65 = int((res_df['delta_sse_vs_s65'] < 0).sum())
    print(f"  Complex Sign Test vs Stage 65: {n_improved_65} / {n_total} improved ({n_improved_65 / n_total * 100.0:.1f}%)")

    out_csv = "results/stage66/stage66_complex_analysis.csv"
    res_df.to_csv(out_csv, index=False)
    res_df.to_csv("results/stage66/STAGE66_COMPLEX_RESULTS.csv", index=False)
    print(f"  Saved complex analysis to {out_csv} and results/stage66/STAGE66_COMPLEX_RESULTS.csv")

if __name__ == "__main__":
    main()
