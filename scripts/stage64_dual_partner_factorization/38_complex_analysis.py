"""
Stage 64 - Script 38: Benchmark Complex-Level Breakdown
Computes performance per complex across all 93 unseen benchmark complexes:
  - SSE_62 vs SSE_64
  - Delta SSE per complex
  - Win/Loss status per complex
  - Fraction of complexes improved

Outputs: results/stage64/stage64_complex_analysis.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 38: Benchmark Complex Analysis ===")

    preds = pd.read_csv("results/stage64/STAGE64_PREDICTIONS.csv")
    y_true = preds['y_true'].values
    y_s62  = preds['y_stage62'].values
    y_s64  = preds['y_stage64'].values
    complexes = preds['complex_id'].values

    rows = []
    for cmpx, grp in preds.groupby('complex_id'):
        y_t = grp['y_true'].values
        y_62 = grp['y_stage62'].values
        y_64 = grp['y_stage64'].values

        sse_62 = float(np.sum((y_t - y_62)**2))
        sse_64 = float(np.sum((y_t - y_64)**2))
        delta_sse = sse_64 - sse_62

        rows.append({
            'complex_id': cmpx,
            'n_mutations': len(grp),
            'sse_62': sse_62,
            'sse_64': sse_64,
            'delta_sse': delta_sse,
            'status': 'IMPROVED' if delta_sse < -1e-4 else ('TIE' if abs(delta_sse) <= 1e-4 else 'DEGRADED')
        })

    df_cmpx = pd.DataFrame(rows)
    n_impr = int((df_cmpx['status'] == 'IMPROVED').sum())
    n_tie  = int((df_cmpx['status'] == 'TIE').sum())
    n_deg  = int((df_cmpx['status'] == 'DEGRADED').sum())
    tot    = len(df_cmpx)

    print(f"  Total complexes: {tot}")
    print(f"  Improved: {n_impr} ({n_impr/tot*100:.1f}%)")
    print(f"  Tied:     {n_tie} ({n_tie/tot*100:.1f}%)")
    print(f"  Degraded: {n_deg} ({n_deg/tot*100:.1f}%)")

    out_path = "results/stage64/stage64_complex_analysis.csv"
    df_cmpx.to_csv(out_path, index=False)
    print(f"  Saved complex analysis to {out_path}")

if __name__ == "__main__":
    main()
