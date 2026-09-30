"""
Stage 65 - Script 41: Complex-Level Benchmark Analysis
Computes per-complex breakdown across all 93 unseen benchmark complexes:
  - SSE_64 vs SSE_65
  - Delta SSE per complex
  - Complex-level win / loss / neutral status

Outputs: results/stage65/STAGE65_COMPLEX_RESULTS.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 41: Complex-Level Benchmark Analysis ===")

    preds = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")
    y_true = preds['y_true'].values
    y_s64  = preds['y_stage64'].values
    y_s65  = preds['y_stage65'].values

    rows = []
    for cmpx, grp in preds.groupby('complex_id'):
        y_t  = grp['y_true'].values
        y_64 = grp['y_stage64'].values
        y_65 = grp['y_stage65'].values

        sse_64 = float(np.sum((y_t - y_64)**2))
        sse_65 = float(np.sum((y_t - y_65)**2))
        delta  = sse_65 - sse_64

        rows.append({
            'complex_id': cmpx,
            'n_mutations': len(grp),
            'sse_stage64': sse_64,
            'sse_stage65': sse_65,
            'delta_sse': delta,
            'status': 'IMPROVED' if delta < -1e-4 else ('TIE' if abs(delta) <= 1e-4 else 'DEGRADED')
        })

    df_cmpx = pd.DataFrame(rows)
    tot = len(df_cmpx)
    n_impr = int((df_cmpx['status'] == 'IMPROVED').sum())
    n_tie  = int((df_cmpx['status'] == 'TIE').sum())
    n_deg  = int((df_cmpx['status'] == 'DEGRADED').sum())

    print(f"  Complex Sign Test (N={tot} unseen complexes):")
    print(f"    Improved: {n_impr} ({n_impr/tot*100:.1f}%)")
    print(f"    Tied:     {n_tie} ({n_tie/tot*100:.1f}%)")
    print(f"    Degraded: {n_deg} ({n_deg/tot*100:.1f}%)")

    out_path = "results/stage65/STAGE65_COMPLEX_RESULTS.csv"
    df_cmpx.to_csv(out_path, index=False)
    print(f"  Saved complex analysis to {out_path}")

if __name__ == "__main__":
    main()
