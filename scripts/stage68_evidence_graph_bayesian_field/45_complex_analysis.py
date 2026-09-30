"""
Stage 68 - Script 45: Per-Complex Performance Breakdown
Evaluates benchmark performance partitioned across each of the 93 unseen PDB complexes:
  - Complex mutation count
  - SSE Stage 64, Stage 66, Stage 68
  - Delta SSE (Stage 68 - Stage 66)
  - Win/Loss classification
Outputs:
  results/stage68/STAGE68_COMPLEX_ANALYSIS.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 45: Per-Complex Benchmark Breakdown ===")
    
    df_pred = pd.read_csv("results/stage68/STAGE68_PREDICTIONS.csv")
    y_true = df_pred['y_true'].values
    y_s64  = df_pred['y_stage64'].values
    y_s66  = df_pred['y_stage66'].values
    y_s68  = df_pred['y_stage68'].values
    cmpx   = df_pred['complex_id'].values
    
    unique_cmpx = np.unique(cmpx)
    records = []
    
    for c in unique_cmpx:
        idx = np.where(cmpx == c)[0]
        n_m = len(idx)
        
        sse_64 = float(np.sum((y_true[idx] - y_s64[idx])**2))
        sse_66 = float(np.sum((y_true[idx] - y_s66[idx])**2))
        sse_68 = float(np.sum((y_true[idx] - y_s68[idx])**2))
        
        delta_66 = sse_68 - sse_66
        delta_64 = sse_68 - sse_64
        
        if delta_66 < -1e-5:
            status = "WIN"
        elif delta_66 > 1e-5:
            status = "LOSS"
        else:
            status = "TIE"
            
        records.append({
            'complex_id': c,
            'n_mutations': n_m,
            'sse_stage64': sse_64,
            'sse_stage66': sse_66,
            'sse_stage68': sse_68,
            'delta_sse_vs_s66': delta_66,
            'delta_sse_vs_s64': delta_64,
            'status': status
        })
        
    df_cmpx = pd.DataFrame(records)
    out_csv = "results/stage68/STAGE68_COMPLEX_ANALYSIS.csv"
    df_cmpx.to_csv(out_csv, index=False)
    
    wins = (df_cmpx['status'] == 'WIN').sum()
    losses = (df_cmpx['status'] == 'LOSS').sum()
    ties = (df_cmpx['status'] == 'TIE').sum()
    print(f"  Complex Breakdown: {wins} Wins, {losses} Losses, {ties} Ties across {len(unique_cmpx)} complexes.")
    print(f"  Saved to {out_csv}")

if __name__ == "__main__":
    main()
