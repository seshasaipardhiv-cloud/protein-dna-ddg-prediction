"""
Stage 70 - Script 59: Complex-Level Benchmark Analysis
Computes per-complex performance metrics across all 93 unseen PDB complexes:
  - N mutations per complex
  - SST, SSE_Stage70, SSE_Stage66, Delta SSE
  - Complex-level MAE and Pearson r
  - Complex win/loss indicator
Outputs:
  results/stage70/stage70_complex_breakdown.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def main():
    print("=== Stage 70 - Step 59: Complex-Level Benchmark Analysis ===")
    
    df_preds = pd.read_csv("results/stage70/STAGE70_PREDICTIONS.csv")
    
    records = []
    for cmpx, grp in df_preds.groupby('complex_id'):
        y_true = grp['y_true'].values
        y_70   = grp['y_stage70'].values
        y_66   = grp['y_stage66'].values
        n = len(y_true)
        
        sst_c = float(np.sum((y_true - np.mean(y_true))**2)) if n > 1 else 0.0
        sse_70 = float(np.sum((y_true - y_70)**2))
        sse_66 = float(np.sum((y_true - y_66)**2))
        delta = sse_70 - sse_66
        
        mae_70 = float(np.mean(np.abs(y_true - y_70)))
        mae_66 = float(np.mean(np.abs(y_true - y_66)))
        
        pr_70 = float(pearsonr(y_true, y_70)[0]) if (n > 2 and np.std(y_70) > 1e-6 and np.std(y_true) > 1e-6) else 0.0
        
        win_status = "WIN" if delta < -1e-5 else ("LOSS" if delta > 1e-5 else "TIE")
        
        records.append({
            'complex_id': cmpx,
            'n_mutations': n,
            'sst_complex': round(sst_c, 4),
            'sse_stage70': round(sse_70, 4),
            'sse_stage66': round(sse_66, 4),
            'delta_sse': round(delta, 4),
            'mae_stage70': round(mae_70, 4),
            'mae_stage66': round(mae_66, 4),
            'pearson_r_stage70': round(pr_70, 4),
            'outcome': win_status
        })
        
    df_cmpx = pd.DataFrame(records).sort_values('delta_sse').reset_index(drop=True)
    out_csv = "results/stage70/stage70_complex_breakdown.csv"
    df_cmpx.to_csv(out_csv, index=False)
    
    n_wins = sum(df_cmpx['outcome'] == 'WIN')
    n_loss = sum(df_cmpx['outcome'] == 'LOSS')
    n_ties = sum(df_cmpx['outcome'] == 'TIE')
    print(f"  Complex Breakdown: {n_wins} Wins, {n_loss} Losses, {n_ties} Ties out of {len(df_cmpx)} complexes.")
    print(f"  Saved {out_csv}")

if __name__ == "__main__":
    main()
