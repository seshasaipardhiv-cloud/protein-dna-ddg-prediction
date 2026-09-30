"""
Stage 69 - Script 46: Per-Complex Performance Breakdown
Analyzes benchmark performance across all 93 unseen complexes:
  - Complex ID, N mutations, SSE Stage 66, SSE Stage 69, Delta SSE, Win/Loss
  - Complex-level Pearson r, MAE, and dominant expert usage
Outputs:
  results/stage69/STAGE69_COMPLEX_ANALYSIS.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def main():
    print("=== Stage 69 - Step 46: Per-Complex Performance Breakdown ===")
    
    df_pred = pd.read_csv("results/stage69/STAGE69_PREDICTIONS.csv")
    unique_cmpx = sorted(df_pred['complex_id'].unique())
    
    records = []
    for c in unique_cmpx:
        sub = df_pred[df_pred['complex_id'] == c]
        n_mut = len(sub)
        y_t = sub['y_true'].values
        y_66 = sub['y_stage66'].values
        y_69 = sub['y_stage69'].values
        
        sse_66 = float(np.sum((y_t - y_66)**2))
        sse_69 = float(np.sum((y_t - y_69)**2))
        delta_sse = sse_69 - sse_66
        
        r_66 = float(pearsonr(y_t, y_66)[0]) if n_mut > 2 and np.std(y_66) > 1e-6 else 0.0
        r_69 = float(pearsonr(y_t, y_69)[0]) if n_mut > 2 and np.std(y_69) > 1e-6 else 0.0
        
        mae_66 = float(np.mean(np.abs(y_t - y_66)))
        mae_69 = float(np.mean(np.abs(y_t - y_69)))
        
        # Check dominant weight
        weight_cols = [col for col in sub.columns if col.startswith('w_')]
        if len(weight_cols) > 0:
            mean_w = sub[weight_cols].mean()
            top_expert = mean_w.idxmax().replace('w_', '')
        else:
            top_expert = 'none'
            
        win = (delta_sse < 0)
        records.append({
            'complex_id': c,
            'n_mutations': n_mut,
            'sse_stage66': sse_66,
            'sse_stage69': sse_69,
            'delta_sse': delta_sse,
            'r_stage66': r_66,
            'r_stage69': r_69,
            'mae_stage66': mae_66,
            'mae_stage69': mae_69,
            'top_expert': top_expert,
            'stage69_won': win
        })
        
    df_cmpx = pd.DataFrame(records)
    out_csv = "results/stage69/STAGE69_COMPLEX_ANALYSIS.csv"
    df_cmpx.to_csv(out_csv, index=False)
    
    wins = int(np.sum(df_cmpx['stage69_won']))
    total = len(df_cmpx)
    print(f"  Processed {total} unseen benchmark complexes.")
    print(f"  Complex Win Rate: {wins} / {total} ({wins/total*100:.2f}%)")
    print(f"  Saved {out_csv}")

if __name__ == "__main__":
    main()
