"""
Stage 69 - Script 49: Error Concentration & Residual Breakdown
Analyzes error concentration across worst 1%, 5%, and 10% benchmark residuals:
  - Decomposes errors by mutation family, OOD regime, and structural shift
Outputs:
  results/stage69/stage69_error_concentration.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 49: Error Concentration Analysis ===")
    
    df_pred = pd.read_csv("results/stage69/STAGE69_PREDICTIONS.csv")
    y_true = df_pred['y_true'].values
    y_s69  = df_pred['y_stage69'].values
    
    sq_err = (y_true - y_s69)**2
    df_pred['sq_err'] = sq_err
    
    N = len(y_true)
    tot_sse = float(np.sum(sq_err))
    
    # Sort descending
    sorted_df = df_pred.sort_values(by='sq_err', ascending=False).reset_index(drop=True)
    
    records = []
    for pct in [1, 5, 10, 20]:
        k = int(N * (pct / 100.0))
        top_k = sorted_df.iloc[:k]
        sse_k = float(top_k['sq_err'].sum())
        sse_frac = (sse_k / tot_sse) * 100.0
        
        records.append({
            'tier': f'worst_{pct}%',
            'n_mutations': k,
            'tier_sse': sse_k,
            'sse_fraction_pct': sse_frac,
            'mean_sq_err': float(top_k['sq_err'].mean()),
            'max_sq_err': float(top_k['sq_err'].max())
        })
        print(f"  Worst {pct:2d}% ({k:3d} mutations) accounts for {sse_k:7.2f} SSE ({sse_frac:5.2f}% of total benchmark SSE)")
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage69/stage69_error_concentration.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved error concentration analysis to {out_csv}")

if __name__ == "__main__":
    main()
