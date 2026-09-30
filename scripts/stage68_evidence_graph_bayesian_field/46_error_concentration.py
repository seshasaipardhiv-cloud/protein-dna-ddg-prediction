"""
Stage 68 - Script 46: Error Concentration Analysis
Analyzes error concentration in top-1%, top-5%, and top-10% worst predictions:
  - Measures whether outlier error is mitigated by the risk router
Outputs:
  results/stage68/STAGE68_ERROR_CONCENTRATION.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 46: Error Concentration Analysis ===")
    
    df_pred = pd.read_csv("results/stage68/STAGE68_PREDICTIONS.csv")
    y_true = df_pred['y_true'].values
    y_s66  = df_pred['y_stage66'].values
    y_s68  = df_pred['y_stage68'].values
    
    err_sq_66 = (y_true - y_s66)**2
    err_sq_68 = (y_true - y_s68)**2
    
    N = len(y_true)
    tot_sse_66 = np.sum(err_sq_66)
    tot_sse_68 = np.sum(err_sq_68)
    
    percentiles = [1, 5, 10, 25, 50]
    records = []
    
    for p in percentiles:
        k = int(np.ceil(N * p / 100.0))
        
        # Sort errors
        top_k_66 = np.sort(err_sq_66)[-k:]
        top_k_68 = np.sort(err_sq_68)[-k:]
        
        sum_top_66 = float(np.sum(top_k_66))
        sum_top_68 = float(np.sum(top_k_68))
        
        frac_66 = (sum_top_66 / tot_sse_66) * 100.0
        frac_68 = (sum_top_68 / tot_sse_68) * 100.0
        
        records.append({
            'percentile_slice': f"top_{p}%",
            'n_mutations': k,
            'sse_stage66': sum_top_66,
            'sse_stage68': sum_top_68,
            'pct_of_total_s66': frac_66,
            'pct_of_total_s68': frac_68,
            'delta_slice_sse': sum_top_68 - sum_top_66
        })
        print(f"  Top {p:2d}% ({k:3d} mutations): S66 SSE = {sum_top_66:7.2f} ({frac_66:5.1f}%) | S68 SSE = {sum_top_68:7.2f} ({frac_68:5.1f}%) | Delta = {sum_top_68 - sum_top_66:+7.2f}")
        
    df_conc = pd.DataFrame(records)
    out_csv = "results/stage68/STAGE68_ERROR_CONCENTRATION.csv"
    df_conc.to_csv(out_csv, index=False)
    print(f"  Saved to {out_csv}")

if __name__ == "__main__":
    main()
