"""
Stage 73 - Script 20: Per-Complex Benchmark Analysis (93 Unseen Complexes)
Computes detailed error statistics across each of the 93 unseen PDB complexes:
  - Mutation count
  - Stage 66, Stage 72, Stage 73 SSE
  - Delta SSE vs Stage 66 & Stage 72
  - MAE and RMSE
  - Outcome classification (WIN, LOSS, TIE)
Outputs:
  results/stage73/STAGE73_COMPLEX_ANALYSIS.csv
  results/stage73/stage73_complex_summary.json
"""
import json
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 73 - Step 20: Per-Complex Benchmark Analysis ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_pred = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv")
    
    y_true = df_pred['y_true'].values
    y_s66 = df_pred['y_stage66'].values
    y_s72 = df_pred['y_stage72'].values
    y_s73 = df_pred['y_stage73'].values
    complexes = df_pred['complex_id'].values
    
    e66 = y_true - y_s66
    e72 = y_true - y_s72
    e73 = y_true - y_s73
    
    unique_c = np.unique(complexes)
    records = []
    
    for c in unique_c:
        m = complexes == c
        n_m = int(np.sum(m))
        sse66 = float(np.sum(e66[m]**2))
        sse72 = float(np.sum(e72[m]**2))
        sse73 = float(np.sum(e73[m]**2))
        d66 = sse73 - sse66
        d72 = sse73 - sse72
        
        mae66 = float(np.mean(np.abs(e66[m])))
        mae73 = float(np.mean(np.abs(e73[m])))
        
        if d66 < -1e-5:
            outcome = "WIN"
        elif d66 > 1e-5:
            outcome = "LOSS"
        else:
            outcome = "TIE"
            
        records.append({
            "complex_id": c,
            "n_mutations": n_m,
            "sse_stage66": sse66,
            "sse_stage72": sse72,
            "sse_stage73": sse73,
            "delta_sse_vs_s66": d66,
            "delta_sse_vs_s72": d72,
            "mae_stage66": mae66,
            "mae_stage73": mae73,
            "outcome": outcome
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage73/STAGE73_COMPLEX_ANALYSIS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved per-complex analysis: {out_csv}")
    
    wins = int(np.sum(df_out['outcome'] == 'WIN'))
    losses = int(np.sum(df_out['outcome'] == 'LOSS'))
    ties = int(np.sum(df_out['outcome'] == 'TIE'))
    
    print(f"  Complex Record across 93 complexes: {wins} Wins / {losses} Losses / {ties} Ties (Net: {wins - losses:+d})")
    
    summary = {
        "n_complexes": len(unique_c),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "net_wins": wins - losses,
        "mean_complex_delta_sse": float(df_out['delta_sse_vs_s66'].mean()),
        "median_complex_delta_sse": float(df_out['delta_sse_vs_s66'].median())
    }
    with open("results/stage73/stage73_complex_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
