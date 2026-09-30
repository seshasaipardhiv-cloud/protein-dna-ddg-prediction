"""
Stage 71 - Script 19: Complex-Level Outcome Analysis
Generates a granular per-complex performance breakdown across all 93 unseen benchmark complexes:
  - Mutation count per complex
  - Stage 66 SSE vs Stage 71 SSE
  - Delta SSE per complex
  - Outcome classification (WIN / LOSS / TIE)
  - Active correction counts and mean correction magnitude
Outputs:
  results/stage71/STAGE71_COMPLEX_ANALYSIS.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 71 - Step 19: Complex-Level Outcome Analysis ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_pred = pd.read_csv("results/stage71/STAGE71_PREDICTIONS.csv")
    complex_ids = df_pred['complex_id'].values
    unique_complexes = np.unique(complex_ids)
    
    rows = []
    for c in unique_complexes:
        c_df = df_pred[df_pred['complex_id'] == c]
        y_true = c_df['y_true'].values
        y_s66 = c_df['y_stage66'].values
        y_s71 = c_df['y_stage71'].values
        corr = c_df['stage71_correction'].values
        
        n_mut = len(c_df)
        sse_66 = float(np.sum((y_true - y_s66)**2))
        sse_71 = float(np.sum((y_true - y_s71)**2))
        d_sse = sse_71 - sse_66
        
        if d_sse < -1e-5:
            outcome = "WIN"
        elif d_sse > 1e-5:
            outcome = "LOSS"
        else:
            outcome = "TIE"
            
        n_active = int(np.sum(np.abs(corr) >= 0.005))
        mean_mag = float(np.mean(np.abs(corr)))
        
        rows.append({
            "complex_id": c,
            "n_mutations": n_mut,
            "sse_stage66": sse_66,
            "sse_stage71": sse_71,
            "delta_sse": d_sse,
            "outcome": outcome,
            "active_corrections": n_active,
            "mean_correction_magnitude": mean_mag
        })
        
    df_comp = pd.DataFrame(rows)
    # Sort by delta_sse (biggest wins first)
    df_comp.sort_values(by="delta_sse", inplace=True)
    
    out_file = "results/stage71/STAGE71_COMPLEX_ANALYSIS.csv"
    df_comp.to_csv(out_file, index=False)
    print(f"  Saved complex analysis: {out_file}")
    
    wins = int(np.sum(df_comp['outcome'] == 'WIN'))
    losses = int(np.sum(df_comp['outcome'] == 'LOSS'))
    ties = int(np.sum(df_comp['outcome'] == 'TIE'))
    print(f"  Outcome across 93 complexes: {wins} Wins / {losses} Losses / {ties} Ties (Net: {wins - losses:+d})")

if __name__ == "__main__":
    main()
