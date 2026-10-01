"""
Stage 76 - Script 22: Per-Complex Benchmark Generalization Breakdown
Generates granular per-complex performance metrics across all 93 unseen PDB complexes:
  - Sample count (N) and local SST
  - SSE for Stage 66, Stage 73, Stage 75, Stage 76
  - Delta SSE vs Stage 75, Stage 73, Stage 66
  - Win/Loss/Tie classifications
  - Local confidence, bottleneck, and transport activity
Outputs:
  results/stage76/STAGE76_COMPLEX_ANALYSIS.csv
  results/stage76/stage76_complex_summary.json
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 76 - Step 22: Per-Complex Generalization Breakdown ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Predictions
    df_pred = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    complexes = df_pred['complex_id'].values
    unique_complexes = sorted(list(np.unique(complexes)))
    
    rows = []
    for c in unique_complexes:
        m = complexes == c
        df_c = df_pred[m]
        
        y_true = df_c['y_true'].values
        y_s66 = df_c['y_stage66'].values
        y_s73 = df_c['y_stage73'].values
        y_s75 = df_c['y_stage75'].values
        y_s76 = df_c['y_stage76'].values
        c76 = df_c['correction_76'].values
        
        n_mut = len(df_c)
        mean_y = np.mean(y_true)
        sst_c = float(np.sum((y_true - mean_y)**2))
        
        sse_66 = float(np.sum((y_true - y_s66)**2))
        sse_73 = float(np.sum((y_true - y_s73)**2))
        sse_75 = float(np.sum((y_true - y_s75)**2))
        sse_76 = float(np.sum((y_true - y_s76)**2))
        
        dsse_vs_s75 = sse_76 - sse_75
        dsse_vs_s73 = sse_76 - sse_73
        dsse_vs_s66 = sse_76 - sse_66
        
        if dsse_vs_s75 < -1e-5: status_75 = "WIN"
        elif dsse_vs_s75 > 1e-5: status_75 = "LOSS"
        else: status_75 = "TIE"
        
        if dsse_vs_s73 < -1e-5: status_73 = "WIN"
        elif dsse_vs_s73 > 1e-5: status_73 = "LOSS"
        else: status_73 = "TIE"
        
        rows.append({
            "complex_id": c,
            "n_mutations": n_mut,
            "sst_complex": sst_c,
            "sse_stage66": sse_66,
            "sse_stage73": sse_73,
            "sse_stage75": sse_75,
            "sse_stage76": sse_76,
            "delta_sse_vs_stage75": dsse_vs_s75,
            "delta_sse_vs_stage73": dsse_vs_s73,
            "delta_sse_vs_stage66": dsse_vs_s66,
            "status_vs_stage75": status_75,
            "status_vs_stage73": status_73,
            "mean_abs_correction": float(np.mean(np.abs(c76))),
            "mean_confidence": float(np.mean(df_c['unified_confidence'])),
            "mean_composite_bottleneck": float(np.mean(df_c['composite_bottleneck'])),
            "active_rate_pct": float(np.mean(np.abs(c76) > 1e-4) * 100)
        })
        
    df_cmpx = pd.DataFrame(rows)
    out_csv = "results/stage76/STAGE76_COMPLEX_ANALYSIS.csv"
    df_cmpx.to_csv(out_csv, index=False)
    print(f"  Saved STAGE76_COMPLEX_ANALYSIS.csv ({len(df_cmpx)} complexes)")
    
    # Summary JSON
    wins_75 = int((df_cmpx['status_vs_stage75'] == "WIN").sum())
    losses_75 = int((df_cmpx['status_vs_stage75'] == "LOSS").sum())
    ties_75 = int((df_cmpx['status_vs_stage75'] == "TIE").sum())
    
    summary = {
        "stage": 76,
        "n_complexes": len(df_cmpx),
        "wins_vs_s75": wins_75,
        "losses_vs_s75": losses_75,
        "ties_vs_s75": ties_75,
        "win_rate_vs_s75_pct": float(wins_75 / (wins_75 + losses_75) * 100),
        "mean_complex_dsse_vs_s75": float(df_cmpx['delta_sse_vs_stage75'].mean()),
        "top_improved_complexes": df_cmpx.nsmallest(5, 'delta_sse_vs_stage75')[['complex_id', 'n_mutations', 'delta_sse_vs_stage75']].to_dict(orient='records'),
        "top_regressed_complexes": df_cmpx.nlargest(5, 'delta_sse_vs_stage75')[['complex_id', 'n_mutations', 'delta_sse_vs_stage75']].to_dict(orient='records')
    }
    
    out_json = "results/stage76/stage76_complex_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved complex summary to {out_json}")
    print(f"  Overall 93-Complex Record vs Stage 75: {wins_75} Wins / {losses_75} Losses / {ties_75} Ties")

if __name__ == "__main__":
    main()
