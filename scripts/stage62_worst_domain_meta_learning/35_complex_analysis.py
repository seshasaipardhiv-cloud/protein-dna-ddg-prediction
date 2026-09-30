"""
Stage 62 - Script 35: Complex Analysis
Performs detailed complex-level breakdown across all 93 unseen PDB benchmark complexes:
evaluates per-complex delta SSE, delta R2, and active mutation counts.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 35: Complex Analysis ===")
    
    pred_path = "results/stage62/STAGE62_PREDICTIONS.csv"
    df = pd.read_csv(pred_path)
    
    records = []
    for comp, grp in df.groupby('complex_id'):
        y_t = grp['y_true'].values
        y_59 = grp['y_stage59'].values
        y_62 = grp['y_stage62'].values
        active = (grp['is_active_62'] == 1).sum()
        n_mut = len(grp)
        
        sst_c = float(np.sum((y_t - np.mean(y_t)) ** 2))
        sse_59 = float(np.sum((y_t - y_59) ** 2))
        sse_62 = float(np.sum((y_t - y_62) ** 2))
        delta_sse = sse_62 - sse_59
        
        r2_59 = 1.0 - (sse_59 / sst_c) if sst_c > 1e-4 else 0.0
        r2_62 = 1.0 - (sse_62 / sst_c) if sst_c > 1e-4 else 0.0
        delta_r2 = r2_62 - r2_59
        
        if delta_sse < -1e-5:
            status = 'IMPROVED'
        elif delta_sse > 1e-5:
            status = 'WORSENED'
        else:
            status = 'NEUTRAL'
            
        records.append({
            'complex_id': comp,
            'n_mutations': n_mut,
            'active_mutations': int(active),
            'active_pct': float(active / n_mut * 100.0),
            'sse_stage59': sse_59,
            'sse_stage62': sse_62,
            'delta_sse': delta_sse,
            'r2_stage59': r2_59,
            'r2_stage62': r2_62,
            'delta_r2': delta_r2,
            'status': status
        })
        
    df_comp = pd.DataFrame(records)
    out_path = "results/stage62/stage62_complex_analysis.csv"
    df_comp.to_csv(out_path, index=False)
    print(f"Saved complex analysis to {out_path} ({len(df_comp)} complexes)")
    
    improved = (df_comp['status'] == 'IMPROVED').sum()
    neutral = (df_comp['status'] == 'NEUTRAL').sum()
    worsened = (df_comp['status'] == 'WORSENED').sum()
    
    print(f"  Outcome: {improved} Improved, {neutral} Neutral, {worsened} Worsened")
    print(f"  Top 5 improved complexes:")
    print(df_comp[df_comp['status'] == 'IMPROVED'].sort_values('delta_sse').head(5)[['complex_id', 'n_mutations', 'active_mutations', 'delta_sse', 'delta_r2']])

if __name__ == "__main__":
    main()
