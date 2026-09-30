"""
Stage 63 - Script 35: Complex Analysis
Performs detailed complex-level breakdown across all 93 unseen PDB benchmark complexes:
evaluates per-complex delta SSE, delta R2, and active mutation counts between Stage 63 and Stage 62.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 35: Complex Analysis ===")
    
    pred_path = "results/stage63/STAGE63_PREDICTIONS.csv"
    df = pd.read_csv(pred_path)
    
    records = []
    for comp, grp in df.groupby('complex_id'):
        y_t = grp['y_true'].values
        y_62 = grp['y_stage62'].values
        y_63 = grp['y_stage63'].values
        active = (grp['is_active_63'] == 1).sum()
        n_mut = len(grp)
        
        sst_c = float(np.sum((y_t - np.mean(y_t)) ** 2))
        sse_62 = float(np.sum((y_t - y_62) ** 2))
        sse_63 = float(np.sum((y_t - y_63) ** 2))
        delta_sse = sse_63 - sse_62
        
        r2_62 = 1.0 - (sse_62 / sst_c) if sst_c > 1e-4 else 0.0
        r2_63 = 1.0 - (sse_63 / sst_c) if sst_c > 1e-4 else 0.0
        delta_r2 = r2_63 - r2_62
        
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
            'sse_stage62': sse_62,
            'sse_stage63': sse_63,
            'delta_sse': delta_sse,
            'r2_stage62': r2_62,
            'r2_stage63': r2_63,
            'delta_r2': delta_r2,
            'status': status
        })
        
    df_comp = pd.DataFrame(records)
    out_path = "results/stage63/stage63_complex_analysis.csv"
    df_comp.to_csv(out_path, index=False)
    print(f"Saved complex analysis to {out_path} ({len(df_comp)} complexes)")
    
    improved = (df_comp['status'] == 'IMPROVED').sum()
    neutral = (df_comp['status'] == 'NEUTRAL').sum()
    worsened = (df_comp['status'] == 'WORSENED').sum()
    print(f"  Improved: {improved} / {len(df_comp)} ({improved/len(df_comp)*100:.1f}%)")
    print(f"  Neutral:  {neutral} / {len(df_comp)} ({neutral/len(df_comp)*100:.1f}%)")
    print(f"  Worsened: {worsened} / {len(df_comp)} ({worsened/len(df_comp)*100:.1f}%)")

if __name__ == "__main__":
    main()
