"""
Stage 70 - Script 61: Component Contribution Analysis
Decomposes the contribution of each axis:
  - System A (Episodic Meta-Memory)
  - System B (Pairwise & Cycle Landscape)
  - System C (Multi-View Foundation Representation)
  - System D (Bayesian Calibration & Heteroscedasticity)
  - Baseline Anchor (Stage 66)
Computes LOCO and Benchmark ablation impacts.
Outputs:
  results/stage70/stage70_component_contribution.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 61: Component Contribution Analysis ===")
    
    df_matrix = pd.read_csv("results/stage70/STAGE70_COMPONENT_MATRIX.csv")
    df_preds  = pd.read_csv("results/stage70/STAGE70_PREDICTIONS.csv")
    df_bm_exp = pd.read_csv("results/stage70/stage70_expert_predictions_bench.csv")
    
    y_true = df_preds['y_true'].values
    SST = 1444.0118
    
    stack = np.load("results/stage70/stage70_stacking_models.npz", allow_pickle=True)
    bm_dict = stack['bm_predictions'].item()
    
    records = []
    for _, row in df_matrix.iterrows():
        cfg = row['configuration']
        if cfg in bm_dict:
            p_bm = bm_dict[cfg]
            sse_bm = float(np.sum((y_true - p_bm)**2))
            r2_bm  = 1.0 - (sse_bm / SST)
            pr_bm  = float(np.corrcoef(y_true, p_bm)[0, 1]) if np.std(p_bm) > 1e-6 else 0.0
        else:
            sse_bm, r2_bm, pr_bm = np.nan, np.nan, np.nan
            
        records.append({
            'configuration': cfg,
            'loco_sse': row['loco_sse'],
            'loco_r2': row['r2_loco'],
            'benchmark_sse': round(sse_bm, 4) if not np.isnan(sse_bm) else None,
            'benchmark_r2': round(r2_bm, 6) if not np.isnan(r2_bm) else None,
            'benchmark_pearson_r': round(pr_bm, 4) if not np.isnan(pr_bm) else None
        })
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage70/stage70_component_contribution.csv"
    df_out.to_csv(out_csv, index=False)
    
    print("\n--- COMPONENT ABLATION & CONTRIBUTION MATRIX ---")
    print(df_out.to_string(index=False))
    print(f"\nSaved {out_csv}")

if __name__ == "__main__":
    main()
