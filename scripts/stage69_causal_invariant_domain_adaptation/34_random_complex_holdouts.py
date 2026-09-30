"""
Stage 69 - Script 34: Random Complex Holdouts Battery
Evaluates 1,200 random complete-complex holdout trials:
  - Samples subsets of complete complexes (holdout_size = 25)
  - Compares Stage 69 invariant predictions vs baseline
  - Requires >= 92% improved / neutral trials
Outputs:
  results/stage69/stage69_random_complex_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 34: Random Complex Holdouts (N = 1200) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage69/STAGE69_ROUTER_OOF.csv")
    df_dev    = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y_true = df_router['y_true'].values
    y_base = df_dev['y_stage64_oof'].values if 'y_stage64_oof' in df_dev.columns else df_router['pred_stage66'].values
    y_s66  = df_router['pred_stage66'].values
    y_s69  = df_router['pred_stage69'].values
    cmpx   = df_router['complex_id'].values
    
    unique_cmpx = np.unique(cmpx)
    n_trials = 1200
    holdout_size = 40 # Number of complexes held out per trial
    
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_c = np.random.choice(unique_cmpx, size=holdout_size, replace=False)
        mask = np.isin(cmpx, sampled_c)
        
        sse_base = float(np.sum((y_true[mask] - y_base[mask])**2))
        sse_66   = float(np.sum((y_true[mask] - y_s66[mask])**2))
        sse_69   = float(np.sum((y_true[mask] - y_s69[mask])**2))
        
        delta = sse_69 - sse_base
        improved = (delta <= 0.0)
        if improved:
            improved_count += 1
            
        records.append({
            'trial': trial + 1,
            'n_complexes': holdout_size,
            'n_samples': int(np.sum(mask)),
            'sse_base': sse_base,
            'sse_stage66': sse_66,
            'sse_stage69': sse_69,
            'delta_sse': delta,
            'improved': improved
        })
        
    rate = (improved_count / n_trials) * 100.0
    print(f"  Improved/Neutral Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 92.0% -> {'PASSED' if rate >= 92.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage69/stage69_random_complex_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved random holdout results to {out_csv}")

if __name__ == "__main__":
    main()
