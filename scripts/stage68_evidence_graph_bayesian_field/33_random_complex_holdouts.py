"""
Stage 68 - Script 33: Random Complex Holdouts Battery
Evaluates 1,000 random complete-complex holdout trials:
  - Samples subsets of complete complexes
  - Compares Stage 68 routed predictions vs Stage 66
  - Requires >= 90% improved trials
Outputs:
  results/stage68/stage68_random_complex_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 33: Random Complex Holdouts (N = 1000) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage68/STAGE68_ROUTER_OOF.csv")
    y_true = df_router['y_true'].values
    y_s66  = df_router['y_stage66'].values
    y_s68  = df_router['y_routed_oof'].values
    cmpx   = df_router['complex_id'].values
    
    unique_cmpx = np.unique(cmpx)
    n_trials = 1000
    holdout_size = 25 # Number of unseen complexes held out per trial
    
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_c = np.random.choice(unique_cmpx, size=holdout_size, replace=False)
        mask = np.isin(cmpx, sampled_c)
        
        sse_66 = float(np.sum((y_true[mask] - y_s66[mask])**2))
        sse_68 = float(np.sum((y_true[mask] - y_s68[mask])**2))
        
        delta = sse_68 - sse_66
        improved = (delta <= 0)
        if improved:
            improved_count += 1
            
        records.append({
            'trial': trial + 1,
            'sse_stage66': sse_66,
            'sse_stage68': sse_68,
            'delta_sse': delta,
            'improved': improved
        })
        
    rate = (improved_count / n_trials) * 100.0
    print(f"  Improved Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 90.0% -> {'PASSED' if rate >= 90.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage68/stage68_random_complex_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved random holdout results to {out_csv}")

if __name__ == "__main__":
    main()
