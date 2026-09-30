"""
Stage 68 - Script 34: Adversarial Complete-Complex Holdouts
Evaluates 500 adversarial holdout trials sampled from the highest-error complexes:
  - Targets high-difficulty complexes
  - Requires >= 85% improved trials
Outputs:
  results/stage68/stage68_adversarial_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 34: Adversarial Holdouts (N = 500) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage68/STAGE68_ROUTER_OOF.csv")
    y_true = df_router['y_true'].values
    y_s66  = df_router['y_stage66'].values
    y_s68  = df_router['y_routed_oof'].values
    cmpx   = df_router['complex_id'].values
    
    # Identify adversarial complexes (top-50% highest MSE under Stage 66)
    cmpx_mse = {}
    for c in np.unique(cmpx):
        idx = np.where(cmpx == c)[0]
        cmpx_mse[c] = float(np.mean((y_true[idx] - y_s66[idx])**2))
        
    sorted_c = sorted(cmpx_mse.keys(), key=lambda c: cmpx_mse[c], reverse=True)
    adv_pool = sorted_c[:len(sorted_c)//2] # Top 50% hardest complexes
    
    n_trials = 500
    holdout_size = 20
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_c = np.random.choice(adv_pool, size=holdout_size, replace=False)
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
    print(f"  Adversarial Improved Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 85.0% -> {'PASSED' if rate >= 85.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage68/stage68_adversarial_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved adversarial holdout results to {out_csv}")

if __name__ == "__main__":
    main()
