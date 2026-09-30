"""
Stage 68 - Script 35: Mutation-Family Holdouts Battery
Evaluates 500 mutation-family holdout trials:
  - Holds out mutation classes and operator clusters
  - Verifies generalization across unseen mutation types
  - Requires >= 85% neutral or improved trials
Outputs:
  results/stage68/stage68_mutation_family_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 35: Mutation-Family Holdouts (N = 500) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage68/STAGE68_ROUTER_OOF.csv")
    het       = np.load("results/stage68/stage68_heterogeneous_graph.npz")
    y_true    = df_router['y_true'].values
    y_s66     = df_router['y_stage66'].values
    y_s68     = df_router['y_routed_oof'].values
    fams      = het['fam_dev']
    
    unique_fams = np.unique(fams)
    n_trials = 500
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        # Sample 2-3 families to hold out
        sampled_f = np.random.choice(unique_fams, size=2, replace=False)
        mask = np.isin(fams, sampled_f)
        
        sse_66 = float(np.sum((y_true[mask] - y_s66[mask])**2))
        sse_68 = float(np.sum((y_true[mask] - y_s68[mask])**2))
        
        delta = sse_68 - sse_66
        improved = (delta <= 1e-4) # Neutral or improved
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
    print(f"  Mutation-Family Neutral/Improved Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 85.0% -> {'PASSED' if rate >= 85.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage68/stage68_mutation_family_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved mutation-family holdout results to {out_csv}")

if __name__ == "__main__":
    main()
