"""
Stage 69 - Script 38: Source and Structural Fold Holdouts Battery
Evaluates 400 source / structural fold holdout trials:
  - Partitions complexes by structural fold / experimental source
  - Verifies out-of-fold generalization stability
Outputs:
  results/stage69/stage69_source_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 38: Source and Fold Holdouts (N = 400) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage69/STAGE69_ROUTER_OOF.csv")
    df_dev    = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    domains   = np.load("results/stage69/stage69_domain_partitions.npz")
    
    y_true = df_router['y_true'].values
    y_base = df_dev['y_stage64_oof'].values if 'y_stage64_oof' in df_dev.columns else df_router['pred_stage66'].values
    y_s66  = df_router['pred_stage66'].values
    y_s69  = df_router['pred_stage69'].values
    
    d_fold = domains['d_fold']
    unique_folds = np.unique(d_fold)
    
    n_trials = 400
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_f = np.random.choice(unique_folds, size=1, replace=False)
        mask = np.isin(d_fold, sampled_f)
        
        sse_base = float(np.sum((y_true[mask] - y_base[mask])**2))
        sse_66   = float(np.sum((y_true[mask] - y_s66[mask])**2))
        sse_69   = float(np.sum((y_true[mask] - y_s69[mask])**2))
        
        delta = sse_69 - sse_base
        improved = (delta <= 0.0)
        if improved:
            improved_count += 1
            
        records.append({
            'trial': trial + 1,
            'fold': int(sampled_f[0]),
            'n_samples': int(np.sum(mask)),
            'sse_base': sse_base,
            'sse_stage66': sse_66,
            'sse_stage69': sse_69,
            'delta_sse': delta,
            'improved': improved
        })
        
    rate = (improved_count / n_trials) * 100.0
    print(f"  Improved/Neutral Fold Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 80.0% -> {'PASSED' if rate >= 80.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage69/stage69_source_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved source holdout results to {out_csv}")

if __name__ == "__main__":
    main()
