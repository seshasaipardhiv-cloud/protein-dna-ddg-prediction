"""
Stage 68 - Script 37: Sparse-Evidence Holdouts Battery
Evaluates 300 sparse-evidence holdout trials:
  - Focuses on mutation operators with lowest empirical frequency (<= 5 instances)
  - Tests whether the Bayesian shrinkage and evidence graph prevent overfitting in data-poor regimes
Outputs:
  results/stage68/stage68_sparse_evidence_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 37: Sparse-Evidence Holdouts (N = 300) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage68/STAGE68_ROUTER_OOF.csv")
    df_dev    = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_true = df_router['y_true'].values
    y_s66  = df_router['y_stage66'].values
    y_s68  = df_router['y_routed_oof'].values
    
    # Identify sparse mutation operators
    mut_ops = df_dev['wild_type'] + "->" + df_dev['mutant']
    op_counts = mut_ops.value_counts()
    sparse_ops = op_counts[op_counts <= 5].index.values
    sparse_idx = np.where(mut_ops.isin(sparse_ops))[0]
    
    print(f"  Identified {len(sparse_idx)} sparse-evidence mutations across {len(sparse_ops)} rare operators")
    
    n_trials = 300
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_i = np.random.choice(sparse_idx, size=min(25, len(sparse_idx)), replace=False)
        
        sse_66 = float(np.sum((y_true[sampled_i] - y_s66[sampled_i])**2))
        sse_68 = float(np.sum((y_true[sampled_i] - y_s68[sampled_i])**2))
        
        delta = sse_68 - sse_66
        improved = (delta <= 1e-4)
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
    print(f"  Sparse-Evidence Neutral/Improved Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage68/stage68_sparse_evidence_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved sparse evidence holdout results to {out_csv}")

if __name__ == "__main__":
    main()
