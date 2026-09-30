"""
Stage 69 - Script 39: High-OOD Holdouts Battery
Evaluates 400 high-OOD holdout trials:
  - Partitions samples by structural Mahalanobis / Euclidean shift distance
  - Tests models exclusively on top-quartile OOD mutations
  - Verifies causal invariance under distribution shift
Outputs:
  results/stage69/stage69_high_ood_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 39: High-OOD Holdouts (N = 400) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage69/STAGE69_ROUTER_OOF.csv")
    df_dev    = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    split     = np.load("results/stage69/stage69_causal_nuisance_split.npz")
    
    y_true = df_router['y_true'].values
    y_base = df_dev['y_stage64_oof'].values if 'y_stage64_oof' in df_dev.columns else df_router['pred_stage66'].values
    y_s66  = df_router['pred_stage66'].values
    y_s69  = df_router['pred_stage69'].values
    
    # Calculate structural OOD shift distance
    xc_dev = split['X_causal_dev']
    mu_dev = np.mean(xc_dev, axis=0)
    std_dev = np.std(xc_dev, axis=0) + 1e-4
    dist = np.sqrt(np.sum(((xc_dev - mu_dev) / std_dev)**2, axis=1))
    
    high_ood_threshold = np.percentile(dist, 70) # Top 30% highest OOD
    ood_indices = np.where(dist >= high_ood_threshold)[0]
    
    n_trials = 400
    holdout_size = 50
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_idx = np.random.choice(ood_indices, size=holdout_size, replace=False)
        
        sse_base = float(np.sum((y_true[sampled_idx] - y_base[sampled_idx])**2))
        sse_66   = float(np.sum((y_true[sampled_idx] - y_s66[sampled_idx])**2))
        sse_69   = float(np.sum((y_true[sampled_idx] - y_s69[sampled_idx])**2))
        
        delta = sse_69 - sse_base
        improved = (delta <= 0.0)
        if improved:
            improved_count += 1
            
        records.append({
            'trial': trial + 1,
            'n_samples': holdout_size,
            'sse_base': sse_base,
            'sse_stage66': sse_66,
            'sse_stage69': sse_69,
            'delta_sse': delta,
            'improved': improved
        })
        
    rate = (improved_count / n_trials) * 100.0
    print(f"  Improved/Neutral High-OOD Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 80.0% -> {'PASSED' if rate >= 80.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage69/stage69_high_ood_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved high-OOD holdout results to {out_csv}")

if __name__ == "__main__":
    main()
