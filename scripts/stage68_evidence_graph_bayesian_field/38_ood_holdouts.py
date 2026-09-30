"""
Stage 68 - Script 38: Out-of-Distribution (OOD) Holdouts Battery
Evaluates 300 high-OOD holdout trials:
  - Focuses on mutations in top-25% structural distance from training centroid
  - Tests whether the risk router properly bounds tail risk in extrapolation regimes
Outputs:
  results/stage68/stage68_ood_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 38: High-OOD Holdouts (N = 300) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage68/STAGE68_ROUTER_OOF.csv")
    tr_feats  = np.load("data/stage2_features/stage2_master_train_features.npz")
    
    y_true = df_router['y_true'].values
    y_s66  = df_router['y_stage66'].values
    y_s68  = df_router['y_routed_oof'].values
    
    # Compute OOD distances
    P_dev = tr_feats['phys_feats']
    mean_dev = np.mean(P_dev, axis=0)
    ood_dist = np.linalg.norm(P_dev - mean_dev, axis=1)
    
    threshold = np.percentile(ood_dist, 75)
    ood_idx = np.where(ood_dist >= threshold)[0]
    print(f"  Identified {len(ood_idx)} high-OOD mutations (distance >= {threshold:.2f})")
    
    n_trials = 300
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_i = np.random.choice(ood_idx, size=min(30, len(ood_idx)), replace=False)
        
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
    print(f"  High-OOD Neutral/Improved Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage68/stage68_ood_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved OOD holdout results to {out_csv}")

if __name__ == "__main__":
    main()
