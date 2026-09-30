"""
Stage 69 - Script 37: Transformation Family Holdouts Battery
Evaluates 500 physical transformation holdout trials:
  - Groups mutations by physical transformation class (Delta volume, Delta charge, Delta hydrophobicity)
  - Evaluates generalization to unseen structural transformation regimes
Outputs:
  results/stage69/stage69_transformation_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 37: Transformation Family Holdouts (N = 500) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage69/STAGE69_ROUTER_OOF.csv")
    df_dev    = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    op        = np.load("results/stage69/stage69_mutation_operator.npz")
    
    y_true = df_router['y_true'].values
    y_base = df_dev['y_stage64_oof'].values if 'y_stage64_oof' in df_dev.columns else df_router['pred_stage66'].values
    y_s66  = df_router['pred_stage66'].values
    y_s69  = df_router['pred_stage69'].values
    
    # Transformation classes based on physical mutation operator
    op_dev = op['Op_dev']
    t_class = np.argmax(np.abs(op_dev[:, :6]), axis=1) # Top transformation axis
    unique_t = np.unique(t_class)
    
    n_trials = 500
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_t = np.random.choice(unique_t, size=3, replace=False)
        mask = np.isin(t_class, sampled_t)
        
        sse_base = float(np.sum((y_true[mask] - y_base[mask])**2))
        sse_66   = float(np.sum((y_true[mask] - y_s66[mask])**2))
        sse_69   = float(np.sum((y_true[mask] - y_s69[mask])**2))
        
        delta = sse_69 - sse_base
        improved = (delta <= 0.0)
        if improved:
            improved_count += 1
            
        records.append({
            'trial': trial + 1,
            'transform_classes': "+".join(map(str, sampled_t)),
            'n_samples': int(np.sum(mask)),
            'sse_base': sse_base,
            'sse_stage66': sse_66,
            'sse_stage69': sse_69,
            'delta_sse': delta,
            'improved': improved
        })
        
    rate = (improved_count / n_trials) * 100.0
    print(f"  Improved/Neutral Transformation Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 85.0% -> {'PASSED' if rate >= 85.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage69/stage69_transformation_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved transformation holdout results to {out_csv}")

if __name__ == "__main__":
    main()
