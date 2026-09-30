"""
Stage 70 - Script 45: Adversarial Complex Holdouts Battery (600 Trials)
Evaluates 600 adversarial holdout trials targeting hard complexes:
  - Selects from top 40% highest-variance / highest-error complexes
  - Compares Stage 70 four-axis system vs baseline
Target: >= 88% improved / neutral trials.
Outputs:
  results/stage70/stage70_adversarial_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 45: Adversarial Complex Holdouts (N = 600) ===")
    np.random.seed(42)
    
    stack = np.load("results/stage70/stage70_stacking_models.npz", allow_pickle=True)
    oof_dict = stack['oof_predictions'].item()
    p_s70 = oof_dict['Stage70_Combined']
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    y_true = df_dev['y_true'].values
    y_base = df_dev['y_stage64_oof'].values
    cmpx   = df_dev['complex_id'].values
    
    unique_cmpx = np.unique(cmpx)
    cmpx_mse = {c: np.mean((y_true[cmpx == c] - y_base[cmpx == c])**2) for c in unique_cmpx}
    sorted_cmpx = sorted(unique_cmpx, key=lambda c: cmpx_mse[c], reverse=True)
    hard_cmpx = sorted_cmpx[:int(len(sorted_cmpx) * 0.40)]
    
    n_trials = 600
    holdout_size = 20
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_c = np.random.choice(hard_cmpx, size=holdout_size, replace=False)
        mask = np.isin(cmpx, sampled_c)
        
        sse_base = float(np.sum((y_true[mask] - y_base[mask])**2))
        sse_s70  = float(np.sum((y_true[mask] - p_s70[mask])**2))
        
        delta = sse_s70 - sse_base
        improved = (delta <= 0.0)
        if improved:
            improved_count += 1
            
        records.append({
            'trial': trial + 1,
            'n_complexes': holdout_size,
            'n_samples': int(np.sum(mask)),
            'sse_base': sse_base,
            'sse_stage70': sse_s70,
            'delta_sse': delta,
            'improved': improved
        })
        
    rate = (improved_count / n_trials) * 100.0
    print(f"  Improved/Neutral Adversarial Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 88.0% -> {'PASSED' if rate >= 88.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage70/stage70_adversarial_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == "__main__":
    main()
