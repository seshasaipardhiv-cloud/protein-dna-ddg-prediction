"""
Stage 70 - Script 48: High-OOD Holdouts Battery (400 Trials)
Evaluates 400 high-OOD complete-complex holdout trials:
  - Samples held-out complexes with high structural novelty / high OOD distance
  - Tests whether Stage 70 maintains stability and out-of-distribution robustness
Target: >= 80% improved trials.
Outputs:
  results/stage70/stage70_high_ood_holdouts.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 48: High-OOD Holdouts (N = 400) ===")
    np.random.seed(42)
    
    stack = np.load("results/stage70/stage70_stacking_models.npz", allow_pickle=True)
    oof_dict = stack['oof_predictions'].item()
    p_s70 = oof_dict['Stage70_Combined']
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    y_true = df_dev['y_true'].values
    y_base = df_dev['y_stage64_oof'].values
    cmpx   = df_dev['complex_id'].values
    
    ood_data = np.load("results/stage70/stage70_ood_detector.npz")
    d_dev = ood_data['d_dev']
    
    # Calculate mean OOD distance per complex
    df_temp = pd.DataFrame({'complex_id': cmpx, 'ood_dist': d_dev})
    cmpx_ood = df_temp.groupby('complex_id')['ood_dist'].mean().reset_index()
    
    # Identify top 50% high OOD complexes
    median_ood = cmpx_ood['ood_dist'].median()
    high_ood_cmpx = cmpx_ood[cmpx_ood['ood_dist'] >= median_ood]['complex_id'].values
    
    n_trials = 400
    holdout_size = 25
    improved_count = 0
    records = []
    
    for trial in range(n_trials):
        sampled_c = np.random.choice(high_ood_cmpx, size=holdout_size, replace=False)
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
            'mean_ood': float(np.mean(d_dev[mask])),
            'sse_base': sse_base,
            'sse_stage70': sse_s70,
            'delta_sse': delta,
            'improved': improved
        })
        
    rate = (improved_count / n_trials) * 100.0
    print(f"  High-OOD Improved Trials: {improved_count} / {n_trials} ({rate:.2f}%)")
    print(f"  Target: >= 80.0% -> {'PASSED' if rate >= 80.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage70/stage70_high_ood_holdouts.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == "__main__":
    main()
