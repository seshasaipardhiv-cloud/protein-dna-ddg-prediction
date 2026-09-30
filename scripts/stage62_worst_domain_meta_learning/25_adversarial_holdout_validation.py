"""
Stage 62 - Script 25: Adversarial Holdout Validation
Executes 500 adversarial regime holdouts biased toward high-hardness domains and complex regimes:
evaluates Stage 62 vs Stage 59 under adversarial domain shifts.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 25: Adversarial Holdout Validation (500 trials) ===")
    
    dev_df = pd.read_parquet("results/stage62/stage62_aligned_dev.parquet")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    hard_df = pd.read_csv("results/stage62/stage62_hard_domain_metrics.csv")
    c_62 = np.load("results/stage62/optimal_c62_dev.npy")
    
    complexes = dev_df['complex_id'].values
    unique_complexes = np.unique(complexes)
    domains = dom_df['domain_kmeans_64'].values
    
    # Map each complex to its dominant domain hardness weight
    dom_weight_map = dict(zip(hard_df['domain_id'], hard_df['adversarial_weight']))
    comp_weights = []
    for c in unique_complexes:
        c_doms = domains[complexes == c]
        w = np.mean([dom_weight_map.get(d, 1.0 / len(hard_df)) for d in c_doms])
        comp_weights.append(w)
        
    comp_probs = np.array(comp_weights) / np.sum(comp_weights)
    
    y_true = dev_df['y_true'].values
    e_59 = dev_df['e_59'].values
    e_62 = e_59 - c_62
    
    np.random.seed(42)
    n_holdout_complexes = int(len(unique_complexes) * 0.20)
    
    records = []
    for trial in range(500):
        holdout_comps = np.random.choice(unique_complexes, size=n_holdout_complexes, replace=False, p=comp_probs)
        val_mask = np.isin(complexes, holdout_comps)
        
        y_val = y_true[val_mask]
        e59_val = e_59[val_mask]
        e62_val = e_62[val_mask]
        c62_val = c_62[val_mask]
        
        sst_val = float(np.sum((y_val - np.mean(y_val)) ** 2))
        sse59_val = float(np.sum(e59_val ** 2))
        sse62_val = float(np.sum(e62_val ** 2))
        delta_sse = sse62_val - sse59_val
        
        r2_59 = 1.0 - (sse59_val / sst_val) if sst_val > 0 else 0.0
        r2_62 = 1.0 - (sse62_val / sst_val) if sst_val > 0 else 0.0
        delta_r2 = r2_62 - r2_59
        
        active_count = int(np.sum(np.abs(c62_val) > 1e-4))
        active_pct = float(active_count / len(y_val) * 100.0)
        
        comp_deltas = []
        for c in holdout_comps:
            c_mask = (complexes == c)
            if np.sum(c_mask) > 0:
                comp_deltas.append(np.sum(e62_val[complexes[val_mask] == c] ** 2) - np.sum(e59_val[complexes[val_mask] == c] ** 2))
                
        worst_comp = float(np.max(comp_deltas))
        median_comp = float(np.median(comp_deltas))
        
        records.append({
            'trial': trial,
            'n_complexes': n_holdout_complexes,
            'n_mutations': int(np.sum(val_mask)),
            'active_mutations': active_count,
            'active_pct': active_pct,
            'sse_stage59': sse59_val,
            'sse_stage62': sse62_val,
            'delta_sse': delta_sse,
            'delta_r2': delta_r2,
            'worst_complex_delta_sse': worst_comp,
            'median_complex_delta_sse': median_comp
        })
        
    df_results = pd.DataFrame(records)
    out_path = "results/stage62/stage62_adversarial_holdout.csv"
    df_results.to_csv(out_path, index=False)
    print(f"Saved adversarial holdout results to {out_path} (500 trials)")
    print(f"  Mean Delta SSE: {df_results['delta_sse'].mean():.4f}")
    print(f"  Median Delta SSE: {df_results['delta_sse'].median():.4f}")
    print(f"  Mean Delta R2: {df_results['delta_r2'].mean():.5f}")
    print(f"  Trials with Delta SSE < 0 (improvement): {(df_results['delta_sse'] < 0).sum()} / 500 ({(df_results['delta_sse'] < 0).mean()*100:.1f}%)")
    print(f"  Worst complex Delta SSE 95th pct: {df_results['worst_complex_delta_sse'].quantile(0.95):.4f}")

if __name__ == "__main__":
    main()
