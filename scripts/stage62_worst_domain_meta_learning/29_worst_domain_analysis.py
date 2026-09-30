"""
Stage 62 - Script 29: Worst-Domain Analysis
Computes per-domain performance metrics across all 64 pseudo-domains
to evaluate tail risk and confirm that Stage 62 has no catastrophic domain failures.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 29: Worst-Domain Analysis ===")
    
    dev_df = pd.read_parquet("results/stage62/stage62_aligned_dev.parquet")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    c_62 = np.load("results/stage62/optimal_c62_dev.npy")
    
    y_true = dev_df['y_true'].values
    y_59 = dev_df['y_stage59_dev'].values
    y_62 = y_59 + c_62
    domains = dom_df['domain_kmeans_64'].values
    
    records = []
    for d in np.unique(domains):
        mask = (domains == d)
        n_mut = int(np.sum(mask))
        n_comp = int(dev_df.loc[mask, 'complex_id'].nunique())
        
        y_t = y_true[mask]
        y_59_d = y_59[mask]
        y_62_d = y_62[mask]
        c_d = c_62[mask]
        
        sst_d = float(np.sum((y_t - np.mean(y_t)) ** 2))
        sse_59 = float(np.sum((y_t - y_59_d) ** 2))
        sse_62 = float(np.sum((y_t - y_62_d) ** 2))
        delta_sse = sse_62 - sse_59
        
        r2_59 = 1.0 - (sse_59 / sst_d) if sst_d > 1e-4 else 0.0
        r2_62 = 1.0 - (sse_62 / sst_d) if sst_d > 1e-4 else 0.0
        delta_r2 = r2_62 - r2_59
        
        active_muts = int(np.sum(np.abs(c_d) > 1e-4))
        active_pct = float(active_muts / n_mut * 100.0)
        
        records.append({
            'domain_id': d,
            'n_mutations': n_mut,
            'n_complexes': n_comp,
            'active_mutations': active_muts,
            'active_pct': active_pct,
            'sse_stage59': sse_59,
            'sse_stage62': sse_62,
            'delta_sse': delta_sse,
            'r2_stage59': r2_59,
            'r2_stage62': r2_62,
            'delta_r2': delta_r2,
            'status': 'IMPROVED' if delta_sse < -1e-4 else ('NEUTRAL' if abs(delta_sse) <= 1e-4 else 'WORSENED')
        })
        
    df_worst = pd.DataFrame(records)
    out_path = "results/stage62/stage62_worst_domain.csv"
    df_worst.to_csv(out_path, index=False)
    print(f"Saved worst-domain metrics to {out_path} ({len(df_worst)} domains)")
    
    # Summary
    improved = (df_worst['status'] == 'IMPROVED').sum()
    neutral = (df_worst['status'] == 'NEUTRAL').sum()
    worsened = (df_worst['status'] == 'WORSENED').sum()
    
    print(f"  Domain outcome summary: {improved} Improved, {neutral} Neutral, {worsened} Worsened")
    print(f"  Worst domain Delta SSE: {df_worst['delta_sse'].max():.4f}")
    print(f"  Best domain Delta SSE:  {df_worst['delta_sse'].min():.4f}")
    print(f"  Mean domain Delta SSE:  {df_worst['delta_sse'].mean():.4f}")
    print(f"  Median domain Delta SSE:{df_worst['delta_sse'].median():.4f}")

if __name__ == "__main__":
    main()
