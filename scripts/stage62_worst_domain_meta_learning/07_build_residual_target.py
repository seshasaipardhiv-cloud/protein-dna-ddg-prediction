"""
Stage 62 - Script 07: Build Residual Target
Decomposes Stage 59 residual e_59 into invariant and domain-specific components:
  e_59 = e_invariant + e_domain + epsilon
using empirical Bayes shrinkage across pseudo-domains.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 07: Build Residual Target ===")
    
    dev_path = "results/stage62/stage62_aligned_dev.parquet"
    domains_path = "results/stage62/stage62_pseudo_domains.parquet"
    
    df_dev = pd.read_parquet(dev_path)
    df_dom = pd.read_parquet(domains_path)
    
    e_59 = df_dev['e_59'].values
    domains = df_dom['domain_kmeans_64'].values
    
    # Global variance of e_59
    global_var = np.var(e_59)
    global_mean = np.mean(e_59)
    
    # Compute domain-level means and sample sizes
    domain_df = pd.DataFrame({'domain': domains, 'e_59': e_59})
    domain_stats = domain_df.groupby('domain')['e_59'].agg(['count', 'mean', 'var']).fillna(global_var)
    
    # Empirical Bayes shrinkage factor: B_d = var_within / (var_within + n_d * tau^2)
    # where tau^2 is between-domain variance
    tau2 = max(1e-4, np.var(domain_stats['mean']) - np.mean(domain_stats['var'] / domain_stats['count']))
    
    domain_effects = {}
    for d, row in domain_stats.iterrows():
        n_d = row['count']
        mean_d = row['mean']
        var_d = row['var'] if row['var'] > 1e-4 else global_var
        shrinkage = (tau2) / (tau2 + var_d / n_d)
        shrunk_mean = shrinkage * (mean_d - global_mean)
        domain_effects[d] = shrunk_mean
        
    e_domain = np.array([domain_effects[d] for d in domains])
    e_invariant = e_59 - e_domain
    
    out_df = pd.DataFrame({
        'mutation_id': np.arange(len(df_dev)),
        'complex_id': df_dev['complex_id'].values,
        'fold': df_dev['fold'].values,
        'y_true': df_dev['y_true'].values,
        'y_stage59_dev': df_dev['y_stage59_dev'].values,
        'e_59': e_59,
        'e_domain': e_domain,
        'e_invariant': e_invariant,
        'domain_kmeans_64': domains
    })
    
    out_path = "results/stage62/stage62_residual_targets.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved residual targets to {out_path} ({out_df.shape})")
    print(f"  Total e_59 variance:        {global_var:.4f}")
    print(f"  Invariant e_59 variance:    {np.var(e_invariant):.4f} ({np.var(e_invariant)/global_var*100:.1f}%)")
    print(f"  Domain-specific variance:   {np.var(e_domain):.4f} ({np.var(e_domain)/global_var*100:.1f}%)")

if __name__ == "__main__":
    main()
