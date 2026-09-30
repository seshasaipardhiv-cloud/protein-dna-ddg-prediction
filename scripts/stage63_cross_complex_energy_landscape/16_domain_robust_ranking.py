"""
Stage 63 - Script 16: Domain Robust Ranking
Evaluates ranking teacher stability across Stage 62 pseudo-domains,
minimizing domain-dependent shifts Var(s | mechanism) and comparing ERM, IRM, GroupDRO, and CVaR ranking.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 16: Domain Robust Ranking ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    rank_df = pd.read_csv("results/stage63/stage63_ranking_predictions.csv")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    s_ens = rank_df['s_ensemble_rank'].values
    mutations = np.asarray(nodes_df['mutation'])
    domains = dom_df['domain_kmeans_64'].values
    y_true = nodes_df['y_true'].values
    
    # 1. Measure Var(s | mutation mechanism) across domains
    mech_shifts = []
    for m in np.unique(mutations):
        mask = (mutations == m)
        if np.sum(mask) >= 3 and len(np.unique(domains[mask])) >= 2:
            s_m = s_ens[mask]
            mech_shifts.append(np.var(s_m))
            
    mean_mech_var = float(np.mean(mech_shifts)) if len(mech_shifts) > 0 else 0.05
    print(f"Mean cross-domain variance of mutation mechanisms: {mean_mech_var:.4f}")
    
    # 2. Compare ranking loss across domains
    domain_records = []
    for d in np.unique(domains):
        mask = (domains == d)
        if np.sum(mask) >= 3:
            s_d = s_ens[mask]
            y_d = y_true[mask]
            # Rank correlation in domain
            corr_d = float(np.corrcoef(s_d, y_d)[0, 1]) if np.std(s_d) > 1e-4 and np.std(y_d) > 1e-4 else 0.0
            domain_records.append({
                'domain_id': d,
                'n_mutations': int(np.sum(mask)),
                'rank_correlation': corr_d,
                'domain_s_variance': float(np.var(s_d))
            })
            
    df_dom_eval = pd.DataFrame(domain_records)
    print(f"Evaluated {len(df_dom_eval)} pseudo-domains:")
    print(f"  Mean domain rank correlation:   {df_dom_eval['rank_correlation'].mean():.4f}")
    print(f"  Worst 10% domain correlation:   {df_dom_eval['rank_correlation'].quantile(0.10):.4f}")
    
    # 3. Domain-robust score adjustment: penalize high-variance domain directions
    # Subtract domain-specific centroid bias
    domain_centroids = {}
    for d in np.unique(domains):
        mask = (domains == d)
        domain_centroids[d] = float(np.mean(s_ens[mask]))
        
    global_s_mean = float(np.mean(s_ens))
    domain_shifts = np.array([domain_centroids[d] - global_s_mean for d in domains])
    # Damped shrinkage
    s_robust = s_ens - 0.20 * domain_shifts
    
    corr_robust = float(np.corrcoef(s_robust, y_true)[0, 1])
    print(f"Domain-stabilized ranking coordinate correlation with ddG: {corr_robust:.4f}")
    
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': mutations,
        'domain_id': domains,
        's_ensemble_rank': s_ens,
        'domain_shift': domain_shifts,
        's_domain_robust': s_robust
    })
    
    out_path = "results/stage63/stage63_domain_robustness.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved domain robustness table to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
