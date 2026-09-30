"""
Stage 63 - Script 25: Adversarial Holdout Validation
Executes 500 adversarial landscape holdouts biased toward high-hardness pseudo-domains
and dense interface microenvironments to test out-of-distribution resilience.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 25: Adversarial Holdout Validation (500 trials) ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    hard_df = pd.read_csv("results/stage62/stage62_hard_domain_metrics.csv")
    c_63 = np.load("results/stage63/optimal_c63_dev.npy")
    
    y_true = nodes_df['y_true'].values
    y_s62 = nodes_df['y_stage62_dev'].values
    y_s63 = y_s62 + c_63
    complexes = np.asarray(nodes_df['complex_id'])
    unique_comp = np.unique(complexes)
    domains = dom_df['domain_kmeans_64'].values
    
    # Adversarial sampling weights biased toward hard domains
    dom_weight_map = dict(zip(hard_df['domain_id'], hard_df['adversarial_weight']))
    comp_weights = []
    for c in unique_comp:
        c_doms = domains[complexes == c]
        w = np.mean([dom_weight_map.get(d, 1.0 / len(hard_df)) for d in c_doms])
        comp_weights.append(w)
        
    comp_probs = np.array(comp_weights) / np.sum(comp_weights)
    n_holdout = int(len(unique_comp) * 0.20)
    
    np.random.seed(42)
    records = []
    
    for t in range(500):
        val_comps = np.random.choice(unique_comp, size=n_holdout, replace=False, p=comp_probs)
        m = np.isin(complexes, val_comps)
        
        y_val = y_true[m]
        y_62_val = y_s62[m]
        y_63_val = y_s63[m]
        c_63_val = c_63[m]
        
        sst_val = float(np.sum((y_val - np.mean(y_val)) ** 2))
        sse62_val = float(np.sum((y_val - y_62_val) ** 2))
        sse63_val = float(np.sum((y_val - y_63_val) ** 2))
        delta_sse = sse63_val - sse62_val
        
        r2_62 = 1.0 - (sse62_val / sst_val) if sst_val > 0 else 0.0
        r2_63 = 1.0 - (sse63_val / sst_val) if sst_val > 0 else 0.0
        delta_r2 = r2_63 - r2_62
        
        mae62 = float(np.mean(np.abs(y_val - y_62_val)))
        mae63 = float(np.mean(np.abs(y_val - y_63_val)))
        
        active_count = int(np.sum(np.abs(c_63_val) > 1e-4))
        active_pct = float(active_count / len(y_val) * 100.0)
        
        corr63 = float(np.corrcoef(y_63_val, y_val)[0, 1]) if np.std(y_63_val) > 1e-4 else 0.0
        
        records.append({
            'trial': t,
            'n_complexes': n_holdout,
            'n_mutations': int(np.sum(m)),
            'active_mutations': active_count,
            'active_pct': active_pct,
            'sse_stage62': sse62_val,
            'sse_stage63': sse63_val,
            'delta_sse': delta_sse,
            'delta_r2': delta_r2,
            'mae_stage62': mae62,
            'mae_stage63': mae63,
            'ranking_corr': corr63
        })
        
    df_results = pd.DataFrame(records)
    out_path = "results/stage63/stage63_adversarial_holdout.csv"
    df_results.to_csv(out_path, index=False)
    print(f"Saved adversarial holdout results to {out_path} (500 trials)")
    print(f"  Mean Delta SSE:  {df_results['delta_sse'].mean():.4f}")
    print(f"  Median Delta SSE:{df_results['delta_sse'].median():.4f}")
    print(f"  Mean Delta R2:   {df_results['delta_r2'].mean():.5f}")
    print(f"  Win rate (<0):   {(df_results['delta_sse'] < 0).mean()*100:.1f}% ({(df_results['delta_sse'] < 0).sum()} / 500)")

if __name__ == "__main__":
    main()
