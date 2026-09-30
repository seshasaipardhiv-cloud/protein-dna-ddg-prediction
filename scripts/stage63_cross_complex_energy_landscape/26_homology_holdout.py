"""
Stage 63 - Script 26: Homology and Structural Holdout
Evaluates Stage 63 vs Stage 62 across:
  1. Complete PDB holdout
  2. Sequence Cluster 70 holdout (30% sequence divergence)
  3. Sequence Cluster 80 holdout (20% sequence divergence)
  4. Sequence Cluster 90 holdout (10% sequence divergence)
  5. Structural cluster holdout
  6. Mutation regime holdout
"""

import os
import pandas as pd
import numpy as np

def evaluate_grouped_holdout(dev_df, group_col, c_63):
    y_true = dev_df['y_true'].values
    y_s62 = dev_df['y_stage62_dev'].values
    y_s63 = y_s62 + c_63
    
    unique_groups = dev_df[group_col].unique()
    n_groups = len(unique_groups)
    
    np.random.seed(42)
    shuffled_groups = np.random.permutation(unique_groups)
    folds = np.array_split(shuffled_groups, 5)
    
    fold_records = []
    for f_idx, test_groups in enumerate(folds):
        mask = dev_df[group_col].isin(test_groups)
        
        y_val = y_true[mask]
        y62_val = y_s62[mask]
        y63_val = y_s63[mask]
        c63_val = c_63[mask]
        
        sst_val = float(np.sum((y_val - np.mean(y_val)) ** 2))
        sse62_val = float(np.sum((y_val - y62_val) ** 2))
        sse63_val = float(np.sum((y_val - y63_val) ** 2))
        delta_sse = sse63_val - sse62_val
        
        r2_62 = 1.0 - (sse62_val / sst_val) if sst_val > 0 else 0.0
        r2_63 = 1.0 - (sse63_val / sst_val) if sst_val > 0 else 0.0
        delta_r2 = r2_63 - r2_62
        
        active_count = int(np.sum(np.abs(c63_val) > 1e-4))
        active_pct = float(active_count / len(y_val) * 100.0)
        
        fold_records.append({
            'fold': f_idx + 1,
            'n_mutations': int(np.sum(mask)),
            'active_mutations': active_count,
            'active_pct': active_pct,
            'sse_stage62': sse62_val,
            'sse_stage63': sse63_val,
            'delta_sse': delta_sse,
            'delta_r2': delta_r2
        })
        
    df_folds = pd.DataFrame(fold_records)
    return {
        'total_groups': n_groups,
        'total_delta_sse': float(df_folds['delta_sse'].sum()),
        'mean_fold_delta_sse': float(df_folds['delta_sse'].mean()),
        'mean_fold_delta_r2': float(df_folds['delta_r2'].mean()),
        'folds_improved': int((df_folds['delta_sse'] < 0).sum())
    }

def main():
    print("=== Stage 63 - Step 26: Homology and Structural Holdout ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    seq_df = pd.read_csv("data/expanded/training_pool_sequence_clusters.csv")
    c_63 = np.load("results/stage63/optimal_c63_dev.npy")
    
    nodes_df['cluster_70'] = seq_df['cluster_70'].values
    nodes_df['cluster_80'] = seq_df['cluster_80'].values
    nodes_df['cluster_90'] = seq_df['cluster_90'].values
    nodes_df['domain_struct'] = dom_df['domain_struct'].values
    nodes_df['domain_mut'] = dom_df['domain_mut'].values
    
    regimes = [
        ('Complete_PDB_Holdout', 'complex_id'),
        ('Sequence_Cluster_70_Holdout', 'cluster_70'),
        ('Sequence_Cluster_80_Holdout', 'cluster_80'),
        ('Sequence_Cluster_90_Holdout', 'cluster_90'),
        ('Structural_Regime_Holdout', 'domain_struct'),
        ('Mutation_Regime_Holdout', 'domain_mut')
    ]
    
    records = []
    for regime_name, col in regimes:
        res = evaluate_grouped_holdout(nodes_df, col, c_63)
        records.append({
            'holdout_regime': regime_name,
            'grouping_column': col,
            'n_groups': res['total_groups'],
            'total_delta_sse': res['total_delta_sse'],
            'mean_fold_delta_sse': res['mean_fold_delta_sse'],
            'mean_fold_delta_r2': res['mean_fold_delta_r2'],
            'folds_improved': res['folds_improved'],
            'status': 'PASSED' if res['total_delta_sse'] < 0 else 'FAILED'
        })
        print(f"  {regime_name:30s}: Delta SSE={res['total_delta_sse']:8.4f}, "
              f"Mean Fold Delta R2={res['mean_fold_delta_r2']:7.5f}, Folds Improved={res['folds_improved']}/5 -> {records[-1]['status']}")
              
    out_df = pd.DataFrame(records)
    out_path = "results/stage63/stage63_homology_holdout.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved homology and structural holdout results to {out_path}")

if __name__ == "__main__":
    main()
