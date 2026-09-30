"""
Stage 63 - Script 21: OOD Uncertainty & Graph Abstention
Calculates composite graph-topological OOD scores and uncertainty metrics:
support density, mean neighbor distance, cycle inconsistency, and expert disagreement
to enforce selective abstention on low-confidence interface regions.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 21: OOD Uncertainty & Graph Abstention ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    gate_df = pd.read_csv("results/stage63/stage63_expert_gate.csv")
    coord_df = pd.read_csv("results/stage63/stage63_landscape_coordinates.csv")
    cycle_df = pd.read_csv("results/stage63/stage63_cycle_consistency.csv")
    rev_df = pd.read_csv("results/stage63/stage63_reverse_consistency.csv")
    
    support = coord_df['support_density'].values
    curvature = coord_df['K_local_curvature'].values
    cycle_err = cycle_df['cycle_error'].values
    rev_err = rev_df['reverse_error'].values
    sigma_exp = gate_df['sigma_experts'].values
    
    # Normalize components to [0, 1]
    norm_support_inv = 1.0 - (support - np.min(support)) / (np.max(support) - np.min(support) + 1e-6)
    norm_curv = (curvature - np.min(curvature)) / (np.max(curvature) - np.min(curvature) + 1e-6)
    norm_cycle = (cycle_err - np.min(cycle_err)) / (np.max(cycle_err) - np.min(cycle_err) + 1e-6)
    norm_sigma = (sigma_exp - np.min(sigma_exp)) / (np.max(sigma_exp) - np.min(sigma_exp) + 1e-6)
    
    # Composite OOD uncertainty score
    # U = 0.3 * norm_support_inv + 0.25 * norm_sigma + 0.25 * norm_cycle + 0.20 * norm_curv
    composite_ood = (0.30 * norm_support_inv + 
                     0.25 * norm_sigma + 
                     0.25 * norm_cycle + 
                     0.20 * norm_curv)
                     
    # Trust tier classification
    q33, q75 = np.quantile(composite_ood, [0.33, 0.75])
    trust_tier = np.where(composite_ood <= q33, 'HIGH_TRUST',
                 np.where(composite_ood <= q75, 'MODERATE_TRUST', 'OOD_ABSTAIN'))
                 
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        'support_density': support,
        'local_curvature': curvature,
        'cycle_error': cycle_err,
        'reverse_error': rev_err,
        'sigma_experts': sigma_exp,
        'composite_ood_score': composite_ood,
        'trust_tier': trust_tier
    })
    
    out_path = "results/stage63/stage63_ood_scores.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved OOD uncertainty scores to {out_path} ({out_df.shape})")
    print(f"  Trust tier breakdown: {out_df['trust_tier'].value_counts().to_dict()}")
    print(f"  Mean composite OOD score: {np.mean(composite_ood):.4f}, Max: {np.max(composite_ood):.4f}")

if __name__ == "__main__":
    main()
