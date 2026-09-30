"""
Stage 62 - Script 30: Explainability
Generates comprehensive mechanistic explanations for all active corrections:
reports mutation, Stage59 vs Stage62 predictions, correction, expert breakdowns,
pseudo-domain support, expert disagreement, OOD distance, and dominant physical mechanism.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 30: Explainability ===")
    
    dev_df = pd.read_parquet("results/stage62/stage62_aligned_dev.parquet")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    reg_df = pd.read_csv("results/stage62/stage62_domain_registry.csv")
    gate_df = pd.read_csv("results/stage62/stage62_expert_gate.csv")
    unc_df = pd.read_csv("results/stage62/stage62_uncertainty.csv")
    c_62 = np.load("results/stage62/optimal_c62_dev.npy")
    
    active_mask = (np.abs(c_62) > 1e-4)
    active_indices = np.where(active_mask)[0]
    print(f"Total active mutations to explain: {len(active_indices)}")
    
    # Identify dominant expert mechanism for each active mutation
    weight_cols = [c for c in gate_df.columns if c.startswith('weight_')]
    weights = gate_df.loc[active_mask, weight_cols].values
    expert_names_clean = [c.replace('weight_', '') for c in weight_cols]
    dominant_expert_idx = np.argmax(weights, axis=1)
    dominant_mechanisms = [expert_names_clean[i] for i in dominant_expert_idx]
    
    explain_df = pd.DataFrame({
        'mutation_id': active_indices,
        'complex_id': dev_df.loc[active_mask, 'complex_id'].values,
        'wild_type': dev_df.loc[active_mask, 'wild_type'].values,
        'mutant': dev_df.loc[active_mask, 'mutant'].values,
        'mutation': dev_df.loc[active_mask, 'wild_type'].values + '->' + dev_df.loc[active_mask, 'mutant'].values,
        'y_true': dev_df.loc[active_mask, 'y_true'].values,
        'stage59_prediction': dev_df.loc[active_mask, 'y_stage59_dev'].values,
        'stage62_prediction': (dev_df.loc[active_mask, 'y_stage59_dev'].values + c_62[active_mask]),
        'correction_c62': c_62[active_mask],
        'expert_mean_pred': gate_df.loc[active_mask, 'mean_pred'].values,
        'expert_disagreement_sigma': gate_df.loc[active_mask, 'sigma_experts'].values,
        'directional_consensus': gate_df.loc[active_mask, 'consensus'].values,
        'mahalanobis_ood_dist': unc_df.loc[active_mask, 'mahalanobis_dist'].values,
        'composite_uncertainty': unc_df.loc[active_mask, 'composite_uncertainty'].values,
        'trust_tier': unc_df.loc[active_mask, 'trust_tier'].values,
        'domain_id': dom_df.loc[active_mask, 'domain_kmeans_64'].values,
        'density_regime': reg_df.loc[active_mask, 'density_regime'].values,
        'exposure_regime': reg_df.loc[active_mask, 'exposure_regime'].values,
        'charge_change_regime': reg_df.loc[active_mask, 'charge_change'].values,
        'dominant_mechanism': dominant_mechanisms
    })
    
    out_path = "results/stage62/stage62_explainability.csv"
    explain_df.to_csv(out_path, index=False)
    print(f"Saved explainability records to {out_path} ({explain_df.shape})")
    print("  Dominant mechanism distribution:")
    print(explain_df['dominant_mechanism'].value_counts())
    print("\nSample explainability entry:")
    print(explain_df[['complex_id', 'mutation', 'stage59_prediction', 'stage62_prediction', 'correction_c62', 'dominant_mechanism']].head(3))

if __name__ == "__main__":
    main()
