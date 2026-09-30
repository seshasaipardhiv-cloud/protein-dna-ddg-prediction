"""
Stage 63 - Script 30: Explainability
Reports mechanistic explanations for active corrections:
  mutation, Stage62 prediction, Stage63 prediction, latent rank,
  absolute calibrated estimate, residual-landscape estimate, cycle consistency,
  graph support, OOD score, confidence tier, and dominant mechanism.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 30: Explainability ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    cal_df = pd.read_csv("results/stage63/stage63_absolute_calibration.csv")
    rank_df = pd.read_csv("results/stage63/stage63_ranking_predictions.csv")
    ortho_df = pd.read_csv("results/stage63/stage63_residual_orthogonalization.csv")
    cycle_df = pd.read_csv("results/stage63/stage63_cycle_consistency.csv")
    ood_df = pd.read_csv("results/stage63/stage63_ood_scores.csv")
    gate_df = pd.read_csv("results/stage63/stage63_expert_gate.csv")
    c_63 = np.load("results/stage63/optimal_c63_dev.npy")
    
    y_62 = nodes_df['y_stage62_dev'].values
    y_63 = y_62 + c_63
    
    active_mask = (np.abs(c_63) > 1e-4)
    active_indices = np.where(active_mask)[0]
    print(f"Total active mutations explained: {len(active_indices)} / {len(nodes_df)} ({len(active_indices)/len(nodes_df)*100:.1f}%)")
    
    # Identify dominant expert mechanism from gate weights
    weight_cols = [c for c in gate_df.columns if c.startswith('w_exp_')]
    weights = gate_df.loc[active_mask, weight_cols].values
    exp_names = ['Stage62_Backbone', 'Calibrated_Landscape', 'Residual_Landscape', 'Monotonic_Landscape', 'Distilled_Student']
    dom_idx = np.argmax(weights, axis=1)
    dominant_mechanisms = [exp_names[i] for i in dom_idx]
    
    explain_df = pd.DataFrame({
        'mutation_id': active_indices,
        'complex_id': nodes_df.loc[active_mask, 'complex_id'].values,
        'wild_type': nodes_df.loc[active_mask, 'wild_type'].values,
        'mutant': nodes_df.loc[active_mask, 'mutant'].values,
        'mutation': nodes_df.loc[active_mask, 'mutation'].values,
        'y_true': nodes_df.loc[active_mask, 'y_true'].values,
        'stage62_pred': y_62[active_mask],
        'stage63_pred': y_63[active_mask],
        'correction_c63': c_63[active_mask],
        'latent_rank': rank_df.loc[active_mask, 's_ensemble_rank'].values,
        'absolute_calibrated_est': cal_df.loc[active_mask, 'y_cal_huber'].values,
        'residual_landscape_est': ortho_df.loc[active_mask, 's_B_perp'].values,
        'cycle_error': cycle_df.loc[active_mask, 'cycle_error'].values,
        'cycle_trust': cycle_df.loc[active_mask, 'cycle_trust'].values,
        'graph_support_density': ood_df.loc[active_mask, 'support_density'].values,
        'composite_ood_score': ood_df.loc[active_mask, 'composite_ood_score'].values,
        'confidence_tier': ood_df.loc[active_mask, 'trust_tier'].values,
        'dominant_mechanism': dominant_mechanisms
    })
    
    out_path = "results/stage63/stage63_explainability.csv"
    explain_df.to_csv(out_path, index=False)
    print(f"Saved explainability table to {out_path} ({explain_df.shape})")
    
    print("\nDominant Mechanism Distribution:")
    print(explain_df['dominant_mechanism'].value_counts())
    
    print("\nConfidence Tier Distribution:")
    print(explain_df['confidence_tier'].value_counts())
    
    print("\nSample Explainability Records:")
    print(explain_df[['complex_id', 'mutation', 'stage62_pred', 'stage63_pred', 'correction_c63', 'confidence_tier', 'dominant_mechanism']].head(4))

if __name__ == "__main__":
    main()
