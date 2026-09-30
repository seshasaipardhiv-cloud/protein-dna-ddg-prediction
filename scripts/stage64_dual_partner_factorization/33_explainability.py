"""
Stage 64 - Script 33: Comprehensive Explainability Analysis
Generates complete interpretable audit records for every development mutation:
  - Mutation & partner type
  - Stage62 prediction & Stage64 prediction
  - Selected expert & win probability
  - Predicted advantage & expected regret
  - Decomposed factors: F_protein, F_DNA/matrix, F_interface, F_interaction
  - Environment cluster ID & composite OOD score
  - Final correction magnitude & safety flag

Outputs: results/stage64/stage64_explainability.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 33: Comprehensive Explainability ===")

    df_fall   = pd.read_csv("results/stage64/stage64_fallback_policy.csv")
    df_router = pd.read_csv("results/stage64/stage64_router_oof.csv")
    df_joint  = pd.read_csv("results/stage64/stage64_joint_oof.csv")
    df_ood    = pd.read_csv("results/stage64/stage64_ood_scores.csv")
    cl_data   = np.load("results/stage64/stage64_cluster_centers.npz")
    prot_df   = pd.read_parquet("results/stage64/stage64_protein_train.parquet")

    n = len(df_fall)

    expl_df = pd.DataFrame({
        'canon_key': df_fall['canon_key'],
        'complex_id': df_fall['complex_id'],
        'partner_type': 'protein',
        'wild_type': prot_df['wild_type'].values,
        'mutant': prot_df['mutant'].values,
        'y_true': df_fall['y_true'],
        'y_stage62': df_fall['y_s62'],
        'y_stage64': df_fall['y_final_oof'],
        'correction_delta': df_fall['d_final'],
        'is_active': df_fall['is_active_policy'],
        'selected_expert': df_router['selected_expert'],
        'pred_prob_expert_pd': df_router['pred_prob_expert_pd'],
        'f_protein': df_joint['f_prot'],
        'f_dna_matrix': df_joint['f_dna_mat'],
        'f_interface': df_joint['f_interface'],
        'f_interaction': df_joint['f_interaction'],
        'env_cluster': cl_data['train_clusters'],
        'composite_ood': df_ood['composite_ood'],
        'is_ood_flagged': df_ood['is_ood_flagged'],
    })

    print(f"  Explainability records generated: {len(expl_df)}")
    print(f"  Active intervention rate: {expl_df['is_active'].mean()*100:.1f}%")
    print(f"  Average |correction| when active: {expl_df.loc[expl_df['is_active'], 'correction_delta'].abs().mean():.4f}")

    out_path = "results/stage64/stage64_explainability.csv"
    expl_df.to_csv(out_path, index=False)
    print(f"  Saved explainability table to {out_path}")

if __name__ == "__main__":
    main()
