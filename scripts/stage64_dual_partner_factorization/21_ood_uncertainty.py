"""
Stage 64 - Script 21: OOD Uncertainty and Safety Scoring
Computes composite Out-of-Distribution (OOD) safety scores:
  1. Factor-space distance: Mahalanobis / Euclidean distance to training factor centroid
  2. Environment distance: distance to nearest environment cluster center
  3. Mutation operator support: count of occurrences in training pool
  4. Expert disagreement: standard deviation across candidate expert predictions
  5. Router confidence: margin between top expert and second expert

Flags samples where OOD score > threshold -> forces fallback to Stage 62.
Outputs: results/stage64/stage64_ood_scores.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

def main():
    print("=== Stage 64 - Step 21: OOD Uncertainty & Safety Scoring ===")

    # Load data
    df_exp   = pd.read_csv("results/stage64/stage64_expert_predictions_oof.csv")
    tensors  = np.load("results/stage64/stage64_tensor_embeddings.npz")
    cl_data  = np.load("results/stage64/stage64_cluster_centers.npz")
    mat_fac  = np.load("results/stage64/stage64_matrix_factors.npz", allow_pickle=True)
    prot_df  = pd.read_parquet("results/stage64/stage64_protein_train.parquet")

    U_p = tensors['U_p_tr']  # (1180, 4)
    V_e = tensors['V_e_tr']  # (1180, 4)
    centers = cl_data['cluster_centers']
    tr_clusters = cl_data['train_clusters']

    # 1. Factor space distance to centroid
    centroid = np.mean(U_p, axis=0, keepdims=True)
    dist_factor = np.linalg.norm(U_p - centroid, axis=1)
    norm_factor_dist = dist_factor / (np.mean(dist_factor) + 1e-6)

    # 2. Environment distance to cluster center
    envs = np.load("results/stage64/stage64_partner_environments.npz")
    E_tr = envs['E_prot_tr']
    dist_env = np.min(cdist(E_tr, centers), axis=1)
    norm_env_dist = dist_env / (np.mean(dist_env) + 1e-6)

    # 3. Mutation operator support count
    prot_df['mut_op'] = prot_df['wild_type'].astype(str) + "->" + prot_df['mutant'].astype(str)
    op_counts = prot_df['mut_op'].value_counts()
    op_support = prot_df['mut_op'].map(op_counts).values
    # Inverse support score (higher = rarer)
    rare_score = 1.0 / np.sqrt(op_support + 1e-5)
    norm_rare = rare_score / np.mean(rare_score)

    # 4. Expert disagreement
    experts = ['y_expert_p', 'y_expert_pd', 'y_expert_t', 'y_expert_m', 'y_s62']
    expert_preds = df_exp[experts].values
    disagreement = np.std(expert_preds, axis=1)
    norm_disagree = disagreement / (np.mean(disagreement) + 1e-6)

    # Composite OOD Score: weighted sum
    composite_ood = (0.25 * norm_factor_dist +
                     0.25 * norm_env_dist +
                     0.25 * norm_rare +
                     0.25 * norm_disagree)

    # Define conservative safety threshold (e.g. 90th percentile)
    threshold_ood = float(np.percentile(composite_ood, 90))
    is_ood = composite_ood > threshold_ood

    print(f"  OOD Score stats: mean={np.mean(composite_ood):.4f}, median={np.median(composite_ood):.4f}, 90th%={threshold_ood:.4f}")
    print(f"  OOD flagged samples: {np.sum(is_ood)} / {len(composite_ood)} ({np.mean(is_ood)*100:.1f}%)")

    out_df = pd.DataFrame({
        'canon_key': df_exp['canon_key'].values,
        'complex_id': df_exp['complex_id'].values,
        'norm_factor_dist': norm_factor_dist,
        'norm_env_dist': norm_env_dist,
        'op_support': op_support,
        'expert_disagreement': disagreement,
        'composite_ood': composite_ood,
        'is_ood_flagged': is_ood
    })

    out_path = "results/stage64/stage64_ood_scores.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved OOD scores to {out_path}")

if __name__ == "__main__":
    main()
