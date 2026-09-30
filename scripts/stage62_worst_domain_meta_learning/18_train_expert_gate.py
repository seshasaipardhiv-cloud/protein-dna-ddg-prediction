"""
Stage 62 - Script 18: Train Expert Gate
Trains worst-domain uncertainty-aware expert gating:
uses expert disagreement sigma_experts and cross-domain stability to weight experts
and modulate correction confidence without raw averaging.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 62 - Step 18: Train Expert Gate ===")
    
    oof_experts_df = pd.read_csv("results/stage62/stage62_oof_experts.csv")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    
    # Load additional expert predictions
    irm_preds = np.load("results/stage62/irm_best_oof_preds.npy")
    groupdro_preds = np.load("results/stage62/groupdro_best_oof_preds.npy")
    meta_preds = np.load("results/stage62/meta_best_oof_preds.npy")
    inv_npz = np.load("results/stage62/stage62_invariant_embeddings.npz")
    inv_preds = inv_npz['oof_preds']
    
    # 8 ERM experts + 4 robust domain experts = 12 total experts
    expert_names = ['expA_chem', 'expB_struct', 'expC_mut', 'expD_interact', 
                    'expE_source', 'expF_backgrd', 'expG_relat', 'expH_lowdim']
    expert_matrix = np.column_stack([oof_experts_df[col].values for col in expert_names] + 
                                    [irm_preds, groupdro_preds, meta_preds, inv_preds])
    all_names = expert_names + ['exp_IRM', 'exp_GroupDRO', 'exp_Meta', 'exp_Invariant']
    K = expert_matrix.shape[1]
    N = expert_matrix.shape[0]
    
    # 1. Expert disagreement sigma_experts
    mean_preds = np.mean(expert_matrix, axis=1)
    sigma_experts = np.std(expert_matrix, axis=1)
    
    # 2. Directional consensus: fraction agreeing with mean sign
    signs = np.sign(expert_matrix)
    mean_sign = np.sign(mean_preds)
    consensus = np.mean(signs == mean_sign[:, None], axis=1)
    
    # 3. Trust-weighted expert gate
    # Compute inverse-variance weighting for each expert based on its domain stability
    domain_vars = []
    domains = domains_df['domain_kmeans_64'].values
    for k in range(K):
        d_mses = []
        for d in np.unique(domains):
            mask = (domains == d)
            if np.sum(mask) >= 3:
                d_mses.append(np.mean((targets_df['e_59'].values[mask] - expert_matrix[mask, k]) ** 2))
        domain_vars.append(np.var(d_mses))
        
    inv_d_var = 1.0 / (np.array(domain_vars) + 1e-4)
    base_weights = inv_d_var / np.sum(inv_d_var)
    
    # Instance-level gating: downweight outlier experts per mutation
    gated_preds = np.zeros(N)
    expert_weights = np.zeros((N, K))
    for i in range(N):
        p_i = expert_matrix[i]
        diff = (p_i - mean_preds[i]) ** 2
        w_i = base_weights * np.exp(-0.5 * diff / (sigma_experts[i] ** 2 + 1e-4))
        w_i = w_i / (np.sum(w_i) + 1e-8)
        expert_weights[i] = w_i
        # Gated prediction with disagreement attenuation
        attenuation = np.exp(-sigma_experts[i] / 0.5) * (consensus[i] ** 2)
        gated_preds[i] = np.sum(w_i * p_i) * attenuation
        
    y_res = targets_df['e_59'].values
    corr = np.corrcoef(gated_preds, y_res)[0, 1]
    rmse = np.sqrt(np.mean((gated_preds - y_res) ** 2))
    print(f"Gated expert prediction correlation with e_59: {corr:.4f}, RMSE: {rmse:.4f}")
    print(f"  Mean sigma_experts: {np.mean(sigma_experts):.4f}, Max: {np.max(sigma_experts):.4f}")
    print(f"  Mean directional consensus: {np.mean(consensus):.4f}")
    
    # Save expert gate table
    out_df = pd.DataFrame({
        'mutation_id': np.arange(N),
        'complex_id': targets_df['complex_id'].values,
        'fold': targets_df['fold'].values,
        'e_59': y_res,
        'mean_pred': mean_preds,
        'sigma_experts': sigma_experts,
        'consensus': consensus,
        'gated_pred': gated_preds
    })
    for idx_k, name in enumerate(all_names):
        out_df[f'weight_{name}'] = expert_weights[:, idx_k]
        
    out_path = "results/stage62/stage62_expert_gate.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved expert gate records to {out_path} ({out_df.shape})")
    
    np.save("results/stage62/gated_expert_oof_preds.npy", gated_preds)

if __name__ == "__main__":
    main()
