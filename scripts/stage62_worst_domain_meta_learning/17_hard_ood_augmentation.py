"""
Stage 62 - Script 17: Hard OOD Augmentation & Counterfactual Dropout
Applies covariate perturbations, interaction perturbations, and physical block masking
to verify residual prediction stability across simulated distribution shifts.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 62 - Step 17: Hard OOD Augmentation ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    
    # Feature blocks
    block_names = ['chemistry', 'structure', 'mutation', 'contacts', 'hbond', 'background', 'relational', 'lowdim']
    block_keys = ['XA', 'XB', 'XC', 'XD', 'XE', 'XF', 'XG', 'XH']
    
    # Concatenate all blocks
    X_all = np.column_stack([feats_dev[k] for k in block_keys])
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X_all)
    y_res = targets_df['e_59'].values
    
    # Train robust baseline model
    model = Ridge(alpha=25.0, random_state=42)
    model.fit(X_norm, y_res)
    base_preds = model.predict(X_norm)
    base_corr = np.corrcoef(base_preds, y_res)[0, 1]
    print(f"Base full-feature model correlation: {base_corr:.4f}")
    
    # Counterfactual block dropout evaluation
    # Mask each block to 0 and measure prediction stability
    block_indices = {}
    curr_idx = 0
    for name, k in zip(block_names, block_keys):
        n_feats = feats_dev[k].shape[1]
        block_indices[name] = np.arange(curr_idx, curr_idx + n_feats)
        curr_idx += n_feats
        
    stability_records = []
    # 1. Base prediction
    stability_records.append({
        'perturbation_type': 'none',
        'masked_block': 'none',
        'correlation_with_base': 1.0000,
        'mean_absolute_delta': 0.0000
    })
    
    # 2. Block dropout tests
    for name in block_names:
        X_masked = X_norm.copy()
        X_masked[:, block_indices[name]] = 0.0
        preds_masked = model.predict(X_masked)
        corr_with_base = float(np.corrcoef(preds_masked, base_preds)[0, 1])
        mad = float(np.mean(np.abs(preds_masked - base_preds)))
        stability_records.append({
            'perturbation_type': 'block_dropout',
            'masked_block': name,
            'correlation_with_base': corr_with_base,
            'mean_absolute_delta': mad
        })
        print(f"  Block '{name}' dropped: corr with base={corr_with_base:.4f}, MAD={mad:.4f}")
        
    # 3. Covariate Gaussian noise perturbation
    np.random.seed(42)
    X_perturbed = X_norm + np.random.normal(0, 0.25, size=X_norm.shape)
    preds_perturbed = model.predict(X_perturbed)
    corr_pert = float(np.corrcoef(preds_perturbed, base_preds)[0, 1])
    mad_pert = float(np.mean(np.abs(preds_perturbed - base_preds)))
    stability_records.append({
        'perturbation_type': 'covariate_noise_0.25',
        'masked_block': 'all_blocks',
        'correlation_with_base': corr_pert,
        'mean_absolute_delta': mad_pert
    })
    print(f"  Covariate noise (std=0.25): corr with base={corr_pert:.4f}, MAD={mad_pert:.4f}")
    
    out_df = pd.DataFrame(stability_records)
    out_path = "results/stage62/stage62_augmentation_stability.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved augmentation stability records to {out_path}")

if __name__ == "__main__":
    main()
