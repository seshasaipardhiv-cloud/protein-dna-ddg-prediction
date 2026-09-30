"""
Stage 73 - Script 08: Joint Expert-Disagreement Copula & Latent Correction Field
Analyzes candidate expert difference vectors delta_k = expert_k - Stage66:
  1. Computes covariance and rank-correlation copula dependency matrix
  2. Extracts common latent correction signal z_expert via leading eigen-basis
  3. Maps structural energy field features to z_expert under complete-complex GroupKFold
Outputs:
  results/stage73/STAGE73_EXPERT_COPULA.csv
  results/stage73/STAGE73_LATENT_CORRECTION.csv
  results/stage73/stage73_expert_copula_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 73 - Step 08: Expert Copula & Latent Correction Field ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    K = len(exp_cols)
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    N = len(y_true)
    
    # Delta matrix (N, K)
    Delta = df_oof[exp_cols].values - y_s66[:, None]
    
    # 1. Copula Dependency Structure: Spearman rank correlation matrix
    rank_corr_matrix, _ = spearmanr(Delta)
    cov_matrix = np.cov(Delta, rowvar=False)
    
    # 2. Leading principal component: common correction signal z_expert
    svd = TruncatedSVD(n_components=3, random_state=42)
    Z_lat = svd.fit_transform(Delta) # (N, 3)
    z_expert_true = Z_lat[:, 0]
    
    disagreement_std = np.std(Delta, axis=1)
    signed_consensus = np.mean(np.sign(Delta), axis=1)
    
    # Save copula correlation structure
    df_copula = pd.DataFrame(rank_corr_matrix, index=exp_cols, columns=exp_cols)
    out_copula = "results/stage73/STAGE73_EXPERT_COPULA.csv"
    df_copula.to_csv(out_copula)
    print(f"  Saved expert copula matrix: {out_copula}")
    
    # 3. Predict z_expert from physical features under GroupKFold
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys = df_dev[phys_features].values
    
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    z_expert_pred_oof = np.zeros(N)
    
    print("  Mapping physical structures to latent expert coordinate z_expert...")
    for tr_idx, val_idx in gkf.split(X_phys, z_expert_true, groups=groups):
        X_tr = scaler.fit_transform(X_phys[tr_idx])
        X_val = scaler.transform(X_phys[val_idx])
        
        r = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(X_tr, z_expert_true[tr_idx])
        z_expert_pred_oof[val_idx] = r.predict(X_val)
        
    corr_z = float(np.corrcoef(z_expert_true, z_expert_pred_oof)[0, 1])
    corr_e_z = float(np.corrcoef(e_true, z_expert_pred_oof)[0, 1])
    
    print(f"  z_expert Prediction OOF Correlation: {corr_z:+.4f}")
    print(f"  z_expert Correlation with e_true:     {corr_e_z:+.4f}")
    
    df_latent = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(N)],
        "complex_id": df_dev['complex_id'],
        "residual_e_true": e_true,
        "z_expert_true": z_expert_true,
        "z_expert_pred": z_expert_pred_oof,
        "disagreement_std": disagreement_std,
        "signed_consensus": signed_consensus
    })
    
    out_latent = "results/stage73/STAGE73_LATENT_CORRECTION.csv"
    df_latent.to_csv(out_latent, index=False)
    print(f"  Saved latent correction field: {out_latent}")
    
    metrics = {
        "n_experts": K,
        "mean_pairwise_correlation": float(np.mean(rank_corr_matrix[np.triu_indices(K, k=1)])),
        "leading_singular_value_variance": float(svd.explained_variance_ratio_[0]),
        "z_expert_pred_correlation": corr_z,
        "z_expert_error_correlation": corr_e_z
    }
    with open("results/stage73/stage73_expert_copula_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
