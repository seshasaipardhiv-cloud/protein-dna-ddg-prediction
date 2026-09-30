"""
Stage 72 - Script 10: Advantage-Distilled Low-Rank Expert Field
Converts candidate expert differences delta_k = pred_k - Stage66 into a continuous
5-dimensional latent correction field:
  z_i = Delta_i @ B.T
Learns structural mappings from physical and operator features to z_i,
yielding a continuous low-rank correction field c_i = B @ z_i.
Outputs:
  results/stage72/STAGE72_EXPERT_LATENT_FIELD.csv
  results/stage72/stage72_expert_field_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 72 - Step 10: Advantage-Distilled Expert Field ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    K = len(exp_cols)
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    
    Delta = df_oof[exp_cols].values - y_s66[:, None]
    
    # 1. 5-Component Truncated SVD Basis
    svd = TruncatedSVD(n_components=5, random_state=42)
    Z_true = svd.fit_transform(Delta) # (1180, 5)
    B = svd.components_ # (5, 15)
    
    # Structural features to predict Z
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
    Z_pred_oof = np.zeros_like(Z_true)
    
    print("  Mapping physical structures to latent correction coordinates Z...")
    for tr_idx, val_idx in gkf.split(X_phys, e_true, groups=groups):
        X_tr = scaler.fit_transform(X_phys[tr_idx])
        X_val = scaler.transform(X_phys[val_idx])
        
        r = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(X_tr, Z_true[tr_idx])
        Z_pred_oof[val_idx] = r.predict(X_val)
        
    # Continuous reconstructed field: Delta_hat = Z_pred @ B
    Delta_hat = Z_pred_oof @ B # (1180, 15)
    
    # Consensus direction from reconstructed field
    c_field = np.mean(Delta_hat, axis=1)
    
    corr_field = float(np.corrcoef(e_true, c_field)[0, 1])
    sse_base = float(np.sum(e_true**2))
    sse_field = float(np.sum((e_true - np.clip(0.5 * c_field, -0.3, 0.3))**2))
    d_sse_field = sse_field - sse_base
    
    print(f"  Latent Field Correlation with Error: {corr_field:+.4f} | dSSE: {d_sse_field:+.2f}")
    
    df_field = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "residual_e": e_true,
        "z_pred_1": Z_pred_oof[:, 0],
        "z_pred_2": Z_pred_oof[:, 1],
        "z_pred_3": Z_pred_oof[:, 2],
        "z_pred_4": Z_pred_oof[:, 3],
        "z_pred_5": Z_pred_oof[:, 4],
        "continuous_field_correction": c_field
    })
    
    out_file = "results/stage72/STAGE72_EXPERT_LATENT_FIELD.csv"
    df_field.to_csv(out_file, index=False)
    print(f"  Saved latent expert field: {out_file}")
    
    metrics = {
        "n_basis_components": 5,
        "explained_variance_ratio": list(map(float, svd.explained_variance_ratio_)),
        "field_correlation": corr_field,
        "delta_sse": d_sse_field
    }
    with open("results/stage72/stage72_expert_field_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
