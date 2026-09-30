"""
Stage 71 - Script 06: Axis C — Low-Rank Expert Correction Geometry
Transforms candidate experts into correction directions relative to Stage 66:
  delta_k = pred_k - pred_stage66
Decomposes Delta using:
  1. Truncated SVD / PCA
  2. Supervised PLS / basis regression
  3. Non-negative / signed basis modes
Learns structural mappings from physical features to basis coordinates.
Outputs:
  results/stage71/STAGE71_LOW_RANK_BASIS.csv
  results/stage71/STAGE71_EXPERT_CORRECTION_MATRIX.csv
  results/stage71/stage71_axis_c_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

def main():
    print("=== Stage 71 - Step 06: Axis C — Low-Rank Correction Geometry ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    K = len(exp_cols)
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    
    Delta = df_oof[exp_cols].values - y_s66[:, None]
    
    # 1. Truncated SVD Basis (Unsupervised Correction Modes)
    n_components = 5
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    Z_svd = svd.fit_transform(Delta)
    basis_svd = svd.components_ # (5, 15)
    
    # 2. Supervised PLS Basis (Error-Aligned Correction Modes)
    pls = PLSRegression(n_components=n_components)
    pls.fit(Delta, e_true)
    Z_pls = pls.transform(Delta)
    basis_pls = pls.x_rotations_.T # (5, 15)
    
    # Save Basis Vectors
    basis_rows = []
    for j in range(n_components):
        row_svd = {"basis_type": "SVD", "component": j + 1, "explained_var_ratio": float(svd.explained_variance_ratio_[j])}
        row_pls = {"basis_type": "Supervised_PLS", "component": j + 1, "explained_var_ratio": float(np.var(Z_pls[:, j]) / np.var(Delta))}
        for k_idx, exp in enumerate(exp_cols):
            row_svd[exp] = float(basis_svd[j, k_idx])
            row_pls[exp] = float(basis_pls[j, k_idx])
        basis_rows.append(row_svd)
        basis_rows.append(row_pls)
        
    df_basis = pd.DataFrame(basis_rows)
    basis_file = "results/stage71/STAGE71_LOW_RANK_BASIS.csv"
    df_basis.to_csv(basis_file, index=False)
    print(f"  Saved low-rank basis: {basis_file}")
    
    # Save Full Correction Matrix
    corr_df = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "y_true": y_true,
        "y_stage66": y_s66,
        "e_true": e_true
    })
    for k_idx, exp in enumerate(exp_cols):
        corr_df[f"delta_{exp}"] = Delta[:, k_idx]
    for j in range(n_components):
        corr_df[f"z_svd_{j+1}"] = Z_svd[:, j]
        corr_df[f"z_pls_{j+1}"] = Z_pls[:, j]
        
    matrix_file = "results/stage71/STAGE71_EXPERT_CORRECTION_MATRIX.csv"
    corr_df.to_csv(matrix_file, index=False)
    print(f"  Saved expert correction matrix: {matrix_file}")
    
    # Learn structure-only weights to predict the low-rank correction under GroupKFold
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
    pred_c_oof = np.zeros(len(e_true))
    
    for tr_idx, val_idx in gkf.split(X_phys, e_true, groups=groups):
        X_tr = scaler.fit_transform(X_phys[tr_idx])
        X_val = scaler.transform(X_phys[val_idx])
        
        # Target is supervised PLS component 1 projected back to error
        target_tr = Z_pls[tr_idx, 0]
        r = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(X_tr, target_tr)
        pred_z1 = r.predict(X_val)
        
        # Map predicted z1 to correction
        scale_fac = float(np.dot(Z_pls[tr_idx, 0], e_true[tr_idx]) / (np.dot(Z_pls[tr_idx, 0], Z_pls[tr_idx, 0]) + 1e-8))
        pred_c_oof[val_idx] = pred_z1 * scale_fac
        
    sse_base = float(np.sum(e_true**2))
    corr_val = float(np.corrcoef(e_true, pred_c_oof)[0, 1])
    sse_lowrank = float(np.sum((e_true - 0.5 * pred_c_oof)**2))
    
    metrics = {
        "n_basis_components": n_components,
        "svd_cumulative_variance_top5": float(np.sum(svd.explained_variance_ratio_)),
        "structure_to_lowrank_correlation": corr_val,
        "delta_sse_vs_s66": sse_lowrank - sse_base
    }
    
    metric_file = "results/stage71/stage71_axis_c_metrics.json"
    with open(metric_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Top 5 SVD cumulative explained variance: {metrics['svd_cumulative_variance_top5']*100:.2f}%")
    print(f"  Structure-to-basis correlation: {corr_val:+.4f}")
    print(f"  Saved Axis C metrics: {metric_file}")

if __name__ == "__main__":
    main()
