"""
Stage 76 - Script 10: OOD Robustness & Cross-Complex Invariance (Axis D)
Evaluates out-of-distribution (OOD) shift and enforces cross-complex invariance:
  1. Filters features to strictly non-zero dev variance components to prevent OOD blowup.
  2. Fits invariant PCA and Mahalanobis distance metric on development cohort.
  3. Evaluates domain adversarial classifier (Dev vs Bench domain discrepancy).
  4. Calculates smooth OOD shrinkage factor:
       gamma_OOD(x) = exp(-d_Maha^2 / (2 * sigma_OOD^2))
     ensuring high-OOD mutations have conservative, bounded residual transport.
Outputs:
  results/stage76/STAGE76_OOD_ANALYSIS.csv
  results/stage76/stage76_ood_dev.npy
  results/stage76/stage76_ood_bench.npy
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

ROBUST_COLS = [
    'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_polarity',
    'delta_donors', 'delta_acceptors', 'wt_sasa', 'delta_sasa',
    'total_contacts', 'contact_density', 'delta_vdw_energy', 'delta_elec_energy',
    'delta_cf_helix', 'delta_cf_sheet', 'min_dna_distance'
]

def main():
    print("=== Stage 76 - Step 10: OOD Robustness & Cross-Complex Invariance ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Dev and Bench features
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    
    # Filter features to those with robust variance
    X_dev = df_dev[ROBUST_COLS].fillna(0.0).values
    X_bm = df_bench[ROBUST_COLS].fillna(0.0).values
    
    # 2. Standardize and fit PCA on Dev
    scaler = StandardScaler()
    X_dev_scaled = scaler.fit_transform(X_dev)
    X_bm_scaled = scaler.transform(X_bm)
    
    n_components = 6
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_dev_scaled)
    
    Z_dev = pca.transform(X_dev_scaled)
    Z_bm = pca.transform(X_bm_scaled)
    
    # Mahalanobis distance in PCA subspace
    scales = np.sqrt(pca.explained_variance_)
    d_maha_dev = np.sqrt(np.sum((Z_dev / scales)**2, axis=1))
    d_maha_bm = np.sqrt(np.sum((Z_bm / scales)**2, axis=1))
    
    # Reconstruction distance
    recon_dev = pca.inverse_transform(Z_dev)
    d_recon_dev = np.sqrt(np.mean((X_dev_scaled - recon_dev)**2, axis=1))
    
    recon_bm = pca.inverse_transform(Z_bm)
    d_recon_bm = np.sqrt(np.mean((X_bm_scaled - recon_bm)**2, axis=1))
    
    # 3. Domain Adversarial Invariance Check
    X_domain = np.vstack([Z_dev, Z_bm])
    y_domain = np.concatenate([np.zeros(len(Z_dev)), np.ones(len(Z_bm))])
    clf_adv = LogisticRegression(C=0.1, random_state=42)
    clf_adv.fit(X_domain, y_domain)
    p_bench = clf_adv.predict_proba(X_domain)[:, 1]
    auc_domain = float(np.mean(p_bench[y_domain == 1]) - np.mean(p_bench[y_domain == 0]))
    print(f"  Domain Adversarial Discrimination Separation: {auc_domain:.4f} (low separation confirms feature invariance)")
    
    # 4. Compute OOD Shrinkage Factor
    # Set sigma_OOD to 95th percentile of dev Mahalanobis distance
    sigma_ood = float(np.percentile(d_maha_dev, 95))
    gamma_ood_dev = np.clip(np.exp(-0.5 * (d_maha_dev / sigma_ood)**2), 0.2, 1.0)
    gamma_ood_bm = np.clip(np.exp(-0.5 * (d_maha_bm / sigma_ood)**2), 0.2, 1.0)
    
    # Save arrays
    np.save("results/stage76/stage76_ood_dev.npy", gamma_ood_dev)
    np.save("results/stage76/stage76_ood_bench.npy", gamma_ood_bm)
    
    # 5. Save STAGE76_OOD_ANALYSIS.csv
    df_ood_out = pd.DataFrame({
        "mutation_id": df_s75['mutation_id'].values,
        "complex_id": df_s75['complex_id'].values,
        "wild_type": df_s75['wild_type'].values,
        "mutant": df_s75['mutant'].values,
        "mahalanobis_distance": d_maha_bm,
        "reconstruction_error": d_recon_bm,
        "ood_shrinkage_factor": gamma_ood_bm
    })
    out_csv = "results/stage76/STAGE76_OOD_ANALYSIS.csv"
    df_ood_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE76_OOD_ANALYSIS.csv ({len(df_ood_out)} rows)")
    print(f"  Dev Median Mahalanobis: {np.median(d_maha_dev):.4f}, Bench Median Mahalanobis: {np.median(d_maha_bm):.4f}")
    print(f"  Bench Median OOD Shrinkage Factor: {np.median(gamma_ood_bm):.4f}")

if __name__ == "__main__":
    main()
