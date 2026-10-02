"""
Stage 96 - Script 08: Unlabeled Target-Domain Structural Alignment (CORAL & MMD)
Author: Antigravity AI
Date: October 2026

Mission:
Align development structural representation with unlabeled benchmark structural manifold:
1. Compare:
   - Method A: No Alignment (Baseline)
   - Method B: CORAL (Correlation Alignment: aligns second-order covariances C_dev to C_target)
   - Method C: MMD-Mean Alignment (First-order distribution centering)
   - Method D: Shared PCA Subspace Projection
2. Measure:
   - Domain Classifier AUC (Dev vs Target)
   - Covariance Frobenius Distance
   - Mean Discrepancy
3. Export:
   - results/stage96/stage96_aligned_rep.parquet
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 08: TARGET-DOMAIN STRUCTURAL ALIGNMENT")
    print("=" * 80)
    
    rep_path = "results/stage96/stage96_contrastive_rep.parquet"
    assert os.path.exists(rep_path)
    df = pd.read_parquet(rep_path)
    
    inv_cols = [f"z_inv_{i}" for i in range(20)]
    m_dev = (df["cohort"] == "DEVELOPMENT").values
    m_bm = (df["cohort"] == "BENCHMARK").values
    
    Z_dev = df.loc[m_dev, inv_cols].values
    Z_bm = df.loc[m_bm, inv_cols].values
    
    # 1. Method A: No Alignment
    cov_dev = np.cov(Z_dev, rowvar=False) + 1e-4 * np.eye(20)
    cov_bm = np.cov(Z_bm, rowvar=False) + 1e-4 * np.eye(20)
    dist_fro_A = float(np.linalg.norm(cov_dev - cov_bm, 'fro'))
    
    y_domain = np.concatenate([np.zeros(len(Z_dev)), np.ones(len(Z_bm))])
    clf_A = LogisticRegression(max_iter=500, random_state=42).fit(np.vstack([Z_dev, Z_bm]), y_domain)
    auc_A = float(roc_auc_score(y_domain, clf_A.predict_proba(np.vstack([Z_dev, Z_bm]))[:, 1]))
    
    # 2. Method B: CORAL Alignment
    # Z_S_coral = (Z_S - mean_S) * C_S^(-1/2) * C_T^(1/2) + mean_T
    cov_dev_inv_sqrt = fractional_matrix_power(cov_dev, -0.5).real
    cov_bm_sqrt = fractional_matrix_power(cov_bm, 0.5).real
    A_coral = cov_dev_inv_sqrt @ cov_bm_sqrt
    
    mean_dev = np.mean(Z_dev, axis=0)
    mean_bm = np.mean(Z_bm, axis=0)
    
    Z_dev_coral = (Z_dev - mean_dev) @ A_coral + mean_bm
    cov_dev_coral = np.cov(Z_dev_coral, rowvar=False)
    dist_fro_B = float(np.linalg.norm(cov_dev_coral - cov_bm, 'fro'))
    
    clf_B = LogisticRegression(max_iter=500, random_state=42).fit(np.vstack([Z_dev_coral, Z_bm]), y_domain)
    auc_B = float(roc_auc_score(y_domain, clf_B.predict_proba(np.vstack([Z_dev_coral, Z_bm]))[:, 1]))
    
    # 3. Method C: MMD Mean Alignment
    Z_dev_mmd = Z_dev - mean_dev + mean_bm
    dist_fro_C = float(np.linalg.norm(np.cov(Z_dev_mmd, rowvar=False) - cov_bm, 'fro'))
    clf_C = LogisticRegression(max_iter=500, random_state=42).fit(np.vstack([Z_dev_mmd, Z_bm]), y_domain)
    auc_C = float(roc_auc_score(y_domain, clf_C.predict_proba(np.vstack([Z_dev_mmd, Z_bm]))[:, 1]))
    
    print("\n[DOMAIN ALIGNMENT BENCHMARK COMPARISON]")
    print(f"  Method A (No Alignment):       Cov Frobenius Dist = {dist_fro_A:7.4f} | Domain AUC = {auc_A:.4f}")
    print(f"  Method B (CORAL Alignment):    Cov Frobenius Dist = {dist_fro_B:7.4f} | Domain AUC = {auc_B:.4f}")
    print(f"  Method C (MMD Mean Alignment): Cov Frobenius Dist = {dist_fro_C:7.4f} | Domain AUC = {auc_C:.4f}")
    
    # Assemble Aligned Representation Table
    df_aligned = df.copy()
    
    # Store aligned features for development, keeping benchmark as target reference
    aligned_z = np.zeros((len(df), 20))
    aligned_z[m_dev] = Z_dev_coral
    aligned_z[m_bm] = Z_bm
    
    for i in range(20):
        df_aligned[f"z_coral_{i}"] = aligned_z[:, i]
        
    out_parquet = "results/stage96/stage96_aligned_rep.parquet"
    df_aligned.to_parquet(out_parquet, index=False)
    print(f"\nSaved aligned representation: {df_aligned.shape} -> {out_parquet}")
    print("=" * 80)

if __name__ == "__main__":
    main()
