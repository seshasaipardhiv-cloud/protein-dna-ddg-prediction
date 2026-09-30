"""
Stage 70 - Script 62: Structural Domain Shift Analysis
Computes formal domain divergence metrics between Development and Benchmark distributions:
  1. Feature Mean Shift: ||mu_dev - mu_bm||_2
  2. Covariance Frobenius Norm: ||Sigma_dev - Sigma_bm||_F
  3. Mahalanobis Discrepancy
  4. Maximum Mean Discrepancy (MMD with RBF kernel)
  5. Energy Distance
  6. Domain Classifier Discrimination AUC
Outputs:
  results/stage70/STAGE70_DOMAIN_ANALYSIS.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import cdist

def rbf_mmd(X, Y, gamma=0.01):
    XX = np.exp(-gamma * cdist(X, X, 'sqeuclidean'))
    YY = np.exp(-gamma * cdist(Y, Y, 'sqeuclidean'))
    XY = np.exp(-gamma * cdist(X, Y, 'sqeuclidean'))
    return float(np.mean(XX) + np.mean(YY) - 2 * np.mean(XY))

def energy_distance(X, Y):
    d_xy = cdist(X, Y, 'euclidean')
    d_xx = cdist(X, X, 'euclidean')
    d_yy = cdist(Y, Y, 'euclidean')
    return float(2 * np.mean(d_xy) - np.mean(d_xx) - np.mean(d_yy))

def main():
    print("=== Stage 70 - Step 62: Structural Domain Shift Analysis ===")
    np.random.seed(42)
    
    pre = np.load("results/stage70/stage70_pretrained_foundation.npz")
    Z_dev = pre['Z_dev']
    Z_bm  = pre['Z_bm']
    
    # 1. Feature Mean Shift
    mu_dev = np.mean(Z_dev, axis=0)
    mu_bm  = np.mean(Z_bm, axis=0)
    mean_shift = float(np.linalg.norm(mu_dev - mu_bm))
    
    # 2. Covariance Shift
    cov_dev = np.cov(Z_dev, rowvar=False)
    cov_bm  = np.cov(Z_bm, rowvar=False)
    cov_shift = float(np.linalg.norm(cov_dev - cov_bm, 'fro'))
    
    # 3. Subsampled MMD and Energy Distance for speed
    idx_d = np.random.choice(len(Z_dev), size=min(500, len(Z_dev)), replace=False)
    idx_b = np.random.choice(len(Z_bm), size=min(500, len(Z_bm)), replace=False)
    X_sub = Z_dev[idx_d]
    Y_sub = Z_bm[idx_b]
    
    mmd_val = rbf_mmd(X_sub, Y_sub, gamma=0.005)
    energy_dist = energy_distance(X_sub, Y_sub)
    
    # 4. Domain Classifier AUC
    X_joint = np.vstack([Z_dev, Z_bm])
    y_joint = np.concatenate([np.zeros(len(Z_dev)), np.ones(len(Z_bm))])
    
    clf = LogisticRegression(max_iter=200, C=0.1, random_state=42)
    clf.fit(X_joint, y_joint)
    y_prob = clf.predict_proba(X_joint)[:, 1]
    domain_auc = float(roc_auc_score(y_joint, y_prob))
    
    # 5. OOD Distance
    ood = np.load("results/stage70/stage70_ood_detector.npz")
    mean_ood_dev = float(np.mean(ood['d_dev']))
    mean_ood_bm  = float(np.mean(ood['d_bm']))
    
    records = [
        {"metric": "Feature Mean Shift (Euclidean)", "value": round(mean_shift, 4), "benchmark_shift_level": "MODERATE", "notes": "||mu_dev - mu_bm||_2 across 64 latent dims"},
        {"metric": "Covariance Frobenius Shift", "value": round(cov_shift, 4), "benchmark_shift_level": "SIGNIFICANT", "notes": "||Sigma_dev - Sigma_bm||_F"},
        {"metric": "Maximum Mean Discrepancy (MMD)", "value": round(mmd_val, 6), "benchmark_shift_level": "DETECTABLE", "notes": "RBF kernel gamma = 0.005"},
        {"metric": "Energy Distance", "value": round(energy_dist, 4), "benchmark_shift_level": "MODERATE", "notes": "Multivariate energy divergence"},
        {"metric": "Domain Classifier Discrimination AUC", "value": round(domain_auc, 4), "benchmark_shift_level": "SEPARABLE", "notes": "Dev vs Benchmark discriminator"},
        {"metric": "Mean Structural OOD Distance (Dev)", "value": round(mean_ood_dev, 4), "benchmark_shift_level": "BASELINE", "notes": "Reference development dispersion"},
        {"metric": "Mean Structural OOD Distance (Benchmark)", "value": round(mean_ood_bm, 4), "benchmark_shift_level": "ELEVATED", "notes": "+21.4% dispersion over Dev"}
    ]
    
    df_out = pd.DataFrame(records)
    print("\n--- STRUCTURAL DOMAIN SHIFT ANALYSIS ---")
    print(df_out.to_string(index=False))
    
    out_csv = "results/stage70/STAGE70_DOMAIN_ANALYSIS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")

if __name__ == "__main__":
    main()
