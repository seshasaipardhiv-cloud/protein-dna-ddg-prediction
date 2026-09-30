"""
Stage 70 - Script 36: Target Domain Structural Moment Estimation
Extracts unlabeled moment statistics across the 93 unseen benchmark complexes:
  - Mean vector mu_T, Covariance matrix Sigma_T, feature quantiles
  - Strictly label-free (operates purely on structural representations X)
Outputs:
  results/stage70/stage70_target_domain_statistics.npz
"""
import numpy as np

def main():
    print("=== Stage 70 - Step 36: Target Domain Structural Moment Estimation ===")
    
    pre = np.load("results/stage70/stage70_pretrained_foundation.npz")
    X_dev = pre['Z_dev']
    X_bm  = pre['Z_bm']
    
    mu_S = np.mean(X_dev, axis=0)
    mu_T = np.mean(X_bm, axis=0)
    
    cov_S = np.cov(X_dev, rowvar=False) + 1e-4 * np.eye(X_dev.shape[1])
    cov_T = np.cov(X_bm, rowvar=False) + 1e-4 * np.eye(X_bm.shape[1])
    
    # Covariance discrepancy before adaptation (Frobenius norm)
    frob_initial = float(np.linalg.norm(cov_S - cov_T, 'fro'))
    
    out_file = "results/stage70/stage70_target_domain_statistics.npz"
    np.savez_compressed(
        out_file,
        mu_S=mu_S.astype(np.float32),
        mu_T=mu_T.astype(np.float32),
        cov_S=cov_S.astype(np.float32),
        cov_T=cov_T.astype(np.float32),
        frob_initial=frob_initial
    )
    print(f"  Target statistics computed:")
    print(f"    Initial Covariance Discrepancy ||Cov_S - Cov_T||_F: {frob_initial:.4f}")
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
