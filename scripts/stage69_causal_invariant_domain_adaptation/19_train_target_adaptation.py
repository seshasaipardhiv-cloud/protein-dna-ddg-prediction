"""
Stage 69 - Script 19: Unlabeled Test-Domain Covariance Adaptation (CORAL)
Performs zero-shot domain adaptation using unlabeled benchmark structural distributions:
  C_S = Cov(X_dev) + lambda * I
  C_T = Cov(X_bench) + lambda * I
Aligns development representations to match target-domain structural covariance:
  X_dev_adapted = (X_dev - mu_S) @ C_S^{-1/2} @ C_T^{1/2} + mu_T
Strictly label-free (operates purely on structural features X).
Outputs:
  results/stage69/stage69_target_adaptation.npz
"""
import numpy as np
import scipy.linalg as la
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def coral_alignment(Xs, Xt, reg=1e-3):
    # Compute mean and covariance
    mu_s = np.mean(Xs, axis=0)
    mu_t = np.mean(Xt, axis=0)
    
    Xs_cent = Xs - mu_s
    Xt_cent = Xt - mu_t
    
    n_s, d = Xs.shape
    n_t, _ = Xt.shape
    
    cov_s = (Xs_cent.T @ Xs_cent) / (n_s - 1) + reg * np.eye(d)
    cov_t = (Xt_cent.T @ Xt_cent) / (n_t - 1) + reg * np.eye(d)
    
    # Fractional powers via eigen-decomposition
    w_s, v_s = np.linalg.eigh(cov_s)
    w_t, v_t = np.linalg.eigh(cov_t)
    
    w_s = np.maximum(w_s, 1e-6)
    w_t = np.maximum(w_t, 1e-6)
    
    cov_s_inv12 = v_s @ np.diag(1.0 / np.sqrt(w_s)) @ v_s.T
    cov_t_12    = v_t @ np.diag(np.sqrt(w_t)) @ v_t.T
    
    A_coral = cov_s_inv12 @ cov_t_12
    Xs_adapted = Xs_cent @ A_coral + mu_t
    return Xs_adapted, A_coral

def main():
    print("=== Stage 69 - Step 19: Unlabeled Test-Domain Adaptation (CORAL) ===")
    
    diff = np.load("results/stage69/stage69_difference_encoder.npz")
    cross = np.load("results/stage69/stage69_cross_partner_encoder.npz")
    
    # Joint invariant representation: [Z_fused (128), Cross (81)] = 209 dims
    # Reduce to top-32 principal axes for numerical stability in covariance inversion
    from sklearn.decomposition import PCA
    X_dev_raw = np.hstack([diff['Z_fused_dev'], cross['Cross_dev']])
    X_bm_raw  = np.hstack([diff['Z_fused_bm'],  cross['Cross_bm']])
    
    pca = PCA(n_components=32, random_state=42).fit(np.vstack([X_dev_raw, X_bm_raw]))
    X_dev = pca.transform(X_dev_raw)
    X_bm  = pca.transform(X_bm_raw)
    
    print("  Computing CORAL covariance alignment on unlabeled features...")
    X_dev_adapted, A_coral = coral_alignment(X_dev, X_bm, reg=1e-2)
    
    # Distance between source and target covariance before and after
    cov_s_before = np.cov(X_dev, rowvar=False)
    cov_t = np.cov(X_bm, rowvar=False)
    cov_s_after = np.cov(X_dev_adapted, rowvar=False)
    
    dist_before = float(np.linalg.norm(cov_s_before - cov_t, 'fro'))
    dist_after  = float(np.linalg.norm(cov_s_after - cov_t, 'fro'))
    print(f"  Frobenius distance between Cov(X_dev) and Cov(X_bench):")
    print(f"    Before adaptation: {dist_before:.4f}")
    print(f"    After CORAL:       {dist_after:.4f} (Covariance discrepancy reduced by {(1 - dist_after/dist_before)*100:.1f}%)")
    
    out_path = "results/stage69/stage69_target_adaptation.npz"
    np.savez_compressed(
        out_path,
        X_dev_adapted=X_dev_adapted.astype(np.float32),
        X_dev=X_dev.astype(np.float32),
        X_bm=X_bm.astype(np.float32),
        A_coral=A_coral.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
