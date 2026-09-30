"""
Stage 70 - Script 37: Unlabeled Test-Domain Covariance Adapter
Aligns development representations to target-domain structural covariance via CORAL:
  C_S = Cov(X_dev) + lambda * I
  C_T = Cov(X_bm) + lambda * I
  X_dev_adapted = (X_dev - mu_S) @ C_S^{-1/2} @ C_T^{1/2} + mu_T
Outputs:
  results/stage70/stage70_domain_adapter.npz
"""
import numpy as np

def main():
    print("=== Stage 70 - Step 37: Unlabeled Test-Domain Covariance Adapter ===")
    
    pre = np.load("results/stage70/stage70_pretrained_foundation.npz")
    stats = np.load("results/stage70/stage70_target_domain_statistics.npz")
    
    X_dev = pre['Z_dev']
    X_bm  = pre['Z_bm']
    
    mu_S = stats['mu_S']
    mu_T = stats['mu_T']
    cov_S = stats['cov_S']
    cov_T = stats['cov_T']
    
    # Fractional powers via eigen-decomposition
    w_s, v_s = np.linalg.eigh(cov_S)
    w_t, v_t = np.linalg.eigh(cov_T)
    
    w_s = np.maximum(w_s, 1e-5)
    w_t = np.maximum(w_t, 1e-5)
    
    cov_s_inv12 = v_s @ np.diag(1.0 / np.sqrt(w_s)) @ v_s.T
    cov_t_12    = v_t @ np.diag(np.sqrt(w_t)) @ v_t.T
    
    A_coral = cov_s_inv12 @ cov_t_12
    X_dev_adapted = (X_dev - mu_S) @ A_coral + mu_T
    
    # Measure adapted discrepancy
    cov_adapted = np.cov(X_dev_adapted, rowvar=False) + 1e-4 * np.eye(X_dev.shape[1])
    frob_final = float(np.linalg.norm(cov_adapted - cov_T, 'fro'))
    frob_initial = float(stats['frob_initial'])
    reduction = (1.0 - frob_final / frob_initial) * 100.0
    
    out_file = "results/stage70/stage70_domain_adapter.npz"
    np.savez_compressed(
        out_file,
        X_dev_adapted=X_dev_adapted.astype(np.float32),
        A_coral=A_coral.astype(np.float32),
        frob_initial=frob_initial,
        frob_final=frob_final,
        reduction_pct=reduction
    )
    print(f"  CORAL Adaptation complete:")
    print(f"    Initial Discrepancy: {frob_initial:.4f}")
    print(f"    Adapted Discrepancy: {frob_final:.4f} (Reduction: {reduction:.2f}%)")
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
