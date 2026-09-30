"""
Stage 70 - Script 32: Bayesian Uncertainty Decomposition
Estimates aleatoric, epistemic, and domain shift variance components:
  sigma^2(x) = sigma^2_epistemic(x) + sigma^2_experimental + sigma^2_domain(x)
Outputs:
  results/stage70/stage70_uncertainty_decomposition.npz
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 32: Bayesian Uncertainty Decomposition ===")
    
    pre = np.load("results/stage70/stage70_pretrained_foundation.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    X_dev = pre['Z_dev']
    X_bm  = pre['Z_bm']
    
    # 1. Experimental noise floor (historical assay repeated variance)
    sigma2_exp = 0.15 # Baseline assay uncertainty (~0.39 kcal/mol std)
    
    # 2. Epistemic uncertainty: local feature density / distance from training centroid
    mu_dev = np.mean(X_dev, axis=0)
    std_dev = np.std(X_dev, axis=0) + 1e-4
    
    dist_dev = np.mean(((X_dev - mu_dev) / std_dev)**2, axis=1)
    dist_bm  = np.mean(((X_bm - mu_dev) / std_dev)**2, axis=1)
    
    sigma2_epistemic_dev = 0.10 * dist_dev
    sigma2_epistemic_bm  = 0.10 * dist_bm
    
    # 3. Domain uncertainty: relative discrepancy
    sigma2_domain_dev = np.zeros_like(dist_dev)
    sigma2_domain_bm  = 0.15 * np.maximum(0.0, dist_bm - np.median(dist_dev))
    
    total_var_dev = sigma2_exp + sigma2_epistemic_dev + sigma2_domain_dev
    total_var_bm  = sigma2_exp + sigma2_epistemic_bm  + sigma2_domain_bm
    
    out_file = "results/stage70/stage70_uncertainty_decomposition.npz"
    np.savez_compressed(
        out_file,
        total_var_dev=total_var_dev.astype(np.float32),
        total_var_bm=total_var_bm.astype(np.float32),
        sigma2_epistemic_dev=sigma2_epistemic_dev.astype(np.float32),
        sigma2_epistemic_bm=sigma2_epistemic_bm.astype(np.float32),
        sigma2_domain_bm=sigma2_domain_bm.astype(np.float32),
        sigma2_exp=float(sigma2_exp)
    )
    print(f"  Uncertainty decomposed into epistemic, experimental, and domain components.")
    print(f"  Mean Total Variance: Dev = {np.mean(total_var_dev):.4f} | Benchmark = {np.mean(total_var_bm):.4f}")
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
