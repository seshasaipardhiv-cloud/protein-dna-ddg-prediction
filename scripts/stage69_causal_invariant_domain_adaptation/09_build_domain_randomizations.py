"""
Stage 69 - Script 09: Domain Randomization Generator
Generates synthetic nuisance environment perturbations on the development pool:
  - Coordinate jitter / structural noise
  - Non-interface feature dropout
  - Solvent accessibility perturbation
Forces models to learn representations invariant to synthetic domain shifts:
  f(T_k(X)) approx f(X)
Outputs:
  results/stage69/stage69_domain_randomizations.npz
"""
import numpy as np

def main():
    print("=== Stage 69 - Step 09: Domain Randomization Generator ===")
    np.random.seed(42)
    
    split = np.load("results/stage69/stage69_causal_nuisance_split.npz")
    X_causal_dev = split['X_causal_dev']
    X_nuisance_dev = split['X_nuisance_dev']
    
    N, D_c = X_causal_dev.shape
    _, D_n = X_nuisance_dev.shape
    
    # 1. Perturbation A: Nuisance feature noise (jitter background without touching causal)
    X_nuisance_noisy = X_nuisance_dev + np.random.normal(0, 0.2, size=(N, D_n)).astype(np.float32)
    
    # 2. Perturbation B: Random dropout on background sequence features (20% mask)
    mask = (np.random.rand(N, D_n) > 0.20).astype(np.float32)
    X_nuisance_masked = X_nuisance_dev * mask
    
    # 3. Perturbation C: Global scale perturbation on nuisance features
    scale = np.random.uniform(0.8, 1.2, size=(N, 1)).astype(np.float32)
    X_nuisance_scaled = X_nuisance_dev * scale
    
    out_path = "results/stage69/stage69_domain_randomizations.npz"
    np.savez_compressed(
        out_path,
        X_nuisance_noisy=X_nuisance_noisy,
        X_nuisance_masked=X_nuisance_masked,
        X_nuisance_scaled=X_nuisance_scaled
    )
    print(f"  Generated 3 randomized nuisance environments for domain-robust pretraining.")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
