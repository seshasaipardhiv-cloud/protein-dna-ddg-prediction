"""
Stage 69 - Script 07: Causal vs Nuisance Representation Factorization
Separates structural features into:
  X_causal:   Local physical transformation, mutation operator, interface physics changes
  X_nuisance: Global complex scale, background sequence density, overall solvent profile
Outputs:
  results/stage69/stage69_causal_nuisance_split.npz
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 69 - Step 07: Causal vs Nuisance Factorization ===")
    
    pairs = np.load("results/stage69/stage69_wt_mut_pairs.npz")
    op = np.load("results/stage69/stage69_mutation_operator.npz")
    mv = np.load("results/stage69/stage69_multiview_representations.npz")
    
    # Causal representation:
    # Mutation operator (36) + Delta_X (154) + Multi-view graph edit (64)
    X_causal_dev = np.hstack([op['Op_dev'], pairs['Delta_X_dev'], mv['V_dev'][:, :32]]).astype(np.float32)
    X_causal_bm  = np.hstack([op['Op_bm'],  pairs['Delta_X_bm'],  mv['V_bm'][:, :32]]).astype(np.float32)
    
    # Nuisance representation:
    # Baseline WT structural state (154) + global multiscale background (32)
    X_nuisance_dev = np.hstack([pairs['X_wt_dev'], mv['V_dev'][:, 32:64]]).astype(np.float32)
    X_nuisance_bm  = np.hstack([pairs['X_wt_bm'],  mv['V_bm'][:, 32:64]]).astype(np.float32)
    
    scaler_c = StandardScaler()
    X_causal_dev_s = scaler_c.fit_transform(X_causal_dev)
    X_causal_bm_s  = scaler_c.transform(X_causal_bm)
    
    scaler_n = StandardScaler()
    X_nuisance_dev_s = scaler_n.fit_transform(X_nuisance_dev)
    X_nuisance_bm_s  = scaler_n.transform(X_nuisance_bm)
    
    out_path = "results/stage69/stage69_causal_nuisance_split.npz"
    np.savez_compressed(
        out_path,
        X_causal_dev=X_causal_dev_s.astype(np.float32),
        X_causal_bm=X_causal_bm_s.astype(np.float32),
        X_nuisance_dev=X_nuisance_dev_s.astype(np.float32),
        X_nuisance_bm=X_nuisance_bm_s.astype(np.float32),
        dim_causal=X_causal_dev.shape[1],
        dim_nuisance=X_nuisance_dev.shape[1]
    )
    print(f"  Factorization complete. Causal dim: {X_causal_dev.shape[1]}, Nuisance dim: {X_nuisance_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
