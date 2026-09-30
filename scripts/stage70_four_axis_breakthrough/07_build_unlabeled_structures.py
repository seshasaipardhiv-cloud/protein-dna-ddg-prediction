"""
Stage 70 - Script 07: Unlabeled Structural Pool Assembly
Aggregates label-free structural feature pools from all available PDB complexes:
  - Development complex structures
  - Unlabeled benchmark structures
  - Computes global structural invariants and interface statistics
Outputs:
  results/stage70/stage70_unlabeled_structures.npz
"""
import numpy as np

def main():
    print("=== Stage 70 - Step 07: Unlabeled Structural Pool Assembly ===")
    
    found = np.load("results/stage70/stage70_multiview_foundation.npz")
    X_dev = found['X_found_dev']
    X_bm  = found['X_found_bm']
    
    # Combined unlabeled pool: (N_dev + N_bm, D) = (1180 + 976, 611) = 2156 structures
    X_unlabeled = np.vstack([X_dev, X_bm])
    
    # Compute self-supervised masking targets (e.g. masked feature reconstruction)
    mu_unlabeled = np.mean(X_unlabeled, axis=0)
    std_unlabeled = np.std(X_unlabeled, axis=0) + 1e-4
    
    X_norm = (X_unlabeled - mu_unlabeled) / std_unlabeled
    
    out_file = "results/stage70/stage70_unlabeled_structures.npz"
    np.savez_compressed(
        out_file,
        X_unlabeled=X_unlabeled.astype(np.float32),
        X_norm=X_norm.astype(np.float32),
        mu=mu_unlabeled.astype(np.float32),
        std=std_unlabeled.astype(np.float32),
        n_dev=len(X_dev),
        n_bm=len(X_bm)
    )
    print(f"  Unlabeled structural pool assembled: {X_unlabeled.shape} samples.")
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
