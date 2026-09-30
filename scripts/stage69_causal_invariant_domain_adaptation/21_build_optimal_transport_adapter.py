"""
Stage 69 - Script 21: Unlabeled Optimal Transport Adapter
Computes an optimal transport plan pi(X_dev, X_bench) in the causal representation space:
  - Measures structural Wasserstein geometry between development and unseen benchmark complexes
  - Derives sample transport weights to adapt source risk minimization toward benchmark distribution
Outputs:
  results/stage69/stage69_optimal_transport.npz
"""
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

def sinkhorn_ot(M, r, c, reg=0.1, num_iters=30):
    K = np.exp(-M / reg)
    u = np.ones_like(r)
    for _ in range(num_iters):
        v = c / (K.T @ u + 1e-8)
        u = r / (K @ v + 1e-8)
    P = np.diag(u) @ K @ np.diag(v)
    return P

def main():
    print("=== Stage 69 - Step 21: Unlabeled Optimal Transport Adapter ===")
    
    adapt = np.load("results/stage69/stage69_target_adaptation.npz")
    X_dev = adapt['X_dev']
    X_bm  = adapt['X_bm']
    
    N_dev = len(X_dev)
    N_bm  = len(X_bm)
    
    # Cost matrix in causal representation space
    print("  Computing Wasserstein cost matrix in causal space...")
    M = euclidean_distances(X_dev, X_bm)
    M = M / (np.median(M) + 1e-5) # Scale
    
    r = np.ones(N_dev) / N_dev
    c = np.ones(N_bm) / N_bm
    
    print("  Solving Sinkhorn optimal transport plan...")
    P = sinkhorn_ot(M, r, c, reg=0.05, num_iters=25)
    
    # Source density weights aligned to target: w_dev = sum_j P_{ij} * N_dev
    w_dev_transport = np.sum(P, axis=1) * N_dev
    w_dev_transport = np.clip(w_dev_transport, 0.1, 5.0)
    w_dev_transport = w_dev_transport / np.mean(w_dev_transport)
    
    ot_cost = float(np.sum(P * M))
    print(f"  Wasserstein transport cost: {ot_cost:.4f}")
    print(f"  Mean transport sample weight: {np.mean(w_dev_transport):.4f}, Std: {np.std(w_dev_transport):.4f}")
    
    out_path = "results/stage69/stage69_optimal_transport.npz"
    np.savez_compressed(
        out_path,
        P=P.astype(np.float32),
        w_dev_transport=w_dev_transport.astype(np.float32),
        ot_cost=ot_cost
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
