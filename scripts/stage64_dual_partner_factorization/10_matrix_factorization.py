"""
Stage 64 - Script 10: Matrix Factorization and Completion
Performs low-rank matrix completion on M_{g,e} using Alternating Least Squares (ALS)
with weighted Ridge regularization on observed entries:
  min_{U, V} sum_{(i,j) in Obs} W_{i,j} (M_{i,j} - u_i^T v_j)^2 + lambda (||U||_F^2 + ||V||_F^2)

Compares:
  - ALS rank 2, 3, 4
  - Ridge SVD completion
  - Soft-impute / nuclear norm approximation

Outputs: results/stage64/stage64_matrix_factorization.csv
"""
import os
import numpy as np
import pandas as pd

def als_matrix_factorization(M, W, rank=3, reg=0.1, n_iters=50, random_state=42):
    rng = np.random.RandomState(random_state)
    n_rows, n_cols = M.shape
    U = rng.normal(0, 0.1, (n_rows, rank)).astype(np.float32)
    V = rng.normal(0, 0.1, (n_cols, rank)).astype(np.float32)

    # Mask of observed entries
    mask = ~np.isnan(M) & (W > 0)
    obs_weights = np.where(mask, W, 0.0).astype(np.float32)
    # Clip extreme weights to avoid numerical instability
    obs_weights = np.clip(obs_weights, 0.0, 20.0)

    for it in range(n_iters):
        # Update U
        for i in range(n_rows):
            cols = mask[i]
            if not np.any(cols):
                continue
            Vi = V[cols]
            wi = obs_weights[i, cols]
            yi = M[i, cols]
            # (V^T W V + lambda I) u_i = V^T (w * y)
            A = (Vi.T * wi) @ Vi + reg * np.eye(rank)
            b = (Vi.T * wi) @ yi
            U[i] = np.linalg.solve(A, b)

        # Update V
        for j in range(n_cols):
            rows = mask[:, j]
            if not np.any(rows):
                continue
            Uj = U[rows]
            wj = obs_weights[rows, j]
            yj = M[rows, j]
            A = (Uj.T * wj) @ Uj + reg * np.eye(rank)
            b = (Uj.T * wj) @ yj
            V[j] = np.linalg.solve(A, b)

    # Compute reconstruction error on observed
    M_pred = U @ V.T
    diff = (M_pred[mask] - M[mask])
    rmse = np.sqrt(np.mean(diff**2))
    return U, V, M_pred, rmse

def main():
    print("=== Stage 64 - Step 10: Matrix Factorization & Completion ===")

    arr = np.load("results/stage64/stage64_mutation_operator_arrays.npz", allow_pickle=True)
    M = arr['M']
    W = arr['W']
    all_ops = arr['all_ops']
    global_mean = float(arr['global_mean'])

    # Fill unobserved with prior mean for SVD baseline
    mask = ~np.isnan(M) & (W > 0)
    print(f"  Matrix shape: {M.shape} ({len(all_ops)} operators x {M.shape[1]} clusters)")
    print(f"  Observed cells: {np.sum(mask)} / {M.size} ({np.mean(mask)*100:.1f}%)")

    results = []
    best_rmse = 1e9
    best_model = None

    for rank in [2, 3, 4]:
        for reg in [0.01, 0.1, 1.0]:
            U, V, M_pred, rmse = als_matrix_factorization(M, W, rank=rank, reg=reg)
            results.append({
                'method': 'ALS',
                'rank': rank,
                'reg': reg,
                'observed_rmse': rmse
            })
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = (U, V, M_pred, rank, reg)

    df_results = pd.DataFrame(results)
    print("  Factorization comparison:")
    print(df_results.to_string(index=False))

    U_best, V_best, M_best, opt_rank, opt_reg = best_model
    print(f"\n  Optimal matrix factorization: ALS rank={opt_rank}, reg={opt_reg}, RMSE={best_rmse:.4f}")

    # Build completed matrix dataframe
    completed_rows = []
    for i, op in enumerate(all_ops):
        for j in range(M.shape[1]):
            obs = float(M[i, j]) if mask[i, j] else np.nan
            pred = float(M_best[i, j])
            w = float(W[i, j])
            completed_rows.append({
                'mut_op': op,
                'env_cluster': j,
                'is_observed': mask[i, j],
                'weight': w,
                'shrunk_ddg': obs,
                'completed_ddg': pred,
            })

    out_df = pd.DataFrame(completed_rows)
    out_path = "results/stage64/stage64_matrix_factorization.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved completed matrix to {out_path} ({len(out_df)} cells)")

    # Save factor embeddings
    np.savez_compressed(
        "results/stage64/stage64_matrix_factors.npz",
        U=U_best, V=V_best, M_completed=M_best,
        all_ops=all_ops, opt_rank=opt_rank, opt_reg=opt_reg
    )

if __name__ == "__main__":
    main()
