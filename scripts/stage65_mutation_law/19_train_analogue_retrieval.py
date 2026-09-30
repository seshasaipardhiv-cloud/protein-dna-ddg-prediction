"""
Stage 65 - Script 19: Analogue Retrieval Engine (Expert 7)
Retrieves analogous mutations from strictly different PDB complexes based on:
  - Mutation manifold distance
  - Environment latent distance
  - Regime compatibility

Weighted k-nearest neighbor retrieval:
  y_hat_retrieval = sum_j w_j y_j
Enforces strict complex exclusion: never retrieves from the query complex itself.

Outputs: results/stage65/stage65_expert7_retrieval_oof.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

def main():
    print("=== Stage 65 - Step 19: Analogue Retrieval Engine (Expert 7) ===")

    dev_df   = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    mut_npz  = np.load("results/stage65/stage65_mutation_encoder.npz")
    env_npz  = np.load("results/stage65/stage65_environment_encoder.npz")
    reg_npz  = np.load("results/stage65/stage65_interaction_regimes.npz")

    y_true    = dev_df['y_true'].values
    complexes = dev_df['complex_id'].values
    folds     = dev_df['fold'].values

    # Unified latent space for analogue retrieval
    z_m = mut_npz['z_m_dev']
    e_i = env_npz['e_dev']
    q_i = reg_npz['q_dev']
    X_latent = np.hstack([z_m, e_i, q_i])

    K_NEIGHBORS = 5
    oof_preds = np.zeros(len(y_true), dtype=np.float32)

    unique_folds = sorted(np.unique(folds))
    for f in unique_folds:
        tr_mask = (folds != f)
        va_mask = (folds == f)

        X_tr = X_latent[tr_mask]
        y_tr = y_true[tr_mask]
        cmpx_tr = complexes[tr_mask]

        X_va = X_latent[va_mask]
        cmpx_va = complexes[va_mask]
        va_indices = np.where(va_mask)[0]

        # Compute distances
        dist_mat = cdist(X_va, X_tr, metric='euclidean')

        for i, idx in enumerate(va_indices):
            dists = dist_mat[i].copy()
            # Mask out any candidate from the same PDB complex to enforce cross-complex transfer!
            same_cmpx = (cmpx_tr == cmpx_va[i])
            dists[same_cmpx] = 1e9

            # Nearest K
            top_k_idx = np.argsort(dists)[:K_NEIGHBORS]
            top_k_dists = dists[top_k_idx]
            weights = np.exp(-top_k_dists / (np.median(top_k_dists) + 1e-5))
            weights /= np.sum(weights)

            oof_preds[idx] = np.sum(weights * y_tr[top_k_idx])

    sse = float(np.sum((y_true - oof_preds)**2))
    r_corr = float(np.corrcoef(y_true, oof_preds)[0, 1])

    print(f"  Expert 7 (Analogue Retrieval) OOF SSE: {sse:.4f}, Pearson r: {r_corr:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'].values,
        'complex_id': dev_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_pred_exp7': oof_preds,
        'e_exp7': y_true - oof_preds
    })

    out_path = "results/stage65/stage65_expert7_retrieval_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 7 OOF predictions to {out_path}")

if __name__ == "__main__":
    main()
