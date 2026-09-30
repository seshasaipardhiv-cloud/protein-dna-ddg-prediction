"""
Stage 66 - Script 21: Analogue Retrieval Engine (Expert 9)
Performs strictly leakage-free nearest-neighbour analogue retrieval across external complexes.
Outputs: results/stage66/stage66_expert9_retrieval_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from scipy.stats import pearsonr

def main():
    print("=== Stage 66 - Step 21: Analogue Retrieval Engine (Expert 9) ===")

    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    y = dev_df['y_true'].values
    groups = dev_df['complex_id'].values

    align_npz = np.load("results/stage66/stage66_aligned_representations.npz")
    Z = align_npz['z_univ_dev']

    gkf = GroupKFold(n_splits=5)
    y_pred_oof = np.zeros(len(y))
    K = 5

    for fold, (train_idx, val_idx) in enumerate(gkf.split(Z, y, groups=groups)):
        X_tr, y_tr = Z[train_idx], y[train_idx]
        X_va = Z[val_idx]

        nn = NearestNeighbors(n_neighbors=K, metric='cosine').fit(X_tr)
        distances, indices = nn.kneighbors(X_va)

        # Softmax inverse distance weighting
        weights = np.exp(-distances * 2.0)
        weights /= np.sum(weights, axis=1, keepdims=True)

        y_pred_oof[val_idx] = np.sum(weights * y_tr[indices], axis=1)

    sse = float(np.sum((y - y_pred_oof)**2))
    r = float(pearsonr(y, y_pred_oof)[0])
    print(f"  Expert 9 (Analogue Retrieval) OOF SSE: {sse:.4f}, Pearson r: {r:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y,
        'y_pred_exp9_retrieval': y_pred_oof
    })
    out_path = "results/stage66/stage66_expert9_retrieval_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 9 predictions to {out_path}")

if __name__ == "__main__":
    main()
