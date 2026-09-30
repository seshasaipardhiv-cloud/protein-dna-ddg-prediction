"""
Stage 66 - Script 16: Multi-View Transformer & Bilinear Interaction Model (Expert 4)
Models non-linear bilinear interactions between multi-view features and complex states:
  f(z_i, c_j) = z_i^T W(c_j) z_i + w^T [z_i, c_j]
Outputs: results/stage66/stage66_expert4_multiview_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from scipy.stats import pearsonr

def main():
    print("=== Stage 66 - Step 16: Multi-View Transformer (Expert 4) ===")

    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    y = dev_df['y_true'].values
    groups = dev_df['complex_id'].values

    fused_npz = np.load("results/stage66/stage66_fused_multiview.npz")
    z_fused = fused_npz['z_fused_dev']

    ctx_npz = np.load("results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz")
    c_dev = ctx_npz['c_dev']

    # Bilinear rank-4 interaction term: z_fused[:, :8] * c_dev[:, :8]
    interact = z_fused[:, :8] * c_dev[:, :8]
    X = np.hstack([z_fused, c_dev[:, :16], interact])

    gkf = GroupKFold(n_splits=5)
    y_pred_oof = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va = X[val_idx]

        model = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_tr)
        y_pred_oof[val_idx] = model.predict(X_va)

    sse = float(np.sum((y - y_pred_oof)**2))
    r = float(pearsonr(y, y_pred_oof)[0])
    print(f"  Expert 4 (Multi-View) OOF SSE: {sse:.4f}, Pearson r: {r:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y,
        'y_pred_exp4_multiview': y_pred_oof
    })
    out_path = "results/stage66/stage66_expert4_multiview_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 4 predictions to {out_path}")

if __name__ == "__main__":
    main()
