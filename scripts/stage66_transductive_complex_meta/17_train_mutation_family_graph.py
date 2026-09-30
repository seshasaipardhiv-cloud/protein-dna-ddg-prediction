"""
Stage 66 - Script 17: Mutation-Family Graph Model (Expert 5)
Leverages mutation operator manifold connectivity and chemical neighborhood kernels.
Outputs: results/stage66/stage66_expert5_family_graph_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from scipy.stats import pearsonr

def main():
    print("=== Stage 66 - Step 17: Mutation-Family Graph Model (Expert 5) ===")

    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    y = dev_df['y_true'].values
    groups = dev_df['complex_id'].values

    fam_npz = np.load("results/stage65/stage65_mutation_family_graph.npz")
    X = fam_npz['dev_graph_feats'][:, :24]

    gkf = GroupKFold(n_splits=5)
    y_pred_oof = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va = X[val_idx]

        model = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_tr)
        y_pred_oof[val_idx] = model.predict(X_va)

    sse = float(np.sum((y - y_pred_oof)**2))
    r = float(pearsonr(y, y_pred_oof)[0])
    print(f"  Expert 5 (Family Graph) OOF SSE: {sse:.4f}, Pearson r: {r:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y,
        'y_pred_exp5_family_graph': y_pred_oof
    })
    out_path = "results/stage66/stage66_expert5_family_graph_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 5 predictions to {out_path}")

if __name__ == "__main__":
    main()
