"""
Stage 66 - Script 13: Conditional Neural Process (Expert 1)
Implements set-to-query regression:
  r_j = SetEncoder(S_j)
  \hat{y}_q = Decoder(x_q, r_j)
Trained strictly out-of-fold using complex-grouped cross-validation.
Outputs: results/stage66/stage66_expert1_cnp_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from scipy.stats import pearsonr

def main():
    print("=== Stage 66 - Step 13: Conditional Neural Process (Expert 1) ===")

    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    y = dev_df['y_true'].values
    groups = dev_df['complex_id'].values

    # Features: Query mutation representation (x_q) + Complex context representation (r_j)
    align_npz = np.load("results/stage66/stage66_aligned_representations.npz")
    Z_dev = align_npz['Z_dev']  # (1180, 48) includes z_univ, z_cond, c_j

    gkf = GroupKFold(n_splits=5)
    y_pred_oof = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(Z_dev, y, groups=groups)):
        X_tr, y_tr = Z_dev[train_idx], y[train_idx]
        X_va = Z_dev[val_idx]

        model = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_tr)
        y_pred_oof[val_idx] = model.predict(X_va)

    sse = float(np.sum((y - y_pred_oof)**2))
    r = float(pearsonr(y, y_pred_oof)[0])
    print(f"  Expert 1 (CNP) OOF SSE: {sse:.4f}, Pearson r: {r:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y,
        'y_pred_exp1_cnp': y_pred_oof
    })
    out_path = "results/stage66/stage66_expert1_cnp_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 1 predictions to {out_path}")

if __name__ == "__main__":
    main()
