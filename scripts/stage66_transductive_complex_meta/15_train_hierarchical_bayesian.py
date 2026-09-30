"""
Stage 66 - Script 15: Hierarchical Bayesian Energy Field (Expert 3)
Decomposes binding energy into fixed mutation effect plus complex-state shrinkage:
  y_{ij} = \mu + f(x_{ij}) + u(c_j) + \epsilon_{ij}
Where u(c_j) is predicted strictly from structural context embeddings.
Outputs: results/stage66/stage66_expert3_hierarchical_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.model_selection import GroupKFold
from scipy.stats import pearsonr

def main():
    print("=== Stage 66 - Step 15: Hierarchical Bayesian Energy Field (Expert 3) ===")

    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    y = dev_df['y_true'].values
    groups = dev_df['complex_id'].values

    align_npz = np.load("results/stage66/stage66_aligned_representations.npz")
    z_univ = align_npz['z_univ_dev']

    ctx_npz = np.load("results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz")
    c_dev = ctx_npz['c_dev']

    gkf = GroupKFold(n_splits=5)
    y_pred_oof = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(z_univ, y, groups=groups)):
        X_tr, y_tr = z_univ[train_idx], y[train_idx]
        groups_tr = groups[train_idx]

        # 1. Base mutation model
        base_model = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_tr)
        pred_base_tr = base_model.predict(X_tr)
        res_tr = y_tr - pred_base_tr

        # 2. Compute complex-level empirical mean residual
        unique_tr_cmpx = np.unique(groups_tr)
        c_tr_reps = []
        u_tr_vals = []
        for c in unique_tr_cmpx:
            mask_c = (groups_tr == c)
            c_rep = c_dev[train_idx][mask_c][0]  # context is constant within complex
            mean_res = np.mean(res_tr[mask_c])
            c_tr_reps.append(c_rep)
            u_tr_vals.append(mean_res)

        c_tr_reps = np.array(c_tr_reps)
        u_tr_vals = np.array(u_tr_vals)

        # 3. Fit hierarchical shrinkage model u(c_j)
        u_model = Ridge(alpha=10.0).fit(c_tr_reps, u_tr_vals)

        # 4. Predict on validation set
        X_va = z_univ[val_idx]
        c_va = c_dev[val_idx]

        pred_base_va = base_model.predict(X_va)
        pred_u_va    = u_model.predict(c_va)

        y_pred_oof[val_idx] = pred_base_va + pred_u_va

    sse = float(np.sum((y - y_pred_oof)**2))
    r = float(pearsonr(y, y_pred_oof)[0])
    print(f"  Expert 3 (Hierarchical) OOF SSE: {sse:.4f}, Pearson r: {r:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y,
        'y_pred_exp3_hierarchical': y_pred_oof
    })
    out_path = "results/stage66/stage66_expert3_hierarchical_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 3 predictions to {out_path}")

if __name__ == "__main__":
    main()
