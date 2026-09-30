"""
Stage 66 - Script 19: DNA & Cross-Partner Specialist (Expert 7)
Adapts cross-partner DNA interaction factors with transductive complex context:
  \hat{y}_{pd} = f(y_{expert_pd}, c_j)
Outputs: results/stage66/stage66_expert7_dna_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from scipy.stats import pearsonr

def main():
    print("=== Stage 66 - Step 19: DNA & Cross-Partner Specialist (Expert 7) ===")

    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    y = dev_df['y_true'].values
    groups = dev_df['complex_id'].values

    # Load Stage 64 cross-partner DNA expert
    s64_exp = pd.read_csv("results/stage64/stage64_expert_predictions_oof.csv")
    y_pd = s64_exp['y_expert_pd'].values.reshape(-1, 1)

    ctx_npz = np.load("results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz")
    c_dev = ctx_npz['c_dev']

    X = np.hstack([y_pd, c_dev[:, :8]])

    gkf = GroupKFold(n_splits=5)
    y_pred_oof = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va = X[val_idx]

        model = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_tr)
        y_pred_oof[val_idx] = model.predict(X_va)

    sse = float(np.sum((y - y_pred_oof)**2))
    r = float(pearsonr(y, y_pred_oof)[0])
    print(f"  Expert 7 (DNA Specialist) OOF SSE: {sse:.4f}, Pearson r: {r:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y,
        'y_pred_exp7_dna': y_pred_oof
    })
    out_path = "results/stage66/stage66_expert7_dna_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 7 predictions to {out_path}")

if __name__ == "__main__":
    main()
