"""
Stage 66 - Script 20: Interface Specialist Model (Expert 8)
Specialized on interface contact geometry, burial depth, and local transformation energy.
Outputs: results/stage66/stage66_expert8_interface_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from scipy.stats import pearsonr

def main():
    print("=== Stage 66 - Step 20: Interface Specialist Model (Expert 8) ===")

    dev_df = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    y = dev_df['y_true'].values
    groups = dev_df['complex_id'].values

    env_npz   = np.load("results/stage65/stage65_environment_encoder.npz")
    delta_npz = np.load("results/stage65/stage65_interface_transformations.npz")

    X = np.hstack([env_npz['e_dev'], delta_npz['Delta_E_tr'][:, :16]])

    gkf = GroupKFold(n_splits=5)
    y_pred_oof = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va = X[val_idx]

        model = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_tr)
        y_pred_oof[val_idx] = model.predict(X_va)

    sse = float(np.sum((y - y_pred_oof)**2))
    r = float(pearsonr(y, y_pred_oof)[0])
    print(f"  Expert 8 (Interface Specialist) OOF SSE: {sse:.4f}, Pearson r: {r:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id'],
        'y_true': y,
        'y_pred_exp8_interface': y_pred_oof
    })
    out_path = "results/stage66/stage66_expert8_interface_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 8 predictions to {out_path}")

if __name__ == "__main__":
    main()
