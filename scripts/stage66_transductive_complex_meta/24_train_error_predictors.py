"""
Stage 66 - Script 24: Train Context-Aware Expert Error Predictors
Trains meta-models predicting the expected generalization error of each candidate expert:
  \hat{L}_k(x_i, S_j) = E[ (y_i - \hat{y}_{k,i})^2 | x_i, c_j, n_j ]
Conditioned on mutation features, complex context embeddings, and context-set size.
Outputs: results/stage66/stage66_predicted_expert_losses.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 66 - Step 24: Train Context-Aware Expert Error Predictors ===")

    dev_df  = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    loss_df = pd.read_csv("results/stage66/stage66_expert_loss_targets.csv")
    groups  = dev_df['complex_id'].values

    # Assemble Meta-Features:
    # 1. Multi-view fused mutation features (32)
    fused_npz = np.load("results/stage66/stage66_fused_multiview.npz")
    z_fused = fused_npz['z_fused_dev']

    # 2. Hierarchical Complex Context Embeddings (24)
    ctx_npz = np.load("results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz")
    c_dev = ctx_npz['c_dev']

    # 3. Context Set Size & Diversity (from complex mutation sets)
    agg_npz = np.load("results/stage66/stage66_complex_mutation_sets.npz")
    c_agg = agg_npz['c_agg_dev'][:, :4]  # count, log_count, mean, std

    X_meta = np.hstack([z_fused, c_dev, c_agg])
    print(f"  Meta-model feature dimension: {X_meta.shape[1]}")

    loss_cols = [c for c in loss_df.columns if c.startswith('loss_exp')]
    pred_loss_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'],
        'complex_id': dev_df['complex_id']
    })

    gkf = GroupKFold(n_splits=5)

    for col in loss_cols:
        exp_name = col.removeprefix('loss_')
        target_loss = loss_df[col].values
        # Predict in log space: log(1 + L) for stability
        y_log_loss = np.log1p(target_loss)

        oof_pred_loss = np.zeros(len(dev_df))

        for fold, (train_idx, val_idx) in enumerate(gkf.split(X_meta, y_log_loss, groups=groups)):
            X_tr, y_tr = X_meta[train_idx], y_log_loss[train_idx]
            X_va = X_meta[val_idx]

            model = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_tr)
            pred_log = model.predict(X_va)
            oof_pred_loss[val_idx] = np.expm1(np.clip(pred_log, 0, 10.0))

        pred_loss_df[f'pred_loss_{exp_name}'] = oof_pred_loss
        print(f"    Predicted loss for {exp_name:18s}: Mean = {np.mean(oof_pred_loss):.4f}")

    out_path = "results/stage66/stage66_predicted_expert_losses.csv"
    pred_loss_df.to_csv(out_path, index=False)
    print(f"  Saved predicted expert losses to {out_path}")

if __name__ == "__main__":
    main()
