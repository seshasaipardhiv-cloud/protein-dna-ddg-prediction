"""
Stage 65 - Script 22: Train Error Predictors
Trains meta-regressors predicting expected generalization loss for each expert:
  hat{L}_k(x) = E[L_k | x]

Uses target-free structural and mutation representations:
  - Mutation operator manifold z_m
  - Latent environment e_i
  - Interaction regimes q_i
  - Complex latents c_j

Trained strictly with PDB-grouped cross-validation. Zero target leakage.
Outputs: results/stage65/stage65_predicted_expert_losses.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 22: Train Expert Error Predictors ===")

    loss_df = pd.read_csv("results/stage65/stage65_expert_loss_targets.csv")
    mut_npz  = np.load("results/stage65/stage65_mutation_encoder.npz")
    env_npz  = np.load("results/stage65/stage65_environment_encoder.npz")
    reg_npz  = np.load("results/stage65/stage65_interaction_regimes.npz")
    cmpx_npz = np.load("results/stage65/stage65_complex_latents.npz")

    folds = loss_df['fold'].values

    # Feature space for meta-model
    z_m = mut_npz['z_m_dev']
    e_i = env_npz['e_dev']
    q_i = reg_npz['q_dev']
    c_j = cmpx_npz['c_mut_tr']

    X_meta = np.hstack([z_m, e_i, q_i, c_j])
    print(f"  Meta-model feature dimension: {X_meta.shape[1]}")

    loss_cols = [c for c in loss_df.columns if c.startswith('L_')]
    pred_losses = {c: np.zeros(len(loss_df), dtype=np.float32) for c in loss_cols}

    unique_folds = sorted(np.unique(folds))
    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_meta[tr])
        X_va = scaler.transform(X_meta[va])

        for col in loss_cols:
            y_loss_tr = loss_df.loc[tr, col].values
            reg = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_loss_tr)
            pred_losses[col][va] = reg.predict(X_va)

    out_df = loss_df[['canon_key', 'complex_id', 'fold']].copy()
    for col in loss_cols:
        out_df[f'pred_{col}'] = pred_losses[col]

    out_path = "results/stage65/stage65_predicted_expert_losses.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved predicted expert losses to {out_path}")

if __name__ == "__main__":
    main()
