"""
Stage 65 - Script 13: Train Mutation-Law Model (Expert 1)
Trains continuous response surface:
  Delta Delta G = f_m(z_m) + f_e(E) + f_{m,e}(z_m, E)
using the universal mutation manifold z_m, latent environment e_i, and interaction regimes q_i.

Evaluated strictly via 5-fold PDB-grouped cross-validation.
Outputs: results/stage65/stage65_expert1_mutation_law_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 13: Train Mutation-Law Model (Expert 1) ===")

    dev_df   = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    mut_npz  = np.load("results/stage65/stage65_mutation_encoder.npz")
    env_npz  = np.load("results/stage65/stage65_environment_encoder.npz")
    reg_npz  = np.load("results/stage65/stage65_interaction_regimes.npz")

    y_true = dev_df['y_true'].values
    folds  = dev_df['fold'].values

    z_m = mut_npz['z_m_dev'] # (1180, 16)
    e_i = env_npz['e_dev']   # (1180, 16)
    q_i = reg_npz['q_dev']   # (1180, K)

    # Cross interaction terms
    z_cross_e = (z_m[:, :8] * e_i[:, :8])

    X_law = np.hstack([z_m, e_i, q_i, z_cross_e])
    print(f"  Mutation-Law feature dimension: {X_law.shape[1]}")

    oof_preds = np.zeros(len(y_true), dtype=np.float32)
    unique_folds = sorted(np.unique(folds))

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_law[tr])
        X_va = scaler.transform(X_law[va])

        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_true[tr])
        pred_ridge = ridge.predict(X_va)

        res_tr = y_true[tr] - ridge.predict(X_tr)
        gbr = GradientBoostingRegressor(n_estimators=50, max_depth=3, learning_rate=0.05,
                                        subsample=0.8, random_state=42)
        gbr.fit(X_tr, res_tr)
        pred_gbr = gbr.predict(X_va)

        oof_preds[va] = pred_ridge + pred_gbr

    sse = float(np.sum((y_true - oof_preds)**2))
    r_corr = float(np.corrcoef(y_true, oof_preds)[0, 1])

    print(f"  Expert 1 (Mutation Law) OOF SSE: {sse:.4f}, Pearson r: {r_corr:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'].values,
        'complex_id': dev_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_pred_exp1': oof_preds,
        'e_exp1': y_true - oof_preds
    })

    out_path = "results/stage65/stage65_expert1_mutation_law_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 1 OOF predictions to {out_path}")

if __name__ == "__main__":
    main()
