"""
Stage 65 - Script 15: Train Protein Specialist (Expert 3)
Trains dedicated Protein Specialist expert model on all 1180 non-benchmark protein mutations.
Evaluated strictly via 5-fold PDB-grouped cross-validation.

Outputs: results/stage65/stage65_expert3_protein_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 15: Train Protein Specialist (Expert 3) ===")

    dev_df   = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    mut_npz  = np.load("results/stage65/stage65_mutation_operator_space.npz")
    env_npz  = np.load("results/stage65/stage65_protein_environment.npz")

    y_true = dev_df['y_true'].values
    folds  = dev_df['fold'].values

    Z_m = mut_npz['Z_m_dev']
    E_p = env_npz['E_tr_scaled']
    X_prot = np.hstack([Z_m, E_p])

    print(f"  Protein specialist features: {X_prot.shape[1]}")

    oof_preds = np.zeros(len(y_true), dtype=np.float32)
    unique_folds = sorted(np.unique(folds))

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_prot[tr])
        X_va = scaler.transform(X_prot[va])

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

    print(f"  Expert 3 (Protein Specialist) OOF SSE: {sse:.4f}, Pearson r: {r_corr:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'].values,
        'complex_id': dev_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_pred_exp3': oof_preds,
        'e_exp3': y_true - oof_preds
    })

    out_path = "results/stage65/stage65_expert3_protein_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 3 OOF predictions to {out_path}")

if __name__ == "__main__":
    main()
