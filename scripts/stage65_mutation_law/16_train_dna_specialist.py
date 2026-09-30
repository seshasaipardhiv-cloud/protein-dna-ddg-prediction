"""
Stage 65 - Script 16: Train DNA Specialist (Expert 4)
Trains dedicated DNA Specialist expert model on all 450 non-benchmark DNA mutations.
Outputs: results/stage65/stage65_expert4_dna_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 16: Train DNA Specialist (Expert 4) ===")

    reg_df   = pd.read_csv("results/stage65/stage65_full_registry.csv")
    dna_df   = reg_df[reg_df['partner_type'] == 'dna'].reset_index(drop=True)
    dna_npz  = np.load("results/stage65/stage65_dna_environment.npz")
    mut_npz  = np.load("results/stage65/stage65_mutation_operator_space.npz")

    y_dna = dna_npz['target_dna']
    folds = dna_npz['fold_dna']

    Z_m = mut_npz['Z_m_dna']
    E_d = dna_npz['E_dna_scaled']
    X_dna = np.hstack([Z_m, E_d])

    print(f"  DNA specialist features: {X_dna.shape[1]}")

    oof_preds = np.zeros(len(y_dna), dtype=np.float32)
    unique_folds = sorted(np.unique(folds))

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dna[tr])
        X_va = scaler.transform(X_dna[va])

        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_dna[tr])
        pred_ridge = ridge.predict(X_va)

        res_tr = y_dna[tr] - ridge.predict(X_tr)
        gbr = GradientBoostingRegressor(n_estimators=40, max_depth=3, learning_rate=0.05,
                                        subsample=0.8, random_state=42)
        gbr.fit(X_tr, res_tr)
        pred_gbr = gbr.predict(X_va)

        oof_preds[va] = pred_ridge + pred_gbr

    sse = float(np.sum((y_dna - oof_preds)**2))
    r_corr = float(np.corrcoef(y_dna, oof_preds)[0, 1])

    print(f"  Expert 4 (DNA Specialist) OOF SSE: {sse:.4f}, Pearson r: {r_corr:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dna_df['canon_key'].values,
        'pdb_id': dna_df['pdb_id'].values,
        'fold': folds,
        'y_true': y_dna,
        'y_pred_exp4': oof_preds,
        'e_exp4': y_dna - oof_preds
    })

    out_path = "results/stage65/stage65_expert4_dna_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 4 OOF predictions to {out_path}")

if __name__ == "__main__":
    main()
