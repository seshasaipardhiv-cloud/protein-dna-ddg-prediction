"""
Stage 64 - Script 13: Train DNA Specialist
Trains dedicated DNA Specialist expert model on all 450 non-benchmark DNA mutations:
  - Base-pair composition transformation (WT->MUT)
  - Full 64-dim DNA structural descriptors (groove geometry, stacking, electrostatics)
  - Contacting protein interface context

Uses 5-fold PDB-grouped cross-validation to produce strictly OOF predictions.
Output: results/stage64/stage64_dna_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 64 - Step 13: Train DNA Specialist ===")

    # Load data
    dna_df  = pd.read_parquet("results/stage64/stage64_dna_train.parquet")
    dna_npz = np.load("results/stage64/stage64_dna_transformations.npz")
    envs_npz = np.load("results/stage64/stage64_partner_environments.npz")

    X_dna  = dna_npz['X_dna_full'] # (450, 81)
    E_prot = envs_npz['E_dna_tr']   # (450, 12)
    X_full = np.hstack([X_dna, E_prot])

    y_true = dna_df['target'].values
    folds  = dna_df['fold'].values

    y_pred_dna_oof = np.zeros(len(y_true), dtype=np.float32)

    unique_folds = sorted(np.unique(folds))
    print(f"  Training DNA Specialist across {len(unique_folds)} folds ({X_full.shape[1]} features)...")

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_full[tr])
        X_va_s = scaler.transform(X_full[va])

        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20))
        ridge.fit(X_tr_s, y_true[tr])
        pred_ridge = ridge.predict(X_va_s)

        res_tr = y_true[tr] - ridge.predict(X_tr_s)
        gbr = GradientBoostingRegressor(n_estimators=50, max_depth=3, learning_rate=0.05,
                                        subsample=0.8, random_state=42)
        gbr.fit(X_tr_s, res_tr)
        pred_gbr = gbr.predict(X_va_s)

        y_pred_dna_oof[va] = pred_ridge + pred_gbr

    sse_dna = float(np.sum((y_true - y_pred_dna_oof)**2))
    r_corr  = float(np.corrcoef(y_true, y_pred_dna_oof)[0, 1])

    print(f"  DNA Specialist OOF SSE: {sse_dna:.4f}")
    print(f"  Pearson r: {r_corr:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dna_df['canon_key'].values,
        'pdb_id': dna_df['pdb_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_pred_dna_specialist': y_pred_dna_oof,
        'e_dna': y_true - y_pred_dna_oof,
    })

    out_path = "results/stage64/stage64_dna_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved DNA specialist OOF to {out_path}")

if __name__ == "__main__":
    main()
