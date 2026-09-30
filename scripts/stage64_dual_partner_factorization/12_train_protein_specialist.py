"""
Stage 64 - Script 12: Train Protein Specialist
Trains dedicated Protein Specialist expert model on all 1180 non-benchmark protein mutations:
  - AA transformation features (physicochemical delta, charge shifts, blosum62)
  - Structural context & interface features
  - DNA-interface conditioning features

Uses 5-fold PDB-grouped cross-validation to produce strictly OOF predictions.
Output: results/stage64/stage64_protein_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 64 - Step 12: Train Protein Specialist ===")

    # Load data
    prot_df  = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    prot_npz = np.load("results/stage64/stage64_protein_transformations.npz")
    envs_npz = np.load("results/stage64/stage64_partner_environments.npz")

    X_trans = prot_npz['X_prot_tr'] # (1180, 55)
    E_dna   = envs_npz['E_prot_tr']  # (1180, 12)
    X_full  = np.hstack([X_trans, E_dna])

    y_true  = prot_df['y_true'].values
    y_s62   = prot_df['y_stage62_oof'].values
    folds   = prot_df['fold'].values

    # PDB-grouped OOF predictions
    y_pred_prot_oof = np.zeros(len(y_true), dtype=np.float32)

    unique_folds = sorted(np.unique(folds))
    print(f"  Training Protein Specialist across {len(unique_folds)} folds ({X_full.shape[1]} features)...")

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_full[tr])
        X_va_s = scaler.transform(X_full[va])

        # Dual model: regularized Ridge + light Gradient Boosting on residual
        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20))
        ridge.fit(X_tr_s, y_true[tr])
        pred_ridge_va = ridge.predict(X_va_s)

        res_tr = y_true[tr] - ridge.predict(X_tr_s)
        gbr = GradientBoostingRegressor(n_estimators=60, max_depth=3, learning_rate=0.05,
                                        subsample=0.8, random_state=42)
        gbr.fit(X_tr_s, res_tr)
        pred_gbr_va = gbr.predict(X_va_s)

        y_pred_prot_oof[va] = pred_ridge_va + pred_gbr_va

    sse_prot = float(np.sum((y_true - y_pred_prot_oof)**2))
    sse_s62  = float(np.sum((y_true - y_s62)**2))
    r_corr   = float(np.corrcoef(y_true, y_pred_prot_oof)[0, 1])

    print(f"  Protein Specialist OOF SSE: {sse_prot:.4f} (Stage62 OOF SSE: {sse_s62:.4f})")
    print(f"  Pearson r: {r_corr:.4f}")

    out_df = pd.DataFrame({
        'canon_key': prot_df['canon_key'].values,
        'complex_id': prot_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_stage62_oof': y_s62,
        'y_pred_prot_specialist': y_pred_prot_oof,
        'e_prot': y_true - y_pred_prot_oof,
        'e_62': y_true - y_s62,
    })

    out_path = "results/stage64/stage64_protein_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved protein specialist OOF to {out_path}")

if __name__ == "__main__":
    main()
