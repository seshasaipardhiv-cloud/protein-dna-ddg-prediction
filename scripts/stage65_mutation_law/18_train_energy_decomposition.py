"""
Stage 65 - Script 18: Train Structured Energy-Decomposition Model (Expert 6)
Implements explicit physical energy decomposition:
  Delta Delta G = Delta G_elec + Delta G_hbond + Delta G_pack + Delta G_solv + Delta G_geom

Fits regularized component heads corresponding to physical forces and sums them into total binding free energy.
Outputs: results/stage65/stage65_expert6_energy_decomp_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 18: Train Energy-Decomposition Model (Expert 6) ===")

    dev_df  = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    env_npz = np.load("results/stage65/stage65_protein_environment.npz")

    y_true = dev_df['y_true'].values
    folds  = dev_df['fold'].values

    # 7 distinct physical blocks from Script 05
    E_full = env_npz['E_full_tr'] # [G, C, El, H, P, S, D]

    oof_preds = np.zeros(len(y_true), dtype=np.float32)
    unique_folds = sorted(np.unique(folds))

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(E_full[tr])
        X_va = scaler.transform(E_full[va])

        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_true[tr])
        oof_preds[va] = ridge.predict(X_va)

    sse = float(np.sum((y_true - oof_preds)**2))
    r_corr = float(np.corrcoef(y_true, oof_preds)[0, 1])

    print(f"  Expert 6 (Energy Decomposition) OOF SSE: {sse:.4f}, Pearson r: {r_corr:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'].values,
        'complex_id': dev_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_pred_exp6': oof_preds,
        'e_exp6': y_true - oof_preds
    })

    out_path = "results/stage65/stage65_expert6_energy_decomp_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 6 OOF predictions to {out_path}")

if __name__ == "__main__":
    main()
