"""
Stage 65 - Script 17: Train Interface Specialist (Expert 5)
Trains an interface-centric model using directional transformations Delta E and complex latent states c_j.
Outputs: results/stage65/stage65_expert5_interface_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 17: Train Interface Specialist (Expert 5) ===")

    dev_df    = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    delta_npz = np.load("results/stage65/stage65_interface_transformations.npz")
    cmpx_npz  = np.load("results/stage65/stage65_complex_latents.npz")

    y_true = dev_df['y_true'].values
    folds  = dev_df['fold'].values

    dE = delta_npz['Delta_E_tr']  # (1180, 18)
    c_j = cmpx_npz['c_mut_tr']    # (1180, 8)
    X_int = np.hstack([dE, c_j])

    print(f"  Interface specialist feature dimension: {X_int.shape[1]}")

    oof_preds = np.zeros(len(y_true), dtype=np.float32)
    unique_folds = sorted(np.unique(folds))

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_int[tr])
        X_va = scaler.transform(X_int[va])

        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X_tr, y_true[tr])
        oof_preds[va] = ridge.predict(X_va)

    sse = float(np.sum((y_true - oof_preds)**2))
    r_corr = float(np.corrcoef(y_true, oof_preds)[0, 1])

    print(f"  Expert 5 (Interface Specialist) OOF SSE: {sse:.4f}, Pearson r: {r_corr:.4f}")

    out_df = pd.DataFrame({
        'canon_key': dev_df['canon_key'].values,
        'complex_id': dev_df['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_pred_exp5': oof_preds,
        'e_exp5': y_true - oof_preds
    })

    out_path = "results/stage65/stage65_expert5_interface_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved Expert 5 OOF predictions to {out_path}")

if __name__ == "__main__":
    main()
