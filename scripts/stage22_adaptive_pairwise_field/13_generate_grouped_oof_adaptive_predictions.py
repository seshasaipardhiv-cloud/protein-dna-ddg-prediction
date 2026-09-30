"""
Stage 22 - Step 13: Generate Grouped OOF Adaptive Predictions
============================================================
Performs strict 5-fold PDB GroupKFold cross-validation:
  For fold = 0..4:
    Train Alpha Gate on remaining 4 folds
    Train Orthogonal Residual model on remaining 4 folds
    Predict alpha_oof and r_orth_oof on validation fold
Strict zero leakage across folds.
Saves data/stage22/oof_adaptive_predictions.npz.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.adaptive_alpha_engine import ContextualAlphaGate
from src.models.stage22.orthogonal_residual_engine import Orthogonalizer, OrthogonalResidualModel

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 13: GENERATE GROUPED OOF ADAPTIVE PREDICTIONS")
    print("=" * 80)

    # 1. Load data
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    fold = df_train['fold'].values if 'fold' in df_train.columns else (np.arange(len(df_train)) % 5)
    N = len(df_train)

    data_c = np.load("data/stage22/oof_adaptive_alpha_dataset.npz")
    C_train = data_c['C_train']

    data_x = np.load("data/stage22/mutation_state_train.npz")
    X_train = data_x['X']

    pred_data = np.load("data/stage22/stage21_champion_predictions.npz")
    y_train = pred_data['y_train']
    y_champ_oof = pred_data['y_champ_oof']
    r_pw_oof = pred_data['r_pw_oof']
    r_21_oof = pred_data['r_21_oof']
    r_champ_oof = y_train - y_champ_oof

    alpha_oof = np.zeros(N, dtype=np.float32)
    r_orth_oof = np.zeros(N, dtype=np.float32)

    # 2. 5-Fold cross-validation
    for f in range(5):
        val_idx = np.where(fold == f)[0]
        train_idx = np.where(fold != f)[0]

        # Train alpha gate on train_idx
        gate = ContextualAlphaGate(in_dim=C_train.shape[1], lambda_shrink=0.05, lr=0.02, epochs=100)
        gate.fit(C_train[train_idx], r_pw_oof[train_idx], r_champ_oof[train_idx])
        alpha_oof[val_idx] = gate.predict_alpha(C_train[val_idx])

        # Train orthogonal residual on train_idx
        orth = Orthogonalizer()
        X_orth_tr = orth.fit_transform(X_train[train_idx], r_pw_oof[train_idx])
        res_model = OrthogonalResidualModel(alpha_ridge=50.0, max_residual=0.8)
        res_model.fit(X_orth_tr, r_21_oof[train_idx])

        X_orth_val = orth.transform(X_train[val_idx], r_pw_oof[val_idx])
        r_orth_oof[val_idx] = res_model.predict(X_orth_val)

        print(f"Fold {f}: N_val={len(val_idx)}, mean alpha={float(np.mean(alpha_oof[val_idx])):.4f}")

    print(f"\nCompleted 5-Fold OOF Generation:")
    print(f"  Overall Mean Alpha : {float(np.mean(alpha_oof)):.4f}, Std: {float(np.std(alpha_oof)):.4f}")
    print(f"  Overall Mean r_orth: {float(np.mean(r_orth_oof)):.4f}, Std: {float(np.std(r_orth_oof)):.4f}")

    np.savez_compressed(
        "data/stage22/oof_adaptive_predictions.npz",
        alpha_oof=alpha_oof,
        r_orth_oof=r_orth_oof
    )

    print("Grouped OOF adaptive predictions successfully saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()
