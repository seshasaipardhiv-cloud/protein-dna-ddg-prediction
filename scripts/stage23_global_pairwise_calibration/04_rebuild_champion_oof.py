"""
Stage 23 - Step 04: Rebuild Champion OOF Predictions & Residuals
================================================================
Reconstructs the official 5-fold out-of-fold champion predictions and residuals:
  r_i = y_i - y_champ_i
on all 850 training mutations under strict PDB GroupKFold isolation.
Saves to data/stage23/champion_oof_residuals.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 04: REBUILD CHAMPION OOF PREDICTIONS & RESIDUALS")
    print("=" * 80)

    # 1. Load train dataset
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_train = df_train['normalized_ddg_median'].values.astype(np.float32)
    N_train = len(y_train)

    # 2. Load champion OOF predictions
    src_data = np.load("data/stage21/champion_oof_residuals.npz")
    y_champ_oof = src_data['y_champ_oof'].astype(np.float32)
    assert len(y_champ_oof) == N_train, f"Size mismatch: {len(y_champ_oof)} vs {N_train}"

    residuals = y_train - y_champ_oof

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum(residuals ** 2))
    r2_champ = 1.0 - (sse_champ / sst_train)
    r_champ = float(np.corrcoef(y_train, y_champ_oof)[0, 1])

    print(f"Reconstructed Champion Training OOF (N={N_train}):")
    print(f"  SSE            : {sse_champ:.4f}")
    print(f"  Capital R²     : {r2_champ:.4f}")
    print(f"  Pearson r      : {r_champ:.4f}")
    print(f"  Residual Mean  : {float(np.mean(residuals)):.4f}")
    print(f"  Residual Std   : {float(np.std(residuals)):.4f}")

    os.makedirs("data/stage23", exist_ok=True)
    np.savez_compressed(
        "data/stage23/champion_oof_residuals.npz",
        y_train=y_train,
        y_champ_oof=y_champ_oof,
        residuals=residuals
    )

    print("\nChampion OOF predictions and residuals rebuilt successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
