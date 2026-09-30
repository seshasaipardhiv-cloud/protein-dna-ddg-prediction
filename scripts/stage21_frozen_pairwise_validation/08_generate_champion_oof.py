"""
Stage 21 - Step 08: Generate Champion OOF Predictions & Residuals
=================================================================
Loads the official champion out-of-fold predictions on the 850 training mutations:
  y_champ_oof (850,)
Computes champion training residuals:
  r_train = y_train - y_champ_oof
Saves to data/stage21/champion_oof_residuals.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 08: GENERATE CHAMPION OOF PREDICTIONS & RESIDUALS")
    print("=" * 80)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_champ_oof = pd.read_parquet("results/stage21/base/stage14_champion_oof.parquet")

    N_train = len(df_train)
    assert len(df_champ_oof) == N_train, f"Mismatch in train sizes: {len(df_champ_oof)} vs {N_train}"

    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)

    pred_col = 'stage14_final_pred' if 'stage14_final_pred' in df_champ_oof.columns else (
        'y_pred' if 'y_pred' in df_champ_oof.columns else 'champion_pred'
    )
    y_champ_oof = df_champ_oof[pred_col].values.astype(np.float32)

    # Compute training residuals
    residuals = y_train - y_champ_oof

    # Champion OOF metrics
    sse_champ_oof = float(np.sum((y_train - y_champ_oof) ** 2))
    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    r2_champ_oof = 1.0 - (sse_champ_oof / sst_train)
    r_champ_oof = float(np.corrcoef(y_train, y_champ_oof)[0, 1])
    mae_champ_oof = float(np.mean(np.abs(y_train - y_champ_oof)))

    print(f"Champion Training OOF Performance (N={N_train}):")
    print(f"  Capital R² : {r2_champ_oof:.4f}")
    print(f"  Pearson r  : {r_champ_oof:.4f}")
    print(f"  MAE        : {mae_champ_oof:.4f}")
    print(f"  SSE        : {sse_champ_oof:.4f}")
    print(f"  Residual Mean : {np.mean(residuals):.4f}, Std : {np.std(residuals):.4f}")

    np.savez_compressed(
        "data/stage21/champion_oof_residuals.npz",
        y_train=y_train,
        y_champ_oof=y_champ_oof,
        residuals=residuals
    )

    summary = {
        "n_train": N_train,
        "r2_champ_oof": r2_champ_oof,
        "r_champ_oof": r_champ_oof,
        "mae_champ_oof": mae_champ_oof,
        "sse_champ_oof": sse_champ_oof,
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals))
    }

    with open("results/stage21/stage21_champion_oof_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Champion OOF predictions and residuals successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
