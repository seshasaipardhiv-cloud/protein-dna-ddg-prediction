"""
Stage 26 - Step 24: Generate Grouped OOF Mechanism Predictions
==============================================================
Aggregates out-of-fold residual predictions from the 5-fold models.
Strictly out-of-fold:
  r_mech_oof[val_idx] comes only from models trained on tr_idx.
Computes OOF residual correlation and preliminary error metrics.
"""

import os
import sys
import numpy as np
import pandas as pd

def generate_oof_predictions():
    print("=" * 80)
    print("STAGE 26 - STEP 24: GENERATE GROUPED OOF MECHANISM PREDICTIONS")
    print("=" * 80)

    oof_data = np.load("data/stage26/oof_full_stage26.npz")
    oof_s25 = np.load("data/stage25/stage25_oof_embeddings.npz")
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")

    r_mech_oof = oof_data['oof_preds']
    r25 = oof_data['r25']
    y_true = df_train['normalized_ddg_median'].values.astype(np.float32)

    # Stage 25 OOF prediction: y_s25_oof = y_true - r25
    y_s25_oof = (y_true - r25).astype(np.float32)

    initial_sse = np.sum(r25 ** 2)
    oof_sse = np.sum((r25 - r_mech_oof) ** 2)
    corr = np.corrcoef(r25, r_mech_oof)[0, 1]

    print(f"OOF Residual Analysis (N={len(df_train)}):")
    print(f"  Stage 25 Target Residual SSE : {initial_sse:.4f}")
    print(f"  Stage 26 Raw Residual SSE    : {oof_sse:.4f}")
    print(f"  Residual Correlation (r)     : {corr:.4f}")

    out_file = "data/stage26/stage26_oof_predictions.npz"
    np.savez_compressed(
        out_file,
        r_mech_oof=r_mech_oof,
        r25=r25,
        y_s25_oof=y_s25_oof,
        y_true=y_true,
        initial_sse=initial_sse,
        oof_sse=oof_sse,
        corr=corr
    )

    print(f"Saved grouped OOF predictions to {out_file}")
    print("Step 24 complete.")
    print("=" * 80)

if __name__ == '__main__':
    generate_oof_predictions()
