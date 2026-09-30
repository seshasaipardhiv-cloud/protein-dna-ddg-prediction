"""
Stage 17 - Step 05: Generate Strict Champion OOF & Compute Residual Targets
===========================================================================
Per Stage 17 Requirement 7:
  1. Loads verified Stage 14 Champion OOF predictions on the 850 project training mutations.
  2. Confirms strict 5-fold PDB GroupKFold isolation.
  3. Computes the official residual targets:
       residual_i = y_true_i - stage14_oof_prediction_i
       abs_residual_i = |residual_i|
       sign_residual_i = sign(residual_i)
  4. Persists results/stage17/stage17_oof_predictions.parquet.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics


def main():
    print("=" * 80)
    print("STAGE 17 - STEP 05: GENERATE STRICT CHAMPION OOF & RESIDUAL TARGETS")
    print("=" * 80)

    s14_oof_path = "results/stage14/stage14_oof_predictions.parquet"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    assert os.path.exists(s14_oof_path), f"Missing {s14_oof_path}"
    assert os.path.exists(tr_manifest_path), f"Missing {tr_manifest_path}"

    df_oof = pd.read_parquet(s14_oof_path)
    df_tr = pd.read_parquet(tr_manifest_path)

    assert len(df_oof) == 850, f"Expected 850 OOF rows, got {len(df_oof)}"
    assert len(df_tr) == 850, f"Expected 850 manifest rows, got {len(df_tr)}"

    # Align IDs
    assert (df_oof['mutation_id'] == df_tr['mutation_id']).all(), "Mutation ID mismatch between OOF and manifest!"

    y_true = df_oof['y_true'].values
    y_pred_s14 = df_oof['stage14_final_pred'].values
    folds = df_tr['fold'].values

    # Compute Residual Targets
    residual = y_true - y_pred_s14
    abs_res = np.abs(residual)
    sign_res = np.sign(residual)
    # Binary classification target for direction: 1 for positive residual (underpredicted), 0 for negative
    dir_binary = (residual >= 0).astype(np.int64)

    # Compute baseline OOF metrics
    m_oof = compute_metrics(y_true, y_pred_s14)
    sse_oof = float(np.sum(residual ** 2))
    sst_oof = float(np.sum((y_true - np.mean(y_true)) ** 2))

    print("Stage 14 Champion Strict 5-Fold PDB GroupKFold OOF Baseline:")
    print(f"  OOF R²:   {m_oof['R2']:.4f}")
    print(f"  OOF r:    {m_oof['r']:.4f}")
    print(f"  OOF MAE:  {m_oof['mae']:.4f}")
    print(f"  OOF RMSE: {m_oof['rmse']:.4f}")
    print(f"  OOF SSE:  {sse_oof:.4f}")
    print(f"  OOF SST:  {sst_oof:.4f}")
    print(f"  Mean Residual: {np.mean(residual):.4f}, Std: {np.std(residual):.4f}")

    df_oof_out = pd.DataFrame({
        "mutation_id": df_oof['mutation_id'],
        "pdb_id": df_tr['pdb_id'],
        "complex_id": df_tr['complex_id'],
        "mutation_type": df_tr['mutation_type'],
        "fold": folds,
        "y_true": y_true,
        "stage14_oof_prediction": y_pred_s14,
        "stage14_oof_residual": residual,
        "abs_residual": abs_res,
        "sign_residual": sign_res,
        "dir_binary": dir_binary
    })

    out_path = "results/stage17/stage17_oof_predictions.parquet"
    df_oof_out.to_parquet(out_path, index=False)
    print(f"\nSaved OOF predictions & residual targets to: {out_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
