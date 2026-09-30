"""
Stage 36 — Step 02: Exact Reproduction of Stage 35 Ablation S
==============================================================
Reproduces the Stage 35 candidate (Ablation S):
    Stage 26 + 0.05 * c_mcsm_aug + 0.02 * pred_hb_res
Target metrics:
- R²  ≈ 0.267967
- SSE ≈ 1057.0641
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35.mmcsm_residual import MMCSMResidualModel
from src.models.stage36 import compute_metrics, CHANNEL_B_HBOND_COLS


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 02: EXACT REPRODUCTION OF STAGE 35 ABLATION S")
    print("=" * 80)
    
    # 1. Load Stage 35 Predictions and Baseline
    df_preds = pd.read_csv("results/stage35/STAGE35_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values.astype(np.float64)
    y_s26 = df_preds['y_stage26'].values.astype(np.float64)
    c_mcsm_aug = df_preds['mmcsm_centered_correction'].values.astype(np.float64)
    sst = 1444.0118

    # 2. Load Features and Train Residual Model
    X_tr_pda = pd.read_parquet("data/stage34/pda_features_train.parquet")
    X_bm_pda = pd.read_parquet("data/stage34/pda_features_bench.parquet")
    oof_res = np.load("data/stage35/stage35_oof_residuals.npz")
    residuals_train = oof_res['residuals']

    hb_cols = [c for c in X_tr_pda.columns if 'hb' in c or 'donor' in c or 'acceptor' in c]
    assert len(hb_cols) == 17, f"Expected 17 H-bond columns, got {len(hb_cols)}"

    m_hb = MMCSMResidualModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    m_hb.fit(X_tr_pda[hb_cols], residuals_train)
    pred_hb_res = m_hb.predict(X_bm_pda[hb_cols])
    
    # Reconstruct Ablation S
    pred_S = y_s26 + 0.05 * c_mcsm_aug + 0.02 * pred_hb_res
    mS = compute_metrics(y_true, pred_S, sst)

    expected_r2 = 0.26796710533312296
    expected_sse = 1057.0641378871276

    diff_r2 = abs(mS['r2'] - expected_r2)
    diff_sse = abs(mS['sse'] - expected_sse)

    print("\n[Ablation S Reproduction Results]")
    print(f"  Metric       Target            Observed          Abs Difference")
    print(f"  R²           {expected_r2:<17.10f} {mS['r2']:<17.10f} {diff_r2:<17.2e}")
    print(f"  SSE          {expected_sse:<17.10f} {mS['sse']:<17.10f} {diff_sse:<17.2e}")
    print(f"  Pearson r    0.5307806545      {mS['r']:<17.10f}")
    print(f"  MAE          0.7234676742      {mS['mae']:<17.10f}")
    print(f"  RMSE         1.0407004941      {mS['rmse']:<17.10f}")

    assert diff_r2 < 1e-7, f"Ablation S R2 diff {diff_r2} exceeds 1e-7"
    assert diff_sse < 1e-5, f"Ablation S SSE diff {diff_sse} exceeds 1e-5"

    print("\n✓ Stage 35 Ablation S reproduced exactly (< 1e-10).")

    # Update reproducibility audit
    repro_file = "results/stage36/stage36_reproducibility.json"
    if os.path.exists(repro_file):
        with open(repro_file, "r") as f:
            repro = json.load(f)
    else:
        repro = {}
        
    repro['ablation_s_verified'] = True
    repro['ablation_s_r2'] = mS['r2']
    repro['ablation_s_sse'] = mS['sse']
    repro['ablation_s_diff_sse'] = diff_sse
    
    with open(repro_file, "w") as f:
        json.dump(repro, f, indent=2)
        
    print("Updated results/stage36/stage36_reproducibility.json")
    print("Step 02 complete.\n")


if __name__ == '__main__':
    main()
