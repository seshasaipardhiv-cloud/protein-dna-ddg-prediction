"""
Stage 36 — Step 08: GroupKFold Cross-Validation on Training Complexes
====================================================================
Evaluates the two-channel residual fusion under strict 5-fold GroupKFold by PDB complex:
- Baseline: Stage 35 OOF
- Stage 35 + Channel A
- Stage 35 + Channel B
- Stage 35 + Channel A+B (Two-channel fusion)
Saves results to data/stage36/stage36_group_cv_results.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage36 import ChannelAModel, ChannelBHBondModel, compute_metrics


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 08: 5-FOLD GROUPKFOLD CROSS-VALIDATION")
    print("=" * 80)

    os.makedirs("data/stage36", exist_ok=True)

    # 1. Load Data
    X_mcsm = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_pda = pd.read_parquet("data/stage34/pda_features_train.parquet")
    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    y_true = oof_res['y_true']
    y_s35_oof = oof_res['y_s35_oof']
    r35 = oof_res['r35']
    complex_ids = oof_res['complex_ids']

    # 2. Run 5-Fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    
    p_A_oof = np.zeros(len(r35))
    p_B_oof = np.zeros(len(r35))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_mcsm, r35, groups=complex_ids)):
        mA = ChannelAModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
        mA.fit(X_mcsm.iloc[train_idx], r35[train_idx])
        p_A_oof[val_idx] = mA.predict(X_mcsm.iloc[val_idx])

        mB = ChannelBHBondModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
        mB.fit(X_pda.iloc[train_idx], r35[train_idx])
        p_B_oof[val_idx] = mB.predict(X_pda.iloc[val_idx])

    c_A_oof = p_A_oof - np.mean(p_A_oof)
    c_B_oof = p_B_oof - np.mean(p_B_oof)

    # Evaluate across models
    sst_tr = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # Model 1: Stage 35 OOF baseline
    m_base = compute_metrics(y_true, y_s35_oof, sst_tr)
    
    # Model 2: Stage 35 + Channel A
    pred_A = y_s35_oof + 0.05 * np.clip(c_A_oof, -1.0, 1.0)
    m_A = compute_metrics(y_true, pred_A, sst_tr)
    
    # Model 3: Stage 35 + Channel B
    pred_B = y_s35_oof + 0.02 * np.clip(c_B_oof, -1.0, 1.0)
    m_B = compute_metrics(y_true, pred_B, sst_tr)
    
    # Model 4: Stage 35 + Channel A+B
    pred_AB = y_s35_oof + 0.05 * np.clip(c_A_oof, -1.0, 1.0) + 0.02 * np.clip(c_B_oof, -1.0, 1.0)
    m_AB = compute_metrics(y_true, pred_AB, sst_tr)

    print("\n[Training 5-Fold GroupKFold Cross-Validation Metrics]")
    print(f"  Stage 35 OOF Baseline : SSE = {m_base['sse']:.4f}, R² = {m_base['r2']:.6f}, r = {m_base['r']:.4f}")
    print(f"  Stage 35 + Channel A   : SSE = {m_A['sse']:.4f}, R² = {m_A['r2']:.6f}, r = {m_A['r']:.4f} (ΔSSE: {m_A['sse'] - m_base['sse']:+.4f})")
    print(f"  Stage 35 + Channel B   : SSE = {m_B['sse']:.4f}, R² = {m_B['r2']:.6f}, r = {m_B['r']:.4f} (ΔSSE: {m_B['sse'] - m_base['sse']:+.4f})")
    print(f"  Stage 35 + Channel A+B : SSE = {m_AB['sse']:.4f}, R² = {m_AB['r2']:.6f}, r = {m_AB['r']:.4f} (ΔSSE: {m_AB['sse'] - m_base['sse']:+.4f})")

    results = {
        'training_n': len(y_true),
        'training_complexes': len(np.unique(complex_ids)),
        'sst_training': sst_tr,
        'stage35_baseline': m_base,
        'channel_A': m_A,
        'channel_B': m_B,
        'channel_AB': m_AB,
        'delta_sse_AB_vs_base': m_AB['sse'] - m_base['sse'],
        'delta_r2_AB_vs_base': m_AB['r2'] - m_base['r2'],
    }

    with open("data/stage36/stage36_group_cv_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved data/stage36/stage36_group_cv_results.json")
    print("Step 08 complete.\n")


if __name__ == '__main__':
    main()
