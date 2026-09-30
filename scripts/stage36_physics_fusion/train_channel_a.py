"""
Stage 36 — Step 04: Train Channel A (Graph Shells + Physicochemical Core)
========================================================================
Trains Channel A on the Stage 35 residual r35:
- 15 multi-scale distance shells
- 26 physicochemical properties
Generates:
- 5-fold GroupKFold OOF predictions p_A_oof
- Benchmark predictions p_A_bench
Saves to data/stage36/channel_a_preds.npz
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage36 import ChannelAModel, CHANNEL_A_ALL_COLS


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 04: TRAIN CHANNEL A (GRAPH SHELLS + PHYSICOCHEMISTRY)")
    print("=" * 80)
    
    os.makedirs("data/stage36", exist_ok=True)
    
    # 1. Load Data
    X_train = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_bench = pd.read_parquet("data/stage34/mcsm_features_bench.parquet")
    
    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    r35 = oof_res['r35']
    complex_ids = oof_res['complex_ids']
    
    print(f"Loaded Channel A features: {len(CHANNEL_A_ALL_COLS)} features")
    
    # 2. 5-Fold GroupKFold OOF Predictions
    gkf = GroupKFold(n_splits=5)
    p_A_oof = np.zeros(len(r35), dtype=np.float64)
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_train, r35, groups=complex_ids)):
        mA_cv = ChannelAModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
        mA_cv.fit(X_train.iloc[train_idx], r35[train_idx])
        p_A_oof[val_idx] = mA_cv.predict(X_train.iloc[val_idx])
        
    corr_oof = np.corrcoef(p_A_oof, r35)[0, 1]
    print(f"  ✓ Channel A OOF Correlation with r35: {corr_oof:.4f}")
    
    # 3. Train on Full Training Set for Benchmark Prediction
    mA_full = ChannelAModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    mA_full.fit(X_train, r35)
    p_A_bench = mA_full.predict(X_bench)
    
    print(f"  ✓ Channel A Benchmark Predictions: N = {len(p_A_bench)}")
    print(f"    Mean: {np.mean(p_A_bench):.4f}, Std: {np.std(p_A_bench):.4f}")
    
    np.savez_compressed(
        "data/stage36/channel_a_preds.npz",
        p_A_oof=p_A_oof,
        p_A_bench=p_A_bench,
    )
    print("Saved data/stage36/channel_a_preds.npz")
    print("Step 04 complete.\n")


if __name__ == '__main__':
    main()
