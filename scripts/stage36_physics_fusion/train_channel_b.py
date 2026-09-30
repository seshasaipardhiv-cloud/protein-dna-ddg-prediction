"""
Stage 36 — Step 05: Train Channel B (Hydrogen-Bond Disruption Channel)
=====================================================================
Trains Channel B on the Stage 35 residual r35:
- 17 explicit H-bond disruption & donor/acceptor features
Generates:
- 5-fold GroupKFold OOF predictions p_B_oof
- Benchmark predictions p_B_bench
Saves to data/stage36/channel_b_preds.npz
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage36 import ChannelBHBondModel, CHANNEL_B_HBOND_COLS


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 05: TRAIN CHANNEL B (H-BOND DISRUPTION)")
    print("=" * 80)
    
    os.makedirs("data/stage36", exist_ok=True)
    
    # 1. Load Data
    X_train = pd.read_parquet("data/stage34/pda_features_train.parquet")
    X_bench = pd.read_parquet("data/stage34/pda_features_bench.parquet")
    
    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    r35 = oof_res['r35']
    complex_ids = oof_res['complex_ids']
    
    print(f"Loaded Channel B features: {len(CHANNEL_B_HBOND_COLS)} features")
    
    # 2. 5-Fold GroupKFold OOF Predictions
    gkf = GroupKFold(n_splits=5)
    p_B_oof = np.zeros(len(r35), dtype=np.float64)
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_train, r35, groups=complex_ids)):
        mB_cv = ChannelBHBondModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
        mB_cv.fit(X_train.iloc[train_idx], r35[train_idx])
        p_B_oof[val_idx] = mB_cv.predict(X_train.iloc[val_idx])
        
    corr_oof = np.corrcoef(p_B_oof, r35)[0, 1]
    print(f"  ✓ Channel B OOF Correlation with r35: {corr_oof:.4f}")
    
    # 3. Train on Full Training Set for Benchmark Prediction
    mB_full = ChannelBHBondModel(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
    mB_full.fit(X_train, r35)
    p_B_bench = mB_full.predict(X_bench)
    
    print(f"  ✓ Channel B Benchmark Predictions: N = {len(p_B_bench)}")
    print(f"    Mean: {np.mean(p_B_bench):.4f}, Std: {np.std(p_B_bench):.4f}")
    
    np.savez_compressed(
        "data/stage36/channel_b_preds.npz",
        p_B_oof=p_B_oof,
        p_B_bench=p_B_bench,
    )
    print("Saved data/stage36/channel_b_preds.npz")
    print("Step 05 complete.\n")


if __name__ == '__main__':
    main()
