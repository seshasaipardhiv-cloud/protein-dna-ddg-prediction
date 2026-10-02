"""
Stage 94 - Script 07: Expected SSE Utility Estimation
Author: Antigravity AI
Date: October 2026

Mission:
Model expected squared-error reduction:
Utility_i = 2 * e_i * c_i - c_i^2
Trained strictly on training folds to estimate E[Utility | X].
Evaluated on validation folds to govern the Learn-to-Defer rule.

Outputs:
results/stage94/stage94_expected_utility_oof.parquet
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 07: EXPECTED SSE UTILITY ESTIMATION")
    print("=" * 80)
    
    feat_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    amp_path = "results/stage94/stage94_amplitude_oof.parquet"
    tail_path = "results/stage94/stage94_tail_oof.parquet"
    fold_path = "results/stage94/stage94_cv_folds.csv"
    
    df_feat = pd.read_parquet(feat_path)
    df_amp = pd.read_parquet(amp_path)
    df_tail = pd.read_parquet(tail_path)
    df_folds = pd.read_csv(fold_path)
    
    cv_fold = df_folds["cv_fold"].values
    y_true = df_amp["y_true"].values
    y_s76 = df_amp["y_stage76"].values
    res = y_true - y_s76
    
    c_base = df_amp["c_Model_C"].values
    c_tail = df_tail["tail_correction"].values
    
    exclude_cols = [
        "mutation_identifier", "canon_key", "complex_id", "pdb_id", "chain_id", "position",
        "wild_type", "mutant", "y_true", "y_stage76", "residual_s76", "cv_fold"
    ]
    feature_cols = [c for c in df_feat.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_feat[c])]
    
    oof_u_base_pred = np.zeros(len(df_feat))
    oof_u_tail_pred = np.zeros(len(df_feat))
    
    for f in range(5):
        train_idx = np.where(cv_fold != f)[0]
        val_idx = np.where(cv_fold == f)[0]
        
        X_train = df_feat.iloc[train_idx][feature_cols].values
        X_val = df_feat.iloc[val_idx][feature_cols].values
        
        res_tr = res[train_idx]
        cb_tr = c_base[train_idx]
        ct_tr = c_tail[train_idx]
        
        # True training utilities
        u_base_tr = 2.0 * res_tr * cb_tr - cb_tr ** 2
        u_tail_tr = 2.0 * res_tr * ct_tr - ct_tr ** 2
        
        # 1. Base Expected Utility Model
        reg_u_base = HistGradientBoostingRegressor(
            max_depth=2,
            min_samples_leaf=40,
            l2_regularization=20.0,
            learning_rate=0.03,
            max_iter=50,
            random_state=42 + f
        )
        reg_u_base.fit(X_train, u_base_tr)
        oof_u_base_pred[val_idx] = reg_u_base.predict(X_val)
        
        # 2. Tail Expected Utility Model
        reg_u_tail = HistGradientBoostingRegressor(
            max_depth=2,
            min_samples_leaf=40,
            l2_regularization=25.0,
            learning_rate=0.03,
            max_iter=50,
            random_state=42 + f
        )
        reg_u_tail.fit(X_train, u_tail_tr)
        oof_u_tail_pred[val_idx] = reg_u_tail.predict(X_val)
        
    df_u_out = pd.DataFrame({
        "mutation_identifier": df_feat["mutation_identifier"],
        "complex_id": df_feat["complex_id"],
        "cv_fold": cv_fold,
        "true_u_base": 2.0 * res * c_base - c_base ** 2,
        "true_u_tail": 2.0 * res * c_tail - c_tail ** 2,
        "expected_u_base": oof_u_base_pred,
        "expected_u_tail": oof_u_tail_pred
    })
    
    out_path = "results/stage94/stage94_expected_utility_oof.parquet"
    df_u_out.to_parquet(out_path, index=False)
    
    print("Expected Utility OOF Summary:")
    print(f"  Mean Expected Base Utility: {np.mean(oof_u_base_pred):.4f} (True: {np.mean(df_u_out['true_u_base']):.4f})")
    print(f"  Mean Expected Tail Utility: {np.mean(oof_u_tail_pred):.4f} (True: {np.mean(df_u_out['true_u_tail']):.4f})")
    print(f"Saved: {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
