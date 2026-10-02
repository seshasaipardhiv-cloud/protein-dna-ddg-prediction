"""
Stage 94 - Script 06: Dedicated Extreme-Error Specialist
Author: Antigravity AI
Date: October 2026

Mission:
Train a high-leverage error specialist strictly within training folds:
1. Define high-error cases on training residuals (|e| >= 2.0).
2. Train tail probability model P(extreme error | X).
3. Train tail magnitude & directional correction model.
4. Evaluate only on held-out validation complexes.

Outputs:
results/stage94/stage94_tail_oof.parquet
results/stage94/stage94_tail_metrics.json
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, accuracy_score

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 06: DEDICATED EXTREME-ERROR SPECIALIST")
    print("=" * 80)
    
    feat_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    fold_path = "results/stage94/stage94_cv_folds.csv"
    
    df = pd.read_parquet(feat_path)
    df_folds = pd.read_csv(fold_path)
    df["cv_fold"] = df_folds["cv_fold"].values
    
    y_true = df["y_true"].values
    y_s76 = df["y_stage76"].values
    res = y_true - y_s76
    
    exclude_cols = [
        "mutation_identifier", "canon_key", "complex_id", "pdb_id", "chain_id", "position",
        "wild_type", "mutant", "y_true", "y_stage76", "residual_s76", "cv_fold"
    ]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    
    oof_tail_prob = np.zeros(len(df))
    oof_tail_corr = np.zeros(len(df))
    
    for f in range(5):
        train_idx = np.where(df["cv_fold"] != f)[0]
        val_idx = np.where(df["cv_fold"] == f)[0]
        
        X_train = df.iloc[train_idx][feature_cols].values
        res_train = res[train_idx]
        
        # High error threshold on training fold only (|e| >= 2.0)
        y_train_tail = (np.abs(res_train) >= 2.0).astype(int)
        
        X_val = df.iloc[val_idx][feature_cols].values
        
        # 1. Tail Probability Classifier
        clf_tail = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=25,
            l2_regularization=20.0,
            learning_rate=0.03,
            max_iter=60,
            random_state=42 + f
        )
        clf_tail.fit(X_train, y_train_tail)
        oof_tail_prob[val_idx] = clf_tail.predict_proba(X_val)[:, 1]
        
        # 2. Tail Correction Regressor (trained with Huber/L2 loss focused on large errors)
        # Weight samples by residual magnitude so model focuses on extreme errors
        sample_weights = 1.0 + np.abs(res_train)
        reg_tail = HistGradientBoostingRegressor(
            max_depth=2,
            min_samples_leaf=20,
            l2_regularization=15.0,
            learning_rate=0.03,
            max_iter=70,
            loss="squared_error",
            random_state=42 + f
        )
        reg_tail.fit(X_train, res_train, sample_weight=sample_weights)
        oof_tail_corr[val_idx] = reg_tail.predict(X_val)
        
    # Evaluate Tail Detector OOF
    y_true_tail = (np.abs(res) >= 2.0).astype(int)
    auc_tail = roc_auc_score(y_true_tail, oof_tail_prob)
    print(f"Tail Probability Model OOF ROC-AUC: {auc_tail:.4f} (N={np.sum(y_true_tail)} extreme cases)")
    
    df_tail_out = pd.DataFrame({
        "mutation_identifier": df["mutation_identifier"],
        "complex_id": df["complex_id"],
        "cv_fold": df["cv_fold"],
        "is_true_extreme": y_true_tail,
        "tail_prob": oof_tail_prob,
        "tail_correction": oof_tail_corr
    })
    
    out_path = "results/stage94/stage94_tail_oof.parquet"
    df_tail_out.to_parquet(out_path, index=False)
    
    metrics = {
        "n_extreme": int(np.sum(y_true_tail)),
        "tail_auc": auc_tail,
        "mean_tail_correction": float(np.mean(oof_tail_corr)),
        "std_tail_correction": float(np.std(oof_tail_corr))
    }
    with open("results/stage94/stage94_tail_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        
    print(f"Saved tail OOF predictions: {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
