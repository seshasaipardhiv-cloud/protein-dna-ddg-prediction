"""
Stage 42: Step 03C — Train & Evaluate Paper Model C (XGBoost Regression)
========================================================================
Trains an XGBoost gradient-boosted tree regressor following the paper's hyperparameter regime.
Evaluates:
  - 10-fold CV on training pool
  - Zero-shot prediction on frozen benchmark (N=976)
Saves:
  - results/stage42/preds_xgboost_bench.npy
  - results/stage42/stage42_feature_importance.csv
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
import pandas as pd

from src.models.stage42 import compute_metrics
from src.models.stage42.paper_model import PaperXGBoostModel
from src.models.stage42.inference import run_kfold_cv, run_group_kfold_cv

def main():
    print("=" * 80)
    print("STAGE 42: STEP 03C — TRAIN PAPER MODEL C (XGBOOST REGRESSION)")
    print("=" * 80)

    # Load data
    X_train = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
    X_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    meta_train = pd.read_parquet("data/stage34/training_protein_mutations.parquet")
    y_train = meta_train['target'].values
    groups_train = meta_train['pdb_id'].values

    meta_bench = pd.read_parquet("data/stage33/gated_meta_bench.parquet")
    y_bench = meta_bench['ddg'].values if 'ddg' in meta_bench.columns else meta_bench['target'].values

    # 1. 10-Fold Random CV (Paper style)
    oof_10f, m_10f = run_kfold_cv(X_train, y_train, model_type='xgboost', n_splits=10)
    print(f"  XGBoost 10-Fold Random CV: Pearson r = {m_10f['Pearson_r']:.4f}, MAE = {m_10f['MAE']:.4f}, R² = {m_10f['capital_R2']:.4f}")

    # 2. 5-Fold Group CV (Strict PDB grouped)
    oof_gkf, m_gkf = run_group_kfold_cv(X_train, y_train, groups=groups_train, model_type='xgboost', n_splits=5)
    print(f"  XGBoost 5-Fold GroupKFold CV: Pearson r = {m_gkf['Pearson_r']:.4f}, MAE = {m_gkf['MAE']:.4f}, R² = {m_gkf['capital_R2']:.4f}")

    # 3. Fit on full training set and evaluate on benchmark
    model = PaperXGBoostModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    preds_bench = model.predict(X_bench)

    m_bench = compute_metrics(y_bench, preds_bench)
    print(f"\n  XGBoost Benchmark (N=976): Capital R² = {m_bench['capital_R2']:.6f}, SSE = {m_bench['SSE']:.4f}, Pearson r = {m_bench['Pearson_r']:.4f}, MAE = {m_bench['MAE']:.4f}")

    np.save("results/stage42/preds_xgboost_bench.npy", preds_bench)
    np.save("results/stage42/oof_xgboost_train.npy", oof_gkf)

    df_fi = model.get_feature_importances()
    df_fi.to_csv("results/stage42/stage42_feature_importance.csv", index=False)
    print("  ✓ Saved top 10 important features:")
    for _, r in df_fi.head(10).iterrows():
        print(f"    - {r['feature']:<30}: {r['importance']:.4f}")

    print("=" * 80)

if __name__ == "__main__":
    main()
