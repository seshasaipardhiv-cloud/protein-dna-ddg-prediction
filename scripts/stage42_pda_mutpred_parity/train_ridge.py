"""
Stage 42: Step 03B — Train & Evaluate Paper Model B (Ridge Regression)
=====================================================================
Trains an L2-regularized Ridge regression model on the 90 paper features.
Evaluates:
  - 10-fold CV on training pool
  - Zero-shot prediction on frozen benchmark (N=976)
Saves:
  - results/stage42/preds_ridge_bench.npy
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
import pandas as pd

from src.models.stage42 import compute_metrics
from src.models.stage42.paper_model import PaperRidgeModel
from src.models.stage42.inference import run_kfold_cv, run_group_kfold_cv

def main():
    print("=" * 80)
    print("STAGE 42: STEP 03B — TRAIN PAPER MODEL B (RIDGE REGRESSION)")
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
    oof_10f, m_10f = run_kfold_cv(X_train, y_train, model_type='ridge', alpha=10.0, n_splits=10)
    print(f"  Ridge 10-Fold Random CV: Pearson r = {m_10f['Pearson_r']:.4f}, MAE = {m_10f['MAE']:.4f}, R² = {m_10f['capital_R2']:.4f}")

    # 2. 5-Fold Group CV (Strict PDB grouped)
    oof_gkf, m_gkf = run_group_kfold_cv(X_train, y_train, groups=groups_train, model_type='ridge', alpha=10.0, n_splits=5)
    print(f"  Ridge 5-Fold GroupKFold CV: Pearson r = {m_gkf['Pearson_r']:.4f}, MAE = {m_gkf['MAE']:.4f}, R² = {m_gkf['capital_R2']:.4f}")

    # 3. Fit on full training set and evaluate on benchmark
    model = PaperRidgeModel(alpha=10.0)
    model.fit(X_train, y_train)
    preds_bench = model.predict(X_bench)

    m_bench = compute_metrics(y_bench, preds_bench)
    print(f"\n  Ridge Benchmark (N=976): Capital R² = {m_bench['capital_R2']:.6f}, SSE = {m_bench['SSE']:.4f}, Pearson r = {m_bench['Pearson_r']:.4f}, MAE = {m_bench['MAE']:.4f}")

    np.save("results/stage42/preds_ridge_bench.npy", preds_bench)
    np.save("results/stage42/oof_ridge_train.npy", oof_gkf)
    print("=" * 80)

if __name__ == "__main__":
    main()
