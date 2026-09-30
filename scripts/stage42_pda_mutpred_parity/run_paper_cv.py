"""
Stage 42: Step 04 — Paper Parity Evaluation (10-Fold CV & Blind Test)
====================================================================
Evaluates the paper's own metric (Pearson r) under the paper's own evaluation protocol:
  1. Paper-style random 10-fold cross-validation on the 1,169-mutation dataset (and 893 train set)
  2. Independent blind test evaluation on the 100 blind test mutations
  3. Evaluation across all 4 paper model families (Linear, Ridge, XGBoost, Random Forest)
  4. Stratified evaluation by DNA strand type (Double vs Single) and functional class
Saves:
  - results/stage42/paper_cv_metrics.csv
  - results/stage42/paper_blind_test_metrics.csv
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.models.stage42 import (
    compute_metrics, PAPER_REPORTED_PEARSON_R, PAPER_REPORTED_MAE,
    PAPER_BLIND_TEST_PEARSON_R
)
from src.models.stage42.paper_model import create_paper_model
from src.models.stage42.category_models import CategoryStratifiedModel


def evaluate_paper_10fold_cv(X: pd.DataFrame, y: np.ndarray, model_type: str, n_splits: int = 10, **kwargs):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=np.float64)
    
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
        model = create_paper_model(model_type, random_state=42 + fold, **kwargs)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof[val_idx] = model.predict(X.iloc[val_idx])
        
    sst_paper = float(np.sum((y - np.mean(y)) ** 2))
    metrics = compute_metrics(y, oof, sst=sst_paper)
    return oof, metrics


def main():
    print("=" * 80)
    print("STAGE 42: STEP 04 — PAPER PARITY EVALUATION (10-FOLD CV & BLIND TEST)")
    print("=" * 80)

    # 1. Load Paper Replica Data
    audit = pd.read_csv("results/stage42/PDA_MUTPRED_DATASET_AUDIT.csv")
    X_replica = pd.read_parquet("results/stage42/pda_features_paper_replica.parquet")
    y_replica = audit['ddg'].values  # Original paper sign convention

    train_mask = audit['source'] == 'ProNAB_PDA_MUTPRED_TRAIN'
    blind_mask = audit['source'] == 'ProNAB_PDA_MUTPRED_BLIND_TEST'
    external_mask = audit['source'] == 'ProNAB_PDA_MUTPRED_EXTERNAL_TEST'

    print(f"Loaded {len(audit)} mutations: Train={train_mask.sum()}, Blind={blind_mask.sum()}, External={external_mask.sum()}")

    # 2. Evaluate 10-Fold CV across all 4 paper model families on Train (N=893) and Full (N=1169)
    models_to_test = ['linear', 'ridge', 'xgboost', 'rf']
    cv_records = []

    print("\n[PART 1: 10-Fold CV on Paper Training Set (N=893)]")
    X_tr = X_replica[train_mask].reset_index(drop=True)
    y_tr = y_replica[train_mask]

    for m_type in models_to_test:
        kwargs = {'alpha': 10.0} if m_type == 'ridge' else {}
        oof, m = evaluate_paper_10fold_cv(X_tr, y_tr, m_type, n_splits=10, **kwargs)
        cv_records.append({
            'cohort': 'Paper_Train_893',
            'model': m_type.upper(),
            'N': len(y_tr),
            'Pearson_r': m['Pearson_r'],
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'capital_R2': m['capital_R2'],
            'SSE': m['SSE'],
            'gap_vs_published_r': m['Pearson_r'] - PAPER_REPORTED_PEARSON_R,
            'gap_vs_published_mae': m['MAE'] - PAPER_REPORTED_MAE,
        })
        print(f"  {m_type.upper():<10}: Pearson r = {m['Pearson_r']:.4f} (target ~0.69), MAE = {m['MAE']:.4f} (target ~0.73), R² = {m['capital_R2']:.4f}")

    print("\n[PART 2: 10-Fold CV on Full Paper Replica (N=1169)]")
    for m_type in models_to_test:
        kwargs = {'alpha': 10.0} if m_type == 'ridge' else {}
        oof, m = evaluate_paper_10fold_cv(X_replica, y_replica, m_type, n_splits=10, **kwargs)
        cv_records.append({
            'cohort': 'Paper_Full_1169',
            'model': m_type.upper(),
            'N': len(y_replica),
            'Pearson_r': m['Pearson_r'],
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'capital_R2': m['capital_R2'],
            'SSE': m['SSE'],
            'gap_vs_published_r': m['Pearson_r'] - PAPER_REPORTED_PEARSON_R,
            'gap_vs_published_mae': m['MAE'] - PAPER_REPORTED_MAE,
        })
        print(f"  {m_type.upper():<10}: Pearson r = {m['Pearson_r']:.4f}, MAE = {m['MAE']:.4f}, R² = {m['capital_R2']:.4f}")

    # 3. Category-stratified models (DNA strand: Double vs Single; Functional class)
    print("\n[PART 3: Category-Stratified Models on Train (N=893)]")
    cat_strand = CategoryStratifiedModel(category_col='dna_strand', base_model_type='xgboost')
    cat_strand.fit(X_tr, y_tr, audit[train_mask]['dna_strand'])
    preds_tr_strand = cat_strand.predict(X_tr, audit[train_mask]['dna_strand'])
    m_strand = compute_metrics(y_tr, preds_tr_strand, sst=float(np.sum((y_tr - np.mean(y_tr))**2)))
    print(f"  DNA Strand Specialist: In-sample r = {m_strand['Pearson_r']:.4f}, MAE = {m_strand['MAE']:.4f}")

    # 4. Blind Test Evaluation (Train on 893, Test on 100 Blind Mutations)
    print("\n[PART 4: Independent Blind Test Evaluation (N=100)]")
    X_blind = X_replica[blind_mask].reset_index(drop=True)
    y_blind = y_replica[blind_mask]

    blind_records = []
    for m_type in models_to_test:
        kwargs = {'alpha': 10.0} if m_type == 'ridge' else {}
        model = create_paper_model(m_type, **kwargs)
        model.fit(X_tr, y_tr)
        p_blind = model.predict(X_blind)
        
        sst_blind = float(np.sum((y_blind - np.mean(y_blind))**2))
        m_b = compute_metrics(y_blind, p_blind, sst=sst_blind)
        blind_records.append({
            'model': m_type.upper(),
            'N': len(y_blind),
            'Pearson_r': m_b['Pearson_r'],
            'MAE': m_b['MAE'],
            'RMSE': m_b['RMSE'],
            'capital_R2': m_b['capital_R2'],
            'SSE': m_b['SSE'],
            'gap_vs_blind_published_r': m_b['Pearson_r'] - PAPER_BLIND_TEST_PEARSON_R,
        })
        print(f"  {m_type.upper():<10} Blind: Pearson r = {m_b['Pearson_r']:.4f} (target ~0.65), MAE = {m_b['MAE']:.4f} (target ~0.60)")

    df_cv = pd.DataFrame(cv_records)
    df_cv.to_csv("results/stage42/paper_cv_metrics.csv", index=False)
    
    df_blind = pd.DataFrame(blind_records)
    df_blind.to_csv("results/stage42/paper_blind_test_metrics.csv", index=False)
    print("\n  ✓ Saved paper_cv_metrics.csv and paper_blind_test_metrics.csv")
    print("=" * 80)

if __name__ == "__main__":
    main()
