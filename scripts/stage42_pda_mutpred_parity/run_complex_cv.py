"""
Stage 42: Step 05 — Complex-Group Cross-Validation & Scaffold Leakage Analysis
==============================================================================
Evaluates paper models under strict complex-grouped cross-validation:
  - 5-fold PDB GroupKFold (zero complex identity overlap across folds)
  - Directly compares mutation-level random CV vs complex-grouped CV
  - Quantifies the scaffold memorization / complex identity leakage effect
Saves:
  - results/stage42/complex_cv_metrics.csv
  - results/stage42/scaffold_leakage_comparison.csv
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from src.models.stage42 import compute_metrics
from src.models.stage42.paper_model import create_paper_model
from src.models.stage42.inference import run_kfold_cv, run_group_kfold_cv

def main():
    print("=" * 80)
    print("STAGE 42: STEP 05 — COMPLEX-GROUP CV & SCAFFOLD LEAKAGE AUDIT")
    print("=" * 80)

    # Load Paper Replica
    audit = pd.read_csv("results/stage42/PDA_MUTPRED_DATASET_AUDIT.csv")
    X_replica = pd.read_parquet("results/stage42/pda_features_paper_replica.parquet")
    y_replica = audit['ddg'].values
    groups_replica = audit['pdb_id'].values

    # Also load clean non-benchmark pool
    meta_clean = pd.read_parquet("data/stage34/training_protein_mutations.parquet")
    X_clean = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
    y_clean = meta_clean['target'].values
    groups_clean = meta_clean['pdb_id'].values

    models_to_test = ['linear', 'ridge', 'xgboost', 'rf']
    comparison_rows = []

    print("\n--- EVALUATION ON PAPER REPLICA (N=1169) ---")
    sst_rep = float(np.sum((y_replica - np.mean(y_replica))**2))
    for m_type in models_to_test:
        kwargs = {'alpha': 10.0} if m_type == 'ridge' else {}
        
        # 1. Random 10-Fold CV (Paper Protocol)
        oof_rand, m_rand = run_kfold_cv(X_replica, y_replica, model_type=m_type, n_splits=10, **kwargs)
        
        # 2. Strict 5-Fold Complex GroupKFold (Scaffold-Isolated Protocol)
        oof_grp, m_grp = run_group_kfold_cv(X_replica, y_replica, groups=groups_replica, model_type=m_type, n_splits=5, **kwargs)
        
        delta_r = m_grp['Pearson_r'] - m_rand['Pearson_r']
        delta_mae = m_grp['MAE'] - m_rand['MAE']
        
        comparison_rows.append({
            'dataset': 'Paper_Replica_1169',
            'model': m_type.upper(),
            'random_cv_r': m_rand['Pearson_r'],
            'random_cv_mae': m_rand['MAE'],
            'random_cv_r2': m_rand['capital_R2'],
            'group_cv_r': m_grp['Pearson_r'],
            'group_cv_mae': m_grp['MAE'],
            'group_cv_r2': m_grp['capital_R2'],
            'delta_r_group_vs_random': delta_r,
            'delta_mae_group_vs_random': delta_mae,
            'scaffold_memorization_gap': abs(delta_r),
        })
        
        print(f"  {m_type.upper():<10} | Random CV r: {m_rand['Pearson_r']:.4f} -> Group CV r: {m_grp['Pearson_r']:.4f} (Delta r: {delta_r:+.4f}) | MAE: {m_rand['MAE']:.4f} -> {m_grp['MAE']:.4f}")

    print("\n--- EVALUATION ON CLEAN NON-BENCHMARK TRAINING POOL (N=1180) ---")
    for m_type in models_to_test:
        kwargs = {'alpha': 10.0} if m_type == 'ridge' else {}
        
        oof_rand, m_rand = run_kfold_cv(X_clean, y_clean, model_type=m_type, n_splits=10, **kwargs)
        oof_grp, m_grp = run_group_kfold_cv(X_clean, y_clean, groups=groups_clean, model_type=m_type, n_splits=5, **kwargs)
        
        delta_r = m_grp['Pearson_r'] - m_rand['Pearson_r']
        comparison_rows.append({
            'dataset': 'Clean_NonBenchmark_1180',
            'model': m_type.upper(),
            'random_cv_r': m_rand['Pearson_r'],
            'random_cv_mae': m_rand['MAE'],
            'random_cv_r2': m_rand['capital_R2'],
            'group_cv_r': m_grp['Pearson_r'],
            'group_cv_mae': m_grp['MAE'],
            'group_cv_r2': m_grp['capital_R2'],
            'delta_r_group_vs_random': delta_r,
            'delta_mae_group_vs_random': m_grp['MAE'] - m_rand['MAE'],
            'scaffold_memorization_gap': abs(delta_r),
        })
        print(f"  {m_type.upper():<10} | Random CV r: {m_rand['Pearson_r']:.4f} -> Group CV r: {m_grp['Pearson_r']:.4f} (Delta r: {delta_r:+.4f})")

    df_comp = pd.DataFrame(comparison_rows)
    df_comp.to_csv("results/stage42/scaffold_leakage_comparison.csv", index=False)
    print("\n  ✓ Saved scaffold_leakage_comparison.csv")
    print("=" * 80)

if __name__ == "__main__":
    main()
