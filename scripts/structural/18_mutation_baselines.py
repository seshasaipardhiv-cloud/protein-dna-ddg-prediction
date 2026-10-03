"""
18_mutation_baselines.py
Baseline Experiment 0: Mutation-Only Modeling (Specification Section 11 & 28)
Evaluates non-structural baseline predicting structural perturbation targets
using ONLY mutation identity and physicochemical change vectors.
Outputs:
- results/structural/stage3_target_metrics.csv (appends E0 results)
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb

def evaluate_predictions(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    if mask.sum() < 4:
        return {'n': int(mask.sum()), 'rmse': np.nan, 'mae': np.nan, 'r2': np.nan, 'spearman': np.nan, 'pearson': np.nan}
    yt = y_true[mask]
    yp = y_pred[mask]
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    sp, _ = spearmanr(yt, yp)
    pe, _ = pearsonr(yt, yp)
    return {
        'n': int(mask.sum()),
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'spearman': float(sp) if not np.isnan(sp) else 0.0,
        'pearson': float(pe) if not np.isnan(pe) else 0.0
    }

def main():
    print("=" * 70)
    print("STAGE 3 - SCRIPT 18: BASELINE E0 (MUTATION-ONLY)")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path)

    # Feature subset: ONLY mutation features (no WT structural descriptors)
    mut_features = [c for c in df.columns if c.startswith('INPUT_MUT_') or c == 'INPUT_is_dna_mutation']
    print(f"Using {len(mut_features)} mutation-only features.")

    # Targets to evaluate
    targets = [
        'TARGET_delta_contacts', 'TARGET_contacts_lost', 'TARGET_contacts_gained',
        'TARGET_delta_hbonds', 'TARGET_ca_displacement', 'TARGET_local_rmsd',
        'TARGET_delta_bsa', 'TARGET_structural_perturbation_index'
    ]

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    X_train = df.loc[train_mask, mut_features].fillna(0).values
    X_dev = df.loc[dev_mask, mut_features].fillna(0).values
    X_test = df.loc[test_mask, mut_features].fillna(0).values

    results = []

    for t in targets:
        y_train = df.loc[train_mask, t].values
        y_dev = df.loc[dev_mask, t].values
        y_test = df.loc[test_mask, t].values

        valid_train = ~np.isnan(y_train)
        if valid_train.sum() < 10:
            continue

        # Fit Ridge and Gradient Boosting
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_train[valid_train], y_train[valid_train])

        gb = GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=42)
        gb.fit(X_train[valid_train], y_train[valid_train])

        # Evaluate on Dev (experimental) and Test (frozen experimental)
        p_dev_ridge = ridge.predict(X_dev)
        p_test_ridge = ridge.predict(X_test)
        p_dev_gb = gb.predict(X_dev)
        p_test_gb = gb.predict(X_test)

        m_dev_r = evaluate_predictions(y_dev, p_dev_ridge)
        m_test_r = evaluate_predictions(y_test, p_test_ridge)
        m_dev_gb = evaluate_predictions(y_dev, p_dev_gb)
        m_test_gb = evaluate_predictions(y_test, p_test_gb)

        results.append({
            'experiment': 'E0_mutation_only',
            'model': 'Ridge',
            'target': t.replace('TARGET_', ''),
            'dev_n': m_dev_r['n'],
            'dev_rmse': m_dev_r['rmse'],
            'dev_mae': m_dev_r['mae'],
            'dev_r2': m_dev_r['r2'],
            'dev_spearman': m_dev_r['spearman'],
            'test_n': m_test_r['n'],
            'test_rmse': m_test_r['rmse'],
            'test_mae': m_test_r['mae'],
            'test_r2': m_test_r['r2'],
            'test_spearman': m_test_r['spearman']
        })

        results.append({
            'experiment': 'E0_mutation_only',
            'model': 'GradientBoosting',
            'target': t.replace('TARGET_', ''),
            'dev_n': m_dev_gb['n'],
            'dev_rmse': m_dev_gb['rmse'],
            'dev_mae': m_dev_gb['mae'],
            'dev_r2': m_dev_gb['r2'],
            'dev_spearman': m_dev_gb['spearman'],
            'test_n': m_test_gb['n'],
            'test_rmse': m_test_gb['rmse'],
            'test_mae': m_test_gb['mae'],
            'test_r2': m_test_gb['r2'],
            'test_spearman': m_test_gb['spearman']
        })

    df_res = pd.DataFrame(results)
    out_csv = Path("results/structural/stage3_target_metrics.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Baseline E0 metrics saved to {out_csv}")
    print("\nBaseline E0 Target Summary (Dev Set):")
    print(df_res[df_res['model'] == 'GradientBoosting'][['target', 'dev_rmse', 'dev_mae', 'dev_spearman', 'test_rmse', 'test_spearman']].to_string())

if __name__ == "__main__":
    main()
