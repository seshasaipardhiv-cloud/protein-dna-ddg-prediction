"""
19_structural_baselines.py
Baseline Experiments E1, E2, E3: Mutation + WT Structure & Local 3D Context (Sections 12, 13, 28)
Evaluates whether adding WT structural context improves prediction over mutation-only.
Outputs:
- Appends E1, E2, E3 to results/structural/stage3_target_metrics.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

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
    print("STAGE 3 - SCRIPT 19: BASELINES E1, E2, E3 (WT STRUCTURE & 3D CONTEXT)")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path)

    mut_cols = [c for c in df.columns if c.startswith('INPUT_MUT_') or c == 'INPUT_is_dna_mutation']
    wt_global_cols = ['INPUT_WT_contacts_total', 'INPUT_WT_hbonds_total', 'INPUT_WT_is_interface']
    wt_local_cols = ['INPUT_WT_mut_site_contacts', 'INPUT_WT_mut_site_hbonds', 'INPUT_WT_min_dna_dist', 'INPUT_WT_ca_phosphate_dist', 'INPUT_WT_major_groove_width']

    feat_sets = {
        'E1_mutation_sequence': mut_cols,
        'E2_mutation_wt_structural': mut_cols + wt_global_cols,
        'E3_mutation_local_3d_context': mut_cols + wt_global_cols + wt_local_cols
    }

    targets = [
        'TARGET_delta_contacts', 'TARGET_contacts_lost', 'TARGET_contacts_gained',
        'TARGET_delta_hbonds', 'TARGET_ca_displacement', 'TARGET_local_rmsd',
        'TARGET_delta_bsa', 'TARGET_structural_perturbation_index'
    ]

    train_mask = df['split_partition'].str.startswith('train_')
    dev_mask = df['split_partition'] == 'development_experimental_dev'
    test_mask = df['split_partition'] == 'final_experimental_test'

    results = []
    # Load existing metrics
    csv_path = Path("results/structural/stage3_target_metrics.csv")
    if csv_path.exists():
        df_prev = pd.read_csv(csv_path)
        results.extend(df_prev.to_dict('records'))

    for exp_name, feat_cols in feat_sets.items():
        print(f"\nRunning {exp_name} with {len(feat_cols)} features...")
        X_train = df.loc[train_mask, feat_cols].fillna(0).values
        X_dev = df.loc[dev_mask, feat_cols].fillna(0).values
        X_test = df.loc[test_mask, feat_cols].fillna(0).values

        for t in targets:
            y_train = df.loc[train_mask, t].values
            y_dev = df.loc[dev_mask, t].values
            y_test = df.loc[test_mask, t].values

            valid_train = ~np.isnan(y_train)
            if valid_train.sum() < 10:
                continue

            # Model 1: Regularized Ridge
            ridge = Ridge(alpha=10.0)
            ridge.fit(X_train[valid_train], y_train[valid_train])

            # Model 2: Gradient Boosting
            gb = GradientBoostingRegressor(n_estimators=60, max_depth=3, learning_rate=0.08, random_state=42)
            gb.fit(X_train[valid_train], y_train[valid_train])

            for model_name, model in [('Ridge', ridge), ('GradientBoosting', gb)]:
                p_dev = model.predict(X_dev)
                p_test = model.predict(X_test)

                m_dev = evaluate_predictions(y_dev, p_dev)
                m_test = evaluate_predictions(y_test, p_test)

                results.append({
                    'experiment': exp_name,
                    'model': model_name,
                    'target': t.replace('TARGET_', ''),
                    'dev_n': m_dev['n'],
                    'dev_rmse': m_dev['rmse'],
                    'dev_mae': m_dev['mae'],
                    'dev_r2': m_dev['r2'],
                    'dev_spearman': m_dev['spearman'],
                    'test_n': m_test['n'],
                    'test_rmse': m_test['rmse'],
                    'test_mae': m_test['mae'],
                    'test_r2': m_test['r2'],
                    'test_spearman': m_test['spearman']
                })

    df_out = pd.DataFrame(results)
    df_out.to_csv(csv_path, index=False)
    print(f"\n[SAVED] Appended baseline metrics to {csv_path}")

    # Print comparative table on Dev set for Cα displacement and contact remodeling
    print("\nComparison across Baselines E0 -> E1 -> E2 -> E3 (Gradient Boosting on Dev):")
    sub = df_out[(df_out['model'] == 'GradientBoosting') & (df_out['target'].isin(['ca_displacement', 'delta_contacts', 'contacts_lost', 'delta_bsa']))]
    pivot = sub.pivot(index='target', columns='experiment', values='dev_spearman')
    print(pivot.to_string())

if __name__ == "__main__":
    main()
